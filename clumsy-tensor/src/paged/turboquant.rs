//! Compact inference cache. Persistent storage contains only packed codes,
//! F32 norms and shared plans; basis transforms allocate only Q/output-sized
//! temporaries. The existing FA2 body decodes K/V while staging shared tiles.
use super::{
    KvSequence,
    MODULE,
    PagedBatch,
    flash_attention_from,
};
use crate::operation::kernel::Kernel;
use crate::{
    BF16,
    DType,
    Device,
    Result,
    Tensor,
    TensorElement,
    TensorMut,
    ValueSpec,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::{
    encoding::turboquant::Mse,
    memory::{
        Global,
        Memory,
    },
};
use clumsy_kernels::nn::paged::{
    flash,
    turboquant::{
        AppendArgs,
        Source,
        TransformArgs,
        clumsy_turboquant_append,
        clumsy_turboquant_output,
        clumsy_turboquant_output_tiled,
        clumsy_turboquant_query,
        clumsy_turboquant_query_tiled,
    },
};

// CUDA emits the tiled rotations only with native TF32. A filtered image
// can contain the rotations without any dense matrix-product entries.
#[cfg(feature = "cuda")]
struct TiledRotation;

#[cfg(feature = "cuda")]
impl clumsy_kernels::ImageFact for TiledRotation {
    type Value = bool;

    fn read(image: &clumsy_kernels::ImageReader<'_>) -> Result<bool> {
        Ok(image.has_export(c"clumsy_turboquant_query_tiled")?
            && image.has_export(c"clumsy_turboquant_output_tiled")?)
    }
}

/// TurboQuant-MSE paged KV with independent K/V plans, initially K8/V8.
/// Accepts BF16 model projections. Q is rotated without normalization; centroid
/// times norm is rounded to BF16 at the matrix-operand boundary. FA2 retains F32
/// value-basis output through split combination; inverse rotation then rounds to
/// BF16. This is not bitwise-equivalent to dense original-basis BF16 attention.
/// Page ownership/publication follows PagedKv; no training VJP is supplied.
pub struct TurboQuantPagedKv {
    codes: TensorMut,
    norms: TensorMut,
    parameters: [Tensor; 2],
    bits: [u8; 2],
    regions: [usize; 2],
    layers: usize,
    block_count: u32,
    block_size: u32,
    capacity: usize,
    heads: u32,
    dim: u32,
    device: Device,
}
impl super::PagedEncoding for TurboQuantPagedKv {
    fn encoded_layout(&self) -> super::EncodedLayout {
        super::EncodedLayout::new(
            super::EncodedCodec::TurboQuant { bits: self.bits },
            self.block_size,
            self.heads as usize,
            self.dim as usize,
        )
    }
    fn encoded_capacity(&self) -> u32 {
        self.block_count
    }
    fn encoded_device(&self) -> &Device {
        &self.device
    }
    fn encoded_planes(&self, layer: usize) -> Result<Vec<Tensor>> {
        ensure!(layer < self.layers, "invalid TurboQuant history layer");
        let vectors = self.capacity * self.heads as usize;
        Ok(vec![
            super::encoded::byte_view(&self.codes.narrow(0, layer, 1)?.narrow(1, 0, self.regions[0])?)?,
            super::encoded::byte_view(
                &self
                    .codes
                    .narrow(0, layer, 1)?
                    .narrow(1, self.regions[0], self.regions[1])?,
            )?,
            super::encoded::byte_view(&self.norms.narrow(0, layer, 1)?.narrow(1, 0, vectors)?)?,
            super::encoded::byte_view(&self.norms.narrow(0, layer, 1)?.narrow(1, vectors, vectors)?)?,
        ])
    }
    fn encoded_parameter_views(&self) -> Result<Vec<Tensor>> {
        self.parameters.iter().map(super::encoded::byte_view).collect()
    }
    fn lease_encoded_destination(
        &mut self,
        layer: usize,
        part: usize,
        range: std::ops::Range<usize>,
    ) -> Result<crate::WriteRange> {
        let planes = self.encoded_planes(layer)?;
        let plane = planes.get(part).context("invalid encoded part")?;
        super::encoded::transfer::destination(if part < 2 { &self.codes } else { &self.norms }, plane, range)
    }
    async fn write_encoded_part(&mut self, layer: usize, part: usize, offset: usize, bytes: &Tensor) -> Result<()> {
        ensure!(
            layer < self.layers && part < 4 && bytes.dtype() == DType::U8,
            "invalid TurboQuant encoded range"
        );
        ensure!(
            bytes.device().same_device(&self.device.as_ref()),
            "encoded destination device mismatch"
        );
        let width = if part < 2 {
            self.heads as usize * (self.dim as usize * self.bits[part] as usize).div_ceil(8)
        } else {
            self.heads as usize * 4
        };
        ensure!(bytes.numel().is_multiple_of(width), "incomplete TurboQuant row");
        ensure!(
            offset
                .checked_add(bytes.numel() / width)
                .is_some_and(|end| end <= self.capacity),
            "TurboQuant encoded range exceeds part"
        );
        if part < 2 {
            let base = if part == 0 { 0 } else { self.regions[0] };
            self.codes
                .set_region(&[layer, base + offset * width], &bytes.reshape(&[1, bytes.numel()])?)
                .await
        } else {
            let base = (part - 2) * self.capacity * self.heads as usize;
            self.norms
                .set_region(
                    &[layer, base + offset * self.heads as usize],
                    &bytes.reinterpret_with_shape(DType::F32, &[1, bytes.numel() / 4])?,
                )
                .await
        }
    }
}
impl TurboQuantPagedKv {
    /// Construct K8/V8 plans with independent seeds 123/321. Plans are shared by
    /// every layer/head; each vector has its own norm and packed indices.
    pub async fn new(
        layers: usize,
        block_count: u32,
        block_size: u32,
        heads: usize,
        dim: usize,
        device: &Device,
    ) -> Result<Self> {
        Self::with_bits(layers, block_count, block_size, heads, dim, [8, 8], device).await
    }
    /// Independently select key/value widths in 1..=8; seeds remain 123/321.
    pub async fn with_bits(
        layers: usize,
        block_count: u32,
        block_size: u32,
        heads: usize,
        dim: usize,
        bits: [u8; 2],
        device: &Device,
    ) -> Result<Self> {
        ensure!(
            layers > 0 && block_count > 0 && block_size > 0 && heads > 0 && (1..=512).contains(&dim),
            "invalid TurboQuant KV dimensions (FA2 head dim is 1..=512)"
        );
        let capacity = block_count
            .checked_mul(block_size)
            .context("KV slot capacity overflow")? as usize;
        let vectors = capacity.checked_mul(heads).context("KV vector extent overflow")?;
        let key = Mse::new(dim, bits[0], 123)?;
        let value = Mse::new(dim, bits[1], 321)?;
        let regions = [
            vectors
                .checked_mul(key.codes_len())
                .context("key byte extent overflow")?,
            vectors
                .checked_mul(value.codes_len())
                .context("value byte extent overflow")?,
        ];
        let bytes = regions[0].checked_add(regions[1]).context("KV byte extent overflow")?;
        let norm_len = vectors.checked_mul(2).context("KV norm extent overflow")?;
        let upload = |plan: &Mse| {
            let mut values = plan.rotation().to_vec();
            values.extend_from_slice(plan.centroids());
            values
        };
        let k = upload(&key);
        let v = upload(&value);
        let parameters = [
            Tensor::from_slice_on(&k, &[k.len()], device).await?,
            Tensor::from_slice_on(&v, &[v.len()], device).await?,
        ];
        Ok(Self {
            codes: TensorMut::full(0u8, &[layers, bytes], device).await?,
            norms: TensorMut::full(0f32, &[layers, norm_len], device).await?,
            parameters,
            bits,
            regions,
            layers,
            block_count,
            block_size,
            capacity,
            heads: u32::try_from(heads)?,
            dim: u32::try_from(dim)?,
            device: device.clone(),
        })
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    /// Read-only aliases for packed codes and F32 norms, not decoded history.
    pub fn storage(&self) -> [Tensor; 2] {
        [self.codes.to_tensor(), self.norms.to_tensor()]
    }
    pub async fn copy_page(&mut self, source: u32, destination: u32) -> Result<()> {
        ensure!(
            source < self.block_count && destination < self.block_count && source != destination,
            "invalid TurboQuant KV page copy"
        );
        let vectors = self.block_size as usize * self.heads as usize;
        for layer in 0..self.layers {
            for part in 0..2 {
                let bytes = self.regions[part] / self.block_count as usize;
                let base = if part == 0 { 0 } else { self.regions[0] };
                let page = self
                    .codes
                    .narrow(0, layer, 1)?
                    .narrow(1, base + source as usize * bytes, bytes)?
                    .copy()
                    .await?;
                self.codes
                    .set_region(&[layer, base + destination as usize * bytes], &page)
                    .await?;
                let base = part * self.capacity * self.heads as usize;
                let norms = self
                    .norms
                    .narrow(0, layer, 1)?
                    .narrow(1, base + source as usize * vectors, vectors)?
                    .copy()
                    .await?;
                self.norms
                    .set_region(&[layer, base + destination as usize * vectors], &norms)
                    .await?;
            }
        }
        Ok(())
    }
    pub async fn prepare(&self, sequences: &[KvSequence<'_>]) -> Result<PagedBatch> {
        let mut max_len = 0;
        for sequence in sequences {
            max_len = max_len.max(
                sequence
                    .position
                    .checked_add(u32::try_from(sequence.count)?)
                    .context("KV position overflow")?,
            );
        }
        self.prepare_capacity(sequences, max_len).await
    }
    pub async fn prepare_capacity(&self, sequences: &[KvSequence<'_>], max_len: u32) -> Result<PagedBatch> {
        PagedBatch::new(
            sequences,
            self.block_count,
            self.block_size,
            max_len,
            flash::tile_rows(self.dim as usize),
            &self.device,
        )
        .await
    }
    fn validate_batch(&self, layer: usize, batch: &PagedBatch) -> Result<()> {
        batch.require_ready()?;
        ensure!(
            layer < self.layers
                && batch.block_count == self.block_count
                && batch.block_size == self.block_size
                && batch
                    .flash
                    .as_ref()
                    .is_some_and(|flash| flash.rows == flash::tile_rows(self.dim as usize)),
            "TurboQuant KV batch/layout mismatch"
        );
        ensure!(
            batch.tables.device().same_device(&self.device.as_ref()),
            "KV metadata belongs to a different device"
        );
        Ok(())
    }
    fn projection(&self, value: &Tensor, tokens: usize, heads: usize) -> Result<()> {
        ensure!(
            value.layout().dims().eq([tokens, heads, self.dim as usize])
                && value.dtype() == DType::BF16
                && value.quantization().is_none()
                && value.device().same_device(&self.device.as_ref()),
            "TurboQuant projections require matching local BF16 [tokens,heads,dim] storage"
        );
        Ok(())
    }
    /// Encode only new rows. Callers must not overwrite committed shared prefixes;
    /// failure can leave provisional writes, just as with the dense paged cache.
    pub async fn append_kv(&mut self, layer: usize, batch: &PagedBatch, key: &Tensor, value: &Tensor) -> Result<()> {
        self.validate_batch(layer, batch)?;
        for input in [key, value] {
            self.projection(input, batch.tokens, self.heads as usize)?;
        }
        let vectors = self.capacity * self.heads as usize;
        let bytes = self.regions[0] + self.regions[1];
        let offsets = [layer * bytes, layer * bytes + self.regions[0]];
        let norm_offsets = [layer * 2 * vectors, (layer * 2 + 1) * vectors];
        let strides = [
            std::array::from_fn(|axis| key.layout().stride(axis) as u64),
            std::array::from_fn(|axis| value.layout().stride(axis) as u64),
        ];
        let tokens = u32::try_from(batch.tokens)?;
        let code_parts = std::array::from_fn::<_, 2, _>(|part| {
            (
                offsets[part],
                self.heads as usize * (self.dim as usize * self.bits[part] as usize).div_ceil(8),
            )
        });
        let norm_parts = norm_offsets.map(|base| (base * 4, self.heads as usize * 4));
        let writes = [
            (0, batch.append_ranges(&code_parts, false)?),
            (1, batch.append_ranges(&norm_parts, false)?),
        ];
        // SAFETY: `append_kv` matched BF16 K/V to [tokens, heads, dim]; slots are unique and below capacity
        // (`BatchMetadata::new`), offsets select this layer's code/norm regions, and `write_into` rejects destination
        // aliasing.
        unsafe {
            Kernel::new(&self.device, &MODULE, &clumsy_turboquant_append::TYPED)
                .write_ranges(&writes)
                .write_into(
                    &[key, value, &batch.slots, &self.parameters[0], &self.parameters[1]],
                    &mut [&mut self.codes, &mut self.norms],
                    &[],
                    &(),
                    |input, output, _| {
                        let codes = Global::new_mut(output[0].dense::<u8>()?);
                        let norms = Global::new_mut(output[1].dense::<f32>()?);
                        Ok(AppendArgs {
                            input: [Global::new(input[0].dense()?), Global::new(input[1].dense()?)],
                            codes: offsets.map(|offset| codes.offset_elements(offset)),
                            norms: norm_offsets.map(|offset| norms.offset_elements(offset)),
                            parameters: [Global::new(input[3].dense()?), Global::new(input[4].dense()?)],
                            slots: Global::new(input[2].dense()?),
                            strides,
                            bits: self.bits.map(u32::from),
                            tokens,
                            heads: self.heads,
                            dim: self.dim,
                        })
                    },
                )
                .await?;
        }
        Ok(())
    }
    /// Append KV, then attend with the [attention-scale contract](crate::paged#attention-scale).
    /// Failure may leave provisional KV writes.
    pub async fn append_attention(
        &mut self,
        layer: usize,
        batch: &PagedBatch,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        scale: f32,
    ) -> Result<Tensor> {
        self.append_kv(layer, batch, key, value).await?;
        self.attention(layer, batch, query, scale, None).await
    }
    /// Attend directly to encoded pages. Uninitialized/masked slots are never
    /// decoded. A positive window includes the current query position.
    /// `scale` follows the [attention-scale contract](crate::paged#attention-scale).
    pub async fn attention(
        &self,
        layer: usize,
        batch: &PagedBatch,
        query: &Tensor,
        scale: f32,
        window: Option<u32>,
    ) -> Result<Tensor> {
        super::validate_attention_scale(scale)?;
        self.validate_batch(layer, batch)?;
        ensure!(query.layout().rank() == 3, "KV query must have rank three");
        let heads = u32::try_from(query.layout().dim(1))?;
        ensure!(
            heads > 0 && heads.is_multiple_of(self.heads) && window != Some(0),
            "invalid KV grouping or window"
        );
        self.projection(query, batch.tokens, heads as usize)?;
        let rotated = self
            .transform::<BF16, f32>(
                query,
                &self.parameters[0],
                [&clumsy_turboquant_query::TYPED, &clumsy_turboquant_query_tiled::TYPED],
            )
            .await?;
        let vectors = self.capacity * self.heads as usize;
        let codes = self
            .codes
            .narrow(0, layer, 1)?
            .reshape(&[self.regions[0] + self.regions[1]])?;
        let norms = self.norms.narrow(0, layer, 1)?.reshape(&[2 * vectors])?;
        let key = codes.narrow(0, 0, self.regions[0])?;
        let value = codes.narrow(0, self.regions[0], self.regions[1])?;
        let knorm = norms.narrow(0, 0, vectors)?;
        let vnorm = norms.narrow(0, vectors, vectors)?;
        let inputs = [&key, &knorm, &self.parameters[0], &value, &vnorm, &self.parameters[1]];
        let (basis, _) = flash_attention_from::<f32, Source>(
            &self.device,
            &inputs,
            |input| {
                let source = |part: usize| -> Result<Source> {
                    Ok(Source {
                        codes: Global::new(input[3 * part].dense()?),
                        norms: Global::new(input[3 * part + 1].dense()?),
                        centroids: Global::new(input[3 * part + 2].dense()?)
                            .offset_elements(self.dim as usize * self.dim as usize),
                        bits: u32::from(self.bits[part]),
                    })
                };
                Ok(([source(0)?, source(1)?], [[0; 3]; 2]))
            },
            batch,
            &rotated,
            heads,
            self.heads,
            self.dim,
            self.block_size,
            scale,
            window,
            false,
            true,
        )
        .await?;
        self.transform::<f32, BF16>(
            &basis,
            &self.parameters[1],
            [&clumsy_turboquant_output::TYPED, &clumsy_turboquant_output_tiled::TYPED],
        )
        .await
    }
    async fn transform<I: TensorElement, O: TensorElement>(
        &self,
        input: &Tensor,
        parameters: &Tensor,
        entries: [&clumsy_compute::TypedKernel<TransformArgs<I, O>>; 2],
    ) -> Result<Tensor> {
        let shape = [input.layout().dim(0), input.layout().dim(1), self.dim as usize];
        let output = ValueSpec::dense::<O>(&shape, self.device.clone())?;
        let tiled = match &self.device {
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => {
                clumsy_kernels::nn::paged::turboquant::prefer_tiled_transform(
                    input.numel() as u64,
                    self.dim,
                    device.gpu(),
                ) && device.with_module(&MODULE, |runtime| Ok(*runtime.image_fact::<TiledRotation>()?))?
            }
            _ => false,
        };
        let entry = entries[usize::from(tiled)];
        // SAFETY: both callers pass the entry matching I/O; `input` is [tokens, heads, dim] (`projection` or the FA2
        // result), `parameters` starts with the dim x dim rotation, and the kernel writes all `len` output values.
        let [output] = unsafe {
            Kernel::new(&self.device, &MODULE, entry)
                .allocate(&[input, parameters], [output], &[], &(), |values, output, _| {
                    Ok(TransformArgs {
                        input: Global::new(values[0].dense()?),
                        rotation: Global::new(values[1].dense()?),
                        output: Global::new_mut(output[0].dense()?),
                        strides: std::array::from_fn(|axis| input.layout().stride(axis) as u64),
                        len: input.numel() as u64,
                        heads: u32::try_from(shape[1])?,
                        dim: self.dim,
                    })
                })
                .await?
        };
        Ok(output)
    }
}
