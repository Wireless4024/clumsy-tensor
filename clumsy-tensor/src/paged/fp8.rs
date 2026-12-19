//! Page-scaled FP8 storage and direct matrix attention, sharing the dense launch
//! and output owners. Decode scales are metadata, not trainable parameters.
use super::*;
use crate::QuantizedFormat;
use clumsy_compute::{
    encoding::{
        ScaledF8E4M3FN,
        ScaledF8E5M2,
    },
    memory::Memory,
};
use clumsy_kernels::nn::paged::flash::fp8::{
    self as kernel,
    Args,
    Source,
};
use clumsy_kernels::nn::paged::fp8::{
    AppendArgs,
    Input as Projection,
    clumsy_fp8_kv_append,
};
mod training;
#[derive(Clone, Copy)]
struct Options {
    kv_heads: u32,
    page_bytes: usize,
    scale: f32,
    window: Option<u32>,
}

/// Independent fixed-header E4M3FN tensors for each physical page and operand.
/// Appends may rewrite the valid tail when its range grows: callers must first
/// copy committed tails into private provisional pages, publishing their tables
/// only after the whole model step succeeds. Completed prefix pages are immutable.
pub struct Fp8PagedKv {
    slab: TensorMut,
    layers: usize,
    block_count: u32,
    block_size: u32,
    heads: u32,
    dim: u32,
    page_bytes: usize,
    device: Device,
    history: Vec<Vec<training::Producer>>,
}
impl super::PagedEncoding for Fp8PagedKv {
    fn encoded_layout(&self) -> super::EncodedLayout {
        super::EncodedLayout::new(
            super::EncodedCodec::Fp8,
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
        ensure!(
            layer < self.layers && self.history[layer].is_empty(),
            "encoded checkpoints require an inference history"
        );
        (0..2)
            .map(|part| super::encoded::byte_view(&self.slab.narrow(0, layer, 1)?.narrow(1, part, 1)?))
            .collect()
    }
    fn lease_encoded_destination(
        &mut self,
        layer: usize,
        part: usize,
        range: std::ops::Range<usize>,
    ) -> Result<crate::WriteRange> {
        let planes = self.encoded_planes(layer)?;
        let plane = planes.get(part).context("invalid encoded part")?;
        super::encoded::transfer::destination(&self.slab, plane, range)
    }
    async fn write_encoded_part(&mut self, layer: usize, part: usize, offset: usize, bytes: &Tensor) -> Result<()> {
        ensure!(
            layer < self.layers && part < 2 && self.history[layer].is_empty() && bytes.dtype() == DType::U8,
            "invalid FP8 encoded destination"
        );
        ensure!(
            bytes.numel().is_multiple_of(self.page_bytes),
            "incomplete encoded FP8 page"
        );
        ensure!(
            bytes.device().same_device(&self.device.as_ref()),
            "encoded destination device mismatch"
        );
        let pages = bytes.numel() / self.page_bytes;
        ensure!(
            offset
                .checked_add(pages)
                .is_some_and(|end| end <= self.block_count as usize),
            "FP8 encoded range exceeds part"
        );
        self.slab
            .set_region(
                &[layer, part, offset, 0],
                &bytes.reshape(&[1, 1, pages, self.page_bytes])?,
            )
            .await
    }
}
pub(super) fn validate_writers(sequences: &[KvSequence<'_>], size: u32) -> Result<()> {
    let mut pages = HashSet::new();
    for sequence in sequences {
        let end = sequence
            .position
            .checked_add(u32::try_from(sequence.count)?)
            .context("KV position overflow")?;
        for page in sequence.position / size..end.div_ceil(size) {
            let physical = *sequence.blocks.get(page as usize).context("invalid FP8 page table")?;
            ensure!(pages.insert(physical), "multiple FP8 writers address the same page");
        }
    }
    Ok(())
}
impl Fp8PagedKv {
    pub fn page_bytes(block_size: u32, heads: usize, dim: usize) -> Result<usize> {
        (block_size as usize)
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(dim))
            .and_then(|n| n.checked_add(31))
            .map(|n| n / 16 * 16)
            .context("FP8 page byte extent overflow")
    }
    pub async fn new(
        layers: usize,
        block_count: u32,
        block_size: u32,
        heads: usize,
        dim: usize,
        device: &Device,
    ) -> Result<Self> {
        ensure!(
            layers > 0 && block_count > 0 && block_size > 0 && heads > 0 && (1..=512).contains(&dim),
            "invalid FP8 KV dimensions"
        );
        block_count
            .checked_mul(block_size)
            .context("KV slot capacity overflow")?;
        let page_bytes = Self::page_bytes(block_size, heads, dim)?;
        Ok(Self {
            slab: TensorMut::full(0u8, &[layers, 2, block_count as usize, page_bytes], device).await?,
            layers,
            block_count,
            block_size,
            heads: u32::try_from(heads)?,
            dim: u32::try_from(dim)?,
            page_bytes,
            device: device.clone(),
            history: vec![Vec::new(); layers],
        })
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    /// Raw aligned headers/payloads, not a dense reconstruction of history.
    pub fn storage(&self) -> Tensor {
        self.slab.to_tensor()
    }
    pub fn history_bytes(&self, start: usize, end: usize) -> Result<u64> {
        ensure!(start <= end, "invalid FP8 history range");
        let pages = if start == end {
            0
        } else {
            end.div_ceil(self.block_size as usize) - start / self.block_size as usize
        };
        (pages as u64)
            .checked_mul(self.page_bytes as u64)
            .and_then(|n| n.checked_mul(2))
            .context("FP8 history byte overflow")
    }
    pub async fn prepare(&self, sequences: &[KvSequence<'_>]) -> Result<PagedBatch> {
        let max_len = sequences
            .iter()
            .map(|s| s.position.checked_add(u32::try_from(s.count).ok()?))
            .collect::<Option<Vec<_>>>()
            .context("KV position overflow")?
            .into_iter()
            .max()
            .unwrap_or(0);
        self.prepare_capacity(sequences, max_len).await
    }
    pub async fn prepare_capacity(&self, sequences: &[KvSequence<'_>], max_len: u32) -> Result<PagedBatch> {
        validate_writers(sequences, self.block_size)?;
        let mut batch = PagedBatch::new(
            sequences,
            self.block_count,
            self.block_size,
            max_len,
            flash::tile_rows(self.dim as usize),
            &self.device,
        )
        .await?;
        batch.exclusive_pages = true;
        Ok(batch)
    }
    fn validate_batch(&self, layer: usize, batch: &PagedBatch) -> Result<()> {
        batch.require_ready()?;
        ensure!(
            layer < self.layers
                && batch.exclusive_pages
                && batch.block_count == self.block_count
                && batch.block_size == self.block_size
                && batch
                    .flash
                    .as_ref()
                    .is_some_and(|f| f.rows == flash::tile_rows(self.dim as usize)),
            "FP8 KV batch/layout mismatch"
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
                && matches!(value.dtype(), DType::BF16 | DType::F32)
                && value.device().same_device(&self.device.as_ref()),
            "FP8 projections require local BF16/F32 logical [tokens,heads,dim] values"
        );
        ensure!(
            value
                .quantization()
                .is_none_or(|f| matches!(f, QuantizedFormat::ScaledF8E4M3FN | QuantizedFormat::ScaledF8E5M2)),
            "FP8 projections require dense or tensor-scaled FP8 storage"
        );
        Ok(())
    }
    /// Copy bytes and both independent scales for every layer into a leased
    /// provisional page. Source and destination must be distinct physical pages.
    pub async fn copy_page(&mut self, source: u32, destination: u32) -> Result<()> {
        ensure!(
            source < self.block_count && destination < self.block_count && source != destination,
            "invalid FP8 page copy"
        );
        for layer in 0..self.layers {
            for part in 0..2 {
                let page = self
                    .slab
                    .narrow(0, layer, 1)?
                    .narrow(1, part, 1)?
                    .narrow(2, source as usize, 1)?
                    .copy()
                    .await?;
                self.slab
                    .set_region(&[layer, part, destination as usize, 0], &page)
                    .await?;
            }
        }
        training::copy_page(self, source, destination);
        Ok(())
    }
    /// Fit only this append's page-local ranges. E4 inputs preserve bits when
    /// scales match; all other inputs convert directly into the page payload.
    pub async fn append_kv(&mut self, layer: usize, batch: &PagedBatch, key: &Tensor, value: &Tensor) -> Result<()> {
        self.validate_batch(layer, batch)?;
        for input in [key, value] {
            self.projection(input, batch.tokens, self.heads as usize)?;
        }
        let region = self.block_count as usize * self.page_bytes;
        let detached = [key.detach(), value.detach()];
        let writes = [(
            0,
            batch.append_ranges(
                &[
                    (layer * 2 * region, self.page_bytes),
                    ((layer * 2 + 1) * region, self.page_bytes),
                ],
                true,
            )?,
        )];
        // SAFETY: `validate_batch` requires exclusive pages (`validate_writers`), so each touched page gets one
        // increasing slot run below capacity; `projection` checked K/V, offsets select this layer's regions, and
        // `write_into` rejects aliasing.
        unsafe {
            Kernel::new(&self.device, &MODULE, &clumsy_fp8_kv_append::TYPED)
                .write_ranges(&writes)
                .write_into(
                    &[&detached[0], &detached[1], &batch.slots],
                    &mut [&mut self.slab],
                    &[],
                    &(),
                    |input, output, _| {
                        let cache = Global::new_mut(output[0].dense::<u8>()?);
                        Ok(AppendArgs {
                            input: [projection(&input[0], key)?, projection(&input[1], value)?],
                            cache: [
                                cache.offset_elements(layer * 2 * region),
                                cache.offset_elements((layer * 2 + 1) * region),
                            ],
                            slots: Global::new(input[2].dense()?),
                            page_bytes: self.page_bytes as u64,
                            tokens: u32::try_from(batch.tokens)?,
                            block_size: self.block_size,
                            heads: self.heads,
                            dim: self.dim,
                        })
                    },
                )
                .await?;
        }
        training::append(self, layer, batch, key, value).await?;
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
    /// Read dense BF16/F32 or scaled E4M3FN/E5M2 queries. E4M3FN views keep
    /// their payload and scale; other queries prepare an E4M3FN AbsMax encoding
    /// on the same device. Output rounds to BF16 and uses the query's dtype.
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
        let heads = query.layout().dim(1);
        self.projection(query, batch.tokens, heads)?;
        ensure!(
            heads > 0 && heads.is_multiple_of(self.heads as usize) && window != Some(0),
            "invalid FP8 KV grouping or window"
        );
        let region = self.block_count as usize * self.page_bytes;
        let bytes = self.slab.narrow(0, layer, 1)?.reshape(&[2 * region])?;
        let key = bytes.narrow(0, 0, region)?;
        let value = bytes.narrow(0, region, region)?;
        let options = Options {
            kv_heads: self.heads,
            page_bytes: self.page_bytes,
            scale,
            window,
        };
        if crate::autograd::recording() && (query.requires_grad() || !self.history[layer].is_empty()) {
            return training::paged(self, layer, batch, query, &key, &value, options).await;
        }
        let query_encoded = crate::quantized::fp8_to_e4(query).await?;
        attention(batch, &query_encoded, &key, &value, options, false)
            .await?
            .0
            .to_dtype(query.dtype())
            .await
    }
}
fn projection(input: &crate::operation::kernel::Input<'_>, tensor: &Tensor) -> Result<Projection> {
    let (data, scale, kind) = match tensor.quantization() {
        Some(QuantizedFormat::ScaledF8E4M3FN) => (
            input
                .encoded::<ScaledF8E4M3FN>()?
                .cast::<u8>()
                .wrapping_add(input.logical_offset()),
            input.encoded_parameters::<ScaledF8E4M3FN>()?.cast::<f32>(),
            2,
        ),
        Some(QuantizedFormat::ScaledF8E5M2) => (
            input
                .encoded::<ScaledF8E5M2>()?
                .cast::<u8>()
                .wrapping_add(input.logical_offset()),
            input.encoded_parameters::<ScaledF8E5M2>()?.cast::<f32>(),
            3,
        ),
        None if tensor.dtype() == DType::BF16 => (input.dense::<BF16>()?.cast::<u8>(), std::ptr::null(), 0),
        None if tensor.dtype() == DType::F32 => (input.dense::<f32>()?.cast::<u8>(), std::ptr::null(), 1),
        _ => anyhow::bail!("unsupported FP8 projection representation"),
    };
    Ok(Projection {
        data: Global::new(data),
        scale: Global::new(scale),
        kind,
        strides: std::array::from_fn(|i| tensor.layout().stride(i) as u64),
    })
}
pub(super) async fn sdpa(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    position: u32,
    scale: f32,
    window: Option<u32>,
) -> Result<Tensor> {
    super::validate_attention_scale(scale)?;
    ensure!(
        [query, key, value].iter().all(|v| v.layout().rank() == 3),
        "FP8 SDPA requires rank-three inputs"
    );
    ensure!(
        matches!(query.dtype(), DType::BF16 | DType::F32),
        "FP8 SDPA requires BF16/F32 logical queries"
    );
    let count = query.layout().dim(0);
    let heads = u32::try_from(query.layout().dim(1))?;
    let dim = u32::try_from(query.layout().dim(2))?;
    let length = u32::try_from(key.layout().dim(0))?;
    let kv_heads = u32::try_from(key.layout().dim(1))?;
    ensure!(
        count > 0
            && length > 0
            && heads > 0
            && kv_heads > 0
            && heads.is_multiple_of(kv_heads)
            && (1..=512).contains(&dim),
        "unsupported FP8 SDPA dimensions"
    );
    ensure!(
        key.layout().dim(2) == dim as usize && key.layout().dims().eq(value.layout().dims()),
        "FP8 SDPA K/V shape mismatch"
    );
    ensure!(
        [query, key, value].iter().all(|v| match v.quantization() {
            Some(QuantizedFormat::ScaledF8E4M3FN | QuantizedFormat::ScaledF8E5M2) => true,
            None => matches!(v.dtype(), DType::BF16 | DType::F32),
            _ => false,
        }),
        "FP8 SDPA requires dense BF16/F32 or scaled E4M3FN/E5M2 inputs"
    );
    ensure!(
        [key, value].iter().all(|v| v.device().same_device(&query.device())),
        "FP8 SDPA inputs belong to different devices"
    );
    ensure!(window != Some(0), "invalid FP8 SDPA window");
    let device = query.device().to_owned();
    let mut batch = PagedBatch::new(
        &[KvSequence {
            position,
            count,
            blocks: &[0],
        }],
        1,
        length,
        length,
        flash::tile_rows(dim as usize),
        &device,
    )
    .await?;
    batch.block_size = 0;
    let options = Options {
        kv_heads,
        page_bytes: 0,
        scale,
        window,
    };
    if crate::autograd::recording() && [query, key, value].iter().any(|v| v.requires_grad()) {
        return training::direct(&batch, query, key, value, options).await;
    }
    let q = crate::quantized::fp8_to_e4(query).await?;
    let k = crate::quantized::fp8_to_e4(key).await?;
    let v = crate::quantized::fp8_to_e4(value).await?;
    attention(&batch, &q, &k, &v, options, false)
        .await?
        .0
        .to_dtype(query.dtype())
        .await
}

fn arguments(
    input: &[crate::operation::kernel::Input<'_>],
    batch: &PagedBatch,
    [query, key, value]: [&Tensor; 3],
    options: Options,
) -> Result<Args> {
    let Options {
        kv_heads,
        page_bytes,
        scale,
        window,
    } = options;
    let heads = u32::try_from(query.layout().dim(1))?;
    let head_dim = u32::try_from(query.layout().dim(2))?;
    let metadata = batch.flash.as_ref().context("missing FP8 attention metadata")?;
    let source = |index: usize| -> Result<Source> {
        Ok(Source {
            bytes: Global::new(if page_bytes == 0 {
                input[index].encoded_parameters::<ScaledF8E4M3FN>()?.cast::<u8>()
            } else {
                input[index].dense::<u8>()?
            }),
            page_bytes: page_bytes as u64,
            offset: if page_bytes == 0 {
                input[index].logical_offset() as u64
            } else {
                0
            },
        })
    };
    let strides = |value: &Tensor| {
        if page_bytes == 0 {
            std::array::from_fn(|i| value.layout().stride(i) as u64)
        } else {
            [u64::from(kv_heads) * u64::from(head_dim), u64::from(head_dim), 1]
        }
    };
    Ok(Args {
        query_scale: Global::new(input[0].encoded_parameters::<ScaledF8E4M3FN>()?.cast::<f32>()),
        attention: FlashArgs {
            query: Global::new(
                input[0]
                    .encoded::<ScaledF8E4M3FN>()?
                    .cast::<crate::F8E4M3FN>()
                    .wrapping_add(input[0].logical_offset()),
            ),
            key: source(1)?,
            value: source(2)?,
            tables: Global::new(input[3].dense()?),
            tiles: Global::new(input[4].dense()?),
            output: Global::new_mut(std::ptr::null_mut()),
            partial: Global::new_mut(std::ptr::null_mut()),
            lse: Global::new_mut(std::ptr::null_mut()),
            query_strides: std::array::from_fn(|i| query.layout().stride(i) as u64),
            key_strides: strides(key),
            value_strides: strides(value),
            tokens: u32::try_from(batch.tokens)?,
            tile_count: u32::try_from(metadata.tiles.layout().dim(0))?,
            heads,
            kv_heads,
            dim: head_dim,
            block_size: batch.block_size,
            max_len: batch.max_len,
            splits: 1,
            grouped: u32::from(metadata.grouped),
            scale,
            causal: 1,
            window: window.unwrap_or(0),
        },
    })
}
async fn attention(
    batch: &PagedBatch,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: Options,
    save_lse: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let kv_heads = options.kv_heads;
    let device = query.device().to_owned();
    let heads = u32::try_from(query.layout().dim(1))?;
    let head_dim = u32::try_from(query.layout().dim(2))?;
    let dim = head_dim.next_power_of_two().max(32) as usize;
    let metadata = batch.flash.as_ref().context("missing FP8 attention metadata")?;
    let (split_slots, shared_limit) = match &device {
        Device::Cpu => (0, usize::MAX),
        #[cfg(feature = "dynamic")]
        Device::Dynamic(_) => anyhow::bail!("dynamic backend does not provide native FP8 attention"),
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => (
            device.gpu().compute_unit_count as usize * 2,
            device.gpu().shared_bytes_per_workgroup_optin,
        ),
        #[cfg(feature = "hip")]
        Device::Hip(device) => (
            device.gpu().compute_unit_count as usize * 2,
            device.gpu().shared_bytes_per_workgroup,
        ),
    };
    let (entry, _shared) =
        kernel::entry(dim, shared_limit).context("unsupported FP8 attention tile or insufficient shared memory")?;
    #[cfg(feature = "cuda")]
    if let Device::Cuda(device) = &device {
        device
            .set_max_dynamic_shared_bytes(&MODULE, entry, _shared)
            .map_err(|error| match error.downcast_ref::<clumsy_kernels::SymbolError>() {
                // An image for a processor without FP8 matrix instructions exports no FP8 attention.
                Some(clumsy_kernels::SymbolError::Missing { .. }) => error.context(
                    "the loaded CUDA image has no FP8 attention: it needs a processor with FP8 matrix instructions, sm_89 or later",
                ),
                _ => error,
            })?;
    }
    let rows = flash::tile_rows(dim);
    let tile_count = metadata.tiles.layout().dim(0);
    let work_heads = if metadata.grouped {
        kv_heads as usize * (heads / kv_heads).div_ceil(rows as u32) as usize
    } else {
        heads as usize
    };
    let splits = flash::num_splits(
        tile_count * work_heads,
        split_slots,
        (batch.max_len as usize).div_ceil(kernel::columns(dim)),
    );
    let packet = |input: &[crate::operation::kernel::Input<'_>], output, partial, lse| -> Result<Args> {
        let mut packet = arguments(input, batch, [query, key, value], options)?;
        packet.attention.output = Global::new_mut(output);
        packet.attention.partial = Global::new_mut(partial);
        packet.attention.lse = Global::new_mut(lse);
        packet.attention.splits = splits as u32;
        Ok(packet)
    };
    super::flash_outputs::<BF16, Global<BF16>, _>(
        &device,
        &[query, key, value, &batch.tables, &metadata.tiles],
        entry,
        batch,
        heads,
        head_dim,
        dim,
        splits,
        save_lse,
        &|| batch.read_parts(&[(1, key), (2, value)]),
        packet,
    )
    .await
}
