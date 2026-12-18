//! GGML Q8_0 pages. Each slot/head contains consecutive 32-value blocks;
//! partial blocks are zero-padded. FA2 decodes only visible shared-memory tiles.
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
    TensorMut,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::memory::{
    Global,
    Memory,
};
use clumsy_kernels::nn::paged::{
    flash,
    q8::{
        AppendArgs,
        Source,
        clumsy_q8_kv_append,
    },
};

/// Inference-only GGML Q8_0 K/V storage, accepting BF16 model projections.
/// Every 32 values use one F16 scale and 32 signed bytes. Decode rounds to BF16
/// at the existing FA2 matrix-operand boundary; no dense history is allocated.
/// Page ownership/publication follows PagedKv; no training VJP is supplied.
pub struct Q8PagedKv {
    slab: TensorMut,
    layers: usize,
    region: usize,
    block_count: u32,
    block_size: u32,
    heads: u32,
    dim: u32,
    device: Device,
}
impl super::PagedEncoding for Q8PagedKv {
    fn encoded_layout(&self) -> super::EncodedLayout {
        super::EncodedLayout::new(
            super::EncodedCodec::Q8,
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
        ensure!(layer < self.layers, "invalid Q8 history layer");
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
            layer < self.layers && part < 2 && bytes.dtype() == DType::U8,
            "invalid Q8 encoded range"
        );
        ensure!(
            bytes.device().same_device(&self.device.as_ref()),
            "encoded destination device mismatch"
        );
        let width = self.heads as usize * (self.dim as usize).div_ceil(32) * 34;
        ensure!(bytes.numel().is_multiple_of(width), "invalid Q8 encoded extent");
        let offset = offset.checked_mul(width).context("Q8 encoded offset overflow")?;
        ensure!(
            offset.checked_add(bytes.numel()).is_some_and(|end| end <= self.region),
            "Q8 encoded range exceeds part"
        );
        self.slab
            .set_region(&[layer, part, offset], &bytes.reshape(&[1, 1, bytes.numel()])?)
            .await
    }
}
impl Q8PagedKv {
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
            "invalid Q8_0 KV dimensions (FA2 head dim is 1..=512)"
        );
        let capacity = block_count
            .checked_mul(block_size)
            .context("KV slot capacity overflow")? as usize;
        let region = capacity
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(dim.div_ceil(32) * 34))
            .context("Q8_0 KV byte extent overflow")?;
        Ok(Self {
            slab: TensorMut::full(0u8, &[layers, 2, region], device).await?,
            layers,
            region,
            block_count,
            block_size,
            heads: u32::try_from(heads)?,
            dim: u32::try_from(dim)?,
            device: device.clone(),
        })
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    /// Read-only alias for packed Q8_0 bytes, not decoded history.
    pub fn storage(&self) -> Tensor {
        self.slab.to_tensor()
    }
    /// Copy a logical range as exact Q8_0 bytes, including scales and padding.
    /// Each returned tensor is U8 [tokens, heads, ceil(dim / 32) * 34].
    /// This is an owned gather, not a slab alias or a decoded BF16 history.
    pub async fn read_packed_history(
        &self,
        layer: usize,
        blocks: &[u32],
        start: usize,
        count: usize,
    ) -> Result<[Tensor; 2]> {
        let slots = self.history_slots(layer, blocks, start, count)?;
        let indices = Tensor::from_slice_on(&slots, &[slots.len()], &self.device).await?;
        let width = (self.dim as usize).div_ceil(32) * 34;
        let capacity = self.block_count as usize * self.block_size as usize;
        let region = self
            .slab
            .narrow(0, layer, 1)?
            .reshape(&[2, capacity, self.heads as usize, width])?;
        // SAFETY: history_slots checks every physical page, so indices are below capacity.
        let values = unsafe { region.index_select_unchecked(&indices, 1).await? };
        let shape = [count, self.heads as usize, width];
        Ok([
            values.narrow(0, 0, 1)?.reshape(&shape)?,
            values.narrow(0, 1, 1)?.reshape(&shape)?,
        ])
    }
    /// Restore exact encoded rows into caller-owned private page leases.
    /// No decoding or requantization occurs. Failure may leave provisional bytes;
    /// the caller publishes its page table only after the complete restore succeeds.
    pub async fn write_packed_history(
        &mut self,
        layer: usize,
        blocks: &[u32],
        start: usize,
        values: [&Tensor; 2],
    ) -> Result<()> {
        ensure!(
            values.iter().all(|v| v.layout().rank() == 3),
            "Q8 history requires rank-three byte rows"
        );
        let count = values[0].layout().dim(0);
        self.history_slots(layer, blocks, start, count)?;
        let width = (self.dim as usize).div_ceil(32) * 34;
        for value in values {
            ensure!(
                value.layout().dims().eq([count, self.heads as usize, width])
                    && value.dtype() == DType::U8
                    && value.quantization().is_none()
                    && value.device().same_device(&self.device.as_ref()),
                "Q8 history representation or owner mismatch"
            );
        }
        let row_bytes = self.heads as usize * width;
        let mut offset = 0;
        while offset < count {
            let position = start + offset;
            let within = position % self.block_size as usize;
            let rows = (count - offset).min(self.block_size as usize - within);
            let slot = blocks[position / self.block_size as usize] as usize * self.block_size as usize + within;
            for (part, value) in values.into_iter().enumerate() {
                let source = value.narrow(0, offset, rows)?.reshape(&[1, 1, rows * row_bytes])?;
                self.slab.set_region(&[layer, part, slot * row_bytes], &source).await?;
            }
            offset += rows;
        }
        Ok(())
    }
    fn history_slots(&self, layer: usize, blocks: &[u32], start: usize, count: usize) -> Result<Vec<u32>> {
        let end = start.checked_add(count).context("Q8 history range overflow")?;
        ensure!(
            layer < self.layers && end.div_ceil(self.block_size as usize) <= blocks.len(),
            "Q8 history range is outside its page table"
        );
        let mut slots = Vec::with_capacity(count);
        for position in start..end {
            let block = blocks[position / self.block_size as usize];
            ensure!(block < self.block_count, "Q8 history block is outside its slab");
            slots.push(block * self.block_size + (position % self.block_size as usize) as u32);
        }
        Ok(slots)
    }
    pub async fn copy_page(&mut self, source: u32, destination: u32) -> Result<()> {
        ensure!(
            source < self.block_count && destination < self.block_count && source != destination,
            "invalid Q8 KV page copy"
        );
        let bytes = self.region / self.block_count as usize;
        for layer in 0..self.layers {
            for part in 0..2 {
                let page = self
                    .slab
                    .narrow(0, layer, 1)?
                    .narrow(1, part, 1)?
                    .narrow(2, source as usize * bytes, bytes)?
                    .copy()
                    .await?;
                self.slab
                    .set_region(&[layer, part, destination as usize * bytes], &page)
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
            "Q8_0 KV batch/layout mismatch"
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
            "Q8_0 projections require matching local BF16 [tokens,heads,dim] storage"
        );
        Ok(())
    }
    /// Encode new rows only. Slots must be private writable tails; failure may
    /// leave provisional writes, just as with the dense paged cache.
    pub async fn append_kv(&mut self, layer: usize, batch: &PagedBatch, key: &Tensor, value: &Tensor) -> Result<()> {
        self.validate_batch(layer, batch)?;
        for input in [key, value] {
            self.projection(input, batch.tokens, self.heads as usize)?;
        }
        let offsets = [2 * layer * self.region, (2 * layer + 1) * self.region];
        let strides = [
            std::array::from_fn(|axis| key.layout().stride(axis) as u64),
            std::array::from_fn(|axis| value.layout().stride(axis) as u64),
        ];
        let tokens = u32::try_from(batch.tokens)?;
        let width = self.heads as usize * (self.dim as usize).div_ceil(32) * 34;
        let writes = [(0, batch.append_ranges(&offsets.map(|base| (base, width)), false)?)];
        // SAFETY: `append_kv` matched BF16 K/V to [tokens, heads, dim]; slots are unique and below capacity
        // (`BatchMetadata::new`), each part's region covers every slot/head block, and `write_into` rejects slab/input
        // aliasing.
        unsafe {
            Kernel::new(&self.device, &MODULE, &clumsy_q8_kv_append::TYPED)
                .write_ranges(&writes)
                .write_into(
                    &[key, value, &batch.slots],
                    &mut [&mut self.slab],
                    &[],
                    &(),
                    |input, output, _| {
                        let cache = Global::new_mut(output[0].dense::<u8>()?);
                        Ok(AppendArgs {
                            input: [Global::new(input[0].dense()?), Global::new(input[1].dense()?)],
                            cache: offsets.map(|offset| cache.offset_elements(offset)),
                            slots: Global::new(input[2].dense()?),
                            strides,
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
    /// Attend directly to visible encoded pages, using the dense BF16 FA2 math.
    /// A positive window includes the current query position.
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
        let bytes = self.slab.narrow(0, layer, 1)?.reshape(&[2 * self.region])?;
        let key = bytes.narrow(0, 0, self.region)?;
        let value = bytes.narrow(0, self.region, self.region)?;
        let (output, _) = flash_attention_from::<BF16, Source>(
            &self.device,
            &[&key, &value],
            |input| {
                Ok((
                    [
                        Source {
                            blocks: Global::new(input[0].dense()?),
                        },
                        Source {
                            blocks: Global::new(input[1].dense()?),
                        },
                    ],
                    [[0; 3]; 2],
                ))
            },
            batch,
            query,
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
        Ok(output)
    }
}
