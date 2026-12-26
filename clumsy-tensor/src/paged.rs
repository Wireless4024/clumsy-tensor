//! Fixed BF16/F32 KV storage with direct, checked block-table attention. This module
//! owns physical addressing, not prefix lifetime, scheduling or cache validity.
//! Other cache representations can expose their own append/attention operation;
//! callers need not materialize a dense KV history to use this implementation.
//!
//! # Attention scale
//!
//! Dense and paged attention require a positive normal `scale`, at least
//! [`f32::MIN_POSITIVE`], whose F32 product with [`std::f32::consts::LOG2_E`]
//! remains finite. The online softmax multiplies masked logits, which are
//! negative infinity, by this scale in base two on the device. A zero or
//! negative factor turns them into NaN or positive infinity, and a subnormal one
//! does the same wherever a backend flushes subnormals to zero. This contract
//! also applies to the F32 compatibility cache. Invalid scales fail before
//! attention input conversion or dispatch, including tracked execution.
//! Append-and-attend calls may already have written provisional KV rows before
//! attention rejects a scale.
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
use clumsy_compute::memory::Global;
use clumsy_kernels::nn::paged::{
    AppendArgs,
    AttentionArgs,
    clumsy_kv_append_bf16,
    clumsy_kv_append_f32,
    clumsy_kv_append_native_bf16,
    clumsy_paged_av_f32,
    clumsy_paged_qk_f32,
    flash::{
        self,
        CombineArgs,
        FlashArgs,
    },
};
use std::collections::HashSet;
mod encoded;
mod footprint;
#[cfg(test)]
mod tests;
mod training;
pub use encoded::{
    EncodedCodec,
    EncodedExport,
    EncodedHistory,
    EncodedImport,
    EncodedLayout,
    EncodedParameters,
    EncodedRange,
    PagedEncoding,
    ParameterExport,
};
mod turboquant;
pub use turboquant::TurboQuantPagedKv;
mod fp8;
pub use fp8::Fp8PagedKv;
#[cfg(feature = "ggml")]
mod q8;
use clumsy_kernels::NN as MODULE;
#[cfg(feature = "ggml")]
pub use q8::Q8PagedKv;

#[inline]
fn validate_attention_scale(scale: f32) -> Result<()> {
    ensure!(
        scale.is_normal() && scale > 0.0 && (scale * std::f32::consts::LOG2_E).is_finite(),
        "attention scale must be a normal positive number with finite scale * LOG2_E, got {scale}"
    );
    Ok(())
}

/// Conservative inference capacity bound with unchanged attention split geometry.
/// Every end from `required_end` through the returned bound has the same pre-split
/// key-block count and capacity-dependent kernel branch. BF16 histories admit
/// both BF16 and F32 queries, so their bounds are intersected. Callers must also
/// cap this by their admitted context limit; physical page size is independent.
pub fn attention_capacity_limit(device: &Device, layout: EncodedLayout, required_end: u32) -> Result<u32> {
    ensure!(required_end > 0, "attention capacity needs a visible token");
    #[cfg(feature = "dynamic")]
    if layout.codec == EncodedCodec::Bf16 && matches!(device, Device::Dynamic(_)) {
        return Ok(required_end);
    }
    if layout.codec == EncodedCodec::F32 {
        return Ok(required_end);
    }
    let dim = u32::try_from(layout.dim)?
        .checked_next_power_of_two()
        .context("attention dimension overflow")?
        .max(32) as usize;
    let upper = |columns: usize| {
        (u64::from(required_end).div_ceil(columns as u64) * columns as u64).min(u64::from(u32::MAX)) as u32
    };
    if layout.codec == EncodedCodec::Fp8 {
        return Ok(upper(flash::fp8::columns(dim)));
    }
    let (_, shared_limit) = flash_device_limits(device)?;
    let mut limit = upper(flash_columns(dim, true, false, shared_limit)?);
    if layout.codec == EncodedCodec::Bf16 {
        limit = limit.min(upper(flash_columns(dim, false, false, shared_limit)?));
    }
    if short_flash_keys(device, dim, required_end) {
        limit = limit.min(64);
    }
    Ok(limit)
}

/// One lane's committed position and new query count. The caller owns validity:
/// earlier mapped slots contain KV for this exact sequence/model, and new slots
/// are private writable tails, not prefixes still used by another request.
pub struct KvSequence<'a> {
    pub position: u32,
    pub count: usize,
    pub blocks: &'a [u32],
}
/// Checked device metadata, shared by every layer in one packed model invocation.
pub struct PagedBatch {
    metadata: TensorMut,
    tables: Tensor,
    queries: Tensor,
    slots: Tensor,
    flash: Option<FlashBatch>,
    tokens: usize,
    max_len: u32,
    block_count: u32,
    block_size: u32,
    exclusive_pages: bool,
    slots_host: Vec<u32>,
    tables_host: Vec<u32>,
    ready: bool,
}
struct FlashBatch {
    tiles: Tensor,
    groups: Tensor,
    grouped: bool,
    rows: usize,
    causal: bool,
    padding_mask: bool,
    selection: Option<FlashSelection>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FlashSelection {
    rows: usize,
    columns: usize,
    splits: usize,
}
struct BatchMetadata {
    tables: Vec<u32>,
    queries: Vec<u32>,
    slots: Vec<u32>,
    tiles: Vec<u32>,
    groups: Vec<u32>,
}
impl BatchMetadata {
    fn parts(&self) -> [&[u32]; 5] {
        [&self.tables, &self.queries, &self.slots, &self.tiles, &self.groups]
    }
    fn offsets(lengths: [usize; 5]) -> Result<[usize; 6]> {
        let mut offsets = [0usize; 6];
        for (index, length) in lengths.into_iter().enumerate() {
            offsets[index + 1] = offsets[index]
                .checked_add(length)
                .and_then(|end| end.checked_next_multiple_of(4))
                .context("KV metadata extent overflow")?;
        }
        Ok(offsets)
    }
    fn pack(&self) -> Result<Box<[u32]>> {
        let parts = self.parts();
        let offsets = Self::offsets(parts.map(<[u32]>::len))?;
        // Preserve 16-byte alignment for each view and initialize its padding.
        let mut packed = vec![0u32; offsets[5]].into_boxed_slice();
        for (index, part) in parts.into_iter().enumerate() {
            packed[offsets[index]..offsets[index] + part.len()].copy_from_slice(part);
        }
        Ok(packed)
    }
    fn views(metadata: &Tensor, lengths: [usize; 5]) -> Result<[Tensor; 5]> {
        let offsets = Self::offsets(lengths)?;
        ensure!(
            metadata.dtype() == DType::U32 && metadata.numel() == offsets[5],
            "KV packed metadata extent mismatch"
        );
        let view = |index: usize, shape: &[usize]| metadata.narrow(0, offsets[index], lengths[index])?.reshape(shape);
        Ok([
            view(0, &[lengths[0]])?,
            view(1, &[lengths[1] / 2, 2])?,
            view(2, &[lengths[2]])?,
            view(3, &[lengths[3] / 6, 6])?,
            view(4, &[lengths[4] / 2, 2])?,
        ])
    }
    async fn upload(&self, device: &Device) -> Result<(TensorMut, [Tensor; 5])> {
        let packed = self.pack()?;
        let metadata = TensorMut::from_slice_on(&packed, &[packed.len()], device).await?;
        let views = Self::views(&metadata, self.parts().map(<[u32]>::len))?;
        Ok((metadata, views))
    }
    fn new(sequences: &[KvSequence<'_>], block_count: u32, block_size: u32, max_len: u32, rows: usize) -> Result<Self> {
        ensure!(!sequences.is_empty() && max_len > 0, "KV batch must contain a sequence");
        let mut tables = Vec::new();
        let mut queries = Vec::new();
        let mut slots = Vec::new();
        let mut writers = HashSet::new();
        let mut tiles = Vec::new();
        let mut groups = Vec::new();
        for sequence in sequences {
            ensure!(sequence.count > 0, "KV sequence needs a query");
            let end = sequence
                .position
                .checked_add(u32::try_from(sequence.count)?)
                .context("KV position overflow")?;
            ensure!(end <= max_len, "KV sequence exceeds prepared attention capacity");
            let blocks = end.div_ceil(block_size) as usize;
            ensure!(
                sequence.blocks.len() >= blocks && sequence.blocks[..blocks].iter().all(|&block| block < block_count),
                "invalid KV block table"
            );
            let table = u32::try_from(tables.len())?;
            tables.extend_from_slice(&sequence.blocks[..blocks]);
            tables.resize(table as usize + max_len.div_ceil(block_size) as usize, u32::MAX);
            if rows > 0 {
                let first_tile = u32::try_from(tiles.len() / 6)?;
                let token = u32::try_from(slots.len())?;
                for start in (0..sequence.count).step_by(rows) {
                    tiles.extend_from_slice(&[
                        token
                            .checked_add(u32::try_from(start)?)
                            .context("KV token index overflow")?,
                        (sequence.count - start).min(rows) as u32,
                        table,
                        sequence.position + start as u32,
                        0,
                        end,
                    ]);
                }
                groups.extend_from_slice(&[first_tile, u32::try_from(tiles.len() / 6)?]);
            }
            for position in sequence.position..end {
                let slot = sequence.blocks[(position / block_size) as usize] * block_size + position % block_size;
                ensure!(writers.insert(slot), "multiple KV writers address the same slot");
                queries.extend_from_slice(&[table, position]);
                slots.push(slot);
            }
        }
        Ok(Self {
            tables,
            queries,
            slots,
            tiles,
            groups,
        })
    }
}
impl PagedBatch {
    async fn new(
        sequences: &[KvSequence<'_>],
        block_count: u32,
        block_size: u32,
        max_len: u32,
        rows: usize,
        device: &Device,
    ) -> Result<Self> {
        let metadata = BatchMetadata::new(sequences, block_count, block_size, max_len, rows)?;
        let tokens = metadata.slots.len();
        let (backing, [tables, queries, slots, tiles, groups]) = metadata.upload(device).await?;
        Ok(Self {
            metadata: backing,
            tables,
            queries,
            slots,
            flash: if rows > 0 {
                Some(FlashBatch {
                    tiles,
                    groups,
                    grouped: sequences.iter().all(|s| s.count == 1),
                    rows,
                    causal: true,
                    padding_mask: false,
                    selection: None,
                })
            } else {
                None
            },
            tokens,
            max_len,
            block_count,
            block_size,
            exclusive_pages: false,
            slots_host: metadata.slots,
            tables_host: metadata.tables,
            ready: true,
        })
    }
    pub fn token_count(&self) -> usize {
        self.tokens
    }
    pub fn max_len(&self) -> u32 {
        self.max_len
    }
    /// Update values without changing any captured address, shape or launch bound.
    /// Query count and lane count must match; positions and physical IDs may change.
    /// One packed upload updates all arrays. A successful await publishes both
    /// device arrays and host page footprints.
    /// After an error or cancellation during mutation, retry update successfully
    /// before append, attention or snapshot can use this batch. Validation errors
    /// in sequence/shape validation leave an already-ready batch usable.
    pub async fn update(&mut self, sequences: &[KvSequence<'_>]) -> Result<()> {
        if self.exclusive_pages {
            fp8::validate_writers(sequences, self.block_size)?;
        }
        let metadata = BatchMetadata::new(
            sequences,
            self.block_count,
            self.block_size,
            self.max_len,
            self.flash.as_ref().map_or(0, |flash| flash.rows),
        )?;
        ensure!(
            metadata.slots.len() == self.tokens && metadata.tables.len() == self.tables.numel(),
            "KV prepared batch shape changed"
        );
        if let Some(flash) = &mut self.flash {
            ensure!(
                metadata.tiles.len() == flash.tiles.numel()
                    && metadata.groups.len() == flash.groups.numel()
                    && flash.grouped == sequences.iter().all(|s| s.count == 1),
                "KV prepared attention tiles changed"
            );
        }
        let packed = metadata.pack()?;
        // Host mirrors authorize KV slab accesses. A cancelled completion may
        // finish device writes without reaching publication, so no consumer may
        // use those footprints until a complete retry repairs the batch.
        self.ready = false;
        self.metadata.set_slice(&packed).await?;
        self.slots_host = metadata.slots;
        self.tables_host = metadata.tables;
        self.ready = true;
        Ok(())
    }
    fn require_ready(&self) -> Result<()> {
        ensure!(
            self.ready,
            "KV batch update did not complete; update the batch again before use"
        );
        Ok(())
    }
    async fn snapshot(&self) -> Result<Self> {
        self.require_ready()?;
        let flash = self.flash.as_ref().context("missing attention metadata")?;
        let metadata = TensorMut::copy(&self.metadata).await?;
        let [tables, queries, slots, tiles, groups] = BatchMetadata::views(
            &metadata,
            [
                self.tables.numel(),
                self.queries.numel(),
                self.slots.numel(),
                flash.tiles.numel(),
                flash.groups.numel(),
            ],
        )?;
        Ok(Self {
            metadata,
            tables,
            queries,
            slots,
            flash: Some(FlashBatch {
                tiles,
                groups,
                grouped: flash.grouped,
                rows: flash.rows,
                causal: flash.causal,
                padding_mask: flash.padding_mask,
                selection: flash.selection,
            }),
            tokens: self.tokens,
            max_len: self.max_len,
            block_count: self.block_count,
            block_size: self.block_size,
            exclusive_pages: self.exclusive_pages,
            slots_host: self.slots_host.clone(),
            tables_host: self.tables_host.clone(),
            ready: true,
        })
    }

    /// Dense full attention has independent query and key extents. These maps
    /// describe reads only; they must never be used to append into a KV cache.
    async fn noncausal(count: usize, length: u32, rows: usize, device: &Device) -> Result<Self> {
        let count_u32 = u32::try_from(count)?;
        let mut tiles = Vec::new();
        for start in (0..count).step_by(rows) {
            tiles.extend_from_slice(&[
                start as u32,
                (count - start).min(rows) as u32,
                0,
                start as u32,
                0,
                length,
            ]);
        }
        let slots = (0..count_u32).collect::<Vec<_>>();
        let queries = slots.iter().flat_map(|&position| [0, position]).collect::<Vec<_>>();
        let groups = if tiles.is_empty() {
            Vec::new()
        } else {
            vec![0u32, u32::try_from(tiles.len() / 6)?]
        };
        let metadata = BatchMetadata {
            tables: vec![0],
            queries,
            slots,
            tiles,
            groups,
        };
        let (backing, [tables, queries, slots, tiles, groups]) = metadata.upload(device).await?;
        Ok(Self {
            metadata: backing,
            tables,
            queries,
            slots,
            flash: Some(FlashBatch {
                tiles,
                groups,
                grouped: count == 1,
                rows,
                causal: false,
                padding_mask: false,
                selection: None,
            }),
            tokens: count,
            max_len: length,
            block_count: 1,
            block_size: 0,
            exclusive_pages: false,
            slots_host: metadata.slots,
            tables_host: metadata.tables,
            ready: true,
        })
    }
}
/// One allocation for every layer's keys and values. Its storage identity and
/// physical capacity never change; only newly assigned slots may be overwritten.
/// BF16 storage uses FA2 with BF16 matrix operands, F32 accumulation and BF16
/// output rounding. F32 storage retains the explicit compatibility/reference path.
/// This is a stock dense cache, not a decoder-wide representation contract.
pub struct PagedKv<const BF16_STORAGE: bool> {
    slab: TensorMut,
    layers: usize,
    block_count: u32,
    block_size: u32,
    capacity: usize,
    heads: u32,
    dim: u32,
    device: Device,
    history: Vec<Option<[Tensor; 2]>>,
}
pub type F32PagedKv = PagedKv<false>;
pub type Bf16PagedKv = PagedKv<true>;
impl<const BF16_STORAGE: bool> PagedKv<BF16_STORAGE> {
    pub async fn new(
        layers: usize,
        block_count: u32,
        block_size: u32,
        heads: usize,
        dim: usize,
        device: &Device,
    ) -> Result<Self> {
        ensure!(
            layers > 0 && block_count > 0 && block_size > 0 && heads > 0 && dim > 0,
            "KV dimensions must be positive"
        );
        let capacity = block_count
            .checked_mul(block_size)
            .context("KV slot capacity overflow")? as usize;
        let heads = u32::try_from(heads)?;
        let dim = u32::try_from(dim)?;
        let shape = [layers, 2, capacity, heads as usize, dim as usize];
        let slab = if BF16_STORAGE {
            TensorMut::full(BF16::from_f32(0.0), &shape, device).await?
        } else {
            TensorMut::full(0f32, &shape, device).await?
        };
        Ok(Self {
            slab,
            layers,
            block_count,
            block_size,
            capacity,
            heads,
            dim,
            device: device.clone(),
            history: vec![None; layers],
        })
    }
    /// Read-only alias for diagnostics; no snapshot or new KV allocation is made.
    pub fn storage(&self) -> Tensor {
        self.slab.to_tensor()
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    /// Copy every layer's page into a distinct leased provisional page.
    pub async fn copy_page(&mut self, source: u32, destination: u32) -> Result<()> {
        ensure!(
            source < self.block_count && destination < self.block_count && source != destination,
            "invalid KV page copy"
        );
        for layer in 0..self.layers {
            for part in 0..2 {
                let page = self
                    .slab
                    .narrow(0, layer, 1)?
                    .narrow(1, part, 1)?
                    .narrow(2, source as usize * self.block_size as usize, self.block_size as usize)?
                    .copy()
                    .await?;
                self.slab
                    .set_region(
                        &[layer, part, destination as usize * self.block_size as usize, 0, 0],
                        &page,
                    )
                    .await?;
            }
        }
        training::copy_page(self, source, destination).await?;
        Ok(())
    }
    /// Read a logical range without exposing a writable slab alias. This is a
    /// transient device gather, also used when packing a lane for host transfer.
    pub async fn read_history(&self, layer: usize, blocks: &[u32], start: usize, count: usize) -> Result<[Tensor; 2]> {
        let slots = self.history_slots(layer, blocks, start, count)?;
        let indices = Tensor::from_slice_on(&slots, &[slots.len()], &self.device).await?;
        let region =
            self.slab
                .narrow(0, layer, 1)?
                .reshape(&[2, self.capacity, self.heads as usize, self.dim as usize])?;
        // All indices were checked against this slab above; gather K and V together.
        // SAFETY: `history_slots` emits `block * block_size + offset` with `block < block_count`, so every index is
        // below `capacity`, the length of dimension 1 of `region`.
        let values = unsafe { region.index_select_unchecked(&indices, 1).await? };
        let shape = [count, self.heads as usize, self.dim as usize];
        Ok([
            values.narrow(0, 0, 1)?.reshape(&shape)?,
            values.narrow(0, 1, 1)?.reshape(&shape)?,
        ])
    }
    /// Restore/append exact storage values. Callers own page leases and must not
    /// overwrite a committed prefix visible to another lane or in-flight reader.
    /// No arithmetic conversion or new persistent cache allocation is performed.
    pub async fn write_history(
        &mut self,
        layer: usize,
        blocks: &[u32],
        start: usize,
        values: [&Tensor; 2],
    ) -> Result<()> {
        ensure!(
            values.iter().all(|value| value.layout().rank() == 3),
            "KV history values must have shape [tokens,heads,dim]"
        );
        let count = values[0].layout().dim(0);
        self.history_slots(layer, blocks, start, count)?;
        for value in values {
            ensure!(
                value
                    .layout()
                    .dims()
                    .eq([count, self.heads as usize, self.dim as usize])
                    && value.dtype() == self.slab.dtype()
                    && value.device().same_device(&self.device.as_ref()),
                "KV history representation or owner mismatch"
            );
        }
        let mut offset = 0;
        while offset < count {
            let position = start + offset;
            let within = position % self.block_size as usize;
            let count = (count - offset).min(self.block_size as usize - within);
            let slot = blocks[position / self.block_size as usize] as usize * self.block_size as usize + within;
            for (part, value) in values.into_iter().enumerate() {
                let source =
                    value
                        .narrow(0, offset, count)?
                        .reshape(&[1, 1, count, self.heads as usize, self.dim as usize])?;
                self.slab.set_region(&[layer, part, slot, 0, 0], &source).await?;
            }
            offset += count;
        }
        Ok(())
    }
    fn history_slots(&self, layer: usize, blocks: &[u32], start: usize, count: usize) -> Result<Vec<u32>> {
        let end = start.checked_add(count).context("KV history range overflow")?;
        ensure!(
            layer < self.layers && end.div_ceil(self.block_size as usize) <= blocks.len(),
            "KV history range is outside its page table"
        );
        let mut slots = Vec::with_capacity(count);
        for position in start..end {
            let block = blocks[position / self.block_size as usize];
            ensure!(block < self.block_count, "KV history block is outside its slab");
            slots.push(block * self.block_size + (position % self.block_size as usize) as u32);
        }
        Ok(slots)
    }
    pub async fn prepare(&self, sequences: &[KvSequence<'_>]) -> Result<PagedBatch> {
        let mut max_len = 0;
        for sequence in sequences {
            let end = sequence
                .position
                .checked_add(u32::try_from(sequence.count)?)
                .context("KV position overflow")?;
            max_len = max_len.max(end);
        }
        self.prepare_capacity(sequences, max_len).await
    }
    /// Fix an attention extent for native replay. Positions above each query are
    /// masked by the same kernel, and never read their padded block-table entries.
    pub async fn prepare_capacity(&self, sequences: &[KvSequence<'_>], max_len: u32) -> Result<PagedBatch> {
        let rows = if BF16_STORAGE {
            flash::tile_rows(self.dim as usize)
        } else {
            0
        };
        PagedBatch::new(
            sequences,
            self.block_count,
            self.block_size,
            max_len,
            rows,
            &self.device,
        )
        .await
    }
    /// Append all new K/V rows in one launch, then attend directly through the
    /// block table. Q is `[tokens, query_heads, dim]`; K/V use KV heads. Readable
    /// strides are supported. Inputs/result share a dtype: BF16 or F32 for BF16
    /// cache, F32 for F32 cache. The result has Q's shape and is contiguous.
    /// Failure can leave provisional KV writes; the caller must not publish the
    /// new lengths until every model layer succeeds.
    /// Tracked BF16 calls retain graph-connected page versions and immutable
    /// metadata through backward, including prefixes from earlier tracked calls.
    /// This copies pages; inference without tracked history keeps fixed slabs.
    /// `scale` follows the [attention-scale contract](crate::paged#attention-scale).
    pub async fn append_attention(
        &mut self,
        layer: usize,
        batch: &PagedBatch,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        scale: f32,
    ) -> Result<Tensor> {
        ensure!(
            query.dtype() == key.dtype() && query.dtype() == value.dtype(),
            "KV projections require matching dtypes"
        );
        self.append_kv(layer, batch, key, value).await?;
        self.attention(layer, batch, query, scale, None).await
    }
    /// Write only the new rows described by this batch. K/V may have independent
    /// readable strides. Page ownership and publication remain caller-owned.
    pub async fn append_kv(&mut self, layer: usize, batch: &PagedBatch, key: &Tensor, value: &Tensor) -> Result<()> {
        batch.require_ready()?;
        ensure!(
            layer < self.layers
                && batch.block_count == self.block_count
                && batch.block_size == self.block_size
                && batch.flash.is_some() == BF16_STORAGE,
            "KV batch/layout mismatch"
        );
        ensure!(
            batch.tables.device().same_device(&self.device.as_ref()),
            "KV metadata belongs to a different device"
        );
        for operand in [key, value] {
            ensure!(
                operand
                    .layout()
                    .dims()
                    .eq([batch.tokens, self.heads as usize, self.dim as usize]),
                "KV projection shape mismatch"
            );
            ensure!(
                operand.dtype() == key.dtype()
                    && operand.quantization().is_none()
                    && operand.device().same_device(&self.device.as_ref()),
                "KV projections require matching local dense storage"
            );
        }
        ensure!(
            key.dtype() == DType::F32 || (BF16_STORAGE && key.dtype() == DType::BF16),
            "unsupported KV projection dtype"
        );
        if self.history[layer].is_some()
            || (crate::autograd::recording() && [key, value].iter().any(|v| v.requires_grad()))
        {
            ensure!(
                BF16_STORAGE && key.dtype() == DType::BF16,
                "paged backward requires BF16 projections and cache"
            );
            return training::append(self, layer, batch, key, value).await;
        }
        let region = self.capacity * self.heads as usize * self.dim as usize;
        let key_offset = layer * 2 * region;
        let value_offset = key_offset + region;
        if BF16_STORAGE {
            if key.dtype() == DType::BF16 {
                self.append(
                    &clumsy_kv_append_native_bf16::TYPED,
                    batch,
                    key,
                    value,
                    key_offset,
                    value_offset,
                )
                .await
            } else {
                self.append(
                    &clumsy_kv_append_bf16::TYPED,
                    batch,
                    key,
                    value,
                    key_offset,
                    value_offset,
                )
                .await
            }
        } else {
            self.append(
                &clumsy_kv_append_f32::TYPED,
                batch,
                key,
                value,
                key_offset,
                value_offset,
            )
            .await
        }
    }
    /// Read-only causal attention over initialized pages. `window` counts visible
    /// positions including the current query; None uses the complete prefix.
    /// A shared-KV consumer uses the producer's layer without appending again.
    /// `scale` follows the [attention-scale contract](crate::paged#attention-scale).
    pub async fn attention(
        &self,
        layer: usize,
        batch: &PagedBatch,
        query: &Tensor,
        scale: f32,
        window: Option<u32>,
    ) -> Result<Tensor> {
        validate_attention_scale(scale)?;
        batch.require_ready()?;
        ensure!(
            !BF16_STORAGE || self.dim <= 512,
            "BF16 FA2 supports head dimensions up to 512"
        );
        ensure!(
            window != Some(0) && (BF16_STORAGE || window.is_none()),
            "invalid window for the KV representation"
        );
        ensure!(
            layer < self.layers
                && batch.block_count == self.block_count
                && batch.block_size == self.block_size
                && batch.flash.is_some() == BF16_STORAGE,
            "KV batch/layout mismatch"
        );
        ensure!(
            query.layout().rank() == 3
                && query.layout().dim(0) == batch.tokens
                && query.layout().dim(2) == self.dim as usize,
            "KV query shape mismatch"
        );
        let heads = u32::try_from(query.layout().dim(1))?;
        ensure!(
            heads > 0 && heads.is_multiple_of(self.heads),
            "invalid KV head grouping"
        );
        ensure!(
            query.quantization().is_none() && query.device().same_device(&self.device.as_ref()),
            "KV query requires local dense storage"
        );
        ensure!(
            query.dtype() == DType::F32 || (BF16_STORAGE && query.dtype() == DType::BF16),
            "unsupported KV projection dtype"
        );
        ensure!(
            batch.tables.device().same_device(&self.device.as_ref()),
            "KV metadata belongs to a different device"
        );
        if self.history[layer].is_some() || (crate::autograd::recording() && query.requires_grad()) {
            ensure!(
                BF16_STORAGE && query.dtype() == DType::BF16,
                "paged backward requires BF16 projections and cache"
            );
            return training::attention(self, layer, batch, query, scale, window).await;
        }
        let strides = |tensor: &Tensor| -> [u64; 3] { std::array::from_fn(|axis| tensor.layout().stride(axis) as u64) };
        let region = self.capacity * self.heads as usize * self.dim as usize;
        let key_offset = layer * 2 * region;
        let value_offset = key_offset + region;
        if BF16_STORAGE {
            let [key, value] = self.layer_values(layer)?;
            if query.dtype() == DType::BF16 {
                return Ok(flash_attention::<BF16>(
                    &self.device,
                    &key,
                    &value,
                    batch,
                    query,
                    heads,
                    self.heads,
                    self.dim,
                    self.block_size,
                    scale,
                    window,
                    false,
                )
                .await?
                .0);
            }
            return Ok(flash_attention::<f32>(
                &self.device,
                &key,
                &value,
                batch,
                query,
                heads,
                self.heads,
                self.dim,
                self.block_size,
                scale,
                window,
                false,
            )
            .await?
            .0);
        }
        let slab = self.slab.to_tensor();
        let inputs = [query, &slab, &batch.tables, &batch.queries];
        let packet = |input: &[crate::operation::kernel::Input<'_>],
                      output: &crate::operation::kernel::Output<'_>,
                      weights: *const f32,
                      len: usize|
         -> Result<AttentionArgs> {
            Ok(AttentionArgs {
                query: Global::new(input[0].dense()?),
                cache: Global::new(input[1].dense()?),
                tables: Global::new(input[2].dense()?),
                queries: Global::new(input[3].dense()?),
                weights: Global::new(weights),
                output: Global::new_mut(output.dense()?),
                query_strides: strides(query),
                key_offset: key_offset as u64,
                value_offset: value_offset as u64,
                len: len as u64,
                heads,
                kv_heads: self.heads,
                dim: self.dim,
                block_size: self.block_size,
                max_len: batch.max_len,
                scale,
            })
        };
        let cache_reads = |offset: usize| -> Result<footprint::Footprints> {
            if !slab.storage().has_range_writers() {
                return Ok(Vec::new());
            }
            Ok(vec![(
                1,
                batch.read_page_ranges(
                    offset * 4,
                    self.block_size as usize * self.heads as usize * self.dim as usize * 4,
                )?,
            )])
        };
        let scores = ValueSpec::dense::<f32>(
            &[batch.tokens, heads as usize, batch.max_len as usize],
            self.device.clone(),
        )?;
        let score_len = scores.layout.numel();
        // SAFETY: the checks above fix an F32 query [tokens, heads, dim] with heads % kv_heads == 0 and this cache's
        // batch geometry; `BatchMetadata::new` bounded every visible table entry, the slab is initialized, and QK
        // writes all `score_len` values.
        let [scores] = unsafe {
            Kernel::new(&self.device, &MODULE, &clumsy_paged_qk_f32::TYPED)
                .read_ranges_with(&|| cache_reads(key_offset))
                .allocate(&inputs, [scores], &[], &(), |input, output, _| {
                    // QK never reads weights, but every shader field must name a bound resource.
                    packet(input, &output[0], input[0].dense()?, score_len)
                })
                .await?
        };
        let weights = scores.softmax(-1).await?;
        let output = ValueSpec::dense::<f32>(&[batch.tokens, heads as usize, self.dim as usize], self.device.clone())?;
        // SAFETY: AV uses QK's validated mapping; `weights` is the contiguous [tokens, heads, max_len] F32 softmax of
        // the scores, and the kernel writes all `query.numel()` values of the fresh [tokens, heads, dim] output.
        let [output] = unsafe {
            Kernel::new(&self.device, &MODULE, &clumsy_paged_av_f32::TYPED)
                .read_ranges_with(&|| cache_reads(value_offset))
                .allocate(
                    &[query, &slab, &batch.tables, &batch.queries, &weights],
                    [output],
                    &[],
                    &(),
                    |input, output, _| packet(input, &output[0], input[4].dense()?, query.numel()),
                )
                .await?
        };
        Ok(output)
    }
    fn layer_values(&self, layer: usize) -> Result<[Tensor; 2]> {
        let shape = [self.capacity, self.heads as usize, self.dim as usize];
        let values = self
            .slab
            .narrow(0, layer, 1)?
            .reshape(&[2, shape[0], shape[1], shape[2]])?;
        Ok([
            values.narrow(0, 0, 1)?.reshape(&shape)?,
            values.narrow(0, 1, 1)?.reshape(&shape)?,
        ])
    }
    async fn append<T: TensorElement, I: TensorElement>(
        &mut self,
        kernel: &clumsy_compute::TypedKernel<AppendArgs<T, I>, ()>,
        batch: &PagedBatch,
        key: &Tensor,
        value: &Tensor,
        key_offset: usize,
        value_offset: usize,
    ) -> Result<()> {
        let strides = |tensor: &Tensor| -> [u64; 3] { std::array::from_fn(|axis| tensor.layout().stride(axis) as u64) };
        let width = self.heads as usize * self.dim as usize * size_of::<T>();
        let writes = [(
            0,
            batch.append_ranges(
                &[
                    (key_offset * size_of::<T>(), width),
                    (value_offset * size_of::<T>(), width),
                ],
                false,
            )?,
        )];
        // SAFETY: `append_kv` matched K/V to [tokens, heads, dim] and the cache dtype; `BatchMetadata::new` made slots
        // unique and below capacity inside this layer's region, and `write_into` rejects slab/input aliasing.
        unsafe {
            Kernel::new(&self.device, &MODULE, kernel)
                .write_ranges(&writes)
                .write_into(
                    &[key, value, &batch.slots],
                    &mut [&mut self.slab],
                    &[],
                    &(),
                    |input, output, _| {
                        Ok(AppendArgs {
                            key: Global::new(input[0].dense()?),
                            value: Global::new(input[1].dense()?),
                            slots: Global::new(input[2].dense()?),
                            cache: Global::new_mut(output[0].dense()?),
                            key_strides: strides(key),
                            value_strides: strides(value),
                            key_offset: key_offset as u64,
                            value_offset: value_offset as u64,
                            len: key.numel() as u64,
                            heads: self.heads,
                            dim: self.dim,
                        })
                    },
                )
                .await?;
        }
        Ok(())
    }
}
/// Causal SDPA with independent readable strides, using the same online softmax
/// as paged attention. Shapes are `[tokens,heads,dim]`; query
/// heads are a multiple of KV heads. Query row zero is at `position` relative to
/// key row zero. K/V length is the visible extent, not necessarily the Q length.
/// `window` counts visible positions including the query; None is unbounded.
/// Dense execution requires BF16 K/V and BF16 or F32 Q. Q is narrowed for BF16
/// matrix arithmetic; output rounds to BF16 and is stored in Q's dtype. Tracked
/// dense execution requires BF16 Q. Vulkan SPIR-V uses streaming BF16 attention
/// with saved row statistics for first-order reverse differentiation.
/// If any input is encoded, uses [`sdpa_fp8`]
/// and its input conversion instead.
/// `scale` follows the [attention-scale contract](crate::paged#attention-scale).
pub async fn sdpa(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    position: u32,
    scale: f32,
    window: Option<u32>,
) -> Result<Tensor> {
    if [query, key, value].iter().any(|v| v.quantization().is_some()) {
        return fp8::sdpa(query, key, value, position, scale, window).await;
    }
    sdpa_dense(query, key, value, Some(position), scale, window, false).await
}

/// Dense causal attention starting at position zero with an explicit sliding
/// mask (`window` includes the current token). The mask is implicit in the
/// traversal, not materialized. For BF16 backward, match explicit-mask SDPA:
/// round each reconstructed probability to BF16 before forming the score
/// gradient. Ordinary [`sdpa`] retains FlashAttention's F32 probability there.
pub async fn sdpa_masked_window(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    scale: f32,
    window: u32,
) -> Result<Tensor> {
    sdpa_dense(query, key, value, Some(0), scale, Some(window), true).await
}

/// Full noncausal attention over all supplied K/V rows, with independent query
/// and key lengths and readable strides. Shapes are `[tokens, heads, dim]`, and
/// query heads must be a multiple of KV heads. Empty query/key extents fail.
///
/// Uses the same tiled BF16 arithmetic, output rounding and first-order reverse
/// differentiation as dense [`sdpa`], without a quadratic score allocation.
/// K/V must be dense BF16; Q may be BF16 or F32 (tracked Q must be BF16). An F32
/// Q is narrowed for matrix arithmetic and receives BF16-rounded F32 output.
/// Each call is one independent attention domain; narrow separate image views
/// before calling to exclude padding and prevent attention across images.
/// `scale` follows the [attention-scale contract](crate::paged#attention-scale).
pub async fn sdpa_noncausal(query: &Tensor, key: &Tensor, value: &Tensor, scale: f32) -> Result<Tensor> {
    sdpa_dense(query, key, value, None, scale, None, false).await
}

/// Attention over the real rows of a padded sequence. During gradient recording
/// for any of Q, K or V, reproduce the explicit padding mask's BF16 probability
/// rounding. Inference uses ordinary [`sdpa_noncausal`] arithmetic.
pub async fn sdpa_padded_prefix(query: &Tensor, key: &Tensor, value: &Tensor, scale: f32) -> Result<Tensor> {
    if tracks_attention(query, key, value) {
        sdpa_masked_noncausal(query, key, value, scale).await
    } else {
        sdpa_noncausal(query, key, value, scale).await
    }
}

fn tracks_attention(query: &Tensor, key: &Tensor, value: &Tensor) -> bool {
    crate::autograd::recording() && [query, key, value].iter().any(|v| v.requires_grad())
}

/// BF16 bidirectional SDPA on the real prefix of padding-masked K/V. Preserve
/// the explicit-mask tile order and probability rounding without allocating
/// a square padding mask or computing the discarded query rows.
pub async fn sdpa_masked_noncausal(query: &Tensor, key: &Tensor, value: &Tensor, scale: f32) -> Result<Tensor> {
    ensure!(
        query.dtype() == DType::BF16,
        "masked noncausal SDPA requires BF16 Q/K/V"
    );
    sdpa_dense(query, key, value, None, scale, None, true).await
}

async fn sdpa_dense(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    position: Option<u32>,
    scale: f32,
    window: Option<u32>,
    round_probability: bool,
) -> Result<Tensor> {
    let attempt = sdpa_dense_on_owner(query, key, value, position, scale, window, round_probability).await;
    crate::execution::or_last_resort(query, attempt, [query, key, value], async |[query, key, value]| {
        sdpa_dense_on_owner(&query, &key, &value, position, scale, window, round_probability).await
    })
    .await
}

async fn sdpa_dense_on_owner(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    position: Option<u32>,
    scale: f32,
    window: Option<u32>,
    round_probability: bool,
) -> Result<Tensor> {
    validate_attention_scale(scale)?;
    ensure!(
        [query, key, value]
            .iter()
            .all(|v| v.layout().rank() == 3 && v.quantization().is_none()),
        "SDPA requires dense rank-three inputs"
    );
    let count = query.layout().dim(0);
    let heads = u32::try_from(query.layout().dim(1))?;
    let dim = u32::try_from(query.layout().dim(2))?;
    let length = u32::try_from(key.layout().dim(0))?;
    let kv_heads = u32::try_from(key.layout().dim(1))?;
    ensure!(
        count > 0 && length > 0 && kv_heads > 0 && heads > 0 && heads.is_multiple_of(kv_heads) && dim > 0 && dim <= 512,
        "unsupported SDPA dimensions"
    );
    ensure!(
        key.layout().dim(2) == dim as usize && key.layout().dims().eq(value.layout().dims()),
        "SDPA K/V shape mismatch"
    );
    ensure!(
        key.dtype() == DType::BF16 && value.dtype() == DType::BF16 && matches!(query.dtype(), DType::BF16 | DType::F32),
        "SDPA requires BF16 K/V and BF16 or F32 Q"
    );
    let device = query.device().to_owned();
    ensure!(
        [key, value].iter().all(|v| v.device().same_device(&device.as_ref())),
        "SDPA inputs belong to different devices"
    );
    ensure!(window != Some(0), "invalid SDPA window");
    let tracked = tracks_attention(query, key, value);
    let padded = dim.next_power_of_two().max(32) as usize;
    let reference_rows = flash::tile_rows(padded);
    let grouped = count == 1;
    let padding_mask = position.is_none() && round_probability;
    let work_heads = if grouped {
        kv_heads as usize * (heads / kv_heads).div_ceil(reference_rows as u32) as usize
    } else {
        heads as usize
    };
    #[cfg(feature = "dynamic")]
    if matches!(device, Device::Dynamic(_)) {
        if !tracked {
            // Build only host metadata until the provider admits the operation.
            let batch = dense_batch(position, count, length, reference_rows, &Device::Cpu).await?;
            return Ok(
                stream_attention(&device, &batch, query, key, value, scale, window, padding_mask, false)
                    .await?
                    .0,
            );
        }
        ensure!(query.dtype() == DType::BF16, "SDPA backward requires BF16 Q");
        let mut batch = dense_batch(position, count, length, reference_rows, &device).await?;
        batch
            .flash
            .as_mut()
            .context("missing dense tile metadata")?
            .padding_mask = padding_mask;
        return training::apply(&batch, query, key, value, scale, window, round_probability).await;
    }
    // Decide split-KV on its original row geometry before constructing metadata.
    // Halving the job count after selecting M128 must not trigger a new split.
    let mut selection = select_flash(
        &device,
        padded,
        query.dtype() == DType::BF16,
        tracked,
        count.div_ceil(reference_rows) * work_heads,
        length,
        padding_mask,
    )?;
    if !grouped && !padding_mask && !short_flash_keys(&device, padded, length) {
        let (shared_per_processor, multiprocessors) = match &device {
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => (
                device.gpu().shared_bytes_per_multiprocessor,
                device.gpu().compute_unit_count as usize,
            ),
            #[cfg(feature = "hip")]
            Device::Hip(device) => (
                device.gpu().shared_bytes_per_multiprocessor,
                device.gpu().compute_unit_count as usize,
            ),
            _ => (usize::MAX, 0),
        };
        selection = selection.dense(
            padded,
            position.is_some(),
            shared_per_processor,
            flash_device_limits(&device)?.1,
            count.div_ceil(128) * heads as usize,
            multiprocessors,
        );
    }
    let mut batch = dense_batch(position, count, length, selection.rows, &device).await?;
    batch.flash.as_mut().context("missing dense tile metadata")?.selection = Some(selection);
    if position.is_none() && round_probability {
        batch
            .flash
            .as_mut()
            .context("missing noncausal tile metadata")?
            .padding_mask = true;
    }
    if tracked {
        ensure!(query.dtype() == DType::BF16, "SDPA backward requires BF16 Q");
        return training::apply(&batch, query, key, value, scale, window, round_probability).await;
    }
    if query.dtype() == DType::BF16 {
        Ok(flash_attention::<BF16>(
            &device, key, value, &batch, query, heads, kv_heads, dim, 0, scale, window, false,
        )
        .await?
        .0)
    } else {
        Ok(flash_attention::<f32>(
            &device, key, value, &batch, query, heads, kv_heads, dim, 0, scale, window, false,
        )
        .await?
        .0)
    }
}
async fn dense_batch(
    position: Option<u32>,
    count: usize,
    length: u32,
    rows: usize,
    device: &Device,
) -> Result<PagedBatch> {
    let Some(position) = position else {
        return PagedBatch::noncausal(count, length, rows, device).await;
    };
    let mut batch = PagedBatch::new(
        &[KvSequence {
            position,
            count,
            blocks: &[0],
        }],
        1,
        length,
        length,
        rows,
        device,
    )
    .await?;
    batch.block_size = 0;
    Ok(batch)
}

#[cfg(feature = "dynamic")]
async fn stream_attention(
    device: &Device,
    batch: &PagedBatch,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    scale: f32,
    window: Option<u32>,
    padding_mask: bool,
    save_lse: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    use clumsy_kernels::nn::paged::portable::{
        StreamArgs,
        TrainingArgs,
        clumsy_attention_stream_bf16,
        clumsy_attention_stream_training_bf16,
    };

    let causal = batch.flash.as_ref().context("missing attention metadata")?.causal;
    let heads = query.layout().dim(1);
    let dim = query.layout().dim(2);
    let padded = dim.next_power_of_two().max(32);
    // The streamed row uses the unsplit reference key order, without staging
    // entire Q/K/V tiles in shared memory.
    let columns = select_flash_limits(
        padded,
        query.dtype() == DType::BF16,
        save_lse,
        0,
        batch.max_len,
        padding_mask,
        short_flash_keys(device, padded, batch.max_len),
        0,
        usize::MAX,
    )?
    .columns;
    let dtype = query.dtype();
    let spec = ValueSpec::dense::<BF16>(&[batch.tokens, heads, dim], device.clone())?;
    use crate::operation::kernel::{
        Input,
        Output,
        Scratch,
    };
    let packet = |i: &[Input<'_>], o: &[Output<'_>], _: &[Scratch]| {
        // Only preflight can see an F32 query. Its eventual BF16 conversion
        // has a fresh, contiguous extent, just like the result.
        let (q, layout) = if i[0].dtype() == DType::F32 {
            (o[1].dense::<BF16>()?.cast_const(), &spec.layout)
        } else {
            (i[0].dense()?, i[0].layout())
        };
        Ok(StreamArgs {
            query: Global::new(q),
            key: Global::new(i[1].dense()?),
            value: Global::new(i[2].dense()?),
            tables: Global::new(i[3].dense()?),
            queries: Global::new(i[4].dense()?),
            output: Global::new_mut(o[0].dense()?),
            strides: [layout, i[1].layout(), i[2].layout()].map(|l| std::array::from_fn(|a| l.stride(a) as u64)),
            tokens: u32::try_from(batch.tokens)?,
            heads: heads as u32,
            kv_heads: key.layout().dim(1) as u32,
            dim: dim as u32,
            block_size: batch.block_size,
            max_len: batch.max_len,
            window: window.unwrap_or(0),
            causal: u32::from(causal),
            ascending: u32::from(padding_mask),
            columns: columns as u32,
            scale,
        })
    };
    if save_lse {
        // Tracked callers already own BF16 Q/K/V and a device-resident snapshot
        // of both maps. No dtype conversion, speculative output or host map.
        ensure!(dtype == DType::BF16, "streaming backward requires BF16 Q");
        let lse = ValueSpec::dense::<f32>(&[batch.tokens, heads], device.clone())?;
        // SAFETY: same visible slots and disjoint output rows as inference;
        // the row leader also writes one final statistic to a fresh F32 buffer.
        let [output, lse] = unsafe {
            Kernel::new(device, &MODULE, &clumsy_attention_stream_training_bf16::TYPED)
                .allocate(
                    &[query, key, value, &batch.tables, &batch.queries],
                    [spec.clone(), lse],
                    &[],
                    &(),
                    |i, o, s| {
                        Ok(TrainingArgs {
                            stream: packet(i, o, s)?,
                            lse: Global::new_mut(o[1].dense()?),
                        })
                    },
                )
                .await?
        };
        return Ok((output, Some(lse)));
    }
    let kernel = Kernel::new(device, &MODULE, &clumsy_attention_stream_bf16::TYPED);
    if let Device::Dynamic(provider) = device {
        kernel.offered_fresh(
            provider,
            &[query, key, value, &batch.tables, &batch.queries],
            &[spec.clone(), spec.clone()],
            packet,
        )?;
    }
    let query = query.to_dtype(DType::BF16).await?;
    let tables = batch.tables.to_device(device).await?;
    let queries = batch.queries.to_device(device).await?;
    let inputs = [&query, key, value, &tables, &queries];
    // SAFETY: dense SDPA or the cache checked shape, grouping, owner and visible
    // positions. The batch maps each visible position to a readable K/V row.
    // Each query head initializes its entire disjoint output row.
    let [output] = unsafe { kernel.allocate(&inputs, [spec.clone()], &[], &(), packet).await? };
    Ok((output.to_dtype(dtype).await?, None))
}

/// Causal SDPA with E4M3FN matrix arithmetic. Shape, position, grouping and window
/// semantics match [`sdpa`]. Each input may be dense BF16/F32 or scaled E4M3FN/E5M2.
/// E4M3FN views retain their payload, strides and scale; other inputs prepare
/// independent E4M3FN AbsMax encodings on the same device. E5M2 conversion reads
/// F32 values using the stored scale, independently of the view's decode dtype.
///
/// Q must have BF16 or F32 logical dtype. Output rounds to BF16 and then uses Q's
/// original dtype. First-order backward returns dense logical gradients to the
/// original Q/K/V inputs using a straight-through estimator; scales are metadata
/// and do not receive gradients. Calling this function opts dense-only inputs
/// into FP8 arithmetic; [`sdpa`] keeps its dense BF16 behavior for those inputs.
/// `scale` follows the [attention-scale contract](crate::paged#attention-scale).
pub async fn sdpa_fp8(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    position: u32,
    scale: f32,
    window: Option<u32>,
) -> Result<Tensor> {
    fp8::sdpa(query, key, value, position, scale, window).await
}
async fn flash_attention<T: TensorElement + flash::Element>(
    device: &Device,
    key: &Tensor,
    value: &Tensor,
    batch: &PagedBatch,
    query: &Tensor,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    scale: f32,
    window: Option<u32>,
    save_lse: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    #[cfg(feature = "dynamic")]
    if matches!(device, Device::Dynamic(_)) {
        let padding = batch.flash.as_ref().context("missing attention metadata")?.padding_mask;
        return stream_attention(device, batch, query, key, value, scale, window, padding, save_lse).await;
    }
    flash_attention_from::<T, Global<BF16>>(
        device,
        &[key, value],
        |input| {
            Ok((
                [Global::new(input[0].dense()?), Global::new(input[1].dense()?)],
                [
                    std::array::from_fn(|axis| key.layout().stride(axis) as u64),
                    std::array::from_fn(|axis| value.layout().stride(axis) as u64),
                ],
            ))
        },
        batch,
        query,
        heads,
        kv_heads,
        head_dim,
        block_size,
        scale,
        window,
        save_lse,
        T::DTYPE == DType::BF16,
    )
    .await
}
async fn flash_attention_from<T: TensorElement + flash::Element<S>, S: flash::Source + 'static>(
    device: &Device,
    cache: &[&Tensor],
    sources: impl Fn(&[crate::operation::kernel::Input<'_>]) -> Result<([S; 2], [[u64; 3]; 2])>,
    batch: &PagedBatch,
    query: &Tensor,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    scale: f32,
    window: Option<u32>,
    save_lse: bool,
    bf16_query: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let flash = batch.flash.as_ref().context("missing BF16 attention metadata")?;
    let dim = head_dim.next_power_of_two().max(32) as usize;
    let tile_count = flash.tiles.layout().dim(0);
    let reference_rows = flash::tile_rows(dim);
    let work_heads = if flash.grouped {
        kv_heads as usize * (heads / kv_heads).div_ceil(reference_rows as u32) as usize
    } else {
        heads as usize
    };
    let selection = match flash.selection {
        Some(selection) => selection,
        None => select_flash(
            device,
            dim,
            bf16_query,
            save_lse,
            tile_count * work_heads,
            batch.max_len,
            flash.padding_mask,
        )?,
    };
    let FlashSelection {
        rows,
        columns: n,
        splits,
    } = selection;
    // The kernel writes at most `rows` query rows per tile; a batch prepared on a
    // cache with another head size would leave the rest of each tile unwritten.
    ensure!(
        flash.rows == rows,
        "KV batch was prepared for {}-row attention tiles; this cache needs {rows}",
        flash.rows
    );
    let entry = if flash.padding_mask {
        T::masked_noncausal_entry(dim)
    } else if rows != reference_rows {
        ensure!(
            block_size == 0 && !flash.grouped && splits == 1,
            "dense attention geometry requires an unsplit ungrouped batch"
        );
        T::dense_entry(dim, rows, n)
    } else {
        T::entry(dim, n)
    }
    .context("missing attention tile for the selected geometry")?;
    #[cfg(feature = "cuda")]
    if let Device::Cuda(device) = device {
        device.set_max_dynamic_shared_bytes(&MODULE, entry, (rows + 2 * n) * dim * 2)?;
    }
    let mut inputs = Vec::with_capacity(cache.len() + 3);
    inputs.push(query);
    inputs.extend_from_slice(cache);
    inputs.extend([&batch.tables, &flash.tiles]);
    let packet = |input: &[crate::operation::kernel::Input<'_>], output, partial, lse| -> Result<FlashArgs<T, S>> {
        let ([key, value], [key_strides, value_strides]) = sources(&input[1..1 + cache.len()])?;
        Ok(FlashArgs {
            query: Global::new(input[0].dense()?),
            key,
            value,
            tables: Global::new(input[1 + cache.len()].dense()?),
            tiles: Global::new(input[2 + cache.len()].dense()?),
            output: Global::new_mut(output),
            partial: Global::new_mut(partial),
            lse: Global::new_mut(lse),
            query_strides: std::array::from_fn(|axis| query.layout().stride(axis) as u64),
            key_strides,
            value_strides,
            tokens: u32::try_from(batch.tokens)?,
            tile_count: u32::try_from(tile_count)?,
            heads,
            kv_heads,
            dim: head_dim,
            block_size,
            max_len: batch.max_len,
            splits: splits as u32,
            grouped: u32::from(flash.grouped),
            scale,
            causal: u32::from(flash.causal),
            window: window.unwrap_or(0),
        })
    };
    let footprints = || {
        if block_size == 0 {
            return Ok(Vec::new());
        }
        let parts = cache
            .iter()
            .enumerate()
            .filter(|(index, _)| cache.len() != 6 || (*index != 2 && *index != 5))
            .map(|(index, value)| (index + 1, *value))
            .collect::<Vec<_>>();
        batch.read_parts(&parts)
    };
    flash_outputs::<T, S, _>(
        device,
        &inputs,
        entry,
        batch,
        heads,
        head_dim,
        dim,
        splits,
        save_lse,
        &footprints,
        packet,
    )
    .await
}
fn flash_device_limits(device: &Device) -> Result<(usize, usize)> {
    Ok(match device {
        Device::Cpu => (0, usize::MAX),
        #[cfg(feature = "dynamic")]
        Device::Dynamic(device) => {
            return Err(clumsy_kernels::backend::UnsupportedOperation {
                backend: device.erased().backend(),
                operation: "flash attention",
            }
            .into());
        }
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
    })
}
fn select_flash(
    device: &Device,
    dim: usize,
    bf16_query: bool,
    save_lse: bool,
    jobs: usize,
    max_len: u32,
    padding_mask: bool,
) -> Result<FlashSelection> {
    let (split_slots, shared_limit) = flash_device_limits(device)?;
    select_flash_limits(
        dim,
        bf16_query,
        save_lse,
        jobs,
        max_len,
        padding_mask,
        short_flash_keys(device, dim, max_len),
        split_slots,
        shared_limit,
    )
}
fn select_flash_limits(
    dim: usize,
    bf16_query: bool,
    save_lse: bool,
    jobs: usize,
    max_len: u32,
    padding_mask: bool,
    short_keys: bool,
    split_slots: usize,
    shared_limit: usize,
) -> Result<FlashSelection> {
    let rows = flash::tile_rows(dim);
    let mut columns = flash_columns(dim, bf16_query, save_lse, shared_limit)?;
    let splits = if padding_mask {
        1
    } else {
        flash::num_splits(jobs, split_slots, (max_len as usize).div_ceil(columns))
    };
    if splits == 1 {
        columns = columns.min(if dim <= 64 { 128 } else { 64 });
    }
    if padding_mask || short_keys {
        columns = 64;
    }
    ensure!(
        (rows + 2 * columns) * dim * 2 <= shared_limit,
        "insufficient shared memory for BF16 FA2"
    );
    Ok(FlashSelection { rows, columns, splits })
}
impl FlashSelection {
    fn dense(
        self,
        dim: usize,
        causal: bool,
        shared_per_processor: usize,
        shared_limit: usize,
        jobs: usize,
        multiprocessors: usize,
    ) -> Self {
        if self.splits != 1 {
            return self;
        }
        // Prefer the compact D128 arena when it permits two resident workgroups
        // but the wider arena permits only one. Both choices use four subgroups;
        // this is a shared-memory residency decision independent of GPU model.
        let two_compact_workgroups = dim == 128
            && shared_per_processor / ((128 + 2 * 32) * dim * 2) >= 2
            && shared_per_processor / ((128 + 2 * 64) * dim * 2) < 2;
        let (rows, columns) = match dim {
            32 | 64 => (128, 128),
            128 if two_compact_workgroups && causal => (64, 64),
            128 if two_compact_workgroups => (128, 32),
            128 => (128, 64),
            _ => return self,
        };
        // Wider row tiles must still supply at least one workgroup per processor.
        // Short key ranges cannot recover that parallelism through split-KV.
        if (rows > self.rows && jobs < multiprocessors) || (rows + 2 * columns) * dim * 2 > shared_limit {
            return self;
        }
        Self {
            rows,
            columns,
            splits: 1,
        }
    }
}
fn flash_columns(dim: usize, bf16_query: bool, save_lse: bool, shared_limit: usize) -> Result<usize> {
    let rows = flash::tile_rows(dim);
    // BF16 D128 inference uses N64 to reduce live fragment pressure. Tracked
    // execution retains the reference split geometry for its saved O/LSE.
    let mut columns = if dim <= 64 {
        256
    } else if dim <= 128 && (!bf16_query || save_lse) {
        128
    } else if dim <= 256 {
        64
    } else {
        16
    };
    while (rows + 2 * columns) * dim * 2 > shared_limit && columns > 32 {
        columns /= 2;
    }
    ensure!(
        (rows + 2 * columns) * dim * 2 <= shared_limit,
        "insufficient shared memory for BF16 FA2"
    );
    Ok(columns)
}
fn short_flash_keys(device: &Device, dim: usize, max_len: u32) -> bool {
    let short_keys = match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => false,
        _ => true,
    };
    short_keys && dim == 64 && max_len <= 64
}
async fn flash_outputs<T: TensorElement + flash::Element<S>, S, A>(
    device: &Device,
    inputs: &[&Tensor],
    entry: &clumsy_compute::TypedKernel<A>,
    batch: &PagedBatch,
    heads: u32,
    head_dim: u32,
    dim: usize,
    splits: usize,
    save_lse: bool,
    footprints: &dyn Fn() -> Result<footprint::Footprints>,
    packet: impl Fn(&[crate::operation::kernel::Input<'_>], *mut T, *mut f32, *mut f32) -> Result<A>,
) -> Result<(Tensor, Option<Tensor>)> {
    let shape = [batch.tokens, heads as usize, head_dim as usize];
    let output_spec = ValueSpec::dense::<T>(&shape, device.clone())?;
    let lse_spec = ValueSpec::dense::<f32>(&[batch.tokens, heads as usize], device.clone())?;
    if splits == 1 {
        if save_lse {
            // SAFETY: `packet` binds the validated inputs to the fresh dense outputs, and the FA2 entry writes
            // the output and LSE rows of every tile it is launched for: no tile holds more query rows than
            // this entry writes, because `flash_attention_from` rejects a batch whose tile rows differ from
            // the entry's and the FP8 path validates `flash.rows == tile_rows(self.dim)` in `validate_batch`
            // or builds its batch with the query's own tile rows.
            let [output, lse] = unsafe {
                Kernel::new(device, &MODULE, entry)
                    .read_ranges_with(footprints)
                    .allocate(inputs, [output_spec, lse_spec], &[], &(), |input, output, _| {
                        packet(input, output[0].dense()?, std::ptr::null_mut(), output[1].dense()?)
                    })
                    .await?
            };
            return Ok((output, Some(lse)));
        }
        // SAFETY: as above, without an LSE output.
        let [output] = unsafe {
            Kernel::new(device, &MODULE, entry)
                .read_ranges_with(footprints)
                .allocate(inputs, [output_spec], &[], &(), |input, output, _| {
                    packet(input, output[0].dense()?, std::ptr::null_mut(), std::ptr::null_mut())
                })
                .await?
        };
        return Ok((output, None));
    }
    let combine_entry = T::combine(dim, splits).context("unsupported FA2 split combination")?;
    let partial = ValueSpec::dense::<f32>(
        &[splits, batch.tokens, heads as usize, head_dim as usize],
        device.clone(),
    )?;
    let lse = ValueSpec::dense::<f32>(&[splits, batch.tokens, heads as usize], device.clone())?;
    // SAFETY: as above for the split layout: every split writes its partial and LSE rows for every
    // tile, and `combine` reads only those.
    let [partial, lse] = unsafe {
        Kernel::new(device, &MODULE, entry)
            .read_ranges_with(footprints)
            .allocate(inputs, [partial, lse], &[], &(), |input, output, _| {
                packet(input, std::ptr::null_mut(), output[0].dense()?, output[1].dense()?)
            })
            .await?
    };
    let combine = |input: &[crate::operation::kernel::Input<'_>], output, final_lse| -> Result<CombineArgs<T>> {
        Ok(CombineArgs {
            partial: Global::new(input[0].dense()?),
            lse: Global::new(input[1].dense()?),
            output: Global::new_mut(output),
            final_lse: Global::new_mut(final_lse),
            rows: u32::try_from(batch.tokens * heads as usize)?,
            dim: head_dim,
            splits: splits as u32,
        })
    };
    if save_lse {
        // SAFETY: `combine_entry` is `T::combine(dim, splits)` for this packet; `partial` and `lse` are published,
        // initialized split results, and the combine kernel writes every output value and final LSE row.
        let [output, final_lse] = unsafe {
            Kernel::new(device, &MODULE, combine_entry)
                .allocate(
                    &[&partial, &lse],
                    [output_spec, lse_spec],
                    &[],
                    &(),
                    |input, output, _| combine(input, output[0].dense()?, output[1].dense()?),
                )
                .await?
        };
        return Ok((output, Some(final_lse)));
    }
    // SAFETY: `combine_entry` is `T::combine(dim, splits)` for this packet; `partial` and `lse` are published,
    // initialized split results, and the combine kernel writes every output value.
    let [output] = unsafe {
        Kernel::new(device, &MODULE, combine_entry)
            .allocate(&[&partial, &lse], [output_spec], &[], &(), |input, output, _| {
                combine(input, output[0].dense()?, std::ptr::null_mut())
            })
            .await?
    };
    Ok((output, None))
}
