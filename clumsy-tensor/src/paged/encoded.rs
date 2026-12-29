//! Exact inference checkpoint ranges and owned movement plans. Preparation
//! freezes source ranges or claims private destinations before asynchronous work.
use crate::{
    DType,
    Device,
    Result,
    StoredBytes,
    Tensor,
    TensorMut,
};
use anyhow::{
    Context,
    ensure,
};
use std::ops::Range;
pub(super) mod transfer;
pub use transfer::{
    EncodedExport,
    EncodedImport,
    ParameterExport,
};

// Bounds each ordered temporary range; a single larger codec unit is indivisible.
const ORDERED_COPY_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EncodedCodec {
    Bf16,
    F32,
    Q8,
    Fp8,
    TurboQuant { bits: [u8; 2] },
}
impl EncodedCodec {
    /// A partial append can rewrite earlier rows of the same encoded page.
    pub fn page_based(self) -> bool {
        matches!(self, Self::Fp8)
    }
    /// Verification must be able to discard later rows without changing earlier
    /// results. FP8 also shares a query scale, even with one-token pages.
    pub fn supports_drafted_prefix(self) -> bool {
        !self.page_based()
    }
}
/// Interpretation of a history's exact bytes, independent of physical page IDs,
/// execution device, layer packing and the allocation's total capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EncodedLayout {
    pub version: u32,
    pub codec: EncodedCodec,
    pub block_size: u32,
    pub heads: usize,
    pub dim: usize,
}
impl EncodedLayout {
    /// Token encodings can be reblocked; FP8 scales and padding belong to a page.
    pub fn compatible(self, other: Self) -> bool {
        self.version == other.version
            && self.codec == other.codec
            && self.heads == other.heads
            && self.dim == other.dim
            && (!self.codec.page_based() || self.block_size == other.block_size)
    }
    /// Describe the current encoding before allocation. The byte queries check
    /// dimensions and arithmetic; codec availability belongs to the allocator.
    pub fn new(codec: EncodedCodec, block_size: u32, heads: usize, dim: usize) -> Self {
        Self {
            version: 1,
            codec,
            block_size,
            heads,
            dim,
        }
    }
    fn parts(self) -> usize {
        if matches!(self.codec, EncodedCodec::TurboQuant { .. }) {
            4
        } else {
            2
        }
    }
    fn unit_bytes(self, part: usize) -> Result<usize> {
        ensure!(
            self.version == 1 && self.block_size > 0 && self.heads > 0 && self.dim > 0,
            "invalid encoded KV layout"
        );
        ensure!(part < self.parts(), "invalid encoded KV part");
        let width = match self.codec {
            EncodedCodec::Bf16 => self.dim.checked_mul(2),
            EncodedCodec::F32 => self.dim.checked_mul(4),
            EncodedCodec::Q8 => self.dim.div_ceil(32).checked_mul(34),
            EncodedCodec::Fp8 => return super::Fp8PagedKv::page_bytes(self.block_size, self.heads, self.dim),
            EncodedCodec::TurboQuant { bits } => {
                ensure!(
                    bits.iter().all(|bits| (1..=8).contains(bits)),
                    "invalid TurboQuant width"
                );
                if part >= 2 {
                    Some(4)
                } else {
                    self.dim.checked_mul(bits[part] as usize).map(|n| n.div_ceil(8))
                }
            }
        }
        .context("encoded KV width overflow")?;
        self.heads.checked_mul(width).context("encoded KV row extent overflow")
    }
    fn units(self, start: usize, end: usize) -> Result<Range<usize>> {
        ensure!(start <= end && self.block_size > 0, "invalid encoded history boundary");
        Ok(if start == end {
            0..0
        } else if self.codec.page_based() {
            start / self.block_size as usize..end.div_ceil(self.block_size as usize)
        } else {
            start..end
        })
    }
    pub fn history_bytes(self, start: usize, end: usize) -> Result<u64> {
        let units = self.units(start, end)?.len() as u64;
        (0..self.parts()).try_fold(0u64, |bytes, part| {
            bytes
                .checked_add(
                    units
                        .checked_mul(self.unit_bytes(part)? as u64)
                        .context("encoded history extent overflow")?,
                )
                .context("encoded history extent overflow")
        })
    }
    pub fn parameter_bytes(self) -> Result<u64> {
        let EncodedCodec::TurboQuant { bits } = self.codec else {
            return Ok(0);
        };
        bits.into_iter().try_fold(0u64, |bytes, bits| {
            ensure!((1..=8).contains(&bits), "invalid TurboQuant width");
            let values = self
                .dim
                .checked_mul(self.dim)
                .and_then(|n| n.checked_add(1usize << bits))
                .context("encoded parameter extent overflow")?;
            bytes
                .checked_add(
                    (values as u64)
                        .checked_mul(4)
                        .context("encoded parameter extent overflow")?,
                )
                .context("encoded parameter extent overflow")
        })
    }
    // Each tuple is an offset in the packed checkpoint, the physical plane, and
    // the extent, in codec units (tokens or complete FP8 pages).
    fn fragments(self, blocks: &[u32], capacity: u32, start: usize, end: usize) -> Result<Vec<(usize, usize, usize)>> {
        let units = self.units(start, end)?;
        let mut max_unit = 0;
        for part in 0..self.parts() {
            max_unit = max_unit.max(self.unit_bytes(part)?);
        }
        let limit = (ORDERED_COPY_BYTES / max_unit).max(1);
        let mut result: Vec<(usize, usize, usize)> = Vec::new();
        let mut position = units.start;
        let page_units = if self.codec.page_based() {
            1
        } else {
            self.block_size as usize
        };
        while position < units.end {
            let logical_page = position / page_units;
            let physical = *blocks.get(logical_page).context("encoded history exceeds page table")?;
            ensure!(physical < capacity, "encoded history page exceeds allocation");
            let within = position % page_units;
            let count = (units.end - position).min(page_units - within).min(limit);
            let physical = (physical as usize)
                .checked_mul(page_units)
                .and_then(|n| n.checked_add(within))
                .context("encoded physical range overflow")?;
            let packed = position - units.start;
            // Page ownership does not impose a transfer boundary. Keep adjacent
            // pages in one ordered copy instead of one device round trip per page.
            if let Some((previous_packed, previous_physical, previous_count)) = result.last_mut()
                && previous_packed.checked_add(*previous_count) == Some(packed)
                && previous_physical.checked_add(*previous_count) == Some(physical)
                && previous_count.checked_add(count).is_some_and(|total| total <= limit)
            {
                *previous_count = previous_count
                    .checked_add(count)
                    .context("encoded range extent overflow")?;
            } else {
                result.push((packed, physical, count));
            }
            position += count;
        }
        Ok(result)
    }
}

/// An owned encoded region. Parts 0/1 are K/V payload; TurboQuant parts 2/3
/// are K/V F32 norms. Parameter objects use parts 0/1 for K/V exact plans.
/// A small subview still retains its root allocation; account with [`StoredBytes::retained_bytes`].
#[derive(Clone)]
pub struct EncodedRange {
    part: usize,
    offset: usize,
    bytes: StoredBytes,
}
impl EncodedRange {
    pub fn new(part: usize, offset: usize, bytes: StoredBytes) -> Result<Self> {
        bytes.validate()?;
        Ok(Self { part, offset, bytes })
    }

    pub fn part(&self) -> usize {
        self.part
    }
    pub fn offset(&self) -> usize {
        self.offset
    }
    pub fn bytes(&self) -> &StoredBytes {
        &self.bytes
    }
    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        ensure!(
            range.start <= range.end && range.end <= self.bytes.len(),
            "encoded range out of bounds"
        );
        Ok(Self {
            part: self.part,
            offset: self
                .offset
                .checked_add(range.start)
                .context("encoded range offset overflow")?,
            bytes: self.bytes.slice(range.clone())?,
        })
    }
}
#[derive(Clone)]
pub struct EncodedHistory {
    layout: EncodedLayout,
    start: usize,
    end: usize,
    ranges: Vec<EncodedRange>,
}
impl EncodedHistory {
    pub fn from_ranges(layout: EncodedLayout, tokens: Range<usize>, ranges: Vec<EncodedRange>) -> Result<Self> {
        let result = Self {
            layout,
            start: tokens.start,
            end: tokens.end,
            ranges,
        };
        result.validate(layout, tokens.start, tokens.end)?;
        Ok(result)
    }

    pub fn layout(&self) -> EncodedLayout {
        self.layout
    }
    pub fn tokens(&self) -> Range<usize> {
        self.start..self.end
    }
    pub fn ranges(&self) -> &[EncodedRange] {
        &self.ranges
    }
    /// Retain a logical subrange, including complete FP8 codec pages at its edges.
    pub fn slice_tokens(&self, start: usize, end: usize) -> Result<Self> {
        ensure!(
            self.start <= start && start <= end && end <= self.end,
            "encoded slice outside history"
        );
        let original = self.layout.units(self.start, self.end)?;
        let selected = self.layout.units(start, end)?;
        let mut ranges = Vec::new();
        if start < end {
            for range in &self.ranges {
                let unit = self.layout.unit_bytes(range.part)?;
                let begin = (selected.start - original.start) * unit;
                let finish = (selected.end - original.start) * unit;
                let from = begin.max(range.offset);
                let to = finish.min(range.offset + range.bytes.len());
                if from < to {
                    ranges.push(EncodedRange {
                        part: range.part,
                        offset: from - begin,
                        bytes: range.bytes.slice(from - range.offset..to - range.offset)?,
                    });
                }
            }
        }
        let result = Self {
            layout: self.layout,
            start,
            end,
            ranges,
        };
        result.validate(self.layout, start, end)?;
        Ok(result)
    }
    pub fn validate(&self, layout: EncodedLayout, start: usize, end: usize) -> Result<()> {
        ensure!(
            self.layout.compatible(layout) && self.start == start && self.end == end,
            "encoded history layout or boundary mismatch"
        );
        let units = layout.units(start, end)?.len();
        let mut covered = vec![0usize; layout.parts()];
        let mut previous = 0;
        for range in &self.ranges {
            ensure!(
                units != 0 && range.part < layout.parts() && range.part >= previous,
                "invalid encoded history part order"
            );
            let bytes = range.bytes.len();
            ensure!(
                bytes != 0 && range.offset == covered[range.part],
                "encoded history has a gap or overlap"
            );
            validate_bytes(&range.bytes, bytes)?;
            covered[range.part] = range
                .offset
                .checked_add(bytes)
                .context("encoded history extent overflow")?;
            previous = range.part;
        }
        for (part, covered) in covered.into_iter().enumerate() {
            ensure!(
                covered
                    == units
                        .checked_mul(layout.unit_bytes(part)?)
                        .context("encoded history extent overflow")?,
                "encoded history coverage mismatch"
            );
        }
        Ok(())
    }
    /// Assemble contiguous logical pieces without copying their retained backing.
    /// FP8 pieces must meet at page boundaries so page scales are never split.
    pub fn concatenate(layout: EncodedLayout, start: usize, end: usize, pieces: &[Self]) -> Result<Self> {
        let units = layout.units(start, end)?;
        let mut position = start;
        let mut next_unit = units.start;
        let mut ranges = Vec::new();
        for piece in pieces {
            piece.validate(layout, position, piece.end)?;
            ensure!(
                piece.end > position && piece.end <= end,
                "invalid encoded piece boundary"
            );
            let selected = layout.units(piece.start, piece.end)?;
            ensure!(selected.start == next_unit, "encoded pieces overlap a codec page");
            for range in &piece.ranges {
                ranges.push(EncodedRange {
                    part: range.part,
                    offset: (selected.start - units.start)
                        .checked_mul(layout.unit_bytes(range.part)?)
                        .and_then(|base| base.checked_add(range.offset))
                        .context("encoded piece offset overflow")?,
                    bytes: range.bytes.clone(),
                });
            }
            position = piece.end;
            next_unit = selected.end;
        }
        ensure!(position == end, "encoded pieces do not cover the history");
        ranges.sort_by_key(|range| (range.part, range.offset));
        let result = Self {
            layout,
            start,
            end,
            ranges,
        };
        result.validate(layout, start, end)?;
        Ok(result)
    }
}
/// Shared representation data, separate from per-history payload. A state
/// manifest can reference one instance from several layers or histories.
#[derive(Clone)]
pub struct EncodedParameters {
    layout: EncodedLayout,
    ranges: Vec<EncodedRange>,
}
impl EncodedParameters {
    pub fn from_ranges(layout: EncodedLayout, ranges: Vec<EncodedRange>) -> Result<Self> {
        let result = Self { layout, ranges };
        result.validate(layout)?;
        Ok(result)
    }

    pub fn layout(&self) -> EncodedLayout {
        self.layout
    }
    pub fn ranges(&self) -> &[EncodedRange] {
        &self.ranges
    }
    pub fn validate(&self, layout: EncodedLayout) -> Result<()> {
        ensure!(self.layout.compatible(layout), "encoded parameter layout mismatch");
        layout.unit_bytes(0)?;
        let count = if matches!(layout.codec, EncodedCodec::TurboQuant { .. }) {
            2
        } else {
            0
        };
        ensure!(self.ranges.len() == count, "encoded parameter count mismatch");
        if let EncodedCodec::TurboQuant { bits } = layout.codec {
            for (part, range) in self.ranges.iter().enumerate() {
                let n = layout
                    .dim
                    .checked_mul(layout.dim)
                    .and_then(|n| n.checked_add(1usize << bits[part]))
                    .and_then(|n| n.checked_mul(4))
                    .context("encoded parameter extent overflow")?;
                validate_range(range, part, n)?;
            }
        }
        Ok(())
    }
}
fn validate_range(range: &EncodedRange, part: usize, bytes: usize) -> Result<()> {
    ensure!(
        range.part == part && range.offset == 0,
        "encoded range representation mismatch"
    );
    validate_bytes(&range.bytes, bytes)
}
fn validate_bytes(value: &StoredBytes, bytes: usize) -> Result<()> {
    value.validate()?;
    ensure!(value.len() == bytes, "encoded range representation mismatch");
    Ok(())
}
pub(super) fn byte_view(tensor: &Tensor) -> Result<Tensor> {
    let bytes = tensor
        .numel()
        .checked_mul(tensor.dtype().size_in_bytes())
        .context("encoded range extent overflow")?;
    tensor.detach().reinterpret_with_shape(DType::U8, &[bytes])
}

/// Exact ordered movement of inference state. The caller supplies valid private
/// destination page leases and publishes only after every state group succeeds.
/// These operations preserve encoded bits; they do not transfer training history.
#[allow(async_fn_in_trait)]
pub trait PagedEncoding {
    fn encoded_layout(&self) -> EncodedLayout;
    fn encoded_capacity(&self) -> u32;
    fn encoded_device(&self) -> &Device;
    /// Read-only plane aliases, valid while the caller excludes writes. Ordered
    /// export compacts them before publication; aliases are not completed backups.
    fn encoded_planes(&self, layer: usize) -> Result<Vec<Tensor>>;
    fn encoded_parameter_views(&self) -> Result<Vec<Tensor>> {
        Ok(Vec::new())
    }
    /// Exact bytes for a private destination range, in codec units (rows/pages).
    async fn write_encoded_part(&mut self, layer: usize, part: usize, offset: usize, bytes: &Tensor) -> Result<()>;
    /// Claim exact bytes in the codec's actual writable backing, never by
    /// upgrading a read-only plane alias.
    fn lease_encoded_destination(
        &mut self,
        layer: usize,
        part: usize,
        range: Range<usize>,
    ) -> Result<crate::WriteRange>;
    fn prepare_parameters(&self) -> Result<ParameterExport> {
        ParameterExport::prepare(self)
    }
    fn prepare_export(&self, layer: usize, blocks: &[u32], start: usize, end: usize) -> Result<EncodedExport> {
        EncodedExport::prepare(self, layer, blocks, start, end)
    }
    fn prepare_import(
        &mut self,
        layer: usize,
        blocks: &[u32],
        history: &EncodedHistory,
        chunk_bytes: usize,
    ) -> Result<EncodedImport> {
        EncodedImport::prepare(self, layer, blocks, history, chunk_bytes)
    }
}

impl<const BF16_STORAGE: bool> PagedEncoding for super::PagedKv<BF16_STORAGE> {
    fn encoded_layout(&self) -> EncodedLayout {
        EncodedLayout::new(
            if BF16_STORAGE {
                EncodedCodec::Bf16
            } else {
                EncodedCodec::F32
            },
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
            layer < self.layers && self.history[layer].is_none(),
            "encoded checkpoints require an inference history"
        );
        (0..2)
            .map(|part| byte_view(&self.slab.narrow(0, layer, 1)?.narrow(1, part, 1)?))
            .collect()
    }
    fn lease_encoded_destination(
        &mut self,
        layer: usize,
        part: usize,
        range: Range<usize>,
    ) -> Result<crate::WriteRange> {
        let planes = self.encoded_planes(layer)?;
        let plane = planes.get(part).context("invalid encoded part")?;
        transfer::destination(&self.slab, plane, range)
    }
    async fn write_encoded_part(&mut self, layer: usize, part: usize, offset: usize, bytes: &Tensor) -> Result<()> {
        ensure!(
            layer < self.layers && part < 2 && self.history[layer].is_none(),
            "encoded checkpoints require an inference history"
        );
        ensure!(
            bytes.device().same_device(&self.device.as_ref()),
            "encoded destination device mismatch"
        );
        let width = self.heads as usize * self.dim as usize * self.slab.dtype().size_in_bytes();
        ensure!(
            bytes.dtype() == DType::U8 && bytes.numel().is_multiple_of(width),
            "invalid dense encoded range"
        );
        let count = bytes.numel() / width;
        ensure!(
            offset
                .checked_add(count)
                .is_some_and(|end| end <= self.block_count as usize * self.block_size as usize),
            "dense encoded range exceeds part"
        );
        let value = bytes.reinterpret_with_shape(
            self.slab.dtype(),
            &[1, 1, count, self.heads as usize, self.dim as usize],
        )?;
        self.slab.set_region(&[layer, part, offset, 0, 0], &value).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint_parts(history: &EncodedHistory) -> Result<Vec<Vec<u8>>> {
        (0..history.layout.parts())
            .map(|part| {
                let mut bytes = Vec::new();
                for range in history.ranges().iter().filter(|range| range.part() == part) {
                    assert_eq!(range.offset(), bytes.len(), "parts must cover exact contiguous bytes");
                    bytes.extend_from_slice(&range.bytes().as_tensor()?.as_slice::<u8>()?);
                }
                assert_eq!(
                    bytes.len(),
                    history.layout.units(history.start, history.end)?.len() * history.layout.unit_bytes(part)?
                );
                Ok(bytes)
            })
            .collect()
    }

    async fn roundtrip(mut source: impl PagedEncoding, mut destination: impl PagedEncoding) -> Result<()> {
        let layout = source.encoded_layout();
        let queue = crate::TransferQueue::new(
            &[source.encoded_device().clone(), destination.encoded_device().clone()],
            crate::TransferLimits {
                jobs: 2,
                retained_bytes: 1 << 30,
                // Force chunk edges inside codec rows and independently owned pages.
                staging_bytes: 137,
                staging_slots: 2,
            },
        )?;
        for (part, plane) in source.encoded_planes(0)?.into_iter().enumerate() {
            let mut data: Vec<u8> = (0..plane.numel())
                .map(|i| (i.wrapping_mul(29) + part * 37) as u8)
                .collect();
            if layout.codec == EncodedCodec::Bf16 {
                // Preserve signed zero and every other bit without conversion.
                data[layout.unit_bytes(part)?..layout.unit_bytes(part)? + 2].copy_from_slice(&[0, 128]);
            }
            let bytes = Tensor::from_vec(data, &[plane.numel()])?
                .to_device(source.encoded_device())
                .await?;
            source.write_encoded_part(0, part, 0, &bytes).await?;
            let unit = layout.unit_bytes(part)?;
            let one = bytes.narrow(0, 0, unit)?.copy().await?;
            let beyond = if layout.codec == EncodedCodec::Fp8 {
                source.encoded_capacity() as usize
            } else {
                source.encoded_capacity() as usize * layout.block_size as usize
            };
            assert!(source.write_encoded_part(0, part, beyond, &one).await.is_err());
            assert!(source.write_encoded_part(0, part, usize::MAX, &one).await.is_err());
        }
        let parameters = source.prepare_parameters()?.execute(&queue).await?;
        destination.prepare_parameters()?.validate(&parameters, &queue).await?;
        for (source_blocks, destination_blocks) in [([2, 0, 1], [3, 1, 2, 0]), ([0, 1, 2], [0, 1, 2, 3])] {
            let saved = source.prepare_export(0, &source_blocks, 1, 7)?.execute(&queue).await?;
            assert_eq!(
                StoredBytes::retained_bytes(saved.ranges().iter().map(EncodedRange::bytes))?,
                layout.history_bytes(1, 7)?
            );
            let nested = saved.ranges()[0].slice(3..9)?.slice(1..3)?;
            assert_eq!((nested.part(), nested.offset(), nested.bytes().len()), (0, 4, 2));
            assert_eq!(
                StoredBytes::retained_bytes([saved.ranges()[0].bytes(), nested.bytes()])?,
                saved.ranges()[0].bytes().len() as u64
            );
            destination
                .prepare_import(0, &destination_blocks, &saved, queue.chunk_bytes())?
                .execute(&queue)
                .await?;
            let restored = destination
                .prepare_export(0, &destination_blocks, 1, 7)?
                .execute(&queue)
                .await?;
            assert_eq!(checkpoint_parts(&saved)?, checkpoint_parts(&restored)?);
        }
        if !parameters.ranges.is_empty() {
            let mut bad = parameters.clone();
            let mut data = bad.ranges[0].bytes.as_tensor()?.as_slice::<u8>()?.to_vec();
            data[0] ^= 1;
            bad.ranges[0].bytes = StoredBytes::host(Tensor::from_vec(data.clone(), &[data.len()])?)?;
            assert!(destination.prepare_parameters()?.validate(&bad, &queue).await.is_err());
        }
        Ok(())
    }
    #[test]
    fn encoded_checkpoint_transfers_bound_temporary_ranges_without_per_page_round_trips() -> Result<()> {
        let blocks: Vec<_> = (0..4096u32).collect();
        for codec in [
            EncodedCodec::Bf16,
            EncodedCodec::Q8,
            EncodedCodec::Fp8,
            EncodedCodec::TurboQuant { bits: [6, 4] },
        ] {
            let layout = EncodedLayout::new(codec, 16, 8, 128);
            let fragments = layout.fragments(&blocks, 4096, 0, 65_536)?;
            assert!(
                fragments.len() < blocks.len() / 8,
                "contiguous pages should share bounded copies"
            );
            assert_eq!(
                fragments.iter().map(|fragment| fragment.2).sum::<usize>(),
                layout.units(0, 65_536)?.len()
            );
            for part in 0..layout.parts() {
                let unit = layout.unit_bytes(part)?;
                assert!(
                    fragments
                        .iter()
                        .all(|fragment| fragment.2 * unit <= ORDERED_COPY_BYTES.max(unit))
                );
            }
        }
        let oversized_page = EncodedLayout::new(EncodedCodec::Fp8, 4096, 8, 128);
        assert!(oversized_page.unit_bytes(0)? > ORDERED_COPY_BYTES);
        assert_eq!(oversized_page.fragments(&[0, 1], 2, 0, 8192)?.len(), 2);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn encoded_checkpoint_roundtrips_exact_codec_bytes_and_reblocks_token_formats() -> Result<()> {
        let device = Device::from_env()?;
        for dim in [13, 33] {
            roundtrip(
                crate::paged::Bf16PagedKv::new(1, 3, 4, 2, dim, &device).await?,
                crate::paged::Bf16PagedKv::new(1, 4, 2, 2, dim, &device).await?,
            )
            .await?;
            #[cfg(feature = "ggml")]
            roundtrip(
                crate::paged::Q8PagedKv::new(1, 3, 4, 2, dim, &device).await?,
                crate::paged::Q8PagedKv::new(1, 4, 2, 2, dim, &device).await?,
            )
            .await?;
            roundtrip(
                crate::paged::Fp8PagedKv::new(1, 3, 4, 2, dim, &device).await?,
                crate::paged::Fp8PagedKv::new(1, 4, 4, 2, dim, &device).await?,
            )
            .await?;
            roundtrip(
                crate::paged::TurboQuantPagedKv::with_bits(1, 3, 4, 2, dim, [6, 4], &device).await?,
                crate::paged::TurboQuantPagedKv::with_bits(1, 4, 2, 2, dim, [6, 4], &device).await?,
            )
            .await?;
        }
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn direct_transfer_movement_matches_previous_contiguous_and_fragmented_paths() -> Result<()> {
        let device = Device::from_env()?;
        let native = !matches!(device, Device::Cpu);
        for blocks in [[0, 1, 2, 3], [0, 2, 4, 6]] {
            let mut source = crate::paged::Bf16PagedKv::new(1, 8, 4, 1, 16, &device).await?;
            let mut direct = crate::paged::Bf16PagedKv::new(1, 8, 4, 1, 16, &device).await?;
            let mut previous = crate::paged::Bf16PagedKv::new(1, 8, 4, 1, 16, &device).await?;
            let layout = source.encoded_layout();
            for (part, plane) in source.encoded_planes(0)?.iter().enumerate() {
                let bytes = (0..plane.numel())
                    .map(|index| (index * 17 + part * 31) as u8)
                    .collect::<Vec<_>>();
                let bytes = Tensor::from_slice_on(&bytes, &[bytes.len()], &device).await?;
                source.write_encoded_part(0, part, 0, &bytes).await?;
            }
            let queue = crate::TransferQueue::new(
                core::slice::from_ref(&device),
                crate::TransferLimits {
                    jobs: 1,
                    retained_bytes: 2048,
                    staging_bytes: 1024,
                    staging_slots: 1,
                },
            )?;
            let saved = source.prepare_export(0, &blocks, 0, 16)?.execute(&queue).await?;
            direct
                .prepare_import(0, &blocks, &saved, queue.chunk_bytes())?
                .execute(&queue)
                .await?;
            let actual = queue.stats();
            let payload = layout.history_bytes(0, 16)?;
            let fragments = layout.fragments(&blocks, 8, 0, 16)?;
            let transfer_calls = (fragments.len() * layout.parts() * 2) as u64;
            assert_eq!(actual.operations, transfer_calls);
            assert_eq!(actual.host_copy_bytes, 2 * payload);
            assert_eq!(actual.device_copy_bytes, 0);
            assert_eq!(actual.device_to_host_bytes, if native { payload } else { 0 });
            assert_eq!(actual.host_to_device_bytes, if native { payload } else { 0 });

            // Execute the previous ordered algorithm as a test-only reference:
            // compact a device fragment, read it back, pack it on the host;
            // then compact each host fragment, upload it and copy into the slab.
            // Counts below describe these explicit allocations/copies, not an
            // allocator trace or a throughput/peak-residency measurement.
            let mut previous_device_temps = 0;
            let mut previous_device_copies = 0;
            for (part, plane) in source.encoded_planes(0)?.iter().enumerate() {
                let unit = layout.unit_bytes(part)?;
                let mut packed = TensorMut::full(0u8, &[16 * unit], &Device::Cpu).await?;
                for &(packed_offset, physical, count) in &fragments {
                    let chunk = plane
                        .narrow(0, physical * unit, count * unit)?
                        .copy()
                        .await?
                        .to_device(&Device::Cpu)
                        .await?;
                    packed.set_region(&[packed_offset * unit], &chunk).await?;
                    if native {
                        previous_device_temps += 1;
                        previous_device_copies += (count * unit) as u64;
                    }
                }
                assert_eq!(&*packed.as_slice::<u8>()?, checkpoint_parts(&saved)?[part]);
                for &(packed_offset, physical, count) in &fragments {
                    let chunk = packed
                        .narrow(0, packed_offset * unit, count * unit)?
                        .copy()
                        .await?
                        .to_device(&device)
                        .await?;
                    previous.write_encoded_part(0, part, physical, &chunk).await?;
                    if native {
                        previous_device_temps += 1;
                        previous_device_copies += (count * unit) as u64;
                    }
                }
            }
            for cache in [&direct, &previous] {
                let restored = cache.prepare_export(0, &blocks, 0, 16)?.execute(&queue).await?;
                assert_eq!(checkpoint_parts(&saved)?, checkpoint_parts(&restored)?);
            }
            assert_eq!(previous_device_copies, if native { 2 * payload } else { 0 });
            eprintln!(
                "encoded_movement blocks={blocks:?} native={native} payload_bytes={payload} transfer_calls={transfer_calls} direct={actual:?} direct_device_temporary_allocations=0 previous_device_copy_bytes={previous_device_copies} previous_device_temporary_allocations={previous_device_temps} persistent_staging_bytes={} peak_staging_slots={}",
                queue.staging_bytes(),
                queue.peak_staging_slots()
            );
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn encoded_checkpoint_accounting_charges_retained_root_and_independent_copies() -> Result<()> {
        let root = Tensor::from_vec(vec![0u8; 64], &[64])?;
        // SAFETY: U8 is valid for every byte pattern; this CPU checkpoint is immutable.
        let region = unsafe { root.storage_region(8..24, crate::StorageFormat::Dense(DType::U8), &[16])? };
        // SAFETY: the nested CPU range also contains only immutable, valid U8 bytes.
        let nested = unsafe { region.storage_region(1..3, crate::StorageFormat::Dense(DType::U8), &[2])? };
        let copy = nested.copy().await?;
        assert_eq!(crate::memory::retained_bytes([&root, &region, &nested])?, 64);
        assert_eq!(crate::memory::retained_bytes([&nested, &copy])?, 66);
        Ok(())
    }
}
