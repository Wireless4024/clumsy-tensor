use super::*;
use crate::{
    ReadRange,
    TransferQueue,
    WriteRange,
};

pub struct EncodedExport {
    layout: EncodedLayout,
    start: usize,
    end: usize,
    parts: Vec<ExportPart>,
}
struct ExportPart {
    source: ReadRange,
    bytes: usize,
    fragments: Vec<(usize, Range<usize>)>,
}
pub struct ParameterExport {
    layout: EncodedLayout,
    parts: Vec<ReadRange>,
}
pub struct EncodedImport {
    parts: Vec<(Vec<StoredBytes>, WriteRange)>,
}

impl EncodedExport {
    pub async fn execute_file(
        self,
        queue: &TransferQueue,
        file: clumsy_runtime::fs::File,
        owner: std::rc::Rc<dyn std::any::Any>,
    ) -> Result<(EncodedHistory, Vec<crate::FileChecksum>)> {
        let mut descriptors = Vec::new();
        let mut sources = Vec::new();
        let mut offset = 0u64;
        for (part, plan) in self.parts.into_iter().enumerate() {
            for (packed, range) in plan.fragments {
                sources.push((
                    plan.source.slice(range)?,
                    offset
                        .checked_add(packed as u64)
                        .context("encoded file offset overflow")?,
                ));
            }
            descriptors.push((part, offset, plan.bytes));
            offset = offset
                .checked_add(plan.bytes as u64)
                .context("encoded file extent overflow")?;
        }
        let checksums = queue.download_file_ranges(sources, &file).await?;
        let backing = crate::FileBacking::new(file.clone(), file.metadata().await?, owner)?;
        ensure!(backing.bytes() == offset, "encoded file extent mismatch");
        let ranges = descriptors
            .into_iter()
            .map(|(part, offset, bytes)| EncodedRange::new(part, 0, backing.region(offset, bytes)?))
            .collect::<Result<Vec<_>>>()?;
        Ok((
            EncodedHistory::from_ranges(self.layout, self.start..self.end, ranges)?,
            checksums,
        ))
    }
    pub fn retain(&mut self, owner: std::rc::Rc<dyn std::any::Any>) {
        for part in &mut self.parts {
            part.source.retain(owner.clone());
        }
    }

    pub(super) fn prepare(
        cache: &(impl PagedEncoding + ?Sized),
        layer: usize,
        blocks: &[u32],
        start: usize,
        end: usize,
    ) -> Result<Self> {
        let layout = cache.encoded_layout();
        let fragments = layout.fragments(blocks, cache.encoded_capacity(), start, end)?;
        let planes = cache.encoded_planes(layer)?;
        ensure!(planes.len() == layout.parts(), "encoded plane count mismatch");
        let mut parts = Vec::new();
        if start < end {
            for (part, plane) in planes.iter().enumerate() {
                let unit = layout.unit_bytes(part)?;
                let fragments = fragments
                    .iter()
                    .map(|&(packed, physical, count)| (packed * unit, physical * unit..(physical + count) * unit))
                    .collect::<Vec<_>>();
                let source =
                    plane.lease_read_bytes(&fragments.iter().map(|(_, range)| range.clone()).collect::<Vec<_>>())?;
                parts.push(ExportPart {
                    source,
                    bytes: layout
                        .units(start, end)?
                        .len()
                        .checked_mul(unit)
                        .context("encoded history extent overflow")?,
                    fragments,
                });
            }
        }
        Ok(Self {
            layout,
            start,
            end,
            parts,
        })
    }
    pub async fn execute(self, queue: &TransferQueue) -> Result<EncodedHistory> {
        let mut ranges = Vec::with_capacity(self.parts.len());
        for (part, plan) in self.parts.into_iter().enumerate() {
            let block = self.layout.block_size as usize;
            let units = self.layout.units(self.start, self.end)?;
            let unit = self.layout.unit_bytes(part)?;
            // Physical DMA runs stay coalesced, but eviction owns one page at a
            // time. A sliding window must not pin an expired page's allocation.
            let mut output = (self.start / block..self.end.div_ceil(block))
                .map(|page| {
                    let selected = self
                        .layout
                        .units(self.start.max(page * block), self.end.min((page + 1) * block))?;
                    Ok(((selected.start - units.start) * unit, vec![0u8; selected.len() * unit]))
                })
                .collect::<Result<Vec<_>>>()?;
            ensure!(
                output.iter().map(|(_, bytes)| bytes.len()).sum::<usize>() == plan.bytes,
                "encoded output extent mismatch"
            );
            for (packed, range) in plan.fragments {
                queue
                    .download_chunks(&plan.source.slice(range.clone())?, |offset, bytes| {
                        let start = packed + offset;
                        let end = start + bytes.len();
                        let first = output.partition_point(|(offset, bytes)| offset + bytes.len() <= start);
                        for (target_start, target) in &mut output[first..] {
                            if *target_start >= end {
                                break;
                            }
                            let from = start.max(*target_start);
                            let to = end.min(*target_start + target.len());
                            if from < to {
                                target[from - *target_start..to - *target_start]
                                    .copy_from_slice(&bytes[from - start..to - start]);
                            }
                        }
                        Ok(())
                    })
                    .await?;
            }
            for (offset, bytes) in output {
                let len = bytes.len();
                ranges.push(EncodedRange {
                    part,
                    offset,
                    bytes: StoredBytes::host(Tensor::from_vec(bytes, &[len])?)?,
                });
            }
        }
        let result = EncodedHistory {
            layout: self.layout,
            start: self.start,
            end: self.end,
            ranges,
        };
        result.validate(self.layout, self.start, self.end)?;
        Ok(result)
    }
}
impl ParameterExport {
    pub async fn execute_file(
        self,
        queue: &TransferQueue,
        file: clumsy_runtime::fs::File,
        owner: std::rc::Rc<dyn std::any::Any>,
    ) -> Result<(EncodedParameters, Vec<crate::FileChecksum>)> {
        let mut descriptors = Vec::new();
        let mut sources = Vec::new();
        let mut offset = 0u64;
        for (part, source) in self.parts.into_iter().enumerate() {
            descriptors.push((part, offset, source.len()));
            let bytes = source.len();
            sources.push((source, offset));
            offset = offset
                .checked_add(bytes as u64)
                .context("parameter file extent overflow")?;
        }
        let checksums = queue.download_file_ranges(sources, &file).await?;
        let backing = crate::FileBacking::new(file.clone(), file.metadata().await?, owner)?;
        ensure!(backing.bytes() == offset, "parameter file extent mismatch");
        let ranges = descriptors
            .into_iter()
            .map(|(part, offset, bytes)| EncodedRange::new(part, 0, backing.region(offset, bytes)?))
            .collect::<Result<Vec<_>>>()?;
        Ok((EncodedParameters::from_ranges(self.layout, ranges)?, checksums))
    }
    pub(super) fn prepare(cache: &(impl PagedEncoding + ?Sized)) -> Result<Self> {
        let parts = cache
            .encoded_parameter_views()?
            .iter()
            .map(|value| value.lease_read_bytes(core::slice::from_ref(&(0..value.numel()))))
            .collect::<Result<_>>()?;
        Ok(Self {
            layout: cache.encoded_layout(),
            parts,
        })
    }
    pub async fn execute(self, queue: &TransferQueue) -> Result<EncodedParameters> {
        let mut ranges = Vec::with_capacity(self.parts.len());
        for (part, source) in self.parts.into_iter().enumerate() {
            let mut bytes = vec![0u8; source.len()];
            queue.download_into(&source, &mut bytes).await?;
            ranges.push(EncodedRange {
                part,
                offset: 0,
                bytes: StoredBytes::host(Tensor::from_vec(bytes, &[source.len()])?)?,
            });
        }
        let result = EncodedParameters {
            layout: self.layout,
            ranges,
        };
        result.validate(self.layout)?;
        Ok(result)
    }
    pub async fn validate(self, saved: &EncodedParameters, queue: &TransferQueue) -> Result<()> {
        saved.validate(self.layout)?;
        let local = self.execute(queue).await?;
        ensure!(
            local.ranges.len() == saved.ranges.len(),
            "encoded parameter count mismatch"
        );
        for (left, right) in local.ranges.iter().zip(&saved.ranges) {
            queue.compare_stored(&right.bytes, left.bytes.as_tensor()?).await?;
        }
        Ok(())
    }
}
impl EncodedImport {
    pub fn retain(&mut self, owner: std::rc::Rc<dyn std::any::Any>) {
        for (_, target) in &mut self.parts {
            target.retain(owner.clone());
        }
    }

    pub(super) fn prepare(
        cache: &mut (impl PagedEncoding + ?Sized),
        layer: usize,
        blocks: &[u32],
        history: &EncodedHistory,
        chunk_bytes: usize,
    ) -> Result<Self> {
        ensure!(chunk_bytes > 0, "encoded transfer chunk must be nonzero");
        let layout = cache.encoded_layout();
        history.validate(layout, history.start, history.end)?;
        let fragments = layout.fragments(blocks, cache.encoded_capacity(), history.start, history.end)?;
        let mut parts = Vec::new();
        for part in 0..layout.parts() {
            let unit = layout.unit_bytes(part)?;
            let ranges = history
                .ranges
                .iter()
                .filter(|range| range.part == part)
                .collect::<Vec<_>>();
            for &(packed, physical, count) in &fragments {
                let start = packed * unit;
                let end = (packed + count) * unit;
                for position in (start..end).step_by(chunk_bytes) {
                    let bytes = chunk_bytes.min(end - position);
                    let first = ranges.partition_point(|range| range.offset + range.bytes.len() <= position);
                    let mut source = Vec::new();
                    let mut cursor = position;
                    for range in &ranges[first..] {
                        if range.offset >= position + bytes {
                            break;
                        }
                        ensure!(range.offset <= cursor, "encoded source has a gap");
                        let stop = (position + bytes).min(range.offset + range.bytes.len());
                        source.push(range.bytes.slice(cursor - range.offset..stop - range.offset)?);
                        cursor = stop;
                    }
                    ensure!(cursor == position + bytes, "encoded source is incomplete");
                    let offset = position - start;
                    let target = cache.lease_encoded_destination(
                        layer,
                        part,
                        physical * unit + offset..physical * unit + offset + bytes,
                    )?;
                    parts.push((source, target));
                }
            }
        }
        Ok(Self { parts })
    }
    pub async fn execute(self, queue: &TransferQueue) -> Result<()> {
        queue.upload_stored_batch(self.parts).await
    }
}

pub(in crate::paged) fn destination(storage: &TensorMut, plane: &Tensor, range: Range<usize>) -> Result<WriteRange> {
    ensure!(
        storage.shares_storage(plane) && range.start <= range.end && range.end <= plane.numel(),
        "encoded destination outside its writable plane"
    );
    let base = plane
        .byte_span()?
        .start
        .checked_sub(storage.byte_span()?.start)
        .context("encoded destination origin mismatch")?;
    // SAFETY: this is the codec's actual mutable backing, the checked byte view
    // covers its representation, and the owning restore keeps it unpublished.
    unsafe { storage.lease_write_bytes(base + range.start..base + range.end) }
}
