//! Byte footprints share the same validated physical tables as attention.
use super::*;
use std::ops::Range;
pub(super) type Footprints = Vec<(usize, Vec<Range<usize>>)>;
fn merge(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    ranges.sort_unstable_by_key(|range| range.start);
    let mut result: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        if let Some(last) = result.last_mut()
            && range.start <= last.end
        {
            last.end = last.end.max(range.end);
        } else {
            result.push(range);
        }
    }
    result
}
impl PagedBatch {
    pub(super) fn append_ranges(&self, parts: &[(usize, usize)], pages: bool) -> Result<Vec<Range<usize>>> {
        let mut ranges = Vec::new();
        for &(base, width) in parts {
            for &slot in &self.slots_host {
                let unit = if pages { slot / self.block_size } else { slot } as usize;
                let start = unit
                    .checked_mul(width)
                    .and_then(|offset| base.checked_add(offset))
                    .context("KV write footprint overflow")?;
                ranges.push(start..start.checked_add(width).context("KV write footprint overflow")?);
            }
        }
        Ok(merge(ranges))
    }
    /// Full visible pages are conservative for partial tails and windows. Private
    /// restore pages are absent from these tables. Read-only exports need no
    /// narrowed read declaration, keeping the normal attention path constant-time.
    pub(super) fn read_parts(&self, parts: &[(usize, &Tensor)]) -> Result<Footprints> {
        if self.block_size == 0 {
            return Ok(Vec::new());
        }
        let mut result = Vec::new();
        for &(operand, plane) in parts {
            if !plane.storage().has_range_writers() {
                continue;
            }
            let span = plane.byte_span()?;
            ensure!(
                plane.layout().is_contiguous() && span.len().is_multiple_of(self.block_count as usize),
                "invalid KV read plane footprint"
            );
            result.push((
                operand,
                self.read_page_ranges(span.start, span.len() / self.block_count as usize)?,
            ));
        }
        Ok(result)
    }
    pub(super) fn read_page_ranges(&self, base: usize, page_bytes: usize) -> Result<Vec<Range<usize>>> {
        let mut ranges = Vec::new();
        for &page in &self.tables_host {
            if page == u32::MAX {
                continue;
            }
            ensure!(page < self.block_count, "KV read footprint has invalid page");
            let start = (page as usize)
                .checked_mul(page_bytes)
                .and_then(|offset| base.checked_add(offset))
                .context("KV read footprint overflow")?;
            ranges.push(start..start.checked_add(page_bytes).context("KV read footprint overflow")?);
        }
        Ok(merge(ranges))
    }
}
