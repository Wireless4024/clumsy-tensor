//! Shared atoms and fragment-coordinate adapters for the FA2 schedules.
//! Adapted from FlashAttention kernel_traits.h at
//! 6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15. Copyright (c) 2024, Tri Dao.
//! BSD-3-Clause; see LICENSE-FLASH-ATTENTION and THIRD_PARTY_NOTICES.md.
use clumsy_compute::layout::Mapping;

/// Tile the donor's 8-by-32/64 BF16 atom along rows before channel blocks.
#[derive(Clone, Copy)]
pub(super) struct SharedTile<const ROWS: usize, const COLS: usize>;
impl<const ROWS: usize, const COLS: usize> Mapping for SharedTile<ROWS, COLS> {
    type Input = [usize; 2];
    type Output = usize;
    #[inline(always)]
    fn map(&self, [row, col]: [usize; 2]) -> usize {
        const {
            assert!(ROWS % 8 == 0 && COLS % 32 == 0);
        }
        let width = if COLS.is_multiple_of(64) { 64 } else { 32 };
        let mask = if width == 64 { 7 } else { 3 } << 4;
        // Only column-byte bits are swizzled. Keeping the row/channel-tile
        // base separate exposes one lane base plus constant fragment offsets.
        let outer = 2 * ((col / width * ROWS + row) * width);
        let column = 2 * (col % width);
        let swizzle = ((row & 7) * (width / 4)) & mask;
        outer + (column ^ swizzle)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Transposed<L>(pub L);
impl<L: Mapping<Input = [usize; 2], Output = usize>> Mapping for Transposed<L> {
    type Input = [usize; 2];
    type Output = usize;
    #[inline(always)]
    fn map(&self, [row, col]: [usize; 2]) -> usize {
        self.0.map([col, row])
    }
}

/// Donor dQ/dKV MMA value tiles interleave 16-column groups across subgroups.
#[derive(Clone, Copy)]
pub(super) struct ColumnGroups(pub usize, pub usize);
impl ColumnGroups {
    #[inline(always)]
    pub fn column(self, col: usize) -> usize {
        self.0 * 16 + col % 16 + col / 16 * (16 * self.1)
    }
}
impl Mapping for ColumnGroups {
    type Input = [usize; 2];
    type Output = [usize; 2];
    #[inline(always)]
    fn map(&self, [row, col]: [usize; 2]) -> [usize; 2] {
        [row, self.column(col)]
    }
}
