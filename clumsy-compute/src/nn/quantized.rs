//! Packed matrix products. Weight-only workers retain the input precision;
//! packed vector workers consume signed activation and weight codes.

use crate::memory::Memory;

mod args;
pub use args::*;
pub mod ggml;

/// Logical view, independent of the launch packet and address-space backend.
/// RHS points at the entire allocation, including an optional shared header.
pub struct Matmul<L, R, O, X> {
    pub lhs: L,
    pub rhs: R,
    pub output: O,
    pub axes: X,
    pub len: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lhs_strides: [usize; 2],
    pub rhs_strides: [usize; 2],
    pub batch_rank: usize,
    pub rhs_offset: usize,
}
impl<L, R, O, X: Memory<u64>> Matmul<L, R, O, X> {
    /// # Safety
    /// Nonempty dimensions, initialized broadcast metadata and in-range indices.
    #[inline(always)]
    unsafe fn offsets(&self, row: usize, column: usize, batch: usize) -> (usize, usize) {
        let (left, right) = unsafe { super::batch_offsets(self.axes, self.batch_rank, batch) };
        (
            row * self.lhs_strides[0] + left,
            self.rhs_offset + column * self.rhs_strides[1] + right,
        )
    }
}
