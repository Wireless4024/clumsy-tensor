//! Same layout/Memory/operator consumer compiled on CPU and NVPTX.
use clumsy_compute::{
    Layout,
    element::offsets_unchecked,
    execution,
    memory::{
        Memory,
        Writable,
    },
    ops::{
        Add,
        BinaryOp,
    },
};

/// Inputs must already share the logical shape (broadcasts expressed as zero
/// strides), and len must be its nonoverflowing count. All selected input
/// offsets must be readable, and output must be disjoint and writable for len.
/// GPU grid/block Y/Z dimensions are one; CPU visits everything sequentially.
#[inline(always)]
pub unsafe fn add<L: Layout, R: Layout, A: Memory<f32>, B: Memory<f32>, O: Memory<f32>>(
    a: &A,
    b: &B,
    out: &O,
    lhs: &L,
    rhs: &R,
    len: usize,
) where
    O::Access: Writable,
{
    for i in (execution::global_id_x()..len).step_by(execution::global_size_x()) {
        let [x, y] = offsets_unchecked(i, lhs, |axis| [lhs.stride_unchecked(axis), rhs.stride_unchecked(axis)]);
        let value = Add.scalar(a.get(x), b.get(y));
        out.set(i, value);
    }
}
