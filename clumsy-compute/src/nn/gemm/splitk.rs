//! Dense FP32 split-K partial output and deterministic standalone reduction.
//! The caller owns stream-ordered partial allocation and phase barriers.
pub use super::direct::{
    AWORDS,
    BWORDS,
};
use super::direct::{
    BK,
    BM,
    BN,
    Panels,
};
use crate::{
    execution,
    memory::{
        AsyncCopyTarget,
        Global,
        Memory,
        ReadWrite,
    },
};
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct SplitKArgs {
    pub lhs: Global<f32>,
    pub rhs: Global<f32>,
    pub partial: Global<f32, ReadWrite>,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub partitions: u64,
}

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct SplitKReduceArgs {
    pub partial: Global<f32>,
    pub output: Global<f32, ReadWrite>,
    pub m: u64,
    pub n: u64,
    pub partitions: u64,
}

/// # Safety
/// All partitions*M*N F32 partials are initialized and visible before this
/// launch, remain alive through completion, and do not alias the M*N output.
/// Dimensions and all byte offsets fit the supplied allocation extents.
#[inline(always)]
pub unsafe fn reduce(args: SplitKReduceArgs) {
    let size = args.m as usize * args.n as usize;
    let mut i = execution::workgroup_id_x() as usize * execution::workgroup_size_x() as usize
        + execution::local_id_x() as usize;
    let stride = execution::num_workgroups_x() as usize * execution::workgroup_size_x() as usize;
    while i < size {
        let mut total = 0f32;
        for part in 0..args.partitions as usize {
            total += args.partial.get(part * size + i);
        }
        args.output.set(i, total);
        i += stride;
    }
}

/// # Safety
/// Row-major F32 inputs and partitions*M*N partial cells are disjoint and
/// 16-byte aligned. M/N are positive 64/128 multiples, partitions is positive,
/// and K is a positive multiple of 16*partitions. Each native workgroup has 256 convergent
/// work items and exclusive 16-byte-aligned shared buffers of
/// BWORDS u32 and AWORDS f32 elements. Inputs/partials outlive the launch;
/// readers of partials are ordered after every partition has completed.
#[inline(always)]
pub unsafe fn partition_64x128<S: Memory<u32, Access = ReadWrite>, A: Memory<f32, Access = ReadWrite>>(
    args: SplitKArgs,
    b_stage: S,
    a_transpose: A,
) where
    S::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
    <S::Rebind<u8> as Memory<u8>>::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
{
    let (m, n, k) = (args.m as usize, args.n as usize, args.k as usize);
    let split = args.partitions as usize;
    let tiles_n = n / BN;
    let tiles_per_part = m / BM * tiles_n;
    if split == 0 || tiles_n == 0 || tiles_per_part == 0 {
        return;
    }
    // Partitions own whole panels. Keep their origins in panel units until
    // the sweep so the last element of a panel fits the index width.
    let panels_per_part = k / split / BK;

    let panels = Panels::new(args.lhs, args.rhs, n, k, b_stage, a_transpose);
    let total_tiles = tiles_per_part * split;
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < total_tiles {
        let part = tile / tiles_per_part;
        let local_tile = tile % tiles_per_part;
        let row = local_tile / tiles_n * BM;
        let col = local_tile % tiles_n * BN;
        let first_k = part * panels_per_part * BK;
        let partial = args.partial.offset_elements(part * m * n);
        unsafe { panels.sweep::<false, true>(row, col, first_k, panels_per_part, partial) };
        tile += execution::num_workgroups_x() as usize;
    }
}
