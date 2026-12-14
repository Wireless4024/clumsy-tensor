//! Optional last-workgroup split-K reduction, with device-scope release/acquire
//! completion counters and vectorized deterministic FP32 epilogue.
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
    Simd128,
    execution,
    memory::{
        AsyncCopyTarget,
        AtomicOp,
        Global,
        Memory,
        ReadWrite,
        Scope,
    },
    workgroup::Workgroup,
};
use core::sync::atomic::Ordering;
const WORKGROUP_SIZE: usize = 256;
#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
pub struct SplitKFusedArgs {
    pub lhs: Global<f32>,
    pub rhs: Global<f32>,
    pub partial: Global<f32, ReadWrite>,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub partitions: u64,
    pub output: Global<f32, ReadWrite>,
    pub completed: Global<u32, ReadWrite>,
}

/// # Safety
/// Inputs, output and partitions*M*N partial cells are disjoint, row-major
/// F32 allocations aligned to 16 bytes. M/N are positive 64/128 multiples,
/// partitions is positive and fits u32, and K is a positive 16*partitions
/// multiple. The (M/64)*(N/128) aligned u32 completion counters are distinct
/// from every other allocation and stream-zeroed before EVERY invocation.
/// All global allocations remain alive until the launch completes.
/// Each native workgroup has 256 convergent work items and exclusive shared
/// buffers of BWORDS u32 and AWORDS f32 elements aligned to 16 bytes, plus one
/// shared u32 for last_arrival. Device-scope release/acquire arrivals publish
/// all partials before the last workgroup becomes the sole output-tile writer.
#[inline(always)]
pub unsafe fn run<
    S: Memory<u32, Access = ReadWrite>,
    A: Memory<f32, Access = ReadWrite>,
    F: Memory<u32, Access = ReadWrite>,
>(
    args: SplitKFusedArgs,
    b_stage: S,
    a_transpose: A,
    last_arrival: F,
) where
    S::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
    <S::Rebind<u8> as Memory<u8>>::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
{
    let (m, n, k) = (args.m as usize, args.n as usize, args.k as usize);
    let split = args.partitions as usize;
    let part_k = k / split;

    let panels = Panels::new(args.lhs, args.rhs, n, k, b_stage, a_transpose);
    let tiles_n = n / BN;
    let tiles_per_part = m / BM * tiles_n;
    let total_tiles = tiles_per_part * split;
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < total_tiles {
        let part = tile / tiles_per_part;
        let local_tile = tile % tiles_per_part;
        let row = local_tile / tiles_n * BM;
        let col = local_tile % tiles_n * BN;
        let first_k = part * part_k;
        let partial = args.partial.offset_elements(part * m * n);
        unsafe { panels.sweep::<false, true>(row, col, first_k, part_k / BK, partial) };
        // Publish the workgroup's complete partial tile before work item 0
        // announces its arrival at the globally shared completion counter.
        unsafe {
            clumsy_compute::workgroup::barrier();
        }
        if execution::local_id_x() == 0 {
            clumsy_compute::memory::fence(Ordering::Release, Scope::Device);
            let previous = unsafe {
                args.completed.offset_elements(local_tile).atomic_rmw(
                    AtomicOp::Add,
                    1u32,
                    Ordering::AcqRel,
                    Scope::Device,
                )
            };
            last_arrival.store(u32::from(previous == (split as u32 - 1)));
        }
        unsafe {
            clumsy_compute::workgroup::barrier();
        }
        if last_arrival.load::<u32>() != 0 {
            Workgroup::<_, WORKGROUP_SIZE>::new(()).phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, _| {
                    let local_id = work_item.index as usize;
                    for offset in (local_id * 4..BM * BN).step_by(WORKGROUP_SIZE * 4) {
                        let r = offset / BN;
                        let c = offset % BN;
                        let index = (row + r) * n + col + c;
                        let mut sum = [0f32; 4];
                        if split == 8 {
                            let p0 = args.partial.offset_elements(index).load::<Simd128<f32>>().into_buffer();
                            let p1 = args
                                .partial
                                .offset_elements(m * n + index)
                                .load::<Simd128<f32>>()
                                .into_buffer();
                            let p2 = args
                                .partial
                                .offset_elements(2 * m * n + index)
                                .load::<Simd128<f32>>()
                                .into_buffer();
                            let p3 = args
                                .partial
                                .offset_elements(3 * m * n + index)
                                .load::<Simd128<f32>>()
                                .into_buffer();
                            let p4 = args
                                .partial
                                .offset_elements(4 * m * n + index)
                                .load::<Simd128<f32>>()
                                .into_buffer();
                            let p5 = args
                                .partial
                                .offset_elements(5 * m * n + index)
                                .load::<Simd128<f32>>()
                                .into_buffer();
                            let p6 = args
                                .partial
                                .offset_elements(6 * m * n + index)
                                .load::<Simd128<f32>>()
                                .into_buffer();
                            let p7 = args
                                .partial
                                .offset_elements(7 * m * n + index)
                                .load::<Simd128<f32>>()
                                .into_buffer();
                            for c in 0..4 {
                                sum[c] += p0[c];
                                sum[c] += p1[c];
                                sum[c] += p2[c];
                                sum[c] += p3[c];
                                sum[c] += p4[c];
                                sum[c] += p5[c];
                                sum[c] += p6[c];
                                sum[c] += p7[c];
                            }
                        } else if split == 4 {
                            let p0 = args.partial.offset_elements(index).load::<Simd128<f32>>().into_buffer();
                            let p1 = args
                                .partial
                                .offset_elements(m * n + index)
                                .load::<Simd128<f32>>()
                                .into_buffer();
                            let p2 = args
                                .partial
                                .offset_elements(2 * m * n + index)
                                .load::<Simd128<f32>>()
                                .into_buffer();
                            let p3 = args
                                .partial
                                .offset_elements(3 * m * n + index)
                                .load::<Simd128<f32>>()
                                .into_buffer();
                            for c in 0..4 {
                                sum[c] += p0[c];
                                sum[c] += p1[c];
                                sum[c] += p2[c];
                                sum[c] += p3[c];
                            }
                        } else {
                            for p in 0..split {
                                let v = args
                                    .partial
                                    .offset_elements(p * m * n + index)
                                    .load::<Simd128<f32>>()
                                    .into_buffer();
                                sum[0] += v[0];
                                sum[1] += v[1];
                                sum[2] += v[2];
                                sum[3] += v[3];
                            }
                        }
                        args.output
                            .offset_elements(index)
                            .store(Simd128::<f32>::from_buffer(sum));
                    }
                },
            );
        }
        unsafe {
            clumsy_compute::workgroup::shared_barrier();
        }
        tile += execution::num_workgroups_x() as usize;
    }
}
