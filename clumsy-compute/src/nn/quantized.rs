//! Packed matrix products. Weight-only workers retain the input precision;
//! packed vector workers consume signed activation and weight codes.

use crate::{
    Cast,
    CastImpl,
    Contiguous,
    RawTensor,
    encoding::{
        Block,
        Decoded,
        IndexedDecode,
    },
    execution,
    memory::{
        Memory,
        MemoryValue,
        Writable,
    },
    subgroup::{
        DEFAULT_LANES,
        SubgroupValue,
    },
};

mod args;
pub use args::*;
pub mod ggml;
pub mod matrix;
pub mod mxfp8;

/// Formats for which ordinary floating activation × decoded weight products
/// use the FP8 subgroup and matrix workers. GGML block dots do not decode weights
/// to a floating operand in the inner loop.
pub trait Fp8Weight: Block {}
impl Fp8Weight for crate::encoding::ScaledF8E4M3FN {}
impl Fp8Weight for crate::encoding::ScaledF8E5M2 {}
impl Fp8Weight for crate::encoding::BlockScaledF8E4M3FN {}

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

/// A 32-lane group cooperates on each output, sharing K. Reduction order
/// differs from an ordered scalar sum; no input or weight precision is lost.
/// # Safety
/// Validated block/header geometry, logical extents/strides and initialized
/// inputs. Disjoint output; all index arithmetic fits usize. GPU launches use
/// unit grid/workgroup Y/Z. Native execution requires complete 32- or 64-lane
/// subgroups, each containing one or two logical32 outputs. Every lane participates
/// in the reduction, including output/K tails. A shader workgroup is a single
/// logical32 so the entire group reaches each shuffle. CPU evaluates all logical lanes.
#[inline(always)]
pub unsafe fn mmvq<A, B, D>(
    args: &Matmul<impl Memory<A>, impl Memory<u8>, impl Memory<A, Access: Writable>, impl Memory<u64>>,
) where
    A: MemoryValue + CastImpl<f32>,
    D: MemoryValue + CastImpl<f32>,
    f32: CastImpl<A>,
    B: Fp8Weight + IndexedDecode<D>,
{
    if args.len == 0 || args.m == 0 || args.n == 0 {
        return;
    }
    if args.k == 0 {
        RawTensor::new(args.output, Contiguous::new(args.len)).fill(0f32.conv::<A>());
        return;
    }
    let payload = args.rhs.offset_elements(B::HEADER_BYTES).cast::<B>();
    let decoded = Decoded::<B, D, _, _>::new(payload, args.rhs.cast::<B::Parameter>());
    mmvq_outputs(
        args.output,
        args.len,
        #[inline(always)]
        |index, lane| {
            let (left, right) = args.offsets((index / args.n) % args.m, index % args.n, index / args.n / args.m);
            let mut sum = 0f32;
            for inner in (lane..args.k).step_by(32) {
                let a = args.lhs.get(left + inner * args.lhs_strides[1]).conv::<f32>();
                let b = decoded.read(right + inner * args.rhs_strides[0]).conv::<f32>();
                sum += a * b;
            }
            sum
        },
    );
}

// One 32-lane group owns the dot and its XOR reduction, even on a native wave64.
#[inline(always)]
unsafe fn mmvq_outputs<A: MemoryValue>(
    output: impl Memory<A, Access: Writable>,
    len: usize,
    dot: impl Fn(usize, usize) -> f32,
) where
    f32: CastImpl<A>,
{
    let (mut index, stride) = if cfg!(clumsy_spirv) {
        (
            execution::workgroup_id_x() as usize,
            execution::num_workgroups_x() as usize,
        )
    } else if cfg!(any(clumsy_cuda, clumsy_hip)) {
        let (global_id, global_size) = (execution::global_id_x(), execution::global_size_x());
        (global_id / DEFAULT_LANES * (DEFAULT_LANES / 32), global_size / 32)
    } else {
        (0, 1)
    };
    assert!(stride != 0, "MMVQ requires a complete logical 32-lane subgroup");
    while index < len {
        let mut sums = SubgroupValue::<f32>::from_fn(
            #[inline(always)]
            |lane| {
                let index = if DEFAULT_LANES == 32 {
                    index
                } else {
                    index + lane as usize / 32
                };
                if DEFAULT_LANES != 32 && index >= len {
                    return 0.;
                }
                let lane = if DEFAULT_LANES == 32 {
                    lane as usize
                } else {
                    lane as usize % 32
                };
                dot(index, lane)
            },
        );
        for distance in [16, 8, 4, 2, 1] {
            let peers = sums.shuffle_xor::<32>(SubgroupValue::full_mask(), SubgroupValue::splat(distance));
            sums = sums + peers;
        }
        let sums = sums.map(
            #[inline(always)]
            |sum| sum.conv::<A>(),
        );
        if DEFAULT_LANES == 32 {
            sums.write_lane(output.offset_elements(index), 0);
        } else {
            sums.for_each(
                #[inline(always)]
                |lane, sum| {
                    let index = index + lane as usize / 32;
                    if lane % 32 == 0 && index < len {
                        output.set(index, sum);
                    }
                },
            );
        }
        // An unrepresentable next output is past the end, not a return to row zero.
        index = index.saturating_add(stride);
    }
}

pub const BM: usize = 16;
pub const BN: usize = 32;
pub const BK: usize = 32;
pub const WORKGROUP_SIZE: usize = 128;
// B's padded stride makes K-contiguous decode / transposed shared stores
// conflict-free. Shared A is row-major and broadcast during accumulation.
pub const SHARED: crate::memory::LaunchShared<f32> = crate::memory::LaunchShared::first(BM * BK + BK * (BN + 1));

/// Decode each weight tile once and reuse it across BM activation rows. F32
/// staging preserves both operands after their specified conversion; each output
/// accumulates in increasing K order, including partial final panels.
/// # Safety
/// [`mmvq`]'s memory contract. Exactly 128 convergent native work items per workgroup,
/// unit grid/workgroup Y/Z, and exclusive SHARED-sized F32 workgroup memory. Every
/// load is masked before memory access; all work items reach both panel barriers.
/// CPU executes the same phases with one state per logical work item.
#[inline(always)]
pub unsafe fn mmq<A, B, D>(
    args: &Matmul<impl Memory<A>, impl Memory<u8>, impl Memory<A, Access: Writable>, impl Memory<u64>>,
    scratch: impl Memory<f32, Access = crate::memory::ReadWrite>,
) where
    A: MemoryValue + CastImpl<f32>,
    D: MemoryValue + CastImpl<f32>,
    f32: CastImpl<A>,
    B: Fp8Weight + IndexedDecode<D>,
{
    use crate::workgroup::Workgroup;
    if args.len == 0 || args.m == 0 || args.n == 0 {
        return;
    }
    if args.k == 0 {
        RawTensor::new(args.output, Contiguous::new(args.len)).fill(0f32.conv::<A>());
        return;
    }
    let payload = args.rhs.offset_elements(B::HEADER_BYTES).cast::<B>();
    let decoded = Decoded::<B, D, _, _>::new(payload, args.rhs.cast::<B::Parameter>());
    let columns = args.n.div_ceil(BN);
    let tiles_per_batch = args.m.div_ceil(BM) * columns;
    let matrix = args.m * args.n;
    if matrix == 0 || tiles_per_batch == 0 {
        return;
    }
    let tiles = args.len / matrix * tiles_per_batch;
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < tiles {
        let batch = tile / tiles_per_batch;
        let local = tile % tiles_per_batch;
        let row = local / columns * BM;
        let column = local % columns * BN;
        let (left, right) = args.offsets(row, column, batch);
        let mut workers = Workgroup::<_, WORKGROUP_SIZE>::new([0f32; 4]);
        for panel in (0..args.k).step_by(BK) {
            workers.phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, _| {
                    let local_id = work_item.index as usize;
                    for pos in (local_id..BM * BK).step_by(WORKGROUP_SIZE) {
                        let r = pos / BK;
                        let inner = panel + pos % BK;
                        let value = if row + r < args.m && inner < args.k {
                            args.lhs
                                .get(left + r * args.lhs_strides[0] + inner * args.lhs_strides[1])
                                .conv::<f32>()
                        } else {
                            0.
                        };
                        scratch.set(pos, value);
                    }
                    for pos in (local_id..BN * BK).step_by(WORKGROUP_SIZE) {
                        let c = pos / BK;
                        let inner = panel + pos % BK;
                        let value = if column + c < args.n && inner < args.k {
                            decoded
                                .read(right + c * args.rhs_strides[1] + inner * args.rhs_strides[0])
                                .conv::<f32>()
                        } else {
                            0.
                        };
                        scratch.set(BM * BK + (pos % BK) * (BN + 1) + c, value);
                    }
                },
            );
            crate::workgroup::shared_barrier();
            workers.phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, sums| {
                    let lane = (work_item.index % 32) as usize;
                    let subgroup = (work_item.index / 32) as usize;
                    for inner in 0..BK.min(args.k - panel) {
                        let b = scratch.get(BM * BK + inner * (BN + 1) + lane);
                        for i in 0..4 {
                            let a = scratch.get((subgroup * 4 + i) * BK + inner);
                            sums[i] += a * b;
                        }
                    }
                },
            );
            crate::workgroup::shared_barrier();
        }
        workers.phase::<WORKGROUP_SIZE>(
            #[inline(always)]
            |work_item, sums| {
                let lane = (work_item.index % 32) as usize;
                let subgroup = (work_item.index / 32) as usize;
                for i in 0..4 {
                    let r = row + subgroup * 4 + i;
                    let c = column + lane;
                    if r < args.m && c < args.n {
                        args.output.set((batch * args.m + r) * args.n + c, sums[i].conv::<A>());
                    }
                }
            },
        );
        tile = tile.saturating_add(execution::num_workgroups_x() as usize);
    }
}
