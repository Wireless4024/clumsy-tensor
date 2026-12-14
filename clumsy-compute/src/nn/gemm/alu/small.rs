//! Compact transposed ALU tile with one row and four output columns per work item.
use super::{
    AluMath,
    Dense,
    TileStorage,
};
use crate::{
    FloatConstants,
    execution,
    memory::{
        Memory,
        MemoryInfo,
        ReadWrite,
    },
    workgroup::Workgroup,
};

pub const BM: usize = 8;
pub const BN: usize = 16;
pub const BK: usize = 16;
pub const WORKGROUP_SIZE: usize = 32;

const fn a_stride<T>() -> usize {
    BM + 16 / core::mem::size_of::<T>()
}
pub const fn shared_elements<T>() -> usize {
    BK * (a_stride::<T>() + BN)
}

/// Unbatched dense BT work not already admitted to either ordinary tile.
pub fn tiled<T>(args: &impl Dense<T, Dim = u64>) -> bool {
    args.batch_rank() == 0
        && args.m() > 0
        && args.n() > 0
        && args.k() > 0
        && args.lhs_strides() == [args.k(), 1]
        && args.rhs_strides() == [1, args.k()]
        && !super::tiled::<false, _>(args)
        && !super::tiled::<true, _>(args)
}

#[derive(Clone, Copy)]
struct Accumulators<A: Copy> {
    lo: A,
    hi: A,
}

/// # Safety
/// Dense, disjoint initialized inputs/output admitted by `tiled`, exclusive
/// 16-aligned scratch of `shared_elements` storage values, and a uniform native
/// workgroup of 32 participants with a positive one-dimensional grid.
/// Every participant reaches both shared barriers; only actual K terms enter
/// each ordered accumulator recurrence, including in the last panel.
#[inline(always)]
pub unsafe fn run<M: AluMath, S: Memory<M::Storage, Access = ReadWrite>>(
    args: &impl Dense<M::Storage, Dim = u64>,
    scratch: S,
) where
    M::Storage: TileStorage,
{
    let (m, n, k) = (args.m() as usize, args.n() as usize, args.k() as usize);
    let alignment = (4 * core::mem::size_of::<M::Storage>()).min(16);
    let packed_a = k % 4 == 0 && args.lhs().is_aligned_by(alignment);
    let packed_b = k % 4 == 0 && args.rhs().is_aligned_by(alignment);
    let a_stride = a_stride::<M::Storage>();
    let b_start = BK * a_stride;
    let tiles_n = n.div_ceil(BN);
    let total = m.div_ceil(BM) * tiles_n;
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < total {
        // A zero factor makes total zero, so this loop cannot enter with a
        // zero divisor, even if the tile-count multiplication wrapped.
        unsafe { core::hint::assert_unchecked(tiles_n != 0) };
        let row = tile / tiles_n * BM;
        let col = tile % tiles_n * BN;
        let mut workgroup = Workgroup::<_, WORKGROUP_SIZE>::new(Accumulators {
            lo: M::zero(),
            hi: M::zero(),
        });
        let mut panel = 0;
        while panel < k {
            workgroup.phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, _| {
                    let local_id = work_item.index as usize;
                    if packed_a {
                        // Each work item owns one four-element A packet.
                        if local_id < BM * BK / 4 {
                            let pos = local_id * 4;
                            let r = row + pos / BK;
                            let p = panel + pos % BK;
                            let values = if r < m && p < k {
                                M::Storage::load_columns(args.lhs().offset_elements(r * k + p))
                            } else {
                                [M::Storage::ZERO; 4]
                            };
                            let base = pos % BK * a_stride + pos / BK;
                            scratch.set(base, values[0]);
                            scratch.set(base + a_stride, values[1]);
                            scratch.set(base + 2 * a_stride, values[2]);
                            scratch.set(base + 3 * a_stride, values[3]);
                        }
                    } else {
                        for pos in (local_id..BM * BK).step_by(WORKGROUP_SIZE) {
                            let r = row + pos / BK;
                            let p = panel + pos % BK;
                            let value = if r < m && p < k {
                                args.lhs().get(r * k + p)
                            } else {
                                M::Storage::ZERO
                            };
                            scratch.set(pos % BK * a_stride + pos / BK, value);
                        }
                    }
                    if packed_b {
                        for chunk in 0..BK * BN / (WORKGROUP_SIZE * 4) {
                            let pos = local_id * 4 + chunk * WORKGROUP_SIZE * 4;
                            let p = panel + pos % BK;
                            let c = col + pos / BK;
                            let values = if c < n && p < k {
                                M::Storage::load_columns(args.rhs().offset_elements(c * k + p))
                            } else {
                                [M::Storage::ZERO; 4]
                            };
                            let base = b_start + pos % BK * BN + pos / BK;
                            scratch.set(base, values[0]);
                            scratch.set(base + BN, values[1]);
                            scratch.set(base + 2 * BN, values[2]);
                            scratch.set(base + 3 * BN, values[3]);
                        }
                    } else {
                        for pos in (local_id..BK * BN).step_by(WORKGROUP_SIZE) {
                            let p = panel + pos % BK;
                            let c = col + pos / BK;
                            let value = if c < n && p < k {
                                args.rhs().get(c * k + p)
                            } else {
                                M::Storage::ZERO
                            };
                            scratch.set(b_start + pos % BK * BN + pos / BK, value);
                        }
                    }
                },
            );
            crate::workgroup::shared_barrier();
            workgroup.phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, state| {
                    let local_r = work_item.x as usize / (BN / 4);
                    let local_c = work_item.x as usize % (BN / 4) * 4;
                    let valid = BK.min(k - panel);
                    macro_rules! step {
                        ($p:expr) => {{
                            let p = $p;
                            let a = M::splat(scratch.get(p * a_stride + local_r));
                            let rhs = scratch.offset_elements(b_start + p * BN + local_c);
                            let b = if core::mem::size_of::<M::Storage>() == 1 && core::mem::size_of::<M::Operand>() > 4
                            {
                                [rhs.load::<M::Storage>(), rhs.get(1), rhs.get(2), rhs.get(3)]
                            } else {
                                M::Storage::load_columns(rhs)
                            };
                            state.lo = M::madd(a, M::pair(b[0], b[1]), state.lo);
                            state.hi = M::madd(a, M::pair(b[2], b[3]), state.hi);
                        }};
                    }
                    for p in 0..valid / 2 {
                        step!(p * 2);
                        step!(p * 2 + 1);
                    }
                    if valid % 2 != 0 {
                        step!(valid - 1);
                    }
                },
            );
            crate::workgroup::shared_barrier();
            panel += BK;
        }
        workgroup.phase::<WORKGROUP_SIZE>(
            #[inline(always)]
            |work_item, state| {
                let r = row + work_item.x as usize / (BN / 4);
                let c = col + work_item.x as usize % (BN / 4) * 4;
                if r < m {
                    let lo = M::finish(state.lo);
                    let hi = M::finish(state.hi);
                    if c < n {
                        args.output().set(r * n + c, lo[0]);
                    }
                    if c + 1 < n {
                        args.output().set(r * n + c + 1, lo[1]);
                    }
                    if c + 2 < n {
                        args.output().set(r * n + c + 2, hi[0]);
                    }
                    if c + 3 < n {
                        args.output().set(r * n + c + 3, hi[1]);
                    }
                }
            },
        );
        tile += execution::num_workgroups_x() as usize;
    }
}
