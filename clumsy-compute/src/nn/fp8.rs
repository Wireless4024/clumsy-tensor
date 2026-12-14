//! Scaled FP8 matrix products with dense F32/F16/BF16 outputs. Both encoded
//! operands retain their bytes through staging and matrix loads. Each K32
//! product starts from zero. Tensorwide and full-row scales apply to the final
//! F32 sum; block scales apply inside the reduction after each K128 group.
use crate::{
    Cast,
    CastImpl,
    execution,
    layout::{
        ByteOffset,
        Layout,
        Mapping,
    },
    matrix::{
        MatrixEngine,
        RowTile,
    },
    memory::{
        LaunchShared,
        Memory,
        MemoryValue,
        ReadWrite,
        RelativeOffset,
        Writable,
    },
    workgroup::{
        Workgroup,
        WorkgroupValue,
    },
};

pub const BM: usize = 32;
pub const BN: usize = 64;
pub const BK: usize = 32;
pub const SUBGROUPS: usize = 4;
pub const SHARED: LaunchShared<u8> = LaunchShared::first((BM + BN) * BK);
const WORKGROUP_SIZE: usize = SUBGROUPS * crate::subgroup::DEFAULT_LANES;
const WN: usize = 2;
const NR: usize = 4;
/// Scale coordinates refer to original physical payload rows. A zero row group
/// selects the legacy tensor-wide multiplier. A zero column group with a
/// nonzero row group selects a complete row; other validated layouts use K128.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, crate::KernelArg)]
pub struct Fp8ScaleLayout {
    pub columns: u64,
    pub row_group: u64,
    pub column_group: u64,
}
impl Fp8ScaleLayout {
    pub const fn scalar(self) -> bool {
        self.row_group == 0
    }
    pub const fn k_grouped(self) -> bool {
        !self.scalar() && self.column_group != 0
    }
    #[inline(always)]
    pub fn index(self, physical: usize) -> usize {
        if self.scalar() {
            return 0;
        }
        let columns = self.columns as usize;
        if self.column_group == 0 {
            return physical / columns;
        }
        (physical / columns / self.row_group as usize) * columns.div_ceil(128) + physical % columns / 128
    }
}

/// Sources point at the first physical FP8 payload byte. Scale pointers address
/// a scalar or the original grid. Offsets and strides are absolute logical FP8
/// value offsets relative to those payload bases, hence count bytes.
pub struct Matmul<L, R, O, X, LS, RS> {
    pub lhs: L,
    pub rhs: R,
    pub lhs_scales: LS,
    pub rhs_scales: RS,
    pub lhs_scale_layout: Fp8ScaleLayout,
    pub rhs_scale_layout: Fp8ScaleLayout,
    pub output: O,
    pub axes: X,
    pub len: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lhs_strides: [usize; 2],
    pub rhs_strides: [usize; 2],
    pub batch_rank: usize,
    pub lhs_offset: usize,
    pub rhs_offset: usize,
}
impl<L, R, O, X: Memory<u64>, LS, RS> Matmul<L, R, O, X, LS, RS> {
    #[inline(always)]
    unsafe fn offsets(&self, row: usize, column: usize, batch: usize) -> (usize, usize) {
        let (left, right) = unsafe { super::batch_offsets(self.axes, self.batch_rank, batch) };
        (
            self.lhs_offset + row * self.lhs_strides[0] + left,
            self.rhs_offset + column * self.rhs_strides[1] + right,
        )
    }
}

/// Load up to four raw codes, respecting the actual logical view's alignment.
#[inline(always)]
unsafe fn pack(source: &impl Memory<u8>, start: usize, stride: usize, valid: usize) -> u32 {
    if valid == 4 && stride == 1 && start.is_multiple_of(4) {
        return unsafe { source.cast::<u32>().get(RelativeOffset::Bytes(start)) };
    }
    let mut word = 0u32;
    for i in 0..valid {
        word |= (unsafe { source.get(start + i * stride) } as u32) << (8 * i);
    }
    word
}

/// Shared masked-tile traversal. Qualified CUDA/HIP targets use native FP8
/// matrix instructions; other targets use the same engine's software atom.
/// Scaling evaluates `(sum * lhs_scale) * rhs_scale` after each K128 group for
/// block operands or once at the end for scalar/full-row operands, then rounds
/// once to T. Scales are never precombined, and no reconstructed F16/BF16 weight
/// rounding is applied.
/// F32 underflow/overflow and each matrix instruction's K32 reduction remain
/// part of this arithmetic contract. Native FP8 partials can lose precision
/// inside one instruction; promotion cannot recover those lost bits.
///
/// # Safety
/// Nonempty output comprises complete M-by-N batches. Payload and scale regions
/// are initialized and correctly aligned, with finite nonnegative full-row scales,
/// positive finite scalar/K128 scales and valid geometry. Grouped K origins and
/// boundaries are aligned to K128. Full-row scales remain constant along K.
/// Logical views and batch metadata address initialized payload bytes of the same FP8 format
/// selected by E; all indexing arithmetic fits usize. Output is disjoint, has
/// len writable T values and remains alive with the sources through execution.
/// Scratch is workgroup-private, 16-aligned and SHARED.bytes() bytes long. Native
/// launches use SUBGROUPS complete native subgroups and unit grid/workgroup Y/Z. Every
/// work item participates in each staging and matrix phase. Empty work and K=0
/// read neither source payload/scales nor batch metadata.
#[inline(always)]
pub unsafe fn run<E: MatrixEngine, T: MemoryValue>(
    args: &Matmul<
        impl Memory<u8>,
        impl Memory<u8>,
        impl Memory<T, Access: Writable>,
        impl Memory<u64>,
        impl Memory<f32>,
        impl Memory<f32>,
    >,
    scratch: impl Memory<u8, Access = ReadWrite>,
) where
    f32: CastImpl<T>,
{
    if args.lhs_scale_layout.k_grouped() || args.rhs_scale_layout.k_grouped() {
        run_policy::<E, T, true>(args, scratch)
    } else {
        run_policy::<E, T, false>(args, scratch)
    }
}

#[inline(always)]
unsafe fn run_policy<E: MatrixEngine, T: MemoryValue, const GROUPED: bool>(
    args: &Matmul<
        impl Memory<u8>,
        impl Memory<u8>,
        impl Memory<T, Access: Writable>,
        impl Memory<u64>,
        impl Memory<f32>,
        impl Memory<f32>,
    >,
    scratch: impl Memory<u8, Access = ReadWrite>,
) where
    f32: CastImpl<T>,
{
    const {
        assert!(E::M == 16 && E::N == 8 && E::K == BK && size_of::<E::Input>() == 1);
        assert!(E::LANES == crate::subgroup::DEFAULT_LANES);
    }
    if args.len == 0 {
        return;
    }
    if args.k == 0 {
        let (start, stride) = if cfg!(any(clumsy_cuda, clumsy_hip)) {
            (execution::global_id_x(), execution::global_size_x())
        } else {
            (0, 1)
        };
        for index in (start..args.len).step_by(stride) {
            unsafe { args.output.set(index, 0f32.conv::<T>()) };
        }
        return;
    }
    let lhs_scale = if GROUPED || !args.lhs_scale_layout.scalar() {
        1.
    } else {
        unsafe { args.lhs_scales.get(0) }
    };
    let rhs_scale = if GROUPED || !args.rhs_scale_layout.scalar() {
        1.
    } else {
        unsafe { args.rhs_scales.get(0) }
    };
    let words = scratch.cast::<u32>();
    let a_layout = Layout::row_major::<u8>([BM, BK]);
    let b_layout = Layout::strided_bytes([BK, BN], [1, BK]).then(ByteOffset(BM * BK));
    let columns = args.n.div_ceil(BN);
    let per_batch = args.m.div_ceil(BM) * columns;
    let total = args.len / (args.m * args.n) * per_batch;
    let (start, stride) = if cfg!(any(clumsy_cuda, clumsy_hip)) {
        (
            execution::workgroup_id_x() as usize,
            execution::num_workgroups_x() as usize,
        )
    } else {
        (0, 1)
    };
    for tile in (start..total).step_by(stride) {
        let batch = tile / per_batch;
        let local = tile % per_batch;
        let row = local / columns * BM;
        let column = local % columns * BN;
        let (left, right) = unsafe { args.offsets(row, column, batch) };
        let mut accumulators = WorkgroupValue::<_, SUBGROUPS>::from_fn(
            #[inline(always)]
            |_| (E::zero::<NR>(), E::zero::<NR>()),
        );
        let mut workers = Workgroup::<_, WORKGROUP_SIZE>::new(());
        for panel in (0..args.k).step_by(BK) {
            workers.phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, _| {
                    for pos in (work_item.index as usize..BM * BK / 4).step_by(WORKGROUP_SIZE) {
                        let r = pos / (BK / 4);
                        let inner = panel + pos % (BK / 4) * 4;
                        let word = if row + r < args.m && inner < args.k {
                            unsafe {
                                pack(
                                    &args.lhs,
                                    left + r * args.lhs_strides[0] + inner * args.lhs_strides[1],
                                    args.lhs_strides[1],
                                    (args.k - inner).min(4),
                                )
                            }
                        } else {
                            0
                        };
                        unsafe { words.set(pos, word) };
                    }
                    for pos in (work_item.index as usize..BN * BK / 4).step_by(WORKGROUP_SIZE) {
                        let c = pos / (BK / 4);
                        let inner = panel + pos % (BK / 4) * 4;
                        let word = if column + c < args.n && inner < args.k {
                            unsafe {
                                pack(
                                    &args.rhs,
                                    right + c * args.rhs_strides[1] + inner * args.rhs_strides[0],
                                    args.rhs_strides[0],
                                    (args.k - inner).min(4),
                                )
                            }
                        } else {
                            0
                        };
                        unsafe { words.set(BM * BK / 4 + pos, word) };
                    }
                },
            );
            // Only scratch values cross work items; the global inputs are read-only.
            unsafe { crate::workgroup::shared_barrier() };
            accumulators.for_each_mut(
                #[inline(always)]
                |subgroup, (sum, group)| unsafe {
                    let mut partial = E::zero::<NR>();
                    E::accumulate::<NR>(
                        &mut partial,
                        E::load_a(&scratch, a_layout, [(subgroup / WN as u32) as usize * E::M, 0]),
                        E::load_b::<NR, true>(&scratch, b_layout, [0, (subgroup % WN as u32) as usize * NR * E::N]),
                    );
                    if GROUPED {
                        E::add_scaled::<NR>(group, &partial, E::Rows::splat_row(1.));
                        if panel + BK >= args.k || (panel + BK).is_multiple_of(128) {
                            let group_start = panel / 128 * 128;
                            E::for_each_mut::<NR, true>(
                                group,
                                #[inline(always)]
                                |[r, c], value| {
                                    let r = (subgroup / WN as u32) as usize * E::M + r;
                                    let c = (subgroup % WN as u32) as usize * NR * E::N + c;
                                    if row + r < args.m && column + c < args.n {
                                        let lp = left + r * args.lhs_strides[0] + group_start * args.lhs_strides[1];
                                        let rp = right + c * args.rhs_strides[1] + group_start * args.rhs_strides[0];
                                        let ls = args.lhs_scales.get(args.lhs_scale_layout.index(lp));
                                        let rs = args.rhs_scales.get(args.rhs_scale_layout.index(rp));
                                        *value = (*value * ls) * rs;
                                    } else {
                                        *value = 0.;
                                    }
                                },
                            );
                            E::add_scaled::<NR>(sum, group, E::Rows::splat_row(1.));
                            *group = E::zero::<NR>();
                        }
                    } else {
                        E::add_scaled::<NR>(sum, &partial, E::Rows::splat_row(1.));
                    }
                },
            );
            unsafe { crate::workgroup::shared_barrier() };
        }
        accumulators.for_each(
            #[inline(always)]
            |subgroup, (sum, _)| {
                E::for_each::<NR, true>(
                    sum,
                    #[inline(always)]
                    |[r, c], value| {
                        let r = row + (subgroup / WN as u32) as usize * E::M + r;
                        let c = column + (subgroup % WN as u32) as usize * NR * E::N + c;
                        if r < args.m && c < args.n {
                            unsafe {
                                args.output.set(
                                    (batch * args.m + r) * args.n + c,
                                    (if GROUPED {
                                        value
                                    } else {
                                        let ls = if args.lhs_scale_layout.scalar() {
                                            lhs_scale
                                        } else {
                                            let physical = left + (r - row) * args.lhs_strides[0];
                                            args.lhs_scales.get(args.lhs_scale_layout.index(physical))
                                        };
                                        let rs = if args.rhs_scale_layout.scalar() {
                                            rhs_scale
                                        } else {
                                            let physical = right + (c - column) * args.rhs_strides[1];
                                            args.rhs_scales.get(args.rhs_scale_layout.index(physical))
                                        };
                                        (value * ls) * rs
                                    })
                                    .conv::<T>(),
                                );
                            }
                        }
                    },
                );
            },
        );
    }
}
