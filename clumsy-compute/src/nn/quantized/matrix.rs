//! BF16 matrix tiles with a format-owned encoded-weight accessor.
use super::Matmul;
use crate::{
    BF16,
    execution,
    layout::{
        ByteOffset,
        Layout,
        Mapping,
        XorSwizzle,
    },
    matrix::MatrixEngine,
    memory::{
        LaunchShared,
        Memory,
        ReadWrite,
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
pub const SHARED: LaunchShared<BF16> = LaunchShared::first((BM + BN) * BK);
const WORKGROUP_SIZE: usize = SUBGROUPS * crate::subgroup::DEFAULT_LANES;
const STRIDED_PANELS: usize = 2;

/// Shared storage for the strided worker's consecutive K32 subpanels.
pub const fn strided_shared<const COLUMNS: usize>() -> LaunchShared<BF16> {
    assert!(COLUMNS > 0 && COLUMNS <= BN);
    LaunchShared::first((BM + COLUMNS) * BK * STRIDED_PANELS)
}

/// Stage each decoded weight panel once per workgroup and reuse it across BF16
/// activation rows. Matrix products retain F32 fragments until output narrowing.
/// The matrix engine owns reduction order within each K16 product.
///
/// # Safety
/// Complete nonempty M-by-N output batches, M>=16 and K>=64, with unit K
/// strides. Sources, offsets and broadcast metadata satisfy Matmul's memory
/// contract; all index arithmetic fits usize. `decode` must return the BF16
/// reconstruction of every selected absolute logical weight index. Output is
/// disjoint and writable for len elements. Scratch is exclusive, 16-byte aligned
/// and SHARED.bytes() bytes long. Native launches use SUBGROUPS full subgroups and unit
/// grid/workgroup Y/Z. All lanes participate in every phase/barrier. CPU executes
/// the same staging and matrix phases for every logical subgroup.
#[inline(always)]
pub unsafe fn run<E: MatrixEngine<Input = BF16>, const NT: usize>(
    args: &Matmul<impl Memory<BF16>, impl Memory<u8>, impl Memory<BF16, Access: Writable>, impl Memory<u64>>,
    scratch: impl Memory<BF16, Access = ReadWrite>,
    decode: impl Fn(usize) -> BF16,
) {
    const { assert!(NT * E::N == BN / 2) };
    unsafe { run_inner::<E, NT, BN, 1>(args, scratch, 1, 1, ByteOffset(0), decode) };
}

/// Matrix tiles for strided dense RHS inputs. Both logical RHS strides
/// are applied before decode; the unit-K format worker keeps its literal stride.
/// # Safety
/// The memory, convergence and M/K extent contracts of run apply,
/// except RHS K stride may vary. COLUMNS is a positive multiple of NT*E::N,
/// at most BN, and its matrix fragments fit within SUBGROUPS physical subgroups.
/// Scratch is exclusive, 16-byte aligned and covers
/// `strided_shared::<COLUMNS>().bytes()` bytes. K32 subpanels preserve aligned
/// 16-byte packets and are published together before consumption. Both operands are zero
/// beyond K, including any unused subpanel in the final K64 group.
/// Subgroups without an output fragment still stage inputs and join both barriers.
#[inline(always)]
pub unsafe fn run_strided<E: MatrixEngine<Input = BF16>, const NT: usize, const COLUMNS: usize>(
    args: &Matmul<impl Memory<BF16>, impl Memory<u8>, impl Memory<BF16, Access: Writable>, impl Memory<u64>>,
    scratch: impl Memory<BF16, Access = ReadWrite>,
    decode: impl Fn(usize) -> BF16,
) {
    // Each operand row is 64 bytes. XOR row bits 1:2 into byte bits 4:5
    // to distribute eight matrix-load rows across the bank groups, retaining
    // the 16-byte packets and each row's full extent.
    // Copy adjacent columns in strips of at most eight. The width divides
    // COLUMNS so every K32 cell has one writer, including narrow tiles.
    let copy_columns = 1usize << COLUMNS.trailing_zeros().min(3);
    unsafe {
        run_inner::<E, NT, COLUMNS, STRIDED_PANELS>(
            args,
            scratch,
            args.rhs_strides[0],
            copy_columns,
            XorSwizzle::<2, 4, 3>,
            decode,
        )
    };
}

#[inline(always)]
unsafe fn run_inner<E: MatrixEngine<Input = BF16>, const NT: usize, const COLUMNS: usize, const PANELS: usize>(
    args: &Matmul<impl Memory<BF16>, impl Memory<u8>, impl Memory<BF16, Access: Writable>, impl Memory<u64>>,
    scratch: impl Memory<BF16, Access = ReadWrite>,
    rhs_k_stride: usize,
    copy_columns: usize,
    swizzle: impl Mapping<Input = usize, Output = usize> + Copy,
    decode: impl Fn(usize) -> BF16,
) {
    const {
        assert!(PANELS > 0);
        assert!(E::M == 16 && E::K == 16 && NT > 0 && E::N > 0);
        assert!(COLUMNS > 0 && COLUMNS <= BN && COLUMNS.is_multiple_of(NT * E::N));
        assert!(BM / E::M * (COLUMNS / (NT * E::N)) <= SUBGROUPS);
        assert!(E::LANES == crate::subgroup::DEFAULT_LANES);
    }
    if args.len == 0 {
        return;
    }
    let bytes = scratch.cast::<u8>();
    let columns = COLUMNS;
    let rows = BM;
    let column_subgroups = COLUMNS / (NT * E::N);
    let accumulator_subgroups = rows / E::M * column_subgroups;
    let a_layout = Layout::row_major::<BF16>([rows, BK]).then(swizzle);
    let b_layout = Layout::strided_bytes([BK, columns], [2, BK * 2])
        .then(swizzle)
        .then(ByteOffset(rows * BK * 2));
    let tile_columns = args.n.div_ceil(columns);
    let per_batch = args.m.div_ceil(rows) * tile_columns;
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
        let row = local / tile_columns * rows;
        let column = local % tile_columns * columns;
        let (left, right) = unsafe { args.offsets(row, column, batch) };
        let mut accumulators = WorkgroupValue::<_, SUBGROUPS>::from_fn(
            #[inline(always)]
            |_| E::zero::<NT>(),
        );
        let mut workers = Workgroup::<_, WORKGROUP_SIZE>::new(());
        for macro_k in (0..args.k).step_by(BK * PANELS) {
            workers.phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, _| {
                    // The configured worker is launched with exactly SUBGROUPS full subgroups.
                    unsafe {
                        crate::device_assume!(work_item.index < WORKGROUP_SIZE as u32, "matrix::copy_local_id");
                    }
                    for subpanel in 0..PANELS {
                        let panel = macro_k + subpanel * BK;
                        let scratch = scratch.offset_elements(subpanel * (rows + columns) * BK);
                        for pos in (work_item.index as usize..rows * BK).step_by(WORKGROUP_SIZE) {
                            let r = pos / BK;
                            let inner = panel + pos % BK;
                            let value = if row + r < args.m && inner < args.k {
                                unsafe { args.lhs.get(left + r * args.lhs_strides[0] + inner) }
                            } else {
                                BF16::from_bits(0)
                            };
                            unsafe { scratch.set(swizzle.map(pos * 2) / 2, value) };
                        }
                        for pos in (work_item.index as usize..columns * BK).step_by(WORKGROUP_SIZE) {
                            let c = pos % copy_columns + pos / (BK * copy_columns) * copy_columns;
                            let k = pos / copy_columns % BK;
                            let inner = panel + k;
                            let value = if column + c < args.n && inner < args.k {
                                decode(right + c * args.rhs_strides[1] + inner * rhs_k_stride)
                            } else {
                                BF16::from_bits(0)
                            };
                            unsafe { scratch.set(rows * BK + swizzle.map((c * BK + k) * 2) / 2, value) };
                        }
                    }
                },
            );
            unsafe { crate::workgroup::shared_barrier() };
            accumulators.for_each_mut(
                #[inline(always)]
                |subgroup, sum| unsafe {
                    if subgroup as usize >= accumulator_subgroups {
                        return;
                    }
                    for subpanel in 0..PANELS {
                        let bytes = bytes.offset_elements(subpanel * (rows + columns) * BK * 2);
                        for inner in (0..BK).step_by(E::K) {
                            E::accumulate::<NT>(
                                sum,
                                E::load_a(&bytes, a_layout, [(subgroup as usize / column_subgroups) * E::M, inner]),
                                E::load_b::<NT, true>(
                                    &bytes,
                                    b_layout,
                                    [inner, (subgroup as usize % column_subgroups) * NT * E::N],
                                ),
                            );
                        }
                    }
                },
            );
            unsafe { crate::workgroup::shared_barrier() };
        }
        accumulators.for_each(
            #[inline(always)]
            |subgroup, sum| {
                if subgroup as usize >= accumulator_subgroups {
                    return;
                }
                E::for_each::<NT, true>(
                    sum,
                    #[inline(always)]
                    |[r, c], value| {
                        let r = row + (subgroup as usize / column_subgroups) * E::M + r;
                        let c = column + (subgroup as usize % column_subgroups) * NT * E::N + c;
                        if r < args.m && c < args.n {
                            unsafe {
                                args.output
                                    .set((batch * args.m + r) * args.n + c, BF16::from_f32(value))
                            };
                        }
                    },
                );
            },
        );
    }
}
