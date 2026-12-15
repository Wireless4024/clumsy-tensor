//! Reusable full-FP32 direct ALU tile and register worker.
use super::{
    Dense,
    fragment::Fragment4,
};
use crate::{
    Simd128,
    execution,
    layout::{
        Layout,
        Mapping,
    },
    memory::{
        AsyncCopyTarget,
        CpAsync,
        Global,
        Memory,
        ReadWrite,
        TiledCopy,
    },
    workgroup::Workgroup,
};
pub type Shape = super::AluGemm<f32, 8, 1, 8, 128, 16, 1>;
pub(super) const BM: usize = Shape::M;
pub(super) const BN: usize = Shape::N;
pub(super) const BK: usize = Shape::K;
const TPAD: usize = 4;
pub const AWORDS: usize = BK * (BM + TPAD);
pub const BWORDS: usize = BK * BN;

/// Full 64×128 direct-A tile with one shared staging slot per operand.
pub(super) struct Panels<S, A> {
    lhs: Global<f32>,
    rhs: Global<f32>,
    n: usize,
    k: usize,
    b_stage: S,
    a_transpose: A,
}

impl<S: Memory<u32, Access = ReadWrite>, A: Memory<f32, Access = ReadWrite>> Panels<S, A>
where
    S::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
    <S::Rebind<u8> as Memory<u8>>::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
{
    #[inline(always)]
    pub(super) fn new(lhs: Global<f32>, rhs: Global<f32>, n: usize, k: usize, b_stage: S, a_transpose: A) -> Self {
        Self {
            lhs,
            rhs,
            n,
            k,
            b_stage,
            a_transpose,
        }
    }

    /// Accumulate consecutive 16-wide panels into one dense output tile.
    /// The caller supplies full aligned tiles and convergent work items as in `run`;
    /// `first_k` is panel-aligned, at least one full panel is assigned, all `steps` panels fit,
    /// and `output` starts at this plane's origin.
    /// In the async schedule `SHARED_ONLY` limits peer barriers to shared memory;
    /// otherwise they also order global memory. Copy completion is unchanged.
    #[inline(always)]
    pub(super) unsafe fn sweep<const BT: bool, const SHARED_ONLY: bool>(
        &self,
        row: usize,
        col: usize,
        first_k: usize,
        steps: usize,
        output: impl Memory<f32, Access = ReadWrite>,
    ) {
        // Keep the empty path outside fragment initialization so the native
        // nonempty path does not clear the accumulator registers twice.
        if steps == 0 {
            return;
        }
        let Self {
            lhs: source_a,
            rhs,
            k,
            n,
            b_stage,
            a_transpose,
        } = *self;
        let source_b = rhs.cast::<u8>();
        let bbytes = b_stage.cast::<u8>();
        let lb = Layout::row_major::<u8>([BK, BN * 4]);
        let copy_b = TiledCopy::<u8, { 256 / crate::subgroup::DEFAULT_LANES }, 16>::new([BK, BN * 4]);
        let mut workgroup = Workgroup::<_, 256>::new((Fragment4::zero(), Fragment4::zero()));
        unsafe {
            let issue = |step, _| {
                let start = first_k + step * BK;
                if !BT {
                    // The nonempty sweep's complete, addressable RHS matrix
                    // proves the byte pitch and every affine offset fit usize.
                    // BT never uses this row-major map, nor does an empty sweep.
                    let gb = Layout::strided_bytes_unchecked([k, n * 4], [n * 4, 1]);
                    copy_b.copy_async_with_hint(
                        super::COPY_PREFETCH,
                        &source_b,
                        gb.tile([BK, BN * 4], [start, col * 4]),
                        &bbytes,
                        lb,
                    );
                }
                Workgroup::<_, 256>::new(()).phase::<256>(
                    #[inline(always)]
                    |work_item, _| {
                        let lane = work_item.x % 32;
                        let subgroup = work_item.x / 32;
                        // Every four lanes cover the full BK=16 K panel of a row,
                        // scattering the four 16-byte global A vectors into BKx68.
                        let r = (subgroup * 8 + lane / 4) as usize;
                        let pbase = ((lane % 4) * 4) as usize;
                        if BT {
                            // Four lanes read one contiguous K panel. XOR its
                            // quartet into column bits 3:4 so the four scatters
                            // hit different banks and consumers stay vec4 aligned.
                            for c in [r, r + BM] {
                                let b = source_b
                                    .cast::<f32>()
                                    .offset_elements((col + c) * k + start + pbase)
                                    .load::<Simd128<f32>>()
                                    .into_buffer();
                                let column = c ^ ((pbase / 4) * 8);
                                // Literal packet lanes keep this transpose in registers.
                                b_stage.set(pbase * BN + column, b[0].to_bits());
                                b_stage.set((pbase + 1) * BN + column, b[1].to_bits());
                                b_stage.set((pbase + 2) * BN + column, b[2].to_bits());
                                b_stage.set((pbase + 3) * BN + column, b[3].to_bits());
                            }
                        }
                        let values = source_a
                            .offset_elements((row + r) * k + start + pbase)
                            .load::<Simd128<f32>>()
                            .into_buffer();
                        #[allow(clippy::needless_range_loop, reason = "explicit vector-to-transposed-tile mapping")]
                        for j in 0..4 {
                            a_transpose.set((pbase + j) * (BM + TPAD) + r, values[j]);
                        }
                    },
                );
            };
            let mut consume = |_, _| {
                workgroup.phase::<256>(
                    #[inline(always)]
                    |work_item, (acc00, acc10)| {
                        let local_r = (work_item.x / 32 * 8) as usize;
                        let local_c = (work_item.x % 32 * 4) as usize;
                        for p in 0..BK {
                            let ar = p * (BM + TPAD) + local_r;
                            let a0 = a_transpose.offset_elements(ar).load::<Simd128<f32>>().into_buffer();
                            let a1 = a_transpose.offset_elements(ar + 4).load::<Simd128<f32>>().into_buffer();
                            let b0 = b_stage
                                .cast::<f32>()
                                .offset_elements(p * BN + if BT { local_c ^ ((p / 4) * 8) } else { local_c })
                                .load::<Simd128<f32>>()
                                .into_buffer();
                            acc00.step(a0, b0);
                            acc10.step(a1, b0);
                        }
                    },
                );
            };
            if BT {
                // Both operand copies are synchronous; only workgroup visibility and
                // safe stage reuse require synchronization.
                for step in 0..steps {
                    issue(step, 0);
                    crate::workgroup::shared_barrier();
                    consume(step, 0);
                    crate::workgroup::shared_barrier();
                }
            } else {
                // Peers exchange only the two shared panels; global stores follow the sweep.
                CpAsync::staged_index::<1, SHARED_ONLY, _>(steps, issue, consume);
            }
        }
        workgroup.phase::<256>(
            #[inline(always)]
            |work_item, (acc00, acc10)| {
                let local_r = (work_item.x / 32 * 8) as usize;
                let local_c = (work_item.x % 32 * 4) as usize;
                unsafe {
                    acc00.write_vector(output, n, row + local_r, col + local_c);
                }
                unsafe {
                    acc10.write_vector(output, n, row + local_r + 4, col + local_c);
                }
            },
        );
    }
}

/// # Safety
/// Complete aligned F32 matrices with disjoint output, positive K,
/// row-major A, and B row-major or physically N×K when `BT` is true.
/// M/N/K divisible by Shape::M/N/K, and 256 convergent work items on native targets.
/// `b_stage` and `a_transpose` are disjoint per-workgroup shared allocations of at
/// least BWORDS u32 and AWORDS f32 elements, each aligned to 16 bytes. Neither
/// may alias the matrices or be reused before all workgroup participants return.
#[inline(always)]
pub unsafe fn run<const BT: bool, S: Memory<u32, Access = ReadWrite>, A: Memory<f32, Access = ReadWrite>>(
    args: &impl Dense<f32, Dim = u64>,
    b_stage: S,
    a_transpose: A,
) where
    S::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
    <S::Rebind<u8> as Memory<u8>>::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
{
    let (m, n, k) = (args.m() as usize, args.n() as usize, args.k() as usize);

    let panels = Panels::new(
        Global::new(args.lhs().as_ptr()),
        Global::new(args.rhs().as_ptr()),
        n,
        k,
        b_stage,
        a_transpose,
    );
    let output = unsafe { args.output().read_write() };
    let tiles_n = n / BN;
    let tiles = m / BM * tiles_n;
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < tiles {
        // A zero column count would make tiles zero and the loop inactive.
        let tiles_n = unsafe { core::num::NonZeroUsize::new_unchecked(tiles_n) }.get();
        let row = tile / tiles_n * BM;
        let col = tile % tiles_n * BN;
        unsafe { panels.sweep::<BT, true>(row, col, 0, k / BK, output) };
        tile += execution::num_workgroups_x() as usize;
    }
}
