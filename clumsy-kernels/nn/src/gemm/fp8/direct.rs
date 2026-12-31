//! Transposed B puts both inputs in K order. One wave can load a complete
//! matrix step straight into registers without staging or a group barrier.
#[cfg(clumsy_host)]
use super::super as gemm;
use super::super::{
    Fragment,
    MemoryValue,
};
use super::{
    GemmArgs,
    Memory,
    Panels,
    Registers,
    SMALL,
};
use clumsy_compute::{
    CastImpl,
    execution,
    nn::tile::{
        Atom,
        PanelPosition,
        Position,
        Reduction,
    },
    workgroup::Workgroup,
};

pub(super) const WIDTH: usize = 32;
pub(super) const SIDE: usize = 16;
pub(super) const PANELS: Panels = Panels {
    rows: SIDE,
    cols: SIDE,
    depth: 32,
    stages: 0,
};

#[clumsy_compute::kernel(plan)]
pub(super) fn eligible<T: MemoryValue>(args: &GemmArgs<T>) -> bool {
    args.len != 0 && args.m <= SMALL as u32 && args.rhs_strides[0] == 1 && gemm::packed_panels(args, PANELS)
}

#[clumsy_compute::kernel(plan)]
pub(super) fn plan<T: MemoryValue>(
    args: &GemmArgs<T>,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::{
        LaunchDecision,
        LaunchError,
    };
    let jobs = gemm::jobs(args, PANELS)?;
    if jobs == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if !eligible(args) {
        return Err(LaunchError::InvalidWork(
            "expected a short packed FP8 product with transposed B",
        ));
    }
    launch(jobs, context)
}

#[clumsy_compute::kernel(plan)]
pub(super) fn launch(
    jobs: u64,
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::{
        LaunchError,
        LaunchPlan,
    };
    if context.gpu.subgroup_size != WIDTH as u32 {
        return Err(LaunchError::InvalidGeometry("direct FP8 requires a 32-lane subgroup"));
    }
    // Each wave streams many K packets ahead. Wide grids slow down sharply
    // with too many simultaneous streams; stride over the remaining tiles.
    let groups = jobs.min(8 * gemm::vector::units(Some(context.gpu)));
    // At most four tile rows and a u32 column count.
    LaunchPlan::subgroups(jobs * WIDTH as u64, 1, groups, 0, context)
}

// SAFETY: Op is the matching FP8 Mma. The plan admits complete N and K
// panels, aligned rows of both operands and at most four tiles along M.
// Reduction inputs must be readable for every valid output cell.
#[inline(always)]
pub(super) unsafe fn run<
    T: MemoryValue + CastImpl<A>,
    A,
    #[cfg(clumsy_host)] Op: Atom<A = T, B = T, Left = [[A; 16]; 8], Right = [A; 16]>,
    #[cfg(clumsy_hip)] Op: Atom<A = T, B = T, Left = [u32; 4], Right = [u32; 4]>,
    D: MemoryValue,
    R: Reduction<Registers<Op, 1, 1>, 32>,
    F: Fragment<D>,
    const SCALED: bool,
>(
    args: GemmArgs<T, T, D>,
    reduction: R,
    finish: impl Fn(R::State) -> F,
) {
    const {
        assert!(Op::M == SIDE && Op::N == SIDE && Op::ITEMS == WIDTH && size_of::<T>() == 1);
        assert!(SMALL == 2 * SIDE && Op::K == if cfg!(clumsy_host) { 16 } else { 32 });
        assert!(R::DOT_K == PANELS.depth && PANELS.depth.is_multiple_of(Op::K));
        assert!(F::CELLS * WIDTH == SIDE * SIDE);
    }
    if args.len == 0 {
        return;
    }
    let (m, n, count) = (args.m as usize, args.n as usize, args.k as usize / PANELS.depth);
    let rows = if SCALED {
        args.m.div_ceil(SIDE as u32)
    } else if m > SIDE {
        2
    } else {
        1
    };
    let mut job = execution::workgroup_id_x() as usize;
    while job < rows as usize * (n / SIDE) {
        // Adjacent waves share a B panel. Four tile rows at most, so even
        // the last job of a u32-wide product fits a 32-bit divide.
        let (row, col) = if SCALED {
            ((job as u32 % rows) as usize * SIDE, (job as u32 / rows) as usize * SIDE)
        } else if rows == 2 {
            (job % 2 * SIDE, job / 2 * SIDE)
        } else {
            (0, job * SIDE)
        };
        // SAFETY: every lane participates. Duplicate the last valid row for
        // padding, then discard its extra results. Tiles write disjoint cells.
        unsafe {
            Workgroup::<_, WIDTH>::new(()).phase_linear(
                #[inline(always)]
                |item, _| {
                    let a = |r: usize| {
                        args.lhs
                            .offset_elements((row + r).min(m - 1) * args.lhs_strides[0] as usize)
                    };
                    let b = args
                        .rhs
                        .offset_elements((col + item as usize % SIDE) * args.rhs_strides[1] as usize);
                    #[cfg(clumsy_host)]
                    let load = |k| {
                        let read = |base: clumsy_compute::memory::Global<T>| {
                            core::array::from_fn(|j| base.get(k + j).cast_into())
                        };
                        let left = core::array::from_fn(|i| read(a(Op::cell(item, i).0 as usize)));
                        (left, read(b))
                    };
                    #[cfg(clumsy_hip)]
                    let load = |k| {
                        // Each half-wave supplies eight bytes of both K16 steps.
                        let read = |base: clumsy_compute::memory::Global<T>| {
                            let at = base.offset_elements(k + item as usize / SIDE * 8);
                            let [x, y] = at.load_aligned::<[u32; 2]>();
                            let [z, w] = at.offset_elements(16).load_aligned::<[u32; 2]>();
                            [x, y, z, w]
                        };
                        (read(a(item as usize % SIDE)), read(b))
                    };
                    let output = Position {
                        batch: 0,
                        row: row as u32,
                        col: col as u32,
                        rows: (m - row).min(SIDE) as u32,
                        cols: SIDE as u32,
                        item,
                    };
                    let mut sum = R::zero();
                    let mut consume = |panel: usize, last| {
                        let k = panel * PANELS.depth;
                        let at = PanelPosition {
                            output,
                            batch_offsets: [0; 2],
                            k,
                            last,
                        };
                        reduction.partial(&mut sum, at, |acc| {
                            for step in 0..PANELS.depth / Op::K {
                                let (left, right) = load(k + step * Op::K);
                                Op::mac(left, right, &mut acc[0][0]);
                            }
                        });
                    };
                    // Give the scaled reduction static K128 boundaries. The
                    // raw accumulator streams through K without group checks.
                    const BURST: usize = 4;
                    let bursts = if SCALED { count / BURST } else { 0 };
                    for burst in 0..bursts {
                        #[cfg_attr(clumsy_hip, rustc_unroll(full))]
                        for i in 0..BURST {
                            let panel = burst * BURST + i;
                            consume(panel, i + 1 == BURST && panel + 1 == count);
                        }
                    }
                    for panel in bursts * BURST..count {
                        consume(panel, panel + 1 == count);
                    }
                    let out = finish(sum);
                    #[cfg_attr(clumsy_hip, rustc_unroll(full))]
                    for cell in 0..F::CELLS {
                        let (r, c) = Op::cell(item, cell);
                        let r = row + r as usize;
                        if r < m {
                            args.output.set(r * n + col + c as usize, out.get(cell));
                        }
                    }
                },
            );
        }
        job += execution::num_workgroups_x() as usize;
    }
}
