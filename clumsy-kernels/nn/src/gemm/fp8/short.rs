//! A short NN grid has few independent groups to cover the transpose's
//! global load latency. Keep one more pair of packets in flight per lane.
use super::super::{
    self as gemm,
    Fragment,
    MemoryValue,
};
use super::{
    GemmArgs,
    LaunchShared,
    Memory,
    Output,
    Panels,
    SMALL,
    Tile,
    WORKGROUP_SIZE,
};
use clumsy_compute::{
    execution,
    memory::CpAsync,
    nn::tile::{
        ColumnPacket,
        PanelLayout,
    },
    workgroup::Workgroup,
};

// Each lane fetches 16 bytes of each operand per panel.
const K: usize = WORKGROUP_SIZE * 16 / SMALL;
const PANELS: Panels = Panels {
    rows: SMALL,
    cols: SMALL,
    depth: K,
    stages: 2,
};

#[clumsy_compute::kernel(plan)]
pub(super) fn eligible<T: MemoryValue>(args: &GemmArgs<T>) -> bool {
    args.len != 0 && args.m <= SMALL as u32 && args.rhs_strides[1] == 1 && gemm::packed_panels(args, PANELS)
}

#[clumsy_compute::kernel(plan)]
pub(super) fn preferred<T: MemoryValue>(args: &GemmArgs<T>, units: u64, vector: bool) -> bool {
    // The extra shared slot pays off through two groups per CU. A single
    // vector has no B reuse: keep GEMV once its 16-column strips can
    // launch more than one group per CU.
    let groups = if vector && args.m == 1 { units / 2 } else { units * 2 };
    args.k >= 4 * K as u32 && u64::from(args.n) <= groups * SMALL as u64
}

#[clumsy_compute::kernel(plan)]
pub(super) fn plan<T: MemoryValue>(
    args: &GemmArgs<T>,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    let jobs = gemm::jobs(args, PANELS)?;
    if jobs != 0 {
        if !eligible(args) {
            return Err(clumsy_compute::launch::LaunchError::InvalidWork(
                "expected a short packed FP8 NN product",
            ));
        }
        gemm::native_lanes(context.gpu)?;
    }
    gemm::plan_tile::<T>(jobs, PANELS, WORKGROUP_SIZE, context)
}

// SAFETY: the plan admits a single tile row, whole N and K panels and
// aligned inputs. Both atoms use K16 column packets and positive byte zero.
#[inline(always)]
pub(super) unsafe fn run<T: MemoryValue, A, Op: Tile<A = T, B = T>>(args: GemmArgs<T>)
where
    Output<Op::Acc, A>: Fragment<T>,
{
    const {
        assert!(Op::M == 16 && Op::N == 16 && Op::ITEMS == 32 && size_of::<T>() == 1);
        assert!(SMALL == 32 && WORKGROUP_SIZE == 4 * Op::ITEMS && K.is_multiple_of(Op::K));
        assert!(matches!(Op::A_LAYOUT, PanelLayout::Rows | PanelLayout::Xor16));
        assert!(matches!(Op::B_LAYOUT, PanelLayout::Columns16));
        assert!(<Output<Op::Acc, A> as Fragment<T>>::CELLS * Op::ITEMS == Op::M * Op::N);
    }
    if args.len == 0 {
        return;
    }
    const SIZE: usize = PANELS.elements();
    let (m, n, count) = (args.m as usize, args.n as usize, args.k as usize / K);
    let stride = execution::num_workgroups_x() as usize;
    let mut job = execution::workgroup_id_x() as usize;
    // SAFETY: all four waves participate even when their rows are padding.
    // They cover disjoint 16×16 outputs, and each lane initializes one
    // packet per operand. Both A slots precede both B slots.
    unsafe {
        LaunchShared::<T>::first(SIZE).with_scratch::<SIZE>(
            #[inline(always)]
            |scratch| {
                let panels = |slot| {
                    (
                        scratch.offset_elements(slot * SMALL * K),
                        scratch.offset_elements((slot + PANELS.stages) * SMALL * K),
                    )
                };
                let unit = |i: u32| (i % 32, i as usize / 64 * 16, i as usize / 32 % 2 * 16);
                while job < n / SMALL {
                    let col = job * SMALL;
                    let mut producers = Workgroup::<_, WORKGROUP_SIZE>::new((0u128, ColumnPacket::<SMALL>::default()));
                    let mut workers = Workgroup::<_, WORKGROUP_SIZE>::new(Op::zero());
                    let fetch = |i: usize, panel: usize| {
                        let row = i * 16 / K;
                        let a = if row < m {
                            // Keep the predicated copy intact; scalarizing this
                            // packet can send the lane's lookahead to scratch.
                            let offset = row * args.lhs_strides[0] as usize + panel * K + i * 16 % K;
                            args.lhs.offset_elements(offset).load_aligned::<u128>()
                        } else {
                            0
                        };
                        let pitch = args.rhs_strides[0];
                        let b = args.rhs.offset_elements(panel * K * pitch as usize + col);
                        (a, ColumnPacket::<SMALL>::load(b.cast(), pitch, i))
                    };
                    producers.phase_linear(|i, next| *next = fetch(i as usize, 0));
                    // The register packet is private. Only publication to one of the
                    // two shared slots participates in the workgroup barrier.
                    CpAsync::staged_shared::<{ PANELS.stages }, true>(
                        count,
                        #[inline(always)]
                        |panel, slot| {
                            let (a, b) = panels(slot);
                            producers.phase_linear(
                                #[inline(always)]
                                |i, next| {
                                    let i = i as usize;
                                    let (left, right) = *next;
                                    if panel + 1 < count {
                                        *next = fetch(i, panel + 1);
                                    }
                                    a.offset_elements(Op::A_LAYOUT.index::<K>(i * 16)).store_aligned(left);
                                    right.store(b.cast(), i);
                                },
                            );
                        },
                        #[inline(always)]
                        |_, slot| {
                            workers.phase_linear(|i, acc| {
                                gemm::consume::<Op, K, SMALL, true>(acc, unit(i), panels(slot), 0, [SMALL, SMALL, K]);
                            });
                        },
                    );
                    workers.phase_linear(|i, acc| {
                        let (item, row, start) = unit(i);
                        let output = Output::<_, A>(*acc, core::marker::PhantomData);
                        #[cfg_attr(clumsy_hip, rustc_unroll(full))]
                        for cell in 0..<Output<Op::Acc, A> as Fragment<T>>::CELLS {
                            let (r, c) = Op::cell(item, cell);
                            let row = row + r as usize;
                            if row < m {
                                args.output.set(row * n + col + start + c as usize, output.get(cell));
                            }
                        }
                    });
                    job += stride;
                }
            },
        );
    }
}
