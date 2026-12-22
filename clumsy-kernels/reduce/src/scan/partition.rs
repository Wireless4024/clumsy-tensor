//! Bounded reduce-then-scan partitions. Ordered launches publish all totals
//! before any partition reads its preceding totals; no device-wide polling.
use crate::arguments::{
    RowArgs,
    ScanArgs,
};
use crate::row_execution::phased::{
    Workgroup,
    each_grid_workgroup,
    reduce,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::memory::{
    Memory,
    MemoryInfo,
};
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
use clumsy_compute::{
    Passes,
    TypedKernel,
    launch::Gpu,
    memory::Global,
    ops::NumericalPolicy,
};

const TILE: u64 = 2048;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
const MAX_PARTS: u32 = 512;

/// Fast two-pass scan of one dense row. Partitions contain whole register tiles;
/// their number is bounded independently of row length to limit prefix reads.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
#[derive(Clone, Copy, Debug)]
pub struct ScanPlan {
    cols: u64,
    part_cols: u64,
    parts: u32,
}

#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
impl ScanPlan {
    /// Up to five register tiles retain one launch to amortize the second pass.
    /// Cap the GPU budget at three workgroups per driver occupancy unit to limit
    /// repeated prefix work without forcing full occupancy. Workgroup size
    /// and grid limits still apply; the budget does not guarantee residency.
    /// Without a GPU, the CPU oracle uses the portable 512-partition bound.
    pub fn new(rows: usize, cols: usize, gpu: Option<&Gpu>) -> Option<Self> {
        if !matches!(NumericalPolicy::default(), NumericalPolicy::Fast) || rows != 1 || cols <= 5 * TILE as usize {
            return None;
        }
        let capacity = if let Some(gpu) = gpu {
            gpu.lanes().ok()?;
            if gpu.max_work_items_per_workgroup < 512 || gpu.max_workgroup_size[0] < 512 {
                return None;
            }
            gpu.multiprocessor_count
                .saturating_mul(
                    (gpu.max_work_items_per_multiprocessor / 512)
                        .min(gpu.max_workgroups_per_multiprocessor)
                        .min(3),
                )
                .min(gpu.max_grid(0, 512))
                .min(MAX_PARTS)
        } else {
            MAX_PARTS
        };
        if capacity <= 1 {
            return None;
        }
        let cols = cols as u64;
        let tiles = cols.div_ceil(TILE);
        let part_cols = tiles.div_ceil(u64::from(capacity)).checked_mul(TILE)?;
        let parts = cols.div_ceil(part_cols) as u32;
        Some(Self { cols, part_cols, parts })
    }
    pub fn scratch_len(&self) -> usize {
        self.parts as usize
    }
    pub fn scratch_bytes(&self) -> usize {
        self.scratch_len() * size_of::<f32>()
    }
    /// Source and output cover the complete row and are disjoint. Scratch has
    /// scratch_len exclusive F32 slots, disjoint from both. Execute both passes
    /// in order on every invocation, including graph replay; no initialization
    /// is needed before the first pass overwrites all totals.
    pub fn bind(
        &self,
        source: *const f32,
        output: *mut f32,
        scratch: *mut f32,
        direction: super::ScanDirection,
    ) -> Passes<(TypedKernel<ScanArgs>, ScanArgs)> {
        let args = ScanArgs {
            source: Global::new(source),
            output: Global::new_mut(output),
            partials: Global::new_mut(scratch),
            cols: self.cols,
            part_cols: self.part_cols,
            parts: self.parts,
            reserved: 0,
        };
        let (totals, scan) = match direction {
            super::ScanDirection::Forward => (clumsy_cumsum_part_totals_f32::TYPED, clumsy_cumsum_parts_f32::TYPED),
            super::ScanDirection::Reverse => (
                clumsy_reverse_cumsum_part_totals_f32::TYPED,
                clumsy_reverse_cumsum_parts_f32::TYPED,
            ),
        };
        Passes::new((totals, args), Some((scan, args)))
    }
}

#[clumsy_compute::kernel(plan)]
fn plan(args: &ScanArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.cols == 0
        || args.part_cols == 0
        || !args.part_cols.is_multiple_of(TILE)
        || args.parts == 0
        || args.parts > MAX_PARTS
        || args.cols.div_ceil(args.part_cols) != u64::from(args.parts)
    {
        return Err(LaunchError::InvalidWork(
            "scan requires nonempty contiguous tile partitions and at most 512 totals",
        ));
    }
    let config = LaunchConfig {
        workgroup_count: [args.parts, 1, 1],
        workgroup_size: [512, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: args.cols,
    }))
}

/// Produce the totals consumed by clumsy_cumsum_parts_f32.
/// # Safety
/// Source has cols initialized F32 values. Partials has parts exclusive slots,
/// disjoint from source. Partition metadata satisfies the launch plan; extents
/// fit usize. All 512 work items participate. CUDA/HIP launch one workgroup
/// per partition; a capped shader grid strides over partitions.
#[clumsy_compute::kernel(launch = plan, shader_workgroup = [512, 1, 1])]
pub unsafe fn clumsy_cumsum_part_totals_f32(args: ScanArgs) {
    part_totals::<false>(args);
}

/// Produce totals in reverse logical partition order for the reverse scan.
/// # Safety
/// The forward totals entry's extents, partition and launch contract apply.
#[clumsy_compute::kernel(launch = plan, shader_workgroup = [512, 1, 1])]
pub unsafe fn clumsy_reverse_cumsum_part_totals_f32(args: ScanArgs) {
    part_totals::<true>(args);
}

#[inline(always)]
unsafe fn part_totals<const REVERSE: bool>(args: ScanArgs) {
    each_grid_workgroup(
        args.parts as usize,
        #[inline(always)]
        |part| {
            let start = part * args.part_cols as usize;
            let len = (args.cols as usize - start).min(args.part_cols as usize);
            // Keep a short final partition last in logical order. Reversing
            // physical partition IDs instead would change the arithmetic tree.
            let base = if REVERSE {
                args.cols as usize - start - len
            } else {
                start
            };
            let source = args.source.offset_elements(base);
            let vector = source.offset_elements(if REVERSE { len } else { 0 }).is_aligned_by(16);
            let mut workers = Workgroup::<f32, 512>::with_active(0., 512);
            workers.phase::<512>(
                #[inline(always)]
                |work_item, sum| {
                    let mut sums = [0.; 4];
                    let mut col = work_item.index as usize * 4;
                    while col < len {
                        let values = super::load_fragment::<REVERSE>(source, len, col, vector);
                        #[rustc_unroll(full)]
                        for item in 0..4 {
                            if col + item < len {
                                sums[item] += values[item];
                            }
                        }
                        col += TILE as usize;
                    }
                    *sum = ((sums[0] + sums[1]) + sums[2]) + sums[3];
                },
            );
            reduce(
                &mut workers,
                512,
                0.,
                #[inline(always)]
                |sum| *sum,
                #[inline(always)]
                |a, b| a + b,
                #[inline(always)]
                |sum, value| *sum = value,
            );
            workers.phase::<512>(
                #[inline(always)]
                |work_item, sum| {
                    if work_item.index == 0 {
                        args.partials.set(part, *sum);
                    }
                },
            );
        },
    );
}

/// Scan each contiguous partition with a prefix from earlier partition totals.
/// # Safety
/// Source/output cover cols disjoint initialized/exclusive F32 slots. Partials
/// contains all totals from the immediately preceding totals pass with the same
/// source and partition metadata. All allocations remain live through both
/// passes. Extents fit usize; launch exactly 512 work items per owning workgroup.
#[clumsy_compute::kernel(launch = plan, shader_workgroup = [512, 1, 1])]
pub unsafe fn clumsy_cumsum_parts_f32(args: ScanArgs) {
    part_scans::<false>(args);
}

/// Scan reverse logical partitions using their already published totals.
/// # Safety
/// The forward partition scan's contract applies. Partials must come from the
/// immediately preceding reverse totals pass with the same source and metadata.
#[clumsy_compute::kernel(launch = plan, shader_workgroup = [512, 1, 1])]
pub unsafe fn clumsy_reverse_cumsum_parts_f32(args: ScanArgs) {
    part_scans::<true>(args);
}

#[inline(always)]
unsafe fn part_scans<const REVERSE: bool>(args: ScanArgs) {
    each_grid_workgroup(
        args.parts as usize,
        #[inline(always)]
        |part| {
            let start = part * args.part_cols as usize;
            let len = (args.cols as usize - start).min(args.part_cols as usize);
            let base = if REVERSE {
                args.cols as usize - start - len
            } else {
                start
            };
            super::register_row::<true, REVERSE>(
                RowArgs {
                    source: args.source.offset_elements(base),
                    output: args.output.offset_elements(base),
                    rows: 1,
                    cols: len as u64,
                },
                args.partials,
                part,
            );
        },
    );
}
