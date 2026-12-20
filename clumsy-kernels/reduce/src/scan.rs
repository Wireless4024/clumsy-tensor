//! Dense F32 row scans with shared CPU/CUDA/HIP execution.
//! ATen Sklansky phases and a Fast register scan adapted from CUB;
//! see ../THIRD_PARTY_NOTICES.md for revisions and licenses.
mod partition;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub use partition::ScanPlan;
pub use partition::{
    clumsy_cumsum_part_totals_f32,
    clumsy_cumsum_parts_f32,
    clumsy_reverse_cumsum_part_totals_f32,
    clumsy_reverse_cumsum_parts_f32,
};

use crate::arguments::RowArgs;
use crate::row_execution::phased::{
    Workgroup,
    each_strided_workgroup,
    with_scratch,
};
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
use clumsy_compute::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Simd128,
    memory::{
        Global,
        Memory,
        MemoryInfo,
        ReadWrite,
    },
    ops::NumericalPolicy,
    subgroup::{
        DEFAULT_LANES,
        SubgroupValue,
    },
    workgroup,
};

/// Logical scan order. Reverse traversal retains the forward scan's arithmetic
/// tree over reversed input and writes each result at its original coordinate.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
#[derive(Clone, Copy, Debug)]
pub enum ScanDirection {
    Forward,
    Reverse,
}

#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
impl ScanDirection {
    pub fn kernel(self) -> clumsy_compute::TypedKernel<RowArgs<f32>> {
        match self {
            Self::Forward => clumsy_cumsum_rows_f32::TYPED,
            Self::Reverse => clumsy_reverse_cumsum_rows_f32::TYPED,
        }
    }
}

#[inline(always)]
fn physical_col<const REVERSE: bool>(cols: usize, col: usize) -> usize {
    if REVERSE { cols - 1 - col } else { col }
}

// Reverse vectors load four ascending addresses ending at their logical first
// value; their registers then follow scan order. Guard tails before reversing.
#[inline(always)]
unsafe fn load_fragment<const REVERSE: bool>(source: Global<f32>, cols: usize, col: usize, vector: bool) -> [f32; 4] {
    if vector && col + 4 <= cols {
        let at = if REVERSE { cols - col - 4 } else { col };
        let values = source.offset_elements(at).load_aligned::<Simd128<f32>>().into_buffer();
        if REVERSE {
            [values[3], values[2], values[1], values[0]]
        } else {
            values
        }
    } else {
        let mut values = [0.; 4];
        #[rustc_unroll(full)]
        for item in 0..4 {
            if col + item < cols {
                values[item] = source.get(physical_col::<REVERSE>(cols, col + item));
            }
        }
        values
    }
}

#[derive(Clone, Copy)]
struct Fragment {
    values: [f32; 4],
    scan: f32,
    prefix: f32,
    carry: f32,
}

#[inline(always)]
#[allow(clippy::assign_op_pattern, reason = "keep the preceding prefix as the left operand")]
unsafe fn subgroup_scan(mut values: SubgroupValue<f32>) -> SubgroupValue<f32> {
    let mut offset = 1u32;
    #[rustc_unroll(full)]
    while offset < DEFAULT_LANES as u32 {
        let previous =
            values.shuffle_up::<{ DEFAULT_LANES as u32 }>(SubgroupValue::full_mask(), SubgroupValue::splat(offset));
        values.zip_mut(
            previous,
            #[inline(always)]
            |lane, value, previous| {
                if lane >= offset {
                    *value = previous + *value;
                }
            },
        );
        offset *= 2;
    }
    values
}

// Scan a dense segment in four-value register fragments. The partitioned
// variant seeds its carry with totals from strictly earlier segments.
#[inline(always)]
unsafe fn register_row<const PARTITIONED: bool, const REVERSE: bool>(
    args: RowArgs<f32>,
    totals: Global<f32, ReadWrite>,
    preceding_parts: usize,
) {
    let cols = args.cols as usize;
    // Reverse fragments are aligned relative to the segment's one-past end.
    let alignment_origin = if REVERSE { cols } else { 0 };
    let vector_source = args.source.offset_elements(alignment_origin).is_aligned_by(16);
    let vector_output = args.output.offset_elements(alignment_origin).is_aligned_by(16);
    const SUBGROUPS: usize = 512 / DEFAULT_LANES;
    let mut workers = Workgroup::<_, 512>::with_active(
        Fragment {
            values: [0.; 4],
            scan: 0.,
            prefix: 0.,
            carry: 0.,
        },
        512,
    );
    with_scratch::<f32, 32>(
        #[inline(always)]
        |partials| {
            if PARTITIONED && preceding_parts != 0 {
                workers.first_subgroup(
                    #[inline(always)]
                    |workers| {
                        workers.phase::<512>(
                            #[inline(always)]
                            |work_item, state| {
                                let mut index = work_item.index as usize;
                                state.scan = 0.;
                                while index < preceding_parts {
                                    state.scan += totals.get(index);
                                    index += DEFAULT_LANES;
                                }
                            },
                        );
                        workers.subgroup(
                            #[inline(always)]
                            |state| state.scan,
                            #[inline(always)]
                            |values| {
                                values.fold_shuffle_down::<{ DEFAULT_LANES as u32 }>(
                                    SubgroupValue::full_mask(),
                                    DEFAULT_LANES as u32 / 2,
                                    #[inline(always)]
                                    |offset| offset / 2,
                                    #[inline(always)]
                                    |a, b| a + b,
                                )
                            },
                            #[inline(always)]
                            |state, value| state.scan = value,
                        );
                        workers.phase::<512>(
                            #[inline(always)]
                            |work_item, state| {
                                if work_item.index == 0 {
                                    partials.set(31, state.scan);
                                }
                            },
                        );
                    },
                );
                workgroup::shared_barrier();
                workers.phase::<512>(
                    #[inline(always)]
                    |_, state| state.carry = partials.get(31),
                );
                // Tile scans use only slots 0..SUBGROUPS. Slot 31 stays intact
                // while every subgroup loads its initial carry, so the first tile
                // needs no additional shared-memory reuse barrier.
            }
            let mut start = 0;
            while start < cols {
                workers.phase::<512>(
                    #[inline(always)]
                    |work_item, state| {
                        let col = start + work_item.index as usize * 4;
                        state.values = load_fragment::<REVERSE>(args.source, cols, col, vector_source);
                        state.scan = ((state.values[0] + state.values[1]) + state.values[2]) + state.values[3];
                    },
                );
                workers.subgroup(
                    #[inline(always)]
                    |state| state.scan,
                    #[inline(always)]
                    |values| subgroup_scan(values),
                    #[inline(always)]
                    |state, value| state.scan = value,
                );
                workers.phase::<512>(
                    #[inline(always)]
                    |work_item, state| {
                        let index = work_item.index as usize;
                        if index % DEFAULT_LANES == DEFAULT_LANES - 1 {
                            partials.set(index / DEFAULT_LANES, state.scan);
                        }
                    },
                );
                workers.subgroup(
                    #[inline(always)]
                    |state| state.scan,
                    #[inline(always)]
                    |values| {
                        let mut previous = values.shuffle_up::<{ DEFAULT_LANES as u32 }>(
                            SubgroupValue::full_mask(),
                            SubgroupValue::splat(1),
                        );
                        previous.for_each_mut(
                            #[inline(always)]
                            |lane, value| {
                                if lane == 0 {
                                    *value = 0.;
                                }
                            },
                        );
                        previous
                    },
                    #[inline(always)]
                    |state, value| state.prefix = value,
                );
                workgroup::shared_barrier();
                workers.phase::<512>(
                    #[inline(always)]
                    |work_item, state| {
                        let index = work_item.index as usize;
                        state.scan = if index < SUBGROUPS { partials.get(index) } else { 0. };
                    },
                );
                workers.subgroup(
                    #[inline(always)]
                    |state| state.scan,
                    #[inline(always)]
                    |values| subgroup_scan(values),
                    #[inline(always)]
                    |state, value| state.scan = value,
                );
                workers.phase::<512>(
                    #[inline(always)]
                    |work_item, state| {
                        let index = work_item.index as usize;
                        if index < SUBGROUPS {
                            partials.set(index, state.scan);
                        }
                    },
                );
                workgroup::shared_barrier();
                workers.phase::<512>(
                    #[inline(always)]
                    |work_item, state| {
                        let index = work_item.index as usize;
                        let subgroup = index / DEFAULT_LANES;
                        let mut prefix = state.carry;
                        if subgroup != 0 {
                            prefix += partials.get(subgroup - 1);
                        }
                        if !index.is_multiple_of(DEFAULT_LANES) {
                            prefix += state.prefix;
                        }
                        #[rustc_unroll(full)]
                        for item in 0..4 {
                            prefix += state.values[item];
                            state.values[item] = prefix;
                        }
                        let col = start + index * 4;
                        if vector_output && col + 4 <= cols {
                            let at = if REVERSE { cols - col - 4 } else { col };
                            let values = if REVERSE {
                                [state.values[3], state.values[2], state.values[1], state.values[0]]
                            } else {
                                state.values
                            };
                            args.output
                                .offset_elements(at)
                                .store_aligned(Simd128::<f32>::from_buffer(values));
                        } else {
                            #[rustc_unroll(full)]
                            for item in 0..4 {
                                if col + item < cols {
                                    args.output
                                        .set(physical_col::<REVERSE>(cols, col + item), state.values[item]);
                                }
                            }
                        }
                        state.carry += partials.get(SUBGROUPS - 1);
                    },
                );
                start += 2048;
                if start < cols {
                    // Every subgroup must finish reading the prefixes before
                    // the next tile overwrites the same shared slots.
                    workgroup::shared_barrier();
                }
            }
        },
    );
}

fn log_width(rows: u64, cols: u64) -> u32 {
    let x = 64 - (cols - 1).leading_zeros();
    let y = 64 - (rows - 1).leading_zeros();
    // Tall, narrow inputs need more rows per workgroup. A negative balance must
    // reach the lower clamp rather than wrap to the widest row allocation.
    ((9 + x).saturating_sub(y) / 2).clamp(4, 9)
}
#[clumsy_compute::kernel(plan)]
fn admit(args: &RowArgs<f32>) -> Result<u64, LaunchError> {
    if args.rows == 0 || args.cols == 0 {
        return Ok(0);
    }
    if args.rows.checked_mul(args.cols).is_none_or(|n| n > i32::MAX as u64) {
        return Err(LaunchError::InvalidWork("shader scan requires fewer than 2^31 values"));
    }
    let rows_per_workgroup = 512u64 >> log_width(args.rows, args.cols);
    Ok(args.rows.div_ceil(rows_per_workgroup) * 512)
}
#[clumsy_compute::kernel(plan)]
fn plan(args: &RowArgs<f32>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    if args.rows == 0 || args.cols == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let rows_per_workgroup = 512u64 >> log_width(args.rows, args.cols);
    let groups = args.rows.div_ceil(rows_per_workgroup);
    let config = LaunchConfig {
        workgroup_count: [groups.min(u64::from(gpu.max_grid(0, 512))) as u32, 1, 1],
        workgroup_size: [512, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: args.rows * args.cols,
    }))
}
/// Inclusive sums of dense rows, with input/output extents `rows*cols`.
/// Fast uses four-value register fragments for a single row exceeding the
/// 1024-value Sklansky tile. Other cases use the row-batched Sklansky scan.
/// F32 rounding follows the selected partition and physical subgroup width.
/// # Safety
/// Source is initialized and output is exclusive and disjoint. All extents fit
/// usize. Native launches use 512 work items; all work items participate in each phase.
#[clumsy_compute::kernel(launch=plan, admit=admit, shader_workgroup=[512,1,1])]
pub unsafe fn clumsy_cumsum_rows_f32(args: RowArgs<f32>) {
    row_scan::<false>(args);
}

/// Inclusive reverse sums with the same tree as reversing each input row,
/// executing clumsy_cumsum_rows_f32, and reversing each output row.
/// # Safety
/// The forward entry's disjoint extents and 512-work-item launch contract apply.
#[clumsy_compute::kernel(launch=plan, shader_workgroup=[512,1,1])]
pub unsafe fn clumsy_reverse_cumsum_rows_f32(args: RowArgs<f32>) {
    row_scan::<true>(args);
}

#[inline(always)]
unsafe fn row_scan<const REVERSE: bool>(args: RowArgs<f32>) {
    if args.rows == 0 || args.cols == 0 {
        return;
    }
    if matches!(NumericalPolicy::default(), NumericalPolicy::Fast) && args.rows == 1 && args.cols > 1024 {
        each_strided_workgroup(
            1,
            #[inline(always)]
            |_| {
                register_row::<false, REVERSE>(args, Global::new_mut(core::ptr::null_mut()), 0);
            },
        );
        return;
    }
    let log = log_width(args.rows, args.cols);
    let width = 1usize << log;
    let rows = args.rows as usize;
    let cols = args.cols as usize;
    let rows_per_workgroup = 512 / width;
    each_strided_workgroup(
        rows.div_ceil(rows_per_workgroup),
        #[inline(always)]
        |group| {
            let mut workers = Workgroup::<f32, 512>::with_active(0., 512);
            with_scratch::<f32, 1024>(
                #[inline(always)]
                |scratch| {
                    let mut start = 0;
                    while start < cols {
                        workers.phase::<512>(
                            #[inline(always)]
                            |work_item, total| {
                                let index = work_item.index as usize;
                                let lane = index % width;
                                let row = group * rows_per_workgroup + index / width;
                                let base = index / width * (2 * width);
                                for half in 0..2 {
                                    let col = start + lane + half * width;
                                    let mut value = if row < rows && col < cols {
                                        args.source.get(row * cols + physical_col::<REVERSE>(cols, col))
                                    } else {
                                        0.
                                    };
                                    if half == 0 && lane == 0 {
                                        value += *total;
                                    }
                                    scratch.set(base + lane + half * width, value);
                                }
                            },
                        );
                        workgroup::shared_barrier();
                        for stage in 0..=log {
                            workers.phase::<512>(
                                #[inline(always)]
                                |work_item, _| {
                                    let index = work_item.index as usize;
                                    let lane = index % width;
                                    let base = index / width * (2 * width);
                                    let span = 1usize << stage;
                                    let a = ((lane >> stage) << (stage + 1)) | span;
                                    let target = base + a + lane % span;
                                    scratch.set(target, scratch.get(target) + scratch.get(base + a - 1));
                                },
                            );
                            workgroup::shared_barrier();
                        }
                        workers.phase::<512>(
                            #[inline(always)]
                            |work_item, total| {
                                let index = work_item.index as usize;
                                let lane = index % width;
                                let row = group * rows_per_workgroup + index / width;
                                let base = index / width * (2 * width);
                                for half in 0..2 {
                                    let col = start + lane + half * width;
                                    if row < rows && col < cols {
                                        args.output.set(
                                            row * cols + physical_col::<REVERSE>(cols, col),
                                            scratch.get(base + lane + half * width),
                                        );
                                    }
                                }
                                *total = scratch.get(base + 2 * width - 1);
                            },
                        );
                        workgroup::shared_barrier();
                        start += 2 * width;
                    }
                },
            );
        },
    );
}
