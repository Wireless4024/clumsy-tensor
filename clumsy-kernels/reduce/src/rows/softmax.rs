//! ATen softmax forward, with in-place CPU/CUDA/HIP worker state.
//! See THIRD_PARTY_NOTICES.md for the pinned donor and BSD-3-Clause license.
#[cfg(clumsy_host)]
use crate::arguments::RowArgs;
use crate::{
    arguments::RowArgsView,
    row_execution::phased::{
        Workgroup,
        each_grid_workgroup,
    },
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
use clumsy_compute::{
    IeeeFloat,
    memory::{
        Memory,
        MemoryValue,
    },
    subgroup::{
        DEFAULT_LANES,
        ShuffleValue,
        SubgroupValue,
    },
};
use core::ops::{
    Add,
    Div,
    Sub,
};

/// Floating-point arithmetic used by the shared softmax forward implementation.
pub trait Element:
    IeeeFloat + MemoryValue + ShuffleValue + PartialOrd + Add<Output = Self> + Sub<Output = Self> + Div<Output = Self>
{
    /// Ordinary exponential, using the device vendor leaf in reference builds.
    fn exp(self) -> Self;
}
impl Element for f32 {
    #[inline(always)]
    fn exp(self) -> Self {
        clumsy_compute::math::exp_f32(self)
    }
}
impl Element for f64 {
    #[inline(always)]
    fn exp(self) -> Self {
        clumsy_compute::math::reference_exp_f64(self)
    }
}

#[clumsy_compute::kernel(plan)]
fn persistent_rows<const LOG: usize>(lanes: u32) -> u64 {
    let width = (1u32 << LOG).min(lanes);
    let batch = if LOG <= 7 { 2 } else { 1 };
    u64::from(128 / width * batch)
}

#[clumsy_compute::kernel(plan)]
pub(crate) fn plan<T, const LOG: usize>(args: &RowArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if admit_persistent::<T, LOG>(args)? == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let rows_per_workgroup = persistent_rows::<LOG>(context.gpu.lanes()?.get());
    grid_plan(args.rows, args.rows.div_ceil(rows_per_workgroup), 128, context)
}

/// Shader grids stride over row groups. Persistent entries pack several
/// rows into 128 invocations; register and stream entries use 1024 per row.
#[clumsy_compute::kernel(plan)]
pub(crate) fn admit_persistent<T, const LOG: usize>(args: &RowArgs<T>) -> Result<u64, LaunchError> {
    if args.rows == 0 || args.cols == 0 {
        return Ok(0);
    }
    if args.cols > 1 << LOG || args.cols > 8192 / size_of::<T>() as u64 {
        return Err(LaunchError::InvalidWork(
            "persistent softmax specialization does not cover this row",
        ));
    }
    let per_group = persistent_rows::<LOG>(DEFAULT_LANES as u32);
    args.rows
        .div_ceil(per_group)
        .checked_mul(128)
        .ok_or(LaunchError::ArithmeticOverflow)
}

#[clumsy_compute::kernel(plan)]
pub(crate) fn admit_stream<T>(args: &RowArgs<T>) -> Result<u64, LaunchError> {
    if args.cols == 0 {
        return Ok(0);
    }
    args.rows.checked_mul(1024).ok_or(LaunchError::ArithmeticOverflow)
}

#[clumsy_compute::kernel(plan)]
pub(crate) fn admit_register<T, const REGS: usize>(args: &RowArgs<T>) -> Result<u64, LaunchError> {
    if args.rows != 0 && args.cols > 1024 * REGS as u64 {
        return Err(LaunchError::InvalidWork(
            "register softmax specialization does not cover this row",
        ));
    }
    admit_stream(args)
}

#[clumsy_compute::kernel(plan)]
fn grid_plan(rows: u64, groups: u64, workgroup_size: u32, context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    let mut remaining = groups;
    let workgroup_size = [workgroup_size, 1, 1];
    let mut workgroup_count = [1; 3];
    for (axis, extent) in workgroup_count.iter_mut().enumerate() {
        let limit = gpu.max_grid(axis, workgroup_size[axis]);
        if limit == 0 {
            return Err(LaunchError::InvalidGeometry("softmax requires nonzero grid limits"));
        }
        *extent = remaining.min(u64::from(limit)) as u32;
        remaining = remaining.div_ceil(u64::from(*extent));
    }
    if remaining != 1 {
        return Err(LaunchError::InvalidGeometry("softmax exceeds device grid capacity"));
    }
    let config = LaunchConfig {
        workgroup_count,
        workgroup_size,
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: rows,
    }))
}

#[derive(Clone, Copy)]
struct Worker<T: Copy, const ITERS: usize, const BATCH: usize> {
    elements: [[T; ITERS]; BATCH],
    maximum: [T; BATCH],
    sum: [T; BATCH],
}

#[clumsy_compute::kernel(plan)]
pub(crate) fn register_plan<T, const REGS: usize>(
    args: &RowArgs<T>,
    _: &(),
    context: &LaunchContext<'_>,
) -> PlanResult {
    let gpu = context.gpu;
    if admit_register::<T, REGS>(args)? == 0 {
        return Ok(LaunchDecision::Skip);
    }
    gpu.lanes()?;
    grid_plan(args.rows, args.rows, 1024, context)
}

/// ATen blockReduceWarp: descending native-subgroup shuffles, partials reduced by
/// the first subgroup, then one shared result broadcast to the complete workgroup.
// Closure adapters carry explicit inlining for native device lowering.
#[allow(clippy::redundant_closure)]
#[inline(always)]
unsafe fn workgroup_reduce<S: Copy, T: Element>(
    workers: &mut Workgroup<S, 1024>,
    partials: impl Memory<T, Access = clumsy_compute::memory::ReadWrite>,
    identity: T,
    read: impl Fn(&S) -> T,
    combine: impl Fn(T, T) -> T,
    mut write: impl FnMut(&mut S, T),
) {
    use clumsy_compute::workgroup;
    let reduce = #[inline(always)]
    |mut values: SubgroupValue<T>| {
        let members = SubgroupValue::full_mask();
        let mut distance = DEFAULT_LANES as u32 / 2;
        #[rustc_unroll(full)]
        while distance != 0 {
            let peers = values.shuffle_down::<{ DEFAULT_LANES as u32 }>(members, SubgroupValue::splat(distance));
            values = values.zip(
                peers,
                #[inline(always)]
                |a, b| combine(a, b),
            );
            distance /= 2;
        }
        values
    };
    workers.subgroup(&read, &reduce, &mut write);
    workgroup::shared_barrier();
    workers.phase::<1024>(
        #[inline(always)]
        |work_item, state| {
            if work_item.index % DEFAULT_LANES as u32 == 0 {
                partials.set((work_item.index / DEFAULT_LANES as u32) as usize, read(state));
            }
        },
    );
    workgroup::shared_barrier();
    workers.phase::<1024>(
        #[inline(always)]
        |work_item, state| {
            write(
                state,
                if work_item.index < 1024 / DEFAULT_LANES as u32 {
                    partials.get(work_item.index as usize)
                } else {
                    identity
                },
            );
        },
    );
    workers.first_subgroup(
        #[inline(always)]
        |workers| {
            workers.subgroup(&read, &reduce, &mut write);
            workers.phase::<1024>(
                #[inline(always)]
                |work_item, state| {
                    if work_item.index == 0 {
                        partials.store(read(state));
                    }
                },
            );
        },
    );
    workgroup::shared_barrier();
    workers.phase::<1024>(
        #[inline(always)]
        |_, state| write(state, partials.load::<T>()),
    );
}

#[derive(Clone, Copy)]
struct RegisterWorker<T: Copy, const REGS: usize> {
    elements: [T; REGS],
    maximum: T,
    sum: T,
}

#[clumsy_compute::kernel(plan)]
pub(crate) fn stream_plan<T>(args: &RowArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    if admit_stream(args)? == 0 {
        return Ok(LaunchDecision::Skip);
    }
    gpu.lanes()?;
    grid_plan(args.rows, args.rows, 1024, context)
}

/// ATen ilpReduce: scalar alignment head, 16-byte vectors, then a scalar tail.
#[inline(always)]
unsafe fn ilp_fold<T: Element + clumsy_compute::VectorElement<16>>(
    source: impl Memory<T>,
    cols: usize,
    local_id: usize,
    shift: usize,
    mut value: T,
    mut combine: impl FnMut(T, T) -> T,
) -> T {
    use clumsy_compute::Simd128;
    let head = if shift == 0 { 0 } else { cols.min(1024 - shift) };
    if shift != 0 && local_id >= shift && local_id - shift < cols {
        value = combine(value, source.get(local_id - shift));
    }
    let remaining = cols - head;
    let vector_end = remaining - remaining % (Simd128::<T>::VALUES * 1024);
    let mut column = local_id * Simd128::<T>::VALUES;
    while column < vector_end {
        let values = source.offset_elements(head + column).load::<Simd128<T>>().into_buffer();
        #[rustc_unroll(full)]
        for lane in 0..Simd128::<T>::VALUES {
            value = combine(value, values.as_ref()[lane]);
        }
        column += 1024 * Simd128::<T>::VALUES;
    }
    column = vector_end + local_id;
    while column < remaining {
        value = combine(value, source.get(head + column));
        column += 1024;
    }
    value
}

#[derive(Clone, Copy)]
struct StreamWorker<T: Copy> {
    maximum: T,
    sum: T,
}

/// # Safety
/// Dense source/output cover rows*cols disjoint elements and launches satisfy
/// stream_plan. Global row/column offsets remain pointer-sized. Alignment heads
/// never access elements before the supplied logical source or output origin.
#[inline(always)]
pub(crate) unsafe fn stream_forward<T: Element + clumsy_compute::VectorElement<16>>(args: &impl RowArgsView<T>) {
    use crate::row_execution::phased::with_scratch;
    use clumsy_compute::Simd128;
    let (rows, cols) = (args.rows() as usize, args.cols() as usize);
    if rows == 0 || cols == 0 {
        return;
    }
    with_scratch::<T, 32>(
        #[inline(always)]
        |partials| {
            each_grid_workgroup(
                rows,
                #[inline(always)]
                |row| {
                    let source = args.source().offset_elements(row * cols);
                    let output = args.output().offset_elements(row * cols);
                    let shift = source.packet_offset(16).unwrap() / size_of::<T>();
                    let output_shift = output.packet_offset(16).unwrap() / size_of::<T>();
                    let mut workers = Workgroup::<_, 1024>::new(StreamWorker {
                        maximum: T::MIN,
                        sum: T::ZERO,
                    });
                    workers.phase::<1024>(
                        #[inline(always)]
                        |work_item, state| {
                            state.maximum = ilp_fold(
                                source,
                                cols,
                                work_item.index as usize,
                                shift,
                                T::MIN,
                                #[inline(always)]
                                |a, b| if a < b { b } else { a },
                            );
                        },
                    );
                    workgroup_reduce(
                        &mut workers,
                        partials,
                        T::MIN,
                        #[inline(always)]
                        |state| state.maximum,
                        #[inline(always)]
                        |a, b| if a < b { b } else { a },
                        #[inline(always)]
                        |state, value| state.maximum = value,
                    );
                    workers.phase::<1024>(
                        #[inline(always)]
                        |work_item, state| {
                            state.sum = ilp_fold(
                                source,
                                cols,
                                work_item.index as usize,
                                shift,
                                T::ZERO,
                                #[inline(always)]
                                |sum, value| sum + (value - state.maximum).exp(),
                            );
                        },
                    );
                    workgroup_reduce(
                        &mut workers,
                        partials,
                        T::ZERO,
                        #[inline(always)]
                        |state| state.sum,
                        #[inline(always)]
                        |a, b| a + b,
                        #[inline(always)]
                        |state, value| state.sum = value,
                    );
                    workers.phase::<1024>(
                        #[inline(always)]
                        |work_item, state| {
                            let index = work_item.index as usize;
                            if shift == output_shift {
                                let head = if shift == 0 { 0 } else { cols.min(1024 - shift) };
                                if shift != 0 && index >= shift && index - shift < cols {
                                    let column = index - shift;
                                    output.set(column, (source.get(column) - state.maximum).exp() / state.sum);
                                }
                                let remaining = cols - head;
                                let vector_end = remaining - remaining % (Simd128::<T>::VALUES * 1024);
                                let mut column = index * Simd128::<T>::VALUES;
                                while column < vector_end {
                                    let mut values =
                                        source.offset_elements(head + column).load::<Simd128<T>>().into_buffer();
                                    #[rustc_unroll(full)]
                                    for lane in 0..Simd128::<T>::VALUES {
                                        values.as_mut()[lane] =
                                            (values.as_ref()[lane] - state.maximum).exp() / state.sum;
                                    }
                                    output
                                        .offset_elements(head + column)
                                        .store(Simd128::<T>::from_buffer(values));
                                    column += 1024 * Simd128::<T>::VALUES;
                                }
                                column = vector_end + index;
                                while column < remaining {
                                    output.set(
                                        head + column,
                                        (source.get(head + column) - state.maximum).exp() / state.sum,
                                    );
                                    column += 1024;
                                }
                            } else {
                                let mut column = index;
                                while column < cols {
                                    output.set(column, (source.get(column) - state.maximum).exp() / state.sum);
                                    column += 1024;
                                }
                            }
                        },
                    );
                },
            );
        },
    );
}

/// # Safety
/// Dense source/output cover rows*cols disjoint elements. REGS covers every
/// work item's 1024-strided inputs and native launches satisfy register_plan.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "constant-trip indexed loops retain the donor's register slots"
)]
pub(crate) unsafe fn register_forward<T: Element, const REGS: usize>(args: &impl RowArgsView<T>) {
    use crate::row_execution::phased::with_scratch;
    const {
        assert!(REGS >= 2 && REGS < 10);
    }
    let (rows, cols) = (args.rows() as usize, args.cols() as u32);
    if rows == 0 || cols == 0 {
        return;
    }
    with_scratch::<T, 32>(
        #[inline(always)]
        |partials| {
            each_grid_workgroup(
                rows,
                #[inline(always)]
                |row| {
                    let mut workers = Workgroup::<_, 1024>::new(RegisterWorker {
                        elements: [T::ZERO; REGS],
                        maximum: T::MIN,
                        sum: T::ZERO,
                    });
                    workers.phase::<1024>(
                        #[inline(always)]
                        |work_item, state| {
                            #[rustc_unroll(full)]
                            for slot in 0..REGS {
                                let column = work_item.index + slot as u32 * 1024;
                                if column < cols {
                                    let value = args.source().get(row * cols as usize + column as usize);
                                    state.elements[slot] = value;
                                    state.maximum = if state.maximum < value { value } else { state.maximum };
                                }
                            }
                        },
                    );
                    workgroup_reduce(
                        &mut workers,
                        partials,
                        T::MIN,
                        #[inline(always)]
                        |state| state.maximum,
                        #[inline(always)]
                        |a, b| if a < b { b } else { a },
                        #[inline(always)]
                        |state, value| state.maximum = value,
                    );
                    workers.phase::<1024>(
                        #[inline(always)]
                        |work_item, state| {
                            #[rustc_unroll(full)]
                            for slot in 0..REGS {
                                if work_item.index + slot as u32 * 1024 < cols {
                                    state.elements[slot] = (state.elements[slot] - state.maximum).exp();
                                    state.sum = state.sum + state.elements[slot];
                                }
                            }
                        },
                    );
                    workgroup_reduce(
                        &mut workers,
                        partials,
                        T::ZERO,
                        #[inline(always)]
                        |state| state.sum,
                        #[inline(always)]
                        |a, b| a + b,
                        #[inline(always)]
                        |state, value| state.sum = value,
                    );
                    workers.phase::<1024>(
                        #[inline(always)]
                        |work_item, state| {
                            #[rustc_unroll(full)]
                            for slot in 0..REGS {
                                let column = work_item.index + slot as u32 * 1024;
                                if column < cols {
                                    args.output()
                                        .set(row * cols as usize + column as usize, state.elements[slot] / state.sum);
                                }
                            }
                        },
                    );
                },
            );
        },
    );
}

/// # Safety
/// Dense source/output cover rows*cols disjoint elements. The selected power of
/// two covers cols, WIDTH is at most the compiled native subgroup, and native launches
/// satisfy plan. CPU executes the same loads, in-place updates, trees and stores.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "constant-trip indexed loops keep the in-place worker arrays in native registers"
)]
pub(crate) unsafe fn forward<T: Element, const WIDTH: u32, const ITERS: usize, const BATCH: usize>(
    args: &impl RowArgsView<T>,
) {
    const {
        assert!(WIDTH.is_power_of_two() && WIDTH as usize <= DEFAULT_LANES && ITERS > 0 && BATCH > 0);
    }
    let (rows, cols) = (args.rows() as usize, args.cols() as u32);
    if rows == 0 || cols == 0 {
        return;
    }
    let rows_per_workgroup = 128 / WIDTH as usize * BATCH;
    each_grid_workgroup(
        rows.div_ceil(rows_per_workgroup),
        #[inline(always)]
        |workgroup_id| {
            let mut workers = Workgroup::<_, 128>::new(Worker {
                elements: [[T::NEG_INFINITY; ITERS]; BATCH],
                maximum: [T::NEG_INFINITY; BATCH],
                sum: [T::ZERO; BATCH],
            });
            workers.phase::<128>(
                #[inline(always)]
                |work_item, state| {
                    let first = (workgroup_id * 128 / WIDTH as usize + (work_item.index / WIDTH) as usize) * BATCH;
                    let lane = work_item.index % WIDTH;
                    let iterations = cols.saturating_sub(lane).div_ceil(WIDTH);
                    #[rustc_unroll(full)]
                    for batch in 0..BATCH {
                        let count = if first + batch < rows { iterations } else { 0 };
                        #[rustc_unroll(full)]
                        for it in 0..ITERS {
                            let column = lane + it as u32 * WIDTH;
                            if (it as u32) < count {
                                state.elements[batch][it] =
                                    args.source().get((first + batch) * cols as usize + column as usize);
                            }
                        }
                    }
                },
            );
            workers.phase::<128>(
                #[inline(always)]
                |_, state| {
                    #[rustc_unroll(full)]
                    for batch in 0..BATCH {
                        let mut maximum = state.elements[batch][0];
                        #[rustc_unroll(full)]
                        for it in 0..ITERS {
                            let value = state.elements[batch][it];
                            maximum = if maximum > value { maximum } else { value };
                        }
                        state.maximum[batch] = maximum;
                    }
                },
            );
            #[rustc_unroll(full)]
            for batch in 0..BATCH {
                workers.subgroup(
                    #[inline(always)]
                    |state| state.maximum[batch],
                    #[inline(always)]
                    |mut values| {
                        let members = SubgroupValue::full_mask();
                        let mut distance = WIDTH / 2;
                        #[rustc_unroll(full)]
                        while distance != 0 {
                            let peers = values.shuffle_xor::<WIDTH>(members, SubgroupValue::splat(distance));
                            values = values.zip(
                                peers,
                                #[inline(always)]
                                |a, b| if a < b { b } else { a },
                            );
                            distance /= 2;
                        }
                        values
                    },
                    #[inline(always)]
                    |state, value| state.maximum[batch] = value,
                );
            }
            workers.phase::<128>(
                #[inline(always)]
                |_, state| {
                    #[rustc_unroll(full)]
                    for batch in 0..BATCH {
                        let mut sum = T::ZERO;
                        #[rustc_unroll(full)]
                        for it in 0..ITERS {
                            state.elements[batch][it] = (state.elements[batch][it] - state.maximum[batch]).exp();
                            sum = sum + state.elements[batch][it];
                        }
                        state.sum[batch] = sum;
                    }
                },
            );
            // Each CPU batch walks the workgroup's simulated subgroups; let LLVM decide whether to duplicate that
            // traversal.
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
            for batch in 0..BATCH {
                workers.subgroup(
                    #[inline(always)]
                    |state| state.sum[batch],
                    #[inline(always)]
                    |mut values| {
                        let members = SubgroupValue::full_mask();
                        let mut distance = WIDTH / 2;
                        #[rustc_unroll(full)]
                        while distance != 0 {
                            let peers = values.shuffle_xor::<WIDTH>(members, SubgroupValue::splat(distance));
                            values = values.zip(
                                peers,
                                #[inline(always)]
                                |a, b| a + b,
                            );
                            distance /= 2;
                        }
                        values
                    },
                    #[inline(always)]
                    |state, value| state.sum[batch] = value,
                );
            }
            workers.phase::<128>(
                #[inline(always)]
                |work_item, state| {
                    let first = (workgroup_id * 128 / WIDTH as usize + (work_item.index / WIDTH) as usize) * BATCH;
                    let lane = work_item.index % WIDTH;
                    let iterations = cols.saturating_sub(lane).div_ceil(WIDTH);
                    #[rustc_unroll(full)]
                    for batch in 0..BATCH {
                        if first + batch >= rows {
                            break;
                        }
                        #[rustc_unroll(full)]
                        for it in 0..ITERS {
                            let column = lane + it as u32 * WIDTH;
                            if it as u32 >= iterations {
                                break;
                            }
                            args.output().set(
                                (first + batch) * cols as usize + column as usize,
                                if state.sum[batch] == T::ZERO {
                                    T::NAN
                                } else {
                                    state.elements[batch][it] / state.sum[batch]
                                },
                            );
                        }
                    }
                },
            );
        },
    );
}
