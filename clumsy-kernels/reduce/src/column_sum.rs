//! ATen CUDA's two-axis schedules: subgroup inputs, or coalesced
//! output lanes with descending Y reductions. Global partials use a second
//! invocation with the reference's scalar final fold, without a last-workgroup counter.
use crate::arguments::{
    ColumnOutput,
    ColumnSumArgs,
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
    FloatConstants,
    Simd128,
    VectorElement,
    execution,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
        RelativeOffset::Elements32,
    },
    subgroup::{
        DEFAULT_LANES,
        ShuffleValue,
        SubgroupValue,
    },
    workgroup,
};
use core::ops::Add;

#[clumsy_compute::kernel(plan)]
pub fn plan<T>(args: &ColumnSumArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.reduce_x > 1
        || (args.reduce_x != 0
            && (args.output_vec != 1
                || args.parts != 1
                || args.final_pass != 0
                || args.row_stride == 0
                || (size_of::<T>() != 4 && args.row_stride != 1)
                || args.rows < 128))
    {
        return Err(LaunchError::InvalidWork(
            "column sum requires nonempty partitions and consistent logical32 or workgroup-Y scheduling",
        ));
    }
    schedule_plan(
        &ColumnOutput::from_args(args),
        args.batches,
        args.reduce_x != 0,
        context,
    )
}

// Independent subgroups write final columns directly. Even short split
// tiles need the full Y fold to produce each partition and its padding.
#[inline(always)]
fn independent_outputs(args: &ColumnOutput) -> bool {
    args.parts == 1 && args.final_pass == 0 && args.rows < u64::from(args.height * 16)
}

#[cfg(clumsy_host)]
fn schedule_plan(args: &ColumnOutput, batches: u64, reduce_x: bool, context: &LaunchContext<'_>) -> PlanResult {
    if args.columns == 0
        || args.rows == 0
        || args.parts == 0
        || batches == 0
        || batches > u64::from(u32::MAX)
        || !matches!(args.output_vec, 1 | 2 | 4)
        || args.final_pass > 1
        || args.height != 16 / args.output_vec
    {
        return Err(LaunchError::InvalidWork(
            "column sum requires nonempty partitions and a consistent workgroup-Y schedule",
        ));
    }
    context.gpu.lanes()?;
    let outputs = if reduce_x {
        args.height
    } else if independent_outputs(args) {
        32 * args.output_vec * args.height
    } else {
        32 * args.output_vec
    };
    let groups = args.columns.div_ceil(u64::from(outputs));
    if groups > u64::from(u32::MAX) {
        return Err(LaunchError::InvalidGeometry("column sum grid exceeds u32"));
    }
    let config = LaunchConfig {
        workgroup_count: [
            groups as u32,
            if args.final_pass != 0 { 1 } else { args.parts },
            batches as u32,
        ],
        workgroup_size: [32 * args.height, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: args.columns * args.rows * batches,
    }))
}

/// Launch the same workgroup-Y geometry for a single batch of produced terms.
#[cfg(clumsy_host)]
pub(crate) fn output_plan(args: &ColumnOutput, context: &LaunchContext<'_>) -> PlanResult {
    schedule_plan(args, 1, false, context)
}

/// The logical32 input schedule, independent of whether terms are stored or produced.
#[derive(Clone, Copy)]
pub(crate) struct SubgroupInput {
    pub rows: usize,
    pub columns: usize,
    pub row_stride: usize,
    pub height: usize,
}

/// Keep the materialized term layout's head, four accumulators and tail ordering.
/// Readers supply scalar terms and four consecutive terms in that virtual layout;
/// `shift` is its row origin modulo four elements. The complete sum is available
/// only in lane zero of each logical32 group when `finish` is called.
///
/// # Safety
/// The nonempty extents match a reduce-X ColumnSumArgs. Native launches use
/// workgroup_size_x == 32 * height, complete physical subgroups, and its matching row/grid
/// mapping. Readers must cover those extents; a packet read must
/// return exactly four terms. All readers remain live and immutable, and finish
/// must publish only disjoint valid outputs. On shaders all logical groups
/// reach finish, including the tail: those beyond columns read and write nothing.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // Preserve the four interleaved strided accumulators.
pub(crate) unsafe fn subgroup_input_with<T: FloatConstants + MemoryValue + ShuffleValue + Add<Output = T>>(
    layout: SubgroupInput,
    shift: impl Fn(usize) -> u32,
    scalar: impl Fn(usize, usize) -> T,
    packet: impl Fn(usize, usize) -> [T; 4],
    finish: impl Fn(usize, SubgroupValue<T>),
) {
    let (mut first, step) = if cfg!(clumsy_spirv) {
        // All invocations must rendezvous for the portable shuffle, even
        // when the last group has fewer real columns than logical subgroups.
        (
            execution::workgroup_id_x() as usize * layout.height,
            execution::num_workgroups_x() as usize * layout.height,
        )
    } else if cfg!(any(clumsy_cuda, clumsy_hip)) {
        (
            execution::workgroup_id_x() as usize * layout.height
                + (execution::local_id_x() / DEFAULT_LANES as u32 * (DEFAULT_LANES as u32 / 32)) as usize,
            execution::num_workgroups_x() as usize * layout.height,
        )
    } else {
        (0, 1)
    };
    while first < layout.columns {
        let column = if cfg!(clumsy_spirv) {
            first + execution::local_id_x() as usize / 32
        } else {
            first
        };
        // Both logical32 groups of a wave64 participate, including an odd output tail.
        let mut value = SubgroupValue::<u32>::lanes().map(
            #[inline(always)]
            |lane| {
                let column = if DEFAULT_LANES == 32 {
                    column
                } else {
                    column + (lane / 32) as usize
                };
                if (DEFAULT_LANES != 32 || cfg!(clumsy_spirv)) && column >= layout.columns {
                    return T::ZERO;
                }
                let lane = lane % 32;
                let mut values = [T::ZERO; 4];
                if layout.row_stride == 1 || size_of::<T>() != 4 {
                    let shift = shift(column);
                    let head = if shift == 0 { 0 } else { (4 - shift) as usize };
                    let end = layout.rows - head;
                    if shift != 0 && lane >= shift && lane < 4 {
                        values[0] = values[0] + scalar(column, (lane - shift) as usize);
                    }
                    let mut index = lane as usize;
                    while index < end / 4 {
                        let loaded = packet(column, head + index * 4);
                        for slot in 0..4 {
                            values[slot] = values[slot] + loaded[slot];
                        }
                        index += 32;
                    }
                    let tail = end / 4 * 4 + lane as usize;
                    if tail < end {
                        values[0] = values[0] + scalar(column, head + tail);
                    }
                } else {
                    // Scalar strided inputs retain ATen's four interleaved accumulators.
                    let mut row = lane as usize;
                    while row < layout.rows {
                        for slot in 0..4 {
                            if row < layout.rows {
                                values[slot] = values[slot] + scalar(column, row * layout.row_stride);
                            }
                            row += 32;
                        }
                    }
                }
                ((values[0] + values[1]) + values[2]) + values[3]
            },
        );
        let members = SubgroupValue::full_mask();
        for distance in [16, 8, 4, 2, 1] {
            let other = value.shuffle_down::<32>(members, SubgroupValue::splat(distance));
            value = value.zip(
                other,
                #[inline(always)]
                |a, b| a + b,
            );
        }
        finish(column, value);
        first += step;
    }
}

#[inline(always)]
unsafe fn subgroup_input<T: FloatConstants + MemoryValue + VectorElement<16> + ShuffleValue + Add<Output = T>>(
    args: &ColumnSumArgs<T>,
) {
    let source = #[inline(always)]
    |column: usize| args.source.offset_elements(column * args.column_stride as usize);
    subgroup_input_with(
        SubgroupInput {
            rows: args.rows as usize,
            columns: args.columns as usize,
            row_stride: args.row_stride as usize,
            height: args.height as usize,
        },
        #[inline(always)]
        |column| (source(column).packet_offset(4 * size_of::<T>()).unwrap() / size_of::<T>()) as u32,
        #[inline(always)]
        |column, at| source(column).get(at),
        #[inline(always)]
        |column, at| {
            let mut values = [T::ZERO; 4];
            for packet in 0..4 / Simd128::<T>::VALUES {
                let loaded = source(column)
                    .offset_elements(at + packet * Simd128::<T>::VALUES)
                    .load_aligned::<Simd128<T>>()
                    .into_buffer();
                for item in 0..Simd128::<T>::VALUES {
                    values[packet * Simd128::<T>::VALUES + item] = loaded.as_ref()[item];
                }
            }
            values
        },
        #[inline(always)]
        |column, value| {
            if DEFAULT_LANES == 32 {
                if column < args.columns as usize {
                    value.write_lane(args.output.offset_elements(column), 0);
                }
            } else {
                value.for_each(
                    #[inline(always)]
                    |lane, value| {
                        let column = column + (lane / 32) as usize;
                        if lane % 32 == 0 && column < args.columns as usize {
                            args.output.set(column, value);
                        }
                    },
                );
            }
        },
    );
}

#[inline(always)]
#[allow(clippy::needless_range_loop)] // Vector slots retain their source-stride addressing.
unsafe fn load_output<T: FloatConstants + MemoryValue + VectorElement<16>, const V: usize>(
    args: &ColumnSumArgs<T>,
    row: usize,
    column: usize,
) -> [T; V] {
    let source = args
        .source
        .offset_elements(row * args.row_stride as usize + column * args.column_stride as usize);
    let mut values = [T::ZERO; V];
    if V >= Simd128::<T>::VALUES {
        for packet in 0..V / Simd128::<T>::VALUES {
            let loaded = source
                .offset_elements(packet * Simd128::<T>::VALUES)
                .load_aligned::<Simd128<T>>()
                .into_buffer();
            for item in 0..Simd128::<T>::VALUES {
                values[packet * Simd128::<T>::VALUES + item] = loaded.as_ref()[item];
            }
        }
    } else {
        for item in 0..V {
            values[item] = source.get(item * args.column_stride as usize);
        }
    }
    values
}

#[inline(always)]
#[allow(clippy::needless_range_loop)] // Preserve the final-pass and four-accumulator input partitions.
unsafe fn fold_with<T: FloatConstants + MemoryValue + Add<Output = T>, const V: usize>(
    args: &ColumnOutput,
    group: usize,
    part: usize,
    local_id: u32,
    load: &impl Fn(usize, usize) -> [T; V],
    partial: &impl Fn(usize) -> T,
) -> [T; V] {
    let x = local_id % 32;
    let y = local_id / 32;
    let height = args.height as usize;
    let mut values = [[T::ZERO; V]; 4];
    if args.final_pass != 0 {
        // ATen global_reduce has one accumulator per output, not four.
        let mut index = y as usize;
        while index < args.parts as usize {
            let at = ((group * args.parts as usize + index) * 32 + x as usize) * V;
            for item in 0..V {
                values[0][item] = values[0][item] + partial(at + item);
            }
            index += height;
        }
        return values[0];
    }
    let column = (group * 32 + x as usize) * V;
    if column >= args.columns as usize {
        return values[0];
    }
    // A broadcast can have u32::MAX rows on a 32-bit shader. Keep the
    // lookahead and the advance past the last row wider than a shader index.
    let mut row = u64::from(y) + part as u64 * u64::from(args.height);
    let step = u64::from(args.height) * u64::from(args.parts);
    // F32 uses unpredicated full groups; F64 keeps the guarded-load schedule.
    // Both accumulate the same four interleaved sequences.
    while size_of::<T>() == 4 && row + 3 * step < args.rows {
        #[rustc_unroll(full)]
        for slot in 0..4 {
            let loaded = load((row + slot as u64 * step) as usize, column);
            for item in 0..V {
                values[slot][item] = values[slot][item] + loaded[item];
            }
        }
        row += 4 * step;
    }
    while row < args.rows {
        #[rustc_unroll(full)]
        for slot in 0..4 {
            if row < args.rows {
                let loaded = load(row as usize, column);
                for item in 0..V {
                    values[slot][item] = values[slot][item] + loaded[item];
                }
            }
            row += step;
        }
    }
    let mut result = [T::ZERO; V];
    for item in 0..V {
        result[item] = ((values[0][item] + values[1][item]) + values[2][item]) + values[3][item];
    }
    result
}

/// The workgroup-Y worker with independent first-pass and final-pass readers.
/// Readers follow the selected schedule; padded output columns never call load.
///
/// # Safety
/// Output covers columns or the complete partial layout. The selected vector
/// width divides columns when greater than one, and all indexes fit usize.
/// Load returns exactly V terms for valid row/column pairs; partial reads cover
/// the initialized layout on the final pass. Native launches use output_plan's
/// geometry and every work item participates in all workgroup barriers.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // Register-vector slots map directly to shared reduction slots.
pub(crate) unsafe fn vector_output_with<T: FloatConstants + MemoryValue + Add<Output = T>, const V: usize>(
    args: &ColumnOutput,
    output: Global<T, ReadWrite>,
    load: &impl Fn(usize, usize) -> [T; V],
    partial: &impl Fn(usize) -> T,
) {
    // When fewer than sixteen inputs remain per Y lane, ATen gives each subgroup
    // independent outputs instead of changing the per-output reduction tree.
    if independent_outputs(args) {
        let local = ColumnOutput { height: 1, ..*args };
        // The schedule fixes height = 16 / V, so every short tile spans 512 scalars.
        let groups = (args.columns as usize).div_ceil(512);
        let run = |group: usize| {
            workgroup::WorkItemDomain::Prefix(32 * args.height).for_each_item(
                #[inline(always)]
                |local_id| {
                    let group = group * args.height as usize + (local_id / 32) as usize;
                    let values = fold_with::<T, V>(&local, group, 0, local_id % 32, load, partial);
                    for item in 0..V {
                        let column = (group * 32 + (local_id % 32) as usize) * V + item;
                        if column < args.columns as usize {
                            output.set(column, values[item]);
                        }
                    }
                },
            )
        };
        crate::row_execution::phased::each_workgroup(groups, run);
        return;
    }
    #[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))]
    clumsy_compute::shared_memory!(scratch: [T;512]);
    #[cfg(clumsy_host)]
    let mut storage = [T::ZERO; 512];
    #[cfg(clumsy_host)]
    let scratch = clumsy_compute::memory::Global::new_mut(storage.as_mut_ptr());
    let groups = (args.columns as usize).div_ceil(32 * V);
    let parts = if args.final_pass != 0 { 1 } else { args.parts as usize };
    let run = |group: usize, part: usize| {
        workgroup::WorkItemDomain::Prefix(32 * args.height).for_each_item(
            #[inline(always)]
            |local_id| {
                let values = fold_with::<T, V>(args, group, part, local_id, load, partial);
                for item in 0..V {
                    scratch.set(Elements32(local_id * V as u32 + item as u32), values[item]);
                }
            },
        );
        workgroup::shared_barrier();
        let mut distance = args.height / 2;
        while distance != 0 {
            workgroup::WorkItemDomain::Prefix(32 * distance).for_each_item(
                #[inline(always)]
                |local_id| {
                    for item in 0..V {
                        let at = local_id * V as u32 + item as u32;
                        let peer = at + 32 * distance * V as u32;
                        scratch.set(
                            Elements32(at),
                            scratch.get(Elements32(at)) + scratch.get(Elements32(peer)),
                        );
                    }
                },
            );
            workgroup::shared_barrier();
            distance /= 2;
        }
        workgroup::WorkItemDomain::Prefix(32).for_each_item(
            #[inline(always)]
            |x| {
                for item in 0..V {
                    let column = (group * 32 + x as usize) * V + item;
                    let at = Elements32(x * V as u32 + item as u32);
                    if args.parts > 1 && args.final_pass == 0 {
                        output.set(
                            ((group * args.parts as usize + part) * 32 + x as usize) * V + item,
                            scratch.get(at),
                        );
                    } else if column < args.columns as usize {
                        output.set(column, scratch.get(at));
                    }
                }
            },
        );
        #[cfg(not(clumsy_spirv))]
        workgroup::shared_barrier();
    };
    #[cfg(clumsy_spirv)]
    crate::row_execution::phased::each_partition(groups, parts, run);
    // F32 avoids flattening and dividing coordinates already supplied by the
    // launch. F64 retains its grouped-loop schedule; both use the same workgroup fold.
    #[cfg(not(clumsy_spirv))]
    if cfg!(any(clumsy_cuda, clumsy_hip)) && size_of::<T>() == 4 {
        run(
            execution::workgroup_id_x() as usize,
            execution::workgroup_id_y() as usize,
        );
    } else {
        let (mut index, step) = if cfg!(any(clumsy_cuda, clumsy_hip)) {
            (
                execution::workgroup_id_x() as usize + execution::workgroup_id_y() as usize * groups,
                execution::num_workgroups_x() as usize * execution::num_workgroups_y() as usize,
            )
        } else {
            (0, 1)
        };
        while index < groups * parts {
            run(index % groups, index / groups);
            index += step;
        }
    }
}

#[inline(always)]
unsafe fn vector_output<T: FloatConstants + MemoryValue + VectorElement<16> + Add<Output = T>, const V: usize>(
    args: &ColumnSumArgs<T>,
) {
    vector_output_with::<T, V>(
        &ColumnOutput::from_args(args),
        args.output,
        &#[inline(always)]
        |row, column| load_output::<T, V>(args, row, column),
        &#[inline(always)]
        |at| args.source.get(at),
    );
}

/// # Safety
/// Scalars, products and selected offsets fit usize and the supplied allocations.
/// Each source batch has rows by columns elements, batch_stride spacing and
/// scalar-aligned addresses. Each output batch owns columns scalars, or
/// ceil(columns/(32*output_vec))*parts*32*output_vec partial slots.
/// Output is disjoint from source. Output vectors >1 require column_stride=1,
/// divisible columns/row_stride/batch_stride and vector-aligned source.
/// Subgroup inputs require row_stride>0 and rows>=128. Unit strides use vectors with
/// per-column alignment/tail repair; other strides use F32 scalar loads.
/// A final pass reads the complete partial layout.
/// CUDA/HIP launches use plan's geometry. A shader uses the active prefix of
/// 512 invocations for workgroup-Y; every invocation reaches every barrier.
#[inline(always)]
pub unsafe fn map<T: FloatConstants + MemoryValue + VectorElement<16> + ShuffleValue + Add<Output = T>>(
    args: &ColumnSumArgs<T>,
) {
    if args.output_vec == 0 || args.height == 0 {
        return;
    }
    let partials = args.columns.div_ceil(32 * u64::from(args.output_vec))
        * u64::from(args.parts)
        * 32
        * u64::from(args.output_vec);
    let source_stride = if args.final_pass != 0 {
        partials
    } else {
        args.batch_stride
    };
    let output_stride = if args.parts > 1 && args.final_pass == 0 {
        partials
    } else {
        args.columns
    };
    let run = |batch: usize| {
        let local = ColumnSumArgs {
            source: args.source.offset_elements(batch * source_stride as usize),
            output: args.output.offset_elements(batch * output_stride as usize),
            ..*args
        };
        if local.reduce_x != 0 {
            subgroup_input(&local);
        } else {
            match local.output_vec {
                4 => vector_output::<T, 4>(&local),
                2 => vector_output::<T, 2>(&local),
                _ => vector_output::<T, 1>(&local),
            }
        }
    };
    if cfg!(any(clumsy_cuda, clumsy_hip)) {
        run(execution::workgroup_id_z() as usize);
    } else {
        for batch in 0..args.batches as usize {
            run(batch);
        }
    }
}
