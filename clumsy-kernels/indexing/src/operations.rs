#[cfg(clumsy_host)]
use crate::arguments::{
    IndexArgs,
    ValidateArgs,
};
use crate::{
    IndexOp,
    arguments::{
        IndexArgsView,
        IndexElement,
        IndexValue,
        ValidateArgsView,
    },
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    GridCap,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Simd128,
    execution,
    memory::{
        AtomicOp,
        AtomicValue,
        Memory,
        MemoryInfo,
        Scope,
    },
    subgroup::{
        DEFAULT_LANES,
        SubgroupValue,
    },
};

/// Preferred native indexing-update capacity; CUDA callers opt in before planning.
pub const SCATTER_SHARED_BYTES: usize = 65536;

// Shader launches have one X grid: one invocation per read element or
// single-writer update lane. Slice tiling and atomic phases are native only.
#[clumsy_compute::kernel(plan)]
pub fn admit_read<I, T>(args: &IndexArgs<I, T>) -> Result<u64, LaunchError> {
    if args.axis >= args.axes.rank() as u64 || args.read_slice != 0 || args.update_phase != 0 {
        return Err(LaunchError::InvalidWork("invalid scalar indexing packet"));
    }
    args.left
        .checked_mul(args.output_dim)
        .and_then(|n| n.checked_mul(args.right))
        .ok_or(LaunchError::ArithmeticOverflow)
}

#[clumsy_compute::kernel(plan)]
pub fn admit_update<I, T>(args: &IndexArgs<I, T>) -> Result<u64, LaunchError> {
    if admit_read(args)? == 0 {
        return Ok(0);
    }
    Ok(args.left * args.right)
}

#[clumsy_compute::kernel(plan)]
pub fn admit_validate<I>(args: &ValidateArgs<I>) -> Result<u64, LaunchError> {
    let len = usize::try_from(args.len).map_err(|_| LaunchError::ArithmeticOverflow)?;
    Ok(crate::arguments::validation_status_count(len) as u64 * DEFAULT_LANES as u64)
}

#[clumsy_compute::kernel(plan)]
pub fn read_plan<I, T>(args: &IndexArgs<I, T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    let len = args.left * args.output_dim * args.right;
    if args.read_slice == 0 || len == 0 {
        let workgroups_per_unit = if args.axes.rank() == 2 && len <= i32::MAX as u64 / size_of::<T>() as u64 {
            GridCap::PerMultiprocessor(
                gpu.max_workgroups_per_multiprocessor
                    .min(gpu.max_work_items_per_multiprocessor / 256)
                    .max(4),
            )
        } else {
            GridCap::PerComputeUnit(4)
        };
        return LaunchPlan::linear(len, 256, workgroups_per_unit, context);
    }
    let packets = args.read_slice.div_ceil(packet_width::<T>() as u64);
    let mut decision = LaunchPlan::linear(packets, 256, 1, context)?;
    if let LaunchDecision::Run(plan) = &mut decision {
        plan.config.workgroup_count = [
            (len / args.read_slice).min(gpu.max_grid(0, plan.config.workgroup_size[0]) as u64) as u32,
            packets
                .div_ceil(plan.config.workgroup_size[0] as u64)
                .min(gpu.max_grid(1, plan.config.workgroup_size[1]) as u64) as u32,
            1,
        ];
        plan.work_items = (len / args.read_slice) * packets;
        context.validate(&plan.config)?;
    }
    Ok(decision)
}
#[clumsy_compute::kernel(plan)]
pub fn update_plan<I, T>(args: &IndexArgs<I, T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(
        if args.output_dim == 0 {
            0
        } else {
            args.left * args.right
        },
        256,
        4,
        context,
    )
}
#[clumsy_compute::kernel(plan)]
pub fn scatter_plan<I, T>(args: &IndexArgs<I, T>, work: &(), context: &LaunchContext<'_>) -> PlanResult {
    cooperative_update_plan(args, work, context, IndexOp::Scatter)
}
#[clumsy_compute::kernel(plan)]
pub fn additive_plan<I, T>(args: &IndexArgs<I, T>, work: &(), context: &LaunchContext<'_>) -> PlanResult {
    cooperative_update_plan(args, work, context, IndexOp::ScatterAdd)
}
#[clumsy_compute::kernel(plan)]
pub fn atomic_plan<I, T>(args: &IndexArgs<I, T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let count = if args.update_phase == 1 {
        args.output_dim
    } else {
        args.source_dim
    };
    LaunchPlan::linear(args.left * count * args.right, 256, 4, context)
}
#[clumsy_compute::kernel(plan)]
pub fn index_add_plan<I, T>(args: &IndexArgs<I, T>, work: &(), context: &LaunchContext<'_>) -> PlanResult {
    cooperative_update_plan(args, work, context, IndexOp::IndexAdd)
}
#[clumsy_compute::kernel(plan)]
fn cooperative_update_plan<I, T>(
    args: &IndexArgs<I, T>,
    work: &(),
    context: &LaunchContext<'_>,
    operation: IndexOp,
) -> PlanResult {
    let gpu = context.gpu;
    let function = context.function;
    let jobs = args.left * args.right;
    if jobs == 0 {
        return update_plan(args, work, context);
    }
    let preferred_size = if args.right == 1 { 256 } else { 512 };
    // The lanes on Y never outnumber the workgroup's work items.
    let Some((mut tiles, mut words)) = crate::update_execution::shape(
        args.output_dim,
        args.source_dim,
        args.right,
        operation,
        gpu.max_grid(1, preferred_size as u32) as u64,
    ) else {
        return update_plan(args, work, context);
    };
    let LaunchDecision::Run(mut plan) =
        LaunchPlan::linear(jobs.max(preferred_size), preferred_size as u32, 4, context)?
    else {
        unreachable!()
    };
    let mut workgroup_size = 1u32 << plan.config.workgroup_size[0].ilog2();
    let bytes = function
        .max_dynamic_shared_bytes
        .min(
            gpu.shared_bytes_per_workgroup_optin
                .saturating_sub(function.static_shared_bytes),
        )
        .min(SCATTER_SHARED_BYTES);
    // A last-axis lane uses a whole subgroup: adjacent workers access adjacent
    // values without sharing the same shared-memory banks with another lane.
    let preferred = if args.right == 1 {
        if operation != IndexOp::Scatter && jobs <= gpu.compute_unit_count as u64 {
            1
        } else {
            (workgroup_size / gpu.subgroup_size.max(1)).max(1) as usize
        }
    } else {
        32
    };
    // Vector indices have one list shared by every lane in the workgroup.
    let mut lanes = crate::update_execution::lanes(
        words,
        operation,
        preferred,
        (workgroup_size as usize / 2).min(gpu.max_workgroup_size[1] as usize / 2),
        bytes,
    );
    if lanes == 0 {
        let subgroup_size = gpu.subgroup_size;
        if subgroup_size < 2
            || !subgroup_size.is_power_of_two()
            || workgroup_size < subgroup_size
            || gpu.max_workgroup_size[1] < 2
        {
            return update_plan(args, work, context);
        }
        let Some((fitted_tiles, fitted_words)) = crate::update_execution::single_lane_shape(
            args.output_dim,
            args.source_dim,
            args.right,
            jobs,
            operation,
            gpu.max_grid(1, subgroup_size) as u64,
            bytes,
        ) else {
            return update_plan(args, work, context);
        };
        (tiles, words, workgroup_size, lanes) = (fitted_tiles, fitted_words, subgroup_size, 1);
    }
    // Y=1 retains the serial lane schedule. Cooperative launches carry their
    // lanes in Y/2, so the device observes the resource-checked host choice.
    plan.config.workgroup_size = [workgroup_size / (2 * lanes as u32), 2 * lanes as u32, 1];
    plan.config.workgroup_count[0] = jobs
        .div_ceil(lanes as u64)
        .min(gpu.compute_unit_count as u64 * 4)
        .min(gpu.max_grid(0, plan.config.workgroup_size[0]) as u64) as u32;
    plan.config.workgroup_count[1] = tiles as u32;
    plan.config.dynamic_shared_bytes = words * if operation == IndexOp::IndexAdd { 1 } else { lanes } * 4;
    plan.work_items = jobs * args.output_dim;
    context.validate(&plan.config)?;
    Ok(LaunchDecision::Run(plan))
}
#[clumsy_compute::kernel(plan)]
pub fn validate_plan<I>(args: &ValidateArgs<I>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    clumsy_compute::row::plan(
        crate::arguments::validation_status_count(args.len as usize) as u64,
        context,
    )
}
#[inline(always)]
unsafe fn lane_offsets(axes: impl Memory<u64>, rank: usize, axis: usize, mut lane: usize) -> [usize; 3] {
    if rank == 2 {
        // A lane is already the only non-axis coordinate.
        let dim = 1 - axis;
        return [
            lane * axes.get(2 + dim) as usize,
            lane * axes.get(4 + dim) as usize,
            lane * axes.get(6 + dim) as usize,
        ];
    }
    let mut offsets = [0; 3];
    for dim in (0..rank).rev() {
        if dim == axis {
            continue;
        }
        let size = core::num::NonZeroUsize::new_unchecked(axes.get(dim) as usize).get();
        let coordinate = lane % size;
        lane /= size;
        for (input, offset) in offsets.iter_mut().enumerate() {
            *offset += coordinate * axes.get((input + 1) * rank + dim) as usize;
        }
    }
    offsets
}
#[inline(always)]
fn packet_width<T>() -> usize {
    if size_of::<T>() <= 16 && size_of::<T>().is_power_of_two() {
        16 / size_of::<T>()
    } else {
        1
    }
}
#[inline(always)]
unsafe fn read_offsets(
    axes: impl Memory<u64>,
    rank: usize,
    axis: usize,
    dimensions: usize,
    mut at: usize,
) -> [usize; 2] {
    let mut source = 0;
    let mut index = 0;
    for dim in (0..dimensions).rev() {
        let coordinate = if dim == 0 {
            at
        } else {
            let size = core::num::NonZeroUsize::new_unchecked(axes.get(dim) as usize).get();
            let coordinate = at % size;
            at /= size;
            coordinate
        };
        if dim != axis {
            source += coordinate * axes.get(rank + dim) as usize;
        }
        index += coordinate * axes.get(2 * rank + dim) as usize;
    }
    [source, index]
}
#[inline(always)]
unsafe fn read<I: IndexElement, T: IndexValue>(args: &impl IndexArgsView<I, T>, len: usize) {
    let rank = args.axes().rank();
    let axis = args.axis() as usize;
    let slice = args.read_slice() as usize;
    if slice == 0 {
        // Only logical coordinates are narrowed; small outputs can still index
        // source/index views with large strides or selected-axis offsets.
        if rank == 2 && len <= i32::MAX as usize / size_of::<T>() {
            read_elements::<I, T, true>(args, 2, axis, len);
        } else {
            read_elements::<I, T, false>(args, rank, axis, len);
        }
        return;
    }
    // A normalized two-dimensional slice read selects rows. Specializing these
    // coordinates removes the generic decoder and division from its prologue.
    if rank == 2 && len <= i32::MAX as usize / size_of::<T>() {
        read_slices::<I, T, true>(args, 2, 0, args.output_dim() as usize);
    } else {
        read_slices::<I, T, false>(args, rank, axis, len / slice);
    }
}
#[inline(always)]
unsafe fn read_elements<I: IndexElement, T: IndexValue, const NARROW: bool>(
    args: &impl IndexArgsView<I, T>,
    rank: usize,
    axis: usize,
    len: usize,
) {
    let axes = args.axes().external_handle();
    let source_step = axes.get(rank + axis) as usize;
    // Cache uniform two-dimensional metadata before the loop. Strides remain
    // pointer-sized even when the logical output coordinates fit U32.
    let strides = if NARROW {
        [
            if axis == 0 { 0 } else { axes.get(2) as usize },
            if axis == 1 { 0 } else { axes.get(3) as usize },
            axes.get(4) as usize,
            axes.get(5) as usize,
        ]
    } else {
        [0; 4]
    };
    let columns = if NARROW {
        core::num::NonZeroU32::new_unchecked(axes.get(1) as u32).get()
    } else {
        1
    };
    let power_of_two = columns.is_power_of_two();
    let shift = columns.trailing_zeros();
    let mut at = execution::global_id_x();
    let step = execution::global_size_x();
    while at < len {
        let [source, index] = if NARROW {
            let at = at as u32;
            let row = if power_of_two { at >> shift } else { at / columns };
            let column = (at - row * columns) as usize;
            let row = row as usize;
            [
                row * strides[0] + column * strides[1],
                row * strides[2] + column * strides[3],
            ]
        } else {
            read_offsets(axes, rank, axis, rank, at)
        };
        let id = args.indices().get(index);
        let value = if id.masked() || !id.valid(args.source_dim()) {
            T::zero()
        } else {
            args.source().get(source + id.position() * source_step)
        };
        args.output().set(at, value);
        at += step;
    }
}
#[inline(always)]
unsafe fn read_slices<I: IndexElement, T: IndexValue, const NARROW: bool>(
    args: &impl IndexArgsView<I, T>,
    rank: usize,
    axis: usize,
    rows: usize,
) {
    let axes = args.axes().external_handle();
    let slice = args.read_slice() as usize;
    let source_step = axes.get(rank + axis) as usize;
    let width = packet_width::<T>();
    let lane = execution::workgroup_id_y() as usize * execution::workgroup_size_x() as usize
        + execution::local_id_x() as usize;
    let step = execution::num_workgroups_y() as usize * execution::workgroup_size_x() as usize;
    let mut row = execution::workgroup_id_x() as usize;
    while row < rows {
        let [source, index] = read_offsets(axes, rank, axis, rank - 1, row);
        let id = args.indices().get(index);
        let valid = !id.masked() && id.valid(args.source_dim());
        // Never form a source address from a masked/invalid index. Its zero
        // representation belongs to T, not to the raw packet transport.
        // Select in element units before rebasing, preserving descriptor alignment.
        let source = if valid { source + id.position() * source_step } else { 0 };
        let source = args.source().offset_elements(source);
        let output_offset = if NARROW {
            (row as u32 * slice as u32) as usize
        } else {
            row * slice
        };
        let output = args.output().offset_elements(output_offset);
        let scalar_start =
            if valid && width * size_of::<T>() == 16 && source.is_aligned_by(16) && output.is_aligned_by(16) {
                let end = slice / width * width;
                let mut at = lane * width;
                while at < end {
                    output
                        .offset_elements(at)
                        .store_aligned(source.offset_elements(at).load_aligned::<Simd128<u8>>());
                    at += step * width;
                }
                end
            } else {
                0
            };
        let mut at = scalar_start + lane;
        while at < slice {
            let value = if valid { source.get(at) } else { T::zero() };
            output.set(at, value);
            at += step;
        }
        row += execution::num_workgroups_x() as usize;
    }
}
#[inline(always)]
unsafe fn cooperative_update<I: IndexElement, T: IndexValue>(
    args: &impl IndexArgsView<I, T>,
    operation: IndexOp,
) -> bool {
    use clumsy_compute::workgroup;
    crate::update_execution::each_workgroup(
        args.output_dim(),
        args.source_dim(),
        args.right(),
        args.left() * args.right(),
        operation,
        #[inline(always)]
        |launch| {
            let count = args.output_dim() as u32;
            let right = args.right() as usize;
            let additive = operation != IndexOp::Scatter;
            let vector = operation == IndexOp::IndexAdd;
            let source_count = args.source_dim() as u32;
            let rank = args.axes().rank();
            let axis = args.axis() as usize;
            let axes = args.axes().external_handle();
            let source_step = axes.get(rank + axis) as usize;
            let index_step = axes.get(2 * rank + axis) as usize;
            let base_step = axes.get(3 * rank + axis) as usize;
            let lanes = launch.lanes;
            let workgroup_size = launch.workgroup_size;
            let workers = workgroup_size / lanes;
            #[derive(Clone, Copy)]
            struct Worker {
                lane: u32,
                first: u32,
                at: usize,
                valid: bool,
                source: usize,
                index: usize,
                base: usize,
            }
            let mut workers_state = workgroup::Workgroup::<_, 512>::with_active(
                Worker {
                    lane: 0,
                    first: 0,
                    at: 0,
                    valid: false,
                    source: 0,
                    index: 0,
                    base: 0,
                },
                workgroup_size as usize,
            );
            workers_state.phase_linear(
                #[inline(always)]
                |local_id, worker| {
                    (worker.lane, worker.first) = if right == 1 {
                        (local_id / workers, local_id % workers)
                    } else {
                        (local_id % lanes, local_id / lanes)
                    };
                },
            );
            // The planner bounds both axis extents to I32_MAX,
            // leaving room for loop increments. Address offsets remain pointer-sized.
            let tile = count.div_ceil(launch.tiles);
            let start = launch.tile * tile;
            let end = (start + tile).min(count);
            let words = tile + if additive { source_count } else { 0 };
            let state_lanes = if vector { 1 } else { lanes };
            clumsy_compute::memory::LaunchShared::<u32>::first((words * state_lanes) as usize).with_scratch::<{
                SCATTER_SHARED_BYTES / 4
            }>(
                #[inline(always)]
                |state| {
                    let groups = crate::grouping::Groups {
                        state,
                        start,
                        end,
                        tile,
                        source: source_count,
                        lanes: state_lanes,
                        last_axis: right == 1,
                        additive,
                    };
                    let mut group = launch.group;
                    while group < args.left() as usize * right {
                        workers_state.phase_linear(
                            #[inline(always)]
                            |mut i, _| {
                                while i < words * state_lanes {
                                    state.set(i as usize, 0u32);
                                    i += workgroup_size;
                                }
                            },
                        );
                        // All cross-work-item communication is in shared grouping state.
                        workgroup::shared_barrier();
                        workers_state.phase_linear(
                            #[inline(always)]
                            |_, worker| {
                                let lane = worker.lane;
                                worker.at = group + lane as usize;
                                worker.valid = worker.at < args.left() as usize * right;
                                [worker.source, worker.index, worker.base] = if worker.valid {
                                    lane_offsets(axes, rank, axis, worker.at)
                                } else {
                                    [0; 3]
                                };
                            },
                        );
                        groups.build(
                            &mut workers_state,
                            args.indices(),
                            index_step,
                            workgroup_size,
                            #[inline(always)]
                            |local_id, worker| {
                                if vector {
                                    Some((0, local_id, 0))
                                } else if worker.valid {
                                    Some((worker.lane, worker.first, worker.index))
                                } else {
                                    None
                                }
                            },
                        );
                        workgroup::shared_barrier();
                        workers_state.phase_linear(
                            #[inline(always)]
                            |_, worker| {
                                if worker.valid {
                                    let Worker {
                                        lane,
                                        first,
                                        at,
                                        source,
                                        base,
                                        ..
                                    } = *worker;
                                    let out = (at / right) * count as usize * right + at % right;
                                    let load = |j| {
                                        let mut position = groups.head(lane, j);
                                        if additive {
                                            let mut value = args.base().get(base + j as usize * base_step);
                                            while position != 0 {
                                                value = value
                                                    .add(args.source().get(
                                                        source + (source_count - position) as usize * source_step,
                                                    ));
                                                position = groups.successor(lane, position);
                                            }
                                            value
                                        } else if position == 0 {
                                            args.base().get(base + j as usize * base_step)
                                        } else {
                                            args.source().get(source + (position as usize - 1) * source_step)
                                        }
                                    };
                                    let mut j = start + first;
                                    // Issue independent value reads before their stores to overlap
                                    // memory latency without changing winner selection or output bits.
                                    while j + 3 * workers < end {
                                        let a = load(j);
                                        let b = load(j + workers);
                                        let c = load(j + 2 * workers);
                                        let d = load(j + 3 * workers);
                                        args.output().set(out + j as usize * right, a);
                                        args.output().set(out + (j + workers) as usize * right, b);
                                        args.output().set(out + (j + 2 * workers) as usize * right, c);
                                        args.output().set(out + (j + 3 * workers) as usize * right, d);
                                        j += 4 * workers;
                                    }
                                    while j < end {
                                        args.output().set(out + j as usize * right, load(j));
                                        j += workers;
                                    }
                                }
                            },
                        );
                        // Finish shared reads before the next group reuses its lists.
                        workgroup::shared_barrier();
                        group += launch.step;
                    }
                },
            );
        },
    )
}
#[inline(always)]
unsafe fn atomic_scatter_add_phase<I: IndexElement, T: AtomicValue, const COPY: bool>(args: &impl IndexArgsView<I, T>) {
    let count = if COPY { args.output_dim() } else { args.source_dim() } as usize;
    let right = args.right() as usize;
    let len = count * right;
    let axes = args.axes().external_handle();
    // The recipe selects rank-two, axis-zero work with U32 logical extents.
    // Cache uniform strides; physical offsets remain pointer-sized.
    let source = if COPY { 6 } else { 2 };
    let strides = [
        axes.get(source) as usize,
        axes.get(source + 1) as usize,
        if COPY { 0 } else { axes.get(4) as usize },
        if COPY { 0 } else { axes.get(5) as usize },
    ];
    let columns = right as u32;
    let power_of_two = columns.is_power_of_two();
    let shift = columns.trailing_zeros();
    let mut at = execution::global_id_x();
    let step = execution::global_size_x();
    if COPY
        && strides[0] == right
        && strides[1] == 1
        && args.base().is_aligned_by(16)
        && args.output().is_aligned_by(16)
    {
        let width = packet_width::<T>();
        let end = len / width * width;
        let mut packet = at * width;
        while packet < end {
            args.output()
                .offset_elements(packet)
                .store_aligned(args.base().offset_elements(packet).load_aligned::<Simd128<u8>>());
            packet += step * width;
        }
        at += end;
        while at < len {
            args.output().set(at, args.base().get(at));
            at += step;
        }
        return;
    }
    while at < len {
        let logical = at as u32;
        let row = if power_of_two {
            logical >> shift
        } else {
            logical / columns
        };
        let column = (logical - row * columns) as usize;
        let row = row as usize;
        let source = row * strides[0] + column * strides[1];
        if COPY {
            args.output().set(at, args.base().get(source));
        } else {
            let index = row * strides[2] + column * strides[3];
            let id = args.indices().get(index);
            if !id.masked() && id.valid(args.output_dim()) {
                args.output()
                    .offset_elements(column + id.position() * right)
                    .atomic_rmw(
                        AtomicOp::Add,
                        args.source().get(source),
                        core::sync::atomic::Ordering::Relaxed,
                        Scope::Device,
                    );
            }
        }
        at += step;
    }
}
/// # Safety
/// Map's readable extents and disjoint output contract apply. The packet has
/// rank two, axis zero and U32 logical element counts.
/// Submit phase 1 (base copy), then phase 2 (updates) on the same ordered stream.
/// Duplicate floating-point additions use native atomic ordering.
#[inline(always)]
pub unsafe fn atomic_scatter_add<I: IndexElement, T: AtomicValue + clumsy_compute::IeeeFloat>(
    args: &impl IndexArgsView<I, T>,
) {
    if args.update_phase() == 1 {
        atomic_scatter_add_phase::<I, T, true>(args);
    } else {
        atomic_scatter_add_phase::<I, T, false>(args);
    }
}
/// # Safety
/// Metadata must describe the pointed-to readable extents and checked usize
/// arithmetic. For live work, non-axis dimensions multiply to left*right, so they are nonzero
/// whenever the live-work loop is entered. Output covers left*output_dim*right T values, disjoint from all
/// inputs and metadata. Raw invalid IDs are skipped/zeroed defensively; safe
/// Tensor callers must run the validator first and report them as errors.
/// `read_slice` must satisfy IndexArgs' layout contract. CPU invokes once; GPU
/// uses nonzero 1D geometry for scalar jobs. Slice reads use X workgroups for rows,
/// Y workgroups for slice tiles, with grid-stride loops covering either grid cap.
/// Native update planners use Y>1 to select workgroup-cooperative
/// source selection with its launch-sized shared allocation; grid Y partitions the
/// destination axis. Every work item participates in each workgroup's barriers.
/// This fused entry requires update_phase=0.
#[inline(always)]
pub unsafe fn map<I: IndexElement, T: IndexValue>(args: &impl IndexArgsView<I, T>, operation: IndexOp) {
    let left = args.left() as usize;
    let right = args.right() as usize;
    let count = args.output_dim() as usize;
    if left == 0 || right == 0 || count == 0 {
        return;
    }
    if !operation.updates() {
        read(args, left * count * right);
        return;
    }
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    if execution::workgroup_size_y() > 1 {
        cooperative_update(args, operation);
        return;
    }
    // A shader dispatch has no launch-owned shared lists or Y partition.
    // Use the same single-writer axis lanes as a scratch-limited launch.
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    if !cfg!(clumsy_spirv) && cooperative_update(args, operation) {
        return;
    }
    let rank = args.axes().rank();
    let axis = args.axis() as usize;
    let axes = args.axes().external_handle();
    let source_step = axes.get(rank + axis) as usize;
    let index_step = axes.get(2 * rank + axis) as usize;
    let base_step = axes.get(3 * rank + axis) as usize;
    let mut at = execution::global_id_x();
    let step = execution::global_size_x();
    // One writer owns a whole axis lane. Duplicates update in source-axis
    // order, and scatter's last source occurrence wins without races.
    while at < left * right {
        let out = (at / right) * count * right + at % right;
        let [source, index, base] = lane_offsets(axes, rank, axis, at);
        for j in 0..count {
            args.output()
                .set(out + j * right, args.base().get(base + j * base_step));
        }
        for j in 0..args.source_dim() as usize {
            let id = args.indices().get(index + j * index_step);
            if id.masked() || !id.valid(args.output_dim()) {
                continue;
            }
            let target = out + id.position() * right;
            let value = args.source().get(source + j * source_step);
            let value = if operation == IndexOp::Scatter {
                value
            } else {
                args.output().get(target).add(value)
            };
            args.output().set(target, value);
        }
        at += step;
    }
}
/// # Safety
/// Indices/metadata cover `len` logical indices and all strided addresses.
/// Axis dimensions multiply to len, so each is nonzero when len is nonzero.
/// `output` covers validation_status_count(len) writable u64 words, disjoint
/// from inputs. Length/offsets fit usize. Every status is written without prior
/// initialization. Native dispatch uses validate_plan's complete subgroup rows.
#[inline(always)]
pub unsafe fn validate<I: IndexElement>(args: &impl ValidateArgsView<I>) {
    let len = args.len() as usize;
    clumsy_compute::row::each_row(crate::arguments::validation_status_count(len), 0, || {
        let axes = args.axes();
        move |row, _| {
            let start = row * crate::arguments::VALIDATION_CHUNK;
            let end = start + (len - start).min(crate::arguments::VALIDATION_CHUNK);
            let mut invalid = clumsy_compute::KernelStatus::<u64>::SUCCESS;
            for first in (start..end).step_by(DEFAULT_LANES) {
                let bad = SubgroupValue::<bool>::from_fn(
                    #[inline(always)]
                    |lane| {
                        (lane as usize) < end - first && {
                            let [offset] = axes.offsets::<1>(first + lane as usize, len);
                            let id = args.indices().get(offset);
                            !id.masked() && !id.valid(args.bound())
                        }
                    },
                );
                let mut bits = 0;
                bad.ballot(SubgroupValue::full_mask()).for_each(
                    #[inline(always)]
                    |_, mask| bits = mask,
                );
                // The portable shader's ballot uses workgroup barriers. WGSL
                // cannot prove its result uniform, so keep all rounds and
                // latch only the first failing position.
                if bits != 0 && invalid.is_success() {
                    invalid =
                        clumsy_compute::KernelStatus::invalid_position(first as u64 + u64::from(bits.trailing_zeros()));
                    if !cfg!(clumsy_spirv) {
                        break;
                    }
                }
            }
            if execution::global_id_x().is_multiple_of(DEFAULT_LANES) {
                invalid.publish(&args.output().offset_elements(row));
            }
        }
    });
}
