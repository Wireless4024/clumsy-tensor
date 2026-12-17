//! LayerNorm forward with vector workgroups or scalar moments followed by affine.
//! Loading and workgroup phases adapt ATen cf30153 layer_norm_kernel.cu. Every path
//! uses the shared Welford update and merge; physical partitions can round differently.
use crate::arguments::LayerNormArgs;
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};

/// Each shader workgroup owns a row and strides over rows beyond the grid cap.
#[clumsy_compute::kernel(plan)]
pub(crate) fn admit<T, const WORKERS: u32>(args: &LayerNormArgs<T>) -> Result<u64, LaunchError> {
    if args.rows == 0 || args.cols == 0 {
        return Ok(0);
    }
    args.rows
        .checked_mul(u64::from(WORKERS))
        .ok_or(LaunchError::ArithmeticOverflow)
}
#[clumsy_compute::kernel(plan)]
pub(crate) fn admit_vector(args: &LayerNormArgs<f32>) -> Result<u64, LaunchError> {
    let work = admit::<_, VECTOR_WORKGROUP_SIZE>(args)?;
    if work != 0 && vector_entry(args).is_none() {
        return Err(LaunchError::InvalidWork(
            "vector LayerNorm needs aligned, complete packets",
        ));
    }
    Ok(work)
}
#[clumsy_compute::kernel(plan)]
fn plan<T>(args: &LayerNormArgs<T>, context: &LaunchContext<'_>, workgroup_size: [u32; 3], shared: u32) -> PlanResult {
    let gpu = context.gpu;
    gpu.lanes()?;
    if args.rows > u64::from(gpu.max_grid(0, workgroup_size[0])) {
        return Err(LaunchError::InvalidGeometry(
            "native LayerNorm requires one complete workgroup per row",
        ));
    }
    let config = LaunchConfig {
        workgroup_count: [args.rows as u32, 1, 1],
        workgroup_size,
        dynamic_shared_bytes: shared as usize,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: args.rows,
    }))
}
#[clumsy_compute::kernel(plan)]
pub(crate) fn vector_plan(args: &LayerNormArgs<f32>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    if admit_vector(args)? == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let lanes = gpu.lanes()?.get();
    let groups = VECTOR_WORKGROUP_SIZE / lanes;
    plan(args, context, [lanes, groups, 1], groups * 3 / 2 * 4)
}
#[clumsy_compute::kernel(plan)]
pub(crate) fn moments_plan<T>(args: &LayerNormArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if admit::<_, 512>(args)? == 0 {
        return Ok(LaunchDecision::Skip);
    }
    plan(args, context, [512, 1, 1], 0)
}
#[clumsy_compute::kernel(plan)]
pub(crate) fn affine_plan<T>(args: &LayerNormArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if admit::<_, 256>(args)? == 0 {
        return Ok(LaunchDecision::Skip);
    }
    plan(args, context, [256, 1, 1], 0)
}

#[cfg(clumsy_host)]
pub(crate) fn vector_entry<T: crate::arguments::RowKernel>(
    args: &LayerNormArgs<T>,
) -> Option<crate::arguments::Kernel<LayerNormArgs<T>>> {
    use clumsy_compute::memory::MemoryInfo;
    if args.cols.is_multiple_of(4)
        && args.source.is_aligned_by(16)
        && args.weight.is_aligned_by(16)
        && args.bias.is_aligned_by(16)
        && args.output.is_aligned_by(16)
    {
        T::LAYERNORM_VECTOR
    } else {
        None
    }
}

/// Work items in one workgroup of the vector entry. Each work item accumulates its own
/// packets and the partial statistics then merge by lane and by group, so this
/// count fixes the rounding of a row whose mean dwarfs its deviation.
pub(crate) const VECTOR_WORKGROUP_SIZE: u32 = 128;

/// Fills [`RowKernel::layernorm_vector_host`](crate::arguments::RowKernel::layernorm_vector_host)
/// for a type without a vector entry; [`vector_entry`] never selects it.
#[cfg(clumsy_host)]
pub(crate) unsafe fn no_vector<T>(_: &LayerNormArgs<T>, _: u32) {
    unreachable!("this type has no vector LayerNorm entry")
}

/// CPU evaluation using the common vector partition in
/// 32-lane subgroups. It does not emulate a wave64 tree or native instruction rounding.
/// # Safety
/// Source and output cover `rows * cols` elements, weight and bias cover
/// `cols` elements, and the output does not overlap any input.
#[cfg(clumsy_host)]
pub unsafe fn host_as<T: crate::arguments::RowKernel>(args: &crate::arguments::NormArgs<T>) {
    use clumsy_compute::memory::{
        Global,
        Memory,
    };
    if args.rows == 0 || args.cols == 0 {
        return;
    }
    for row in 0..args.rows as usize {
        let mut stats = [args.eps; 2];
        let packet = LayerNormArgs {
            source: args.source.offset_elements(row * args.cols as usize),
            weight: args.weight,
            bias: args.bias,
            output: args.output.offset_elements(row * args.cols as usize),
            mean: Global::new_mut(stats.as_mut_ptr()),
            rstd: Global::new_mut(stats.as_mut_ptr().add(1)),
            rows: 1,
            cols: args.cols,
            eps: args.eps,
        };
        if vector_entry(&packet).is_some() {
            T::layernorm_vector_host(&packet, VECTOR_WORKGROUP_SIZE);
        } else {
            T::LAYERNORM_MOMENTS.dispatch(packet);
            T::LAYERNORM_AFFINE.dispatch(packet);
        }
    }
}

mod tile {
    use super::super::moments::{
        combine,
        update,
    };
    use super::*;
    use crate::row_execution::phased::{
        Workgroup,
        each_workgroup,
    };
    use clumsy_compute::{
        Cast,
        CastImpl,
        FusedMulAdd,
        IeeeFloat,
        Simd128,
        memory::{
            Memory,
            MemoryValue,
        },
        ops::{
            Policy,
            Rsqrt,
            UnaryOp,
        },
        subgroup::{
            DEFAULT_LANES,
            ShuffleValue,
        },
        workgroup,
    };
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    use clumsy_compute::{
        execution,
        memory::LaunchShared,
    };
    use core::ops::{
        Add,
        Div,
        Mul,
        Sub,
    };
    type State<T> = (T, T, T);
    const LANES: u32 = DEFAULT_LANES as u32;
    /// Capacity of the explicit-count CPU evaluator, independent of the production launch.
    #[cfg(clumsy_host)]
    const HOST_CAPACITY: usize = 256;
    #[derive(Clone, Copy)]
    struct Worker<T: Copy> {
        state: State<T>,
        peer: State<T>,
    }

    #[inline(always)]
    unsafe fn fold_subgroup<T: ShuffleValue, const WIDTH: usize, const X: usize>(
        workers: &mut Workgroup<Worker<T>, WIDTH>,
        merge: impl Fn(State<T>, State<T>) -> State<T>,
    ) {
        let mut distance = LANES / 2;
        while distance != 0 {
            workers.down(distance, |w| w.state.0, |w, x| w.peer.0 = x);
            workers.down(distance, |w| w.state.1, |w, x| w.peer.1 = x);
            workers.down(distance, |w| w.state.2, |w, x| w.peer.2 = x);
            workers.phase::<X>(
                #[inline(always)]
                |_, w| w.state = merge(w.state, w.peer),
            );
            distance /= 2;
        }
    }
    #[inline(always)]
    pub(crate) unsafe fn vector(args: &LayerNormArgs<f32>) {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        vector_workgroup(
            args,
            execution::workgroup_size_x() * execution::workgroup_size_y(),
            execution::workgroup_size_y(),
        );
        #[cfg(clumsy_spirv)]
        vector_workgroup(args, VECTOR_WORKGROUP_SIZE, VECTOR_WORKGROUP_SIZE / LANES);
        #[cfg(clumsy_host)]
        vector_as(args, VECTOR_WORKGROUP_SIZE);
    }
    /// CPU evaluation of the vector entry with `workgroup_size` workers in the workgroup,
    /// a whole number of subgroups within the evaluator's capacity.
    #[cfg(clumsy_host)]
    pub(crate) unsafe fn vector_as(args: &LayerNormArgs<f32>, workgroup_size: u32) {
        assert!(
            workgroup_size != 0 && workgroup_size as usize <= HOST_CAPACITY && workgroup_size.is_multiple_of(LANES)
        );
        vector_workgroup(args, workgroup_size, workgroup_size / LANES);
    }
    #[inline(always)]
    unsafe fn vector_workgroup(args: &LayerNormArgs<f32>, workgroup_size: u32, groups: u32) {
        let cols = args.cols as usize;
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        let shared = LaunchShared::<f32>::first((groups * 3 / 2) as usize).view();
        #[cfg(clumsy_spirv)]
        clumsy_compute::shared_memory!(shared: [f32; VECTOR_WORKGROUP_SIZE as usize / DEFAULT_LANES * 3 / 2]);
        #[cfg(clumsy_host)]
        let mut storage = [0f32; HOST_CAPACITY / DEFAULT_LANES * 3 / 2];
        #[cfg(clumsy_host)]
        let shared = clumsy_compute::memory::Global::new_mut(storage.as_mut_ptr());
        each_workgroup(
            args.rows as usize,
            #[inline(always)]
            |row| {
                let source = args.source.offset_elements(row * cols);
                let worker = Worker {
                    state: (0f32, 0f32, 0f32),
                    peer: (0f32, 0f32, 0f32),
                };
                // A device keeps one worker and takes its workgroup from the launch;
                // only the CPU needs the work-item count of the workgroup it evaluates.
                #[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))]
                let mut workers = Workgroup::<_, { VECTOR_WORKGROUP_SIZE as usize }>::new(worker);
                #[cfg(clumsy_host)]
                let mut workers = Workgroup::<_, HOST_CAPACITY>::with_active(worker, workgroup_size as usize);
                workers.phase::<DEFAULT_LANES>(
                    #[inline(always)]
                    |work_item, worker| {
                        let state = &mut worker.state;
                        let mut packet = work_item.index as usize;
                        let mut count = 0usize;
                        while packet < cols / 4 {
                            let values = source.offset_elements(packet * 4).load::<Simd128<f32>>().into_buffer();
                            for &x in &values {
                                count += 1;
                                *state = update(*state, x, count as f32);
                            }
                            packet += workgroup_size as usize;
                        }
                    },
                );
                fold_subgroup::<_, _, DEFAULT_LANES>(&mut workers, combine);
                crate::tree::Barrier::After.descending(groups / 2, 1, |distance| {
                    workers.phase::<DEFAULT_LANES>(
                        #[inline(always)]
                        |work_item, worker| {
                            let lane = work_item.x;
                            let group = work_item.y;
                            let state = &worker.state;
                            if lane == 0 && group >= distance && group < 2 * distance {
                                let at = (group - distance) as usize;
                                shared.set(2 * at, state.0);
                                shared.set(2 * at + 1, state.1);
                                shared.set(groups as usize + at, state.2);
                            }
                        },
                    );
                    workgroup::shared_barrier();
                    workers.phase::<DEFAULT_LANES>(
                        #[inline(always)]
                        |work_item, worker| {
                            let lane = work_item.x;
                            let group = work_item.y;
                            let state = &mut worker.state;
                            if lane == 0 && group < distance {
                                let at = group as usize;
                                let peer = (
                                    shared.get(2 * at),
                                    shared.get(2 * at + 1),
                                    shared.get(groups as usize + at),
                                );
                                *state = combine(*state, peer);
                            }
                        },
                    );
                });
                workers.phase::<DEFAULT_LANES>(
                    #[inline(always)]
                    |work_item, worker| {
                        let state = &worker.state;
                        if work_item.index == 0 {
                            shared.store(state.0);
                            shared.set(1, state.1 / cols as f32);
                        }
                    },
                );
                workgroup::shared_barrier();
                workers.phase::<DEFAULT_LANES>(
                    #[inline(always)]
                    |work_item, _| {
                        let mean = shared.load::<f32>();
                        let inverse = Rsqrt(Policy::Full).scalar(shared.get(1) + args.eps);
                        let mut packet = work_item.index as usize;
                        while packet < cols / 4 {
                            let col = packet * 4;
                            let values = source.offset_elements(col).load::<Simd128<f32>>().into_buffer();
                            let weight = args.weight.offset_elements(col).load::<Simd128<f32>>().into_buffer();
                            let bias = args.bias.offset_elements(col).load::<Simd128<f32>>().into_buffer();
                            let output = Simd128::<f32>::from_buffer(core::array::from_fn(|i| {
                                weight[i].mul_add_full(inverse * (values[i] - mean), bias[i])
                            }));
                            args.output.offset_elements(row * cols + col).store(output);
                            packet += workgroup_size as usize;
                        }
                        if work_item.index == 0 {
                            args.mean.set(row, mean);
                            args.rstd.set(row, inverse);
                        }
                    },
                );
            },
        );
    }

    // Only the floating statistics cross worker boundaries.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Partial<T> {
        mean: T,
        m2: T,
        nf: T,
    }
    #[inline(always)]
    pub(crate) unsafe fn moments<T>(args: &LayerNormArgs<T>)
    where
        T: IeeeFloat
            + MemoryValue
            + ShuffleValue
            + FusedMulAdd
            + PartialEq
            + Add<Output = T>
            + Sub<Output = T>
            + Mul<Output = T>
            + Div<Output = T>,
        f64: CastImpl<T>,
        i64: CastImpl<T>,
        Rsqrt: UnaryOp<T, Output = T>,
    {
        each_workgroup(
            args.rows as usize,
            #[inline(always)]
            |row| {
                let source = args.source.offset_elements(row * args.cols as usize);
                let identity = (T::ZERO, T::ZERO, T::ZERO);
                let mut workers = Workgroup::<_, 512>::new(Worker {
                    state: identity,
                    peer: identity,
                });
                workers.phase::<512>(
                    #[inline(always)]
                    |work_item, worker| {
                        let state = &mut worker.state;
                        let mut count = 0i64;
                        let mut col = work_item.index as usize;
                        while col < args.cols as usize {
                            count += 1;
                            *state = update(*state, source.get(col), count.conv::<T>());
                            col += 512;
                        }
                    },
                );
                fold_subgroup::<_, _, 512>(&mut workers, combine);
                #[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))]
                clumsy_compute::shared_memory!(partials:[Partial<T>;DEFAULT_LANES],align=8);
                #[cfg(clumsy_host)]
                let mut storage = [Partial {
                    mean: T::ZERO,
                    m2: T::ZERO,
                    nf: T::ZERO,
                }; DEFAULT_LANES];
                #[cfg(clumsy_host)]
                let partials = clumsy_compute::memory::Global::new_mut(storage.as_mut_ptr());
                workgroup::shared_barrier();
                crate::tree::ReceivingSubgroups::First.exchange(
                    &mut workers,
                    512,
                    #[inline(always)]
                    |group, worker| {
                        let state = &worker.state;
                        let at = partials.offset_elements(group).cast::<T>();
                        at.store(state.0);
                        at.set(1, state.1);
                        at.set(
                            clumsy_compute::memory::RelativeOffset::Bytes(core::mem::offset_of!(Partial<T>, nf)),
                            state.2,
                        );
                    },
                    #[inline(always)]
                    |worker, slot| {
                        worker.state = if let Some(lane) = slot {
                            let at = partials.offset_elements(lane).cast::<T>();
                            (
                                at.load::<T>(),
                                at.get(1),
                                at.get(clumsy_compute::memory::RelativeOffset::Bytes(core::mem::offset_of!(
                                    Partial<T>,
                                    nf
                                ))),
                            )
                        } else {
                            identity
                        };
                    },
                );
                workers.first_subgroup(
                    #[inline(always)]
                    |workers| {
                        fold_subgroup::<_, _, 512>(workers, combine);
                    },
                );
                workers.phase::<512>(
                    #[inline(always)]
                    |work_item, worker| {
                        let state = &worker.state;
                        if work_item.index == 0 {
                            args.mean.set(row, state.0);
                            args.rstd.set(
                                row,
                                Rsqrt(Policy::Full).scalar(state.1 / (args.cols as f64).conv::<T>() + args.eps),
                            );
                        }
                    },
                );
            },
        );
    }
    #[inline(always)]
    pub(crate) unsafe fn affine<T>(args: &LayerNormArgs<T>)
    where
        T: IeeeFloat + MemoryValue + FusedMulAdd + Sub<Output = T> + Mul<Output = T>,
    {
        each_workgroup(
            args.rows as usize,
            #[inline(always)]
            |row| {
                Workgroup::<_, 256>::new(()).phase::<256>(
                    #[inline(always)]
                    |work_item, _| {
                        let mut col = work_item.index as usize;
                        while col < args.cols as usize {
                            let mean = args.mean.get(row);
                            let inverse = args.rstd.get(row);
                            let x = args.source.get(row * args.cols as usize + col);
                            let normalized = (x - mean) * inverse;
                            let weight = args.weight.get(col);
                            let bias = args.bias.get(col);
                            args.output
                                .set(row * args.cols as usize + col, normalized.mul_add_full(weight, bias));
                            col += 256;
                        }
                    },
                );
            },
        );
    }
}

#[cfg(clumsy_host)]
pub(crate) use tile::vector_as;
pub(crate) use tile::{
    affine,
    moments,
    vector,
};
