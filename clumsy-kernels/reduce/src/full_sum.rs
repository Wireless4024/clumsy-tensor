//! Full sums follow the pinned ATen CUDA four-accumulator fold and descending
//! reduction tree. A second invocation replaces its last-workgroup synchronization,
//! preserving the interleaved partition and final scalar-fold order.
#[cfg(clumsy_host)]
use crate::arguments::InlineAxes;
use crate::arguments::{
    FullSumArgs,
    SumAxes,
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
        bounded,
    },
    subgroup::{
        DEFAULT_LANES,
        ShuffleValue,
        SubgroupValue,
    },
    workgroup,
};
use core::ops::Add;

pub(crate) const MAX_WORK_ITEMS: usize = 512;

#[clumsy_compute::kernel(plan)]
pub fn plan<T>(args: &FullSumArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    if args.len == 0
        || args.parts == 0
        || args.parts > args.len
        || args.parts > u64::from(u32::MAX)
        || !args.work_items.is_power_of_two()
        || args.work_items > MAX_WORK_ITEMS as u32
        || args.vectorize > 1
        || args.final_pass > 1
        || (args.vectorize != 0 && (args.rank != 0 || args.len < 128 || args.work_items < 4))
        || (args.final_pass != 0 && (args.parts != 1 || args.rank != 0 || args.vectorize != 0))
    {
        return Err(LaunchError::InvalidWork(
            "full sum requires nonempty partitions, a power-of-two width up to 512 (at least four for vectors) and consistent pass flags",
        ));
    }
    let lanes = gpu.lanes()?;
    let config = LaunchConfig {
        workgroup_count: [args.parts as u32, 1, 1],
        workgroup_size: [args.work_items.max(lanes.get()), 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: args.len,
    }))
}

/// Check the inline axes and return `parts * work_items` for launchers that
/// cannot run [`plan`]. Each part uses `work_items` logical participants.
/// They must fit in the shader's workgroup, which can be larger. A capped grid
/// still covers every part because workgroups stride over parts.
///
/// A work item can step up to four strides beyond the input. The count plus
/// those strides must fit the shader's 32-bit index.
#[clumsy_compute::kernel(plan)]
pub fn admit_inline<T>(args: &FullSumArgs<T, InlineAxes>) -> Result<u64, LaunchError> {
    if args.len == 0
        || args.len > i32::MAX as u64
        || args.parts == 0
        || args.parts > args.len
        || !args.work_items.is_power_of_two()
        || args.work_items > MAX_WORK_ITEMS as u32
        || args.len + 4 * args.parts * u64::from(args.work_items) > u64::from(u32::MAX)
        || args.vectorize > 1
        || (args.vectorize != 0 && (args.rank != 0 || args.len < 128 || args.work_items < 4))
        || args.final_pass > 1
        || args.axes.is_indirect()
        || args.axes.has_dividers()
        || args.axes.rank() > InlineAxes::CAPACITY
        || args.rank != args.axes.rank() as u64
        || (args.final_pass != 0 && (args.parts != 1 || args.rank != 0 || args.vectorize != 0))
    {
        return Err(LaunchError::InvalidWork(
            "full sum with inline axes requires nonempty partitions and strides within a 32-bit index, a \
             power-of-two width up to 512 (at least four for vectors), plain inline axes and consistent vector/pass flags",
        ));
    }
    Ok(args.parts * u64::from(args.work_items))
}

#[inline(always)]
#[allow(clippy::needless_range_loop)] // Preserve the interleaved accumulators and guarded tail traversal.
fn scalar_fold<T: FloatConstants + MemoryValue + Add<Output = T>>(
    mut index: usize,
    step: usize,
    len: usize,
    read: impl Fn(usize) -> T,
) -> [T; 4] {
    let mut values = [T::ZERO; 4];
    // F32 batches complete groups; F64 retains the lower-register guarded loop.
    while size_of::<T>() == 4 && index + 3 * step < len {
        for slot in 0..4 {
            values[slot] = values[slot] + read(index + slot * step);
        }
        index += 4 * step;
    }
    while index < len {
        for slot in 0..4 {
            if index < len {
                values[slot] = values[slot] + read(index);
            }
            index += step;
        }
    }
    values
}

#[inline(always)]
unsafe fn fold<T: FloatConstants + MemoryValue + VectorElement<16> + Add<Output = T>, A: SumAxes>(
    args: &FullSumArgs<T, A>,
    part: usize,
    local_id: u32,
) -> T {
    let work_items = args.work_items as usize;
    let len = args.len as usize;
    let mut index = local_id as usize + part * work_items;
    let step = work_items * args.parts as usize;
    let mut values = [T::ZERO; 4];
    if args.final_pass != 0 {
        // ATen's global_reduce folds one accumulator per work item, not four.
        while index < len {
            values[0] = values[0] + args.source.get(index);
            index += work_items;
        }
        return values[0];
    }
    if args.vectorize != 0 {
        let shift = (args.source.packet_offset(4 * size_of::<T>()).unwrap() / size_of::<T>()) as u32;
        let head = if shift == 0 { 0 } else { (4 - shift) as usize };
        if shift != 0 && part == 0 && local_id >= shift && local_id < 4 {
            values[0] = values[0] + args.source.get(Elements32(local_id - shift));
        }
        let source = args.source.offset_elements(head);
        let end = len - head;
        while index < end / 4 {
            for packet in 0..4 / Simd128::<T>::VALUES {
                let at = index * 4 + packet * Simd128::<T>::VALUES;
                let loaded = Simd128::<T>::load(&source.offset_elements(at)).into_buffer();
                for item in 0..Simd128::<T>::VALUES {
                    let slot = packet * Simd128::<T>::VALUES + item;
                    values[slot] = values[slot] + loaded.as_ref()[item];
                }
            }
            index += step;
        }
        let tail = end / 4 * 4 + local_id as usize;
        if part == 0 && tail < end {
            values[0] = values[0] + source.get(tail);
        }
    } else {
        // Select the offset calculation once, outside the shared scalar fold.
        values = if args.rank <= 1 {
            let stride = if args.rank == 1 { args.axes.stride() } else { 1 };
            scalar_fold(
                index,
                step,
                len,
                #[inline(always)]
                |index| args.source.get(index * stride),
            )
        } else {
            scalar_fold(
                index,
                step,
                len,
                #[inline(always)]
                |index| args.source.get(args.axes.offset(args.rank as usize, len, index)),
            )
        };
    }
    ((values[0] + values[1]) + values[2]) + values[3]
}

/// Fold produced F64 values as a fresh, 32-byte-aligned dense allocation.
/// Source storage and alignment belong to the producer, not this virtual plane.
#[inline(always)]
pub(crate) fn fold_with(
    len: usize,
    parts: usize,
    work_items: u32,
    vectorize: bool,
    part: usize,
    local_id: u32,
    read: impl Fn(usize) -> f64,
) -> f64 {
    let mut index = local_id as usize + part * work_items as usize;
    let step = work_items as usize * parts;
    let mut values = [0f64; 4];
    if vectorize {
        while index < len / 4 {
            for (slot, value) in values.iter_mut().enumerate() {
                *value += read(index * 4 + slot);
            }
            index += step;
        }
        let tail = len / 4 * 4 + local_id as usize;
        if part == 0 && tail < len {
            values[0] += read(tail);
        }
    } else {
        values = scalar_fold(index, step, len, read);
    }
    ((values[0] + values[1]) + values[2]) + values[3]
}

/// # Safety
/// Scalars and address arithmetic fit usize. Output owns parts writable T slots
/// disjoint from source and axes. Rank zero is dense; otherwise axes holds
/// positive dimensions with product len and their strides, in the order its
/// [`SumAxes`] form documents.
/// Every selected source offset is readable and scalar-aligned. Vectorized input
/// is dense with len >= 128; its packet offset determines the four-value
/// head/body/tail partition.
/// Native launches use plan's geometry and all work items reach every barrier.
/// A shader's workgroup is at least `work_items` wide and a whole number of subgroups,
/// and its vectorized pass has dense inline axes.
/// A final pass uses the first pass's logical width and folds its parts.
#[inline(always)]
pub unsafe fn map<T: FloatConstants + MemoryValue + VectorElement<16> + ShuffleValue + Add<Output = T>, A: SumAxes>(
    args: &FullSumArgs<T, A>,
) {
    map_with(args.parts as usize, args.work_items, args.output, |part, local_id| {
        fold(args, part, local_id)
    });
}

/// # Safety
/// Parts, width, output and participation satisfy map's contract. The fold
/// returns one initialized accumulator per participating work item and part.
#[inline(always)]
pub(crate) unsafe fn map_with<T: FloatConstants + MemoryValue + ShuffleValue + Add<Output = T>>(
    parts: usize,
    work_items: u32,
    output: Global<T, ReadWrite>,
    fold: impl Fn(usize, u32) -> T,
) {
    #[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))]
    clumsy_compute::shared_memory!(scratch: [T; MAX_WORK_ITEMS]);
    #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
    let mut storage = [T::ZERO; MAX_WORK_ITEMS];
    #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
    let scratch = clumsy_compute::memory::Global::new_mut(storage.as_mut_ptr());
    let (mut part, step) = if cfg!(any(clumsy_cuda, clumsy_hip, clumsy_spirv)) {
        (
            execution::workgroup_id_x() as usize,
            execution::num_workgroups_x() as usize,
        )
    } else {
        (0, 1)
    };
    while part < parts {
        workgroup::WorkItemDomain::Prefix(work_items).for_each_item(
            #[inline(always)]
            |local_id| {
                scratch.set(bounded(local_id as usize, MAX_WORK_ITEMS), fold(part, local_id));
            },
        );
        workgroup::shared_barrier();
        let mut distance = work_items / 2;
        while distance >= DEFAULT_LANES as u32 {
            workgroup::WorkItemDomain::Prefix(distance).for_each_item(
                #[inline(always)]
                |local_id| {
                    let near = bounded(local_id as usize, MAX_WORK_ITEMS);
                    let far = bounded((local_id + distance) as usize, MAX_WORK_ITEMS);
                    scratch.set(near, scratch.get(near) + scratch.get(far));
                },
            );
            workgroup::shared_barrier();
            distance /= 2;
        }
        // The first subgroup folds the last partials. Every invocation of
        // a shader's workgroup walks its collectives, so there the subgroups after
        // the first take part holding no value; elsewhere they skip the phase.
        let leads = !cfg!(any(clumsy_cuda, clumsy_hip, clumsy_spirv)) || execution::local_id_x() < DEFAULT_LANES as u32;
        if cfg!(clumsy_spirv) || leads {
            let holds = SubgroupValue::<bool>::splat(leads);
            let mut value = SubgroupValue::<u32>::lanes().restrict(holds).map(
                #[inline(always)]
                |lane| {
                    if lane < work_items {
                        scratch.get(bounded(lane as usize, MAX_WORK_ITEMS))
                    } else {
                        T::ZERO
                    }
                },
            );
            let members = SubgroupValue::full_mask().restrict(holds);
            while distance > 0 {
                let other = value.shuffle_down::<{ DEFAULT_LANES as u32 }>(members, SubgroupValue::splat(distance));
                value = value.zip(
                    other,
                    #[inline(always)]
                    |a, b| a + b,
                );
                distance /= 2;
            }
            if leads {
                value.write_lane(output.offset_elements(part), 0);
            }
        }
        workgroup::shared_barrier();
        part += step;
    }
}

#[cfg(all(test, clumsy_host, target_pointer_width = "64"))]
#[test]
fn local_worker_reaches_a_partition_beyond_u32() {
    let part = 1usize << 23;
    let index = (1usize << 32) + 511;
    let sum = fold_with(index + 1, part + 1, 512, false, part, 511, |at| {
        assert_eq!(at, index);
        7.0
    });
    assert_eq!(sum, 7.0);
}
