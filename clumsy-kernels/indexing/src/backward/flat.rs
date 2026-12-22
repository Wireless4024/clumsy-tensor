//! Bounded source membership shared across ordered vector-selection adjoints.
use super::{
    IndexBackwardArgs,
    IndexBackwardKernel,
};
use crate::arguments::{
    IndexElement,
    IndexValue,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Cast,
    CastImpl,
    TypedKernel,
    memory::Memory,
    subgroup::{
        DEFAULT_LANES,
        SubgroupValue,
        SubgroupWidth,
        Width,
    },
    workgroup,
};

const WORKGROUP_SIZE: usize = 256;
const DESTINATIONS: usize = 8;
const FEATURES: usize = WORKGROUP_SIZE / DESTINATIONS;
const WORDS: usize = WORKGROUP_SIZE / 32;
const SHARED_WORDS: usize = DESTINATIONS * WORDS;

/// Vector selection with a selected-axis extent available to host planning.
/// The original packet retains all strides, origins and cotangent domains.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct FlatArgs<I, T, O = T> {
    pub selection: IndexBackwardArgs<I, T, O>,
    pub destinations: u64,
}
pub trait FlatKernel<T: IndexValue, O = T>: IndexBackwardKernel<T, O> {
    const FLAT: TypedKernel<FlatArgs<Self, T, O>>;
}

/// Preserve the original shared-list route while its full source list fits.
/// A complete feature group amortizes each membership comparison across outputs.
#[cfg(clumsy_host)]
pub fn admitted(len: usize, destinations: usize, source: usize, shared_bytes: usize) -> bool {
    let Some(capacity) = (shared_bytes / 4).checked_sub(super::GROUP_TILE as usize) else {
        return false;
    };
    capacity != 0
        && source > capacity
        && source <= i32::MAX as usize
        && len <= i32::MAX as usize
        && destinations != 0
        && len.is_multiple_of(destinations)
        && len / destinations >= FEATURES
}

#[clumsy_compute::kernel(plan)]
pub fn plan<I, T, O>(args: &FlatArgs<I, T, O>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let a = &args.selection;
    if a.mode != 0
        || a.vector_indices != 1
        || a.axis >= a.axes.rank() as u64
        || a.len > i32::MAX as u64
        || a.index_count > i32::MAX as u64
        || (a.len != 0 && (args.destinations == 0 || !a.len.is_multiple_of(args.destinations)))
    {
        return Err(LaunchError::InvalidWork("invalid flat selection adjoint"));
    }
    if a.len > (isize::MAX as usize / size_of::<O>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    let jobs = if a.len == 0 {
        0
    } else {
        args.destinations.div_ceil(DESTINATIONS as u64) * (a.len / args.destinations).div_ceil(FEATURES as u64)
    };
    let mut decision = LaunchPlan::linear(jobs * WORKGROUP_SIZE as u64, WORKGROUP_SIZE as u32, 4, context)?;
    if let LaunchDecision::Run(plan) = &mut decision {
        plan.config.workgroup_size = [WORKGROUP_SIZE as u32, 1, 1];
        plan.config.dynamic_shared_bytes = SHARED_WORDS * size_of::<u32>();
        context.validate(&plan.config)?;
    }
    Ok(decision)
}

/// # Safety
/// The original backward::map vector-selection contract holds with mode zero,
/// source/output extents at most I32::MAX, and destinations equal to the target
/// selected-axis dimension. Native geometry comes from plan: 256 complete-subgroup
/// workers and 256 exclusive shared bytes. Each chunk overwrites every bitmap
/// word, then publishes it before consumers read. Consumers finish before reuse.
/// Each output has one owner; its accumulator continues through ascending source
/// chunks and set bits, with one final narrowing. Masked/invalid IDs never name
/// a bit and therefore never read their cotangent. No global scratch is needed.
#[inline(always)]
pub unsafe fn map<I, T, O, A>(args: &impl FlatArgsView<I, T, O>)
where
    I: IndexElement,
    T: IndexValue + CastImpl<A>,
    O: IndexValue,
    A: IndexValue + CastImpl<O>,
{
    let a = args.selection();
    if a.len == 0 {
        return;
    }
    let rank = a.axes.rank();
    let axes = a.axes.external_handle();
    let axis = a.axis as usize;
    let destinations = args.destinations() as usize;
    let rows = a.len as usize / destinations;
    let tiles = destinations.div_ceil(DESTINATIONS);
    let jobs = tiles * rows.div_ceil(FEATURES);
    let gradient_step = axes.get(2 * rank + axis) as usize;
    let index_step = axes.get(3 * rank + axis) as usize;
    let mut right = 1usize;
    for dim in axis + 1..rank {
        right *= axes.get(dim) as usize;
    }
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let (mut job, job_step) = (
        clumsy_compute::execution::workgroup_id_x() as usize,
        clumsy_compute::execution::num_workgroups_x() as usize,
    );
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let (mut job, job_step) = (0usize, 1usize);
    #[derive(Clone, Copy)]
    struct Worker<A: Copy> {
        value: A,
        gradient: usize,
        output: usize,
        in_target: bool,
        in_gradient: bool,
        selected: u32,
        mask: u64,
    }
    let mut workers = workgroup::Workgroup::<_, WORKGROUP_SIZE>::new(Worker {
        value: A::zero(),
        gradient: 0,
        output: 0,
        in_target: false,
        in_gradient: false,
        selected: u32::MAX,
        mask: 0,
    });
    clumsy_compute::memory::LaunchShared::<u32>::first(SHARED_WORDS).with_scratch::<SHARED_WORDS>(|state| {
        while job < jobs {
            let destination_start = job % tiles * DESTINATIONS;
            let row_start = job / tiles * FEATURES;
            workers.phase_linear(
                #[inline(always)]
                |local_id, worker| {
                    let destination = destination_start + local_id as usize / FEATURES;
                    let row = row_start + local_id as usize % FEATURES;
                    worker.value = A::zero();
                    worker.gradient = 0;
                    worker.in_target = destination < destinations && row < rows;
                    worker.in_gradient = worker.in_target;
                    if worker.in_target {
                        worker.output = row / right * destinations * right + row % right + destination * right;
                        let mut remaining = row;
                        for dim in (0..rank).rev() {
                            if dim == axis {
                                continue;
                            }
                            let extent = core::num::NonZeroUsize::new_unchecked(axes.get(dim) as usize).get();
                            let coordinate = remaining % extent;
                            remaining /= extent;
                            if coordinate >= axes.get(rank + dim) as usize {
                                worker.in_gradient = false;
                                break;
                            }
                            worker.gradient += coordinate * axes.get(2 * rank + dim) as usize;
                        }
                    }
                },
            );
            let mut chunk = 0u32;
            while chunk < a.index_count as u32 {
                workers.phase_linear(
                    #[inline(always)]
                    |local_id, worker| {
                        let source = chunk + local_id;
                        worker.selected = if source < a.index_count as u32 {
                            let id = a.indices.get(source as usize * index_step);
                            if !id.masked() && id.valid(destinations as u64) {
                                id.position() as u32
                            } else {
                                u32::MAX
                            }
                        } else {
                            u32::MAX
                        };
                    },
                );
                for destination in 0..DESTINATIONS {
                    let selected = (destination_start + destination) as u32;
                    workers.subgroup(
                        #[inline(always)]
                        |worker| worker.selected as u64,
                        #[inline(always)]
                        |values| {
                            values
                                .map(|value| value as u32 == selected)
                                .ballot(SubgroupValue::full_mask())
                                .map(Width::<DEFAULT_LANES>::mask_bits)
                        },
                        #[inline(always)]
                        |worker, mask| worker.mask = mask,
                    );
                    workers.phase_linear(
                        #[inline(always)]
                        |local_id, worker| {
                            if (local_id as usize).is_multiple_of(DEFAULT_LANES) {
                                let word = destination * WORDS + local_id as usize / 32;
                                state.set(word, worker.mask as u32);
                                if DEFAULT_LANES == 64 {
                                    state.set(word + 1, (worker.mask >> 32) as u32);
                                }
                            }
                        },
                    );
                }
                workgroup::shared_barrier();
                workers.phase_linear(
                    #[inline(always)]
                    |local_id, worker| {
                        if worker.in_gradient {
                            let first = local_id as usize / FEATURES * WORDS;
                            for word in 0..WORDS {
                                let mut bits = state.get(first + word);
                                let take = |bits: &mut u32| -> A {
                                    let source = chunk as usize + word * 32 + bits.trailing_zeros() as usize;
                                    *bits &= *bits - 1;
                                    a.gradient.get(worker.gradient + source * gradient_step).conv()
                                };
                                // Overlap independent loads, never the ordered additions.
                                while bits != 0 {
                                    let first = take(&mut bits);
                                    if bits == 0 {
                                        worker.value = A::add(worker.value, first);
                                        break;
                                    }
                                    let second = take(&mut bits);
                                    let third = (bits != 0).then(|| take(&mut bits));
                                    let fourth = (bits != 0).then(|| take(&mut bits));
                                    worker.value = A::add(worker.value, first);
                                    worker.value = A::add(worker.value, second);
                                    if let Some(third) = third {
                                        worker.value = A::add(worker.value, third);
                                    }
                                    if let Some(fourth) = fourth {
                                        worker.value = A::add(worker.value, fourth);
                                    }
                                }
                            }
                        }
                    },
                );
                workgroup::shared_barrier();
                chunk += WORKGROUP_SIZE as u32;
            }
            workers.phase_linear(
                #[inline(always)]
                |_, worker| {
                    if worker.in_target {
                        a.output.set(worker.output, worker.value.conv::<O>());
                    }
                },
            );
            job += job_step;
        }
    });
}

macro_rules! value {($id:ident,$I:ty,$name:ident,$T:ty,$O:ty,$A:ty) => {paste::paste! {
    #[clumsy_compute::kernel(launch=plan)]
    /// # Safety
    /// flat::map's validated vector, shape, geometry and storage contract.
    pub unsafe fn [<clumsy_index_backward_flat_ $id _ $name>](args:FlatArgs<$I,$T,$O>) {map::<$I,$T,$O,$A>(&args);}
    impl FlatKernel<$T,$O> for $I {const FLAT:TypedKernel<FlatArgs<Self,$T,$O>>=[<clumsy_index_backward_flat_ $id _ $name>]::TYPED;}
}};}
macro_rules! index {($($id:ident=>$I:ty),+) => {$(
    value!($id,$I,f32,f32,f32,f32);
    value!($id,$I,f64,f64,f64,f64);
    value!($id,$I,bf16,clumsy_compute::BF16,clumsy_compute::BF16,f32);
    value!($id,$I,bf16_f32,clumsy_compute::BF16,f32,f32);
    value!($id,$I,f32_bf16,f32,clumsy_compute::BF16,f32);
)+};}
index!(u8=>u8,u16=>u16,u32=>u32,i64=>i64,u24=>clumsy_compute::U24);
