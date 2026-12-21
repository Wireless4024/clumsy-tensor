//! Ordered value adjoints. Each destination gathers its contributions; indices
//! are read-only, sentinels are structural zeros and duplicate order is explicit.
#[cfg(not(clumsy_spirv))]
pub mod flat;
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
    Contiguous,
    RawTensor,
    TypedKernel,
    element::packet::BoundAxes,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
};

/// axes: target dimensions, cotangent dimensions, cotangent strides, normalized
/// index strides, each rank words. Origins are included in the pointers. Modes:
/// 0 = selection source, 1 = additive source, 2 = overwrite source, 3 = overwrite base.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct IndexBackwardArgs<I, T, O = T> {
    pub indices: Global<I>,
    pub gradient: Global<T>,
    pub output: Global<O, ReadWrite>,
    pub axes: BoundAxes<4>,
    pub len: u64,
    pub axis: u64,
    pub index_count: u64,
    pub mode: u32,
    /// One when normalized non-axis index strides are zero and every lane uses
    /// the same index vector; zero for independent index rows. The vector's
    /// index_count strided elements are readable even for cropped output rows.
    pub vector_indices: u32,
}
pub trait IndexBackwardKernel<T: IndexValue, O = T>: IndexElement {
    const BACKWARD: TypedKernel<IndexBackwardArgs<Self, T, O>>;
}
#[clumsy_compute::kernel(plan)]
pub fn admit<I, T, O>(args: &IndexBackwardArgs<I, T, O>) -> Result<u64, LaunchError> {
    if args.mode > 3 || args.axis >= args.axes.rank() as u64 || args.vector_indices > 1 {
        return Err(LaunchError::InvalidWork("invalid indexing adjoint mode/axis"));
    }
    if args.len > (isize::MAX as usize / size_of::<O>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    Ok(args.len)
}
#[clumsy_compute::kernel(plan)]
pub fn plan<I, T, O>(args: &IndexBackwardArgs<I, T, O>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let mut decision = LaunchPlan::linear(admit(args)?, 256, 4, context)?;
    if args.mode == 1 || args.len > i32::MAX as u64 {
        return Ok(decision);
    }
    if let LaunchDecision::Run(plan) = &mut decision {
        let gpu = context.gpu;
        let workgroup_size = 1u32 << plan.config.workgroup_size[0].ilog2();
        let bytes = shared_bytes(context);
        let lanes = grouped_lanes(
            args.mode,
            args.index_count,
            args.vector_indices != 0,
            (workgroup_size as usize / 2).min(gpu.max_workgroup_size[1] as usize / 2),
            bytes,
        );
        if lanes != 0 {
            plan.config.workgroup_size = [workgroup_size / (2 * lanes as u32), 2 * lanes as u32, 1];
            plan.config.dynamic_shared_bytes = (GROUP_TILE as usize + args.index_count as usize)
                * if args.vector_indices != 0 { 1 } else { lanes }
                * 4;
            context.validate(&plan.config)?;
        }
    }
    Ok(decision)
}

/// Effective shared budget of the loaded original adjoint entry.
#[cfg(clumsy_host)]
pub fn shared_bytes(context: &LaunchContext<'_>) -> usize {
    context
        .function
        .max_dynamic_shared_bytes
        .min(
            context
                .gpu
                .shared_bytes_per_workgroup_optin
                .saturating_sub(context.function.static_shared_bytes),
        )
        .min(crate::operations::SCATTER_SHARED_BYTES)
}

#[cfg(not(clumsy_spirv))]
const GROUP_TILE: u32 = 256;

#[cfg(clumsy_host)]
#[inline(always)]
fn grouped_lanes(mode: u32, source: u64, vector: bool, limit: usize, bytes: usize) -> usize {
    if source > i32::MAX as u64 {
        return 0;
    }
    if mode >= 2 {
        // Give a whole workgroup to a row. Short scans don't have even one
        // ID per worker to amortize clearing and building the heads.
        return usize::from(
            limit != 0 && source >= GROUP_TILE as u64 && GROUP_TILE as usize + source as usize <= bytes / 4,
        );
    }
    crate::update_execution::lanes(
        GROUP_TILE as usize + source as usize,
        if vector {
            crate::IndexOp::IndexAdd
        } else {
            crate::IndexOp::ScatterAdd
        },
        32,
        limit,
        bytes,
    )
}

/// Destination tiles share ordered index groups across their scalar outputs.
/// Native Y/2 carries the resource-checked lane count; CPU uses the same phases.
#[cfg(not(clumsy_spirv))]
#[inline(always)]
unsafe fn grouped<I, T, O, A>(args: &impl IndexBackwardArgsView<I, T, O>) -> bool
where
    I: IndexElement,
    T: IndexValue + CastImpl<A>,
    O: IndexValue,
    A: IndexValue + CastImpl<O>,
{
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    use clumsy_compute::execution;
    use clumsy_compute::workgroup;
    let vector = args.vector_indices() != 0;
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let (mut job, step, workgroup_size, lanes) = (
        execution::workgroup_id_x() as usize,
        execution::num_workgroups_x() as usize,
        execution::workgroup_size_x() * execution::workgroup_size_y(),
        execution::workgroup_size_y() / 2,
    );
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let (mut job, step, workgroup_size, lanes) = {
        if args.len() > i32::MAX as u64 {
            return false;
        }
        let lanes = grouped_lanes(
            args.mode(),
            args.index_count(),
            vector,
            128,
            crate::operations::SCATTER_SHARED_BYTES,
        );
        if lanes == 0 {
            return false;
        }
        (0usize, 1usize, 256u32, lanes as u32)
    };
    let rank = args.axes().rank();
    let axes = args.axes().external_handle();
    let axis = args.axis() as usize;
    let count = axes.get(axis) as u32;
    let source_count = args.index_count() as u32;
    let mode = args.mode();
    let bound = axes.get(rank + axis);
    // Overwrite needs only heads, not successor links. Spend the same shared
    // budget on a wider destination tile. Source gradients look up arbitrary
    // IDs, so the entire destination row must fit one such tile.
    let tile = if mode == 0 {
        GROUP_TILE
    } else {
        GROUP_TILE + source_count
    };
    let gradient_step = axes.get(2 * rank + axis) as usize;
    let index_step = axes.get(3 * rank + axis) as usize;
    let mut right = 1usize;
    for a in axis + 1..rank {
        right *= axes.get(a) as usize;
    }
    let rows = args.len() as usize / count as usize;
    let tiles = count.div_ceil(tile) as usize;
    let jobs = tiles * rows.div_ceil(lanes as usize);
    let state_lanes = if vector { 1 } else { lanes };
    let words = (GROUP_TILE + source_count) * state_lanes;
    let workers_per_lane = workgroup_size / lanes;
    #[derive(Clone, Copy)]
    struct Worker {
        lane: u32,
        first: u32,
        at: usize,
        in_target: bool,
        in_gradient: bool,
        gradient: usize,
        index: usize,
    }
    let mut workers = workgroup::Workgroup::<_, 256>::with_active(
        Worker {
            lane: 0,
            first: 0,
            at: 0,
            in_target: false,
            in_gradient: false,
            gradient: 0,
            index: 0,
        },
        workgroup_size as usize,
    );
    workers.phase_linear(
        #[inline(always)]
        |local_id, worker| {
            (worker.lane, worker.first) = if right == 1 {
                (local_id / workers_per_lane, local_id % workers_per_lane)
            } else {
                (local_id % lanes, local_id / lanes)
            };
        },
    );
    clumsy_compute::memory::LaunchShared::<u32>::first(words as usize)
        .with_scratch::<{ crate::operations::SCATTER_SHARED_BYTES / 4 }>(|state| {
            while job < jobs {
                let start = (job % tiles) as u32 * tile;
                let group = job / tiles * lanes as usize;
                let end = (start + tile).min(count);
                let groups = crate::grouping::Groups {
                    state,
                    start,
                    end: if mode == 2 { bound as u32 } else { end },
                    tile,
                    source: source_count,
                    lanes: state_lanes,
                    last_axis: right == 1,
                    additive: mode == 0,
                };
                workers.phase_linear(
                    #[inline(always)]
                    |mut local_id, worker| {
                        while local_id < words {
                            state.set(local_id as usize, 0);
                            local_id += workgroup_size;
                        }
                        worker.at = group + worker.lane as usize;
                        worker.in_target = worker.at < rows;
                        worker.in_gradient = worker.in_target;
                        worker.gradient = 0;
                        worker.index = 0;
                        if worker.in_target {
                            let mut remaining = worker.at;
                            for a in (0..rank).rev() {
                                if a == axis {
                                    continue;
                                }
                                let dim = core::num::NonZeroUsize::new_unchecked(axes.get(a) as usize).get();
                                let coordinate = remaining % dim;
                                remaining /= dim;
                                if coordinate >= axes.get(rank + a) as usize {
                                    worker.in_gradient = false;
                                    break;
                                }
                                worker.gradient += coordinate * axes.get(2 * rank + a) as usize;
                                worker.index += coordinate * axes.get(3 * rank + a) as usize;
                            }
                        }
                    },
                );
                // Inputs are immutable; only shared grouping state crosses workers.
                workgroup::shared_barrier();
                groups.build(
                    &mut workers,
                    args.indices(),
                    index_step,
                    workgroup_size,
                    #[inline(always)]
                    |local_id, worker| {
                        if vector {
                            Some((0, local_id, 0))
                        } else if worker.in_gradient {
                            Some((worker.lane, worker.first, worker.index))
                        } else {
                            None
                        }
                    },
                );
                workgroup::shared_barrier();
                workers.phase_linear(
                    #[inline(always)]
                    |_, worker| {
                        if worker.in_target {
                            let out = worker.at / right * count as usize * right + worker.at % right;
                            let mut destination = start + worker.first;
                            while destination < end {
                                let mut value = A::zero();
                                if worker.in_gradient && mode == 0 {
                                    let mut position = groups.head(worker.lane, destination);
                                    while position != 0 {
                                        value = A::add(
                                            value,
                                            args.gradient()
                                                .get(
                                                    worker.gradient
                                                        + (source_count - position) as usize * gradient_step,
                                                )
                                                .conv(),
                                        );
                                        position = groups.successor(worker.lane, position);
                                    }
                                } else if worker.in_gradient && mode == 2 {
                                    // Only the final source position for this ID may read the seed.
                                    let id = args.indices().get(worker.index + destination as usize * index_step);
                                    if !id.masked()
                                        && id.valid(bound)
                                        && groups.head(worker.lane, id.position() as u32) == destination + 1
                                    {
                                        value = args
                                            .gradient()
                                            .get(worker.gradient + id.position() * gradient_step)
                                            .conv();
                                    }
                                } else if worker.in_gradient && groups.head(worker.lane, destination) == 0 {
                                    // An untouched base reads its own coordinate, never a source ID.
                                    value = args
                                        .gradient()
                                        .get(worker.gradient + destination as usize * gradient_step)
                                        .conv();
                                }
                                args.output().set(out + destination as usize * right, value.conv::<O>());
                                destination += workers_per_lane;
                            }
                        }
                    },
                );
                // Each global output has one owner; wait for shared-state reuse.
                workgroup::shared_barrier();
                job += step;
            }
        });
    true
}
/// # Safety
/// Host preparation validated original indexing shapes and every non-sentinel
/// index against its bound, including after any safe mutation of saved indices.
/// Metadata contains 4*rank readable u64 words; target dimensions multiply to
/// len, axis<rank, mode<=3, all index/cotangent spans and products fit usize and
/// their retained allocations. Normalized index strides are zero off-axis for
/// vector indices. mode 0 uses index_count cotangent-axis positions, other modes
/// use source-axis positions. Input/output GPU addresses are scalar aligned;
/// output covers len exclusive initialized-on-return values, disjoint from both
/// inputs and metadata. Retain all allocations/owners through GPU completion and
/// access guards through enqueue. vector_indices is 0 or 1; one requires zero
/// normalized non-axis index strides and a readable index_count-element strided
/// vector, independently of which output rows intersect the cotangent. Native
/// geometry comes from plan: Y/2
/// encodes cooperative grouping lanes, and Z is one. Empty work touches no
/// pointer; an absent contributor writes positive zero rather than reading grad.
#[inline(always)]
pub unsafe fn map<I, T, O, A>(args: &impl IndexBackwardArgsView<I, T, O>)
where
    I: IndexElement,
    T: IndexValue + CastImpl<A>,
    O: IndexValue,
    A: IndexValue + CastImpl<O>,
{
    if args.len() == 0 {
        return;
    }
    let rank = args.axes().rank();
    let axes = args.axes().external_handle();
    let axis = args.axis() as usize;
    let mode = args.mode();
    let count = args.index_count() as usize;
    let gs = axes.get(2 * rank + axis) as usize;
    let is = axes.get(3 * rank + axis) as usize;
    let bound = axes.get(rank + axis) as usize;
    #[cfg(not(clumsy_spirv))]
    {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        let cooperative = clumsy_compute::execution::workgroup_size_y() > 1;
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        let cooperative = mode != 1;
        if cooperative {
            // Only the device sees the cotangent shape. When a full head
            // table won't fit, only Y=0 runs the X-only scalar traversal.
            if mode == 2 && bound > count.saturating_add(GROUP_TILE as usize) {
                if clumsy_compute::execution::local_id_y() != 0 {
                    return;
                }
            } else if grouped::<I, T, O, A>(args) {
                return;
            }
        }
    }
    RawTensor::new(args.output(), Contiguous::new(args.len() as usize)).generate(
        #[inline(always)]
        |index| {
            let mut remaining = index;
            let mut gbase = 0usize;
            let mut ibase = 0usize;
            let mut at = 0usize;
            // Keep one loop exit in shaders: LLVM's structurizer can
            // otherwise drop the backedge of a cropped or duplicate scan.
            // Finish the scan, but still branch before reading the seed.
            let mut cropped = 0usize;
            for a in (0..rank).rev() {
                let dim = core::num::NonZeroUsize::new_unchecked(axes.get(a) as usize).get();
                let coordinate = remaining % dim;
                remaining /= dim;
                if a == axis {
                    at = coordinate;
                } else {
                    let coordinate = if cfg!(clumsy_spirv) {
                        let outside = coordinate >= axes.get(rank + a) as usize;
                        cropped += usize::from(outside);
                        if outside { 0 } else { coordinate }
                    } else {
                        if mode == 0 && coordinate >= axes.get(rank + a) as usize {
                            return O::zero();
                        }
                        coordinate
                    };
                    gbase += coordinate * axes.get(2 * rank + a) as usize;
                    ibase += coordinate * axes.get(3 * rank + a) as usize;
                }
            }
            if cropped != 0 {
                return O::zero();
            }
            let overwritten = |start, destination| {
                // Count in whole words: reducing a packed predicate vector
                // would require sub-byte arithmetic in the shader.
                let mut matches = 0usize;
                for j in start..count {
                    let id = args.indices().get(ibase + j * is);
                    if !id.masked() && id.position() == destination {
                        if !cfg!(clumsy_spirv) {
                            return true;
                        }
                        matches += 1;
                    }
                }
                matches != 0
            };
            if mode == 0 {
                let mut sum = A::zero();
                for j in 0..count {
                    let id = args.indices().get(ibase + j * is);
                    if !id.masked() && id.position() == at {
                        sum = A::add(sum, args.gradient().get(gbase + j * gs).conv());
                    }
                }
                sum.conv::<O>()
            } else if mode == 3 {
                if overwritten(0, at) {
                    return O::zero();
                }
                args.gradient().get(gbase + at * gs).conv::<A>().conv::<O>()
            } else {
                let id = args.indices().get(ibase + at * is);
                if id.masked() {
                    return O::zero();
                }
                let selected = id.position();
                // Validation is mandatory; this also keeps a stale malformed raw
                // index from becoming an unchecked cotangent address.
                if !id.valid(bound as u64) {
                    return O::zero();
                }
                if mode == 2 && overwritten(at + 1, selected) {
                    return O::zero();
                }
                args.gradient().get(gbase + selected * gs).conv::<A>().conv::<O>()
            }
        },
    );
}
macro_rules! value {($id:ident,$I:ty,$name:ident,$T:ty,$O:ty,$A:ty) => {paste::paste! {
    #[clumsy_compute::kernel(launch=plan, admit=admit)]
    /// # Safety
    /// backward::map's validated shape/index, address and lifetime contract.
    pub unsafe fn [<clumsy_index_backward_ $id _ $name>](args:IndexBackwardArgs<$I,$T,$O>) {map::<$I,$T,$O,$A>(&args);}
    impl IndexBackwardKernel<$T,$O> for $I {const BACKWARD:TypedKernel<IndexBackwardArgs<Self,$T,$O>>=[<clumsy_index_backward_ $id _ $name>]::TYPED;}
}};}
macro_rules! index {($($id:ident=>$I:ty),+) => {$(
    value!($id,$I,f32,f32,f32,f32);
    value!($id,$I,f64,f64,f64,f64);
    value!($id,$I,bf16,clumsy_compute::BF16,clumsy_compute::BF16,f32);
    value!($id,$I,bf16_f32,clumsy_compute::BF16,f32,f32);
    value!($id,$I,f32_bf16,f32,clumsy_compute::BF16,f32);
)+};}
index!(u8=>u8,u16=>u16,u32=>u32,i64=>i64);
index!(u24=>clumsy_compute::U24);
