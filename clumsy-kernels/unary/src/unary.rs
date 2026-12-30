//! One tensor input with an optional uniform value parameter (Powf/Powi exponent).
//! Arguments carry inline-six axes or external U64 metadata;
//! RawTensor owns traversal and IO. No exponent tensor or dummy second input.
use clumsy_compute::{
    Contiguous,
    PacketElement,
    RawTensor,
    launch::{
        Backend,
        GridCap,
        LaunchContext,
    },
    memory::{
        Memory,
        MemoryValue,
    },
    ops::UnaryOp,
    raw_tensor::InlineSchedule,
    work::{
        LazyFnWork,
        LazyWork,
    },
};
#[cfg(clumsy_host)]
use clumsy_compute::{
    launch::{
        LaunchError,
        LaunchPlan,
        PlanResult,
    },
    raw_tensor::MapWork,
};

pub mod arguments;
pub use arguments::{
    Kernel,
    UnaryArgs,
    UnaryKernel,
};
#[cfg(all(feature = "alloc", clumsy_host))]
mod prepare;
#[cfg(all(feature = "alloc", clumsy_host))]
pub use prepare::{
    Prepared,
    prepare,
};

#[clumsy_compute::kernel(plan)]
fn count<T, P, U>(args: &UnaryArgs<T, P, U>, work: &MapWork) -> Result<(), LaunchError> {
    if args.len != work.elements() {
        return Err(LaunchError::InvalidWork("unary work count differs from arguments"));
    }
    Ok(())
}
/// The contiguous entries' metadata predicate: one job per element.
/// Numerical parameters do not change the job count.
#[clumsy_compute::kernel(plan)]
pub fn admit_contiguous<T, P, U>(args: &UnaryArgs<T, P, U>) -> Result<u64, LaunchError> {
    if args.len != 0 && !args.is_contiguous() {
        return Err(LaunchError::InvalidWork("unary contiguous entry requires dense input"));
    }
    Ok(args.len)
}
/// Scalar flat traversal over the admitted jobs.
#[clumsy_compute::kernel(plan)]
pub fn plan_contiguous<T, P, U>(args: &UnaryArgs<T, P, U>, work: &MapWork, context: &LaunchContext<'_>) -> PlanResult {
    count(args, work)?;
    LaunchPlan::linear(admit_contiguous(args)?, 128, 4, context)
}
/// The strided entries' metadata predicate: one job per element, in every
/// layout the packet describes. In particular, it never dereferences
/// external axes.
#[clumsy_compute::kernel(plan)]
pub fn admit_strided<T, P, U>(args: &UnaryArgs<T, P, U>) -> Result<u64, LaunchError> {
    Ok(args.len)
}
/// Scalar logical traversal with indexing, not another packet classifier.
#[clumsy_compute::kernel(plan)]
pub fn plan_strided<T: 'static, P, U>(
    args: &UnaryArgs<T, P, U>,
    work: &MapWork,
    context: &LaunchContext<'_>,
) -> PlanResult {
    count(args, work)?;
    let jobs = admit_strided(args)?;
    if let Some((rank, axes)) = crate::mapping::UnaryMapping::prepared_axes(args) {
        prepared_work::<T>(jobs, rank, axes, |_| {}).launch_plan(context)
    } else {
        LaunchPlan::linear(jobs, 128, strided_cap::<T>(jobs, args.rank(), None, context), context)
    }
}

/// Bind the prepared schedule to both interpretations of this work.
#[inline(always)]
fn prepared_work<T: 'static>(
    len: u64,
    rank: usize,
    axes: &[[u32; arguments::INLINE_AXIS_CAP]; 4],
    execute: impl FnOnce(InlineSchedule),
) -> impl LazyWork<Output = ()> {
    let schedule = InlineSchedule::GridStride1;
    LazyFnWork::new(
        #[inline(always)]
        move || execute(schedule),
        #[inline(always)]
        move |context: &LaunchContext<'_>| {
            let cap = strided_cap::<T>(len, rank, Some((rank, axes)), context);
            clumsy_compute::raw_tensor::plan_inline_strided(len, schedule, cap, context)
        },
    )
}

fn strided_cap<T: 'static>(
    len: u64,
    rank: usize,
    prepared: Option<(usize, &[[u32; arguments::INLINE_AXIS_CAP]; 4])>,
    context: &LaunchContext<'_>,
) -> GridCap {
    let gpu = context.gpu;
    // The fallback expands CUDA 32-bit one-axis gathers from 256Ki and HIP
    // from 1Mi. Prepared CUDA F32 matrices refine the cap below.
    // These are scheduling caps, not function occupancy estimates.
    let minimum = match gpu.backend {
        Backend::Cuda => 256 * 1024,
        Backend::Hip => 1024 * 1024,
    };
    let default_cap = if size_of::<T>() == 4 && rank == 1 && len >= minimum {
        GridCap::PerMultiprocessor(
            match gpu.backend {
                Backend::Cuda if len >= 1024 * 1024 => gpu.max_workgroups_per_multiprocessor,
                _ => gpu
                    .max_workgroups_per_multiprocessor
                    .min(gpu.max_work_items_per_multiprocessor / 128),
            }
            .max(1),
        )
    } else {
        GridCap::PerComputeUnit(4)
    };
    if let Some((2, axes)) = prepared
        && gpu.backend == Backend::Cuda
        && core::any::TypeId::of::<T>() == core::any::TypeId::of::<f32>()
        && axes[0][0] > 1
        && axes[0][1] > 1
    {
        if axes[1][0] == 1 && axes[1][1] == axes[0][0] {
            // Transposed loads favor a tighter grid than padded or broadcast rows.
            if len < 256 * 1024 {
                default_cap
            } else {
                let cap = if len < 1024 * 1024 { 16 } else { 8 };
                GridCap::PerMultiprocessor(gpu.max_workgroups_per_multiprocessor.min(cap).max(1))
            }
        } else {
            GridCap::PerMultiprocessor(gpu.max_workgroups_per_multiprocessor.max(1))
        }
    } else {
        default_cap
    }
}
/// Dense grouped IO assigns eight values per lane; non-flat runs keep their cap.
#[clumsy_compute::kernel(plan)]
pub fn plan_grouped<P>(args: &UnaryArgs<f32, P>, work: &MapWork, context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    count(args, work)?;
    if args.len != 0
        && work
            .for_memories::<f32, f32>(&[&args.input], &args.output)?
            .packet_jobs()
            == 0
    {
        return Err(LaunchError::InvalidWork(
            "unary grouped entry requires packet-compatible storage",
        ));
    }
    let jobs = if args.is_contiguous() {
        args.len.div_ceil(8)
    } else {
        args.len
    };
    let cap = if args.is_contiguous() {
        GridCap::PerMultiprocessor(gpu.max_workgroups_per_multiprocessor)
    } else {
        GridCap::PerComputeUnit(4)
    };
    LaunchPlan::linear(jobs, 128, cap, context)
}
/// Dense specialization of the same grouped IO contract.
#[clumsy_compute::kernel(plan)]
pub fn plan_contiguous_grouped<P>(args: &UnaryArgs<f32, P>, work: &MapWork, context: &LaunchContext<'_>) -> PlanResult {
    if args.len != 0 && !args.is_contiguous() {
        return Err(LaunchError::InvalidWork(
            "unary contiguous grouped entry requires dense input",
        ));
    }
    plan_grouped(args, work, context)
}

// Selection is outside the element loop; the fixed inline bound is retained.
macro_rules! layout {
    ($args:ident,|$input:ident,$output:ident|$body:block) => {{
        let len = $args.len() as usize;
        if len != 0 {
            let $output = RawTensor::new($args.output(), Contiguous::new(len));
            if $args.is_contiguous() {
                let $input = RawTensor::new($args.input(), Contiguous::new(len));
                $body
            } else if $args.is_indirect() {
                let [dims, strides] = $args.axes_external();
                let $input = RawTensor::new($args.input(), (len, dims, strides));
                $body
            } else {
                let [dims, strides] = $args.inline_axes();
                let $input = RawTensor::new($args.input(), (len, dims, strides));
                $body
            }
        }
    }};
}
/// Adaptive CPU/source mapping; the uniform parameter is captured by op.
/// # Safety
/// Input/output and processor-local metadata satisfy RawTensor::map:
/// correct extents, aligned scalar storage, matching count, disjoint
/// output, valid lifetimes, no conflicting accesses, one-dimensional GPU
/// launch or one CPU caller per share. Handles already include storage offsets.
#[inline(always)]
pub unsafe fn map<T, P, U>(op: &impl UnaryOp<T, Output = U>, args: &impl crate::mapping::UnaryMapping<T, P, U>)
where
    T: MemoryValue,
    U: MemoryValue,
{
    layout!(args, |input, output| {
        input.map(&output, op);
    });
}
/// Grouped IO after the host has resolved RawTensor's packet proof.
/// # Safety
/// map's contract and RawTensor::map_packets' exact layout/address proof.
#[inline(always)]
pub(crate) unsafe fn map_grouped<T, P>(op: &impl UnaryOp<T, Output = T>, args: &impl crate::mapping::UnaryMapping<T, P>)
where
    T: PacketElement,
{
    layout!(args, |input, output| {
        input.map_packets(&output, op);
    });
}
/// Keep the dense layout known while using the same packet traversal.
/// # Safety
/// map_grouped's contract, with contiguous input.
#[cfg(any(
    not(clumsy_spirv),
    all(
        any(not(feature = "selected-kernels"), feature = "all-kernels", feature = "kernel-abs"),
        any(not(feature = "selected-dtypes"), feature = "all-dtypes", feature = "dtype-f32")
    )
))]
#[inline(always)]
pub(crate) unsafe fn map_contiguous_grouped<T, P>(
    op: &impl UnaryOp<T, Output = T>,
    args: &impl crate::mapping::UnaryMapping<T, P>,
) where
    T: PacketElement,
{
    if args.len() == 0 {
        return;
    }
    clumsy_compute::device_assume!(args.is_contiguous(), "unary_contiguous_grouped_layout");
    let input = RawTensor::new(args.input(), Contiguous::new(args.len() as usize));
    let output = RawTensor::new(args.output(), Contiguous::new(args.len() as usize));
    input.map_packets(&output, op);
}

/// Flat scalar execution with no vector/alignment decision.
/// # Safety
/// map's storage/execution contract, with contiguous input.
#[cfg_attr(any(not(feature = "fast-cpu-compile"), clumsy_device), inline(always))]
#[cfg_attr(all(feature = "fast-cpu-compile", clumsy_host), optimize(none))]
pub unsafe fn map_contiguous<T: MemoryValue, P, U: MemoryValue>(
    op: &impl UnaryOp<T, Output = U>,
    args: &impl crate::mapping::UnaryMapping<T, P, U>,
) {
    if args.len() == 0 {
        return;
    }
    clumsy_compute::device_assume!(args.is_contiguous(), "unary_contiguous_layout");
    let input = RawTensor::new(args.input(), Contiguous::new(args.len() as usize));
    let output = RawTensor::new(args.output(), Contiguous::new(args.len() as usize));
    let mut scratch = core::mem::MaybeUninit::uninit();
    input.map_into(&output, op, scratch.as_mut_ptr());
}
/// Scalar arithmetic with prepared offsets when proven, otherwise wide projection.
/// # Safety
/// map's complete storage, metadata and execution contract.
/// Prepared work uses plan_strided's one-value grid-stride geometry.
#[cfg_attr(any(not(feature = "fast-cpu-compile"), clumsy_device), inline(always))]
#[cfg_attr(all(feature = "fast-cpu-compile", clumsy_host), optimize(none))]
pub unsafe fn map_strided<T: MemoryValue, P, U: MemoryValue>(
    op: &impl UnaryOp<T, Output = U>,
    args: &impl crate::mapping::UnaryMapping<T, P, U>,
) {
    let mut scratch = core::mem::MaybeUninit::uninit();
    let scratch = scratch.as_mut_ptr();
    if let Some((rank, axes)) = args.prepared_axes() {
        prepared_work::<T>(
            args.len(),
            rank,
            axes,
            #[inline(always)]
            |schedule| {
                let input = args.input();
                let output = RawTensor::new(args.output(), Contiguous::new(args.len() as usize));
                output
                    .generate_inline_strided_into::<1, 0, u32>(
                        (args.len() as usize, (rank, &axes[0]), (rank, &axes[1])),
                        #[inline(always)]
                        |axis| [axes[1][axis]],
                        [&axes[2], &axes[3]],
                        schedule,
                        #[inline(always)]
                        |[offset], destination| {
                            op.scalar_into(input.offset_elements(offset as usize), destination, scratch)
                        },
                    )
                    .execute();
            },
        )
        .execute();
        return;
    }
    layout!(args, |input, output| {
        input.map_into(&output, op, scratch);
    });
}

// Scalar and grouped roles are explicit in the export table. Keep the
// unswitch callback inline so fixed configurations reach the traversal.
macro_rules! scalar_entry {
    (direct, $kind:ty, $ty:ty, $scalar:ident, $op:expr, $args:expr) => {
        $crate::unary::$scalar($op, $args)
    };
    (unswitch, $kind:ty, $ty:ty, $scalar:ident, $op:expr, $args:expr) => {
        <$kind as clumsy_compute::ops::UnaryOp<$ty>>::unswitch(
            $op,
            #[inline(always)]
            |op| $crate::unary::$scalar(op, $args),
        )
    };
}
macro_rules! grouped_entry {
    (none, $($rest:tt)*) => {};
    ($role:ident, $ty:ty, $parameter:ty, $name:ident, $value:pat => $construct:expr) => {paste::paste! {
        #[clumsy_compute::kernel(launch=unary::plan_grouped,work=clumsy_compute::raw_tensor::MapWork,selection=$name)]
        /// # Safety
        /// unary::map_grouped's storage, layout/alignment proof and execution contract.
        pub unsafe fn [<$name _grouped>](args: UnaryArgs<$ty, $parameter>) {
            let $value = args.parameter;
            unary::map_grouped(&$construct, &args);
        }
    }};
}
macro_rules! grouped_descriptor {
    (none, $ty:ty, $name:ident) => {};
    (grouped, $ty:ty, $name:ident) => {paste::paste! {
        const GROUPED: Option<Kernel<$ty, Self::Parameter>> = Some([<$name _grouped>]::TYPED);
    }};
    (contiguous_grouped, $ty:ty, $name:ident) => {paste::paste! {
        const GROUPED: Option<Kernel<$ty, Self::Parameter>> = Some([<$name _grouped>]::TYPED);
        const CONTIGUOUS_GROUPED: Option<Kernel<$ty, Self::Parameter>> = Some([<$name _contiguous_grouped>]::TYPED);
    }};
    (hip_contiguous_grouped, $ty:ty, $name:ident) => {paste::paste! {
        const GROUPED: Option<Kernel<$ty, Self::Parameter>> = Some([<$name _grouped>]::TYPED);
        #[cfg(not(any(clumsy_spirv, clumsy_cuda)))]
        const HIP_CONTIGUOUS_GROUPED: Option<Kernel<$ty, Self::Parameter>> = Some([<$name _contiguous_grouped>]::TYPED);
    }};
}
pub(crate) use {
    grouped_descriptor,
    grouped_entry,
    scalar_entry,
};
