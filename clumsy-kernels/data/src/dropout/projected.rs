//! Native replay from a view into a fresh output or a gradient destination.
use super::{
    DropoutArgs,
    DropoutKernel,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    PlanResult,
};
use clumsy_compute::{
    TypedKernel,
    element::{
        packet::Axes,
        prepared_offsets,
    },
    memory::Memory,
};

/// One layout contract for overwrite and accumulation. Only the latter
/// requires a previously initialized destination.
#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
pub struct ProjectedArgs<T, C> {
    pub replay: DropoutArgs<T, C>,
    pub axes: Axes<4>,
}

pub trait ProjectedKernel: DropoutKernel {
    const PROJECTED: TypedKernel<ProjectedArgs<Self, Self::Compute>>;
}

pub trait AccumulateKernel: ProjectedKernel<Compute = Self> {
    const ACCUMULATE: TypedKernel<ProjectedArgs<Self, Self>>;
}

#[clumsy_compute::kernel(plan)]
fn plan<T: ProjectedKernel>(a: &ProjectedArgs<T, T::Compute>, work: &(), context: &LaunchContext<'_>) -> PlanResult {
    if !a.axes.is_contiguous() && !a.axes.has_narrow_dividers() {
        return Err(LaunchError::InvalidWork(
            "dropout requires flat or bounded prepared source axes",
        ));
    }
    super::plan(&a.replay, work, context)
}

#[inline(always)]
unsafe fn offset(axes: &Axes<4>, index: usize) -> usize {
    if axes.is_contiguous() {
        return index;
    }
    let [dims, strides, mul, shift] = axes.inline_planes();
    let [at] = prepared_offsets::<1, 0, u32>(index as u32, axes.rank(), |i| dims[i], [mul, shift], |i| [strides[i]]);
    at as usize
}

macro_rules! entry {
    ($name:ident, $ty:ty, $compute:ty) => {
        /// # Safety
        /// `apply`'s contract, with the source addressed by flat or prepared
        /// axes matching len and bounded input spans, disjoint from output.
        #[clumsy_compute::kernel(launch = plan)]
        pub unsafe fn $name(args: ProjectedArgs<$ty, $compute>) {
            super::replay(&args.replay, |i| offset(&args.axes, i), |_, value| value);
        }
        impl ProjectedKernel for $ty {
            const PROJECTED: TypedKernel<ProjectedArgs<Self, Self::Compute>> = $name::TYPED;
        }
    };
}
entry!(clumsy_dropout_projected_f32, f32, f32);
entry!(clumsy_dropout_projected_f64, f64, f64);
entry!(clumsy_dropout_projected_f16, clumsy_compute::F16, f32);
entry!(clumsy_dropout_projected_bf16, clumsy_compute::BF16, f32);

macro_rules! accumulate {
    ($name:ident, $ty:ty) => {
        /// # Safety
        /// Same as projected overwrite, but the destination must already
        /// contain an initialized gradient.
        #[clumsy_compute::kernel(launch = plan)]
        pub unsafe fn $name(args: ProjectedArgs<$ty, $ty>) {
            super::replay(
                &args.replay,
                |i| offset(&args.axes, i),
                |i, value| {
                    // Ordinary multiply then add preserves the rounded contribution,
                    // including addition of +0 on discarded lanes.
                    args.replay.output.get(i) + value
                },
            );
        }
        impl AccumulateKernel for $ty {
            const ACCUMULATE: TypedKernel<ProjectedArgs<Self, Self>> = $name::TYPED;
        }
    };
}
accumulate!(clumsy_dropout_accumulate_f32, f32);
accumulate!(clumsy_dropout_accumulate_f64, f64);
