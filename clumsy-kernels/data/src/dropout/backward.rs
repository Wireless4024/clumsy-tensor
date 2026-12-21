//! Native replay into an initialized gradient destination.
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

#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
pub struct BackwardArgs<T> {
    pub replay: DropoutArgs<T, T>,
    pub axes: Axes<4>,
    pub add: u32,
}

pub trait BackwardKernel: DropoutKernel<Compute = Self> {
    const BACKWARD: TypedKernel<BackwardArgs<Self>>;
}

#[clumsy_compute::kernel(plan)]
fn plan<T: BackwardKernel>(a: &BackwardArgs<T>, work: &(), context: &LaunchContext<'_>) -> PlanResult {
    if !a.axes.is_contiguous() && !a.axes.has_narrow_dividers() {
        return Err(LaunchError::InvalidWork(
            "dropout requires flat or bounded prepared seed axes",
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
    ($name:ident, $ty:ty) => {
        /// # Safety
        /// `apply`'s replay contract, with source addressed by flat or prepared
        /// axes matching len and bounded input spans. With nonzero add, output
        /// holds an initialized gradient, disjoint from the entire source view.
        #[clumsy_compute::kernel(launch = plan)]
        pub unsafe fn $name(args: BackwardArgs<$ty>) {
            super::replay(
                &args.replay,
                |i| offset(&args.axes, i),
                |i, value| {
                    // Ordinary multiply then add preserves the rounded contribution,
                    // including addition of +0 on discarded lanes.
                    if args.add != 0 {
                        args.replay.output.get(i) + value
                    } else {
                        value
                    }
                },
            );
        }
        impl BackwardKernel for $ty {
            const BACKWARD: TypedKernel<BackwardArgs<Self>> = $name::TYPED;
        }
    };
}
entry!(clumsy_dropout_backward_f32, f32);
entry!(clumsy_dropout_backward_f64, f64);
