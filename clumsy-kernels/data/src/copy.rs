//! Raw argument binding for shared strided-to-contiguous copy.
#[cfg(clumsy_host)]
use crate::arguments::CopyArgs;
use crate::arguments::{
    CopyArgsView,
    CopyLayout,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::memory::MemoryValue;

/// Metadata-only predicate: one job per copied element. In particular, it
/// never dereferences external CUDA axes.
#[clumsy_compute::kernel(plan)]
pub fn admit<T, L>(args: &CopyArgs<T, L>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(args.len)
}

/// Metadata-only policy over the admitted jobs.
#[clumsy_compute::kernel(plan)]
pub fn plan<T, L>(args: &CopyArgs<T, L>, _: &(), context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(admit(args)?, 256, 4, context)
}

/// # Safety
/// clumsy_compute::data::copy's source, destination, layout and alias contracts apply.
#[inline(always)]
pub unsafe fn map<T: MemoryValue, L: CopyLayout>(args: &impl CopyArgsView<T, L>) {
    if args.len() == 0 {
        return;
    }
    let len = args.len() as usize;
    let output = clumsy_compute::RawTensor::new(args.output(), clumsy_compute::Contiguous::new(len));
    args.layout().with_axes(
        len,
        #[inline(always)]
        |[dims, strides]| {
            clumsy_compute::RawTensor::new(args.source(), (len, dims, strides)).copy_to(&output);
        },
    );
}
