//! Raw argument binding for shared contiguous fill.
#[cfg(clumsy_host)]
use crate::arguments::FillArgs;
use crate::arguments::FillArgsView;
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::memory::MemoryValue;

/// Metadata-only predicate. Fill has one scalar job per stored element.
#[clumsy_compute::kernel(plan)]
pub fn admit<T>(args: &FillArgs<T>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(args.len)
}

/// Metadata-only policy over the admitted jobs.
#[clumsy_compute::kernel(plan)]
pub fn plan<T>(args: &FillArgs<T>, _: &(), context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(admit(args)?, 256, 4, context)
}

/// # Safety
/// clumsy_compute::data::fill's destination, extent and access contracts apply.
#[inline(always)]
pub unsafe fn map<T: MemoryValue>(args: &impl FillArgsView<T>) {
    if args.len() == 0 {
        return;
    }
    let output = clumsy_compute::RawTensor::new(args.output(), clumsy_compute::Contiguous::new(args.len() as usize));
    output.fill(args.value().0);
}
