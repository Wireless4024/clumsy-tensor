//! One independent element per job; no allocation, reduction or shared scratch.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
use crate::arguments::AdamWArgs;
use crate::arguments::AdamWArgsView;
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::{
    Contiguous,
    RawTensor,
    memory::Memory,
};

#[clumsy_compute::kernel(plan)]
pub fn admit(args: &AdamWArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(args.len)
}

#[clumsy_compute::kernel(plan)]
pub fn plan(args: &AdamWArgs, _: &(), context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::elementwise(admit(args)?, context)
}

/// # Safety
/// len fits usize and all address arithmetic fits the allocations. Each pointer
/// addresses len aligned initialized f32 values; parameter/first/second are
/// writable. All four extents are pairwise disjoint and have no conflicting
/// accesses. Coefficients are prepared from valid AdamW configuration/count.
/// CUDA requires unit Y/Z grid and block dimensions. len=0 touches no pointer.
#[inline(always)]
pub unsafe fn map(args: &impl AdamWArgsView) {
    if args.len() == 0 {
        return;
    }
    // One exported kernel/ABI: uniform mode selection precedes traversal.
    if args.coefficients().nesterov != 0 {
        map_mode::<true>(args);
    } else {
        map_mode::<false>(args);
    }
}
#[inline(always)]
unsafe fn map_mode<const NESTEROV: bool>(args: &impl AdamWArgsView) {
    let coefficients = args.coefficients();
    let parameter = RawTensor::new(args.parameter(), Contiguous::new(args.len() as usize));
    parameter.generate(
        #[inline(always)]
        |index| {
            let values = crate::scalar::adamw_f32::<NESTEROV>(
                args.parameter().get(index),
                args.first().get(index),
                args.second().get(index),
                args.gradient().get(index),
                &coefficients,
            );
            args.first().set(index, values[1]);
            args.second().set(index, values[2]);
            values[0]
        },
    );
}
