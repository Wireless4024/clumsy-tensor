//! The device clock read back to the host: one launch stores what
//! `clumsy_compute::execution::clock` reads, so the rate it assumes on a
//! processor can be held against the host's clock.
use clumsy_compute::execution;
use clumsy_compute::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::memory::{
    Global,
    Memory,
    ReadWrite,
};

/// The word one launch stores the clock into.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct ClockArgs {
    pub out: Global<u64, ReadWrite>,
}

pub fn clock_plan(_: &ClockArgs, _: &(), _: &LaunchContext<'_>) -> PlanResult {
    let config = LaunchConfig {
        workgroup_count: [1, 1, 1],
        workgroup_size: [1, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    Ok(LaunchDecision::Run(LaunchPlan { config, work_items: 1 }))
}

#[clumsy_compute::kernel(launch = clock_plan)]
/// # Safety
/// `out` addresses a writable word.
pub unsafe fn clumsy_clock(args: ClockArgs) {
    if execution::global_id_x() == 0 {
        args.out().store(execution::clock());
    }
}
