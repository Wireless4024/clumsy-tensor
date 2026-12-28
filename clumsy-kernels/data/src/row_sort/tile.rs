//! Launch sizing and the tiled/heap choice for floating-point rows.
#[cfg(clumsy_host)]
use super::RowSortArgs;
use super::{
    RowSortArgsView,
    SortKey,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::sort::row::{
    self,
    Float,
    tiled,
};
#[clumsy_compute::kernel(plan)]
fn plan<T: Float, U, const INDICES: bool>(args: &RowSortArgs<T, U>, context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    let reference = super::plan(args, &(), context)?;
    if args.rows == 0 || !tiled(args.cols) {
        return Ok(reference);
    }
    let capacity = (args.cols as usize).next_power_of_two();
    let slots = row::NETWORK_KEYS as usize;
    let (groups, workgroup_size, shared) = if capacity <= slots {
        let groups = args.rows.div_ceil((slots / capacity) as u64);
        let shared = slots * (size_of::<T>() + if INDICES { 4 } else { 0 });
        (groups, row::NETWORK_WORKERS, shared)
    } else {
        // Counters, key exchange and index exchange alias across workgroup barriers.
        let shared = ((capacity + capacity / 32) * size_of::<T>()).max((9 * 128 + 4) * 4);
        (args.rows, 128, shared)
    };
    let config = LaunchConfig {
        workgroup_count: [groups.min(u64::from(gpu.max_grid(0, workgroup_size))) as u32, 1, 1],
        workgroup_size: [workgroup_size, 1, 1],
        dynamic_shared_bytes: shared,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: args.rows,
    }))
}
#[clumsy_compute::kernel(plan)]
pub(super) fn argsort_plan<T: Float>(args: &RowSortArgs<T, u32>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan::<T, u32, true>(args, context)
}
#[clumsy_compute::kernel(plan)]
pub(super) fn keys_plan<T: Float>(args: &RowSortArgs<T, T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan::<T, T, false>(args, context)
}

#[inline(always)]
pub(super) unsafe fn argsort<T: Float + SortKey>(args: &impl RowSortArgsView<T, u32>) {
    if tiled(args.cols()) {
        row::argsort(args.source(), args.output(), args.rows(), args.cols(), args.flags());
        return;
    }
    super::argsort(args);
}
#[inline(always)]
pub(super) unsafe fn keys<T: Float + SortKey>(args: &impl RowSortArgsView<T, T>) {
    if tiled(args.cols()) {
        row::keys(args.source(), args.output(), args.rows(), args.cols(), args.flags());
        return;
    }
    super::keys(args);
}
