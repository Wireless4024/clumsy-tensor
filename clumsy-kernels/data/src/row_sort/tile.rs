//! Native launch sizing and the tiled/heap choice shared with CPU dispatch.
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
use clumsy_compute::sort::row;
#[clumsy_compute::kernel(plan)]
fn plan<T: SortKey, U, const INDICES: bool>(args: &RowSortArgs<T, U>, context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    let reference = super::plan(args, &(), context)?;
    if args.rows == 0 || !row::tiled(args.cols) {
        return Ok(reference);
    }
    let capacity = (args.cols as usize).next_power_of_two();
    let slots = row::NETWORK_KEYS as usize;
    let (groups, workgroup_size, shared) = if capacity <= slots {
        let rows_per_group = slots / capacity;
        let mut groups = args.rows.div_ceil(rows_per_group as u64);
        // Short packed tiles need little work per batch. Reuse up to
        // twelve groups per CU to avoid the dispatch cliff seen near a full
        // wave of workgroups. Longer networks lose throughput to serial reuse;
        // entries with larger register footprints keep their full grid too.
        if T::COMPACT_TILES && rows_per_group >= 8 {
            groups = groups.min(12 * u64::from(gpu.compute_unit_count));
        }
        let shared = slots * (size_of::<T::Bits>() + if INDICES { 4 } else { 0 });
        (groups, row::NETWORK_WORKERS, shared)
    } else {
        // Counters, key exchange and index exchange alias across workgroup barriers.
        let workers = row::radix_workers::<T>(args.cols);
        let counters = (9 * workers + workers / 32) as usize * 4;
        let exchange = (capacity + capacity / 32) * size_of::<T::Bits>();
        (args.rows, workers, exchange.max(counters))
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
pub(super) fn argsort_plan<T: SortKey>(args: &RowSortArgs<T, u32>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan::<T, u32, true>(args, context)
}
#[clumsy_compute::kernel(plan)]
pub(super) fn keys_plan<T: SortKey>(args: &RowSortArgs<T, T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan::<T, T, false>(args, context)
}

#[inline(always)]
pub(super) unsafe fn argsort<T: SortKey>(args: &impl RowSortArgsView<T, u32>) {
    if row::tiled(args.cols()) {
        row::argsort(args.source(), args.output(), args.rows(), args.cols(), args.flags());
        return;
    }
    super::argsort(args);
}
#[inline(always)]
pub(super) unsafe fn keys<T: SortKey>(args: &impl RowSortArgsView<T, T>) {
    if row::tiled(args.cols()) {
        row::keys(args.source(), args.output(), args.rows(), args.cols(), args.flags());
        return;
    }
    super::keys(args);
}
