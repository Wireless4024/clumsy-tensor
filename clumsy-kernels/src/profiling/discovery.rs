//! Discovery work on the current thread, separate from native launch timing.
use core::cell::Cell;

/// Cumulative discovery attempts, including cached name and family lookups.
/// Compare snapshots around a retained invocation to distinguish preparation
/// from submission. Counts are local to this thread and enabled by `fastrace`;
/// ordinary builds contain no counter storage or increments.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DiscoveryCounters {
    pub catalogue_visits: u64,
    pub module_lookups: u64,
    pub backend_lookups: u64,
    pub artifact_lookups: u64,
    pub entry_resolutions: u64,
    pub resource_downcasts: u64,
    pub tuning_module_lookups: u64,
    pub tuning_family_lookups: u64,
    pub tuning_keys: u64,
    pub tuning_candidates: u64,
    pub tuning_fingerprints: u64,
    pub tuning_disk_setups: u64,
    pub tuning_disk_reads: u64,
    pub tuning_disk_writes: u64,
    pub tuning_timers: u64,
    pub tuning_measurements: u64,
}

std::thread_local! {
    static DISCOVERY: Cell<DiscoveryCounters> = Cell::default();
}

/// Snapshot discovery on this thread without resetting other consumers' counts.
pub fn discovery_counters() -> DiscoveryCounters {
    DISCOVERY.with(Cell::get)
}

pub(super) fn update(change: impl FnOnce(&mut DiscoveryCounters)) {
    DISCOVERY.with(|counts| {
        let mut value = counts.get();
        change(&mut value);
        counts.set(value);
    });
}
