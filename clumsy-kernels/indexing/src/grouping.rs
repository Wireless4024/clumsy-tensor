//! Workgroup-local source grouping with deterministic consumption order.
use crate::arguments::IndexElement;
use clumsy_compute::{
    memory::{
        AtomicOp,
        Memory,
        Scope,
        WorkgroupScratch,
    },
    workgroup::{
        self,
        Workgroup,
    },
};
use core::sync::atomic::Ordering;

/// Heads cover one destination tile; additive groups also retain one successor
/// per source position. A single state lane represents shared vector indices.
pub(crate) struct Groups {
    pub state: WorkgroupScratch<u32>,
    pub start: u32,
    pub end: u32,
    pub tile: u32,
    pub source: u32,
    pub lanes: u32,
    pub last_axis: bool,
    pub additive: bool,
}
impl Groups {
    #[inline(always)]
    fn slot(&self, lane: u32, position: u32) -> usize {
        let lane = if self.lanes == 1 { 0 } else { lane };
        let position = position - self.start;
        (if self.last_axis {
            lane * self.tile + position
        } else {
            position * self.lanes + lane
        }) as usize
    }
    #[inline(always)]
    fn link(&self, lane: u32, key: u32) -> usize {
        let lane = if self.lanes == 1 { 0 } else { lane };
        (self.tile * self.lanes
            + if self.last_axis {
                lane * self.source + self.source - key
            } else {
                (self.source - key) * self.lanes + lane
            }) as usize
    }
    #[inline(always)]
    pub unsafe fn head(&self, lane: u32, position: u32) -> u32 {
        self.state.get(self.slot(lane, position))
    }
    #[inline(always)]
    pub unsafe fn successor(&self, lane: u32, key: u32) -> u32 {
        self.state.get(self.link(lane, key))
    }
    #[inline(always)]
    unsafe fn insert<I: IndexElement>(&self, id: I, source: u32, lane: u32) {
        if id.masked() || !id.valid(self.end as u64) || id.position() < self.start as usize {
            return;
        }
        let mut address = self.slot(lane, id.position() as u32);
        let mut key = if self.additive {
            self.source - source
        } else {
            source + 1
        };
        loop {
            let old =
                self.state
                    .offset_elements(address)
                    .atomic_rmw(AtomicOp::Max, key, Ordering::Relaxed, Scope::Workgroup);
            if !self.additive || old == 0 {
                break;
            }
            // Descending keys traverse source positions in ascending order.
            address = self.link(lane, old.max(key));
            key = old.min(key);
        }
    }
    /// Build into zeroed heads/successors. Every workgroup worker participates.
    /// Context returns (state lane, first source worker, index-row origin), or
    /// None for a lane outside the readable input domain. Vector indices use
    /// one state lane and all work items as their source workers.
    ///
    /// Extents fit I32 and the complete state allocation. The caller barriers
    /// before construction, before traversal and before reusing the storage.
    #[inline(always)]
    pub unsafe fn build<I: IndexElement, S: Copy, const WIDTH: usize>(
        &self,
        workers: &mut Workgroup<S, WIDTH>,
        indices: impl Memory<I>,
        index_step: usize,
        workgroup_size: u32,
        context: impl Fn(u32, &S) -> Option<(u32, u32, usize)>,
    ) {
        let scan_workers = workgroup_size / self.lanes;
        // A workgroup sharing one list has the most competing producers. Complete
        // four-load batches so new insertions can traverse only current-batch
        // nodes before linking the older suffix. Independent rows need no
        // synchronization between their source reads.
        let batch_size = if self.additive && self.lanes == 1 {
            4 * scan_workers
        } else {
            self.source
        };
        let mut batch = 0;
        while batch < self.source {
            let end = (batch + batch_size).min(self.source);
            workers.phase_linear(
                #[inline(always)]
                |local_id, worker| {
                    if let Some((lane, first, origin)) = context(local_id, worker) {
                        let position = |j: u32| if self.additive { self.source - 1 - j } else { j };
                        let load = |j: u32| indices.get(origin + position(j) as usize * index_step);
                        let insert = |id, j| self.insert(id, position(j), lane);
                        let mut source = batch + first;
                        while source + 3 * scan_workers < end {
                            let a = load(source);
                            let b = load(source + scan_workers);
                            let c = load(source + 2 * scan_workers);
                            let d = load(source + 3 * scan_workers);
                            insert(a, source);
                            insert(b, source + scan_workers);
                            insert(c, source + 2 * scan_workers);
                            insert(d, source + 3 * scan_workers);
                            source += 4 * scan_workers;
                        }
                        while source < end {
                            insert(load(source), source);
                            source += scan_workers;
                        }
                    }
                },
            );
            batch = end;
            if batch < self.source {
                // Producers exchange only shared heads and successors.
                workgroup::shared_barrier();
            }
        }
    }
}
