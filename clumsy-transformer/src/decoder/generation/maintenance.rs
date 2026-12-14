//! Live scheduling owns requests; these records own movement through cancellation.
//! A selected service quantum protects both the complete restore and useful work.
use super::*;
use crate::decoder::{
    BackingStore,
    CacheMode,
    DownloadedSnapshot,
    HostBackupPolicy,
    RestoredSnapshot,
    SnapshotDownload,
    SnapshotRestore,
};
use std::{
    future::Future,
    pin::Pin,
    rc::{
        Rc,
        Weak,
    },
    task::{
        Context as TaskContext,
        Poll,
    },
};

#[derive(Default)]
struct HostLane {
    last_service: u64,
    attempted: Option<BackupAttempt>,
}
struct BackupAttempt {
    identity: Weak<()>,
    end: usize,
    deferred: Option<BackupCapacity>,
}
#[derive(Clone, Copy)]
struct BackupCapacity {
    limit: u64,
    occupied: u64,
    files: usize,
}
impl BackupCapacity {
    fn improves(self, previous: Self) -> bool {
        self.limit > previous.limit || self.occupied < previous.occupied || self.files > previous.files
    }
}
struct Focus {
    lane: usize,
    end: usize,
}
enum Completed {
    Backup(Box<DownloadedSnapshot>),
    Restore(Box<RestoredSnapshot>),
}
enum Work {
    Backup(SnapshotDownload),
    Restore(SnapshotRestore),
    Ready(Result<Completed>),
}
struct Job {
    lane: usize,
    identity: Rc<()>,
    end: usize,
    backup: bool,
    required: bool,
    park: bool,
    bytes: u64,
    work: Work,
}
impl Job {
    fn matches<M: TokenModel>(&self, decoder: &TokenDecoder<'_, M>) -> bool {
        let lane = &decoder.lanes[self.lane];
        Rc::ptr_eq(&self.identity, &lane.identity) && self.end == lane.tokens.len()
    }
    fn poll(&mut self, cx: &mut TaskContext<'_>) -> bool {
        let result = match &mut self.work {
            Work::Backup(job) => Pin::new(job).poll(cx).map(|value| {
                value
                    .and_then(|value| value.into_result())
                    .map(Box::new)
                    .map(Completed::Backup)
            }),
            Work::Restore(job) => Pin::new(job).poll(cx).map(|value| {
                value
                    .and_then(|value| value.into_result())
                    .map(Box::new)
                    .map(Completed::Restore)
            }),
            Work::Ready(_) => return true,
        };
        if let Poll::Ready(result) = result {
            self.work = Work::Ready(result);
            true
        } else {
            false
        }
    }
}
pub(super) struct Maintenance {
    lanes: Vec<HostLane>,
    jobs: Vec<Job>,
    focus: Option<Focus>,
    clock: u64,
    stopped: bool,
    pub(super) parked: u64,
    pub(super) backups: u64,
    pub(super) restores: u64,
    pub(super) promotions: u64,
    pub(super) failures: u64,
    pub(super) optional_bytes: u64,
    pub(super) stale_bytes: u64,
    pub(super) reused_backups: u64,
}
impl Maintenance {
    pub(super) fn new(lanes: usize) -> Self {
        Self {
            lanes: (0..lanes).map(|_| HostLane::default()).collect(),
            jobs: Vec::new(),
            focus: None,
            clock: 0,
            stopped: false,
            parked: 0,
            backups: 0,
            restores: 0,
            promotions: 0,
            failures: 0,
            optional_bytes: 0,
            stale_bytes: 0,
            reused_backups: 0,
        }
    }
    pub(super) fn release(&mut self, lane: usize) {
        // Submitted workers remain joined here even after their request is gone.
        self.lanes[lane] = HostLane::default();
        self.complete(lane);
    }
    pub(super) fn complete(&mut self, lane: usize) {
        if self.focus.as_ref().is_some_and(|focus| focus.lane == lane) {
            self.focus = None;
            for job in &mut self.jobs {
                if job.park {
                    job.park = false;
                    job.required = false;
                }
            }
        }
    }
    pub(super) fn resume(&mut self) {
        self.stopped = false;
    }
    pub(super) fn admit(&mut self, lane: usize) {
        // New arrivals join the current age, so a stream of short requests
        // cannot stay permanently older than an already waiting continuation.
        self.lanes[lane].last_service = self.clock;
    }
    pub(super) fn served(&mut self, lane: usize) {
        self.clock = self.clock.saturating_add(1);
        self.lanes[lane].last_service = self.clock;
    }
}
impl<M: TokenModel> ContinuousBatcher<'_, M> {
    pub fn backing_store(&self) -> BackingStore {
        self.decoder.backing_store()
    }
    pub fn set_backing_store(&mut self, store: BackingStore) -> Result<()> {
        ensure!(self.is_idle(), "backing owner must be attached before generation");
        self.decoder.set_backing_store(store)
    }
    pub fn host_resources(&self) -> Result<clumsy_nn::resource::Bundle> {
        self.decoder.cache.storage().host_resources(self.decoder.config)
    }
    pub fn transfer_retirement(&self) -> crate::decoder::TransferRetirement {
        self.decoder.cache.storage().transfer_retirement()
    }
    pub fn cancel_all(&mut self) {
        self.queue.clear();
        self.queued_tokens = 0;
        self.pending = None;
        self.admitted.clear();
        for lane in 0..self.lanes.len() {
            self.release_lane(lane);
        }
    }
    pub(super) fn host_mode(&self) -> bool {
        self.decoder.config.cache_mode != CacheMode::Resident && self.decoder.host.usage().capacity_bytes != 0
    }
    fn job(&self, lane: usize) -> Option<&Job> {
        self.maintenance
            .jobs
            .iter()
            .find(|job| job.lane == lane && job.matches(&self.decoder))
    }
    pub(super) fn backup_pending(&self, lane: usize) -> bool {
        self.job(lane).is_some_and(|job| job.backup)
    }
    pub(super) fn parking(&self, lane: usize) -> bool {
        self.job(lane).is_some_and(|job| job.park)
    }
    pub(super) fn restoring(&self, lane: usize) -> bool {
        self.job(lane).is_some_and(|job| !job.backup)
    }
    fn backed(&self, lane: usize) -> bool {
        let state = &self.decoder.lanes[lane];
        state
            .snapshot
            .as_ref()
            .is_some_and(|copy| copy.manifest().end() == state.tokens.len())
    }
    fn missing_backup_bytes(&self, lane: usize) -> Result<u64> {
        if self.backed(lane) {
            return Ok(0);
        }
        let state = &self.decoder.lanes[lane];
        self.decoder.cache.storage().missing_host_bytes(
            lane,
            state.tokens.len(),
            &self.decoder.host,
            &self.decoder.pool.versions(self.decoder.block_table(lane as u32)?),
            &state.identity,
        )
    }
    fn backup_capacity(&self) -> BackupCapacity {
        let usage = self.decoder.host.usage();
        BackupCapacity {
            limit: usage.capacity_bytes / 2,
            // Publication only moves bytes from reserved to retained; it
            // must not manufacture fresh capacity for another attempt.
            occupied: usage.retained_bytes.saturating_add(usage.reserved_bytes),
            files: self
                .decoder
                .host
                .disk_backend()
                .map_or(usize::MAX, |disk| disk.available_files()),
        }
    }
    fn optional_candidate(&self) -> Option<usize> {
        if !self.host_mode()
            || self.maintenance.stopped
            || self.decoder.config.host_backup_policy != HostBackupPolicy::Early
            || self.maintenance.jobs.iter().any(|job| job.backup && !job.required)
        {
            return None;
        }
        let capacity = self.backup_capacity();
        self.lanes
            .iter()
            .enumerate()
            .filter(|(lane, slot)| {
                let state = &self.decoder.lanes[*lane];
                matches!(slot, Slot::Retained(_))
                    && state.resident
                    && state.available()
                    && state.tokens.len() >= self.decoder.config.block_size as usize
                    && !self.backed(*lane)
                    && self.job(*lane).is_none()
                    && !self.maintenance.lanes[*lane].attempted.as_ref().is_some_and(|attempt| {
                        attempt.identity.ptr_eq(&Rc::downgrade(&state.identity))
                            && attempt.end == state.tokens.len()
                            && !attempt.deferred.is_some_and(|previous| capacity.improves(previous))
                    })
            })
            .min_by_key(|(lane, _)| self.maintenance.lanes[*lane].last_service)
            .map(|(lane, _)| lane)
    }
    pub fn has_maintenance(&self) -> bool {
        !self.maintenance.jobs.is_empty()
            || self.decoder.cache.storage().transfer_jobs() != 0
            || self.optional_candidate().is_some()
    }
    fn poll_jobs(&mut self, cx: &mut TaskContext<'_>) -> bool {
        let mut ready = false;
        for job in &mut self.maintenance.jobs {
            ready |= job.poll(cx);
        }
        ready
    }
    pub(super) async fn collect_jobs(&mut self) -> Result<bool> {
        std::future::poll_fn(|cx| Poll::Ready(self.poll_jobs(cx))).await;
        let mut progressed = false;
        while let Some(index) = self
            .maintenance
            .jobs
            .iter()
            .position(|job| matches!(job.work, Work::Ready(_)))
        {
            let job = self.maintenance.jobs.swap_remove(index);
            let valid = job.matches(&self.decoder);
            let Work::Ready(result) = job.work else { unreachable!() };
            progressed = true;
            if !valid {
                self.maintenance.stale_bytes += job.bytes;
                drop(result);
                self.decoder.host.clear_unused();
                continue;
            }
            let completed = match result {
                Ok(value) => value,
                Err(error) => {
                    self.maintenance.failures += 1;
                    if job.required {
                        return Err(error);
                    }
                    log::debug!("optional_host_backup_failed lane={} error={error:#}", job.lane);
                    continue;
                }
            };
            match completed {
                Completed::Backup(ready) => {
                    self.decoder.publish_download(*ready)?;
                    if job.park {
                        self.decoder.park_backed(job.lane as u32)?;
                        self.maintenance.parked += 1;
                    }
                }
                Completed::Restore(ready) => {
                    // The original parked snapshot remains in the lane until
                    // publication. Cancelling here leaves a complete retry source.
                    self.decoder.publish_restore(*ready).await?;
                }
            }
        }
        Ok(progressed)
    }
    pub(super) async fn wait_jobs(&mut self) -> Result<()> {
        if self.maintenance.jobs.is_empty() {
            self.decoder.cache.storage().quiesce_transfers().await;
        } else {
            std::future::poll_fn(|cx| {
                if self.poll_jobs(cx) {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
            .await;
            self.collect_jobs().await?;
        }
        Ok(())
    }
    /// Bounded idle progress. Dropping this future retains every submitted job
    /// in the owner, so a command receiver may safely win a selection against it.
    pub async fn maintenance(&mut self) -> Result<()> {
        if self.collect_jobs().await? {
            return Ok(());
        }
        self.start_optional().await?;
        if !self.maintenance.jobs.is_empty() || self.decoder.cache.storage().transfer_jobs() != 0 {
            self.wait_jobs().await?;
        }
        Ok(())
    }
    /// Stop speculative submissions and join all movement before retiring the
    /// numerical owner. This includes validation detached by a cancelled caller.
    pub async fn quiesce(&mut self) -> Result<()> {
        self.maintenance.stopped = true;
        let mut error = None;
        while !self.maintenance.jobs.is_empty() {
            if let Err(failure) = self.wait_jobs().await {
                error.get_or_insert(failure);
            }
        }
        self.decoder.cache.storage().quiesce_transfers().await;
        if let Some(error) = error { Err(error) } else { Ok(()) }
    }
    pub(super) async fn start_optional(&mut self) -> Result<()> {
        if self.decoder.cache.storage().transfer_jobs() >= 1 {
            return Ok(());
        }
        let Some(lane) = self.optional_candidate() else {
            return Ok(());
        };
        let state = &self.decoder.lanes[lane];
        // Mark before yielding. Only admission deferrals can retry: a
        // submitted job releasing its own resources must not resubmit itself.
        self.maintenance.lanes[lane].attempted = Some(BackupAttempt {
            identity: Rc::downgrade(&state.identity),
            end: state.tokens.len(),
            deferred: None,
        });
        let bytes = self.missing_backup_bytes(lane)?;
        let capacity = self.backup_capacity();
        // Optional copies may occupy at most half the budget. The other half
        // and the second job are available for demand and required writes.
        if capacity.occupied.saturating_add(bytes) > capacity.limit {
            self.maintenance.lanes[lane].attempted.as_mut().unwrap().deferred = Some(capacity);
            return Ok(());
        }
        if !self.start_backup(lane, false).await? {
            // Preflight may evict optional owners or release reservations on
            // failure. Observe the settled state, not our own rollback.
            let capacity = self.backup_capacity();
            self.maintenance.lanes[lane].attempted.as_mut().unwrap().deferred = Some(capacity);
        }
        Ok(())
    }
    fn revoke_optional_copies(&mut self) {
        for state in &mut self.decoder.lanes {
            if state.resident {
                state.snapshot = None;
                state.checkpoint = None;
            }
        }
        for lane in 0..self.lanes.len() {
            if !self.decoder.lanes[lane].resident && matches!(self.lanes[lane], Slot::Retained(_)) {
                self.evict_retained(lane);
            }
        }
        self.decoder.host.clear_unused();
    }
    async fn start_backup(&mut self, lane: usize, required: bool) -> Result<bool> {
        if required && self.decoder.host.is_disk() && !self.continuation_fits_host(0, None) {
            // A later optional producer can cover a small shared prefix with a
            // larger file. Do not turn that optional overhang into a required
            // source unless the outstanding continuation promises still fit.
            self.revoke_optional_copies();
            if !self.continuation_fits_host(0, None) {
                if !self.maintenance.jobs.is_empty() || self.decoder.cache.storage().transfer_jobs() != 0 {
                    return Ok(false);
                }
                return Err(CapacityError::BackingBudget {
                    required_bytes: self.continuation_backing_bytes(0, None).unwrap_or(u64::MAX),
                    capacity_bytes: self.decoder.host.usage().capacity_bytes,
                }
                .into());
            }
        }
        if self.backed(lane) {
            if required {
                self.decoder.park_backed(lane as u32)?;
                self.maintenance.parked += 1;
                self.maintenance.reused_backups += 1;
            }
            return Ok(true);
        }
        if let Some(job) = self
            .maintenance
            .jobs
            .iter_mut()
            .find(|job| job.lane == lane && job.matches(&self.decoder))
        {
            if required && job.backup && !job.required {
                job.required = true;
                self.maintenance.promotions += 1;
            }
            if required && job.backup {
                job.park = true;
            }
            return Ok(job.backup);
        }
        if self.decoder.cache.storage().transfer_jobs() >= 2 {
            return Ok(false);
        }
        let bytes = self.missing_backup_bytes(lane)?;
        let usage = self.decoder.host.usage();
        if required
            && usage
                .retained_bytes
                .saturating_add(usage.reserved_bytes)
                .saturating_add(bytes)
                > usage.capacity_bytes
        {
            self.revoke_optional_copies();
        }
        let identity = self.decoder.lanes[lane].identity.clone();
        let end = self.decoder.lanes[lane].tokens.len();
        let job = match self.decoder.begin_download(lane as u32).await {
            Ok(job) => job,
            Err(error) if error.is::<clumsy_nn::TransferCapacity>() => return Ok(false),
            Err(error) if !required && error.is::<CapacityError>() => return Ok(false),
            Err(error) => return Err(error),
        };
        self.maintenance.jobs.push(Job {
            lane,
            identity,
            end,
            backup: true,
            required,
            park: required,
            bytes,
            work: Work::Backup(job),
        });
        self.maintenance.backups += 1;
        if !required {
            self.maintenance.optional_bytes += bytes;
        }
        Ok(true)
    }
    pub(super) async fn join_backup(&mut self, lane: usize) -> Result<()> {
        // Explicit export promotes interest without parking the still-resident
        // context. The same ticket and complete store objects are reused.
        if let Some(job) = self
            .maintenance
            .jobs
            .iter_mut()
            .find(|job| job.lane == lane && job.matches(&self.decoder))
            && job.backup
            && !job.required
        {
            job.required = true;
            self.maintenance.promotions += 1;
        }
        while self.job(lane).is_some() {
            self.wait_jobs().await?;
        }
        Ok(())
    }
    pub(super) fn continuation_fits_host(&self, additional: u64, resume: Option<(usize, bool)>) -> bool {
        if !self.host_mode() {
            return false;
        }
        self.continuation_backing_bytes(additional, resume)
            .is_some_and(|bytes| bytes <= self.decoder.host.usage().capacity_bytes)
    }
    fn continuation_backing_bytes(&self, additional: u64, resume: Option<(usize, bool)>) -> Option<u64> {
        let external = self.decoder.protected_backing_bytes();
        let overhang = if self.decoder.host.is_disk() {
            let mut copies = Vec::new();
            for (lane, slot) in self.lanes.iter().enumerate() {
                let state = &self.decoder.lanes[lane];
                let selected = resume.filter(|&(selected, _)| selected == lane);
                if selected.is_some_and(|(_, rewind)| rewind) {
                    copies.extend(
                        state
                            .checkpoint
                            .as_ref()?
                            .snapshot
                            .history_objects
                            .iter()
                            .flatten()
                            .cloned(),
                    );
                    continue;
                }
                // Replacing a request promise does not release the selected
                // context's files. Count its inherited allocation overhang
                // before the retained slot becomes a running request.
                if selected.is_none() && slot.request().is_none() && !matches!(slot, Slot::Vacant) {
                    continue;
                }
                if state.resident {
                    let blocks = self.decoder.block_table(lane as u32).ok()?;
                    copies.extend(self.decoder.cache.storage().history_copies(
                        state.tokens.len(),
                        &self.decoder.host,
                        &self.decoder.pool.versions(blocks),
                    ));
                } else if let Some(snapshot) = &state.snapshot {
                    copies.extend(snapshot.history_objects.iter().flatten().cloned());
                }
            }
            BackingStore::file_overhang(copies)
        } else {
            0
        };
        additional
            .checked_add(external)
            .and_then(|bytes| bytes.checked_add(overhang))
            .and_then(|initial| {
                self.lanes
                    .iter()
                    .enumerate()
                    .filter(|(lane, _)| Some(*lane) != resume.map(|(selected, _)| selected))
                    .filter_map(|(_, slot)| slot.request())
                    .try_fold(initial, |sum, request| sum.checked_add(request.host_capacity_bytes))
            })
    }
    pub(super) fn service_reserve(&self, lane: usize, end: usize) -> usize {
        let position = self.decoder.lanes[lane].tokens.len();
        if end <= position {
            return 0;
        }
        self.decoder.history_blocks(end) - self.decoder.history_blocks(position) + self.decoder.tail_reserve(end)
    }
    pub(super) fn host_promises(&self) -> usize {
        self.maintenance.focus.as_ref().map_or(0, |focus| {
            self.service_reserve(focus.lane, focus.end)
                + if !self.decoder.lanes[focus.lane].resident && !self.restoring(focus.lane) {
                    self.decoder.history_blocks(self.decoder.lanes[focus.lane].tokens.len())
                } else {
                    0
                }
        })
    }
    fn quantum_end(&self, lane: usize) -> usize {
        let request = self.lanes[lane].request().unwrap();
        let position = self.decoder.lanes[lane].tokens.len();
        let remaining = if request.next.is_some() {
            request.remaining as usize
        } else {
            request.prompt.len() - request.consumed + request.remaining as usize - 1
        };
        let quantum = if request.consumed < request.prompt.len() {
            self.chunk_size.get()
        } else {
            (self.decoder.config.block_size as usize).min(32)
        };
        position
            .saturating_add(remaining.min(quantum))
            .min(self.decoder.config.max_seq_len as usize)
    }
    pub(super) async fn prepare_host_focus(&mut self) -> Result<()> {
        if !self.host_mode() {
            return Ok(());
        }
        if let Some(lane) = self
            .maintenance
            .focus
            .as_ref()
            .filter(|focus| {
                self.lanes[focus.lane].request().is_none() || self.decoder.lanes[focus.lane].tokens.len() >= focus.end
            })
            .map(|focus| focus.lane)
        {
            self.maintenance.complete(lane);
        }
        if self.maintenance.focus.is_none() {
            if let Some(lane) = self
                .lanes
                .iter()
                .enumerate()
                .filter(|(_, slot)| slot.request().is_some())
                .min_by_key(|(lane, slot)| (self.maintenance.lanes[*lane].last_service, slot.id().unwrap().0))
                .map(|(lane, _)| lane)
            {
                self.maintenance.focus = Some(Focus {
                    lane,
                    end: self.quantum_end(lane),
                });
            } else {
                return Ok(());
            }
        }
        let focus = self.maintenance.focus.as_ref().unwrap();
        let lane = focus.lane;
        if self.restoring(lane) || self.parking(lane) {
            return Ok(());
        }
        let restore = if self.decoder.lanes[lane].resident {
            0
        } else {
            self.decoder.history_blocks(self.decoder.lanes[lane].tokens.len())
        };
        let required = restore + self.service_reserve(lane, focus.end);
        let mut victims = (0..self.lanes.len())
            .filter(|&other| {
                other != lane && self.decoder.lanes[other].resident && !matches!(self.lanes[other], Slot::Vacant)
            })
            .collect::<Vec<_>>();
        victims.sort_by_key(|&other| {
            (
                !matches!(self.lanes[other], Slot::Retained(_)),
                !self.backed(other),
                self.maintenance.lanes[other].last_service,
            )
        });
        for victim in victims {
            if self.decoder.pool.available() >= required {
                break;
            }
            if !self.parking(victim) {
                match self.start_backup(victim, true).await {
                    Ok(_) => (),
                    Err(error) if matches!(self.lanes[victim], Slot::Retained(_)) && error.is::<CapacityError>() => {
                        self.evict_retained(victim)
                    }
                    Err(error) if error.is::<CapacityError>() && !self.maintenance.jobs.is_empty() => return Ok(()),
                    Err(error) => return Err(error),
                }
            }
        }
        if self.decoder.pool.available() < required || self.decoder.lanes[lane].resident {
            return Ok(());
        }
        if self.decoder.cache.storage().transfer_jobs() >= 2 {
            return Ok(());
        }
        let identity = self.decoder.lanes[lane].identity.clone();
        let end = self.decoder.lanes[lane].tokens.len();
        let job = self.decoder.begin_restore(lane as u32).await?;
        self.maintenance.jobs.push(Job {
            lane,
            identity,
            end,
            backup: false,
            required: true,
            park: false,
            bytes: 0,
            work: Work::Restore(job),
        });
        self.maintenance.restores += 1;
        Ok(())
    }
    pub(super) fn focus_lane(&self) -> Option<usize> {
        self.maintenance.focus.as_ref().map(|focus| focus.lane)
    }
    pub(super) fn focus_end(&self) -> Option<usize> {
        self.maintenance.focus.as_ref().map(|focus| focus.end)
    }
}
