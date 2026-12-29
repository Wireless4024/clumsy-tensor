//! Optional native registration and physical payload-I/O observations.
use crate::buf::BufferAllocation;
use std::{
    io,
    rc::Rc,
    sync::{
        Arc,
        Mutex,
    },
};

/// Whether an exact request may select ordinary I/O before payload submission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FixedIo {
    Prefer,
    Require,
}

/// Why a preferred request selected an ordinary route before payload submission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FixedFallback {
    RegistrationUnavailable,
    DifferentRuntime,
    OutsideRegisteredAllocation,
    OrdinaryBackend,
}

/// Actual payload operations on one route. Native counts begin when the SQE is
/// published; worker counts begin when its syscall starts. Control I/O is excluded.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RouteStats {
    pub reads: u64,
    pub writes: u64,
    pub completions: u64,
    pub completed_bytes: u64,
    pub errors: u64,
}
impl RouteStats {
    fn merge(&mut self, other: Self) {
        self.reads = self.reads.saturating_add(other.reads);
        self.writes = self.writes.saturating_add(other.writes);
        self.completions = self.completions.saturating_add(other.completions);
        self.completed_bytes = self.completed_bytes.saturating_add(other.completed_bytes);
        self.errors = self.errors.saturating_add(other.errors);
    }
    fn since(self, previous: Self) -> Self {
        Self {
            reads: self.reads.saturating_sub(previous.reads),
            writes: self.writes.saturating_sub(previous.writes),
            completions: self.completions.saturating_sub(previous.completions),
            completed_bytes: self.completed_bytes.saturating_sub(previous.completed_bytes),
            errors: self.errors.saturating_sub(previous.errors),
        }
    }
}

/// Physical work, independent of logical caller-wait tracing. Completion bytes
/// may include an abandoned operation. Copies count actual staging preparation
/// for writes and actual delivery into the caller's destination for reads.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct IoStats {
    /// Native io_uring DMA-BUF reads, distinct from registered host pages.
    pub dma_buf: RouteStats,
    pub fixed: RouteStats,
    pub ordinary: RouteStats,
    pub worker: RouteStats,
    pub standard: RouteStats,
    pub staging_copy_bytes: u64,
    pub region_splits: u64,
    /// Pre-submission selection decisions, including a later abandoned attempt.
    pub fallback_selections: u64,
    pub last_fallback: Option<FixedFallback>,
}
impl IoStats {
    /// Aggregate physical work across disjoint transfer chunks.
    pub fn merge(&mut self, other: Self) {
        self.dma_buf.merge(other.dma_buf);
        self.fixed.merge(other.fixed);
        self.ordinary.merge(other.ordinary);
        self.worker.merge(other.worker);
        self.standard.merge(other.standard);
        self.staging_copy_bytes = self.staging_copy_bytes.saturating_add(other.staging_copy_bytes);
        self.region_splits = self.region_splits.saturating_add(other.region_splits);
        self.fallback_selections = self.fallback_selections.saturating_add(other.fallback_selections);
        self.last_fallback = other.last_fallback.or(self.last_fallback);
    }
    /// Physical work since a previous observation of the same registration.
    /// A quiet registration must not overwrite another route's newer fallback.
    pub fn since(self, previous: Self) -> Self {
        let fallback_selections = self.fallback_selections.saturating_sub(previous.fallback_selections);
        Self {
            dma_buf: self.dma_buf.since(previous.dma_buf),
            fixed: self.fixed.since(previous.fixed),
            ordinary: self.ordinary.since(previous.ordinary),
            worker: self.worker.since(previous.worker),
            standard: self.standard.since(previous.standard),
            staging_copy_bytes: self.staging_copy_bytes.saturating_sub(previous.staging_copy_bytes),
            region_splits: self.region_splits.saturating_sub(previous.region_splits),
            fallback_selections,
            last_fallback: self.last_fallback.filter(|_| fallback_selections != 0),
        }
    }
    pub fn submitted(&self) -> bool {
        [self.dma_buf, self.fixed, self.ordinary, self.worker, self.standard]
            .iter()
            .any(|s| s.reads != 0 || s.writes != 0)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Route {
    #[cfg(target_os = "linux")]
    DmaBuf,
    #[cfg(target_os = "linux")]
    Fixed,
    #[cfg(target_os = "linux")]
    Ordinary,
    Worker,
    Standard,
}
#[derive(Clone)]
enum Counts<'a> {
    Borrowed(&'a Mutex<IoStats>),
    Owned(Arc<Mutex<IoStats>>),
}
#[derive(Clone)]
pub(crate) struct Observation<'a> {
    local: Counts<'a>,
    aggregate: Option<Arc<Mutex<IoStats>>>,
}
impl Default for Observation<'static> {
    fn default() -> Self {
        Self::new(None, None)
    }
}
impl<'a> Observation<'a> {
    pub(super) fn new(registration: Option<&RegisteredBuffers>, synchronous: Option<&'a Mutex<IoStats>>) -> Self {
        Self {
            local: synchronous.map_or_else(|| Counts::Owned(Arc::default()), Counts::Borrowed),
            aggregate: registration.map(|r| r.0.io.clone()),
        }
    }
    pub(super) fn into_owned(self) -> Observation<'static> {
        // File's immutable backend chooses this representation before dispatch.
        // Only Std borrows caller-local counters; native/worker jobs must own them.
        let Counts::Owned(local) = self.local else {
            unreachable!("asynchronous observation must own its counters")
        };
        Observation {
            local: Counts::Owned(local),
            aggregate: self.aggregate,
        }
    }
    fn local(&self) -> &Mutex<IoStats> {
        match &self.local {
            Counts::Borrowed(local) => local,
            Counts::Owned(local) => local,
        }
    }
    fn update(&self, update: impl Fn(&mut IoStats)) {
        update(&mut self.local().lock().expect("I/O observation"));
        if let Some(aggregate) = &self.aggregate {
            update(&mut aggregate.lock().expect("I/O observation"));
        }
    }
    fn route(stats: &mut IoStats, route: Route) -> &mut RouteStats {
        match route {
            #[cfg(target_os = "linux")]
            Route::DmaBuf => &mut stats.dma_buf,
            #[cfg(target_os = "linux")]
            Route::Fixed => &mut stats.fixed,
            #[cfg(target_os = "linux")]
            Route::Ordinary => &mut stats.ordinary,
            Route::Worker => &mut stats.worker,
            Route::Standard => &mut stats.standard,
        }
    }
    pub(crate) fn submitted(&self, route: Route, write: bool) {
        self.update(|stats| {
            let route = Self::route(stats, route);
            if write {
                route.writes = route.writes.saturating_add(1);
            } else {
                route.reads = route.reads.saturating_add(1);
            }
        });
    }
    pub(crate) fn completed(&self, route: Route, result: &io::Result<usize>) {
        self.update(|stats| {
            let route = Self::route(stats, route);
            route.completions = route.completions.saturating_add(1);
            match result {
                Ok(n) => route.completed_bytes = route.completed_bytes.saturating_add(*n as u64),
                Err(_) => route.errors = route.errors.saturating_add(1),
            }
        });
    }
    pub(crate) fn copied(&self, bytes: usize) {
        self.update(|stats| stats.staging_copy_bytes = stats.staging_copy_bytes.saturating_add(bytes as u64));
    }
    fn fallback(&self, reason: FixedFallback) {
        self.update(|stats| {
            stats.fallback_selections = stats.fallback_selections.saturating_add(1);
            stats.last_fallback = Some(reason);
        });
    }
    #[cfg(target_os = "linux")]
    pub(crate) fn split(&self) {
        self.update(|stats| stats.region_splits = stats.region_splits.saturating_add(1));
    }
    pub(crate) fn stats(&self) -> IoStats {
        *self.local().lock().expect("I/O observation")
    }
}

/// Registration-table observations for the owning ring. Bytes count registered
/// host regions and permitted DMA-BUF views, not additional allocations or
/// unowned parts of an exported slab.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RegistrationStats {
    pub attempts: u64,
    pub registrations: u64,
    pub failures: u64,
    pub active_regions: usize,
    pub active_bytes: usize,
    pub peak_regions: usize,
    pub peak_bytes: usize,
    pub release_failures: u64,
    pub last_error: Option<String>,
}

#[derive(Clone)]
struct Failure {
    kind: io::ErrorKind,
    message: String,
}
impl Failure {
    fn error(&self) -> io::Error {
        io::Error::new(self.kind, self.message.clone())
    }
}
struct Registration {
    #[cfg(target_os = "linux")]
    native: Option<crate::uring::registered::Registration>,
    failure: Option<Failure>,
    io: Arc<Mutex<IoStats>>,
}

/// Reusable registration of stable pool mappings on the current runtime.
///
/// Creation records unavailable capability or registration errors without
/// disabling ordinary I/O. Inspect [`Self::unavailable_reason`], then attach this
/// owner to an exact request with [`FixedIo::Prefer`] or [`FixedIo::Require`].
/// Require is checked again for each payload operation, including runtime and
/// range identity. Empty requests remain no-ops under either policy.
///
/// Linux uses a bounded 1024-entry sparse table shared by registration owners.
/// Original mappings are deduplicated and split into regions of at most 1 GiB;
/// subregions do not cause registration. The owner grants no byte access. Each
/// operation also retains its exclusive buffer through its target completion.
#[derive(Clone)]
pub struct RegisteredBuffers(Rc<Registration>);
impl RegisteredBuffers {
    pub fn new(allocations: impl IntoIterator<Item = BufferAllocation>) -> Self {
        #[cfg(target_os = "linux")]
        let result = crate::driver::uring()
            .ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "current runtime has no io_uring backend"))
            .and_then(|driver| crate::uring::registered::Registration::new(&driver, allocations));
        #[cfg(not(target_os = "linux"))]
        let result: io::Result<()> = {
            let _ = allocations;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "fixed file I/O requires Linux io_uring",
            ))
        };
        let failure = result.as_ref().err().map(|error| Failure {
            kind: error.kind(),
            message: error.to_string(),
        });
        Self(Rc::new(Registration {
            #[cfg(target_os = "linux")]
            native: result.ok(),
            failure,
            io: Arc::default(),
        }))
    }
    /// Setup failure, including the kernel's registration/memlock error.
    pub fn unavailable_reason(&self) -> Option<&str> {
        self.0.failure.as_ref().map(|e| e.message.as_str())
    }
    pub fn regions(&self) -> usize {
        #[cfg(target_os = "linux")]
        if let Some(native) = &self.0.native {
            return native.regions();
        }
        0
    }
    pub fn registered_bytes(&self) -> usize {
        #[cfg(target_os = "linux")]
        if let Some(native) = &self.0.native {
            return native.bytes();
        }
        0
    }
    /// Aggregate physical payload work for requests attached to this owner.
    pub fn io_stats(&self) -> IoStats {
        *self.0.io.lock().expect("I/O observation")
    }
    /// Current ring-wide accounting; None if no registration or the ring ended.
    pub fn registration_stats(&self) -> Option<RegistrationStats> {
        #[cfg(target_os = "linux")]
        if let Some(native) = &self.0.native {
            return native.stats();
        }
        None
    }
    fn unavailable(&self) -> io::Error {
        self.0.failure.as_ref().map_or_else(
            || {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    "fixed I/O is unavailable on this file/runtime",
                )
            },
            Failure::error,
        )
    }
}

#[derive(Clone)]
pub(super) struct FixedRequest {
    pub buffers: RegisteredBuffers,
    pub policy: FixedIo,
}
impl FixedRequest {
    pub(super) fn unavailable(&self, observation: Option<&Observation<'_>>) -> io::Result<()> {
        match self.policy {
            FixedIo::Prefer => {
                if let Some(observation) = observation {
                    observation.fallback(FixedFallback::OrdinaryBackend);
                }
                Ok(())
            }
            FixedIo::Require => Err(self.buffers.unavailable()),
        }
    }
    #[cfg(target_os = "linux")]
    pub(super) fn select(
        &self,
        driver: &Rc<std::cell::RefCell<crate::uring::Uring>>,
        address: usize,
        length: usize,
        observation: Option<&Observation<'_>>,
    ) -> io::Result<Option<crate::uring::registered::Region>> {
        let selected = self
            .buffers
            .0
            .native
            .as_ref()
            .ok_or_else(|| self.buffers.unavailable())
            .and_then(|native| native.select(driver, address, length));
        match (selected, self.policy) {
            (Ok(region), _) => Ok(Some(region)),
            (Err(error), FixedIo::Prefer) => {
                let reason = if self.buffers.0.native.is_none() {
                    FixedFallback::RegistrationUnavailable
                } else if error.kind() == io::ErrorKind::Unsupported {
                    FixedFallback::DifferentRuntime
                } else {
                    FixedFallback::OutsideRegisteredAllocation
                };
                if let Some(observation) = observation {
                    observation.fallback(reason);
                }
                Ok(None)
            }
            (Err(error), FixedIo::Require) => Err(error),
        }
    }
}
