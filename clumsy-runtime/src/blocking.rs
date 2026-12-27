use crate::{
    Domain,
    driver::Driver,
    pages::PagePolicy,
    topology::{
        CpuSet,
        Topology,
    },
};
use std::{
    future::Future,
    io,
    rc::Rc,
    sync::Arc,
    time::Duration,
};

/// The runtime's I/O backend.
///
/// On Linux, supported owned socket operations use io_uring. Borrowed socket
/// polls and fallback socket operations use nonblocking readiness. Poll uses
/// bounded workers with Send staging buffers for files; local buffer owners stay here.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Backend {
    /// Try io_uring on Linux, recording a reason if initialization falls back.
    /// On `wasm32`, select the local browser scheduler instead of OS polling.
    #[default]
    Auto,
    /// Require native Linux io_uring and fail construction if unavailable.
    IoUring,
    /// Force readiness plus asynchronous file I/O through staging workers.
    Poll,
    /// Local tasks, woken by the executor awaiting [`crate::nested`].
    #[cfg(target_arch = "wasm32")]
    Browser,
}

/// A local cooperative runtime with synchronous and awaitable entrypoints.
///
/// Futures, application buffers and their destructors remain on this thread.
/// Worker jobs contain only Send staging, descriptor handles and results; wake
/// notifications are thread-safe. The runtime drains accepted
/// owned I/O and registered native teardown when a block_on call returns or
/// unwinds. Shutdown can wait for uninterruptible disk or device work; task
/// cancellation is not rollback.
///
/// A runtime given CPUs is a [`Domain`]: see [`RuntimeBuilder::cpus`].
/// Dropping it ends the domain.
pub struct Runtime {
    driver: Rc<Driver>,
    budget: usize,
    gpu_poll_gap: Duration,
    event_loop_cpu: Option<usize>,
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // The runtime is the domain, whatever still holds the driver.
        if let Some(domain) = &self.driver.domain {
            domain.close();
        }
    }
}

/// Make sure ambient Rayon exists before the calling thread is narrowed.
///
/// Rayon builds its global pool from the first thread to touch it, and the
/// workers inherit that thread's mask. The event loop's thread and the helper
/// threads this crate pins call this first, so none of them becomes that
/// thread once it is held to a domain's CPUs or to one. The pool takes the
/// mask the caller has now: the event loop's own, and for a helper the one
/// it inherited from the thread that started it, narrow if that thread is.
/// A domain's pool workers need no such step, because a Rayon worker's calls
/// go to its own pool. An error means the pool exists already.
pub(crate) fn keep_ambient_rayon_wide() {
    let _ = rayon::ThreadPoolBuilder::new().build_global();
}

/// Holds the calling thread on one CPU and gives its mask back on drop.
struct Pinned {
    restore: CpuSet,
}

impl Pinned {
    fn enter(cpu: usize) -> io::Result<Self> {
        keep_ambient_rayon_wide();
        let restore = CpuSet::of_current_thread()?;
        CpuSet::from_iter([cpu]).pin_current_thread()?;
        Ok(Self { restore })
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        if let Err(error) = self.restore.pin_current_thread() {
            eprintln!(
                "clumsy-runtime: cannot give the event loop's thread its CPUs {} back: {error}",
                self.restore
            );
        }
    }
}

impl Runtime {
    /// Use the default builder, reading `CLUMSY_GPU_POLL_GAP_NS` as unsigned
    /// nanoseconds (unset or zero: immediate cooperative repolling).
    pub fn new() -> io::Result<Self> {
        let mut builder = Self::builder();
        if let Some(value) = std::env::var_os("CLUMSY_GPU_POLL_GAP_NS") {
            let ns = value.to_str().and_then(|s| s.parse::<u64>().ok()).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "CLUMSY_GPU_POLL_GAP_NS must be unsigned nanoseconds",
                )
            })?;
            builder = builder.gpu_poll_gap(Duration::from_nanos(ns));
        }
        builder.build()
    }
    /// Configure explicitly without consulting `CLUMSY_GPU_POLL_GAP_NS`.
    pub fn builder() -> RuntimeBuilder {
        RuntimeBuilder::default()
    }
    pub fn backend(&self) -> Backend {
        self.driver.backend
    }
    pub fn fallback_reason(&self) -> Option<&str> {
        self.driver.fallback_reason.as_deref()
    }

    /// The runtime's CPUs and pool, when [`RuntimeBuilder::cpus`] or
    /// [`RuntimeBuilder::adopt_pool`] made it a domain. Clone the handle to
    /// bind submissions from other threads to this pool.
    pub fn domain(&self) -> Option<&Domain> {
        self.driver.domain.as_ref()
    }

    /// Cooperatively enter this runtime from another executor without occupying
    /// its thread while waiting for I/O. See [`crate::nested`] for the local-task,
    /// cancellation and shutdown contract. The exclusive borrow prevents two
    /// sessions from driving this runtime at once; it may be reused afterward.
    pub fn nested<'a, F: Future + 'a>(&'a mut self, future: F) -> impl Future<Output = F::Output> + 'a {
        crate::embedded::Nested::new(self.driver.clone(), self.budget, self.gpu_poll_gap, future)
    }

    /// Run local work, cancel remaining tasks, and drain owned kernel operations.
    ///
    /// A Runtime may be reused. Nested different runtimes restore the enclosing
    /// context, but a readiness source must be used on the runtime that owns it.
    /// This call occupies its thread. Use [`Self::nested`] inside an async executor.
    /// On `wasm32`, this panics if the scheduler would need to wait for an
    /// external event: the browser cannot deliver it until control returns.
    pub fn block_on<F: Future>(&mut self, future: F) -> F::Output {
        let _pinned = self
            .event_loop_cpu
            .map(|cpu| Pinned::enter(cpu).expect("pin the Clumsy event loop"));
        self.driver.enter(|| {
            self.driver
                .resume(crate::driver::Entry::Standalone)
                .expect("resume Clumsy I/O");
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                crate::task::drive(&self.driver, self.budget, self.gpu_poll_gap, future)
            }));
            let drain = self.driver.shutdown();
            match result {
                Ok(output) => {
                    drain.expect("drain Clumsy owned I/O");
                    output
                }
                Err(payload) => {
                    // The driver retains unresolved kernel-accessed resources
                    // on a drain failure; do not replace the original panic.
                    if let Err(error) = drain {
                        eprintln!("Clumsy I/O shutdown failed during unwind: {error}");
                    }
                    std::panic::resume_unwind(payload)
                }
            }
        })
    }
}

/// Configure bounded cooperative scheduling and initial backend selection.
#[derive(Clone, Debug)]
pub struct RuntimeBuilder {
    backend: Backend,
    entries: u32,
    budget: usize,
    gpu_poll_gap: Duration,
    blocking_workers: usize,
    blocking_capacity: usize,
    cpus: Option<CpuSet>,
    pool_workers: Option<usize>,
    adopted: Option<Arc<rayon::ThreadPool>>,
    pool_deadline: Duration,
    event_loop_cpu: Option<usize>,
    memory_policy: PagePolicy,
}
impl Default for RuntimeBuilder {
    fn default() -> Self {
        Self {
            backend: Backend::Auto,
            entries: 256,
            budget: 64,
            gpu_poll_gap: Duration::ZERO,
            blocking_workers: 2,
            blocking_capacity: 8,
            cpus: None,
            pool_workers: None,
            adopted: None,
            pool_deadline: Duration::from_secs(60),
            event_loop_cpu: None,
            memory_policy: PagePolicy::FirstTouch,
        }
    }
}
impl RuntimeBuilder {
    pub fn backend(mut self, backend: Backend) -> Self {
        self.backend = backend;
        self
    }
    /// Maximum number of ready task polls before servicing I/O and timers.
    pub fn task_budget(mut self, budget: usize) -> Self {
        self.budget = budget;
        self
    }
    /// Minimum time between shared passes over pending native GPU completions.
    /// Zero (default) keeps immediate cooperative repolling. A nonzero gap
    /// defers driver queries, not ready host work, and never requests an OS sleep.
    pub fn gpu_poll_gap(mut self, gap: Duration) -> Self {
        self.gpu_poll_gap = gap;
        self
    }
    /// Requested io_uring submission queue capacity.
    pub fn io_entries(mut self, entries: u32) -> Self {
        self.entries = entries;
        self
    }
    /// Maximum helper threads for file operations; created lazily on first use.
    pub fn blocking_workers(mut self, workers: usize) -> Self {
        self.blocking_workers = workers;
        self
    }
    /// Maximum admitted worker jobs, including their owned staging allocations.
    pub fn blocking_capacity(mut self, capacity: usize) -> Self {
        self.blocking_capacity = capacity;
        self
    }
    /// Make the runtime a [`Domain`] over `cpus`, with a Rayon pool it
    /// builds: one worker per core, each pinned to the domain's CPUs of that
    /// core and checked there, less the workers that would not fit beside
    /// the event loop and the file workers in the domain's
    /// [`ThreadBudget`](crate::ThreadBudget), and never none.
    ///
    /// `cpus` must be among the CPUs the process may use, and no two open
    /// domains may share a core. Work submitted on the runtime's thread then
    /// runs in this pool, as [`PoolSelector::Inherit`] describes, and the
    /// file workers and the events waiter stay on `cpus` too.
    ///
    /// The runtime waits for the pool it built when it is dropped: until the
    /// work spawned into it has finished and the workers have returned. A
    /// pool still working when [`Self::pool_shutdown_deadline`] passes ends
    /// the process, because its workers can touch memory the runtime's owner
    /// is about to free.
    ///
    /// Without this or [`Self::adopt_pool`] the runtime builds no pool and
    /// its submissions end in ambient Rayon. Linux only.
    ///
    /// [`PoolSelector::Inherit`]: crate::PoolSelector::Inherit
    pub fn cpus(mut self, cpus: CpuSet) -> Self {
        self.cpus = Some(cpus);
        self
    }
    /// How many workers the pool built for [`Self::cpus`] has, in place of
    /// one per core. More than the domain can run at once is refused: its
    /// CPUs, or the control group's quota when that allows fewer.
    pub fn pool_workers(mut self, workers: usize) -> Self {
        self.pool_workers = Some(workers);
        self
    }
    /// Make the runtime a [`Domain`] with a pool the caller built. Every
    /// worker's mask is read and must lie inside [`Self::cpus`]; without
    /// `cpus` the domain is the CPUs the workers may run on. The pool stays
    /// the caller's, worker count included: the runtime does not wait for
    /// it, and the domain's budget records the count without refusing it.
    ///
    /// Where the system has no thread masks to read, a worker is taken to
    /// run on any CPU the process has, so `cpus` narrower than that are
    /// refused.
    pub fn adopt_pool(mut self, pool: Arc<rayon::ThreadPool>) -> Self {
        self.adopted = Some(pool);
        self
    }
    /// How long a dropped runtime waits for the pool it built; 60 seconds
    /// unless set. Less than one second is taken as one second: workers with
    /// nothing to do still have to wake up and return.
    pub fn pool_shutdown_deadline(mut self, deadline: Duration) -> Self {
        self.pool_deadline = deadline;
        self
    }
    /// Hold the thread on `cpu` while it is inside [`Runtime::block_on`], and
    /// give it its mask back afterwards. `cpu` must be one of the domain's
    /// CPUs, or of the process's when the runtime is no domain.
    ///
    /// The pool built for [`Self::cpus`] gives the core of `cpu` a worker
    /// last, so a pool of fewer workers than cores leaves that core to the
    /// event loop. The default is such a pool on cores of one thread, and
    /// wherever else the budget leaves fewer workers than cores. With a
    /// worker for every core, that core's worker may run on `cpu` too.
    ///
    /// The first pinned `block_on` builds Rayon's global pool if nothing has,
    /// so that its workers take the thread's own mask and not the one CPU.
    /// A [`Runtime::nested`] session leaves its host's thread alone. Linux only.
    pub fn event_loop_cpu(mut self, cpu: usize) -> Self {
        self.event_loop_cpu = Some(cpu);
        self
    }
    /// Where the domain asks the kernel to put the pages of its blocks:
    /// first touch unless set. [`PagePolicy::Prefer`] and
    /// [`PagePolicy::Bind`] name the memory nodes local to the domain's CPUs,
    /// so they need [`Self::cpus`] or [`Self::adopt_pool`], a system that
    /// says which nodes those are, and every one of them among the nodes the
    /// process may allocate from. Linux only.
    ///
    /// The policy is what an allocator reads from [`Domain::memory_policy`]
    /// for work [selected](crate::PoolSelector::domain) to run in the
    /// domain; this crate places no block by itself.
    pub fn memory_policy(mut self, policy: PagePolicy) -> Self {
        self.memory_policy = policy;
        self
    }
    pub fn build(self) -> io::Result<Runtime> {
        #[cfg(target_arch = "wasm32")]
        if !matches!(self.backend, Backend::Auto | Backend::Browser)
            || !self.gpu_poll_gap.is_zero()
            || self.cpus.is_some()
            || self.adopted.is_some()
            || self.event_loop_cpu.is_some()
        {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the browser runtime supports local tasks without OS polling, affinity or native pools",
            ));
        }
        if self.budget == 0 || self.entries == 0 || self.blocking_workers == 0 || self.blocking_capacity == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "task budget, I/O entries and worker limits must be nonzero",
            ));
        }
        let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidInput, message);
        let domain = match (self.adopted, self.cpus) {
            (Some(_), _) if self.pool_workers.is_some() => {
                return Err(invalid("an adopted pool has the workers it was built with"));
            }
            (Some(pool), cpus) => Some(Domain::adopt(
                Topology::snapshot(),
                pool,
                cpus,
                self.blocking_workers,
                self.memory_policy,
            )?),
            (None, Some(cpus)) => Some(Domain::build(
                Topology::snapshot(),
                cpus,
                self.pool_workers,
                self.blocking_workers,
                self.event_loop_cpu,
                self.pool_deadline,
                self.memory_policy,
            )?),
            (None, None) if self.pool_workers.is_some() => {
                return Err(invalid("pool workers need the CPUs of a domain"));
            }
            (None, None) if self.memory_policy != PagePolicy::FirstTouch => {
                return Err(invalid("a memory policy needs the CPUs of a domain"));
            }
            (None, None) => None,
        };
        // The helper threads follow the domain. A pinned event loop without
        // one would hand them its single CPU, so they get the process's.
        let helper_cpus = domain
            .as_ref()
            .map(Domain::cpus)
            .or_else(|| self.event_loop_cpu.map(|_| &Topology::snapshot().allowed));
        let driver = match self.event_loop_cpu {
            Some(cpu) if !helper_cpus.is_some_and(|cpus| cpus.contains(cpu)) => {
                Err(invalid("the event loop's CPU is not one the runtime may use"))
            }
            Some(_) if !cfg!(target_os = "linux") => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "pinning the event loop requires Linux",
            )),
            _ => Driver::new(
                self.backend,
                self.entries,
                self.blocking_workers,
                self.blocking_capacity,
                domain.clone(),
                helper_cpus.cloned(),
            ),
        };
        let driver = driver.inspect_err(|_| {
            // No runtime will end the domain this leaves behind.
            if let Some(domain) = &domain {
                domain.close();
            }
        })?;
        Ok(Runtime {
            driver,
            budget: self.budget,
            gpu_poll_gap: self.gpu_poll_gap,
            event_loop_cpu: self.event_loop_cpu,
        })
    }
}

/// Run a top-level future on an owned local runtime, using io_uring when available.
///
/// For explicit backend selection and fallback diagnostics, construct a Runtime.
/// Inside another asynchronous executor, await [`crate::nested`] instead.
/// On `wasm32`, waiting for an external event panics; see [`Runtime::block_on`].
pub fn run<F: Future>(future: F) -> F::Output {
    Runtime::new().expect("create Clumsy runtime").block_on(future)
}

/// Run a future and its local tasks, with the same driver and contract as run.
pub fn block_on<F: Future>(future: F) -> F::Output {
    run(future)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        future::poll_fn,
        rc::Rc,
        sync::{
            Arc,
            atomic::{
                AtomicBool,
                Ordering,
            },
            mpsc,
        },
        task::{
            Poll,
            Waker,
        },
        thread,
    };

    #[test]
    fn handles_self_wakes_cross_thread_wakes_and_local_values() {
        for backend in [Backend::Auto, Backend::Poll] {
            let mut runtime = Runtime::builder().backend(backend).build().unwrap();
            let mut first = true;
            let value = Rc::new(7);
            let output = runtime.block_on(poll_fn(|cx| {
                if first {
                    first = false;
                    cx.waker().wake_by_ref();
                    Poll::Pending
                } else {
                    Poll::Ready(value.clone())
                }
            }));
            assert!(Rc::ptr_eq(&value, &output));
            let ready = Arc::new(AtomicBool::new(false));
            let worker_ready = ready.clone();
            let (sender, receiver) = mpsc::channel::<Waker>();
            let worker = thread::spawn(move || {
                let waker = receiver.recv().unwrap();
                worker_ready.store(true, Ordering::Release);
                waker.wake();
            });
            let mut sender = Some(sender);
            runtime.block_on(poll_fn(|cx| {
                if ready.load(Ordering::Acquire) {
                    return Poll::Ready(());
                }
                if let Some(sender) = sender.take() {
                    sender.send(cx.waker().clone()).unwrap();
                }
                Poll::Pending
            }));
            worker.join().unwrap();
        }
    }

    #[test]
    fn explicit_fallback_and_invalid_options() {
        let runtime = Runtime::builder().backend(Backend::Poll).build().unwrap();
        assert_eq!(runtime.backend(), Backend::Poll);
        assert!(runtime.fallback_reason().is_none());
        assert!(Runtime::builder().task_budget(0).build().is_err());
        assert!(Runtime::builder().io_entries(0).build().is_err());
    }
}
