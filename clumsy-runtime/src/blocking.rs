use crate::driver::Driver;
use std::{
    future::Future,
    io,
    rc::Rc,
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
    #[default]
    Auto,
    /// Require native Linux io_uring and fail construction if unavailable.
    IoUring,
    /// Force readiness plus asynchronous file I/O through staging workers.
    Poll,
}

/// A local cooperative runtime with synchronous and awaitable entrypoints.
///
/// Futures, application buffers and their destructors remain on this thread.
/// Worker jobs contain only Send staging, descriptor handles and results; wake
/// notifications are thread-safe. The runtime drains accepted
/// owned I/O and registered native teardown when a block_on call returns or
/// unwinds. Shutdown can wait for uninterruptible disk or device work; task
/// cancellation is not rollback.
pub struct Runtime {
    driver: Rc<Driver>,
    budget: usize,
    gpu_poll_gap: Duration,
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
    pub fn block_on<F: Future>(&mut self, future: F) -> F::Output {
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
    pub fn build(self) -> io::Result<Runtime> {
        if self.budget == 0 || self.entries == 0 || self.blocking_workers == 0 || self.blocking_capacity == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "task budget, I/O entries and worker limits must be nonzero",
            ));
        }
        Ok(Runtime {
            driver: Driver::new(
                self.backend,
                self.entries,
                self.blocking_workers,
                self.blocking_capacity,
            )?,
            budget: self.budget,
            gpu_poll_gap: self.gpu_poll_gap,
        })
    }
}

/// Run a top-level future on an owned local runtime, using io_uring when available.
///
/// For explicit backend selection and fallback diagnostics, construct a Runtime.
/// Inside another asynchronous executor, await [`crate::nested`] instead.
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
