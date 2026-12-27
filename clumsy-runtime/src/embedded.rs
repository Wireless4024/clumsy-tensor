#[cfg(not(target_arch = "wasm32"))]
use crate::driver_wait::Waiter;
use crate::{
    Runtime,
    driver::Driver,
    task::Runner,
};
use std::{
    future::Future,
    pin::Pin,
    rc::Rc,
    task::{
        Context,
        Poll,
    },
};

/// Run local Clumsy work cooperatively inside another asynchronous executor.
///
/// This future is `!Send`: poll it in the outer executor's root future or local
/// task set, keeping application buffers and destructors on their owner thread.
/// Each poll runs a bounded task batch. On `wasm32`, the outer executor receives
/// wakes directly. On native hosts a helper waits for OS readiness and timer
/// deadlines, forwarding only event records and wake notifications. Clumsy's
/// futures, I/O buffers, permits and completion processing stay on the caller.
/// An idle session sleeps; it does not repeatedly self-wake to poll for I/O.
///
/// On normal completion, remaining tasks are cancelled and accepted I/O and
/// registered native teardown drain asynchronously. Final helper joins can wait
/// for thread scheduling. Dropping or unwinding a pending session performs a
/// synchronous safety drain, which can
/// wait for uninterruptible file or device work. Prefer cancelling inner work
/// and awaiting this wrapper when the outer executor must keep progressing
/// during cleanup.
/// CPU kernels are still synchronous within each poll; cooperation is voluntary.
///
/// No Tokio feature or dependency is required by Clumsy. With a Tokio runtime:
///
/// ```
/// let tokio = tokio::runtime::Builder::new_current_thread()
///     .enable_all().build().unwrap();
/// let answer = tokio.block_on(clumsy_runtime::nested(async {
///     let value = std::rc::Rc::new(42);
///     clumsy_runtime::time::sleep(std::time::Duration::from_millis(1)).await;
///     clumsy_runtime::spawn(async move { *value }).await.unwrap()
/// }));
/// assert_eq!(answer, 42);
/// ```
///
/// Await it directly inside async code. `tokio::spawn` requires `Send`, so use
/// `tokio::task::LocalSet` and `spawn_local` for independently scheduled sessions.
/// The selected backend is the same as [`crate::run`]; use [`Runtime::nested`]
/// when explicit backend selection or runtime reuse is needed.
pub async fn nested<F: Future>(future: F) -> F::Output {
    Runtime::new()
        .expect("create nested Clumsy runtime")
        .nested(future)
        .await
}

pub(crate) struct Nested<F: Future> {
    driver: Rc<Driver>,
    budget: usize,
    gpu_poll_gap: std::time::Duration,
    future: Option<Pin<Box<F>>>,
    output: Option<F::Output>,
    runner: Option<Runner>,
    #[cfg(not(target_arch = "wasm32"))]
    waiter: Option<Waiter>,
    started: bool,
    finished: bool,
}
// Only the separately pinned root future has a structural pinning contract.
// No reference is ever pinned into output or the other movable session fields.
impl<F: Future> Unpin for Nested<F> {}

impl<F: Future> Nested<F> {
    pub(crate) fn new(driver: Rc<Driver>, budget: usize, gpu_poll_gap: std::time::Duration, future: F) -> Self {
        Self {
            driver,
            budget,
            gpu_poll_gap,
            future: Some(Box::pin(future)),
            output: None,
            runner: None,
            #[cfg(not(target_arch = "wasm32"))]
            waiter: None,
            started: false,
            finished: false,
        }
    }

    fn poll_entered(&mut self, cx: &mut Context<'_>) -> Poll<F::Output> {
        assert!(!self.finished, "nested runtime polled after completion");
        if !self.started {
            self.driver
                .resume(crate::driver::Entry::Nested)
                .expect("resume nested Clumsy I/O");
            self.started = true;
            self.runner = Some(Runner::new(&self.driver, None, self.gpu_poll_gap));
        }
        #[cfg(not(target_arch = "wasm32"))]
        let events = self
            .waiter
            .as_ref()
            .map_or_else(|| Ok(Vec::new()), |waiter| waiter.take(cx))
            .expect("wait for nested Clumsy I/O");
        let runner = self.runner.as_mut().unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        let mut deadline = None;
        let ready = runner.enter(|runner| {
            #[cfg(not(target_arch = "wasm32"))]
            self.driver.service(events).expect("service nested Clumsy I/O");
            if let Some(future) = &mut self.future
                && let Poll::Ready(output) = runner.poll(future.as_mut(), self.budget)
            {
                self.output = Some(output);
                // Context-sensitive root and child destructors run here.
                self.future = None;
                runner.close();
                self.driver.begin_shutdown();
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                deadline = self.driver.service(Vec::new()).expect("service nested Clumsy I/O");
            }
            // Task wakes are closed after root completion. Cleanup must use the
            // outer executor's context, which remains live throughout draining.
            self.driver.poll_teardowns(cx).expect("service nested Clumsy teardown");
            runner.reset_budget();
            #[cfg(not(target_arch = "wasm32"))]
            if !self.driver.prepare_wait() {
                deadline = Some(std::time::Instant::now());
                return true;
            }
            // Subscribe only when parking. Recheck the inbox after registering
            // in case a wake raced us. Teardowns use cx directly.
            #[cfg(target_arch = "wasm32")]
            if self.output.is_none() && runner.idle() {
                self.driver.outer.register(cx.waker());
            }
            !runner.idle()
        });
        if self.output.is_some() && self.driver.is_drained() {
            // Stop the sole wait consumer before a reused runtime can wait on
            // this poller again. All accepted file I/O is already terminal.
            #[cfg(not(target_arch = "wasm32"))]
            self.waiter.take();
            runner.enter(|_| self.driver.shutdown().expect("finish nested Clumsy I/O"));
            self.runner = None;
            self.started = false;
            self.finished = true;
            return Poll::Ready(self.output.take().unwrap());
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.arm(cx, deadline);
        if ready {
            cx.waker().wake_by_ref();
        }
        Poll::Pending
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn arm(&mut self, cx: &Context<'_>, deadline: Option<std::time::Instant>) {
        if self.waiter.is_none() {
            self.waiter = Some(
                Waiter::new(self.driver.poller.clone(), self.driver.helper_cpus.clone())
                    .expect("create Clumsy event waiter"),
            );
        }
        self.waiter
            .as_ref()
            .unwrap()
            .arm(cx, deadline)
            .expect("arm Clumsy event waiter");
    }
}
impl<F: Future> Future for Nested<F> {
    type Output = F::Output;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let driver = this.driver.clone();
        driver.enter(|| this.poll_entered(cx))
    }
}
impl<F: Future> Drop for Nested<F> {
    fn drop(&mut self) {
        if !self.started {
            return;
        }
        self.driver.enter(|| {
            if let Some(mut runner) = self.runner.take() {
                runner.enter(|runner| {
                    self.future = None;
                    self.output = None;
                    runner.close();
                });
            }
            #[cfg(not(target_arch = "wasm32"))]
            self.waiter.take();
            if let Err(error) = self.driver.shutdown() {
                eprintln!("clumsy-runtime: nested cancellation drain failed: {error}");
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Backend;
    use futures_util::FutureExt;
    use std::{
        cell::Cell,
        future::{
            pending,
            poll_fn,
        },
        sync::{
            Arc,
            atomic::{
                AtomicBool,
                Ordering,
            },
            mpsc,
        },
        thread::{
            self,
            ThreadId,
        },
        time::Duration,
    };

    struct LocalOwner(Rc<Cell<usize>>, ThreadId);
    impl Drop for LocalOwner {
        fn drop(&mut self) {
            assert_eq!(self.1, thread::current().id());
            self.0.set(self.0.get() + 1);
        }
    }

    #[test]
    fn normal_completion_drains_abandoned_file_job_while_tokio_progresses() {
        let tokio = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut runtime = Runtime::builder().backend(Backend::Poll).build().unwrap();
        let dropped = Rc::new(Cell::new(0));
        let completed_by_peer = Arc::new(AtomicBool::new(false));
        let worker_completed = completed_by_peer.clone();
        let (release, wait) = mpsc::channel();
        tokio.block_on(async {
            let work = runtime.nested(async {
                let payload = LocalOwner(dropped.clone(), thread::current().id());
                let pool = crate::driver::blocking().unwrap();
                let operation = crate::blocking_io::execute(pool, payload, move |_| {
                    Ok(move || {
                        // A synchronous drain would occupy Tokio until this
                        // timeout, and the final peer-completion assertion fails.
                        let ok = wait.recv_timeout(Duration::from_secs(2)).is_ok();
                        worker_completed.store(ok, Ordering::Release);
                        Ok(())
                    })
                });
                let mut operation = Box::pin(operation);
                poll_fn(|cx| {
                    assert!(operation.as_mut().poll(cx).is_pending());
                    Poll::Ready(())
                })
                .await;
                drop(operation);
                assert_eq!(dropped.get(), 0, "worker still owns the local payload");
                41
            });
            let peer = async {
                tokio::time::sleep(Duration::from_millis(10)).await;
                let _ = release.send(());
            };
            let (value, ()) = futures_util::future::join(work, peer).await;
            assert_eq!(value, 41);
        });
        assert!(completed_by_peer.load(Ordering::Acquire));
        assert_eq!(dropped.get(), 1);
    }

    #[test]
    fn unwind_cancels_children_locally_and_runtime_can_be_reused() {
        let tokio = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut runtime = Runtime::builder().backend(Backend::Poll).build().unwrap();
        let dropped = Rc::new(Cell::new(0));
        tokio.block_on(async {
            let result = std::panic::AssertUnwindSafe(runtime.nested(async {
                let _root = LocalOwner(dropped.clone(), thread::current().id());
                let child = LocalOwner(dropped.clone(), thread::current().id());
                crate::spawn(async move {
                    let _child = child;
                    pending::<()>().await;
                })
                .detach();
                crate::time::sleep(Duration::from_millis(1)).await;
                panic!("root panic fixture");
            }))
            .catch_unwind()
            .await;
            assert!(result.is_err());
            assert_eq!(dropped.get(), 2);
            assert_eq!(
                runtime
                    .nested(async { crate::spawn(async { 19 }).await.unwrap() })
                    .await,
                19
            );
        });
    }
}
