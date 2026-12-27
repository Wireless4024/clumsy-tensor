//! Owned CPU work scheduled directly on Rayon, independent of the file workers.

use crate::pool_selector::{
    PoolSelector,
    Target,
};
use futures_channel::oneshot;
use std::{
    future::Future,
    panic::{
        AssertUnwindSafe,
        catch_unwind,
    },
    pin::Pin,
    task::{
        Context,
        Poll,
    },
};

/// A Rayon task ended without returning its value.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RayonError {
    /// The producer disappeared before delivering a result.
    Cancelled,
    /// The work closure panicked while unwinding was enabled.
    Panicked,
    /// The submission named a domain whose runtime has ended. Nothing ran:
    /// a bound submission never moves to another pool.
    PoolGone,
    /// A worker of one pool would have waited for another pool. Nothing ran.
    ForeignWorker,
}

impl std::fmt::Display for RayonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Cancelled => "Rayon task was cancelled before delivering its result",
            Self::Panicked => "Rayon task panicked",
            Self::PoolGone => "the domain's pool is gone: its runtime has ended",
            Self::ForeignWorker => "a worker of one Rayon pool may not wait for another pool",
        })
    }
}

impl std::error::Error for RayonError {}

/// Await the result of owned CPU work scheduled on Rayon.
///
/// This future needs no active Clumsy runtime and is `Send` when its output is
/// `Send`. Its producer wakes the awaiting executor when the result arrives.
/// Application errors can be part of `T`; [`RayonError`] reports failure of the
/// task itself.
///
/// Dropping the future abandons its result. A queued job skips its work if it
/// observes cancellation before starting; a running closure cannot be
/// interrupted. This is not a completion barrier. Rayon owns the job and its
/// captures until it finishes. Ambient Rayon and an adopted pool keep working
/// through Clumsy runtime shutdown; a runtime that built its domain's pool
/// waits for that pool's work when it ends, as [`RuntimeBuilder::cpus`]
/// describes. Abandoned captures and results may be destroyed on a Rayon worker.
///
/// [`RuntimeBuilder::cpus`]: crate::RuntimeBuilder::cpus
///
/// Submission and retained results are not bounded by Clumsy's file-worker
/// capacity. Bound the number of outstanding tasks or the surrounding data
/// pipeline when inputs and outputs can be large.
#[must_use = "dropping the task abandons its result and may skip queued work"]
pub struct RayonTask<T> {
    receiver: oneshot::Receiver<Result<T, RayonError>>,
}

impl<T> std::fmt::Debug for RayonTask<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RayonTask").finish_non_exhaustive()
    }
}

impl<T> RayonTask<T> {
    /// A task that never ran and resolves to `error`.
    fn failed(error: RayonError) -> Self {
        let (sender, receiver) = oneshot::channel();
        let _ = sender.send(Err(error));
        Self { receiver }
    }
}

impl<T> Future for RayonTask<T> {
    type Output = Result<T, RayonError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.get_mut().receiver)
            .poll(cx)
            .map(|result| result.unwrap_or(Err(RayonError::Cancelled)))
    }
}

/// Schedule owned CPU work in the pool [`PoolSelector::Inherit`] finds: the
/// current Rayon pool on a worker, else a scoped selector's, else the entered
/// runtime's domain, else ambient Rayon (inline on `wasm32` until a browser pool is installed).
///
/// Scheduling happens immediately, before the returned future is polled. No
/// Clumsy file worker or admission slot is occupied. Parallel iterators used by
/// `work` execute in the selected Rayon pool. Use [`spawn_rayon_on`] to name
/// the pool.
///
/// Only owned `Send + 'static` captures and results cross the worker boundary.
/// Local tensors, device owners and `Rc` values stay on their owning thread.
/// Workers do not inherit the caller's Clumsy runtime or task-local context.
///
/// Unwinding panics in `work` become [`RayonError::Panicked`]. A process configured
/// to abort on panic cannot recover this way. See [`RayonTask`] for cancellation,
/// retention and shutdown behavior. Global Rayon pool initialization can panic
/// if its worker threads cannot be created, as with [`rayon::spawn`].
/// Panicking destructors of abandoned captures/results or a panic payload are
/// outside this recovery contract and follow Rayon's panic-handler policy.
pub fn spawn_rayon<T, F>(work: F) -> RayonTask<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    spawn_rayon_on(&PoolSelector::Inherit, work)
}

/// Schedule owned CPU work in the pool `pool` selects.
///
/// This has the same completion and cancellation contract as [`spawn_rayon`].
/// [`PoolSelector::Inline`] runs `work` on the calling thread before this
/// returns. A selector that finds no pool resolves the task to its error,
/// such as [`RayonError::PoolGone`], without running `work`.
///
/// A Rayon worker may send work to another pool this way, because the call
/// does not wait. Blocking that worker on the returned future would make it
/// wait for the other pool, which nothing here can see or refuse.
pub fn spawn_rayon_on<T, F>(pool: &PoolSelector, work: F) -> RayonTask<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let target = match pool.target() {
        Ok(target) => target,
        Err(error) => return RayonTask::failed(error),
    };
    let (task, work) = task(work);
    match target {
        Target::Inline => work(),
        Target::Current => rayon::spawn(work),
        Target::Pool(pool) => pool.spawn(work),
    }
    task
}

fn task<T, F>(work: F) -> (RayonTask<T>, impl FnOnce() + Send + 'static)
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let (sender, receiver) = oneshot::channel();
    let work = move || {
        if sender.is_canceled() {
            return;
        }
        let result = catch_unwind(AssertUnwindSafe(work)).map_err(|_| RayonError::Panicked);
        // When the receiver has gone away, send returns the owned result here.
        // Its destruction is allowed on this worker because T is Send.
        let _ = sender.send(result);
    };
    (RayonTask { receiver }, work)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::task::Waker;

    #[test]
    fn completion_before_first_poll_is_retained() {
        let (mut task, work) = task(|| 42);
        work();
        assert_eq!(
            Pin::new(&mut task).poll(&mut Context::from_waker(Waker::noop())),
            Poll::Ready(Ok(42))
        );
    }

    #[test]
    fn abandoned_producer_is_an_error_instead_of_permanent_pending() {
        let (mut task, work) = task(|| 42);
        drop(work);
        assert_eq!(
            Pin::new(&mut task).poll(&mut Context::from_waker(Waker::noop())),
            Poll::Ready(Err(RayonError::Cancelled))
        );
    }
}
