//! Finite blocking work on the runtime's bounded workers.

use std::io;

/// Run one finite blocking operation without occupying the local executor thread.
///
/// The closure and its result must be `Send`; local futures, tensor owners and
/// other `Rc` values stay on the calling thread. Application errors can remain
/// part of `T`, for example `run_blocking(|| -> anyhow::Result<_> { ... })`.
/// The outer error reports runtime admission, worker failure or a closure panic.
///
/// Submission starts when this future is polled under an active Clumsy runtime.
/// Work shares [`crate::RuntimeBuilder::blocking_workers`] and
/// [`crate::RuntimeBuilder::blocking_capacity`] with filesystem operations.
/// Capacity includes queued, running and completed but unconsumed results.
/// Avoid operations that wait for another job in the same bounded pool.
///
/// Dropping this future before admission prevents the closure from running.
/// After admission, the finite operation may finish and its result is discarded.
/// Runtime shutdown waits for accepted operations and joins their workers; it
/// does not detach them. Running synchronous code cannot be interrupted, so a
/// closure that never finishes can also prevent runtime shutdown from finishing.
pub async fn run_blocking<T, F>(work: F) -> io::Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let pool = crate::driver::blocking()?;
    crate::blocking_io::execute(pool, (), move |_| Ok(move || Ok(work())))
        .await
        .0
}
