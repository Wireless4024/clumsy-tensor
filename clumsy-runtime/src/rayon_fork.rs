//! Fork-join over the shares of one launch on Rayon, joined from the local executor.

use crate::{
    cache_domains::{
        Claims,
        Domains,
    },
    rayon_task::RayonError,
};
use futures_channel::oneshot;
use rayon::iter::{
    IntoParallelIterator,
    ParallelIterator,
};
use std::{
    future::Future,
    panic::{
        AssertUnwindSafe,
        catch_unwind,
    },
    pin::Pin,
    sync::{
        Arc,
        Condvar,
        Mutex,
        MutexGuard,
        PoisonError,
        atomic::{
            AtomicBool,
            Ordering,
        },
    },
    task::{
        Context,
        Poll,
    },
};

/// Shares offered per worker, so an idle worker can steal from a slow one and
/// a dropped fork stops after a fraction of one worker's work.
const SHARES_PER_WORKER: usize = 4;

#[derive(Clone, Copy, Eq, PartialEq)]
enum State {
    Queued,
    Running,
    Finished,
    Cancelled,
}

struct Shared {
    state: Mutex<State>,
    finished: Condvar,
    /// Shares that have not started skip their body once this is set.
    stop: AtomicBool,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        // Transitions are plain assignments, so a poisoned lock still holds a valid state.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn run<F>(&self, shares: u32, body: F, sender: oneshot::Sender<Result<(), RayonError>>)
    where
        F: Fn(u32, u32) + Send + Sync,
    {
        {
            let mut state = self.state();
            if *state == State::Cancelled {
                return;
            }
            *state = State::Running;
        }
        // Publish the end of the last call even if a destructor below unwinds:
        // a dropped fork is waiting for it.
        struct Finish<'a>(&'a Shared);
        impl Drop for Finish<'_> {
            fn drop(&mut self) {
                *self.0.state() = State::Finished;
                self.0.finished.notify_all();
            }
        }
        let finish = Finish(self);
        // Declared after the guard: an unwind destroys the captures before the
        // end is published.
        let body = body;
        let panicked = AtomicBool::new(false);
        // One share or one cache domain leaves nothing to choose: task `i` is
        // share `i`. Otherwise a task claims a share of the domain its worker
        // is in, so one cache's workers are offered the same part in every launch.
        let claims = (shares > 1)
            .then(Domains::get)
            .filter(|domains| domains.count() > 1)
            .map(|domains| (domains, Claims::new(domains, shares)));
        (0..shares).into_par_iter().for_each(|task| {
            if self.stop.load(Ordering::Relaxed) {
                return;
            }
            // As many tasks as shares, and a task claims once.
            let share = claims
                .as_ref()
                .map_or(task, |(domains, claims)| claims.take(domains.here()));
            if catch_unwind(AssertUnwindSafe(|| body(share, shares))).is_err() {
                panicked.store(true, Ordering::Relaxed);
                self.stop.store(true, Ordering::Relaxed);
            }
        });
        drop(body);
        drop(finish);
        let _ = sender.send(if panicked.into_inner() {
            Err(RayonError::Panicked)
        } else {
            Ok(())
        });
    }
}

fn share_count(len: usize, grain: usize, workers: usize) -> u32 {
    if len == 0 {
        return 0;
    }
    let shares = (len / grain.max(1)).clamp(1, workers.max(1).saturating_mul(SHARES_PER_WORKER));
    u32::try_from(shares).unwrap_or(u32::MAX)
}

/// Await the join of work forked across Rayon.
///
/// The future resolves once every share has run, or to
/// [`RayonError::Panicked`] once a panic in one share has skipped the shares
/// that had not started and the running ones have returned. It is `Send` and
/// needs no Clumsy runtime; the last worker wakes the awaiting executor, which
/// stays free for other tasks meanwhile.
///
/// # Dropping is a completion barrier
///
/// Dropping the fork, resolved or not, returns only when `body` is not running
/// and will never be called again. A fork that Rayon has not started is
/// cancelled without waiting. A running one skips its unstarted shares and the
/// drop blocks the calling thread until the started shares return: up to the
/// rest of each running share, and longer when a worker waiting for a stolen
/// share runs other Rayon jobs first.
///
/// Do not drop a running fork, or block on it, from a worker of the pool it
/// runs on. A worker that waits inside the fork can be the one that picks such
/// a job up, and the barrier would then wait for a call beneath itself on the
/// same stack.
///
/// A `body` that reaches memory through addresses it does not own relies on
/// this barrier. Keep the owners of that memory in the same value as the fork
/// and declared after it: they then outlive every call when the value is
/// dropped, and stay alive forever when it is leaked.
///
/// The captures of `body` are destroyed on a Rayon worker: before the barrier
/// releases for a fork that ran, at some later time for one cancelled in the
/// queue.
#[must_use = "dropping the fork skips unstarted shares and waits for running ones"]
pub struct RayonFork {
    shared: Arc<Shared>,
    receiver: oneshot::Receiver<Result<(), RayonError>>,
}

impl std::fmt::Debug for RayonFork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RayonFork").finish_non_exhaustive()
    }
}

impl Future for RayonFork {
    type Output = Result<(), RayonError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.get_mut().receiver)
            .poll(cx)
            .map(|result| result.unwrap_or(Err(RayonError::Cancelled)))
    }
}

impl Drop for RayonFork {
    fn drop(&mut self) {
        let mut state = self.shared.state();
        match *state {
            State::Queued => *state = State::Cancelled,
            State::Running => {
                self.shared.stop.store(true, Ordering::Relaxed);
                while *state != State::Finished {
                    state = self.shared.finished.wait(state).unwrap_or_else(PoisonError::into_inner);
                }
            }
            State::Finished | State::Cancelled => {}
        }
    }
}

/// Fork `len` units of work into shares and call `body(share, shares)` once
/// for each share in the current Rayon pool, or its global pool when called
/// outside Rayon.
///
/// The fork chooses how many shares there are and tells every call which one
/// it is; dividing the work is the body's side, so the same body serves any
/// worker count. A share stands for at least `grain` units while `len` allows
/// it, and the fork offers at most four shares per worker. Submission is
/// eager, before the returned future is polled; an empty `len` calls nothing.
/// No Clumsy file worker or admission slot is occupied, and workers do not
/// inherit the caller's runtime or task-local context.
///
/// On Linux the shares are handed out by cache domain: the CPUs that share a
/// last-level cache own a run of consecutive shares in proportion to their
/// number, and a worker takes a share of the domain it is running in while
/// one is left, then one from the far end of another domain's run. A body
/// that maps share `i` to the same part of its data in every launch is
/// therefore run on that part by the same domain's workers: data that still
/// sits in their cache, and pages first written from it, are met where they
/// are. That is all it buys. A part larger than the cache, pages placed
/// earlier by another thread or memory policy and borrowed shares gain
/// nothing, and the fork does not choose which workers take part, so a launch
/// with few shares keeps its places only as far as the same workers turn up.
///
/// No thread is pinned: a worker only asks where it runs. The runs follow the
/// machine's online CPUs, not the CPUs the process may use, so under a
/// placement that covers some domains only the other domains' shares are
/// borrowed, and inside one domain every share goes to that domain. Elsewhere,
/// and on a machine with one such cache, call `i` simply gets share `i`.
///
/// Called on a Rayon worker, the shares run before this returns and the
/// calling worker takes part: a worker that awaited its own pool could wait for
/// work only it can run. Global Rayon pool initialization can panic if its
/// worker threads cannot be created, as with [`rayon::spawn`].
///
/// See [`RayonFork`] for completion, cancellation and the drop barrier, and
/// [`fork_rayon_on`] to select a caller-owned pool.
pub fn fork_rayon<F>(len: usize, grain: usize, body: F) -> RayonFork
where
    F: Fn(u32, u32) + Send + Sync + 'static,
{
    fork(None, len, grain, body)
}

/// Fork `len` units of work across a caller-owned Rayon pool.
///
/// This has the same sharing, completion and drop contract as
/// [`fork_rayon`]. The shares run before this returns only when it is called
/// on a worker of `pool`; a worker of another pool submits like any other
/// thread. The returned future does not borrow `pool`.
pub fn fork_rayon_on<F>(pool: &rayon::ThreadPool, len: usize, grain: usize, body: F) -> RayonFork
where
    F: Fn(u32, u32) + Send + Sync + 'static,
{
    fork(Some(pool), len, grain, body)
}

fn fork<F>(pool: Option<&rayon::ThreadPool>, len: usize, grain: usize, body: F) -> RayonFork
where
    F: Fn(u32, u32) + Send + Sync + 'static,
{
    let (workers, on_worker) = match pool {
        Some(pool) => (pool.current_num_threads(), pool.current_thread_index().is_some()),
        None => (rayon::current_num_threads(), rayon::current_thread_index().is_some()),
    };
    let shares = share_count(len, grain, workers);
    let shared = Arc::new(Shared {
        state: Mutex::new(State::Queued),
        finished: Condvar::new(),
        stop: AtomicBool::new(false),
    });
    let (sender, receiver) = oneshot::channel();
    let job = {
        let shared = shared.clone();
        move || shared.run(shares, body, sender)
    };
    if shares == 0 || on_worker {
        job();
    } else {
        match pool {
            Some(pool) => pool.spawn(job),
            None => rayon::spawn(job),
        }
    }
    RayonFork { shared, receiver }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_share_count_respects_the_grain_and_the_worker_cap() {
        for (len, grain, workers, shares) in [
            (0, 8, 4, 0),
            (1, 8, 4, 1),
            (7, 8, 4, 1),
            (16, 8, 4, 2),
            (64, 8, 1, 4),
            (1000, 8, 3, 12),
            (1 << 20, 1, 32, 128),
            (1 << 20, 0, 0, 4),
        ] {
            assert_eq!(
                share_count(len, grain, workers),
                shares,
                "{len} units, grain {grain}, {workers} workers"
            );
        }
    }

    #[test]
    fn extreme_lengths_and_pools_do_not_overflow() {
        assert_eq!(share_count(usize::MAX, 1, 32), 128);
        assert_eq!(share_count(usize::MAX, 1, usize::MAX), u32::MAX);
    }

    #[test]
    fn dropping_a_running_fork_waits_for_the_started_share_and_skips_the_rest() {
        use std::{
            sync::atomic::AtomicUsize,
            time::{
                Duration,
                Instant,
            },
        };
        // A broken barrier fails an assertion below instead of hanging the test.
        let deadline = Instant::now() + Duration::from_secs(10);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let returned = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let fork = {
            let (entered, release) = (entered.clone(), release.clone());
            let (returned, calls) = (returned.clone(), calls.clone());
            // One worker and four shares: the first is held, three are unstarted.
            fork_rayon_on(&pool, 4, 1, move |_, _| {
                calls.fetch_add(1, Ordering::SeqCst);
                entered.store(true, Ordering::SeqCst);
                while !release.load(Ordering::SeqCst) && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                returned.store(true, Ordering::SeqCst);
            })
        };
        while !entered.load(Ordering::SeqCst) {
            assert!(Instant::now() < deadline, "the first share never started");
            std::thread::yield_now();
        }
        // The held call is released only once the drop has asked the unstarted
        // shares to stop, so no schedule lets a second share start.
        let releaser = {
            let shared = fork.shared.clone();
            std::thread::spawn(move || {
                while !shared.stop.load(Ordering::Relaxed) && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                release.store(true, Ordering::SeqCst);
            })
        };
        drop(fork);
        assert!(returned.load(Ordering::SeqCst));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        releaser.join().unwrap();
    }
}
