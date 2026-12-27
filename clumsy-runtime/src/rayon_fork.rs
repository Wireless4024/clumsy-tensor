//! Fork-join over the shares of one launch on Rayon, joined from the local executor.

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
use crate::browser_rayon::CalibrationInstant as Instant;
use crate::{
    cache_groups::{
        CacheGroups,
        Claims,
    },
    domain::{
        seat_groups,
        seat_home,
    },
    pool_selector::{
        PoolSelector,
        Target,
    },
    rayon_task::RayonError,
};
use futures_channel::oneshot;
use rayon::iter::{
    IntoParallelIterator,
    ParallelIterator,
};
#[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
use std::time::Instant;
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
        OnceLock,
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
    time::Duration,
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
        let call = |share| {
            if catch_unwind(AssertUnwindSafe(|| body(share, shares))).is_err() {
                panicked.store(true, Ordering::Relaxed);
                self.stop.store(true, Ordering::Relaxed);
            }
        };
        if shares <= 1 {
            // Nothing to divide, and no reason to enter Rayon: an inline fork
            // stays on the thread that made it.
            (0..shares).for_each(call);
        } else {
            // This thread is a worker of the pool that runs the launch, so its
            // seat names the pool's cache groups; ambient Rayon has one table.
            let seated = seat_groups();
            let groups = seated.as_deref().unwrap_or_else(|| CacheGroups::ambient());
            // One cache group leaves nothing to choose: task `i` is share `i`.
            // Otherwise a task claims a share of its worker's group, so one
            // cache's workers are offered the same part in every launch.
            let claims = (groups.count() > 1).then(|| Claims::new(groups, shares));
            (0..shares).into_par_iter().for_each(|task| {
                if self.stop.load(Ordering::Relaxed) {
                    return;
                }
                // As many tasks as shares, and a task claims once. A pinned
                // worker knows its group; any other asks where it runs.
                call(
                    claims
                        .as_ref()
                        .map_or(task, |claims| claims.take(seat_home().unwrap_or_else(|| groups.here()))),
                );
            });
        }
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
/// Do not drop a running fork, or block on it, from a Rayon worker. On a
/// worker of the pool it runs on, a worker that waits inside the fork can be
/// the one that picks such a job up, and the barrier would then wait for a
/// call beneath itself on the same stack. On a worker of another pool the
/// barrier holds that worker without letting it steal, and two pools whose
/// workers wait for each other this way never finish.
///
/// A `body` that reaches memory through addresses it does not own relies on
/// this barrier. Keep the owners of that memory in the same value as the fork
/// and declared after it: they then outlive every call when the value is
/// dropped, and stay alive forever when it is leaked.
///
/// The captures of `body` are destroyed on a Rayon worker for a fork sent to
/// a pool: before the barrier releases for one that ran, at some later time
/// for one cancelled in the queue. They are destroyed on the calling thread,
/// before the fork is returned, for [`PoolSelector::Inline`], for a fork its
/// pool refused and for one of no work at all.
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
/// for each share in the pool [`PoolSelector::Inherit`] finds: the current
/// Rayon pool on a worker, else a scoped selector's, else the entered
/// runtime's domain, else ambient Rayon (inline on `wasm32` until a browser pool is installed).
///
/// The fork chooses how many shares there are and tells every call which one
/// it is; dividing the work is the body's side, so the same body serves any
/// worker count. A share stands for at least `grain` units while `len` allows
/// it, and the fork offers at most four shares per worker. Submission is
/// eager, before the returned future is polled; an empty `len` calls nothing.
/// No Clumsy file worker or admission slot is occupied, and workers do not
/// inherit the caller's runtime or task-local context.
///
/// The shares are handed out by cache group: the workers that share a
/// last-level cache own a run of consecutive shares, and a worker takes a
/// share of its own group while one is left, then one from the far end of
/// another group's run. A body that maps share `i` to the same part of its
/// data in every launch is therefore run on that part by the same group's
/// workers: data that still sits in their cache, and pages first written from
/// it, are met where they are. That is all it buys. A part larger than the
/// cache, pages placed earlier by another thread or memory policy and borrowed
/// shares gain nothing, and the fork does not choose which workers take part,
/// so a launch with few shares keeps its places only as far as the same
/// workers turn up.
///
/// In a pool a runtime built for its domain every worker is pinned inside one
/// cache group, so a worker's group is a fact and each group's run is in
/// proportion to its workers. Elsewhere, on Linux, a worker asks where it is
/// running, which the scheduler can change before the share's first write;
/// the runs then follow the CPUs the workers may use, so a cache none of
/// those CPUs is in owns no share. That table is one for the process, taken
/// from the first such worker to fork; a pool with masks of its own gets its
/// own table when a runtime adopts it. Where the workers share one such
/// cache, and on other systems, call `i` simply gets share `i`.
///
/// Called on a worker of the pool it selects, the shares run before this
/// returns and the calling worker takes part: a worker that awaited its own
/// pool could wait for work only it can run. Global Rayon pool initialization
/// can panic if its worker threads cannot be created, as with
/// [`rayon::spawn`].
///
/// See [`RayonFork`] for completion, cancellation and the drop barrier, and
/// [`fork_rayon_on`] to name the pool.
pub fn fork_rayon<F>(len: usize, grain: usize, body: F) -> RayonFork
where
    F: Fn(u32, u32) + Send + Sync + 'static,
{
    fork_rayon_on(&PoolSelector::Inherit, len, grain, body)
}

/// Warm two-share submission and join time for the pool [`fork_rayon`] would use.
/// The first caller awaits empty forks; later calls reuse the estimate for the
/// life of the domain (or process for ambient Rayon). Concurrent probes need
/// not wait for one another. No worker or pool is kept alive by the cache.
///
/// Returns `None` for inline, single-worker or unavailable pools and on Rayon
/// workers, where a fork runs synchronously. Like [`fork_rayon`], this may
/// initialize Rayon's global pool.
pub async fn rayon_fork_overhead() -> Option<Duration> {
    static GLOBAL: OnceLock<Duration> = OnceLock::new();
    if rayon::current_thread_index().is_some() {
        return None;
    }
    let pool = PoolSelector::inherited_off_worker();
    let cache = match &pool {
        PoolSelector::Bound(domain) if domain.budget().pool_workers > 1 && domain.is_open() => domain.fork_overhead(),
        PoolSelector::Ambient if pool.target().ok()?.workers() > 1 => &GLOBAL,
        _ => return None,
    };
    if let Some(&cost) = cache.get() {
        return Some(cost);
    }

    // Exclude worker and locality-table startup. A delayed wake should not
    // single-handedly set the crossover for the lifetime of the pool.
    let probe = || fork_rayon_on(&pool, 2, 1, |_, _| {});
    probe().await.ok()?;
    let mut times = [Duration::ZERO; 3];
    for time in &mut times {
        let start = Instant::now();
        probe().await.ok()?;
        *time = start.elapsed();
    }
    times.sort_unstable();
    Some(*cache.get_or_init(|| times[1]))
}

/// Fork `len` units of work across the pool `pool` selects.
///
/// This has the same sharing, completion and drop contract as
/// [`fork_rayon`]. [`PoolSelector::Inline`] calls `body(0, 1)` on the calling
/// thread before this returns.
///
/// A fork that cannot run where it was sent calls nothing and resolves to
/// the reason: [`RayonError::PoolGone`] for a domain whose runtime has ended,
/// and [`RayonError::ForeignWorker`] when a worker of one pool forks into
/// another, since the fork's drop would make that worker wait for the other
/// pool. The returned future borrows nothing from `pool`.
pub fn fork_rayon_on<F>(pool: &PoolSelector, len: usize, grain: usize, body: F) -> RayonFork
where
    F: Fn(u32, u32) + Send + Sync + 'static,
{
    let shared = Arc::new(Shared {
        state: Mutex::new(State::Queued),
        finished: Condvar::new(),
        stop: AtomicBool::new(false),
    });
    let (sender, receiver) = oneshot::channel();
    let target = pool.target();
    let submit = target
        .as_ref()
        .map_err(|error| *error)
        .and_then(|target| Ok((target, target.awaited()?)));
    match submit {
        Ok((target, awaited)) => {
            let shares = match target {
                Target::Inline => u32::from(len != 0),
                _ => share_count(len, grain, target.workers()),
            };
            let job = {
                let shared = shared.clone();
                move || shared.run(shares, body, sender)
            };
            // The calling thread runs the launch itself when there is nothing
            // to run, or when it is the selected pool's worker already.
            match (target, awaited) {
                _ if shares == 0 => job(),
                (Target::Pool(_), Some(pool)) => pool.spawn(job),
                (Target::Current, _) if rayon::current_thread_index().is_none() => rayon::spawn(job),
                _ => job(),
            }
        }
        Err(error) => {
            *shared.state() = State::Cancelled;
            let _ = sender.send(Err(error));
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
        // The fork below is sent from this thread into a pool of one worker.
        let _turn = crate::domain::serial();
        let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap());
        let domain = crate::Domain::adopt(
            crate::topology::Topology::snapshot(),
            pool,
            None,
            1,
            crate::pages::PagePolicy::FirstTouch,
        )
        .unwrap();
        let pool = PoolSelector::Bound(domain.clone());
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
        domain.close();
    }
}
