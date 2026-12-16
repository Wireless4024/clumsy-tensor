use clumsy_runtime::{
    Backend,
    PoolSelector,
    RayonError,
    Runtime,
    fork_rayon,
    fork_rayon_on,
    yield_now,
};
use futures_channel::oneshot;
use std::{
    cell::Cell,
    rc::Rc,
    sync::{
        Arc,
        Mutex,
        MutexGuard,
        PoisonError,
        atomic::{
            AtomicBool,
            AtomicUsize,
            Ordering,
        },
        mpsc,
    },
    thread,
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(5);

fn runtime() -> Runtime {
    Runtime::builder()
        .backend(Backend::Poll)
        .blocking_workers(1)
        .blocking_capacity(1)
        .build()
        .unwrap()
}

/// A caller's pool as the domain of a runtime of its own, so a selector can
/// name it. Open domains claim their cores for the whole process and an
/// unpinned pool has every core, so the tests that hold one take turns.
struct Pool {
    on: PoolSelector,
    pool: Arc<rayon::ThreadPool>,
    _owner: Runtime,
    _turn: MutexGuard<'static, ()>,
}

fn pool(threads: usize) -> Pool {
    static TURN: Mutex<()> = Mutex::new(());
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap());
    let owner = Runtime::builder()
        .backend(Backend::Poll)
        .adopt_pool(pool.clone())
        .build()
        .unwrap();
    Pool {
        on: PoolSelector::Bound(owner.domain().unwrap().clone()),
        pool,
        _owner: owner,
        _turn: turn,
    }
}

#[test]
fn every_share_runs_once_off_the_calling_thread() {
    let owner = thread::current().id();
    let pool = pool(3);
    // 1000 units at a grain of 16 allow 62 shares; three workers offer 12.
    let hits: Arc<Vec<AtomicUsize>> = Arc::new((0..12).map(|_| AtomicUsize::new(0)).collect());
    let foreign = Arc::new(AtomicBool::new(true));
    let fork = {
        let (hits, foreign) = (hits.clone(), foreign.clone());
        fork_rayon_on(&pool.on, 1000, 16, move |share, shares| {
            assert_eq!(shares as usize, hits.len());
            foreign.fetch_and(thread::current().id() != owner, Ordering::SeqCst);
            hits[share as usize].fetch_add(1, Ordering::SeqCst);
        })
    };
    assert_eq!(runtime().block_on(fork), Ok(()));
    assert!(hits.iter().all(|hit| hit.load(Ordering::SeqCst) == 1));
    assert!(foreign.load(Ordering::SeqCst));
}

#[test]
fn work_below_two_grains_is_one_share() {
    let pool = pool(4);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let fork = {
        let seen = seen.clone();
        fork_rayon_on(&pool.on, 31, 16, move |share, shares| {
            seen.lock().unwrap().push((share, shares))
        })
    };
    assert_eq!(runtime().block_on(fork), Ok(()));
    assert_eq!(*seen.lock().unwrap(), [(0, 1)]);
}

#[test]
fn the_global_pool_joins_without_a_clumsy_runtime() {
    let total = Arc::new(AtomicUsize::new(0));
    let fork = {
        let total = total.clone();
        fork_rayon(4096, 64, move |share, shares| {
            assert!(share < shares && shares <= 64);
            total.fetch_add(1, Ordering::SeqCst);
        })
    };
    fn assert_send<T: Send>(_: &T) {}
    assert_send(&fork);
    let executor = tokio::runtime::Builder::new_current_thread().build().unwrap();
    assert_eq!(executor.block_on(fork), Ok(()));
    assert_eq!(total.load(Ordering::SeqCst), 64.min(rayon::current_num_threads() * 4));
}

#[test]
fn local_futures_progress_while_a_fork_is_running() {
    let pool = pool(1);
    let progressed = Rc::new(Cell::new(false));
    let (started, observed) = oneshot::channel();
    let started = Mutex::new(Some(started));
    let (release, waiting) = mpsc::channel();
    let waiting = Mutex::new(waiting);
    runtime().block_on(async {
        let fork = fork_rayon_on(&pool.on, 8, 8, move |_, _| {
            started.lock().unwrap().take().unwrap().send(()).unwrap();
            waiting.lock().unwrap().recv_timeout(WAIT).unwrap();
        });
        let peer = async {
            observed.await.unwrap();
            yield_now().await;
            progressed.set(true);
            release.send(()).unwrap();
        };
        let (joined, ()) = futures_util::future::join(fork, peer).await;
        assert_eq!(joined, Ok(()));
    });
    assert!(progressed.get());
}

#[test]
fn dropping_a_queued_fork_returns_at_once_and_never_calls_the_body() {
    let pool = pool(1);
    let (occupied, observed) = mpsc::channel();
    let (release, waiting) = mpsc::channel::<()>();
    pool.pool.spawn(move || {
        occupied.send(()).unwrap();
        waiting.recv_timeout(WAIT).unwrap();
    });
    observed.recv_timeout(WAIT).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let fork = {
        let calls = calls.clone();
        fork_rayon_on(&pool.on, 64, 1, move |_, _| {
            calls.fetch_add(1, Ordering::SeqCst);
        })
    };
    // The only worker is still held, so this drop cannot have waited for a call.
    drop(fork);
    release.send(()).unwrap();
    // A later job on the one worker runs after the cancelled fork was dequeued.
    let (done, finished) = mpsc::channel();
    pool.pool.spawn(move || done.send(()).unwrap());
    finished.recv_timeout(WAIT).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn a_panicking_share_is_reported_and_stops_unstarted_shares() {
    let pool = pool(1);
    let calls = Arc::new(AtomicUsize::new(0));
    let fork = {
        let calls = calls.clone();
        fork_rayon_on(&pool.on, 4, 1, move |_, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            panic!("share failure");
        })
    };
    assert_eq!(runtime().block_on(fork), Err(RayonError::Panicked));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn a_fork_made_on_a_worker_has_run_before_it_returns() {
    let pool = pool(2);
    let total = Arc::new(AtomicUsize::new(0));
    let fork = pool.pool.install(|| {
        let observed = total.clone();
        let fork = fork_rayon(256, 16, move |_, shares| {
            assert_eq!(shares, 8);
            observed.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(total.load(Ordering::SeqCst), 8);
        fork
    });
    assert_eq!(runtime().block_on(fork), Ok(()));
}

#[test]
fn an_empty_length_resolves_without_calling_the_body() {
    let fork = fork_rayon(0, 8, |_, _| panic!("no share exists"));
    assert_eq!(runtime().block_on(fork), Ok(()));
}
