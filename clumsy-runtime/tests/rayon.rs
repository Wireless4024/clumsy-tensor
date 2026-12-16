use clumsy_runtime::{
    Backend,
    PoolSelector,
    RayonError,
    Runtime,
    run_blocking,
    spawn_rayon,
    spawn_rayon_on,
    time::timeout,
    yield_now,
};
use futures_channel::oneshot;
use std::{
    cell::Cell,
    future::{
        Future,
        poll_fn,
    },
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
    task::Poll,
    thread::{
        self,
        ThreadId,
    },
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
fn eager_global_task_can_be_awaited_by_tokio_without_a_clumsy_runtime() {
    let owner = thread::current().id();
    let (started, observed) = mpsc::channel();
    let task = spawn_rayon(move || {
        started.send(thread::current().id()).unwrap();
        42
    });
    // Receiving this before polling task proves submission is eager.
    assert_ne!(observed.recv_timeout(WAIT).unwrap(), owner);
    fn assert_send<T: Send>(_: &T) {}
    assert_send(&task);
    let executor = tokio::runtime::Builder::new_current_thread().build().unwrap();
    assert_eq!(executor.block_on(task), Ok(42));
}

#[test]
fn two_workers_execute_owned_jobs_concurrently() {
    let pool = pool(2);
    let (started, observed) = mpsc::channel();
    let second_started = started.clone();
    let (release_first, first_gate) = mpsc::channel();
    let (release_second, second_gate) = mpsc::channel();
    let first = spawn_rayon_on(&pool.on, move || {
        started.send(thread::current().id()).unwrap();
        first_gate.recv_timeout(WAIT).unwrap();
        1
    });
    let second = spawn_rayon_on(&pool.on, move || {
        second_started.send(thread::current().id()).unwrap();
        second_gate.recv_timeout(WAIT).unwrap();
        2
    });
    let first_worker = observed.recv_timeout(WAIT).unwrap();
    let second_worker = observed.recv_timeout(WAIT).unwrap();
    // Both workers have entered their closures before either is released.
    assert_ne!(first_worker, second_worker);
    release_first.send(()).unwrap();
    release_second.send(()).unwrap();
    assert_eq!(
        runtime().block_on(futures_util::future::join(first, second)),
        (Ok(1), Ok(2))
    );
}

#[test]
fn local_futures_progress_while_rayon_work_is_running() {
    let pool = pool(1);
    let progressed = Rc::new(Cell::new(false));
    let (started, observed) = oneshot::channel();
    let (release, waiting) = mpsc::channel();
    runtime().block_on(async {
        let task = spawn_rayon_on(&pool.on, move || {
            started.send(()).unwrap();
            waiting.recv_timeout(WAIT).unwrap();
            42
        });
        let peer = async {
            observed.await.unwrap();
            yield_now().await;
            progressed.set(true);
            release.send(()).unwrap();
        };
        let (value, ()) = futures_util::future::join(task, peer).await;
        assert_eq!(value, Ok(42));
    });
    assert!(progressed.get());
}

#[test]
fn rayon_work_does_not_wait_for_a_saturated_file_worker_or_admission() {
    let pool = pool(1);
    let (started, observed) = oneshot::channel();
    let (release, waiting) = mpsc::channel();
    let finished = Arc::new(AtomicBool::new(false));
    let worker_finished = finished.clone();
    runtime().block_on(async {
        let mut blocking = Box::pin(run_blocking(move || {
            started.send(()).unwrap();
            waiting.recv_timeout(WAIT).unwrap();
            worker_finished.store(true, Ordering::SeqCst);
        }));
        poll_fn(|cx| {
            assert!(blocking.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        observed.await.unwrap();
        let value = timeout(Duration::from_secs(2), spawn_rayon_on(&pool.on, || 42))
            .await
            .expect("Rayon must finish while the file worker and its only permit remain occupied");
        assert_eq!(value, Ok(42));
        assert!(!finished.load(Ordering::SeqCst));
        release.send(()).unwrap();
        blocking.await.unwrap();
    });
}

struct DropNotice(mpsc::Sender<ThreadId>);

impl Drop for DropNotice {
    fn drop(&mut self) {
        let _ = self.0.send(thread::current().id());
    }
}

#[test]
fn dropping_a_queued_task_skips_its_work() {
    let pool = pool(1);
    let (started, observed) = mpsc::channel();
    let (release, waiting) = mpsc::channel();
    let first = spawn_rayon_on(&pool.on, move || {
        started.send(()).unwrap();
        waiting.recv_timeout(WAIT).unwrap();
    });
    observed.recv_timeout(WAIT).unwrap();

    let (dropped, observed_drop) = mpsc::channel();
    let captured = DropNotice(dropped);
    let called = Arc::new(AtomicUsize::new(0));
    let worker_called = called.clone();
    let queued = spawn_rayon_on(&pool.on, move || {
        worker_called.fetch_add(1, Ordering::SeqCst);
        drop(captured);
    });
    drop(queued);
    release.send(()).unwrap();
    runtime().block_on(first).unwrap();
    observed_drop.recv_timeout(WAIT).unwrap();
    assert_eq!(called.load(Ordering::SeqCst), 0);
}

#[test]
fn dropping_running_work_keeps_captures_alive_beyond_clumsy_shutdown() {
    let pool = pool(1);
    let owner = thread::current().id();
    let (started, observed) = oneshot::channel();
    let (release, waiting) = mpsc::channel();
    let (dropped, observed_drop) = mpsc::channel();
    let captured = DropNotice(dropped);
    let worker = runtime().block_on(async {
        let task = spawn_rayon_on(&pool.on, move || {
            started.send(thread::current().id()).unwrap();
            waiting.recv_timeout(WAIT).unwrap();
            captured
        });
        let worker = observed.await.unwrap();
        drop(task);
        assert!(matches!(observed_drop.try_recv(), Err(mpsc::TryRecvError::Empty)));
        worker
    });
    // The runtime returned while the externally owned Rayon closure is gated.
    assert!(matches!(observed_drop.try_recv(), Err(mpsc::TryRecvError::Empty)));
    release.send(()).unwrap();
    let drop_thread = observed_drop.recv_timeout(WAIT).unwrap();
    assert_eq!(drop_thread, worker);
    assert_ne!(drop_thread, owner);
}

#[test]
fn panics_are_errors_and_application_errors_remain_values() {
    let pool = pool(1);
    runtime().block_on(async {
        assert_eq!(
            spawn_rayon_on::<(), _>(&pool.on, || panic!("Rayon fixture panic")).await,
            Err(RayonError::Panicked)
        );
        assert_eq!(spawn_rayon_on(&pool.on, || 42).await, Ok(42));
        assert_eq!(
            spawn_rayon_on(&pool.on, || Err::<u8, _>("application error")).await,
            Ok(Err("application error"))
        );
    });
}

#[test]
fn implicit_spawn_uses_the_current_rayon_pool() {
    let pool = pool(2);
    let task = pool.pool.install(|| spawn_rayon(rayon::current_num_threads));
    assert_eq!(runtime().block_on(task), Ok(2));
}

#[test]
fn a_submitted_job_survives_dropping_the_custom_pool_handle() {
    let pool = pool(1);
    let (started, observed) = mpsc::channel();
    let (release, waiting) = mpsc::channel();
    let task = spawn_rayon_on(&pool.on, move || {
        started.send(()).unwrap();
        waiting.recv_timeout(WAIT).unwrap();
        42
    });
    observed.recv_timeout(WAIT).unwrap();
    drop(pool);
    release.send(()).unwrap();
    assert_eq!(runtime().block_on(task), Ok(42));
}
