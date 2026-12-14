use clumsy_runtime::{
    Backend,
    Runtime,
    run_blocking,
    yield_now,
};
use std::{
    cell::Cell,
    future::{
        Future,
        poll_fn,
    },
    rc::Rc,
    sync::{
        Arc,
        atomic::{
            AtomicUsize,
            Ordering,
        },
        mpsc,
    },
    task::{
        Context,
        Poll,
        Waker,
    },
    thread::{
        self,
        ThreadId,
    },
    time::Duration,
};

fn runtime() -> Runtime {
    Runtime::builder()
        .backend(Backend::Poll)
        .blocking_workers(1)
        .blocking_capacity(1)
        .build()
        .unwrap()
}

#[test]
fn blocking_job_allows_local_progress_and_preserves_application_errors() {
    let owner = thread::current().id();
    let progressed = Rc::new(Cell::new(false));
    let (release, waiting) = mpsc::channel();
    runtime().block_on(async {
        let job = run_blocking(move || {
            assert_ne!(thread::current().id(), owner);
            waiting.recv_timeout(Duration::from_secs(2)).unwrap();
            Err::<usize, _>("application error")
        });
        let peer = async {
            yield_now().await;
            progressed.set(true);
            release.send(()).unwrap();
        };
        let (result, ()) = futures_util::future::join(job, peer).await;
        assert_eq!(result.unwrap(), Err("application error"));
        assert!(progressed.get());
    });
}

#[test]
fn cancelling_before_admission_never_runs_the_closure() {
    let called = Arc::new(AtomicUsize::new(0));
    let cancelled_called = called.clone();
    let (release, waiting) = mpsc::channel();
    runtime().block_on(async {
        let mut first = Box::pin(run_blocking(move || {
            waiting.recv_timeout(Duration::from_secs(2)).unwrap();
        }));
        poll_fn(|cx| {
            assert!(first.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        let mut second = Box::pin(run_blocking(move || {
            cancelled_called.fetch_add(1, Ordering::SeqCst);
        }));
        poll_fn(|cx| {
            assert!(second.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(second);
        release.send(()).unwrap();
        first.await.unwrap();
    });
    assert_eq!(called.load(Ordering::SeqCst), 0);
}

struct ReturnedOwner {
    owner: ThreadId,
    dropped: Arc<AtomicUsize>,
}

impl Drop for ReturnedOwner {
    fn drop(&mut self) {
        assert_eq!(thread::current().id(), self.owner);
        self.dropped.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn abandoned_job_is_drained_and_its_result_retires_on_the_runtime_thread() {
    let owner = thread::current().id();
    let dropped = Arc::new(AtomicUsize::new(0));
    let result_dropped = dropped.clone();
    let (release, waiting) = mpsc::channel();
    runtime().block_on(async {
        let mut job = Box::pin(run_blocking(move || {
            waiting.recv_timeout(Duration::from_secs(2)).unwrap();
            ReturnedOwner {
                owner,
                dropped: result_dropped,
            }
        }));
        poll_fn(|cx| {
            assert!(job.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(job);
        release.send(()).unwrap();
        // Return without polling the accepted job again. Shutdown owns its drain.
    });
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
}

#[test]
fn worker_panics_are_errors_and_do_not_kill_the_pool() {
    runtime().block_on(async {
        let error = run_blocking::<(), _>(|| panic!("worker fixture panic"))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("panicked"));
        assert_eq!(run_blocking(|| 42).await.unwrap(), 42);
    });
}

#[test]
fn a_missing_runtime_is_reported_without_starting_work() {
    let mut job = std::pin::pin!(run_blocking(|| 42));
    let Poll::Ready(result) = job.as_mut().poll(&mut Context::from_waker(Waker::noop())) else {
        panic!("missing runtime should fail immediately");
    };
    assert!(result.unwrap_err().to_string().contains("active Clumsy runtime"));
}
