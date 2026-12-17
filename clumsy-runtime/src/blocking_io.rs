//! Bounded file workers. Only Send jobs/results cross threads; the runtime owns
//! application buffers and admission permits until their worker job has ended.
use crate::sync::{
    LocalSemaphore,
    OwnedPermit,
};
use std::{
    any::Any,
    cell::RefCell,
    collections::HashMap,
    future::Future,
    io,
    pin::Pin,
    rc::Rc,
    sync::{
        Arc,
        Mutex,
        mpsc,
    },
    task::{
        Context,
        Poll,
        Waker,
    },
    thread::{
        self,
        JoinHandle,
    },
};

pub(crate) const TRANSFER_BYTES: usize = 1024 * 1024;
type JobResult = io::Result<Box<dyn Any + Send>>;
struct Job {
    id: u64,
    run: Box<dyn FnOnce() -> JobResult + Send>,
    #[cfg(feature = "fastrace")]
    trace: fastrace::Span,
}
struct Done {
    id: u64,
    result: JobResult,
    #[cfg(feature = "fastrace")]
    trace: fastrace::Span,
}
struct ResultState<P, T> {
    payload: Option<P>,
    result: Option<io::Result<T>>,
    waker: Option<Waker>,
    // The budget covers completed staging too, until its awaiter consumes it or
    // its abandoned result is disposed. Completed-but-unpolled reads stay bounded.
    _permit: OwnedPermit,
}
trait Operation {
    fn finish(&mut self, result: JobResult) -> Option<Waker>;
}
struct OwnedOperation<P, T> {
    state: Rc<RefCell<ResultState<P, T>>>,
}
impl<P, T: Send + 'static> Operation for OwnedOperation<P, T> {
    fn finish(&mut self, result: JobResult) -> Option<Waker> {
        let result = result.and_then(|value| {
            value
                .downcast::<T>()
                .map(|value| *value)
                .map_err(|_| io::Error::other("blocking file result type mismatch"))
        });
        let mut state = self.state.borrow_mut();
        state.result = Some(result);
        state.waker.take()
    }
}

/// Drop outside the pool's RefCell borrow: local payload destructors can reenter
/// the executor and permit release can wake another file operation.
#[must_use]
pub(crate) struct Retired {
    _operations: Vec<Box<dyn Operation>>,
    _wakers: Vec<Waker>,
}

pub(crate) struct BlockingPool {
    admission: Rc<LocalSemaphore>,
    sender: Option<mpsc::SyncSender<Job>>,
    completed: mpsc::Receiver<Done>,
    workers: Vec<JoinHandle<()>>,
    operations: HashMap<u64, Box<dyn Operation>>,
    retired: Vec<Box<dyn Operation>>,
    retired_wakers: Vec<Waker>,
    next_id: u64,
}
impl BlockingPool {
    /// `cpus` confines the workers; without them they inherit their spawner's mask.
    pub(crate) fn new(
        workers: usize,
        capacity: usize,
        notify: Waker,
        cpus: Option<crate::topology::CpuSet>,
    ) -> io::Result<Self> {
        if workers == 0 || capacity == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "file workers and capacity must be nonzero",
            ));
        }
        let (sender, receiver) = mpsc::sync_channel::<Job>(capacity);
        let receiver = Arc::new(Mutex::new(receiver));
        let (completed_tx, completed) = mpsc::channel();
        let mut handles = Vec::with_capacity(workers);
        for index in 0..workers {
            let receiver = receiver.clone();
            let completed = completed_tx.clone();
            let notify = notify.clone();
            let cpus = cpus.clone();
            let worker = thread::Builder::new()
                .name(format!("clumsy-file-{index}"))
                .spawn(move || {
                    // Best effort: a refused mask costs placement, not correctness.
                    if let Some(cpus) = cpus {
                        crate::blocking::keep_ambient_rayon_wide();
                        let _ = cpus.pin_current_thread();
                    }
                    loop {
                        // The receive lock covers queue access only, never the file call.
                        let job = receiver.lock().expect("file worker queue poisoned").recv();
                        let Ok(job) = job else {
                            break;
                        };
                        #[cfg(feature = "fastrace")]
                        job.trace.add_event(fastrace::Event::new("worker.started"));
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job.run))
                            .unwrap_or_else(|_| Err(io::Error::other("blocking file job panicked")));
                        // Timestamp readiness here, not when the local runtime next turns.
                        #[cfg(feature = "fastrace")]
                        job.trace.add_event(fastrace::Event::new("worker.result_ready"));
                        let done = Done {
                            id: job.id,
                            result,
                            #[cfg(feature = "fastrace")]
                            trace: job.trace,
                        };
                        if completed.send(done).is_err() {
                            break;
                        }
                        notify.wake_by_ref();
                    }
                });
            match worker {
                Ok(worker) => handles.push(worker),
                Err(error) => {
                    drop(sender);
                    for worker in handles {
                        let _ = worker.join();
                    }
                    return Err(error);
                }
            }
        }
        Ok(Self {
            admission: Rc::new(LocalSemaphore::new(capacity)),
            sender: Some(sender),
            completed,
            workers: handles,
            operations: HashMap::new(),
            retired: Vec::new(),
            retired_wakers: Vec::new(),
            next_id: 1,
        })
    }

    fn dispatch(&mut self, run: Box<dyn FnOnce() -> JobResult + Send>, operation: Box<dyn Operation>) {
        let error = if self.sender.is_none() {
            Some(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "file worker pool is shutting down",
            ))
        } else if self.next_id == u64::MAX {
            Some(io::Error::other("file worker identifiers exhausted"))
        } else {
            self.operations.try_reserve(1).err().map(io::Error::other)
        };
        if let Some(error) = error {
            let mut operation = operation;
            drop(operation.finish(Err(error)));
            self.retired.push(operation);
            return;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.operations.insert(id, operation);
        let job = Job {
            id,
            run,
            #[cfg(feature = "fastrace")]
            trace: fastrace::Span::enter_with_local_parent("runtime.blocking_job")
                .with_property(|| ("runtime.job_id", id.to_string())),
        };
        if let Err(error) = self.sender.as_ref().expect("active pool").try_send(job) {
            // Admission includes queued, running and completed-but-unretired jobs;
            // the queue therefore cannot fill in normal operation. Never block the
            // executor if a worker has failed or the invariant is violated.
            let error = match error {
                mpsc::TrySendError::Full(_) => {
                    io::Error::new(io::ErrorKind::WouldBlock, "bounded file worker queue is full")
                }
                mpsc::TrySendError::Disconnected(_) => {
                    io::Error::new(io::ErrorKind::BrokenPipe, "file workers disconnected")
                }
            };
            let mut operation = self.operations.remove(&id).expect("recorded operation");
            drop(operation.finish(Err(error)));
            self.retired.push(operation);
        }
    }

    pub(crate) fn turn(&mut self) -> Vec<Waker> {
        let mut wakers = Vec::new();
        while let Ok(done) = self.completed.try_recv() {
            #[cfg(feature = "fastrace")]
            done.trace.add_event(fastrace::Event::new("runtime.collected"));
            if let Some(mut operation) = self.operations.remove(&done.id) {
                if let Some(waker) = operation.finish(done.result) {
                    wakers.push(waker);
                }
                self.retired.push(operation);
            }
        }
        wakers
    }
    pub(crate) fn take_retired(&mut self) -> Retired {
        Retired {
            _operations: std::mem::take(&mut self.retired),
            _wakers: std::mem::take(&mut self.retired_wakers),
        }
    }
    pub(crate) fn begin_shutdown(&mut self) {
        self.sender.take();
    }

    /// All accepted jobs have reported a terminal result, or every worker has
    /// stopped abnormally. Joining now cannot wait for an outstanding file call.
    pub(crate) fn is_drained(&self) -> bool {
        self.operations.is_empty() || self.workers.iter().all(JoinHandle::is_finished)
    }

    /// Stop dispatch and join every file worker before releasing local owners.
    /// Native file calls cannot in general be cancelled once the worker starts.
    pub(crate) fn shutdown(&mut self) -> io::Result<Vec<Waker>> {
        self.begin_shutdown();
        let mut panicked = false;
        for worker in self.workers.drain(..) {
            panicked |= worker.join().is_err();
        }
        let mut wakers = self.turn();
        // All threads are joined, so even an abnormal worker exit cannot leave a
        // file syscall touching staging. Local application owners can now retire.
        for (_, mut operation) in self.operations.drain() {
            if let Some(waker) = operation.finish(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "file worker stopped before completion",
            ))) {
                wakers.push(waker);
            }
            self.retired.push(operation);
        }
        if panicked {
            // Keep notification destruction out of the caller's pool borrow.
            self.retired_wakers.extend(wakers);
            Err(io::Error::other("a file worker panicked during shutdown"))
        } else {
            Ok(wakers)
        }
    }
}
impl Drop for BlockingPool {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            eprintln!("clumsy-runtime: file worker shutdown failed: {error}");
        }
    }
}

struct Submission<P, T> {
    state: Rc<RefCell<ResultState<P, T>>>,
}
impl<P, T> Future for Submission<P, T> {
    type Output = (io::Result<T>, P);
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let waker = cx.waker().clone();
        let mut state = self.state.borrow_mut();
        if let Some(result) = state.result.take() {
            let payload = state.payload.take().expect("file result already delivered");
            let old_waker = state.waker.take();
            drop(state);
            drop(old_waker);
            Poll::Ready((result, payload))
        } else {
            let old_waker = state.waker.replace(waker);
            drop(state);
            drop(old_waker);
            Poll::Pending
        }
    }
}
impl<P, T> Drop for Submission<P, T> {
    fn drop(&mut self) {
        let waker = self.state.borrow_mut().waker.take();
        drop(waker);
        // The operation table keeps payload and permits. A running file syscall
        // finishes into its Send staging even when its awaiting task is abandoned.
    }
}

/// Acquire the global budget before preparing staging, retain local payloads in
/// the operation table, and send only the closure returned by prepare to a worker.
pub(crate) async fn execute<P, T, F>(
    pool: Rc<RefCell<BlockingPool>>,
    mut payload: P,
    prepare: impl FnOnce(&mut P) -> io::Result<F>,
) -> (io::Result<T>, P)
where
    P: 'static,
    T: Send + 'static,
    F: FnOnce() -> io::Result<T> + Send + 'static,
{
    let admission = pool.borrow().admission.clone();
    let permit = admission.acquire().await;
    let run = match prepare(&mut payload) {
        Ok(run) => run,
        Err(error) => return (Err(error), payload),
    };
    let state = Rc::new(RefCell::new(ResultState {
        payload: Some(payload),
        result: None,
        waker: None,
        _permit: permit,
    }));
    let operation = Box::new(OwnedOperation { state: state.clone() });
    let run = Box::new(move || run().map(|result| Box::new(result) as Box<dyn Any + Send>));
    pool.borrow_mut().dispatch(run, operation);
    Submission { state }.await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::pool::Pool;
    use futures_util::FutureExt;
    use std::{
        cell::Cell,
        sync::atomic::{
            AtomicUsize,
            Ordering,
        },
        task::Wake,
        time::{
            Duration,
            Instant,
        },
    };

    #[derive(Default)]
    struct Notified(AtomicUsize);
    impl Wake for Notified {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Release);
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::Release);
        }
    }
    fn completion(pool: &Rc<RefCell<BlockingPool>>, notice: &Notified, previous: usize) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while notice.0.load(Ordering::Acquire) == previous {
            assert!(Instant::now() < deadline, "worker did not complete");
            thread::yield_now();
        }
        let wakers = pool.borrow_mut().turn();
        let retired = pool.borrow_mut().take_retired();
        drop(retired);
        for waker in wakers {
            waker.wake();
        }
    }
    struct LocalOwner {
        dropped: Rc<Cell<bool>>,
        thread: thread::ThreadId,
    }
    impl Drop for LocalOwner {
        fn drop(&mut self) {
            assert_eq!(thread::current().id(), self.thread);
            self.dropped.set(true);
        }
    }

    #[test]
    fn abandoned_worker_retains_local_owner_and_file_admission() {
        let notice = Arc::new(Notified::default());
        let pool = Rc::new(RefCell::new(
            BlockingPool::new(1, 1, Waker::from(notice.clone()), None).unwrap(),
        ));
        let files = Pool::new([()]);
        let dropped = Rc::new(Cell::new(false));
        let payload = (
            LocalOwner {
                dropped: dropped.clone(),
                thread: thread::current().id(),
            },
            files.acquire().now_or_never().unwrap(),
        );
        let (started_tx, started_rx) = mpsc::channel();
        let (finish_tx, finish_rx) = mpsc::channel();
        let mut operation = Box::pin(execute(pool.clone(), payload, move |_| {
            Ok(move || {
                started_tx.send(()).unwrap();
                finish_rx.recv().map_err(io::Error::other)?;
                Ok(19)
            })
        }));
        assert!(operation.as_mut().now_or_never().is_none());
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(operation);
        assert!(!dropped.get());
        assert_eq!(files.checked_out(), 1);
        assert!(files.acquire().now_or_never().is_none());
        finish_tx.send(()).unwrap();
        completion(&pool, &notice, 0);
        assert!(dropped.get());
        assert_eq!(files.checked_out(), 0);
        assert!(pool.borrow().admission.try_acquire().is_some());
    }

    #[test]
    fn staging_preparation_waits_for_completed_result_budget() {
        let notice = Arc::new(Notified::default());
        let pool = Rc::new(RefCell::new(
            BlockingPool::new(1, 1, Waker::from(notice.clone()), None).unwrap(),
        ));
        let mut first = std::pin::pin!(execute(pool.clone(), (), |_| Ok(|| Ok(vec![1u8; TRANSFER_BYTES]))));
        assert!(first.as_mut().now_or_never().is_none());
        completion(&pool, &notice, 0);
        // Its worker is finished, but the first future still owns staging. A
        // second preparation must not allocate another slot before consumption.
        let prepared = Rc::new(Cell::new(false));
        let observed = prepared.clone();
        let mut second = std::pin::pin!(execute(pool.clone(), (), move |_| {
            observed.set(true);
            Ok(|| Ok(()))
        }));
        assert!(second.as_mut().now_or_never().is_none());
        assert!(!prepared.get());
        let (result, ()) = first.as_mut().now_or_never().unwrap();
        assert_eq!(result.unwrap().len(), TRANSFER_BYTES);
        assert!(second.as_mut().now_or_never().is_none());
        assert!(prepared.get());
        completion(&pool, &notice, 1);
        assert!(second.as_mut().now_or_never().unwrap().0.is_ok());
    }

    #[test]
    fn runtime_timers_progress_while_file_worker_is_waiting() {
        crate::Runtime::builder()
            .backend(crate::Backend::Poll)
            .build()
            .unwrap()
            .block_on(async {
                let pool = crate::driver::blocking().unwrap();
                let (finish_tx, finish_rx) = mpsc::channel();
                let operation = execute(pool, (), move |_| {
                    Ok(move || {
                        finish_rx.recv().map_err(io::Error::other)?;
                        Ok(7)
                    })
                });
                let release = async {
                    crate::time::sleep(Duration::from_millis(10)).await;
                    finish_tx.send(()).unwrap();
                };
                let ((result, ()), ()) = futures_util::future::join(operation, release).await;
                assert_eq!(result.unwrap(), 7);
            });
    }
}
