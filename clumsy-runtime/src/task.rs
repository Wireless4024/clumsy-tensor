//! Local cooperative tasks. Futures and their destructors stay on the owner thread.
//! Local wakes join the owner's FIFO directly. The owner imports ordinary
//! wakes before admitting new tasks and before choosing each turn.
use futures_util::task::{
    ArcWake,
    waker_ref,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    collections::{
        BTreeMap,
        VecDeque,
        btree_map::Entry,
    },
    future::Future,
    panic::{
        AssertUnwindSafe,
        Location,
        catch_unwind,
        resume_unwind,
    },
    pin::Pin,
    rc::{
        Rc,
        Weak,
    },
    sync::{
        Arc,
        Mutex,
        atomic::{
            AtomicBool,
            Ordering,
        },
    },
    task::{
        Context,
        LocalWake,
        LocalWaker,
        Poll,
        Waker,
    },
    time::Duration,
};

/// A task failed before producing its output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JoinError {
    Cancelled,
    Panicked,
}
impl std::fmt::Display for JoinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Cancelled => "local task was cancelled",
            Self::Panicked => "local task panicked",
        })
    }
}
impl std::error::Error for JoinError {}

struct State<T> {
    result: Option<Result<T, JoinError>>,
    waker: Option<Waker>,
    // Cleared on retirement, not when cancellation is requested.
    task: Option<Arc<TaskWake>>,
    cancelled: bool,
}
/// Await a local task's output. Dropping this handle detaches the task.
///
/// Cancellation drops the task future on its owner thread. An owned I/O
/// operation can remain in flight until its terminal kernel completion.
pub struct JoinHandle<T> {
    state: Rc<RefCell<State<T>>>,
}
impl<T> JoinHandle<T> {
    /// Request cancellation at the next task poll; this is not an I/O barrier.
    pub fn abort(&self) {
        let mut state = self.state.borrow_mut();
        state.cancelled = true;
        if let Some(task) = &state.task {
            task.schedule();
        }
    }

    pub fn is_finished(&self) -> bool {
        self.state.borrow().task.is_none()
    }

    /// Explicitly detach a task, equivalent to dropping its handle.
    pub fn detach(self) {}

    /// Cancel and wait for the task future to be released on its owner thread.
    ///
    /// Returns a value if completion won the race. Task cancellation or panic
    /// returns None; awaiting the handle directly distinguishes those errors.
    pub async fn cancel(self) -> Option<T> {
        self.abort();
        self.await.ok()
    }
}
impl<T> Future for JoinHandle<T> {
    type Output = Result<T, JoinError>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self.state.borrow_mut();
        if state.task.is_none() {
            Poll::Ready(state.result.take().expect("join handle polled after completion"))
        } else {
            let previous = state.waker.replace(cx.waker().clone());
            drop(state);
            drop(previous);
            Poll::Pending
        }
    }
}
// Publish only after the pinned future has been dropped, including on shutdown.
enum Finish<T> {
    Join(Rc<RefCell<State<T>>>),
    Detached(&'static Location<'static>),
}
impl<T> Drop for Finish<T> {
    fn drop(&mut self) {
        let Self::Join(state) = self else { return };
        let wake = {
            let mut state = state.borrow_mut();
            state.task = None;
            state.result.get_or_insert(Err(JoinError::Cancelled));
            state.waker.take()
        };
        if let Some(wake) = wake {
            wake.wake();
        }
    }
}

/// Whether [`spawn`] can accept work in the current poll. Check again after
/// yielding: a future can move between executors. Shutdown runs destructors
/// inside the scheduler scope but no longer accepts tasks.
pub fn can_spawn() -> bool {
    CURRENT
        .try_with(|scheduler| !scheduler.inbox.closed.load(Ordering::Acquire))
        .unwrap_or(false)
}

/// Spawn an owned, possibly !Send future on the calling runtime thread.
///
/// Requires an active Clumsy runtime, entered by run, block_on or nested.
/// Tasks are polled in ready-queue order; the runtime
/// services I/O and timers between bounded batches. Returning from block_on
/// cancels remaining tasks and drains owned I/O before releasing its buffers.
/// Use [`spawn_detached`] if the task needs neither a result nor cancellation.
pub fn spawn<F: Future + 'static>(future: F) -> JoinHandle<F::Output>
where
    F::Output: 'static,
{
    let state = Rc::new(RefCell::new(State {
        result: None,
        waker: None,
        task: None,
        cancelled: false,
    }));
    submit(future, Finish::Join(state.clone()));
    JoinHandle { state }
}

/// Spawn local work without allocating join or cancellation state.
///
/// Requires an active runtime and cancels unfinished work at shutdown.
/// Its waker works from any thread. For an owner-only polling callback, see
/// [`spawn_local_detached`].
///
/// Both detached APIs report the spawn site to stderr if polling unwinds.
/// By default only the task ends. Set `CLUMSY_RUNTIME_DETACHED_PANIC=1` to
/// resume the original panic instead. This does not affect [`spawn`], even
/// if its join handle is dropped.
#[track_caller]
pub fn spawn_detached(future: impl Future<Output = ()> + 'static) {
    submit(future, Finish::Detached(Location::caller()));
}

/// Spawn a detached callback that can only be woken on this runtime thread.
///
/// Before returning [`Poll::Pending`], arrange a wake: call `wake_by_ref` to
/// rejoin the ready queue, or clone the [`LocalWaker`] for a later local event.
/// Repeated wakes coalesce. Completion, panic or runtime shutdown drops the
/// callback even if a clone survives. This requires an active runtime, does
/// not keep it alive and follows [`spawn_detached`]'s panic policy.
///
/// There is no [`Context`] or thread-safe [`Waker`]. Use [`spawn_detached`]
/// for ordinary futures, including `!Send` futures that can be woken remotely.
///
/// ```compile_fail,E0277
/// #![feature(local_waker)]
/// clumsy_runtime::spawn_local_detached(|wake| {
///     std::thread::scope(|scope| {
///         scope.spawn(move || wake.wake_by_ref());
///     });
///     std::task::Poll::Pending
/// });
/// ```
#[track_caller]
pub fn spawn_local_detached(poll: impl FnMut(&LocalWaker) -> Poll<()> + 'static) {
    let scheduler = current();
    let id = scheduler.allocate_id();
    let task = Rc::new(Callback {
        id,
        scheduler: Rc::downgrade(&scheduler),
        caller: Location::caller(),
        queued: Cell::new(true),
        poll: RefCell::new(Some(poll)),
    });
    scheduler.push(id, Task::Local(task));
}

#[cold]
fn detached_panic(caller: &Location<'_>, payload: Box<dyn std::any::Any + Send>) -> Poll<()> {
    use std::io::Write;

    // The panic hook already saw the failure site. Add the submission site
    // without replacing the payload or panicking if stderr is unavailable.
    let _ = writeln!(
        std::io::stderr(),
        "clumsy-runtime: detached task spawned at {caller} panicked"
    );
    if matches!(std::env::var("CLUMSY_RUNTIME_DETACHED_PANIC").as_deref(), Ok("1")) {
        resume_unwind(payload);
    }
    Poll::Ready(())
}

fn current() -> Rc<Scheduler> {
    CURRENT
        .try_with(Rc::clone)
        .expect("local tasks require an active Clumsy runtime")
}

// Tokio 1.53.3's spawn thresholds (see THIRD-PARTY-LICENSES). Limit stack
// use when moving futures through enqueue; this is not reserved capacity.
const INLINE_LIMIT: usize = if cfg!(debug_assertions) { 2048 } else { 16384 };

#[inline]
fn submit<F: Future + 'static>(future: F, finish: Finish<F::Output>) {
    let scheduler = current();
    if size_of::<F>() > INLINE_LIMIT {
        scheduler.enqueue(Box::pin(future), finish);
    } else {
        scheduler.enqueue(future, finish);
    }
}

// Only IDs, notification atomics and a wake handle cross threads. Ordinary
// wakers may outlive their futures without retaining any local resources.
struct Inbox {
    ready: Mutex<VecDeque<u64>>,
    has_ready: AtomicBool,
    closed: AtomicBool,
    notify: crate::driver::Notify,
    standalone_owner: Option<std::thread::ThreadId>,
}
struct TaskWake {
    id: u64,
    queued: AtomicBool,
    inbox: Arc<Inbox>,
}
impl TaskWake {
    fn schedule(&self) {
        if self.inbox.closed.load(Ordering::Acquire) || self.queued.swap(true, Ordering::AcqRel) {
            return;
        }
        {
            let mut ready = self.inbox.ready.lock().unwrap();
            if self.inbox.closed.load(Ordering::Acquire) {
                return;
            }
            ready.push_back(self.id);
            self.inbox.has_ready.store(true, Ordering::Release);
        }
        // A synchronous owner checks this queue before parking; it cannot
        // sleep while executing its own waker. A nested helper is independent.
        if self
            .inbox
            .standalone_owner
            .is_none_or(|owner| owner != std::thread::current().id())
        {
            self.inbox.notify.signal().expect("notify Clumsy event loop");
        }
    }
}
impl ArcWake for TaskWake {
    fn wake_by_ref(wake: &Arc<Self>) {
        wake.schedule();
    }
}

// Only handles move between the incoming queue and the runner's tree.
enum Task {
    Future(Pin<Box<dyn Runnable>>),
    Local(Rc<dyn LocalPoll>),
}
impl Task {
    fn poll(&mut self) -> Poll<()> {
        match self {
            Self::Future(task) => task.as_mut().poll(),
            Self::Local(task) => task.clone().poll(),
        }
    }
}
impl Drop for Task {
    fn drop(&mut self) {
        if let Self::Local(task) = self {
            task.retire();
        }
    }
}

trait LocalPoll {
    fn poll(self: Rc<Self>) -> Poll<()>;
    fn retire(&self);
}

// The local waker shares the callback's allocation. Only the runner can
// borrow `poll`; a wake during a poll never needs that borrow.
struct Callback<F> {
    id: u64,
    scheduler: Weak<Scheduler>,
    caller: &'static Location<'static>,
    queued: Cell<bool>,
    poll: RefCell<Option<F>>,
}
impl<F> LocalWake for Callback<F> {
    fn wake(self: Rc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Rc<Self>) {
        if !self.queued.replace(true)
            && let Some(scheduler) = self.scheduler.upgrade()
        {
            scheduler.ready.borrow_mut().push_back(self.id);
            // A local clone can be used by the outer executor while a nested
            // runtime sleeps. Only then do we need to interrupt the waiter.
            if scheduler.parked.replace(false) {
                scheduler.inbox.notify.signal().expect("notify Clumsy event loop");
            }
        }
    }
}
impl<F: FnMut(&LocalWaker) -> Poll<()> + 'static> LocalPoll for Callback<F> {
    fn poll(self: Rc<Self>) -> Poll<()> {
        self.queued.set(false);
        let wake = LocalWaker::from(self.clone());
        let mut callback = self.poll.borrow_mut();
        let poll = callback.as_mut().expect("live local task");
        catch_unwind(AssertUnwindSafe(|| poll(&wake))).unwrap_or_else(|payload| detached_panic(self.caller, payload))
    }

    fn retire(&self) {
        // Permanently suppress wakes before dropping captures. A callback may
        // itself own a clone of its waker, so waiting for Rc::drop would leak.
        self.queued.set(true);
        self.poll.take();
    }
}

trait Runnable {
    fn poll(self: Pin<&mut Self>) -> Poll<()>;
}

struct FutureTask<F: Future> {
    future: F,
    wake: Arc<TaskWake>,
    // Field order matters: drop the future before notifying the joiner.
    finish: Finish<F::Output>,
}

impl<F: Future> Runnable for FutureTask<F> {
    fn poll(self: Pin<&mut Self>) -> Poll<()> {
        // SAFETY: the task stays pinned until destruction. Project only the
        // future as pinned; no code moves it out, including on cancellation.
        let (future, wake, finish) = unsafe {
            let task = self.get_unchecked_mut();
            (Pin::new_unchecked(&mut task.future), &task.wake, &task.finish)
        };
        if let Finish::Join(state) = finish
            && state.borrow().cancelled
        {
            return Poll::Ready(());
        }
        let result = match catch_unwind(AssertUnwindSafe(|| poll_ready(future, wake))) {
            Ok(Poll::Pending) => return Poll::Pending,
            Ok(Poll::Ready(value)) => Ok(value),
            Err(payload) => match finish {
                Finish::Join(_) => Err(JoinError::Panicked),
                Finish::Detached(caller) => return detached_panic(caller, payload),
            },
        };
        if let Finish::Join(state) = finish {
            state.borrow_mut().result = Some(result);
        }
        Poll::Ready(())
    }
}
struct Scheduler {
    queries: Option<Rc<crate::CompletionQueue>>,
    incoming: RefCell<Vec<(u64, Task)>>,
    ready: RefCell<VecDeque<u64>>,
    parked: Cell<bool>,
    inbox: Arc<Inbox>,
    next_id: Cell<u64>,
    #[cfg(not(target_arch = "wasm32"))]
    checkpoints: CheckpointBudget,
    force_driver_turn: Cell<bool>,
}

#[cfg(not(target_arch = "wasm32"))]
const CHECKPOINT_BUDGET: usize = 32;
#[cfg(not(target_arch = "wasm32"))]
const CHECKPOINT_INTERVAL: Duration = Duration::from_millis(1);

// This clock only controls advisory CPU cooperation. Timer deadlines retain
// std::time::Instant and never enter this counter-derived time domain.
// An overflowing deadline uses the current sample so the next checkpoint yields.
#[cfg(not(target_arch = "wasm32"))]
struct CheckpointBudget {
    clock: quanta::Clock,
    remaining: Cell<usize>,
    observed: Cell<quanta::Instant>,
    deadline: Cell<quanta::Instant>,
}

#[cfg(not(target_arch = "wasm32"))]
impl CheckpointBudget {
    fn new(clock: quanta::Clock) -> Self {
        let now = clock.now();
        Self {
            clock,
            remaining: Cell::new(CHECKPOINT_BUDGET),
            observed: Cell::new(now),
            deadline: Cell::new(now.checked_add(CHECKPOINT_INTERVAL).unwrap_or(now)),
        }
    }

    fn reset(&self) {
        let now = self.clock.now();
        self.remaining.set(CHECKPOINT_BUDGET);
        self.observed.set(now);
        self.deadline.set(now.checked_add(CHECKPOINT_INTERVAL).unwrap_or(now));
    }

    fn take(&self) -> bool {
        let remaining = self.remaining.get();
        if remaining == 0 {
            return false;
        }
        let now = self.clock.now();
        let previous = self.observed.replace(now);
        if now < previous || now >= self.deadline.get() {
            // Unsynchronized counters can move backwards when the OS moves
            // this thread between cores. End this window instead of waiting
            // for the counter to catch up; driver service rebases the next one.
            // https://github.com/metrics-rs/quanta/issues/111
            self.remaining.set(0);
            return false;
        }
        self.remaining.set(remaining - 1);
        true
    }
}

impl Scheduler {
    fn allocate_id(&self) -> u64 {
        assert!(!self.inbox.closed.load(Ordering::Acquire), "runtime is shutting down");
        let id = self.next_id.get();
        self.next_id.set(id.checked_add(1).expect("task ID space exhausted"));
        id
    }

    fn enqueue<F: Future + 'static>(&self, future: F, finish: Finish<F::Output>) {
        let id = self.allocate_id();
        let wake = Arc::new(TaskWake {
            id,
            queued: AtomicBool::new(true),
            inbox: self.inbox.clone(),
        });
        if let Finish::Join(state) = &finish {
            state.borrow_mut().task = Some(wake.clone());
        }
        let task = Box::pin(FutureTask { future, wake, finish });
        self.push(id, Task::Future(task));
    }

    fn push(&self, id: u64, task: Task) {
        self.incoming.borrow_mut().push((id, task));
        // An earlier wake must precede a new task, which could cancel its peer.
        self.import_wakes();
        self.ready.borrow_mut().push_back(id);
    }

    fn has_ready(&self) -> bool {
        !self.ready.borrow().is_empty() || self.inbox.has_ready.load(Ordering::Acquire)
    }

    fn import_wakes(&self) {
        if self.inbox.has_ready.load(Ordering::Acquire) {
            let mut inbox = self.inbox.ready.lock().unwrap();
            self.ready.borrow_mut().append(&mut inbox);
            self.inbox.has_ready.store(false, Ordering::Release);
        }
    }

    fn next_ready(&self) -> Option<u64> {
        // Import even when locals keep waking themselves.
        self.import_wakes();
        self.ready.borrow_mut().pop_front()
    }
}
crate::task_local! { static CURRENT: Rc<Scheduler>; }

pub(crate) fn completion_queue() -> Option<Rc<crate::CompletionQueue>> {
    CURRENT.try_with(|scheduler| scheduler.queries.clone()).flatten()
}

pub(crate) fn checkpoint_should_yield() -> bool {
    CURRENT
        .try_with(|scheduler| {
            // The browser's executor owns the event loop. Give it a turn at
            // every checkpoint instead of sampling a native clock.
            #[cfg(not(target_arch = "wasm32"))]
            if !scheduler.has_ready() && scheduler.checkpoints.take() {
                return false;
            }
            scheduler.force_driver_turn.set(true);
            true
        })
        .unwrap_or(true)
}

pub(crate) struct Runner {
    scheduler: Rc<Scheduler>,
    tasks: BTreeMap<u64, Task>,
    root: Arc<TaskWake>,
}

fn poll_ready<F: Future + ?Sized>(future: Pin<&mut F>, wake: &Arc<TaskWake>) -> Poll<F::Output> {
    // Coalesced wakes publish through `queued` without locking the ready queue.
    // Acquire them as we consume this turn; a wake after the clear can enqueue the next.
    wake.queued.swap(false, Ordering::AcqRel);
    future.poll(&mut Context::from_waker(&waker_ref(wake)))
}

/// Ready slots each queue reserves when the runner starts. Queueing a woken task does not allocate while the
/// queue holds at most this many task IDs, counting the root task the scheduler queue starts with.
const READY_SLOTS: usize = 64;

impl Runner {
    pub(crate) fn new(
        driver: &Rc<crate::driver::Driver>,
        standalone_owner: Option<std::thread::ThreadId>,
        gpu_poll_gap: Duration,
    ) -> Self {
        let inbox = Arc::new(Inbox {
            ready: Mutex::new(VecDeque::with_capacity(READY_SLOTS)),
            has_ready: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            notify: driver.notifier(),
            standalone_owner,
        });
        let scheduler = Rc::new(Scheduler {
            queries: (!gpu_poll_gap.is_zero()).then(|| Rc::new(crate::CompletionQueue::new(gpu_poll_gap))),
            incoming: RefCell::new(Vec::new()),
            ready: RefCell::new({
                let mut ready = VecDeque::with_capacity(READY_SLOTS);
                ready.push_back(0);
                ready
            }),
            parked: Cell::new(false),
            inbox: inbox.clone(),
            next_id: Cell::new(1),
            #[cfg(not(target_arch = "wasm32"))]
            checkpoints: CheckpointBudget::new(quanta::Clock::new()),
            force_driver_turn: Cell::new(false),
        });
        let root = Arc::new(TaskWake {
            id: 0,
            queued: AtomicBool::new(true),
            inbox,
        });
        Self {
            scheduler,
            tasks: BTreeMap::new(),
            root,
        }
    }

    pub(crate) fn enter<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        CURRENT.sync_scope(self.scheduler.clone(), || f(self))
    }

    /// Poll one bounded batch under the caller's installed runtime contexts.
    pub(crate) fn poll<F: Future>(&mut self, mut future: Pin<&mut F>, budget: usize) -> Poll<F::Output> {
        self.scheduler.parked.set(false);
        for _ in 0..budget {
            if let Some(queries) = &self.scheduler.queries {
                queries.poll_due();
            }
            self.tasks.extend(self.scheduler.incoming.borrow_mut().drain(..));
            let Some(id) = self.scheduler.next_ready() else {
                if self.pending_queries() {
                    std::hint::spin_loop();
                    continue;
                }
                break;
            };
            if id == 0 {
                if let Poll::Ready(output) = poll_ready(future.as_mut(), &self.root) {
                    return Poll::Ready(output);
                }
            } else if let Entry::Occupied(mut slot) = self.tasks.entry(id) {
                // Only the runner edits this table; spawns go to `incoming` and wakes queue IDs.
                if slot.get_mut().poll().is_ready() {
                    slot.remove();
                }
            }
            if self.scheduler.force_driver_turn.replace(false) {
                break;
            }
        }
        Poll::Pending
    }

    fn pending_queries(&self) -> bool {
        !self.scheduler.inbox.closed.load(Ordering::Relaxed)
            && self.scheduler.queries.as_ref().is_some_and(|queue| !queue.is_empty())
    }

    pub(crate) fn idle(&self) -> bool {
        let idle = !self.scheduler.has_ready() && !self.pending_queries();
        self.scheduler.parked.set(idle);
        idle
    }

    pub(crate) fn reset_budget(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        self.scheduler.checkpoints.reset();
    }

    pub(crate) fn close(&mut self) {
        self.scheduler.parked.set(false);
        self.scheduler.inbox.closed.store(true, Ordering::Release);
        self.scheduler.inbox.ready.lock().unwrap().clear();
        self.scheduler.inbox.has_ready.store(false, Ordering::Release);
        let incoming = std::mem::take(&mut *self.scheduler.incoming.borrow_mut());
        let tasks = std::mem::take(&mut self.tasks);
        drop((incoming, tasks));
        self.scheduler.ready.borrow_mut().clear();
    }
}
impl Drop for Runner {
    fn drop(&mut self) {
        self.enter(Self::close);
    }
}

pub(crate) fn drive<F: Future>(
    driver: &Rc<crate::driver::Driver>,
    budget: usize,
    gpu_poll_gap: Duration,
    future: F,
) -> F::Output {
    let owner = (driver.backend == crate::Backend::IoUring).then(|| std::thread::current().id());
    let runner = Runner::new(driver, owner, gpu_poll_gap);
    CURRENT.sync_scope(runner.scheduler.clone(), || {
        let mut runner = runner;
        let mut future = std::pin::pin!(future);
        loop {
            if let Poll::Ready(output) = runner.poll(future.as_mut(), budget) {
                return output;
            }
            let wake = waker_ref(&runner.root);
            driver
                .turn(&mut Context::from_waker(&wake), || runner.idle())
                .expect("drive Clumsy I/O and teardown");
            runner.reset_budget();
        }
    })
}

#[cfg(test)]
mod tests;
