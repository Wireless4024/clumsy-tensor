//! Event-loop integration. Only notification handles may cross threads.
use crate::Backend;
#[cfg(not(target_arch = "wasm32"))]
use crate::time::TimerState;
#[cfg(not(target_arch = "wasm32"))]
use polling::{
    Event,
    Events,
    Poller,
};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::fd::{
    BorrowedFd,
    RawFd,
};
#[cfg(windows)]
use std::os::windows::io::{
    BorrowedSocket,
    RawSocket,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    io,
    rc::Rc,
    sync::Arc,
    task::{
        Context,
        Wake,
        Waker,
    },
};
#[cfg(not(target_arch = "wasm32"))]
use std::{
    collections::BTreeMap,
    sync::atomic::Ordering,
    time::{
        Duration,
        Instant,
    },
};

#[cfg(unix)]
type RawSource = RawFd;
#[cfg(windows)]
type RawSource = RawSocket;

crate::task_local! { static CURRENT: Rc<Driver>; }

#[derive(Clone, Copy)]
pub(crate) enum Entry {
    Standalone,
    Nested,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub(crate) enum RingWait {
    No,
    #[cfg(target_os = "linux")]
    Idle(Option<Instant>),
}

pub(crate) struct Driver {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) poller: Arc<Poller>,
    #[cfg(target_arch = "wasm32")]
    pub(crate) outer: Arc<futures_util::task::AtomicWaker>,
    pub(crate) backend: Backend,
    pub(crate) fallback_reason: Option<String>,
    /// The runtime's CPUs and pool, when it is a domain.
    pub(crate) domain: Option<crate::Domain>,
    /// Where the file workers and the events waiter run: they would otherwise
    /// inherit whatever mask the event loop has when it starts them.
    pub(crate) helper_cpus: Option<crate::topology::CpuSet>,
    blocking: RefCell<Option<Rc<RefCell<crate::blocking_io::BlockingPool>>>>,
    blocking_workers: usize,
    blocking_capacity: usize,
    #[cfg(target_os = "linux")]
    uring: Option<Rc<RefCell<crate::uring::Uring>>>,
    #[cfg(target_os = "linux")]
    nested_ring_watch: Cell<bool>,
    #[cfg(target_os = "linux")]
    poller_ready: Rc<Cell<bool>>,
    #[cfg(not(target_arch = "wasm32"))]
    readiness: Readiness,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fabric_waits: RefCell<Vec<std::rc::Weak<crate::tagged::CompletionQueue>>>,
    draining: Cell<bool>,
    teardown: RefCell<Option<Rc<crate::teardown::Registry>>>,
}

#[cfg(not(target_arch = "wasm32"))]
struct Readiness {
    sources: RefCell<BTreeMap<usize, Rc<Source>>>,
    next_source: Cell<usize>,
    timers: RefCell<BTreeMap<(Instant, u64), Arc<TimerState>>>,
    next_timer: Cell<u64>,
    events: RefCell<Events>,
}

#[cfg(not(target_arch = "wasm32"))]
struct Source {
    raw: RawSource,
    readers: RefCell<BTreeMap<u64, Waker>>,
    writers: RefCell<BTreeMap<u64, Waker>>,
    next_waiter: Cell<u64>,
}

impl Driver {
    pub(crate) fn new(
        backend: Backend,
        entries: u32,
        blocking_workers: usize,
        blocking_capacity: usize,
        domain: Option<crate::Domain>,
        helper_cpus: Option<crate::topology::CpuSet>,
    ) -> io::Result<Rc<Self>> {
        #[cfg(not(target_arch = "wasm32"))]
        let poller = Arc::new(Poller::new()?);
        #[cfg(target_os = "linux")]
        let mut fallback_reason = None;
        #[cfg(target_os = "linux")]
        let uring = if backend == Backend::Poll {
            None
        } else {
            let ring = crate::uring::Uring::new(entries).and_then(|ring| {
                // Probe nested readiness at construction so Auto can fall back.
                // SAFETY: Driver removes the watch before releasing the ring.
                unsafe { poller.add(ring.as_raw_fd(), Event::readable(0))? };
                Ok(ring)
            });
            match ring {
                Ok(ring) => Some(Rc::new(RefCell::new(ring))),
                Err(error) if backend == Backend::Auto => {
                    fallback_reason = Some(format!("io_uring initialization: {error}"));
                    None
                }
                Err(error) => return Err(error),
            }
        };
        #[cfg(target_os = "linux")]
        let selected = if uring.is_some() {
            Backend::IoUring
        } else {
            Backend::Poll
        };
        #[cfg(not(any(target_os = "linux", target_arch = "wasm32")))]
        let (selected, fallback_reason) = {
            if backend == Backend::IoUring {
                return Err(io::Error::new(io::ErrorKind::Unsupported, "io_uring requires Linux"));
            }
            (
                Backend::Poll,
                (backend == Backend::Auto).then(|| "io_uring requires Linux".into()),
            )
        };
        #[cfg(target_arch = "wasm32")]
        let (selected, fallback_reason) = (Backend::Browser, None);
        #[cfg(not(target_os = "linux"))]
        let _ = (backend, entries);
        Ok(Rc::new(Self {
            #[cfg(not(target_arch = "wasm32"))]
            poller,
            #[cfg(target_arch = "wasm32")]
            outer: Arc::default(),
            backend: selected,
            fallback_reason,
            domain,
            helper_cpus,
            blocking: RefCell::new(None),
            blocking_workers,
            blocking_capacity,
            #[cfg(target_os = "linux")]
            nested_ring_watch: Cell::new(uring.is_some()),
            #[cfg(target_os = "linux")]
            uring,
            #[cfg(target_os = "linux")]
            poller_ready: Rc::default(),
            #[cfg(not(target_arch = "wasm32"))]
            readiness: Readiness {
                sources: RefCell::default(),
                next_source: Cell::new(1),
                timers: RefCell::default(),
                next_timer: Cell::new(0),
                events: RefCell::new(Events::new()),
            },
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            fabric_waits: RefCell::default(),
            draining: Cell::new(false),
            teardown: RefCell::new(None),
        }))
    }

    pub(crate) fn enter<R>(self: &Rc<Self>, f: impl FnOnce() -> R) -> R {
        CURRENT.sync_scope(self.clone(), f)
    }

    pub(crate) fn resume(&self, mode: Entry) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        if let Some(ring) = &self.uring {
            let mut ring = ring.borrow_mut();
            ring.resume()?;
            self.poller_ready.set(false);
            // Never watch the poller from a ring that the same poller watches.
            // Each previous session drained all its SQEs and joined its waiter.
            match mode {
                Entry::Standalone => {
                    if self.nested_ring_watch.get() {
                        delete(&self.poller, ring.as_raw_fd())?;
                        self.nested_ring_watch.set(false);
                    }
                    ring.watch_poller(self.poller.clone(), self.poller_ready.clone())?;
                }
                Entry::Nested => {
                    let event = Event::readable(0);
                    if self.nested_ring_watch.get() {
                        // A cancelled helper may have consumed the last one-shot.
                        modify(&self.poller, ring.as_raw_fd(), event)?;
                    } else {
                        // SAFETY: delete before releasing the Driver's ring.
                        unsafe { self.poller.add(ring.as_raw_fd(), event)? };
                        self.nested_ring_watch.set(true);
                    }
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = mode;
        assert!(self.teardown.borrow().is_none(), "runtime invocation is already active");
        *self.teardown.borrow_mut() = Some(Rc::default());
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Driver {
    fn pump_ring(&self, wakes: &mut Vec<Waker>, wait: RingWait) -> io::Result<bool> {
        #[cfg(target_os = "linux")]
        if let Some(ring) = &self.uring {
            let (result, retired) = {
                let mut ring = ring.borrow_mut();
                let result = ring.turn(wait);
                let retired = ring.take_retired();
                (result, retired)
            };
            // User buffer/permit destructors may reenter runtime APIs.
            drop(retired);
            let pending = {
                let mut ring = ring.borrow_mut();
                ring.reclaim_registrations();
                ring.needs_turn()
            };
            wakes.extend(result?);
            return Ok(pending);
        }
        let _ = (wakes, wait);
        Ok(false)
    }

    fn pump_workers(&self, wakes: &mut Vec<Waker>) {
        let pool = self.blocking.borrow().clone();
        if let Some(pool) = pool {
            let (completed, retired) = {
                let mut pool = pool.borrow_mut();
                (pool.turn(), pool.take_retired())
            };
            drop(retired);
            wakes.extend(completed);
        }
    }

    fn timers(&self, wakes: &mut Vec<Waker>) -> Option<Instant> {
        let now = Instant::now();
        let expired = {
            let mut timers = self.readiness.timers.borrow_mut();
            let keys: Vec<_> = timers
                .iter()
                .filter(|((deadline, _), state)| *deadline <= now || state.cancelled.load(Ordering::Acquire))
                .map(|(key, _)| *key)
                .collect();
            keys.into_iter()
                .filter_map(|key| timers.remove(&key))
                .collect::<Vec<_>>()
        };
        for state in expired {
            state.registered.store(false, Ordering::Release);
            let wake = state.waker.lock().unwrap().take();
            if !state.cancelled.load(Ordering::Acquire) {
                wakes.extend(wake);
            }
        }
        self.readiness
            .timers
            .borrow()
            .first_key_value()
            .map(|((deadline, _), _)| *deadline)
    }

    fn dispatch(&self, events: Vec<Event>, wakes: &mut Vec<Waker>) -> io::Result<()> {
        for event in events {
            if event.key == 0 {
                #[cfg(target_os = "linux")]
                if let Some(ring) = &self.uring {
                    // The nested helper consumed this one-shot. Empty owner
                    // service passes do not disarm it and need no MOD.
                    modify(&self.poller, ring.borrow().as_raw_fd(), Event::readable(0))?;
                }
                continue;
            }
            let source = self.readiness.sources.borrow().get(&event.key).cloned();
            if let Some(source) = source {
                if event.readable {
                    let ready = std::mem::take(&mut *source.readers.borrow_mut());
                    wakes.extend(ready.into_values());
                }
                if event.writable {
                    let ready = std::mem::take(&mut *source.writers.borrow_mut());
                    wakes.extend(ready.into_values());
                }
                let interest = Event::new(
                    event.key,
                    !source.readers.borrow().is_empty(),
                    !source.writers.borrow().is_empty(),
                );
                // An empty interest would still rearm persistent HUP/ERR on
                // epoll. Leave a consumed one-shot source disarmed when idle.
                if interest.readable || interest.writable {
                    modify(&self.poller, source.raw, interest)?;
                }
            }
        }
        Ok(())
    }

    /// Pump local completions without sleeping; a nested session's helper is
    /// the sole consumer of OS readiness.
    pub(crate) fn service(&self, events: Vec<Event>) -> io::Result<Option<Instant>> {
        let mut wakes = Vec::new();
        self.dispatch(events, &mut wakes)?;
        self.pump_workers(&mut wakes);
        let needs_submit = self.pump_ring(&mut wakes, RingWait::No)?;
        let next_timer = self.timers(&mut wakes);
        let notified = !wakes.is_empty();
        if !self.draining.get() {
            for wake in wakes {
                wake.wake();
            }
        }
        // During drain, drop saved task notifications without invoking arbitrary
        // user callbacks. The outer executor is woken by the event waiter itself.
        Ok(if needs_submit || notified {
            Some(Instant::now())
        } else {
            next_timer
        })
    }

    /// Service I/O every scheduler round. An idle round sleeps until a
    /// readiness event, a cross-thread notification, or the nearest timer.
    pub(crate) fn turn(&self, cx: &mut Context<'_>, idle: impl Fn() -> bool) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        if let Some(ring) = &self.uring {
            let mut wakes = Vec::new();
            self.pump_workers(&mut wakes);
            self.poll_teardowns(cx)?;
            let deadline = self.timers(&mut wakes);
            // Check the actual queue after running retired worker destructors.
            // Later off-thread wakes make the monitored poller fd readable.
            let wait = if wakes.is_empty() && idle() && self.prepare_wait() && idle() {
                RingWait::Idle(deadline)
            } else {
                RingWait::No
            };
            self.pump_ring(&mut wakes, wait)?;
            if self.poller_ready.replace(false) {
                self.dispatch(self.poll(Some(Duration::ZERO))?, &mut wakes)?;
                ring.borrow_mut()
                    .watch_poller(self.poller.clone(), self.poller_ready.clone())?;
                self.pump_workers(&mut wakes);
            }
            if deadline.is_some_and(|d| d <= Instant::now()) {
                self.timers(&mut wakes);
            }
            for wake in wakes {
                wake.wake();
            }
            return Ok(());
        }
        let deadline = self.service(Vec::new())?;
        self.poll_teardowns(cx)?;
        let timeout = if idle() && self.prepare_wait() && idle() {
            deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()))
        } else {
            Some(Duration::ZERO)
        };
        self.service(self.poll(timeout)?)?;
        Ok(())
    }

    pub(crate) fn prepare_wait(&self) -> bool {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            let queues = self
                .fabric_waits
                .borrow()
                .iter()
                .filter_map(|q| q.upgrade())
                .collect::<Vec<_>>();
            queues.iter().all(|q| q.prepare_wait())
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            true
        }
    }

    fn poll(&self, timeout: Option<Duration>) -> io::Result<Vec<Event>> {
        let mut events = self.readiness.events.borrow_mut();
        events.clear();
        match self.poller.wait(&mut events, timeout) {
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
        Ok(events.iter().collect())
    }
}

impl Driver {
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn turn(&self, cx: &mut Context<'_>, idle: impl Fn() -> bool) -> io::Result<()> {
        self.poll_teardowns(cx)?;
        if idle() {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "cannot wait for browser events in block_on; await clumsy_runtime::nested instead",
            ));
        }
        Ok(())
    }

    /// Close admission after task futures have been dropped. Completion pumping
    /// remains local and may continue across outer-executor polls.
    pub(crate) fn begin_shutdown(&self) {
        if self.draining.replace(true) {
            return;
        }
        #[cfg(target_arch = "wasm32")]
        self.outer.take();
        #[cfg(not(target_arch = "wasm32"))]
        self.clear_readiness();
        if let Some(pool) = self.blocking.borrow().as_ref() {
            pool.borrow_mut().begin_shutdown();
        }
        #[cfg(target_os = "linux")]
        if let Some(ring) = &self.uring {
            ring.borrow_mut().begin_shutdown();
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn clear_readiness(&self) {
        let timers = std::mem::take(&mut *self.readiness.timers.borrow_mut());
        for (_, state) in timers {
            state.registered.store(false, Ordering::Release);
            let wake = state.waker.lock().unwrap().take();
            drop(wake);
        }
        let sources = self.readiness.sources.borrow().values().cloned().collect::<Vec<_>>();
        for source in sources {
            let readers = std::mem::take(&mut *source.readers.borrow_mut());
            let writers = std::mem::take(&mut *source.writers.borrow_mut());
            drop((readers, writers));
        }
    }

    pub(crate) fn is_drained(&self) -> bool {
        if self
            .teardown
            .borrow()
            .as_ref()
            .is_some_and(|registry| !registry.is_empty())
        {
            return false;
        }
        if self
            .blocking
            .borrow()
            .as_ref()
            .is_some_and(|pool| !pool.borrow().is_drained())
        {
            return false;
        }
        #[cfg(target_os = "linux")]
        if self.uring.as_ref().is_some_and(|ring| !ring.borrow().is_drained()) {
            return false;
        }
        true
    }

    pub(crate) fn poll_teardowns(&self, cx: &mut Context<'_>) -> io::Result<()> {
        let registry = self.teardown.borrow().clone();
        registry.map_or(Ok(()), |registry| registry.poll(cx, self.draining.get()))
    }

    /// Blocking safety barrier for synchronous entry and cancellation. Embedded
    /// normal completion calls this only after all accepted I/O is terminal;
    /// worker joins then wait only for thread epilogues and scheduling.
    pub(crate) fn shutdown(&self) -> io::Result<()> {
        self.begin_shutdown();
        struct Reset<'a>(&'a Cell<bool>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.set(false);
            }
        }
        let _reset = Reset(&self.draining);
        let mut error = None;
        let pool = self.blocking.borrow_mut().take();
        if let Some(pool) = pool {
            let (result, retired) = {
                let mut pool = pool.borrow_mut();
                let result = pool.shutdown();
                (result, pool.take_retired())
            };
            drop(retired);
            if let Err(failure) = result {
                error.get_or_insert(failure);
            }
        }
        #[cfg(target_os = "linux")]
        if let Some(ring) = &self.uring {
            let (result, retired) = {
                let mut ring = ring.borrow_mut();
                let result = ring.shutdown();
                (result, ring.take_retired())
            };
            drop(retired);
            ring.borrow_mut().reclaim_registrations();
            if let Err(failure) = result {
                error.get_or_insert(failure);
            }
        }
        // Keep registration open while I/O owners and cleanup destructors run.
        // Finish to a fixed point before retiring this invocation's registry.
        let registry = self.teardown.borrow().clone();
        if let Some(registry) = registry
            && let Err(failure) = registry.finish_blocking()
        {
            error.get_or_insert(failure);
        }
        let retired = self.teardown.borrow_mut().take();
        drop(retired);
        error.map_or(Ok(()), Err)
    }
}

/// The domain of the runtime the calling thread has entered.
pub(crate) fn domain() -> Option<crate::Domain> {
    CURRENT.try_with(|driver| driver.domain.clone()).flatten()
}

pub(crate) fn teardown_registry() -> Option<Rc<crate::teardown::Registry>> {
    CURRENT.try_with(|driver| driver.teardown.borrow().clone()).flatten()
}
impl Drop for Driver {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.nested_ring_watch.get()
            && let Some(ring) = &self.uring
        {
            let _ = delete(&self.poller, ring.borrow().as_raw_fd());
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn uring() -> Option<Rc<RefCell<crate::uring::Uring>>> {
    CURRENT
        .try_with(|driver| {
            if driver.draining.get() {
                None
            } else {
                driver.uring.clone()
            }
        })
        .flatten()
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn register_timer(deadline: Instant, state: &mut Option<Arc<TimerState>>) -> io::Result<()> {
    CURRENT
        .try_with(|driver| {
            if driver.draining.get() {
                return Err(io::Error::other("runtime is shutting down"));
            }
            let owner = Arc::downgrade(&driver.poller);
            if !state.as_ref().is_some_and(|state| state.owner.ptr_eq(&owner)) {
                if let Some(previous) = state.take() {
                    previous.cancel();
                }
                // Each runtime gets a separate notification state. Expiry or
                // shutdown in an old runtime cannot consume the new waker.
                *state = Some(Arc::new(TimerState::new(&driver.poller)));
            }
            let state = state.as_ref().unwrap();
            if state.registered.load(Ordering::Acquire) {
                return Ok(());
            }
            let id = driver.readiness.next_timer.get();
            let next = id
                .checked_add(1)
                .ok_or_else(|| io::Error::other("timer ID space exhausted"))?;
            driver.readiness.next_timer.set(next);
            if !state.registered.swap(true, Ordering::AcqRel) {
                driver
                    .readiness
                    .timers
                    .borrow_mut()
                    .insert((deadline, id), state.clone());
            }
            Ok(())
        })
        .unwrap_or_else(|| Err(io::Error::other("no active Clumsy runtime")))
}

/// The only part of the event loop that an ordinary task waker may retain.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct Notify(Arc<Poller>);
#[cfg(target_arch = "wasm32")]
pub(crate) struct Notify(Arc<futures_util::task::AtomicWaker>);

impl Driver {
    pub(crate) fn notifier(&self) -> Notify {
        #[cfg(not(target_arch = "wasm32"))]
        return Notify(self.poller.clone());
        #[cfg(target_arch = "wasm32")]
        Notify(self.outer.clone())
    }
}

impl Notify {
    pub(crate) fn signal(&self) -> io::Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        return self.0.notify();
        #[cfg(target_arch = "wasm32")]
        {
            self.0.wake();
            Ok(())
        }
    }
}
impl Wake for Notify {
    fn wake(self: Arc<Self>) {
        let _ = self.signal();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        let _ = self.signal();
    }
}

pub(crate) fn blocking() -> io::Result<Rc<RefCell<crate::blocking_io::BlockingPool>>> {
    if cfg!(target_arch = "wasm32") {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "no blocking workers in the browser",
        ));
    }
    CURRENT
        .try_with(|driver| {
            if driver.draining.get() {
                return Err(io::Error::other("runtime is shutting down"));
            }
            let existing = driver.blocking.borrow().clone();
            if let Some(pool) = existing {
                return Ok(pool);
            }
            let notify = Waker::from(Arc::new(driver.notifier()));
            let pool = Rc::new(RefCell::new(crate::blocking_io::BlockingPool::new(
                driver.blocking_workers,
                driver.blocking_capacity,
                notify,
                driver.helper_cpus.clone(),
            )?));
            *driver.blocking.borrow_mut() = Some(pool.clone());
            Ok(pool)
        })
        .unwrap_or_else(|| Err(io::Error::other("asynchronous files require an active Clumsy runtime")))
}

#[cfg(not(target_arch = "wasm32"))]
/// A local, one-shot readiness registration. The source owner must outlive
/// this value, including its destructor; it must not change/reuse the fd.
pub(crate) struct Registration {
    driver: Rc<Driver>,
    source: Rc<Source>,
    id: usize,
}
#[cfg(not(target_arch = "wasm32"))]
impl Registration {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub(crate) fn watch_fabric(&self, q: std::rc::Weak<crate::tagged::CompletionQueue>) {
        let mut waits = self.driver.fabric_waits.borrow_mut();
        waits.retain(|w| w.strong_count() != 0);
        waits.push(q);
    }
    #[cfg(target_os = "linux")]
    pub(crate) fn socket_ring(&self, code: u8) -> Option<crate::uring::socket::Ring> {
        let current = uring()?;
        self.driver
            .uring
            .as_ref()
            .filter(|owner| Rc::ptr_eq(owner, &current) && current.borrow().supports_socket(code))?;
        Some(current)
    }
    /// # Safety
    /// Keep the registered source alive until this value has been dropped.
    pub(crate) unsafe fn new(source: impl polling::AsRawSource) -> io::Result<Self> {
        let driver = CURRENT
            .try_with(Clone::clone)
            .ok_or_else(|| io::Error::other("readiness requires an active Clumsy runtime"))?;
        if driver.draining.get() {
            return Err(io::Error::other("runtime is shutting down"));
        }
        let id = driver.readiness.next_source.get();
        let next = id
            .checked_add(1)
            .filter(|id| *id < usize::MAX)
            .ok_or_else(|| io::Error::other("readiness ID space exhausted"))?;
        let raw = source.raw();
        // The caller owns source until Registration::drop deletes it.
        unsafe {
            driver.poller.add(source, Event::none(id))?;
        }
        driver.readiness.next_source.set(next);
        let source = Rc::new(Source {
            raw,
            readers: RefCell::new(BTreeMap::new()),
            writers: RefCell::new(BTreeMap::new()),
            next_waiter: Cell::new(0),
        });
        driver.readiness.sources.borrow_mut().insert(id, source.clone());
        Ok(Self { driver, source, id })
    }

    fn register(&self, cx: &mut Context<'_>, readable: bool, slot: &Cell<Option<u64>>) -> io::Result<()> {
        if self.driver.draining.get()
            || !CURRENT
                .try_with(|driver| Rc::ptr_eq(driver, &self.driver))
                .unwrap_or(false)
        {
            return Err(io::Error::other(
                "I/O source must be polled in its owning Clumsy runtime",
            ));
        }
        let id = match slot.get() {
            Some(id) => id,
            None => {
                let id = self.source.next_waiter.get();
                let next = id
                    .checked_add(1)
                    .ok_or_else(|| io::Error::other("readiness waiter ID space exhausted"))?;
                self.source.next_waiter.set(next);
                slot.set(Some(id));
                id
            }
        };
        let wake = cx.waker().clone();
        let previous = if readable {
            self.source.readers.borrow_mut().insert(id, wake)
        } else {
            self.source.writers.borrow_mut().insert(id, wake)
        };
        let result = modify(
            &self.driver.poller,
            self.source.raw,
            Event::new(
                self.id,
                !self.source.readers.borrow().is_empty(),
                !self.source.writers.borrow().is_empty(),
            ),
        );
        // Notification callbacks may reenter the runtime.
        drop(previous);
        result
    }

    pub(crate) fn register_read(&self, cx: &mut Context<'_>, slot: &Cell<Option<u64>>) -> io::Result<()> {
        self.register(cx, true, slot)
    }
    pub(crate) fn register_write(&self, cx: &mut Context<'_>, slot: &Cell<Option<u64>>) -> io::Result<()> {
        self.register(cx, false, slot)
    }
    pub(crate) fn clear_read(&self, slot: &Cell<Option<u64>>) {
        let removed = slot.take().and_then(|id| self.source.readers.borrow_mut().remove(&id));
        drop(removed);
    }
    pub(crate) fn clear_write(&self, slot: &Cell<Option<u64>>) {
        let removed = slot.take().and_then(|id| self.source.writers.borrow_mut().remove(&id));
        drop(removed);
    }
}
#[cfg(not(target_arch = "wasm32"))]
impl Drop for Registration {
    fn drop(&mut self) {
        let _ = delete(&self.driver.poller, self.source.raw);
        let removed = self.driver.readiness.sources.borrow_mut().remove(&self.id);
        drop(removed);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn modify(poller: &Poller, raw: RawSource, event: Event) -> io::Result<()> {
    #[cfg(unix)]
    let borrowed = unsafe { BorrowedFd::borrow_raw(raw) };
    #[cfg(windows)]
    let borrowed = unsafe { BorrowedSocket::borrow_raw(raw) };
    poller.modify(borrowed, event)
}
#[cfg(not(target_arch = "wasm32"))]
fn delete(poller: &Poller, raw: RawSource) -> io::Result<()> {
    #[cfg(unix)]
    let borrowed = unsafe { BorrowedFd::borrow_raw(raw) };
    #[cfg(windows)]
    let borrowed = unsafe { BorrowedSocket::borrow_raw(raw) };
    poller.delete(borrowed)
}
