//! The only thread-shared state for an embedded event loop. The helper waits for
//! OS events; local driver state, user futures and buffer owners never enter it.
use polling::{
    Event,
    Events,
    Poller,
};
use std::{
    io,
    sync::{
        Arc,
        Condvar,
        Mutex,
    },
    task::{
        Context,
        Waker,
    },
    thread::{
        self,
        JoinHandle,
    },
    time::Instant,
};

#[derive(Default)]
struct State {
    stopped: bool,
    waiting: bool,
    deadline: Option<Instant>,
    request: Option<Option<Instant>>,
    completed: Option<io::Result<Vec<Event>>>,
    waker: Option<Waker>,
}
#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

pub(crate) struct Waiter {
    poller: Arc<Poller>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}
impl Waiter {
    /// `cpus` confines the helper; without them it inherits its spawner's mask.
    pub(crate) fn new(poller: Arc<Poller>, cpus: Option<crate::topology::CpuSet>) -> io::Result<Self> {
        let shared = Arc::new(Shared::default());
        let worker_shared = shared.clone();
        let worker_poller = poller.clone();
        let thread = thread::Builder::new().name("clumsy-events".into()).spawn(move || {
            // Best effort: the helper only sleeps, so a refused mask costs placement, not correctness.
            if let Some(cpus) = cpus {
                crate::blocking::keep_ambient_rayon_wide();
                let _ = cpus.pin_current_thread();
            }
            let mut events = Events::new();
            loop {
                let deadline = {
                    let mut state = worker_shared.state.lock().unwrap();
                    while state.request.is_none() && !state.stopped {
                        state = worker_shared.changed.wait(state).unwrap();
                    }
                    if state.stopped {
                        return;
                    }
                    state.request.take().expect("requested wait")
                };
                events.clear();
                let timeout = deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
                let result = match worker_poller.wait(&mut events, timeout) {
                    Ok(_) => Ok(events.iter().collect()),
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => Ok(Vec::new()),
                    Err(error) => Err(error),
                };
                let wake = {
                    let mut state = worker_shared.state.lock().unwrap();
                    if state.stopped {
                        return;
                    }
                    state.waiting = false;
                    // Only one wait is admitted until the owner consumes this
                    // batch. One-shot readiness must never be discarded.
                    state.completed = Some(result);
                    state.waker.take()
                };
                if let Some(wake) = wake {
                    wake.wake();
                }
            }
        })?;
        Ok(Self {
            poller,
            shared,
            thread: Some(thread),
        })
    }

    pub(crate) fn take(&self, cx: &Context<'_>) -> io::Result<Vec<Event>> {
        let (previous, completed) = {
            let mut state = self.shared.state.lock().unwrap();
            let previous = state.waker.replace(cx.waker().clone());
            (previous, state.completed.take())
        };
        drop(previous);
        completed.unwrap_or_else(|| Ok(Vec::new()))
    }

    pub(crate) fn arm(&self, cx: &Context<'_>, deadline: Option<Instant>) -> io::Result<()> {
        let (previous, ready, interrupt) = {
            let mut state = self.shared.state.lock().unwrap();
            let previous = state.waker.replace(cx.waker().clone());
            let ready = state.completed.is_some();
            let mut interrupt = false;
            if !ready {
                if !state.waiting {
                    state.waiting = true;
                    state.deadline = deadline;
                    state.request = Some(deadline);
                    self.shared.changed.notify_one();
                } else if deadline.is_some_and(|new| state.deadline.is_none_or(|old| new < old)) {
                    state.deadline = deadline;
                    if state.request.is_some() {
                        state.request = Some(deadline);
                    } else {
                        // Marked waiting before the OS call: notify also covers
                        // the race where the helper has not entered wait yet.
                        interrupt = true;
                    }
                }
            }
            (previous, ready, interrupt)
        };
        drop(previous);
        if interrupt {
            self.poller.notify()?;
        }
        if ready {
            cx.waker().wake_by_ref();
        }
        Ok(())
    }
}
impl Drop for Waiter {
    fn drop(&mut self) {
        let wake = {
            let mut state = self.shared.state.lock().unwrap();
            state.stopped = true;
            state.waker.take()
        };
        drop(wake);
        self.shared.changed.notify_one();
        let _ = self.poller.notify();
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            eprintln!("clumsy-runtime: event waiter panicked during shutdown");
        }
    }
}
