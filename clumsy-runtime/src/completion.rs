//! Cooperative repolling for local host completion.
use std::{
    cell::{
        Cell,
        RefCell,
    },
    rc::{
        Rc,
        Weak,
    },
    task::Context,
    time::{
        Duration,
        Instant,
    },
};

/// A shared cadence for native event queries in one runtime invocation.
/// The queue does not own GPU resources. Dropping the registration cancels a
/// probe, not the device work to which it refers.
pub struct CompletionQueue {
    entries: RefCell<Vec<Weak<dyn Fn() -> bool>>>,
    gap: Duration,
    last: Cell<Instant>,
}
/// Unregister on drop, including when a waiting future is cancelled.
pub struct CompletionRegistration {
    queue: Weak<CompletionQueue>,
    entry: Rc<dyn Fn() -> bool>,
}
impl CompletionRegistration {
    /// A future may be polled again under another (or no) runtime.
    pub fn is_current(&self) -> bool {
        CompletionQueue::current().is_some_and(|q| self.queue.as_ptr() == Rc::as_ptr(&q))
    }
}
impl Drop for CompletionRegistration {
    fn drop(&mut self) {
        if let Some(queue) = self.queue.upgrade() {
            let slot = Rc::downgrade(&self.entry);
            queue.entries.borrow_mut().retain(|entry| !entry.ptr_eq(&slot));
        }
    }
}
impl CompletionQueue {
    pub(crate) fn new(gap: Duration) -> Self {
        Self {
            entries: RefCell::default(),
            gap,
            last: Cell::new(Instant::now()),
        }
    }
    /// None outside Clumsy and for the default zero-gap policy.
    pub fn current() -> Option<Rc<Self>> {
        crate::task::completion_queue()
    }
    /// Register after the first pending query. Each pass calls `probe` once.
    /// On readiness or error, publish the result, wake the task and return true.
    pub fn register(self: &Rc<Self>, probe: impl Fn() -> bool + 'static) -> CompletionRegistration {
        let entry: Rc<dyn Fn() -> bool> = Rc::new(probe);
        let mut entries = self.entries.borrow_mut();
        if entries.is_empty() {
            self.last.set(Instant::now());
        }
        entries.push(Rc::downgrade(&entry));
        CompletionRegistration {
            queue: Rc::downgrade(self),
            entry,
        }
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.borrow().is_empty()
    }
    pub(crate) fn poll_due(&self) {
        if self.is_empty() || self.last.get().elapsed() < self.gap {
            return;
        }
        // No registry borrow crosses a query or wake. New registrations start
        // in the next pass; cancellation also invalidates an in-flight weak slot.
        let mut batch = self.entries.take();
        batch.retain(|entry| entry.upgrade().is_some_and(|query| !query()));
        let mut entries = self.entries.borrow_mut();
        batch.append(&mut entries);
        *entries = batch;
        self.last.set(Instant::now());
    }
}

/// A cooperative wake adapter, not a GPU resource owner.
///
/// After checking completion, call [`Self::arm`] before returning Pending.
/// Every poll must check completion again before arming. The executor schedules
/// another poll without a timer, calibration, polling limit or timeout. This
/// active waiting can consume a CPU core when no other work is runnable.
///
/// Scheduling follows [`crate::yield_now`]. Clumsy's ready queue gives peers,
/// I/O and timers a chance to progress between polling batches. No GPU resource
/// owner crosses a thread; a queued wake may outlive this adapter.
#[derive(Default)]
pub struct CompletionWake;
impl CompletionWake {
    /// Arrange another executor poll through the current task's waker.
    /// Ready completions need neither a runtime nor a scheduled wake.
    pub fn arm(&mut self, cx: &mut Context<'_>) {
        crate::cooperative::defer(cx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        future::poll_fn,
        task::Poll,
    };

    async fn repeat() {
        let mut wake = CompletionWake;
        let mut polls = 0;
        poll_fn(|cx| {
            polls += 1;
            if polls == 4 {
                return Poll::Ready(());
            }
            wake.arm(cx);
            Poll::Pending
        })
        .await;
        // Dropping the adapter does not wait for an already queued wake.
        poll_fn(|cx| {
            wake.arm(cx);
            Poll::Ready(())
        })
        .await;
    }

    #[test]
    fn wakes_repeatedly_and_cancels() {
        crate::run(repeat());
    }

    #[test]
    fn idle_nested_runtime_drives_shared_spaced_passes() {
        let gap = Duration::from_micros(100);
        let mut runtime = crate::Runtime::builder()
            .gpu_poll_gap(gap)
            .task_budget(1)
            .build()
            .unwrap();
        let visits = Rc::new(RefCell::new(Vec::new()));
        crate::run(runtime.nested(async {
            let mut registrations = None;
            poll_fn(|cx| {
                if registrations.is_none() {
                    let queue = CompletionQueue::current().unwrap();
                    registrations = Some([0, 1].map(|id| {
                        let visits = visits.clone();
                        let wake = cx.waker().clone();
                        queue.register(move || {
                            let mut visits = visits.borrow_mut();
                            visits.push((id, Instant::now()));
                            if visits.len() == 4 {
                                wake.wake_by_ref();
                            }
                            visits.len() > 2
                        })
                    }));
                }
                if visits.borrow().len() == 4 {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
            .await;
        }));
        let visits = visits.borrow();
        let [(0, _), (1, end), (0, next), (1, _)] = visits[..] else {
            panic!("expected one query per event in each of two passes");
        };
        assert!(next.duration_since(end) >= gap);
    }
}
