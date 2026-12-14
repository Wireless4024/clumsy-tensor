//! Runtime-independent synchronization for tasks on one thread.

use smallvec::SmallVec;
use std::{
    cell::RefCell,
    future::poll_fn,
    rc::Rc,
    task::{
        Poll,
        Waker,
    },
};
pub(crate) mod pool;

/// A fixed-capacity semaphore for local tasks.
///
/// Acquisitions share capacity through `Rc`/`RefCell`; both the semaphore and its
/// owned permits are `!Send`/`!Sync`. It needs no runtime. Waiting acquisitions
/// receive permits in registration order, reserving capacity before notification
/// so a newly polled task cannot overtake a queued waiter.
/// Cancelling an acquisition does not consume capacity or strand a notification.
pub struct LocalSemaphore {
    inner: Rc<Inner>,
}
struct Inner {
    state: RefCell<State>,
}
struct State {
    available: usize,
    waiters: SmallVec<[Waiter; 4]>,
    order: SmallVec<[usize; 4]>,
}
enum Waiter {
    Vacant,
    Waiting(Waker),
    // Keep the registration reserved until its future is polled or dropped.
    Notified,
}

impl Inner {
    fn wake_one(&self) {
        let waker = {
            let mut state = self.state.borrow_mut();
            if state.available == 0 || state.order.is_empty() {
                return;
            }
            let index = state.order.remove(0);
            let Waiter::Waiting(waker) = std::mem::replace(&mut state.waiters[index], Waiter::Notified) else {
                unreachable!()
            };
            state.available -= 1;
            waker
        };
        // Executor callbacks may drop futures and reenter the semaphore.
        waker.wake();
    }
}
impl LocalSemaphore {
    /// Create a semaphore with all `capacity` permits available.
    ///
    /// # Panics
    ///
    /// Panics if `capacity` is zero.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "semaphore capacity must be nonzero");
        Self {
            inner: Rc::new(Inner {
                state: RefCell::new(State {
                    available: capacity,
                    waiters: SmallVec::new(),
                    order: SmallVec::new(),
                }),
            }),
        }
    }

    /// Wait for one permit, returning it to the semaphore when dropped.
    ///
    /// The returned permit owns its state and may outlive this semaphore handle.
    pub async fn acquire(&self) -> OwnedPermit {
        let mut registration = Registration {
            inner: &self.inner,
            index: None,
        };
        poll_fn(|cx| {
            let waker = cx.waker().clone();
            let mut state = self.inner.state.borrow_mut();
            if let Some(index) = registration.index
                && matches!(state.waiters[index], Waiter::Notified)
            {
                state.waiters[index] = Waiter::Vacant;
                registration.index = None;
                return Poll::Ready(OwnedPermit {
                    inner: self.inner.clone(),
                });
            }
            if state.available > 0 {
                state.available -= 1;
                return Poll::Ready(OwnedPermit {
                    inner: self.inner.clone(),
                });
            }
            let index = *registration.index.get_or_insert_with(|| {
                let index = state
                    .waiters
                    .iter()
                    .position(|waiter| matches!(waiter, Waiter::Vacant))
                    .unwrap_or_else(|| {
                        state.waiters.push(Waiter::Vacant);
                        state.waiters.len() - 1
                    });
                state.order.push(index);
                index
            });
            let old = std::mem::replace(&mut state.waiters[index], Waiter::Waiting(waker));
            drop(state);
            drop(old);
            Poll::Pending
        })
        .await
    }
    /// Take an available permit without registering a waiter.
    pub fn try_acquire(&self) -> Option<OwnedPermit> {
        let mut state = self.inner.state.borrow_mut();
        if state.available == 0 {
            return None;
        }
        state.available -= 1;
        Some(OwnedPermit {
            inner: self.inner.clone(),
        })
    }
}

struct Registration<'a> {
    inner: &'a Inner,
    index: Option<usize>,
}
impl Drop for Registration<'_> {
    fn drop(&mut self) {
        if let Some(index) = self.index {
            let old = {
                let mut state = self.inner.state.borrow_mut();
                let old = std::mem::replace(&mut state.waiters[index], Waiter::Vacant);
                if matches!(old, Waiter::Notified) {
                    state.available += 1;
                } else {
                    state.order.retain(|waiting| *waiting != index);
                }
                old
            };
            drop(old);
            // A cancelled notified acquisition returns its reserved capacity.
            self.inner.wake_one();
        }
    }
}

/// One owned permit from a [`LocalSemaphore`], released on drop.
///
/// Keep it alive for the entire operation whose concurrency it bounds, including
/// backend work that may outlive the future which submitted it.
#[must_use = "dropping the permit releases its capacity"]
pub struct OwnedPermit {
    inner: Rc<Inner>,
}
impl Drop for OwnedPermit {
    fn drop(&mut self) {
        self.inner.state.borrow_mut().available += 1;
        self.inner.wake_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::FutureExt;
    use std::{
        future::Future,
        pin::Pin,
        sync::{
            Arc,
            atomic::{
                AtomicUsize,
                Ordering,
            },
        },
        task::{
            Context,
            Wake,
        },
    };

    #[test]
    fn permits_bound_concurrency_and_outlive_the_semaphore() {
        let semaphore = LocalSemaphore::new(2);
        let first = semaphore.acquire().now_or_never().unwrap();
        let second = semaphore.acquire().now_or_never().unwrap();
        assert!(semaphore.acquire().now_or_never().is_none());
        drop(first);
        let first = semaphore.acquire().now_or_never().unwrap();
        assert!(semaphore.acquire().now_or_never().is_none());
        drop(semaphore);
        drop((first, second));
    }

    #[derive(Default)]
    struct WakeCount(AtomicUsize);
    impl Wake for WakeCount {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn poll_pending(future: Pin<&mut impl Future>, count: &Arc<WakeCount>) {
        let waker = Waker::from(count.clone());
        assert!(future.poll(&mut Context::from_waker(&waker)).is_pending());
    }

    #[test]
    fn waiter_cancellation_and_waker_replacement_preserve_progress() {
        let semaphore = LocalSemaphore::new(2);
        let first = semaphore.acquire().now_or_never().unwrap();
        let second = semaphore.acquire().now_or_never().unwrap();
        let cancelled = Arc::new(WakeCount::default());
        let old = Arc::new(WakeCount::default());
        let updated = Arc::new(WakeCount::default());
        let next = Arc::new(WakeCount::default());
        let last = Arc::new(WakeCount::default());
        let mut a = Box::pin(semaphore.acquire());
        let mut b = Box::pin(semaphore.acquire());
        let mut c = Box::pin(semaphore.acquire());
        let mut d = Box::pin(semaphore.acquire());
        let mut extra = Box::pin(semaphore.acquire());
        poll_pending(a.as_mut(), &cancelled);
        poll_pending(b.as_mut(), &old);
        poll_pending(b.as_mut(), &updated);
        poll_pending(c.as_mut(), &next);
        poll_pending(d.as_mut(), &last);
        // Spill beyond inline storage, then cancel waiters at both ends.
        poll_pending(extra.as_mut(), &cancelled);
        drop(a);
        drop(extra);
        drop(first);
        assert_eq!(cancelled.0.load(Ordering::Relaxed), 0);
        assert_eq!(old.0.load(Ordering::Relaxed), 0);
        assert_eq!(updated.0.load(Ordering::Relaxed), 1);
        assert_eq!(next.0.load(Ordering::Relaxed), 0);
        // Separate returns must notify separate waiters, even before either polls.
        drop(second);
        assert_eq!(next.0.load(Ordering::Relaxed), 1);
        assert_eq!(last.0.load(Ordering::Relaxed), 0);
        // A notified future can be cancelled without consuming available capacity.
        drop(b);
        assert_eq!(last.0.load(Ordering::Relaxed), 1);
        let _first = c.now_or_never().unwrap();
        let _second = d.now_or_never().unwrap();
        assert!(semaphore.acquire().now_or_never().is_none());
    }

    #[test]
    fn queued_waiters_keep_order_across_cancellation_and_slot_reuse() {
        let semaphore = LocalSemaphore::new(1);
        let held = semaphore.try_acquire().unwrap();
        let count = Arc::new(WakeCount::default());
        let mut cancelled = Box::pin(semaphore.acquire());
        let mut first = Box::pin(semaphore.acquire());
        poll_pending(cancelled.as_mut(), &count);
        poll_pending(first.as_mut(), &count);
        drop(cancelled);
        let mut later = Box::pin(semaphore.acquire());
        poll_pending(later.as_mut(), &count);
        drop(held);
        assert!(semaphore.try_acquire().is_none());
        assert!(semaphore.acquire().now_or_never().is_none());
        poll_pending(later.as_mut(), &count);
        let held = first.now_or_never().unwrap();
        drop(held);
        assert!(semaphore.try_acquire().is_none());
        let held = later.now_or_never().unwrap();
        drop(held);
        assert!(semaphore.try_acquire().is_some());
    }
}
