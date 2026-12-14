//! Timers driven by the local runtime's event loop.
use std::{
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        Mutex,
        Weak,
        atomic::{
            AtomicBool,
            Ordering,
        },
    },
    task::{
        Context,
        Poll,
        Waker,
    },
    time::Duration,
};

pub use std::time::Instant;

/// A deadline expired before the future completed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Elapsed;
impl std::fmt::Display for Elapsed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("deadline elapsed")
    }
}
impl std::error::Error for Elapsed {}

pub(crate) struct TimerState {
    pub(crate) owner: Weak<polling::Poller>,
    pub(crate) waker: Mutex<Option<Waker>>,
    pub(crate) registered: AtomicBool,
    pub(crate) cancelled: AtomicBool,
}
impl TimerState {
    pub(crate) fn new(owner: &Arc<polling::Poller>) -> Self {
        Self {
            owner: Arc::downgrade(owner),
            waker: Mutex::new(None),
            registered: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
        }
    }

    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        let wake = self.waker.lock().unwrap().take();
        if let Some(owner) = self.owner.upgrade() {
            let _ = owner.notify();
        }
        // Arbitrary notification destructors must run outside the state lock.
        drop(wake);
    }
}

/// A movable timer whose pending polls require an active Clumsy runtime.
///
/// Its notification state is thread-safe; no local resource owner crosses a
/// thread. A pending poll in a different runtime replaces the old registration.
/// Dropping or resetting the timer withdraws its old deadline. It does
/// not start a timer thread, and cannot preempt a long-running future poll.
pub struct Sleep {
    deadline: Instant,
    state: Option<Arc<TimerState>>,
}
impl Sleep {
    pub fn deadline(&self) -> Instant {
        self.deadline
    }

    /// Replace the deadline, including after this timer has completed.
    pub fn reset(self: Pin<&mut Self>, deadline: Instant) {
        let this = self.get_mut();
        if let Some(state) = this.state.take() {
            state.cancel();
        }
        this.deadline = deadline;
    }
}
impl Future for Sleep {
    type Output = ();
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = self.get_mut();
        if Instant::now() >= this.deadline {
            if let Some(state) = this.state.take() {
                state.cancel();
            }
            return Poll::Ready(());
        }
        crate::driver::register_timer(this.deadline, &mut this.state)
            .expect("pending timers require an active clumsy_runtime::run");
        let wake = cx.waker().clone();
        let previous = this.state.as_ref().unwrap().waker.lock().unwrap().replace(wake);
        drop(previous);
        Poll::Pending
    }
}
impl Drop for Sleep {
    fn drop(&mut self) {
        if let Some(state) = self.state.take() {
            state.cancel();
        }
    }
}

pub fn sleep(duration: Duration) -> Sleep {
    sleep_until(Instant::now() + duration)
}

pub fn sleep_until(deadline: Instant) -> Sleep {
    Sleep { deadline, state: None }
}

/// Await a future until the given duration has elapsed.
///
/// Completion wins if both are ready on the same poll. A timeout drops the
/// waiting future; an owned kernel operation can still finish afterwards.
pub async fn timeout<F: Future>(duration: Duration, future: F) -> Result<F::Output, Elapsed> {
    timeout_at(Instant::now() + duration, future).await
}

pub async fn timeout_at<F: Future>(deadline: Instant, future: F) -> Result<F::Output, Elapsed> {
    let mut future = std::pin::pin!(future);
    let mut timer = std::pin::pin!(sleep_until(deadline));
    std::future::poll_fn(|cx| {
        if let Poll::Ready(output) = future.as_mut().poll(cx) {
            return Poll::Ready(Ok(output));
        }
        timer.as_mut().poll(cx).map(|()| Err(Elapsed))
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timer_deadlines_reset_cancel_and_timeout() {
        crate::run(async {
            assert_eq!(timeout(Duration::ZERO, async { 7 }).await, Ok(7));
            assert_eq!(
                timeout(Duration::from_millis(2), std::future::pending::<()>()).await,
                Err(Elapsed)
            );
            let mut timer = Box::pin(sleep(Duration::from_secs(60)));
            std::future::poll_fn(|cx| {
                assert!(timer.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            timer.as_mut().reset(Instant::now() + Duration::from_millis(2));
            timer.await;
            let abandoned = sleep(Duration::from_secs(60));
            drop(abandoned);
        });
    }
    #[test]
    fn timer_notification_is_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<Sleep>();
    }
}
