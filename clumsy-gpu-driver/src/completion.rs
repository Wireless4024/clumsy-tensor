//! Event-point futures with local resource retention and cooperative polling.
//! <https://doc.rust-lang.org/std/future/trait.Future.html>
//! <https://doc.rust-lang.org/std/mem/fn.forget.html>
use crate::{
    CompletionMode,
    Error,
    Event,
    GpuBackend,
    Result,
};
use clumsy_runtime::{
    CompletionQueue,
    CompletionRegistration,
};
use core::{
    future::Future,
    pin::Pin,
    task::{
        Context,
        LocalWaker,
        Poll,
    },
};
use std::{
    cell::RefCell,
    rc::Rc,
};

struct PendingWait {
    started: std::time::Instant,
    reported: bool,
    caller: &'static core::panic::Location<'static>,
}
impl PendingWait {
    #[track_caller]
    fn new() -> Self {
        Self {
            started: std::time::Instant::now(),
            reported: false,
            caller: core::panic::Location::caller(),
        }
    }
    fn report_due(&mut self) -> bool {
        if self.reported || self.started.elapsed() < std::time::Duration::from_secs(30) {
            return false;
        }
        self.reported = true;
        true
    }
    fn report_if_stuck<F>(&mut self) {
        if self.report_due() {
            std::eprintln!(
                "clumsy GPU completion stuck for {:.1}s; submitted at {}; waiting on {}\n{}",
                self.started.elapsed().as_secs_f64(),
                self.caller,
                core::any::type_name::<F>(),
                std::backtrace::Backtrace::force_capture()
            );
        }
    }
}

// This private seam permits deterministic lifecycle tests without fake public
// backends or allowing downstream code to bypass native ownership invariants.
pub(crate) trait Fence: 'static {
    fn query(&self) -> Result<bool>;
    fn wait(&self) -> Result<()>;
    fn drain(&self) -> Result<()>;
    fn record_error(&self, error: Error);
}
// Leave the ordinary, zero-gap fence inline. Only a pending paced completion
// needs a stable event address and waker shared with the scheduler.
enum Held<F: Fence> {
    Inline(F),
    Paced(Rc<Paced<F>>),
}
impl<F: Fence> std::ops::Deref for Held<F> {
    type Target = F;
    fn deref(&self) -> &F {
        match self {
            Self::Inline(f) => f,
            Self::Paced(p) => &p.fence,
        }
    }
}
struct Paced<F: Fence> {
    fence: F,
    wait: RefCell<PendingWait>,
    result: RefCell<Option<Result<()>>>,
    waker: RefCell<Option<LocalWaker>>,
}
impl<F: Fence> Paced<F> {
    fn query_and_wake(&self) -> bool {
        let result = match self.fence.query() {
            Ok(false) => {
                self.wait.borrow_mut().report_if_stuck::<F>();
                return false;
            }
            Ok(true) => Ok(()),
            Err(e) => Err(e),
        };
        self.result.replace(Some(result));
        if let Some(wake) = self.waker.take() {
            wake.wake();
        }
        true
    }
}
struct State<F: Fence, T: 'static> {
    fence: Option<Held<F>>,
    registration: Option<CompletionRegistration>,
    value: Option<T>,
    outcome: Option<Result<()>>,
    delivered: bool,
    mode: CompletionMode,
    pending: Option<PendingWait>,
    retained: Option<Box<dyn core::any::Any>>,
    #[cfg(feature = "fastrace")]
    trace: Option<crate::profiling::transfer::TransferWait>,
}
impl<F: Fence, T: 'static> State<F, T> {
    #[track_caller]
    fn new(fence: F, value: T, mode: CompletionMode) -> Self {
        Self {
            fence: Some(Held::Inline(fence)),
            registration: None,
            value: Some(value),
            outcome: None,
            delivered: false,
            retained: None,
            mode,
            pending: match mode {
                CompletionMode::Cooperative => Some(PendingWait::new()),
                CompletionMode::Blocking => None,
            },
            #[cfg(feature = "fastrace")]
            trace: None,
        }
    }
    #[cfg(any(test, feature = "cuda", feature = "hip"))]
    fn completed(value: T) -> Self {
        Self {
            fence: None,
            registration: None,
            value: Some(value),
            outcome: Some(Ok(())),
            delivered: false,
            retained: None,
            mode: CompletionMode::Blocking,
            pending: None,
            #[cfg(feature = "fastrace")]
            trace: None,
        }
    }
    fn resolve(&mut self, result: Result<()>) -> Result<T> {
        self.outcome = Some(result.clone());
        self.delivered = true;
        #[cfg(feature = "fastrace")]
        if result.is_ok() {
            self.finish_trace("none", None);
        }
        result.map(|()| {
            drop(self.retained.take());
            self.value.take().expect("undelivered completion value")
        })
    }
    #[cfg(feature = "fastrace")]
    fn finish_trace(&mut self, cleanup: &'static str, cleanup_error: Option<&Error>) {
        if let Some(trace) = self.trace.take() {
            let status = match &self.outcome {
                Some(Ok(())) => "completed",
                Some(Err(_)) => "error",
                None => "cancelled",
            };
            let error = self.outcome.as_ref().and_then(|result| result.as_ref().err());
            trace.finish(status, cleanup, error, cleanup_error);
        }
    }
    // A pass may have observed completion (including an error) even if the
    // waiter has not run again. Never replace that result with another query.
    fn disarm(&mut self) {
        self.registration.take();
        if let Some(Held::Paced(p)) = &self.fence {
            p.waker.take();
            if let Some(result) = p.result.take() {
                self.outcome = Some(result);
            }
        }
    }
    fn wait(&mut self) -> Result<T> {
        if self.delivered {
            return Err(Error::Invalid("completion result was already delivered"));
        }
        self.disarm();
        let result = self
            .outcome
            .clone()
            .unwrap_or_else(|| self.fence.as_ref().expect("live fence").wait());
        self.resolve(result)
    }
    fn poll(&mut self, cx: &mut Context<'_>) -> Poll<Result<T>> {
        self.poll_local(cx.local_waker())
    }
    fn poll_local(&mut self, wake: &LocalWaker) -> Poll<Result<T>> {
        if self.delivered {
            return Poll::Ready(Err(Error::Invalid("completion polled after result")));
        }
        if let Some(Held::Paced(p)) = &self.fence {
            if p.result.borrow().is_none() && self.registration.as_ref().is_some_and(|r| r.is_current()) {
                p.waker
                    .borrow_mut()
                    .as_mut()
                    .expect("registered waker")
                    .clone_from(wake);
                return Poll::Pending;
            }
            // A ticket may escape a block_on or move between local executors.
            self.disarm();
        }
        if let Some(result) = self.outcome.clone() {
            return Poll::Ready(self.resolve(result));
        }
        if self.mode == CompletionMode::Blocking {
            return Poll::Ready(self.wait());
        }
        match self.fence.as_ref().expect("live fence").query() {
            Ok(true) => Poll::Ready(self.resolve(Ok(()))),
            Err(error) => Poll::Ready(self.resolve(Err(error))),
            Ok(false) => {
                if let Some(queue) = CompletionQueue::current() {
                    let fence = self.fence.take().unwrap();
                    let p = match fence {
                        Held::Inline(fence) => Rc::new(Paced {
                            fence,
                            wait: RefCell::new(self.pending.take().unwrap()),
                            result: RefCell::default(),
                            waker: RefCell::default(),
                        }),
                        Held::Paced(p) => p,
                    };
                    p.waker.replace(Some(wake.clone()));
                    let probe = p.clone();
                    self.registration = Some(queue.register(move || probe.query_and_wake()));
                    self.fence = Some(Held::Paced(p));
                } else {
                    match self.fence.as_ref().unwrap() {
                        Held::Inline(_) => self.pending.as_mut().unwrap().report_if_stuck::<F>(),
                        Held::Paced(p) => p.wait.borrow_mut().report_if_stuck::<F>(),
                    }
                    wake.wake_by_ref();
                }
                Poll::Pending
            }
        }
    }
}
impl<F: Fence> State<F, ()> {
    fn retain<T: 'static>(mut self, value: T) -> State<F, T> {
        let mut state = State {
            fence: self.fence.take(),
            registration: self.registration.take(),
            value: Some(value),
            outcome: None,
            delivered: self.delivered,
            mode: self.mode,
            pending: None,
            retained: None,
            #[cfg(feature = "fastrace")]
            trace: None,
        };
        state.outcome = self.outcome.take();
        state.pending = self.pending.take();
        state.retained = self.retained.take();
        #[cfg(feature = "fastrace")]
        {
            state.trace = self.trace.take();
        }
        state
    }
}
impl<F: Fence, T: 'static> Drop for State<F, T> {
    fn drop(&mut self) {
        self.retire();
    }
}
impl<F: Fence, T: 'static> State<F, T> {
    // An observation error can precede a successful blocking drain. Keep
    // that proof separate from the result already delivered to the caller.
    fn retire(&mut self) -> bool {
        self.disarm();
        if let Some(fence) = self.fence.take() {
            if !matches!(self.outcome, Some(Ok(()))) {
                if let Err(error) = fence.drain() {
                    #[cfg(feature = "fastrace")]
                    self.finish_trace("retained", Some(&error));
                    // The event and owned payload must survive a failed completion
                    // proof. Nothing here relies on the caller running a destructor.
                    fence.record_error(error);
                    core::mem::forget(self.value.take());
                    core::mem::forget(self.retained.take());
                    core::mem::forget(fence);
                    return false;
                }
                #[cfg(feature = "fastrace")]
                self.finish_trace("drained", None);
            }
            // Release resources only after completion, before the event/context.
            drop(self.value.take());
            drop(self.retained.take());
            drop(fence);
        }
        #[cfg(feature = "fastrace")]
        self.finish_trace("none", None);
        true
    }
}

/// A consumed, recorded event point. Cannot be rerecorded, cloned, sent or shared.
/// The first cooperative poll queries immediately. Pending events normally
/// self-wake; a Clumsy runtime configured with [`clumsy_runtime::RuntimeBuilder::gpu_poll_gap`]
/// instead checks them in shared passes and wakes the task on readiness or error.
/// Neither policy sleeps between queries. After 30 seconds, a pending call logs its
/// submission site and waiting backtrace once; this is not a timeout.
/// Active waiting can consume a CPU core; scheduling other work is executor-dependent.
/// GPU handles and Rc owners stay on the polling thread. Ready completions need
/// no runtime or scheduled wake; the owned runtime drives pending local work.
/// The execution owner's [`CompletionMode::Blocking`] policy instead waits in
/// poll. The policy is fixed when the device is created and does not affect
/// which completion or transfer APIs are available.
///
/// Pending drop drains this event through native completion, not block_on. Native
/// final-owner destruction may additionally wait as in the existing resource API.
/// Forgetting retains the event and any attached payload; it does not cancel work.
/// Event errors never yield a successful payload. Failed cleanup records the error
/// on the device and retains resources whose completion cannot be established.
/// Keep this future outside a selection loop and select on a mutable borrow to
/// handle other work without dropping it. Leaving that owning scope while pending
/// still invokes the blocking drop; selection does not cancel submitted GPU work.
///
/// This fence alone does not invent lifetimes for raw pointers or borrowed DMA.
/// Synchronous upload/readback helpers retain their blocking behavior. The async
/// helpers use owned staging and this completion contract before publishing bytes.
///
/// With `fastrace`, owned transfer submissions attach a `gpu.transfer.wait` host
/// span after submission, when the returned completion handle is instrumented.
/// It measures observation and any existing error/drop cleanup, excluding
/// submission and preparation. Blocking preparation reports its already
/// completed handle immediately. `io.status` is `completed`, `error`, or `cancelled`;
/// cancellation means the waiter was dropped, not that DMA stopped. `io.cleanup`
/// is `none`, `drained`, or `retained`, describing the existing completion proof.
/// `io.backend`, `io.device`, `io.direction`, `io.scope=caller_wait`, and
/// `io.requested_bytes` identify the request. Only success reports
/// `io.completed_bytes`; errors use `io.error`/`io.cleanup_error`. GPU event
/// records have their own independent outcome and duration. No tracing scope
/// adds synchronization or moves buffer ownership to a reporter thread.
///
/// ```compile_fail
/// use clumsy_gpu_driver::{Completion,GpuBackend};
/// fn require_send<T:Send>() {}
/// fn invalid<B:GpuBackend>() {require_send::<Completion<B>>();}
/// ```
/// ```compile_fail
/// use clumsy_gpu_driver::{Completion,GpuBackend};
/// fn require_sync<T:Sync>() {}
/// fn invalid<B:GpuBackend>() {require_sync::<Completion<B>>();}
/// ```
#[must_use = "await, wait, or queue the completion; pending drop blocks"]
pub struct Completion<B: GpuBackend, T: 'static = ()> {
    state: State<Event<B>, T>,
}
// The payload is ordinary owned data, never structurally pinned or projected.
impl<B: GpuBackend, T: 'static> Unpin for Completion<B, T> {}
impl<B: GpuBackend> Completion<B> {
    #[track_caller]
    pub(crate) fn new(event: Event<B>) -> Self {
        let mode = event.completion_mode();
        Self {
            state: State::new(event, (), mode),
        }
    }
    /// Move owned resources into this completion; returned only after success.
    /// 'static excludes borrowed staging whose lifetime could end after forget.
    /// Raw launches must still satisfy their own full pointer/lifetime contract.
    ///
    /// ```compile_fail
    /// use clumsy_gpu_driver::{Completion,GpuBackend};
    /// fn invalid<B:GpuBackend>(fence:Completion<B>,borrowed:&mut [u8]) {
    ///     let _pending=fence.retain(borrowed);
    /// }
    /// ```
    pub fn retain<T: 'static>(self, value: T) -> Completion<B, T> {
        Completion {
            state: self.state.retain(value),
        }
    }
}
impl<B: GpuBackend, T: 'static> Completion<B, T> {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) async fn delivery(mut self, completed: &mut usize, bytes: usize) -> Result<T> {
        let result = (&mut self).await;
        if result.is_ok() || self.state.retire() {
            *completed += bytes;
        }
        result
    }
    /// Keep additional owned permissions/resources through the completion proof.
    /// Successful delivery releases them before returning the result; failed
    /// cleanup retains them with the submitted payload.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) fn keep_alive<R: 'static>(mut self, value: R) -> Self {
        self.state.retained = Some(Box::new((self.state.retained.take(), value)));
        self
    }
    #[cfg(all(feature = "fastrace", any(feature = "cuda", feature = "hip")))]
    pub(crate) fn trace_transfer(mut self, stream: &crate::Stream<B>, direction: &'static str, bytes: usize) -> Self {
        self.state.trace = crate::profiling::transfer::TransferWait::new(
            B::BACKEND.name(),
            stream.context().ordinal(),
            direction,
            bytes,
        );
        // Blocking preparation already proved completion. Report that proof
        // now, even if its event-free return value is never polled.
        if matches!(self.state.outcome, Some(Ok(()))) {
            self.state.finish_trace("none", None);
        }
        self
    }
    // Blocking transfer preparation already proved completion. Preserve the
    // common return type without creating a redundant event or scheduling a wake.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) fn completed(value: T) -> Self {
        Self {
            state: State::completed(value),
        }
    }
    /// Explicit native blocking wait. Available in either completion mode. Async
    /// consumers await the same Completion type; no recursive executor is used.
    pub fn wait(mut self) -> Result<T> {
        self.state.wait()
    }
    /// Detach completion cleanup onto the owned local runtime. Beginning native
    /// capture on this stream finishes outstanding cleanup before capture. Errors
    /// are recorded on the device. Runtime shutdown retains the ordinary
    /// pending-drop drain, so it cannot abandon live DMA resources.
    /// Panics outside the owned runtime, as [`clumsy_runtime::spawn_local_detached`] does.
    #[track_caller]
    pub fn queue(self) {
        let task = Rc::new(Cleanup(RefCell::new(None)));
        if let Some(fence) = &self.state.fence {
            let weak = Rc::downgrade(&task);
            fence.track_cleanup(weak);
        }
        task.0.replace(Some(self.state));
        task.spawn();
    }
}

// Either the scheduler or the stream's capture boundary finishes the ticket.
// Take it out before releasing the payload, whose destructor may use the stream.
struct Cleanup<F: Fence, T: 'static>(RefCell<Option<State<F, T>>>);
impl<F: Fence, T: 'static> Cleanup<F, T> {
    #[track_caller]
    fn spawn(self: Rc<Self>) {
        clumsy_runtime::spawn_local_detached(move |wake| self.poll(wake));
    }

    fn poll(&self, wake: &LocalWaker) -> Poll<()> {
        let result = {
            let mut ticket = self.0.borrow_mut();
            let Some(state) = ticket.as_mut() else {
                return Poll::Ready(());
            };
            core::task::ready!(state.poll_local(wake))
        };
        let state = self.0.take().expect("polled cleanup");
        state.release(result);
        Poll::Ready(())
    }
}
impl<F: Fence, T: 'static> crate::resource::QueuedCleanup for Cleanup<F, T> {
    fn finish(&self) {
        if let Some(mut state) = self.0.take() {
            // Waiting disarms paced queries. Wake their parked task so it can
            // retire even though the scheduler will no longer query this event.
            if let Some(Held::Paced(p)) = &state.fence
                && let Some(waker) = p.waker.take()
            {
                waker.wake();
            }
            let result = state.wait();
            state.release(result);
        }
    }
}
impl<F: Fence, T: 'static> State<F, T> {
    fn release(self, result: Result<T>) {
        if let Err(error) = result
            && let Some(fence) = &self.fence
        {
            fence.record_error(error);
        }
    }
}
impl<B: GpuBackend, T: 'static> Future for Completion<B, T> {
    type Output = Result<T>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.get_mut().state.poll(cx)
    }
}
#[cfg(test)]
mod tests;
