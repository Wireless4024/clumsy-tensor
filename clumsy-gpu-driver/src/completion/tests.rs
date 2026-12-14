use super::*;
use std::{
    cell::Cell,
    rc::Rc,
    task::Waker,
};

#[derive(Default)]
struct Probe {
    ready: Cell<bool>,
    queries: Cell<usize>,
    waits: Cell<usize>,
    drains: Cell<usize>,
    released: Cell<usize>,
    recorded: Cell<usize>,
    fail: Cell<bool>,
}
struct TestFence(Rc<Probe>);
impl Fence for TestFence {
    fn query(&self) -> Result<bool> {
        self.0.queries.set(self.0.queries.get() + 1);
        if self.0.fail.get() {
            Err(Error::Invalid("test event failure"))
        } else {
            Ok(self.0.ready.get())
        }
    }
    fn wait(&self) -> Result<()> {
        self.0.waits.set(self.0.waits.get() + 1);
        self.drain()
    }
    fn drain(&self) -> Result<()> {
        self.0.drains.set(self.0.drains.get() + 1);
        if self.0.fail.get() {
            Err(Error::Invalid("test completion failure"))
        } else {
            self.0.ready.set(true);
            Ok(())
        }
    }
    fn record_error(&self, _: Error) {
        self.0.recorded.set(self.0.recorded.get() + 1);
    }
}
struct Owned(Rc<Probe>);
impl Drop for Owned {
    fn drop(&mut self) {
        assert!(self.0.ready.get(), "retained resource released before completion");
        self.0.released.set(self.0.released.get() + 1);
    }
}
#[test]
fn pending_poll_mode_and_successful_payload_lifetime() {
    for mode in [CompletionMode::Cooperative, CompletionMode::Blocking] {
        let probe = Rc::new(Probe::default());
        let mut state = State::new(TestFence(probe.clone()), Owned(probe.clone()), mode);
        let mut cx = Context::from_waker(Waker::noop());
        if mode == CompletionMode::Cooperative {
            assert!(state.poll(&mut cx).is_pending());
            assert_eq!(probe.queries.get(), 1);
            assert_eq!(probe.waits.get(), 0);
            assert_eq!(probe.drains.get(), 0);
            probe.ready.set(true);
        }
        let value = match state.poll(&mut cx) {
            Poll::Ready(Ok(value)) => value,
            _ => panic!("completion not ready"),
        };
        assert_eq!(probe.released.get(), 0);
        assert!(matches!(state.poll(&mut cx), Poll::Ready(Err(_))));
        drop(value);
        drop(state);
        assert_eq!(probe.released.get(), 1);
        assert_eq!(probe.waits.get(), usize::from(mode == CompletionMode::Blocking));
        assert_eq!(
            probe.queries.get(),
            2 * usize::from(mode == CompletionMode::Cooperative)
        );
    }
}
#[test]
fn drop_drains_and_forget_retains_owned_payload() {
    for mode in [CompletionMode::Cooperative, CompletionMode::Blocking] {
        let probe = Rc::new(Probe::default());
        drop(State::new(TestFence(probe.clone()), Owned(probe.clone()), mode));
        assert_eq!(probe.drains.get(), 1);
        assert_eq!(probe.released.get(), 1);
        let forgotten = Rc::new(Probe::default());
        core::mem::forget(State::new(TestFence(forgotten.clone()), Owned(forgotten.clone()), mode));
        assert_eq!(forgotten.drains.get(), 0);
        assert_eq!(forgotten.released.get(), 0);
        assert_eq!(
            Rc::strong_count(&forgotten),
            3,
            "the leaked fence and payload retain independent ownership"
        );
    }
}
#[test]
fn failed_observation_preserves_the_cleanup_proof() {
    for fail_drain in [false, true] {
        let probe = Rc::new(Probe::default());
        let mut state = State::new(
            TestFence(probe.clone()),
            Owned(probe.clone()),
            CompletionMode::Cooperative,
        );
        probe.fail.set(true);
        let result = state.poll(&mut Context::from_waker(Waker::noop()));
        probe.fail.set(fail_drain);
        assert_eq!(state.retire(), !fail_drain);
        assert!(matches!(result, Poll::Ready(Err(Error::Invalid("test event failure")))));
        drop(state);
        assert_eq!(probe.drains.get(), 1);
        assert_eq!(probe.released.get(), usize::from(!fail_drain));
    }
}
#[test]
fn failed_poll_never_returns_payload_and_failed_cleanup_retains_it() {
    for mode in [CompletionMode::Cooperative, CompletionMode::Blocking] {
        let probe = Rc::new(Probe::default());
        probe.fail.set(true);
        let mut state = State::new(TestFence(probe.clone()), Owned(probe.clone()), mode);
        assert!(matches!(
            state.poll(&mut Context::from_waker(Waker::noop())),
            Poll::Ready(Err(_))
        ));
        assert_eq!(probe.released.get(), 0);
        if mode == CompletionMode::Cooperative {
            assert_eq!(probe.drains.get(), 0, "error polling must not synchronize");
        }
        drop(state);
        assert_eq!(probe.released.get(), 0);
        assert_eq!(probe.recorded.get(), 1);
        assert_eq!(
            Rc::strong_count(&probe),
            3,
            "uncertain completion retains fence and payload"
        );
    }
}
#[test]
fn explicit_wait_does_not_need_an_executor() {
    for mode in [CompletionMode::Cooperative, CompletionMode::Blocking] {
        let probe = Rc::new(Probe::default());
        let mut state = State::new(TestFence(probe.clone()), Owned(probe.clone()), mode);
        drop(state.wait().unwrap());
        drop(state);
        assert_eq!(probe.waits.get(), 1);
        assert_eq!(probe.released.get(), 1);
    }
}
#[test]
fn stuck_warning_is_once_per_call_and_does_not_complete_or_release() {
    let probe = Rc::new(Probe::default());
    let mut state = State::new(
        TestFence(probe.clone()),
        Owned(probe.clone()),
        CompletionMode::Cooperative,
    );
    let pending = state.pending.as_mut().unwrap();
    assert!(!pending.report_due());
    pending.started -= std::time::Duration::from_secs(31);
    let mut cx = Context::from_waker(Waker::noop());
    assert!(state.poll(&mut cx).is_pending());
    assert!(state.pending.as_ref().unwrap().reported);
    assert!(!state.pending.as_mut().unwrap().report_due());
    assert!(state.poll(&mut cx).is_pending());
    assert_eq!(probe.released.get(), 0);
    assert_eq!(probe.waits.get(), 0);
    probe.ready.set(true);
    let value = match state.poll(&mut cx) {
        Poll::Ready(Ok(value)) => value,
        _ => panic!("completion not ready"),
    };
    drop(value);
    drop(state);
    assert_eq!(probe.released.get(), 1);
    let mut next = PendingWait::new();
    assert!(!next.report_due());
    next.started -= std::time::Duration::from_secs(31);
    assert!(next.report_due());
    assert!(!next.report_due());
}

#[test]
fn independent_modes_keep_their_own_wait_policy() {
    let cooperative = Rc::new(Probe::default());
    let blocking = Rc::new(Probe::default());
    let mut first = State::new(
        TestFence(cooperative.clone()),
        Owned(cooperative.clone()),
        CompletionMode::Cooperative,
    );
    let mut second = State::new(
        TestFence(blocking.clone()),
        Owned(blocking.clone()),
        CompletionMode::Blocking,
    );
    let mut cx = Context::from_waker(Waker::noop());
    assert!(first.poll(&mut cx).is_pending());
    let value = match second.poll(&mut cx) {
        Poll::Ready(Ok(value)) => value,
        _ => panic!("blocking completion must finish in its calling poll"),
    };
    assert!(first.poll(&mut cx).is_pending());
    assert_eq!(cooperative.waits.get(), 0);
    assert_eq!(blocking.waits.get(), 1);
    assert_eq!(blocking.queries.get(), 0);
    assert!(second.pending.is_none());
    drop(value);
}

#[test]
fn completed_payload_needs_no_event_or_wait() {
    let probe = Rc::new(Probe::default());
    probe.ready.set(true);
    let mut state = State::<TestFence, _>::completed(Owned(probe.clone()));
    assert!(state.fence.is_none() && state.pending.is_none());
    let value = match state.poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(Ok(value)) => value,
        _ => panic!("completed payload must be immediately available"),
    };
    drop(value);
    drop(state);
    assert_eq!(probe.queries.get(), 0);
    assert_eq!(probe.waits.get(), 0);
    assert_eq!(probe.drains.get(), 0);
    assert_eq!(probe.released.get(), 1);
}

#[test]
fn retaining_payload_moves_live_fence_without_cleanup() {
    let probe = Rc::new(Probe::default());
    let state = State::new(TestFence(probe.clone()), (), CompletionMode::Cooperative);
    let mut retained = state.retain(Owned(probe.clone()));
    assert_eq!(probe.drains.get(), 0, "moving the fence must not synchronize it");
    assert_eq!(probe.released.get(), 0);
    probe.ready.set(true);
    let value = match retained.poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(Ok(value)) => value,
        _ => panic!("ready retained completion"),
    };
    drop(retained);
    assert_eq!(probe.released.get(), 0);
    drop(value);
    assert_eq!(probe.released.get(), 1);
    assert_eq!(probe.drains.get(), 0);
}

#[cfg(feature = "fastrace")]
mod tracing;

mod cadence;
