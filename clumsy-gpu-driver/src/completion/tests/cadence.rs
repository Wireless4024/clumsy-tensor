use super::*;
use clumsy_runtime::{
    Runtime,
    spawn,
    yield_now,
};
use std::{
    future::poll_fn,
    time::Duration,
};

fn runtime() -> Runtime {
    Runtime::builder()
        .gpu_poll_gap(Duration::from_micros(10))
        .build()
        .unwrap()
}

fn pending(probe: &Rc<Probe>) -> State<TestFence, Owned> {
    State::new(
        TestFence(probe.clone()),
        Owned(probe.clone()),
        CompletionMode::Cooperative,
    )
}

#[test]
fn pending_waiters_leave_the_runtime_free_for_host_work() {
    let probes = [Rc::new(Probe::default()), Rc::new(Probe::default())];
    runtime().block_on(async {
        let waiters = probes.clone().map(|probe| {
            spawn(async move {
                let mut state = pending(&probe);
                poll_fn(|cx| {
                    if probe.queries.get() == 0 {
                        for _ in 0..16 {
                            assert!(state.poll(cx).is_pending());
                        }
                        assert_eq!(probe.queries.get(), 1, "parent repolls must not query the event");
                        return Poll::Pending;
                    }
                    state.poll(cx)
                })
                .await
                .unwrap()
            })
        });
        let peer_probes = probes.clone();
        let peer = spawn(async move {
            while peer_probes.iter().any(|p| p.queries.get() == 0) {
                yield_now().await;
            }
            for _ in 0..4 {
                yield_now().await;
            }
            for probe in peer_probes {
                probe.ready.set(true);
            }
        });
        for waiter in waiters {
            drop(waiter.await.unwrap());
        }
        peer.await.unwrap();
    });
    for probe in probes {
        assert!(probe.queries.get() >= 2);
        assert_eq!((probe.waits.get(), probe.drains.get(), probe.released.get()), (0, 0, 1));
    }
}

#[test]
fn capture_finishes_a_parked_cleanup_and_retires_its_task() {
    use crate::resource::QueuedCleanup;

    let probe = Rc::new(Probe::default());
    runtime().block_on(async {
        let cleanup = Rc::new(Cleanup(RefCell::new(Some(pending(&probe)))));
        cleanup.clone().spawn();
        yield_now().await;
        assert!(probe.queries.get() > 0 && Rc::strong_count(&cleanup) == 2);
        cleanup.finish();
        assert_eq!((probe.waits.get(), probe.released.get()), (1, 1));
        let queries = probe.queries.get();
        yield_now().await;
        assert_eq!(Rc::strong_count(&cleanup), 1, "the parked task must retire");
        assert_eq!(probe.queries.get(), queries);
    });
    assert_eq!(probe.released.get(), 1);
}

#[test]
fn shutdown_drains_a_parked_cleanup_that_holds_its_own_waker() {
    let probe = Rc::new(Probe::default());
    runtime().block_on(async {
        Rc::new(Cleanup(RefCell::new(Some(pending(&probe))))).spawn();
        yield_now().await;
        assert!(probe.queries.get() > 0);
        assert_eq!(probe.released.get(), 0);
    });
    assert_eq!((probe.drains.get(), probe.released.get()), (1, 1));
}

#[test]
fn escaped_ticket_can_reattach_and_pending_drop_still_drains() {
    let probe = Rc::new(Probe::default());
    let mut state = pending(&probe);
    let mut runtime = runtime();
    for first_query in 1..=2 {
        runtime.block_on(poll_fn(|cx| {
            assert!(state.poll(cx).is_pending());
            assert_eq!(probe.queries.get(), first_query);
            Poll::Ready(())
        }));
        assert_eq!(probe.drains.get(), 0);
    }
    drop(state);
    assert_eq!((probe.drains.get(), probe.released.get()), (1, 1));
}

#[test]
fn explicit_wait_preserves_a_query_error_observed_between_polls() {
    let probe = Rc::new(Probe::default());
    let mut state = pending(&probe);
    runtime().block_on(async {
        assert!(state.poll(&mut Context::from_waker(Waker::noop())).is_pending());
        probe.fail.set(true);
        while probe.queries.get() == 1 {
            yield_now().await;
        }
        probe.fail.set(false);
        assert!(matches!(state.wait(), Err(Error::Invalid("test event failure"))));
        assert_eq!(probe.waits.get(), 0);
    });
    drop(state);
    assert_eq!((probe.drains.get(), probe.released.get()), (1, 1));
}
