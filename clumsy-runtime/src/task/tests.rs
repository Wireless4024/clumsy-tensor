use super::*;
use std::{
    cell::Cell,
    future::{
        pending,
        poll_fn,
    },
};

use crate::run;

#[test]
fn spawn_availability_tracks_the_local_scheduler() {
    assert!(!can_spawn());
    crate::block_on(async {
        assert!(can_spawn());
        assert!(spawn(async { can_spawn() }).await.unwrap());
    });
    assert!(!can_spawn());
}

#[test]
fn frozen_checkpoint_clock_still_exhausts_its_count() {
    let (clock, _) = quanta::Clock::mock();
    let budget = CheckpointBudget::new(clock);
    for _ in 0..CHECKPOINT_BUDGET {
        assert!(budget.take());
    }
    assert!(!budget.take());
    assert!(!budget.take());
    budget.reset();
    assert!(budget.take());
}

#[test]
fn backward_checkpoint_clock_exhausts_and_rebases() {
    for reversal in [Duration::from_micros(250), Duration::from_secs(20)] {
        let (clock, mock) = quanta::Clock::mock();
        mock.increment(Duration::from_secs(100));
        let budget = CheckpointBudget::new(clock);
        mock.increment(Duration::from_micros(500));
        assert!(budget.take());
        mock.decrement(reversal);
        assert!(!budget.take());
        // A return to the former value cannot reopen an exhausted window.
        mock.increment(reversal);
        assert!(!budget.take());
        mock.decrement(reversal);
        budget.reset();
        assert!(budget.take(), "driver service must rebase rather than freeze time");
        mock.increment(CHECKPOINT_INTERVAL);
        assert!(!budget.take());
    }
}

#[test]
fn forward_checkpoint_clock_expires_at_the_window_boundary() {
    let (clock, mock) = quanta::Clock::mock();
    let budget = CheckpointBudget::new(clock);
    mock.increment(CHECKPOINT_INTERVAL - Duration::from_nanos(1));
    assert!(budget.take());
    mock.increment(1u64);
    assert!(!budget.take());
    budget.reset();
    mock.increment(Duration::from_secs(20));
    assert!(!budget.take());
}

#[test]
fn unrepresentable_checkpoint_deadline_expires_without_panicking() {
    let (clock, mock) = quanta::Clock::mock();
    mock.increment(u64::MAX);
    let budget = CheckpointBudget::new(clock);
    assert!(!budget.take());
    budget.reset();
    assert!(!budget.take());
    mock.decrement(CHECKPOINT_INTERVAL * 2);
    budget.reset();
    assert!(budget.take());
}

#[test]
fn local_tasks_join_detach_and_spawn_children() {
    run(async {
        let value = Rc::new(Cell::new(0));
        let changed = value.clone();
        drop(spawn(async move {
            crate::yield_now().await;
            changed.set(7);
        }));
        let joined = spawn(async { spawn(async { 19 }).await.unwrap() + 1 });
        assert_eq!(joined.await, Ok(20));
        crate::spin_poll(poll_fn(|_| {
            if value.get() == 7 {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        }))
        .await;
        assert_eq!(Rc::strong_count(&value), 1);
        assert_eq!(spawn(async { panic!("task failure") }).await, Err(JoinError::Panicked));
    });
}

struct Released(Rc<Cell<bool>>);
impl Drop for Released {
    fn drop(&mut self) {
        self.0.set(true);
    }
}

#[test]
fn pinned_futures_stay_put_while_the_task_table_grows() {
    async fn check<const N: usize>() {
        let local = std::pin::pin!([0u8; N]);
        let address = local.as_ptr();
        for _ in 0..32 {
            spawn_detached(async {});
        }
        crate::yield_now().await;
        assert_eq!(local.as_ptr(), address);
    }

    run(async {
        spawn(check::<64>()).await.unwrap();
        spawn(check::<{ INLINE_LIMIT + 1 }>()).await.unwrap();
    });
}

#[test]
fn detached_panic_policy() {
    // Set the environment only in a child, not in the parallel test runner.
    const FLAG: &str = "CLUMSY_RUNTIME_DETACHED_PANIC";
    const CHILD: &str = "CLUMSY_TEST_DETACHED_PANIC";
    if let Ok(expected) = std::env::var(CHILD) {
        for local in [false, true] {
            let released = Rc::new(Cell::new(false));
            let result = catch_unwind(AssertUnwindSafe(|| {
                run(async {
                    let owner = Released(released.clone());
                    if local {
                        spawn_local_detached(move |wake| {
                            let _ = &owner;
                            wake.wake_by_ref();
                            panic!("local poll failed");
                        });
                    } else {
                        spawn_detached(async move {
                            let _owner = owner;
                            panic!("future poll failed");
                        });
                    }
                    crate::yield_now().await;
                    assert!(released.get());
                });
            }));
            assert!(released.get());
            if expected == "propagate" {
                let message = if local {
                    "local poll failed"
                } else {
                    "future poll failed"
                };
                assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&message));
            } else {
                result.unwrap();
            }
        }
        return;
    }
    for value in [None, Some("0"), Some("1")] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", "task::tests::detached_panic_policy", "--nocapture"])
            .env(CHILD, if value == Some("1") { "propagate" } else { "isolate" })
            .env_remove(FLAG);
        if let Some(value) = value {
            child.env(FLAG, value);
        }
        let output = child.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        let site = concat!("detached task spawned at ", file!(), ":");
        assert_eq!(stderr.matches(site).count(), 2, "{stderr}");
    }
}

#[test]
fn local_wakes_coalesce_and_share_turns_with_ordinary_wakes() {
    run(async {
        let polls = Rc::new(Cell::new(0));
        let count = polls.clone();
        let saved = Rc::new(Cell::new(None));
        let slot = saved.clone();
        spawn_local_detached(move |wake| {
            count.set(count.get() + 1);
            match count.get() {
                1 => {
                    slot.set(Some(wake.clone()));
                    wake.wake_by_ref();
                    wake.clone().wake();
                    Poll::Pending
                }
                2 => Poll::Pending,
                _ => Poll::Ready(()),
            }
        });
        crate::cooperate().await;
        assert_eq!(polls.get(), 1, "a self-wake must not jump ahead of the root");
        crate::yield_now().await;
        assert_eq!(polls.get(), 2, "duplicate wakes buy only one turn");
        let stale = saved.take().unwrap();
        stale.wake_by_ref();
        crate::yield_now().await;
        assert_eq!(polls.get(), 3);
        assert_eq!(Rc::strong_count(&polls), 1, "a stale wake must not retain captures");
        stale.wake();
    });
}

#[test]
fn shutdown_releases_detached_futures_and_self_waking_callbacks() {
    let future_owner = Rc::new(Cell::new(false));
    let pending_owner = Rc::new(Cell::new(false));
    let stale = run(async {
        let first = Released(future_owner.clone());
        spawn_detached(async move {
            let _first = first;
            pending::<()>().await;
        });
        let second = Released(pending_owner.clone());
        let saved = Rc::new(Cell::new(None));
        let slot = saved.clone();
        let cycle = Cell::new(None);
        spawn_local_detached(move |wake| {
            let _ = &second;
            cycle.set(Some(wake.clone()));
            slot.set(Some(wake.clone()));
            Poll::Pending
        });
        crate::yield_now().await;
        assert!(!future_owner.get());
        assert!(!pending_owner.get());
        saved.take().unwrap()
    });
    assert!(future_owner.get());
    assert!(pending_owner.get());
    stale.wake();
}

#[test]
fn outer_executor_can_wake_a_sleeping_nested_local_callback() {
    struct Signal(std::sync::mpsc::Sender<()>);
    impl std::task::Wake for Signal {
        fn wake(self: Arc<Self>) {
            self.0.send(()).unwrap();
        }
    }
    let saved = Rc::new(Cell::new(None));
    let slot = saved.clone();
    let mut nested = std::pin::pin!(crate::nested(async {
        spawn_local_detached(move |wake| {
            slot.set(Some(wake.clone()));
            Poll::Pending
        });
        pending::<()>().await;
    }));
    let (sender, receiver) = std::sync::mpsc::channel();
    let outer = Waker::from(Arc::new(Signal(sender)));
    let mut cx = Context::from_waker(&outer);
    assert!(nested.as_mut().poll(&mut cx).is_pending());
    saved.take().unwrap().wake();
    receiver.recv_timeout(Duration::from_secs(5)).expect("outer wake");
    assert!(nested.as_mut().poll(&mut cx).is_pending());
    assert!(saved.take().is_some(), "local callback must have run again");
}

#[test]
fn shutdown_drops_pending_owners_and_cancels_join() {
    let released = Rc::new(Cell::new(false));
    let owner = Released(released.clone());
    #[expect(
        clippy::async_yields_async,
        reason = "the join handle must outlive the runtime to verify shutdown cancellation"
    )]
    let mut handle = std::pin::pin!(run(async {
        let task = spawn(async move {
            let _owner = owner;
            pending::<()>().await;
        });
        crate::yield_now().await;
        task
    }));
    assert!(released.get());
    assert_eq!(
        handle.as_mut().poll(&mut Context::from_waker(Waker::noop())),
        Poll::Ready(Err(JoinError::Cancelled))
    );
}

#[test]
fn bare_spawn_requires_its_executor_and_nested_executors_restore_it() {
    assert!(std::panic::catch_unwind(|| spawn(async {})).is_err());
    assert!(std::panic::catch_unwind(|| spawn_detached(async {})).is_err());
    assert!(std::panic::catch_unwind(|| spawn_local_detached(|_| Poll::Ready(()))).is_err());
    crate::block_on(async {
        assert_eq!(crate::block_on(async { spawn(async { 3 }).await }), Ok(3));
        assert_eq!(spawn(async { 5 }).await, Ok(5));
    });
}

#[test]
fn current_thread_tokio_without_localset_is_not_a_local_executor() {
    let runtime = tokio::runtime::Builder::new_current_thread().build().unwrap();
    assert!(
        std::panic::catch_unwind(|| runtime.block_on(async {
            spawn(async {});
        }))
        .is_err()
    );
}

async fn yield_to_peer() {
    let ran = Rc::new(Cell::new(false));
    let peer = ran.clone();
    let task = spawn(async move {
        peer.set(true);
    });
    for _ in 0..512 {
        if ran.get() {
            break;
        }
        crate::yield_now().await;
    }
    assert!(ran.get(), "yielding must allow the queued peer to progress");
    task.await.unwrap();
}

#[test]
fn yielding_root_and_spawned_tasks_allow_peer_progress() {
    run(async {
        yield_to_peer().await;
        spawn(yield_to_peer()).await.unwrap();
    });
}

#[test]
fn an_ordinary_wake_precedes_a_later_spawn() {
    run(async {
        let semaphore = crate::sync::LocalSemaphore::new(1);
        let permit = semaphore.try_acquire().unwrap();
        let waiter = spawn(async move {
            let _permit = semaphore.acquire().await;
            7
        });
        crate::yield_now().await;
        drop(permit);
        // Releasing the permit queued the waiter before this cancellation.
        assert_eq!(spawn(waiter.cancel()).await.unwrap(), Some(7));
    });
}

#[test]
fn a_spawned_task_resumes_from_a_foreign_wake_and_ignores_wakes_after_completion() {
    let (sender, receiver) = std::sync::mpsc::channel::<Waker>();
    let worker = std::thread::spawn(move || receiver.recv().unwrap().wake());
    run(async {
        let mut sender = Some(sender);
        let task = spawn(poll_fn(move |cx| {
            if let Some(sender) = sender.take() {
                sender.send(cx.waker().clone()).unwrap();
                return Poll::Pending;
            }
            Poll::Ready(cx.waker().clone())
        }));
        let retired = crate::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("foreign wake did not resume the task")
            .unwrap();
        retired.wake();
        assert_eq!(spawn(async { 7 }).await, Ok(7));
    });
    worker.join().unwrap();
}

#[test]
fn a_coalesced_foreign_wake_publishes_to_root_and_spawned_polls() {
    async fn observe() {
        let published = Arc::new(AtomicBool::new(false));
        let returned = Arc::new(AtomicBool::new(false));
        let mut worker = None;
        poll_fn(|cx| {
            if worker.is_some() {
                assert!(
                    published.load(Ordering::Relaxed),
                    "poll missed the worker's publication"
                );
                return Poll::Ready(());
            }
            cx.waker().wake_by_ref();
            let waker = cx.waker().clone();
            let value = published.clone();
            let done = returned.clone();
            worker = Some(std::thread::spawn(move || {
                value.store(true, Ordering::Relaxed);
                waker.wake();
                done.store(true, Ordering::Relaxed);
            }));
            // Keep the original turn queued until the foreign wake returns. Neither
            // this marker nor a premature join may acquire the payload for the poll.
            let limit = std::time::Instant::now() + Duration::from_secs(5);
            while !returned.load(Ordering::Relaxed) {
                assert!(std::time::Instant::now() < limit, "worker did not return from wake");
                std::thread::yield_now();
            }
            Poll::Pending
        })
        .await;
        worker.unwrap().join().unwrap();
    }
    run(async {
        observe().await;
        spawn(observe()).await.unwrap();
    });
}

#[test]
fn cancellation_before_poll_and_after_pending_releases_local_owners() {
    for backend in [crate::Backend::Auto, crate::Backend::Poll] {
        let mut runtime = crate::Runtime::builder()
            .backend(backend)
            .task_budget(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let released = Rc::new(Cell::new(false));
            let owner = Released(released.clone());
            let task = spawn(async move {
                let _owner = owner;
                pending::<()>().await;
            });
            task.abort();
            assert_eq!(task.await, Err(JoinError::Cancelled));
            assert!(released.get());

            let released = Rc::new(Cell::new(false));
            let started = Rc::new(Cell::new(false));
            let owner = Released(released.clone());
            let signal = started.clone();
            let task = spawn(async move {
                let _owner = owner;
                signal.set(true);
                pending::<()>().await;
            });
            while !started.get() {
                crate::yield_now().await;
            }
            assert!(task.cancel().await.is_none());
            assert!(released.get());
            assert_eq!(spawn(async { 17 }).cancel().await, None);
        });
    }
}

#[test]
fn busy_ready_tasks_do_not_starve_timers_or_peers() {
    use std::time::Duration;
    for budget in [1, 64] {
        let mut runtime = crate::Runtime::builder().task_budget(budget).build().unwrap();
        runtime.block_on(async {
            let finished = Rc::new(Cell::new(false));
            let finish = finished.clone();
            let timer = spawn(async move {
                crate::time::sleep(Duration::from_millis(2)).await;
                finish.set(true);
            });
            crate::time::timeout(Duration::from_secs(2), async {
                while !finished.get() {
                    crate::yield_now().await;
                }
                timer.await.unwrap();
            })
            .await
            .unwrap();
        });
    }
}
