use std::{
    future::{
        Future,
        poll_fn,
    },
    pin::pin,
    task::{
        Context,
        Poll,
    },
};

pub(crate) fn defer(cx: &mut Context<'_>) {
    cx.waker().wake_by_ref();
}

/// Yield the current task once.
///
/// The first poll queues a wake and returns Pending; the next completes. The
/// owned scheduler places ready tasks at the back of its queue and services I/O
/// and timers between bounded task batches. Other executors control their own
/// fairness. This future itself needs no runtime and does not create a timer.
/// A long-running synchronous poll is not preempted by yielding elsewhere.
pub async fn yield_now() {
    let mut yielded = false;
    poll_fn(|cx| {
        if yielded {
            return Poll::Ready(());
        }
        yielded = true;
        defer(cx);
        Poll::Pending
    })
    .await
}

/// Check whether local CPU work should give peers and the I/O driver a turn.
///
/// On native hosts, this completes immediately while no peer is ready and
/// the allowance of 32 checkpoints / approximately 1 ms since driver service
/// remains. Otherwise it queues a wake, returns Pending once, and requests a
/// driver turn before the next task batch. The resumed checkpoint completes
/// without yielding again.
/// No allocation or wake is required on the immediate path.
///
/// The elapsed budget uses a local Quanta clock. A backward reading exhausts
/// the window and requests driver service; the next window starts from a fresh
/// reading. The count cap still forces progress if the clock stops advancing.
/// Public timers and I/O deadlines continue to use [`std::time::Instant`].
/// On `wasm32` there is no native clock. Every checkpoint ends a task batch;
/// only [`crate::nested`] can return control to an outer executor between batches.
///
/// Other executors get the same one-poll yield as [`yield_now`]. Call before
/// acquiring storage guards or binding raw kernel pointers. This cannot preempt
/// synchronous computation: a kernel can exceed the elapsed allowance, and the
/// counter clock can drift. This is an advisory budget, not a latency guarantee.
/// Code without checkpoints remains responsible for its own scheduling.
pub async fn cooperate() {
    let mut yielded = false;
    poll_fn(|cx| {
        if yielded || !crate::task::checkpoint_should_yield() {
            return Poll::Ready(());
        }
        yielded = true;
        defer(cx);
        Poll::Pending
    })
    .await
}

/// Actively repoll a future, yielding between attempts even if it never wakes.
///
/// Every executor poll checks the inner future first, so its own wakeup can
/// complete the operation before a pending yield finishes.
/// Immediate readiness needs no runtime. Pending work has [`yield_now`]'s
/// runtime requirements and scheduling limitations, and can consume a CPU core.
/// There is no delay, polling limit or timeout. The inner poll must be nonblocking.
///
/// The inner future is not spawned; borrowed and local (`!Send`) futures are supported.
/// Cancellation drops the inner future normally, including any blocking cleanup
/// that its resource ownership requires.
pub async fn spin_poll<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    loop {
        let mut pause = pin!(yield_now());
        let output = poll_fn(|cx| {
            if let Poll::Ready(output) = future.as_mut().poll(cx) {
                return Poll::Ready(Some(output));
            }
            pause.as_mut().poll(cx).map(|()| None)
        })
        .await;
        if let Some(output) = output {
            return output;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::Cell,
        rc::Rc,
    };

    use crate::run;

    #[test]
    fn checkpoint_yields_once_without_clumsy_context() {
        let mut checkpoint = pin!(cooperate());
        let mut cx = Context::from_waker(std::task::Waker::noop());
        assert!(checkpoint.as_mut().poll(&mut cx).is_pending());
        assert!(checkpoint.as_mut().poll(&mut cx).is_ready());
    }

    #[test]
    fn checkpoint_runs_ready_peers_before_cpu_work() {
        run(async {
            let ready = Rc::new(Cell::new(false));
            let changed = ready.clone();
            let peer = crate::spawn(async move { changed.set(true) });
            cooperate().await;
            assert!(ready.get());
            peer.await.unwrap();
        });
    }

    #[test]
    fn checkpoint_services_timers_with_a_large_task_batch() {
        use std::time::{
            Duration,
            Instant,
        };
        let mut runtime = crate::Runtime::builder().task_budget(1_000_000).build().unwrap();
        runtime.block_on(async {
            let ready = Rc::new(Cell::new(false));
            let changed = ready.clone();
            let timer = crate::spawn(async move {
                crate::time::sleep(Duration::from_millis(1)).await;
                changed.set(true);
            });
            for _ in 0..8 {
                cooperate().await;
                if ready.get() {
                    break;
                }
                // Represent a synchronous kernel that cannot be interrupted.
                let until = Instant::now() + Duration::from_millis(5);
                while Instant::now() < until {
                    std::hint::spin_loop();
                }
            }
            assert!(
                ready.get(),
                "checkpoint must service the driver, not only requeue itself"
            );
            timer.await.unwrap();
        });
    }

    #[test]
    fn self_waking_yield_needs_no_native_runtime() {
        crate::block_on(yield_now());
    }

    #[test]
    fn immediate_readiness_needs_no_runtime_and_accepts_local_borrows() {
        let value = Rc::new(7);
        let output = crate::block_on(spin_poll(async { &value }));
        assert!(std::ptr::eq(output, &value));
    }

    #[test]
    fn repolls_without_inner_wakes_and_cancels_normally() {
        let polls = Cell::new(0);
        let result = run(spin_poll(poll_fn(|_| {
            polls.set(polls.get() + 1);
            if polls.get() == 3 {
                Poll::Ready(19)
            } else {
                Poll::Pending
            }
        })));
        assert_eq!(result, 19);
        assert_eq!(polls.get(), 3);
        struct Pending<'a>(&'a Cell<bool>);
        impl Future for Pending<'_> {
            type Output = ();
            fn poll(self: std::pin::Pin<&mut Self>, _: &mut std::task::Context<'_>) -> Poll<()> {
                Poll::Pending
            }
        }
        impl Drop for Pending<'_> {
            fn drop(&mut self) {
                self.0.set(true);
            }
        }
        let dropped = Cell::new(false);
        run(async {
            let mut future = Box::pin(spin_poll(Pending(&dropped)));
            poll_fn(|cx| {
                assert!(future.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            drop(future);
        });
        assert!(dropped.get());
    }

    async fn file_progress(label: &str) {
        use crate::AsyncReadAt;
        let path = std::env::temp_dir().join(format!("clumsy-yield-{}-{label}", std::process::id()));
        std::fs::write(&path, b"yield").unwrap();
        {
            let complete = Rc::new(Cell::new(false));
            let polls = Cell::new(0);
            let wait = spin_poll(poll_fn(|_| {
                polls.set(polls.get() + 1);
                if complete.get() { Poll::Ready(()) } else { Poll::Pending }
            }));
            let read_path = path.clone();
            let read = async move {
                let file = crate::fs::File::open(&read_path).await.unwrap();
                let (result, bytes) = file.read_at(vec![0u8; 5], 0).await;
                assert_eq!(result.unwrap(), 5);
                assert_eq!(bytes, b"yield");
            };
            let read = async { crate::spawn(read).await.unwrap() };
            let mut wait = pin!(wait);
            let read = pin!(read);
            // Selecting a borrow leaves the pending operation alive when I/O
            // wins. Its owner can process that result and resume the same wait.
            match futures_util::future::select(wait.as_mut(), read).await {
                futures_util::future::Either::Right(_) => {}
                _ => panic!("wait completed before its owner signaled readiness"),
            }
            complete.set(true);
            wait.await;
            assert!(polls.get() >= 2);
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn file_io_progresses_while_an_unwoken_future_is_pending() {
        run(file_progress("default"));
    }
}
