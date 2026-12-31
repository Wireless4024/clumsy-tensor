//! Derivative-recording policy shared by autograd and forward capture.
//!
//! Recording defaults to enabled outside a scope. Disabling it does not stop
//! capture: exporters still record operations with their stop-gradient policy.
//! Future-scoped overrides restore the enclosing task context after every poll and drop.

clumsy_runtime::task_local! { static RECORDING: bool; }

/// Whether operations on tracked operands record derivative dependencies in the
/// current poll. This is independent of a module's training/evaluation flag.
pub fn enabled() -> bool {
    RECORDING.try_with(|enabled| *enabled).unwrap_or(true)
}

pub(crate) fn in_mode<F: core::future::Future>(
    enabled: bool,
    work: F,
) -> impl core::future::Future<Output = F::Output> {
    RECORDING.scope(enabled, work)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_compute_macros::test;
    use std::{
        future::{
            Future,
            poll_fn,
        },
        panic::{
            AssertUnwindSafe,
            catch_unwind,
        },
        pin::pin,
        task::{
            Context,
            Poll,
            Waker,
        },
    };

    async fn yield_once() {
        let mut yielded = false;
        poll_fn(|cx| {
            if yielded {
                return Poll::Ready(());
            }
            yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        })
        .await
    }

    #[test]
    async fn nested_overrides_restore_after_errors_and_unwind() {
        assert!(enabled());
        let result = crate::no_grad(async {
            assert!(!enabled());
            crate::no_grad(async {
                assert!(!enabled());
            })
            .await;
            in_mode(true, async {
                assert!(enabled());
                crate::no_grad(async {
                    assert!(!enabled());
                })
                .await;
                assert!(enabled());
            })
            .await;
            assert!(!enabled());
            let panic = catch_unwind(AssertUnwindSafe(|| {
                let mut work = pin!(in_mode(true, async {
                    panic!("recording override unwound");
                }));
                let _ = work.as_mut().poll(&mut Context::from_waker(Waker::noop()));
            }));
            assert!(panic.is_err());
            assert!(!enabled());
            Err::<(), _>("scoped error")
        })
        .await;
        assert_eq!(result, Err("scoped error"));
        assert!(enabled());
        assert!(
            catch_unwind(|| {
                let mut work = pin!(crate::no_grad(async {
                    panic!("no_grad unwound");
                }));
                let _ = work.as_mut().poll(&mut Context::from_waker(Waker::noop()));
            })
            .is_err()
        );
        assert!(enabled());
    }

    #[test]
    async fn no_grad_scopes_polling_not_future_construction() {
        let started = std::cell::Cell::new(false);
        let future = crate::no_grad(async {
            started.set(true);
            assert!(!enabled());
            yield_once().await;
            assert!(!enabled());
        });
        assert!(enabled());
        assert!(!started.get());
        future.await;
        assert!(enabled());
        assert!(started.get());
        drop(crate::no_grad(async {
            panic!("unpolled scope executed");
        }));
        assert!(enabled());
    }

    #[test]
    fn overrides_respect_interleaved_task_contexts() {
        async fn work(expected: bool) {
            assert_eq!(enabled(), expected);
            crate::no_grad(async {
                assert!(!enabled());
                in_mode(true, async {
                    assert!(enabled());
                })
                .await;
                assert!(!enabled());
            })
            .await;
            assert_eq!(enabled(), expected);
            yield_once().await;
            assert_eq!(enabled(), expected);
        }
        let mut off = pin!(crate::no_grad(work(false)));
        let mut on = pin!(RECORDING.scope(true, work(true)));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(off.as_mut().poll(&mut cx).is_pending());
        assert!(enabled());
        assert!(on.as_mut().poll(&mut cx).is_pending());
        assert!(enabled());
        assert!(off.as_mut().poll(&mut cx).is_ready());
        assert!(enabled());
        assert!(on.as_mut().poll(&mut cx).is_ready());
        assert!(enabled());
    }
}
