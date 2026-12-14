//! Tuning policy follows a future's poll scope, including nested capture.
use clumsy_tensor::{
    Result,
    Tensor,
    TuningLevel,
    TuningPolicy,
    do_tuning,
    tuning::requested_policy,
    without_tuning,
};
use std::{
    future::{
        Future,
        poll_fn,
    },
    pin::pin,
    task::{
        Context,
        Poll,
        Waker,
    },
};

async fn suspend_once() {
    let mut suspended = false;
    poll_fn(|context| {
        if suspended {
            Poll::Ready(())
        } else {
            suspended = true;
            context.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await
}

#[test]
fn interleaved_scopes_restore_policy_between_polls_and_on_drop() {
    let default = TuningPolicy::Enabled(TuningLevel::Heuristic);
    let mut bypass = pin!(without_tuning(|| async {
        assert_eq!(requested_policy(), TuningPolicy::Bypass);
        suspend_once().await;
        do_tuning(TuningLevel::Parameters, || async {
            assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Parameters));
        })
        .await;
        assert_eq!(requested_policy(), TuningPolicy::Bypass);
    }));
    let mut enabled = pin!(do_tuning(TuningLevel::Plans, || async {
        assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Plans));
        suspend_once().await;
        assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Plans));
    }));
    let mut context = Context::from_waker(Waker::noop());
    assert!(bypass.as_mut().poll(&mut context).is_pending());
    assert_eq!(requested_policy(), default);
    assert!(enabled.as_mut().poll(&mut context).is_pending());
    assert_eq!(requested_policy(), default);
    assert!(bypass.as_mut().poll(&mut context).is_ready());
    assert_eq!(requested_policy(), default);
    assert!(enabled.as_mut().poll(&mut context).is_ready());
    assert_eq!(requested_policy(), default);
    {
        let mut cancelled = pin!(without_tuning(suspend_once));
        assert!(cancelled.as_mut().poll(&mut context).is_pending());
    }
    assert_eq!(requested_policy(), default);
}

#[test]
fn panicking_scope_restores_outer_policy() {
    let mut context = Context::from_waker(Waker::noop());
    let mut outer = pin!(do_tuning(TuningLevel::Plans, || async {
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut inner = pin!(without_tuning(|| async {
                assert_eq!(requested_policy(), TuningPolicy::Bypass);
                panic!("intentional tuning scope unwind");
            }));
            let mut context = Context::from_waker(Waker::noop());
            let _ = inner.as_mut().poll(&mut context);
        }));
        assert!(panicked.is_err());
        assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Plans));
    }));
    assert!(outer.as_mut().poll(&mut context).is_ready());
    assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Heuristic));
}

#[clumsy_compute_macros::test]
async fn tensor_capture_clamps_enabled_effort_and_preserves_bypass() -> Result<()> {
    let input = Tensor::from_slice(&[1f32], &[1])?;
    let captured = do_tuning(TuningLevel::Parameters, || {
        clumsy_tensor::capture::with_capture(async {
            assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Heuristic));
            without_tuning(|| async { assert_eq!(requested_policy(), TuningPolicy::Bypass) }).await;
            assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Heuristic));
            clumsy_tensor::capture::input("input", &input)?;
            Ok(input.clone())
        })
    })
    .await?;
    assert_eq!(captured.output.as_slice::<f32>()?, [1.]);
    let captured = without_tuning(|| {
        clumsy_tensor::capture::with_capture(async {
            assert_eq!(requested_policy(), TuningPolicy::Bypass);
            clumsy_tensor::capture::input("input", &input)?;
            Ok(input.clone())
        })
    })
    .await?;
    assert_eq!(captured.output.as_slice::<f32>()?, [1.]);
    assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Heuristic));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn opaque_capture_clamps_effort_across_suspension_and_preserves_bypass() -> Result<()> {
    use clumsy_tensor::capture;
    let input = Tensor::from_slice(&[1f32], &[1])?;
    let captured = do_tuning(TuningLevel::Parameters, || {
        capture::with_capture(async {
            capture::input("input", &input)?;
            capture::opaque(
                || {
                    Ok(capture::Description::new(
                        "test.opaque_policy",
                        1,
                        serde_json::json!({}),
                        &["input"],
                        &["output"],
                    ))
                },
                core::slice::from_ref(&input),
                async {
                    assert!(!capture::is_active());
                    assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Heuristic));
                    suspend_once().await;
                    assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Heuristic));
                    without_tuning(|| async {
                        assert_eq!(requested_policy(), TuningPolicy::Bypass);
                        suspend_once().await;
                        assert_eq!(requested_policy(), TuningPolicy::Bypass);
                    })
                    .await;
                    assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Heuristic));
                    Ok(input.clone())
                },
            )
            .await
        })
    })
    .await?;
    assert_eq!(captured.trace.nodes.len(), 1);
    assert_eq!(captured.output.as_slice::<f32>()?, [1.]);
    assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Heuristic));
    Ok(())
}
