use super::*;
use crate::autograd::{
    BackwardMode,
    backward,
};
use clumsy_compute::ops::UAdd;
use std::{
    future::{
        Future,
        pending,
        poll_fn,
    },
    pin::pin,
    rc::Rc,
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

#[clumsy_compute_macros::test]
async fn unnamed_external_state_deduplicates_clones_and_captures_returned_values() -> Result<()> {
    let x = Tensor::from_slice(&[2f32], &[])?;
    let scale = Tensor::from_slice(&[3f32], &[])?;
    let returned = Tensor::from_slice(&[9f32], &[])?;
    let captured = with_capture(async {
        input("x", &x)?;
        let value = x.mul(&scale).await?.add(&scale.clone()).await?;
        Ok([value, returned.clone()])
    })
    .await?;
    assert_eq!(captured.output[0].as_slice::<f32>()?, [9.]);
    assert_eq!(captured.output[1].as_slice::<f32>()?, [9.]);
    assert_eq!(captured.trace.state.len(), 2);
    assert_eq!(captured.unnamed_state.len(), 2);
    for (index, tensor) in [&scale, &returned].into_iter().enumerate() {
        let name = format!("unnamed.{index}");
        assert_eq!(captured.trace.state[index].name, name);
        assert_eq!(captured.unnamed_state[index].name, name);
        assert!(captured.unnamed_state[index].tensor.same_handle(tensor));
        assert_eq!(state_name(tensor), None);
    }
    let scale_id = captured.trace.state[0].value;
    assert_eq!(captured.trace.nodes[0].inputs[1], scale_id);
    assert_eq!(captured.trace.nodes[1].inputs[1], scale_id);
    assert_eq!(captured.trace.outputs[1].value, captured.trace.state[1].value);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn unnamed_names_skip_state_names_discovered_later() -> Result<()> {
    let first = Tensor::from_slice(&[2f32], &[])?;
    let named = Tensor::from_slice(&[3f32], &[])?;
    let explicit = Tensor::from_slice(&[4f32], &[])?;
    let second = Tensor::from_slice(&[5f32], &[])?;
    name_state("unnamed.0", &named)?;
    let captured = with_capture(async {
        let value = first.add(&named).await?;
        state("unnamed.2", &explicit)?;
        Ok([value, second.clone()])
    })
    .await?;
    let names: Vec<_> = captured.unnamed_state.iter().map(|state| state.name.as_str()).collect();
    assert_eq!(names, ["unnamed.1", "unnamed.3"]);
    let names: Vec<_> = captured.trace.state.iter().map(|state| state.name.as_str()).collect();
    assert_eq!(names, ["unnamed.1", "unnamed.0", "unnamed.2", "unnamed.3"]);
    assert_eq!(state_name(&first), None);
    assert_eq!(state_name(&second), None);
    assert_eq!(state_name(&named), Some("unnamed.0"));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn unnamed_views_keep_distinct_logical_values_and_layouts() -> Result<()> {
    let backing = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[6])?;
    let view = backing.view(crate::DynLayout::strided(&[2], &[2])?, 1)?;
    let captured = with_capture(async { Ok([view.clone(), backing.clone(), view.clone()]) }).await?;
    assert_eq!(captured.unnamed_state.len(), 2);
    let info = &captured.trace.values[captured.trace.state[0].value];
    assert_eq!(info.shape, [2]);
    assert_eq!(info.strides, [2]);
    assert_eq!(info.offset, 1);
    assert_eq!(captured.trace.outputs[0].value, captured.trace.outputs[2].value);
    assert_ne!(captured.trace.outputs[0].value, captured.trace.outputs[1].value);
    assert_eq!(captured.unnamed_state[0].tensor.get::<f32>(&[0])?, 2.);
    assert_eq!(captured.unnamed_state[0].tensor.get::<f32>(&[1])?, 4.);
    assert!(captured.unnamed_state[0].tensor.shares_storage(&backing));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn unrecorded_values_created_during_capture_still_fail() -> Result<()> {
    let x = Tensor::from_slice(&[2f32], &[])?;
    for caught in [false, true] {
        let result = with_capture(async {
            input("x", &x)?;
            let missing = Tensor::from_slice(&[3f32], &[])?;
            if caught {
                assert!(x.add(&missing).await.is_err());
                Ok(x.clone())
            } else {
                Ok(missing)
            }
        })
        .await;
        assert!(result.unwrap_err().to_string().contains("no producer in this capture"));
        assert!(!is_active());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn unnamed_tracked_values_require_explicit_registration() -> Result<()> {
    let x = Tensor::from_slice(&[2f32], &[])?;
    let weight = Tensor::from_slice(&[3f32], &[])?.with_grad()?;
    let failed = with_capture(async {
        input("x", &x)?;
        x.mul(&weight).await
    })
    .await;
    let error = format!("{:#}", failed.unwrap_err());
    assert!(error.contains("unnamed tracked Tensor"), "{error}");
    assert!(error.contains("register an input or state"), "{error}");
    let captured = with_capture(async {
        input("x", &x)?;
        state("weight", &weight)?;
        x.mul(&weight).await
    })
    .await?;
    assert!(captured.unnamed_state.is_empty());
    assert_eq!(captured.trace.state[0].name, "weight");
    assert_eq!(captured.output.as_slice::<f32>()?, [6.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn interleaved_captures_discover_the_same_unnamed_handle() -> Result<()> {
    async fn record(x: &Tensor, weight: &Tensor, extra: Option<&Tensor>) -> Result<Tensor> {
        if let Some(extra) = extra {
            input("extra", extra)?;
        }
        input("x", x)?;
        let first = x.mul(weight).await?;
        yield_once().await;
        first.add(&weight.clone()).await
    }
    let x = Tensor::from_slice(&[2f32], &[])?;
    let weight = Tensor::from_slice(&[3f32], &[])?;
    let extra = Tensor::from_slice(&[4f32], &[])?;
    let mut a = pin!(with_capture(record(&x, &weight, None)));
    let mut b = pin!(with_capture(record(&x, &weight, Some(&extra))));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(a.as_mut().poll(&mut cx).is_pending());
    assert!(b.as_mut().poll(&mut cx).is_pending());
    let Poll::Ready(a) = a.as_mut().poll(&mut cx) else {
        panic!("capture did not resume");
    };
    let Poll::Ready(b) = b.as_mut().poll(&mut cx) else {
        panic!("capture did not resume");
    };
    for (captured, weight_id) in [(a?, 1), (b?, 2)] {
        assert_eq!(captured.output.as_slice::<f32>()?, [9.]);
        assert_eq!(captured.unnamed_state.len(), 1);
        assert_eq!(captured.unnamed_state[0].name, "unnamed.0");
        assert_eq!(captured.trace.state[0].value, weight_id);
        assert_eq!(captured.trace.nodes[0].inputs[1], weight_id);
        assert_eq!(captured.trace.nodes[1].inputs[1], weight_id);
        assert!(captured.unnamed_state[0].tensor.same_handle(&weight));
    }
    assert_eq!(state_name(&weight), None);
    assert!(!is_active());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn interleaved_captures_share_inputs_and_named_state() -> Result<()> {
    async fn record(x: &Tensor, weight: &Tensor, extra: Option<&Tensor>, name: &str) -> Result<Tensor> {
        if let Some(extra) = extra {
            input("extra", extra)?;
        }
        input("x", x)?;
        let first = scope(name, x.mul(weight)).await?;
        yield_once().await;
        input("x", &x.clone())?;
        let result = scope(name, async { first.add(x).await?.add(weight).await }).await?;
        output("prediction", &result)?;
        Ok(result)
    }
    let x = Tensor::from_slice(&[2f32], &[])?;
    let weight = Tensor::from_slice(&[3f32], &[])?;
    let (x, weight) = (x.with_grad()?, weight.with_grad()?);
    name_state("weight", &weight)?;
    let extra = Tensor::from_slice(&[9f32], &[])?;
    let mut a = pin!(with_capture(record(&x, &weight, None, "a")));
    let mut b = pin!(with_capture(record(&x, &weight, Some(&extra), "b")));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(a.as_mut().poll(&mut cx).is_pending());
    assert!(mode() == Mode::Off);
    assert!(b.as_mut().poll(&mut cx).is_pending());
    assert!(mode() == Mode::Off);
    let Poll::Ready(a) = a.as_mut().poll(&mut cx) else {
        panic!("capture did not resume");
    };
    assert!(mode() == Mode::Off);
    let Poll::Ready(b) = b.as_mut().poll(&mut cx) else {
        panic!("capture did not resume");
    };
    assert!(mode() == Mode::Off);
    let (a, b) = (a?, b?);
    for (captured, name, x_id) in [(&a, "a", 0), (&b, "b", 1)] {
        assert_eq!(captured.output.as_slice::<f32>()?, [11.]);
        assert_eq!(captured.trace.state.len(), 1);
        assert_eq!(captured.trace.state[0].name, "weight");
        let weight_id = captured.trace.state[0].value;
        assert_eq!(captured.trace.nodes.len(), 3);
        assert_eq!(captured.trace.nodes[0].inputs, [x_id, weight_id]);
        assert_eq!(
            captured.trace.nodes[1].inputs,
            [captured.trace.nodes[0].outputs[0], x_id]
        );
        assert_eq!(
            captured.trace.nodes[2].inputs,
            [captured.trace.nodes[1].outputs[0], weight_id]
        );
        assert!(
            captured
                .trace
                .nodes
                .iter()
                .all(|node| node.name.starts_with(&format!("{name}/")))
        );
        assert_eq!(captured.trace.outputs[0].name, "prediction");
        {
            let gradients = backward(&captured.output, None, BackwardMode::Detached).await?;
            assert_eq!(gradients.get(&x)?.unwrap().as_slice::<f32>()?, [4.]);
            assert_eq!(gradients.get(&weight)?.unwrap().as_slice::<f32>()?, [3.]);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cancellation_restores_the_live_capture_and_drops_under_its_own_context() -> Result<()> {
    struct Cleanup(Rc<Cell<bool>>);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            assert!(mode() == Mode::Opaque);
            poison("cancelled capture cleanup");
            self.0.set(true);
        }
    }
    let x = Tensor::from_slice(&[2f32], &[])?;
    let dropped = Rc::new(Cell::new(false));
    let observed = dropped.clone();
    let mut cancelled = Box::pin(with_capture(async {
        input("cancelled", &x)?;
        let _mode = ModeGuard::enter(Mode::Opaque);
        let _cleanup = Cleanup(observed);
        pending::<()>().await;
        Ok(x.clone())
    }));
    assert!(
        cancelled
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending()
    );
    assert!(mode() == Mode::Off);
    let captured = with_capture(async {
        input("survivor", &x)?;
        scope("survivor", async {
            let first = x.apply(UAdd(1f32)).await?;
            drop(cancelled);
            assert!(is_active());
            first.add(&x).await
        })
        .await
    })
    .await?;
    assert!(dropped.get());
    assert!(mode() == Mode::Off);
    assert_eq!(captured.output.as_slice::<f32>()?, [5.]);
    assert_eq!(captured.trace.nodes.len(), 2);
    assert!(
        captured
            .trace
            .nodes
            .iter()
            .all(|node| node.name.starts_with("survivor/"))
    );
    Ok(())
}

#[test]
fn suspended_biased_matmul_does_not_hide_a_sibling_host_read() -> Result<()> {
    let x = Tensor::from_slice(&[1f32], &[1, 1])?;
    let w = Tensor::from_slice(&[2f32], &[1, 1])?;
    let b = Tensor::from_slice(&[3f32], &[1])?;
    let mut capture = pin!(with_capture(async {
        input("x", &x)?;
        let mut product = pin!(x.matmul(&w, Some(&b)));
        // Outside the scheduler the first CPU cooperation checkpoint yields.
        assert!(
            product
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        assert!(x.get::<f32>(&[0, 0]).is_err());
        Ok(x.clone())
    }));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(matches!(capture.as_mut().poll(&mut cx), Poll::Ready(Err(_))));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn caught_failures_stay_with_the_suspended_capture() -> Result<()> {
    let x = Tensor::from_slice(&[2f32], &[])?;
    let mut failed = pin!(with_capture(async {
        input("failed", &x)?;
        assert!(reject("test failure").is_err());
        yield_once().await;
        Ok(x.clone())
    }));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(failed.as_mut().poll(&mut cx).is_pending());
    assert!(mode() == Mode::Off);
    let captured = with_capture(async {
        input("healthy", &x)?;
        x.apply(UAdd(1f32)).await
    })
    .await?;
    assert_eq!(captured.output.as_slice::<f32>()?, [3.]);
    let Poll::Ready(result) = failed.as_mut().poll(&mut cx) else {
        panic!("capture did not resume");
    };
    assert!(result.unwrap_err().to_string().contains("test failure"));
    assert!(mode() == Mode::Off);
    Ok(())
}
