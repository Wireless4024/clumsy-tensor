use super::*;
use crate::Module;
use std::{
    future::{
        Future,
        poll_fn,
    },
    task::{
        Context as TaskContext,
        Poll,
        Waker,
    },
};

struct Echo;
impl ModuleImpl for Echo {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _train: bool) -> Result<Tensor> {
        CONTEXT.with(|context| assert_eq!(context.module_depth.get(), 1));
        Ok(input.clone())
    }
}

fn assert_context(name: &str, depth: usize) {
    CONTEXT.with(|context| {
        assert_eq!(context.module_depth.get(), depth);
        assert_eq!(context.adapted_models.get(), depth + 1);
        let state = context.frozen_state.borrow();
        assert_eq!(
            state.as_ref().unwrap().iter().map(AsRef::as_ref).collect::<Vec<_>>(),
            [name]
        );
    });
}

#[clumsy_compute_macros::test]
async fn interleaved_contexts_restore_depth_and_frozen_state_after_capture_and_cancellation() -> Result<()> {
    struct Cleanup(&'static str, usize);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            assert_context(self.0, self.1);
        }
    }
    async fn work(input: &Tensor, name: &'static str, depth: usize) -> Result<()> {
        CONTEXT.with(|context| {
            context.module_depth.set(depth);
            context.adapted_models.set(depth + 1);
            context.frozen_state.borrow_mut().as_mut().unwrap().insert(name.into());
        });
        let _cleanup = Cleanup(name, depth);
        let captured = with_capture(async {
            CONTEXT.with(|context| {
                assert_eq!(context.module_depth.get(), 0);
                assert_eq!(context.adapted_models.get(), 0);
                assert!(context.frozen_state.borrow().as_ref().unwrap().is_empty());
            });
            Echo.forward_single(input).await
        })
        .await?;
        assert!(captured.output.shares_storage(input));
        assert_context(name, depth);
        let mut yielded = false;
        poll_fn(|cx| {
            if yielded {
                return Poll::Ready(());
            }
            yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        })
        .await;
        assert_context(name, depth);
        Ok(())
    }
    let input = Tensor::from_slice(&[2f32], &[])?;
    // Distinct caller contexts must survive a nested public capture.
    let mut cancelled = Box::pin(CONTEXT.scope(CaptureContext::recording(), work(&input, "cancelled", 4)));
    let mut survivor = std::pin::pin!(CONTEXT.scope(CaptureContext::recording(), work(&input, "survivor", 7)));
    let mut cx = TaskContext::from_waker(Waker::noop());
    assert!(cancelled.as_mut().poll(&mut cx).is_pending());
    assert!(CONTEXT.try_with(|_| ()).is_none());
    assert!(survivor.as_mut().poll(&mut cx).is_pending());
    assert!(CONTEXT.try_with(|_| ()).is_none());
    drop(cancelled);
    assert!(CONTEXT.try_with(|_| ()).is_none());
    let Poll::Ready(result) = survivor.as_mut().poll(&mut cx) else {
        panic!("NN context did not resume");
    };
    result?;
    assert!(CONTEXT.try_with(|_| ()).is_none());

    // Typed modules also work under Tensor-only capture, without an NN root scope.
    let captured = recording::with_capture(Echo.forward_single(&input)).await?;
    assert_eq!(captured.trace.inputs[0].name, "input");
    assert_eq!(captured.trace.outputs[0].name, "output");
    assert!(CONTEXT.try_with(|_| ()).is_none());
    Ok(())
}
