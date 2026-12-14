//! Loading inherits an explicit profile independently of execution policy.
use clumsy_nn::{
    tuning::{
        ModelProfile,
        with_tuning_profile,
    },
    *,
};
use clumsy_tensor::without_tuning;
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

fn builder() -> VarBuilder {
    VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu)
}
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

#[clumsy_compute_macros::test]
async fn loading_under_bypass_retains_profile_and_explicit_builder_overrides() -> Result<()> {
    let profile = ModelProfile::new();
    let replacement = ModelProfile::new();
    let existing = builder();
    assert!(existing.tuning_context().is_none());
    let layer = without_tuning(|| {
        with_tuning_profile(&profile, || async {
            assert!(
                existing.tuning_context().is_none(),
                "construction does not retrofit earlier builders"
            );
            let inherited = builder().pp("projection");
            assert_eq!(
                inherited.tuning_context().unwrap().site(),
                profile.context().child("projection").site()
            );
            let overridden = inherited.clone().with_tuning_profile(&replacement);
            assert_eq!(
                overridden.tuning_context().unwrap().site(),
                replacement.context().child("projection").site()
            );
            suspend_once().await;
            assert_eq!(builder().tuning_context().unwrap().site(), profile.context().site());
            linear_b(4, 8, false, inherited).await
        })
    })
    .await?;
    assert!(builder().tuning_context().is_none());
    assert_eq!(
        layer.tuning_context().unwrap().site(),
        profile.context().child("projection").site()
    );
    layer.forward_single(&Tensor::from_slice(&[1f32; 4], &[1, 4])?).await?;
    assert!(profile.report().groups.iter().any(|group| group.name == "projection"
        && group.families.iter().any(|family| family.counts.unenrolled > 0)));
    assert!(
        replacement
            .report()
            .groups
            .iter()
            .all(|group| group.families.is_empty())
    );
    Ok(())
}

#[test]
fn interleaved_construction_futures_and_cancellation_restore_the_outer_context() {
    let a = ModelProfile::new();
    let b = ModelProfile::new();
    let mut first = pin!(with_tuning_profile(&a, || async {
        assert_eq!(builder().tuning_context().unwrap().site(), a.context().site());
        suspend_once().await;
        assert_eq!(builder().tuning_context().unwrap().site(), a.context().site());
        with_tuning_profile(&b, || async {
            assert_eq!(builder().tuning_context().unwrap().site(), b.context().site());
        })
        .await;
        assert_eq!(builder().tuning_context().unwrap().site(), a.context().site());
    }));
    let mut second = pin!(with_tuning_profile(&b, || async {
        assert_eq!(builder().tuning_context().unwrap().site(), b.context().site());
        suspend_once().await;
        assert_eq!(builder().tuning_context().unwrap().site(), b.context().site());
    }));
    let mut context = Context::from_waker(Waker::noop());
    assert!(first.as_mut().poll(&mut context).is_pending());
    assert!(builder().tuning_context().is_none());
    assert!(second.as_mut().poll(&mut context).is_pending());
    assert!(builder().tuning_context().is_none());
    assert!(first.as_mut().poll(&mut context).is_ready());
    assert!(second.as_mut().poll(&mut context).is_ready());
    assert!(builder().tuning_context().is_none());
    {
        let mut cancelled = pin!(with_tuning_profile(&a, suspend_once));
        assert!(cancelled.as_mut().poll(&mut context).is_pending());
    }
    assert!(builder().tuning_context().is_none());
}
