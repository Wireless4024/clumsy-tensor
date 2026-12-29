use super::*;
use std::{
    future::Future,
    pin::pin,
    sync::{
        Arc,
        atomic::{
            AtomicUsize,
            Ordering,
        },
    },
    task::{
        Context as TaskContext,
        Wake,
    },
};

struct Signal(AtomicUsize);
impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}
fn payload(bytes: Vec<u8>) -> Result<CopyValue> {
    let size = bytes.len();
    Ok(CopyValue::Recurrent(Box::new([Some(Box::new([StoredTensor::host(
        Tensor::from_vec(bytes, &[size])?,
    )?]))])))
}

async fn bytes(lease: &CopyLease) -> Result<Vec<u8>> {
    Ok(lease.read().await?.tensors()[0].as_slice::<u8>()?.to_vec())
}

#[clumsy_compute_macros::test]
async fn expired_discovery_preserves_acquired_state_and_isolates_late_generations() -> Result<()> {
    let store = BackingStore::new(32);
    let owner = Rc::new(());
    let old_owner = Rc::new(());
    let keys = [
        CopyKey::recurrent(&owner, 1),
        CopyKey::recurrent(&old_owner, 2),
        CopyKey::recurrent(&owner, 3),
        CopyKey::recurrent(&owner, 4),
    ];
    let (ready, writer) = store.request(keys[0].clone(), 8)?;
    writer.unwrap().publish(payload(vec![1; 8])?)?;
    let (pending, late_writer) = store.request(keys[1].clone(), 8)?;
    let (failed, writer) = store.request(keys[3].clone(), 8)?;
    writer.unwrap().fail("partial discovery failure".into());
    // Partial results are independent acquisitions through the real boundary;
    // this does not invent a production remote batch-discovery protocol.
    assert_eq!(
        keys.iter()
            .map(|key| store.lookup(key).map(|lease| lease.status()))
            .collect::<Vec<_>>(),
        [
            Some(BackingStatus::Ready),
            Some(BackingStatus::Pending),
            None,
            Some(BackingStatus::Retryable)
        ]
    );
    assert_eq!(bytes(&ready).await?, [1; 8]);
    assert!(failed.read().await.is_err());
    let (retry, writer) = store.request(keys[3].clone(), 8)?;
    writer.unwrap().publish(payload(vec![4; 8])?)?;
    assert_eq!(bytes(&retry).await?, [4; 8]);

    drop(old_owner);
    store.clear_unused();
    assert!(store.lookup(&keys[1]).is_none());
    let replacement = Rc::new(());
    let new_key = CopyKey::recurrent(&replacement, 2);
    let (new, writer) = store.request(new_key.clone(), 8)?;
    writer.unwrap().publish(payload(vec![9; 8])?)?;
    late_writer.unwrap().publish(payload(vec![2; 8])?)?;
    assert!(store.lookup(&keys[1]).is_none());
    assert_eq!(bytes(&pending).await?, [2; 8]);
    assert_eq!(bytes(&store.lookup(&new_key).unwrap()).await?, [9; 8]);
    assert_eq!(store.usage().retained_bytes, 32);
    drop((ready, pending, failed, retry, new));
    store.clear_unused();
    assert_eq!(store.usage().retained_bytes, 0);

    // An advisory hit may expire before acquisition as well.
    let expired = {
        let owner = Rc::new(());
        let key = CopyKey::recurrent(&owner, 5);
        let (_, writer) = store.request(key.clone(), 8)?;
        writer.unwrap().publish(payload(vec![5; 8])?)?;
        assert!(store.lookup(&key).is_some());
        key
    };
    assert!(store.lookup(&expired).is_none());
    store.clear_unused();
    assert_eq!((store.usage().retained_bytes, store.usage().reserved_bytes), (0, 0));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn queued_producer_outlives_discovery_and_one_cancelled_waiter_without_model_steps() -> Result<()> {
    let store = BackingStore::new(8);
    let owner = Rc::new(());
    let key = CopyKey::recurrent(&owner, 8);
    let (first, writer) = store.request(key.clone(), 8)?;
    let (second, duplicate) = store.request(key.clone(), 8)?;
    assert!(duplicate.is_none());
    let gate = Rc::new(clumsy_runtime::sync::LocalSemaphore::new(1));
    let held = gate.acquire().await;
    let producer = clumsy_runtime::spawn(async move {
        let _permit = gate.acquire().await;
        writer.unwrap().publish(payload(vec![8; 8])?)
    });
    let mut survivor = Box::pin(second.read());
    let mut cx = TaskContext::from_waker(Waker::noop());
    {
        let mut cancelled = pin!(first.read());
        assert!(cancelled.as_mut().poll(&mut cx).is_pending());
        assert!(survivor.as_mut().poll(&mut cx).is_pending());
    }
    drop(first);
    drop(owner);
    store.clear_unused();
    assert!(store.lookup(&key).is_none());
    assert_eq!(store.usage().reserved_bytes, 8);
    drop(held);
    assert_eq!(survivor.await?.tensors()[0].as_slice::<u8>()?, [8; 8]);
    producer.await??;
    assert_eq!(store.usage().retained_bytes, 8);
    drop(second);
    store.clear_unused();
    assert_eq!((store.usage().retained_bytes, store.usage().reserved_bytes), (0, 0));
    assert_eq!(store.usage().joined, 1);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn delayed_shared_copy_survives_one_cancelled_waiter_and_retries_failure() -> Result<()> {
    let store = BackingStore::new(8);
    let owner = Rc::new(());
    let key = CopyKey::recurrent(&owner, 4);
    assert!(store.lookup(&key).is_none());
    let (first, writer) = store.request(key.clone(), 8)?;
    let (second, duplicate) = store.request(key.clone(), 8)?;
    assert!(duplicate.is_none());
    assert_eq!(store.usage().reserved_bytes, 8);
    let wake = Arc::new(Signal(AtomicUsize::new(0)));
    let waker = Waker::from(wake.clone());
    let mut cx = TaskContext::from_waker(&waker);
    let mut survivor = pin!(second.read());
    {
        let mut cancelled = pin!(first.read());
        assert!(cancelled.as_mut().poll(&mut cx).is_pending());
        assert!(survivor.as_mut().poll(&mut cx).is_pending());
    }
    writer.unwrap().fail("delayed store failure".into());
    assert_eq!(wake.0.load(Ordering::Relaxed), 1);
    assert!(survivor.as_mut().poll(&mut cx).is_ready());
    assert_eq!(first.status(), BackingStatus::Retryable);
    assert_eq!(store.usage().reserved_bytes, 0);
    let (retry, writer) = store.request(key, 8)?;
    writer.unwrap().publish(payload(vec![7; 8])?)?;
    assert_eq!(retry.status(), BackingStatus::Ready);
    assert_eq!(
        (
            store.usage().retained_bytes,
            store.usage().failures,
            store.usage().joined
        ),
        (8, 1, 1)
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn coalesced_allocation_charge_follows_last_required_consumer() -> Result<()> {
    let store = BackingStore::new(8);
    let owner = Rc::new(());
    let (left, a) = store.request(CopyKey::history(&owner, 0, 0, 4), 4)?;
    let (right, b) = store.request(CopyKey::history(&owner, 0, 4, 8), 4)?;
    let root = Tensor::from_vec(vec![1u8; 8], &[8])?;
    let values = vec![
        (
            a.unwrap(),
            CopyValue::Recurrent(Box::new([Some(Box::new([StoredTensor::host(root.narrow(0, 0, 4)?)?]))])),
        ),
        (
            b.unwrap(),
            CopyValue::Recurrent(Box::new([Some(Box::new([StoredTensor::host(root.narrow(0, 4, 4)?)?]))])),
        ),
    ];
    CopyWriter::publish_batch(values)?;
    drop(root);
    assert_eq!(store.usage().retained_bytes, 8);
    store.clear_unused();
    assert!(store.request(CopyKey::recurrent(&owner, 9), 1).is_err());
    drop(left);
    store.clear_unused();
    assert_eq!(store.usage().retained_bytes, 8);
    drop(right);
    store.clear_unused();
    assert_eq!(store.usage().retained_bytes, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn merge_keeps_backing_and_pending_producers_under_one_budget() -> Result<()> {
    let first = BackingStore::new(16);
    let second = BackingStore::new(16);
    let owner = Rc::new(());
    let (ready, writer) = first.request(CopyKey::recurrent(&owner, 1), 8)?;
    writer.unwrap().publish(payload(vec![1; 8])?)?;
    drop(ready); // still useful lower backing, with no active consumer
    let (pending, writer) = second.request(CopyKey::recurrent(&owner, 2), 8)?;
    let (held, producer) = first.request(CopyKey::recurrent(&owner, 3), 8)?;
    second.set_capacity(12)?;
    assert!(second.merge(&first).unwrap_err().is::<CapacityError>());
    assert!(!first.same_owner(&second));
    assert_eq!(first.usage().retained_bytes, 8);
    drop((held, producer));
    second.set_capacity(16)?;
    second.merge(&first)?;
    assert_eq!((second.usage().retained_bytes, second.usage().reserved_bytes), (8, 8));
    assert!(first.same_owner(&second));
    let third = BackingStore::new(16);
    third.merge(&first)?;
    assert!(third.same_owner(&second));
    assert_eq!(third.usage().reserved_bytes, 8);
    writer.unwrap().publish(payload(vec![2; 8])?)?;
    assert_eq!(third.usage().reserved_bytes, 0);
    assert_eq!(first.usage().retained_bytes, 16);
    let (reused, duplicate) = first.request(CopyKey::recurrent(&owner, 1), 8)?;
    assert!(duplicate.is_none());
    drop(reused);
    assert!(first.evict_one());
    assert_eq!(second.usage().retained_bytes, 8);
    drop(pending);
    first.clear_unused_host();
    assert_eq!(third.usage().retained_bytes, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn abandoned_and_empty_objects_do_not_accumulate_retained_metadata() -> Result<()> {
    let store = BackingStore::new(8);
    let owner = Rc::new(());
    for end in 0..128 {
        let (lease, writer) = store.request(CopyKey::recurrent(&owner, end), 0)?;
        writer.unwrap().publish(CopyValue::Recurrent(Box::new([None])))?;
        drop(lease);
    }
    assert_eq!(store.usage().objects, 0);
    for end in 128..256 {
        let (_, writer) = store.request(CopyKey::recurrent(&owner, end), 8)?;
        drop(writer);
    }
    assert!(store.usage().objects <= 1);
    assert_eq!((store.usage().retained_bytes, store.usage().reserved_bytes), (0, 0));
    Ok(())
}
