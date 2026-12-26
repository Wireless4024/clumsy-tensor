//! Ordinary operation storage follows an explicit future scope on every owner.
use clumsy_compute::ops::UMul;
use clumsy_tensor::{
    Device,
    GradStore,
    Result,
    Tensor,
    TensorPool,
};
use std::{
    cell::Cell,
    future::{
        Future,
        poll_fn,
    },
    task::Poll,
};

async fn copy_and_drop(input: &Tensor) -> Result<()> {
    drop(input.copy().await?);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn interleaved_nested_and_cancelled_scopes_restore_the_selected_pool() -> Result<()> {
    let input = Tensor::from_slice(&[1f32; 8], &[8])?;
    let first = TensorPool::new(1024);
    let second = TensorPool::new(1024);
    let (a, b, plain) = futures_util::future::join3(
        first.scope(async {
            copy_and_drop(&input).await?;
            clumsy_runtime::yield_now().await;
            second.scope(copy_and_drop(&input)).await?;
            copy_and_drop(&input).await
        }),
        second.scope(async {
            copy_and_drop(&input).await?;
            clumsy_runtime::yield_now().await;
            copy_and_drop(&input).await
        }),
        copy_and_drop(&input),
    )
    .await;
    a?;
    b?;
    plain?;
    assert_eq!(first.stats().hits + first.stats().misses, 2);
    assert_eq!(second.stats().hits + second.stats().misses, 3);

    let reached = Cell::new(false);
    let mut cancelled = Box::pin(first.scope(async {
        copy_and_drop(&input).await?;
        reached.set(true);
        std::future::pending::<()>().await;
        Ok::<(), clumsy_tensor::Error>(())
    }));
    poll_fn(|cx| {
        assert!(cancelled.as_mut().poll(cx).is_pending());
        if reached.get() { Poll::Ready(()) } else { Poll::Pending }
    })
    .await;
    drop(cancelled);
    let before = (first.stats(), second.stats());
    copy_and_drop(&input).await?;
    assert_eq!((first.stats(), second.stats()), before);
    Ok(())
}

async fn values(tensor: &Tensor) -> Result<Box<[f32]>> {
    let host = tensor.to_device(&Device::Cpu).await?;
    Ok(host.as_slice::<f32>()?.to_vec().into_boxed_slice())
}

#[clumsy_compute_macros::test]
async fn ordinary_outputs_reuse_backing_and_live_aliases_keep_their_values() -> Result<()> {
    let device = Device::from_env()?;
    let input = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[3, 2], &device).await?;
    let bias = Tensor::from_slice_on(&[2f32, 4.], &[1, 2], &device).await?;
    let pool = TensorPool::new(1 << 20);
    let work = async || input.mul(&bias).await?.apply(UMul(0.5f32)).await?.sum(0, true).await;
    let output = pool.scope(work()).await?;
    let alias = output.clone();
    drop(output);
    let second = pool.scope(work()).await?;
    assert!(!second.shares_storage(&alias));
    assert_eq!(&*values(&second).await?, &[9., 24.]);
    drop(second);
    let warm = pool.stats();
    for _ in 0..4 {
        drop(pool.scope(work()).await?);
    }
    assert_eq!(pool.stats().misses, warm.misses);
    assert!(pool.stats().hits > warm.hits);
    assert_eq!(&*values(&alias).await?, &[9., 24.]);

    // Reuse is stream ordered even when an independent copy is still queued.
    let copied = pool
        .scope(async {
            let original = input.apply(UMul(3f32)).await?;
            let copied = original.copy().await?;
            drop(original);
            let replacement = input.apply(UMul(5f32)).await?;
            Ok::<_, clumsy_tensor::Error>((copied, replacement))
        })
        .await?;
    assert_eq!(&*values(&copied.0).await?, &[3., 6., 9., 12., 15., 18.]);
    assert_eq!(&*values(&copied.1).await?, &[5., 10., 15., 20., 25., 30.]);
    // Equal-rank row reductions reuse the metadata extent with different
    // dimensions and strides. Every upload must replace its previous contents.
    let reshaped = input.reshape(&[2, 3])?;
    for _ in 0..3 {
        let rows = pool.scope(input.sum(1, true)).await?;
        assert_eq!(&*values(&rows).await?, &[3., 7., 11.]);
        drop(rows);
        let rows = pool.scope(reshaped.sum(1, true)).await?;
        assert_eq!(&*values(&rows).await?, &[6., 15.]);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn composite_backward_uses_the_store_pool_and_keeps_leaf_slots() -> Result<()> {
    let device = Device::from_env()?;
    let input = Tensor::from_slice_on(&[2f32; 51], &[3, 17], &device)
        .await?
        .with_grad()?;
    let bias = Tensor::from_slice_on(&[3f32; 17], &[1, 17], &device)
        .await?
        .with_grad()?;
    let seed = Tensor::from_slice_on(&[1f32], &[], &device).await?;
    let pool = TensorPool::new(1 << 20);
    let mut store = GradStore::with_pool(pool.clone());
    let mut old_input = None;
    let mut old_bias = None;
    let mut misses = None;
    for _ in 0..3 {
        store.reset();
        let loss = input.mul(&bias).await?.sqr().await?.sum(.., false).await?;
        store.accumulate(&loss, Some(&seed)).await?;
        let dx = store.get(&input)?.unwrap();
        let db = store.get(&bias)?.unwrap();
        assert_eq!(&*values(dx).await?, &[36.; 51]);
        assert_eq!(&*values(db).await?, &[72.; 17]);
        if let Some(old) = &old_input {
            assert!(dx.shares_storage(old));
            assert!(db.shares_storage(old_bias.as_ref().unwrap()));
        } else {
            old_input = Some(dx.clone());
            old_bias = Some(db.clone());
        }
        if let Some(misses) = misses {
            assert_eq!(pool.stats().misses, misses);
        }
        misses = Some(pool.stats().misses);
    }
    assert!(pool.stats().hits > 0);
    let before = pool.stats();
    store.reset();
    assert_eq!(pool.stats(), before);
    pool.clear();
    assert_eq!(&*values(old_input.as_ref().unwrap()).await?, &[36.; 51]);
    assert_eq!(&*values(old_bias.as_ref().unwrap()).await?, &[72.; 17]);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
async fn warm_scope_preserves_native_recording_capture_and_functional_backward() -> Result<()> {
    use clumsy_tensor::{
        NativeGraphCapture,
        autograd::{
            ConstantOutputs,
            vjp,
        },
        without_tuning,
    };
    let device = Device::from_env()?;
    if matches!(device, Device::Cpu) {
        return Ok(());
    }
    let input = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[3, 2], &device)
        .await?
        .with_grad()?;
    let bias = Tensor::from_slice_on(&[2f32, 4.], &[1, 2], &device).await?;
    let seed = Tensor::from_slice_on(&[1f32], &[], &device).await?;
    let pool = TensorPool::new(1 << 20);
    let work = async || {
        let loss = input
            .mul(&bias)
            .await?
            .sqr()
            .await?
            .sum(1, true)
            .await?
            .sum(.., false)
            .await?;
        vjp(&[(&loss, &seed)], &[&input], ConstantOutputs::Reject).await
    };
    drop(pool.scope(without_tuning(work)).await?);
    device.synchronize().await?;
    let warm = pool.stats();
    assert!(warm.cached_blocks > 0);
    let mut frame = NativeGraphCapture::record(&device)?;
    drop(pool.scope(without_tuning(work)).await?);
    assert_eq!(pool.stats(), warm);
    // SAFETY: the exclusive stream repeats the same recorded operation, with
    // initialized direct inputs retained through replay and provisional outputs dropped.
    unsafe {
        frame.begin_capture()?;
    }
    let output = pool.scope(without_tuning(work)).await;
    let graph = frame.finish();
    let output = output?;
    let mut graph = graph?;
    assert_eq!(pool.stats(), warm);
    // SAFETY: all external inputs and captured outputs remain live through replay.
    unsafe {
        graph.launch()?;
    }
    assert_eq!(&*values(&output[0]).await?, &[8., 64., 24., 128., 40., 192.]);
    drop(graph);
    Ok(())
}

/// A captured graph holds the memory its launches read. Where that is backing of a pool,
/// it goes to no other tensor when the tensor it was allocated for is dropped, so a later
/// launch reads the values that were captured.
#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
async fn backing_that_a_captured_graph_reads_is_not_reused_under_it() -> Result<()> {
    use clumsy_tensor::{
        NativeGraphCapture,
        without_tuning,
    };
    let device = Device::from_env()?;
    if matches!(device, Device::Cpu) {
        return Ok(());
    }
    let source = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[3, 2], &device).await?;
    let other = Tensor::from_slice_on(&[9f32; 6], &[3, 2], &device).await?;
    let pool = TensorPool::new(1 << 20);
    let pooled = pool.scope(source.copy()).await?;
    assert_eq!(pool.stats().misses, 1, "the copy is in backing of the pool");
    let work = async || pooled.sqr().await;
    let mut frame = NativeGraphCapture::record(&device)?;
    drop(without_tuning(work).await?);
    // SAFETY: the exclusive stream repeats the same recorded operation, with its
    // initialized direct input retained through capture and the provisional output dropped.
    unsafe {
        frame.begin_capture()?;
    }
    let output = without_tuning(work).await;
    let graph = frame.finish();
    let output = output?;
    let mut graph = graph?;
    let idle = pool.stats().cached_blocks;
    drop(pooled);
    assert_eq!(
        pool.stats().cached_blocks,
        idle,
        "backing that a graph holds waits for another tensor"
    );
    // A tensor of as many bytes, which a pool that had kept that backing would put there.
    let later = pool.scope(other.copy()).await?;
    device.synchronize().await?;
    // SAFETY: the graph retains the input it captured, and the output remains live.
    unsafe {
        graph.launch()?;
    }
    assert_eq!(&*values(&output).await?, &[1., 4., 9., 16., 25., 36.]);
    assert_eq!(&*values(&later).await?, &[9.; 6]);
    drop(graph);
    Ok(())
}
