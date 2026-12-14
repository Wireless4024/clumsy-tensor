use clumsy_nn::{
    BatchBuffer,
    DType,
    Device,
    Result,
};

#[clumsy_compute_macros::test]
async fn full_and_short_batches_reuse_both_backings() -> Result<()> {
    let device = Device::from_env()?;
    let mut batch = BatchBuffer::<f32>::new(4, 2, &device).await?;
    assert_eq!(batch.capacity(), 4);
    assert_eq!(batch.width(), 2);
    assert_eq!(batch.capacity_bytes(), 8 * size_of::<f32>());
    let host_address = batch.rows_mut(4)?.as_ptr();
    batch.rows_mut(4)?.copy_from_slice(&[1., 2., 3., 4., 5., 6., 7., 8.]);
    let first = batch.upload(4).await?;
    assert_eq!(
        first.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [1., 2., 3., 4., 5., 6., 7., 8.]
    );

    for iteration in 0..32 {
        let rows = if iteration % 2 == 0 { 2 } else { 4 };
        let host = batch.rows_mut(rows)?;
        assert_eq!(host.as_ptr(), host_address, "packing must keep the host allocation");
        for (index, value) in host.iter_mut().enumerate() {
            *value = (iteration * 10 + index) as f32;
        }
        let current = batch.upload(rows).await?;
        assert!(current.shares_storage(&first), "upload must keep the tensor allocation");
        assert_eq!(current.layout().dims().collect::<Vec<_>>(), [rows, 2]);
        let readback = current.to_device(&Device::Cpu).await?;
        assert_eq!(readback.as_slice::<f32>()?.len(), rows * 2);
        for (index, &value) in readback.as_slice::<f32>()?.iter().enumerate() {
            assert_eq!(value, (iteration * 10 + index) as f32);
        }
        // An older view observes the same backing; it is not a snapshot.
        assert_eq!(
            first.to_device(&Device::Cpu).await?.as_slice::<f32>()?[0],
            (iteration * 10) as f32
        );
    }
    device.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn typed_indices_and_empty_batches_keep_their_shapes() -> Result<()> {
    let mut batch = BatchBuffer::<u32>::new(3, 1, &Device::Cpu).await?;
    batch.rows_mut(3)?.copy_from_slice(&[2, 0, 1]);
    let indices = batch.upload(3).await?;
    assert_eq!(indices.dtype(), DType::U32);
    assert_eq!(indices.as_slice::<u32>()?, [2, 0, 1]);
    assert!(batch.rows_mut(0)?.is_empty());
    let empty = batch.upload(0).await?;
    assert_eq!(empty.layout().dims().collect::<Vec<_>>(), [0, 1]);
    assert_eq!(empty.numel(), 0);
    assert!(empty.shares_storage(&indices));
    let mut zero_capacity = BatchBuffer::<f32>::new(0, 4, &Device::Cpu).await?;
    assert_eq!(zero_capacity.capacity_bytes(), 0);
    assert!(zero_capacity.rows_mut(0)?.is_empty());
    assert_eq!(
        zero_capacity.upload(0).await?.layout().dims().collect::<Vec<_>>(),
        [0, 4]
    );
    assert!(zero_capacity.rows_mut(1).is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn invalid_extents_fail_before_allocation_or_upload() -> Result<()> {
    assert!(BatchBuffer::<f32>::new(4, 0, &Device::Cpu).await.is_err());
    assert!(BatchBuffer::<f32>::new(usize::MAX, 2, &Device::Cpu).await.is_err());
    assert!(
        BatchBuffer::<f32>::new(usize::MAX / 4 + 1, 1, &Device::Cpu)
            .await
            .is_err()
    );
    let mut batch = BatchBuffer::<f32>::new(2, 1, &Device::Cpu).await?;
    batch.rows_mut(2)?.copy_from_slice(&[3., 4.]);
    let previous = batch.upload(2).await?;
    batch.rows_mut(2)?.copy_from_slice(&[7., 8.]);
    assert!(batch.rows_mut(3).is_err());
    assert!(batch.upload(3).await.is_err());
    assert_eq!(previous.as_slice::<f32>()?, [3., 4.]);
    assert_eq!(batch.upload(2).await?.as_slice::<f32>()?, [7., 8.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_live_read_guard_prevents_overwriting_published_values() -> Result<()> {
    let mut batch = BatchBuffer::<f32>::new(2, 1, &Device::Cpu).await?;
    batch.rows_mut(2)?.copy_from_slice(&[3., 4.]);
    let input = batch.upload(2).await?;
    let read = input.as_slice::<f32>()?;
    batch.rows_mut(2)?.copy_from_slice(&[7., 8.]);
    assert!(batch.upload(2).await.is_err());
    assert_eq!(read, [3., 4.]);
    drop(read);
    assert_eq!(batch.upload(2).await?.as_slice::<f32>()?, [7., 8.]);
    Ok(())
}
