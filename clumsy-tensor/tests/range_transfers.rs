use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
    TensorMut,
    TransferLimits,
    TransferQueue,
};

fn queue(device: Device, jobs: usize) -> Result<TransferQueue> {
    TransferQueue::new(
        &[device],
        TransferLimits {
            jobs,
            retained_bytes: 1024,
            staging_bytes: 8,
            staging_slots: 1,
        },
    )
}

#[clumsy_compute_macros::test]
async fn paged_attention_and_append_respect_shared_slab_transfer_ranges() -> Result<()> {
    use clumsy_tensor::{
        BF16,
        paged::{
            Bf16PagedKv,
            KvSequence,
            PagedEncoding,
        },
    };
    const DIM: usize = 64;
    const PAGE_BYTES: usize = 2 * DIM * size_of::<BF16>();
    let device = Device::from_env()?;
    let mut cache = Bf16PagedKv::new(2, 3, 2, 1, DIM, &device).await?;
    let initial_key = Tensor::from_slice_on(&[BF16::from_f32(0.); 2 * DIM], &[2, 1, DIM], &device).await?;
    let values = [vec![BF16::from_f32(2.); DIM], vec![BF16::from_f32(4.); DIM]].concat();
    let initial_value = Tensor::from_slice_on(&values, &[2, 1, DIM], &device).await?;
    let query = Tensor::from_slice_on(&[BF16::from_f32(0.); DIM], &[1, 1, DIM], &device).await?;
    let next_value = Tensor::from_slice_on(&[BF16::from_f32(6.); DIM], &[1, 1, DIM], &device).await?;
    let first = cache
        .prepare(&[KvSequence {
            position: 0,
            count: 2,
            blocks: &[1],
        }])
        .await?;
    cache.append_kv(1, &first, &initial_key, &initial_value).await?;
    let export = cache.prepare_export(1, &[1], 0, 2)?;
    let next = cache
        .prepare(&[KvSequence {
            position: 2,
            count: 1,
            blocks: &[1, 0],
        }])
        .await?;
    cache.append_kv(1, &next, &query, &next_value).await?;
    let baseline = cache
        .attention(1, &next, &query, 1., None)
        .await?
        .to_device(&Device::Cpu)
        .await?;
    assert!(baseline.as_slice::<BF16>()?.iter().all(|value| value.to_f32() == 4.));
    let restore_key = cache.lease_encoded_destination(1, 0, 2 * PAGE_BYTES..3 * PAGE_BYTES)?;
    let restore_value = cache.lease_encoded_destination(1, 1, 2 * PAGE_BYTES..3 * PAGE_BYTES)?;
    let narrowed = cache
        .attention(1, &next, &query, 1., None)
        .await?
        .to_device(&Device::Cpu)
        .await?;
    assert_eq!(narrowed.as_slice::<BF16>()?, baseline.as_slice::<BF16>()?);
    let overlapping = cache.lease_encoded_destination(1, 0, 0..PAGE_BYTES)?;
    assert!(cache.attention(1, &next, &query, 1., None).await.is_err());
    drop(overlapping);
    assert!(cache.append_kv(1, &first, &initial_key, &initial_value).await.is_err());
    drop((restore_key, restore_value));
    let saved = export.execute(&queue(device, 1)?).await?;
    let expected = values
        .iter()
        .flat_map(|value| value.to_bits().to_ne_bytes())
        .collect::<Vec<_>>();
    assert_eq!(saved.ranges()[1].bytes().as_tensor()?.as_slice::<u8>()?, expected);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn range_jobs_preserve_sparse_nested_views_and_disjoint_writes() -> Result<()> {
    let device = Device::from_env()?;
    let queue = queue(device.clone(), 2)?;
    let original = (0..64u8).collect::<Vec<_>>();
    let mut slab = TensorMut::from_slice_on(&original, &[64], &device).await?;
    let view = slab.narrow(0, 8, 32)?;
    let claim = view.lease_read_bytes(&[0..8, 16..32])?;
    assert!(claim.slice(7..17).is_err());
    let nested = claim.slice(16..32)?.slice(3..7)?;
    let changed = Tensor::from_slice_on(&[201u8; 4], &[4], &device).await?;
    assert!(slab.set_region(&[12], &changed).await.is_err());
    slab.set_region(&[0], &changed).await?;
    // SAFETY: exact U8 restore into private bytes; every possible byte is valid.
    let target = unsafe { slab.lease_write_bytes(48..56)? };
    assert!(slab.narrow(0, 48, 1)?.copy().await.is_err());
    slab.set_region(&[44], &changed).await?;
    let worker = queue.clone();
    let job = queue.reserve(12)?.spawn(async move {
        let mut bytes = vec![0u8; nested.len()];
        worker.download_into(&nested, &mut bytes).await?;
        worker.upload(&[77u8; 8], target).await?;
        Ok(bytes)
    });
    assert_eq!(job.await?.into_result()?, [27, 28, 29, 30]);
    assert!(slab.set_region(&[12], &changed).await.is_err());
    drop(claim);
    slab.set_region(&[12], &changed).await?;
    let host = slab.to_device(&Device::Cpu).await?;
    let values = host.as_slice::<u8>()?;
    assert_eq!(&values[0..4], &[201; 4]);
    assert_eq!(&values[12..16], &[201; 4]);
    assert_eq!(&values[24..40], &original[24..40]);
    assert_eq!(&values[44..48], &[201; 4]);
    assert_eq!(&values[48..56], &[77; 8]);
    assert_eq!(queue.jobs(), 0);
    assert_eq!(queue.stats().host_copy_bytes, 12);
    assert!(queue.peak_staging_slots() <= 1);
    let empty = TensorMut::full(0u8, &[0], &device).await?;
    // SAFETY: no bytes are read or written.
    queue.upload(&[], unsafe { empty.lease_write_bytes(0..0)? }).await?;
    Ok(())
}

/// Where a tensor's bytes lie is not an access to them: a lease on part of them changes
/// neither the alignment its storage answers nor whether it can be read as wider elements.
#[clumsy_compute_macros::test]
async fn a_held_range_lease_does_not_refuse_the_alignment_of_its_storage() -> Result<()> {
    let device = Device::from_env()?;
    let bytes = (0..64u8).collect::<Vec<_>>();
    let slab = TensorMut::from_slice_on(&bytes, &[64], &device).await?;
    let free = slab.storage().alignment();
    assert!(
        free >= align_of::<u64>(),
        "a fresh allocation is aligned for u64: {free}"
    );
    // SAFETY: nothing is written through the lease; it is held to refuse accesses.
    let lease = unsafe { slab.lease_write_bytes(48..56)? };
    assert_eq!(slab.storage().alignment(), free);
    let wide = slab.reinterpret_with_shape(DType::U64, &[8])?;
    assert_eq!(wide.shape(), [8]);
    // An offset that the wider element does not divide is still refused, lease or none.
    assert!(slab.narrow(0, 4, 8)?.reinterpret_with_shape(DType::U64, &[1]).is_err());
    // The leased bytes themselves stay refused to a reader.
    assert!(slab.narrow(0, 48, 8)?.copy().await.is_err());
    drop(lease);
    let host = wide.to_device(&Device::Cpu).await?;
    assert_eq!(host.as_slice::<u64>()?[0], u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7]));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn ready_and_error_results_hold_capacity_and_cancellation_detaches() -> Result<()> {
    use std::{
        cell::Cell,
        rc::Rc,
    };
    let queue = queue(Device::Cpu, 1)?;
    let job = queue.reserve(16)?.spawn(async { Ok(17) });
    while !job.is_finished() {
        clumsy_runtime::yield_now().await;
    }
    assert!(queue.reserve(1).is_err());
    let ready = job.await?;
    assert_eq!((queue.jobs(), queue.retained_bytes()), (1, 16));
    assert_eq!(ready.into_result()?, 17);
    let job = queue
        .reserve(24)?
        .spawn(async { Err::<(), _>(anyhow::anyhow!("expected result failure")) });
    while !job.is_finished() {
        clumsy_runtime::yield_now().await;
    }
    assert!(queue.reserve(1).is_err());
    let ready = job.await?;
    assert_eq!(queue.retained_bytes(), 24);
    assert!(ready.into_result().is_err());
    struct Owner(Rc<Cell<bool>>);
    impl Drop for Owner {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }
    let retired = Rc::new(Cell::new(false));
    let owner = Owner(retired.clone());
    let job = queue.reserve(32)?.spawn(async move {
        clumsy_runtime::yield_now().await;
        drop(owner);
        Ok(())
    });
    drop(job);
    assert!(!retired.get());
    assert!(queue.reserve(1).is_err());
    while queue.jobs() != 0 {
        clumsy_runtime::yield_now().await;
    }
    assert!(retired.get());
    assert_eq!(queue.retained_bytes(), 0);
    assert_eq!((queue.peak_jobs(), queue.peak_retained_bytes()), (1, 32));
    Ok(())
}
