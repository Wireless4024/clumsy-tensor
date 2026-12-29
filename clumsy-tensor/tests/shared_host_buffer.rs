#![cfg(all(feature = "cuda", feature = "hip"))]
use clumsy_compute::encoding::Q8_0;
use clumsy_runtime::buf::AccessError;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    DType,
    Device,
    DeviceOptions,
    DeviceSelector,
    DynLayout,
    F16,
    HostBuffers,
    Result,
    Tensor,
    TensorError,
    TensorMut,
};

#[clumsy_compute_macros::test]
#[ignore = "requires CUDA/HIP dual registration and cooperative DMA"]
async fn pending_chunked_copy_excludes_aliased_writes() -> Result<()> {
    use std::task::{
        Context,
        Waker,
    };

    let cuda = Device::cuda_with_options(0, DeviceOptions::default())?;
    let hip = Device::hip_with_options(0, DeviceOptions::default())?;
    const SLOT_BYTES: usize = 1 << 20;
    let values = vec![23u8; 8 * SLOT_BYTES];
    let replacement = vec![91u8; values.len()];
    for (origin, target) in [(&cuda, &hip), (&hip, &cuda)] {
        let source = HostBuffers::new(origin.clone(), SLOT_BYTES, 1)?;
        let destination = source.share_with(target.clone())?;
        let mut writer = TensorMut::from_slice_on(&values, &[values.len()], origin).await?;
        let alias = writer.to_tensor();
        let mut copy = std::pin::pin!(source.transfer(&alias, &destination));
        assert!(
            copy.as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))?
                .is_pending(),
            "qualification requires observing a suspended transfer"
        );
        let error = writer
            .set_slice(&replacement)
            .await
            .expect_err("pending copy must exclude writes");
        // A pending download leases its source chunk. Between downloads the
        // whole-storage read guard still excludes writes to the next chunk.
        if alias.storage().has_range_leases() {
            assert_eq!(error.downcast_ref::<AccessError>(), Some(&AccessError::Busy));
        } else {
            assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
        }
        let copied = copy.await?;
        writer.set_slice(&replacement).await?;
        assert!(copied.to_device(&Device::Cpu).await?.as_slice::<u8>()?.as_ref() == values);
    }
    Ok(())
}

async fn transit(origin: Device, target: Device) -> Result<()> {
    let source = HostBuffers::new(origin.clone(), 17, 1)?;
    let first = source.share_with(target.clone())?;
    let destination = source.share_with(target.clone())?;
    drop(first);
    assert_eq!(source.allocated_bytes(), 17);
    assert_eq!(destination.allocated_bytes(), 17);
    let values = (0..26u32).collect::<Vec<_>>();
    let parent = Tensor::from_slice_on(&values, &[26], &origin).await?;
    let view = parent.view(DynLayout::strided(&[2, 3], &[1, 4])?, 3)?;
    for result in [
        source.transfer(&view, &destination).await?,
        view.to_device(&target).await?,
    ] {
        assert!(result.device().same_device(&target.as_ref()));
        assert_eq!(result.layout(), view.layout());
        assert_eq!(result.start_offset(), 3);
        assert_eq!(result.storage().num_bytes(), 104);
        let returned = destination.transfer(&result, &source).await?;
        assert_eq!(
            returned
                .view(DynLayout::contiguous(&[26])?, 0)?
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<u32>()?,
            values
        );
    }
    let empty = Tensor::from_slice_on::<u32>(&[], &[0, 3], &origin).await?;
    assert_eq!(source.transfer(&empty, &destination).await?.numel(), 0);
    let unrelated = HostBuffers::new(target.clone(), 17, 1)?;
    assert!(source.transfer(&view, &unrelated).await.is_err());
    assert!(
        destination.transfer(&view, &source).await?.shares_storage(&view),
        "same-owner transfer remains a no-op"
    );
    assert!(unrelated.transfer(&view, &destination).await.is_err());
    let lease = destination.acquire::<u8>(1)?;
    assert!(source.transfer(&view, &destination).await.is_err());
    drop(lease);
    let copy = HostBuffers::with_copy_stream(origin.clone(), 17, 1)?;
    let copy_peer = copy.share_with(target.clone())?;
    assert!(copy.transfer(&view, &copy_peer).await.is_err());
    assert_eq!(source.checked_out(), 0);

    // An explicitly typed readback can be consumed/re-uploaded through the same
    // allocation. This is a detached host observation, not a full Tensor transfer.
    let small = parent.view(DynLayout::contiguous(&[3])?, 2)?;
    let read = source.download::<u32>(&small).await?;
    let address = read.as_slice().as_ptr();
    let read = read.rebind(&destination)?;
    assert_eq!(read.as_slice().as_ptr(), address);
    assert_eq!(&*read.as_slice(), &[2, 3, 4]);
    assert_eq!(source.checked_out(), 1);
    assert_eq!(destination.checked_out(), 1);
    let uploaded = read.upload(&[3]).await?;
    assert_eq!(
        destination.download::<u32>(&uploaded).await?.as_slice().as_ptr(),
        address
    );
    assert_eq!(uploaded.to_device(&Device::Cpu).await?.as_slice::<u32>()?, [2, 3, 4]);
    assert!(source.download::<u32>(&small).await?.rebind(&unrelated).is_err());
    assert_eq!(source.checked_out(), 0);

    let encoded = clumsy_tensor::quantized::from_blocks(
        &[Q8_0 {
            scale: F16::from_f32(0.5),
            codes: [7; 32],
        }; 3],
        &origin,
    )
    .await?;
    let bytes = clumsy_tensor::quantized::encoded_bytes(&encoded).await?;
    let encoded = encoded
        .view(DynLayout::strided(&[2, 3], &[1, 32])?, 1)?
        .with_dequant_dtype(DType::BF16)?;
    assert!(source.download::<clumsy_tensor::BF16>(&encoded).await.is_err());
    for result in [
        source.transfer(&encoded, &destination).await?,
        encoded.to_device(&target).await?,
    ] {
        assert_eq!(result.layout(), encoded.layout());
        assert_eq!(result.start_offset(), 1);
        assert_eq!(result.format(), encoded.format());
        assert_eq!(result.dtype(), DType::BF16);
        assert_eq!(result.storage().num_bytes(), 102);
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&result.view(DynLayout::contiguous(&[96])?, 0)?).await?,
            bytes
        );
    }
    {
        let input = Tensor::from_slice_on(&[99f32, 1., 2., 3., 4., 88.], &[6], &origin)
            .await?
            .view(DynLayout::strided(&[2, 2], &[1, 2])?, 1)?
            .with_grad_dtype(DType::F64)?;
        let moved = source.transfer(&input, &destination).await?;
        assert!(moved.requires_grad());
        assert_eq!(moved.gradient_spec().unwrap().dtype(), DType::F64);
        let seed = Tensor::from_slice_on(&[1f64, 2., 3., 4.], &[2, 2], &target).await?;
        let gradients = backward(&moved, Some(&seed), BackwardMode::Detached).await?;
        let gradient = gradients.get(&input)?.unwrap();
        assert!(gradient.device().same_device(&origin.as_ref()));
        assert_eq!(gradient.start_offset(), 0);
        assert_eq!(gradient.storage().num_bytes(), 32);
        assert_eq!(
            gradient.to_device(&Device::Cpu).await?.as_slice::<f64>()?,
            [1., 2., 3., 4.]
        );
    }
    assert!(
        clumsy_tensor::capture::with_capture(async { source.transfer(&view, &destination).await })
            .await
            .is_err()
    );
    assert_eq!(source.checked_out(), 0);
    assert_eq!(destination.checked_out(), 0);
    println!(
        "TENSOR_TRANSIT_PASS {origin:?}->{target:?}: shared readback/rebind, chunking, views, encoded bytes/interpretation, autograd/capture"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires CUDA/HIP dual registration; autograd also needs data kernel images"]
async fn shared_readback_and_full_transfers() -> Result<()> {
    let cuda = DeviceSelector::Cuda(0).open_with_env_images()?;
    let hip = DeviceSelector::Hip(0).open_with_env_images()?;
    transit(cuda.clone(), hip.clone()).await?;
    transit(hip, cuda).await
}
