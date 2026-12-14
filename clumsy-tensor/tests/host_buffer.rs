use clumsy_tensor::{
    Device,
    F4E2M1FN,
    FileLoadBuffers,
    FileLoadCapacity,
    HostBufferCapacity,
    HostBuffers,
    Result,
    Tensor,
};

#[clumsy_compute_macros::test]
async fn producers_keep_capacity_and_initialization_separate() -> Result<()> {
    let buffers: FileLoadBuffers = HostBuffers::new(Device::Cpu, 16, 1)?;
    assert!(buffers.acquire::<u32>(5).is_err());
    assert!(buffers.acquire::<u64>(usize::MAX).is_err());
    assert_eq!(buffers.checked_out(), 0);
    let mut values = buffers.acquire::<u32>(4)?;
    assert_eq!(values.capacity(), 4);
    assert!(values.is_empty());
    assert!(buffers.acquire::<u8>(1).err().unwrap().is::<HostBufferCapacity>());
    assert!(buffers.acquire::<u8>(1).err().unwrap().is::<FileLoadCapacity>());
    let address = {
        let mut writer = values.writer();
        assert!(writer.is_empty());
        writer.try_extend([10, 20, 30])?;
        writer[1] = 25;
        assert_eq!(&*writer, &[10, 25, 30]);
        let address = writer.as_ptr().cast::<u8>();
        writer.try_push(40)?;
        assert!(writer.try_push(50).is_err());
        assert_eq!(&*writer, &[10, 25, 30, 40]);
        address
    };
    assert_eq!(values.len(), 4);
    assert_eq!(&*values.as_slice(), &[10, 25, 30, 40]);
    assert_eq!(values.writer().as_ptr().cast::<u8>(), address);
    drop(values);
    assert_eq!(buffers.checked_out(), 0);
    let mut bytes = buffers.acquire::<u8>(16)?;
    {
        let mut writer = bytes.writer();
        writer.try_extend([255; 16])?;
        assert_eq!(writer.as_ptr(), address);
    }
    drop(bytes);
    let mut values = buffers.acquire::<F4E2M1FN>(16)?;
    assert!(
        values.is_empty(),
        "recycled bytes are not initialized values of the new type"
    );
    {
        let mut writer = values.writer();
        writer.try_push(F4E2M1FN::ONE)?;
        assert_eq!(writer.len(), 1);
        assert_eq!(writer[0].to_bits(), 2);
    }
    // CPU producers are readable through the writer; publishing a CPU Tensor
    // must not silently introduce the host copy this interface avoids.
    assert!(Tensor::from_host_buffer(values, &[1]).await.is_err());
    assert!(
        Tensor::from_slice(&[1u32], &[1])?
            .to_host_buffer::<u32>(&buffers)
            .await
            .is_err()
    );
    assert!(buffers.share_with(Device::Cpu).is_err());
    assert_eq!(buffers.checked_out(), 0);
    let mut values = buffers.acquire::<u32>(2)?;
    {
        let mut writer = values.writer();
        assert!(writer.try_extend([1, 2, 3]).is_err());
        assert_eq!(&*writer, &[1, 2], "overflow preserves the initialized prefix");
    }
    drop(buffers);
    assert_eq!(&*values.writer(), &[1, 2]);
    drop(values);
    let buffers = HostBuffers::new(Device::Cpu, 16, 1)?;
    core::mem::forget(buffers.acquire::<u32>(4)?);
    assert_eq!(buffers.checked_out(), 1);
    assert!(buffers.acquire::<u32>(1).err().unwrap().is::<HostBufferCapacity>());
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn native(device: Device) -> Result<()> {
    for copy_stream in [false, true] {
        let buffers = if copy_stream {
            HostBuffers::with_copy_stream(device.clone(), 68, 1)?
        } else {
            HostBuffers::new(device.clone(), 68, 1)?
        };
        assert_eq!(buffers.uses_copy_stream(), copy_stream);
        assert_eq!(buffers.allocated_bytes(), 68);
        let mut values = buffers.acquire::<u32>(17)?;
        let address = {
            let mut writer = values.writer();
            writer.try_extend((0..13).map(|i| i * 19 + 3))?;
            writer.as_ptr()
        };
        let tensor = Tensor::from_host_buffer(values, &[13]).await?;
        assert!(tensor.device().same_device(&device.as_ref()));
        assert_eq!(tensor.numel(), 13);
        assert_eq!(tensor.storage().num_bytes(), 52);
        assert_eq!(
            buffers.checked_out(),
            0,
            "DMA completion releases the staging slot, not the Tensor"
        );
        let mut values = buffers.acquire::<u32>(17)?;
        assert!(values.is_empty());
        {
            let mut writer = values.writer();
            writer.try_extend([7, 8])?;
            assert_eq!(writer.as_ptr(), address);
        }
        let second = Tensor::from_host_buffer(values, &[2]).await?;
        assert_eq!(
            tensor.to_device(&Device::Cpu).await?.as_slice::<u32>()?,
            (0..13).map(|i| i * 19 + 3).collect::<Vec<_>>()
        );
        assert_eq!(second.to_device(&Device::Cpu).await?.as_slice::<u32>()?, [7, 8]);
        assert!(
            Tensor::from_host_buffer(buffers.acquire::<u32>(1)?, &[1])
                .await
                .is_err()
        );
        assert_eq!(buffers.checked_out(), 0, "shape errors release an unsubmitted producer");
        let empty = Tensor::from_host_buffer(buffers.acquire::<u32>(0)?, &[0]).await?;
        assert_eq!(empty.numel(), 0);
        assert_eq!(buffers.checked_out(), 0);
        let future = Tensor::from_host_buffer(buffers.acquire::<u32>(1)?, &[0]);
        assert_eq!(buffers.checked_out(), 1);
        drop(future);
        assert_eq!(buffers.checked_out(), 0);
        let mut values = buffers.acquire::<u32>(1)?;
        values.writer().try_push(99)?;
        drop(buffers);
        let last = Tensor::from_host_buffer(values, &[]).await?;
        assert_eq!(last.to_device(&Device::Cpu).await?.as_slice::<u32>()?, [99]);
    }
    let buffers = HostBuffers::new(device.clone(), 68, 1)?;
    let parent = Tensor::from_slice_on(&(0..20u32).collect::<Vec<_>>(), &[20], &device).await?;
    let view = parent.view(clumsy_tensor::DynLayout::contiguous(&[13])?, 3)?;
    let read = view.to_host_buffer::<u32>(&buffers).await?;
    assert_eq!(&*read.as_slice(), &(3..16u32).collect::<Vec<_>>());
    assert_eq!(read.len(), 13);
    assert_eq!(read.capacity(), 13);
    let address = read.as_slice().as_ptr();
    assert_eq!(buffers.checked_out(), 1);
    drop(read);
    let read = view.to_host_buffer::<u32>(&buffers).await?;
    assert_eq!(read.as_slice().as_ptr(), address);
    drop(read);
    assert!(view.to_host_buffer::<f32>(&buffers).await.is_err());
    assert!(
        parent.to_host_buffer::<u32>(&buffers).await.is_err(),
        "readback cannot exceed fixed capacity"
    );
    let strided = parent.view(clumsy_tensor::DynLayout::strided(&[3], &[2])?, 1)?;
    assert!(strided.to_host_buffer::<u32>(&buffers).await.is_err());
    let copy = HostBuffers::with_copy_stream(device.clone(), 68, 1)?;
    assert!(
        view.to_host_buffer::<u32>(&copy).await.is_err(),
        "aliased source cannot change streams"
    );
    let empty = parent.view(clumsy_tensor::DynLayout::contiguous(&[0])?, 0)?;
    assert!(empty.to_host_buffer::<u32>(&buffers).await?.as_slice().is_empty());
    assert_eq!(buffers.checked_out(), 0);
    assert!(
        clumsy_tensor::capture::with_capture(async {
            view.to_host_buffer::<u32>(&buffers).await?;
            Ok(view.clone())
        })
        .await
        .is_err()
    );
    let read = view.to_host_buffer::<u32>(&buffers).await?;
    drop(buffers);
    assert_eq!(&*read.as_slice(), &(3..16u32).collect::<Vec<_>>());
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA registered host memory, no kernel images"]
async fn cuda_producer_upload() -> Result<()> {
    native(Device::cuda_with_images(0, Vec::new())?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP registered host memory, no kernel images"]
async fn hip_producer_upload() -> Result<()> {
    native(Device::hip_with_images(0, Vec::new())?).await
}
