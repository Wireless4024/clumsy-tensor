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
    assert!(values.upload(&[1]).await.is_err());
    let cpu = Tensor::from_slice(&[1u32], &[1])?;
    assert!(buffers.download::<u32>(&cpu).await.is_err());
    assert!(buffers.transfer(&cpu, &buffers).await?.shares_storage(&cpu));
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

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native io_uring fixed-buffer registration"]
fn model_reads_reuse_registered_regions_alongside_a_producer() -> Result<()> {
    use clumsy_runtime::{
        Backend,
        Runtime,
        fs::File,
    };
    use clumsy_tensor::{
        DType,
        FileRange,
        StorageFormat,
    };
    let device = Device::from_env()?;
    let mut runtime = Runtime::builder().backend(Backend::IoUring).build()?;
    runtime.block_on(async {
        let file = File::open(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("Cargo.toml")
                .as_path(),
        )
        .await?;
        let expected = file.metadata().await?;
        let ranges = [0..113, 113..320].map(|destination| FileRange {
            file: file.clone(),
            expected,
            options: Default::default(),
            offset: destination.start as u64,
            destination,
            format: StorageFormat::Dense(DType::U8),
        });
        // A live producer occupies two units. A 320-byte import fits the last
        // unit, but a request for the configured two-unit maximum would not.
        let buffers = HostBuffers::regions(device.clone(), 3 * 8192, 2 * 8192)?;
        assert_eq!(buffers.allocated_bytes(), 3 * 8192);
        let mut other = buffers.acquire::<u32>(2049)?;
        other.writer().try_push(43)?;
        let mut fixed_bytes = 0;
        for _ in 0..2 {
            let loaded = buffers
                .read_ranges(320, &ranges, |report, failed| {
                    assert!(!failed);
                    fixed_bytes += report.io.fixed.completed_bytes;
                })
                .await?;
            let bytes = &include_bytes!("../Cargo.toml")[..320];
            assert_eq!(&*loaded.as_slice(), bytes);
            if !matches!(device, Device::Cpu) {
                let tensor = loaded.upload(&[320]).await?;
                assert_eq!(tensor.to_device(&Device::Cpu).await?.as_slice::<u8>()?, bytes);
            }
        }
        let tensor = clumsy_tensor::TensorPool::new(0)
            .prepare_file_import(StorageFormat::Dense(DType::U8), &[320], &device, 320)?
            .read_ranges(&buffers, &ranges, |report, failed| {
                assert!(!failed);
                fixed_bytes += report.io.fixed.completed_bytes;
            })
            .await?;
        assert_eq!(
            tensor.to_device(&Device::Cpu).await?.as_slice::<u8>()?,
            &include_bytes!("../Cargo.toml")[..320]
        );
        assert_eq!(fixed_bytes, 960);
        assert_eq!(&*other.as_slice(), &[43]);
        Ok(())
    })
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
        let tensor = values.upload(&[13]).await?;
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
        let second = values.upload(&[2]).await?;
        assert_eq!(
            tensor.to_device(&Device::Cpu).await?.as_slice::<u32>()?,
            (0..13).map(|i| i * 19 + 3).collect::<Vec<_>>()
        );
        assert_eq!(second.to_device(&Device::Cpu).await?.as_slice::<u32>()?, [7, 8]);
        assert!(buffers.acquire::<u32>(1)?.upload(&[1]).await.is_err());
        assert_eq!(buffers.checked_out(), 0, "shape errors release an unsubmitted producer");
        let empty = buffers.acquire::<u32>(0)?.upload(&[0]).await?;
        assert_eq!(empty.numel(), 0);
        assert_eq!(buffers.checked_out(), 0);
        let future = buffers.acquire::<u32>(1)?.upload(&[0]);
        assert_eq!(buffers.checked_out(), 1);
        drop(future);
        assert_eq!(buffers.checked_out(), 0);
        let mut values = buffers.acquire::<u32>(1)?;
        values.writer().try_push(99)?;
        drop(buffers);
        let last = values.upload(&[]).await?;
        assert_eq!(last.to_device(&Device::Cpu).await?.as_slice::<u32>()?, [99]);
    }
    let buffers = HostBuffers::new(device.clone(), 68, 1)?;
    let parent = Tensor::from_slice_on(&(0..20u32).collect::<Vec<_>>(), &[20], &device).await?;
    let view = parent.view(clumsy_tensor::DynLayout::contiguous(&[13])?, 3)?;
    let read = buffers.download::<u32>(&view).await?;
    assert_eq!(&*read.as_slice(), &(3..16u32).collect::<Vec<_>>());
    assert_eq!(read.len(), 13);
    assert_eq!(read.capacity(), 13);
    let address = read.as_slice().as_ptr();
    assert_eq!(buffers.checked_out(), 1);
    drop(read);
    let read = buffers.download::<u32>(&view).await?;
    assert_eq!(read.as_slice().as_ptr(), address);
    drop(read);
    assert!(buffers.download::<f32>(&view).await.is_err());
    assert!(
        buffers.download::<u32>(&parent).await.is_err(),
        "readback cannot exceed fixed capacity"
    );
    let strided = parent.view(clumsy_tensor::DynLayout::strided(&[3], &[2])?, 1)?;
    assert!(buffers.download::<u32>(&strided).await.is_err());
    let copy = HostBuffers::with_copy_stream(device.clone(), 68, 1)?;
    assert!(
        copy.download::<u32>(&view).await.is_err(),
        "aliased source cannot change streams"
    );
    let empty = parent.view(clumsy_tensor::DynLayout::contiguous(&[0])?, 0)?;
    assert!(buffers.download::<u32>(&empty).await?.as_slice().is_empty());
    assert_eq!(buffers.checked_out(), 0);
    assert!(
        clumsy_tensor::capture::with_capture(async {
            buffers.download::<u32>(&view).await?;
            Ok(view.clone())
        })
        .await
        .is_err()
    );
    let read = buffers.download::<u32>(&view).await?;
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
