#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_gpu_driver::{
    AllocationKind,
    CaptureFrame,
    Device,
    GpuBackend,
    TransferPool,
};
use std::rc::Rc;

fn resources<B: GpuBackend>() {
    let device = Device::<B>::new(0).unwrap();
    let stream = device.new_stream().unwrap();
    let other = device.new_stream().unwrap();
    // Observe a transient allocation even after it drops. The view keeps
    // the original backing live into the next interval, on either policy.
    let held = stream.clone_htod(&[1u32; 4]).unwrap().slice(1..2).unwrap();
    drop(other.clone_htod(&[0u8; 37]).unwrap());
    assert_eq!(device.take_allocation_peak(), 16 + 37);
    drop(held);
    assert_eq!(device.take_allocation_peak(), 16);
    assert_eq!(device.take_allocation_peak(), 0);
    for len in [0, 1, 12, 255, 256, 4097] {
        let input: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(13).wrapping_add(7)).collect();
        let buffer = stream.clone_htod(&input).unwrap();
        assert_eq!(stream.clone_dtoh(&buffer).unwrap(), input);
        assert_eq!(buffer.allocation().num_bytes(), len);
        assert!(buffer.device_ptr(&other).is_err());
        let mut output = vec![99; len + 1];
        assert!(stream.memcpy_dtoh(&buffer, &mut output).is_err());
        assert_eq!(output, vec![99; len + 1]);
        assert!(buffer.slice(len + 1..len + 1).is_err());
    }
    let original = stream
        .clone_htod(&[0x3f800000u32, 0x40000000, 0x40400000, 0x40800000])
        .unwrap();
    let float = unsafe { original.reinterpret::<f32>() }.unwrap();
    assert!(original.shares_allocation(&float));
    let tail = float.slice(1..3).unwrap();
    let count = Rc::strong_count(original.allocation());
    {
        let borrowed = tail.view(0..1).unwrap();
        assert_eq!(borrowed.len(), 1);
        assert_eq!(Rc::strong_count(original.allocation()), count);
        assert_eq!(
            borrowed.device_ptr(&stream).unwrap().0,
            tail.device_ptr(&stream).unwrap().0
        );
    }
    let bytes = unsafe { original.reinterpret::<u8>() }.unwrap();
    assert!(unsafe { bytes.slice(1..9).unwrap().reinterpret::<u32>() }.is_err());
    assert!(unsafe { bytes.slice(0..3).unwrap().reinterpret::<u16>() }.is_err());
    assert!(unsafe { bytes.reinterpret::<[u8; 0]>() }.is_err());
    assert!(other.clone_dtoh(&tail).is_err());
    // Only the requested prefix may be read while a writer owns the second value.
    let writing = tail.lease_write(4..8).unwrap();
    assert!(stream.clone_dtoh(&tail).is_err());
    let mut prefix = [0f32];
    stream.memcpy_dtoh(&tail, &mut prefix).unwrap();
    assert_eq!(prefix, [2f32]);
    drop(writing);
    drop(original);
    drop(float);
    drop(bytes);
    assert_eq!(stream.clone_dtoh(&tail).unwrap(), [2f32, 3.]);
    // Readback needs valid bits from the device, not a host Default initializer.
    let records = [[7u8; 33], [9; 33]];
    assert_eq!(
        stream.clone_dtoh(&stream.clone_htod(&records).unwrap()).unwrap(),
        records
    );
    // The alignment of a view is that of the address a kernel is given for it. Telling
    // it is no access: a write lease on the bytes refuses the address and not the answer.
    let bytes = stream.clone_htod(&[0u8; 64]).unwrap();
    let views = [0..64, 4..8, 1..2, 24..40].map(|range| bytes.slice(range).unwrap());
    let lies = views
        .each_ref()
        .map(|view| 1usize << view.device_ptr(&stream).unwrap().0.trailing_zeros());
    assert!(lies[0] >= 8, "{lies:?}");
    assert_eq!(lies[1..3], [4, 1]);
    assert_eq!(views.each_ref().map(|view| view.alignment()), lies);
    let lease = bytes.lease_write(0..64).unwrap();
    assert!(views[1].device_ptr(&stream).is_err());
    assert_eq!(views.each_ref().map(|view| view.alignment()), lies);
    drop(lease);
    // A buffer of no bytes has no address, and is aligned for everything.
    let empty = stream.clone_htod::<u8>(&[]).unwrap();
    assert_eq!(empty.alignment(), 1 << (usize::BITS - 1));
    assert!(unsafe { stream.alloc::<u32>(usize::MAX) }.is_err());
    assert!(unsafe { stream.alloc::<[u8; 0]>(0) }.is_err());
    let event = stream.record_event().unwrap();
    other.wait_event(&event).unwrap();
    event.synchronize().unwrap();
    assert!(event.query().unwrap());
    let alien = Device::<B>::new(0).unwrap().new_stream().unwrap();
    assert!(alien.wait_event(&event).is_err());
    if device.capabilities().allocation == AllocationKind::Synchronous {
        assert!(unsafe { stream.alloc_async::<u8>(12) }.is_err());
    }
    drop(tail);
    drop(alien);
    drop(event);
    drop(other);
    let external = stream.clone_htod(&[11u32]).unwrap();
    let external_weak = Rc::downgrade(external.allocation());
    let mut frame = CaptureFrame::record(&stream).unwrap();
    let metadata = stream.clone_htod(&[7u64, 9]).unwrap();
    let metadata_weak = Rc::downgrade(metadata.allocation());
    drop(metadata);
    unsafe {
        frame.begin_capture().unwrap();
    }
    let metadata = stream.clone_htod(&[7u64, 9]).unwrap();
    assert!(Rc::ptr_eq(&metadata_weak.upgrade().unwrap(), metadata.allocation()));
    assert!(stream.clone_dtoh(&external).is_err());
    let mut untouched = [u32::MAX];
    assert!(stream.memcpy_dtoh(&external, &mut untouched).is_err());
    assert_eq!(untouched, [u32::MAX]);
    assert!(!external.allocation().captured());
    drop(external.device_ptr(&stream).unwrap());
    let graph = frame.finish().unwrap();
    // What the graph reads at a later launch is marked as its own, whoever allocated it.
    assert!(external.allocation().captured() && metadata.allocation().captured());
    drop(external);
    drop(metadata);
    assert!(external_weak.upgrade().is_some());
    unsafe {
        graph.launch().unwrap();
    }
    drop(graph);
    assert!(metadata_weak.upgrade().is_none());
    assert!(external_weak.upgrade().is_none());
    for changed in [false, true] {
        let mut frame = CaptureFrame::record(&stream).unwrap();
        drop(stream.clone_htod(&[5u32]).unwrap());
        unsafe {
            frame.begin_capture().unwrap();
        }
        if changed {
            assert!(stream.clone_htod(&[6u32]).is_err());
        }
        // Cancellation/early failure must exit capture before releasing backing.
        drop(frame);
        assert!(!stream.is_capturing().unwrap());
        stream.context().check_err().unwrap();
    }
    // A status word that a graph checks after each launch is the graph's own from the check on,
    // whether the capture bound it or not. Outside capture nothing defers the check.
    let status = stream.clone_htod(&[0u32]).unwrap();
    assert!(!stream.defer_zero_check(&status, "status").unwrap());
    let mut frame = CaptureFrame::record(&stream).unwrap();
    assert!(!stream.defer_zero_check(&status, "status").unwrap());
    unsafe {
        frame.begin_capture().unwrap();
    }
    assert!(!status.allocation().captured());
    assert!(stream.defer_zero_check(&status, "status").unwrap());
    assert!(status.allocation().captured());
    drop(frame);
    assert!(!stream.is_capturing().unwrap());
    stream.context().check_err().unwrap();
    drop(status);
    let mut frame = CaptureFrame::record(&stream).unwrap();
    drop(unsafe { stream.alloc::<u32>(2) }.unwrap());
    unsafe {
        frame.begin_capture().unwrap();
    }
    assert!(unsafe { stream.alloc::<u32>(3) }.is_err());
    assert!(frame.finish().is_err());
    assert!(!stream.is_capturing().unwrap());
    drop(stream);
    device.synchronize().unwrap();
    println!(
        "RESOURCE_PASS {} allocation={:?} memory_pools={}",
        B::BACKEND.name(),
        device.capabilities().allocation,
        device.capabilities().memory_pools
    );
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires an explicitly selected HIP device"]
fn hip_resources() {
    resources::<clumsy_gpu_driver::Hip>()
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_resources() {
    resources::<clumsy_gpu_driver::Cuda>()
}

fn async_upload_capture<B: GpuBackend>() -> clumsy_gpu_driver::Result<()> {
    clumsy_runtime::block_on(async {
        let device = Device::<B>::new(0)?;
        let stream = device.new_stream()?;
        let empty = stream.clone_htod_async::<u32>(&[]).await?;
        assert!(empty.is_empty());

        let values = [7u64, 9];
        let mut frame = CaptureFrame::record(&stream)?;
        let metadata = stream.clone_htod_async(&values).await?;
        let weak = Rc::downgrade(metadata.allocation());
        drop(metadata);
        // SAFETY: only this task accesses the stream or its provisional outputs
        // throughout the identical resource sequence recorded and captured here.
        unsafe {
            frame.begin_capture()?;
        }
        let metadata = stream.clone_htod_async(&values).await?;
        assert!(Rc::ptr_eq(&weak.upgrade().unwrap(), metadata.allocation()));
        let graph = frame.finish()?;
        // SAFETY: the graph retains its metadata and no concurrent access occurs.
        unsafe {
            graph.launch()?;
        }
        assert_eq!(stream.clone_dtoh(&metadata)?, values);
        drop(metadata);
        assert!(weak.upgrade().is_some(), "graph must retain the recorded allocation");
        drop(graph);
        assert!(weak.upgrade().is_none());

        let mut frame = CaptureFrame::record(&stream)?;
        drop(stream.clone_htod_async(&[5u32]).await?);
        // SAFETY: the exclusive scope is retained until the rejected replay has
        // been dropped, so its provisional allocation cannot escape capture.
        unsafe {
            frame.begin_capture()?;
        }
        assert!(
            stream.clone_htod_async(&[6u32]).await.is_err(),
            "async upload must reject changed static bytes during capture"
        );
        drop(frame);
        assert!(!stream.is_capturing()?);
        stream.context().check_err()?;
        let pool = TransferPool::new(stream.clone(), 16, 1)?;
        let mut frame = CaptureFrame::record(&stream)?;
        let metadata = pool.clone_htod_async(&values).await?;
        let weak = Rc::downgrade(metadata.allocation());
        drop(metadata);
        let held = pool.acquire(16)?;
        // SAFETY: this exclusive replay uses the exact recorded values and does
        // not publish its provisional allocation before the frame is finished.
        unsafe {
            frame.begin_capture()?;
        }
        let metadata = pool.clone_htod_async(&values).await?;
        assert!(Rc::ptr_eq(&weak.upgrade().unwrap(), metadata.allocation()));
        assert_eq!(
            pool.stats().checked_out,
            1,
            "capture replay must not acquire a staging slot"
        );
        let graph = frame.finish()?;
        drop(held);
        assert_eq!(stream.clone_dtoh(&metadata)?, values);
        drop(metadata);
        drop(graph);
        assert!(weak.upgrade().is_none());
        assert_eq!(pool.stats().checked_out, 0);
        Ok(())
    })
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and pinned-memory support"]
fn cuda_async_upload_capture() -> clumsy_gpu_driver::Result<()> {
    async_upload_capture::<clumsy_gpu_driver::Cuda>()
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires an explicitly selected HIP device and pinned-memory support"]
fn hip_async_upload_capture() -> clumsy_gpu_driver::Result<()> {
    async_upload_capture::<clumsy_gpu_driver::Hip>()
}

fn async_readback_capture<B: GpuBackend>() -> clumsy_gpu_driver::Result<()> {
    clumsy_runtime::block_on(async {
        let device = Device::<B>::new(0)?;
        let stream = device.new_stream()?;
        let source = stream.clone_htod(&[7u32, 9])?;
        let pool = TransferPool::new(stream.clone(), 8, 1)?;
        // SAFETY: u8 accepts every initialized byte of this same-stream source.
        let bytes = unsafe { source.reinterpret::<u8>()? };
        let mut frame = CaptureFrame::record(&stream)?;
        // SAFETY: this task exclusively owns the stream scope and never exposes
        // provisional captured outputs to another task.
        unsafe {
            frame.begin_capture()?;
        }
        let mut output = [u32::MAX; 2];
        assert!(stream.memcpy_dtoh_async(&source, &mut output).await.is_err());
        assert_eq!(output, [u32::MAX; 2]);
        assert!(stream.clone_dtoh_async(&source).await.is_err());
        let mut raw = [0xa5u8; 8];
        // SAFETY: raw is writable for the exact eight-byte source view for the
        // entire call, including cleanup of this rejected capture-time readback.
        assert!(unsafe { stream.download_raw_async(bytes, &raw mut raw).await }.is_err());
        assert_eq!(raw, [0xa5u8; 8]);
        // SAFETY: source contains initialized bytes and raw remains writable for
        // its eight-byte view throughout this rejected readback.
        assert!(unsafe { pool.download_raw_async(source.reinterpret::<u8>()?, &raw mut raw).await }.is_err());
        assert_eq!(raw, [0xa5u8; 8]);
        assert_eq!(pool.stats().checked_out, 0);
        drop(frame);
        assert!(!stream.is_capturing()?);
        stream.context().check_err()?;
        assert_eq!(stream.clone_dtoh_async(&source).await?, [7, 9]);
        Ok(())
    })
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and pinned-memory support"]
fn cuda_async_readback_capture() -> clumsy_gpu_driver::Result<()> {
    async_readback_capture::<clumsy_gpu_driver::Cuda>()
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires an explicitly selected HIP device and pinned-memory support"]
fn hip_async_readback_capture() -> clumsy_gpu_driver::Result<()> {
    async_readback_capture::<clumsy_gpu_driver::Hip>()
}
