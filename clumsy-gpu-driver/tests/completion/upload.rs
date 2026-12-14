use super::*;
use clumsy_gpu_driver::{
    AllocationKind,
    DeviceOptions,
    TransferPool,
};

fn contract<B: GpuBackend>(image: &str, launch: Launch<B>) -> Result<()> {
    let device = Device::<B>::with_options(
        0,
        DeviceOptions {
            completion: CompletionMode::Cooperative,
        },
    )?;
    assert_eq!(
        device.capabilities().allocation,
        AllocationKind::StreamOrdered,
        "pending upload test requires a stream-ordered destination allocation"
    );
    let stream = device.new_stream()?;
    let module = unsafe { Module::<B>::load(&device, std::fs::read(image).expect("explicit upload fixture"))? };
    let mut work = unsafe { stream.alloc::<u32>(1)? };
    // Prepare registration/transfer facilities before the delayed work whose
    // pending completion is the subject of this test.
    drop(clumsy_runtime::block_on(stream.clone_htod_async(&[0u32]))?);

    let values = [0x1234_5678u32];
    launch(&stream, &module, &mut work, 2_000_000, 41)?;
    let mut upload = Box::pin(stream.clone_htod_async(&values));
    // Completion must yield while prior work runs. The convenience helper also
    // releases its registration before returning; that native cleanup may block.
    let (buffer, polls, wakes) = drive(&mut upload, CompletionMode::Cooperative)?;
    drop(upload);
    assert_eq!(stream.clone_dtoh(&buffer)?, values);
    assert_eq!(stream.clone_dtoh(&work)?, [expected(41, 2_000_000)]);

    launch(&stream, &module, &mut work, 2_000_000, 47)?;
    let before = stream.record_event()?;
    let mut cancelled = Box::pin(stream.clone_htod_async(&values));
    assert!(
        cancelled
            .as_mut()
            .poll(&mut Context::from_waker(std::task::Waker::noop()))
            .is_pending(),
        "cancellation must exercise an upload still waiting for prior work"
    );
    // The future owns staging after submission; dropping the waiter must drain
    // its transfer before those bytes or the partial destination can be freed.
    drop(cancelled);
    assert!(before.query()?, "pending upload drop must drain its submitted copy");
    let next = clumsy_runtime::block_on(stream.clone_htod_async(&[7u32, 11]))?;
    assert_eq!(stream.clone_dtoh(&next)?, [7, 11]);
    println!(
        "ASYNC_UPLOAD_PASS {}: pending polls={polls}, wakeups={wakes}, independent task progressed, exact 4-byte payload and pending-drop drain",
        B::BACKEND.name()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires explicit CUDA fixture, pinned-memory support and stream-ordered allocation"]
fn cuda_async_upload() -> Result<()> {
    contract(
        &std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE").expect("CUDA fixture"),
        cuda_launch,
    )
}

fn reusable<B: GpuBackend>(image: &str, launch: Launch<B>) -> Result<()> {
    let device = Device::<B>::with_options(
        0,
        DeviceOptions {
            completion: CompletionMode::Cooperative,
        },
    )?;
    assert_eq!(device.capabilities().allocation, AllocationKind::StreamOrdered);
    let stream = device.new_stream()?;
    let module = unsafe { Module::<B>::load(&device, std::fs::read(image).expect("explicit transfer fixture"))? };
    let mut work = unsafe { stream.alloc::<u32>(1)? };
    let mut later = unsafe { stream.alloc::<u32>(1)? };
    let pool = TransferPool::new(stream.clone(), 64, 1)?;
    let slot = pool.acquire(64)?;
    let registered_address = slot.as_bytes().as_ptr();
    drop(slot);

    let values = [0x1234_5678u32];
    launch(&stream, &module, &mut work, 2_000_000, 71)?;
    let mut upload = Box::pin(pool.clone_htod_async(&values));
    let mut tail = None;
    let mut wait = Box::pin(futures_util::future::poll_fn(|cx| {
        let result = upload.as_mut().poll(cx);
        if result.is_pending() {
            assert_eq!(pool.stats().checked_out, 1, "upload must lease the retained pool");
            if tail.is_none() {
                if let Err(error) = launch(&stream, &module, &mut later, 40_000_000, 73) {
                    return Poll::Ready(Err(error));
                }
                match stream.record_event() {
                    Ok(event) => tail = Some(event),
                    Err(error) => return Poll::Ready(Err(error)),
                }
            }
        }
        result
    }));
    let (buffer, upload_polls, _) = drive(&mut wait, CompletionMode::Cooperative)?;
    drop(wait);
    drop(upload);
    assert_eq!(pool.stats().checked_out, 0);
    assert!(
        !tail.expect("upload must suspend before completion").query()?,
        "retaining the registered pool must preserve the copy's event point"
    );

    // SAFETY: the uploaded u32 is initialized and u8 accepts each of its bytes.
    let bytes = unsafe { buffer.reinterpret::<u8>()? };
    let mut output = [0u8; 4];
    // SAFETY: output remains writable for the full owned source view throughout
    // this readback; the retained pool stages DMA separately from output.
    let mut download = Box::pin(unsafe { pool.download_raw_async(bytes, output.as_mut_ptr()) });
    let mut wait = Box::pin(futures_util::future::poll_fn(|cx| {
        let result = download.as_mut().poll(cx);
        if result.is_pending() {
            assert_eq!(pool.stats().checked_out, 1, "readback must lease the retained pool");
        }
        result
    }));
    let ((), download_polls, _) = drive(&mut wait, CompletionMode::Cooperative)?;
    drop(wait);
    drop(download);
    assert_eq!(output, values[0].to_ne_bytes());
    assert_eq!(pool.stats().checked_out, 0);
    let slot = pool.acquire(64)?;
    assert_eq!(slot.as_bytes().as_ptr(), registered_address);
    assert!(clumsy_runtime::block_on(pool.clone_htod_async(&values)).is_err());
    drop(slot);
    assert!(clumsy_runtime::block_on(pool.clone_htod_async(&[0u8; 65])).is_err());

    launch(&stream, &module, &mut work, 2_000_000, 79)?;
    let before = stream.record_event()?;
    let mut untouched = [0xa5u8; 4];
    // SAFETY: the initialized source is four bytes; untouched stays writable
    // until cancellation finishes draining the owned staging transfer.
    let mut cancelled =
        Box::pin(unsafe { pool.download_raw_async(buffer.reinterpret::<u8>()?, untouched.as_mut_ptr()) });
    assert!(
        cancelled
            .as_mut()
            .poll(&mut Context::from_waker(std::task::Waker::noop()))
            .is_pending()
    );
    assert_eq!(pool.stats().checked_out, 1);
    drop(cancelled);
    assert!(before.query()?);
    assert_eq!(untouched, [0xa5u8; 4]);
    assert_eq!(pool.stats().checked_out, 0);
    let slot = pool.acquire(64)?;
    assert_eq!(slot.as_bytes().as_ptr(), registered_address);
    drop(slot);
    let stats = pool.stats();
    assert_eq!(stats.pinned_bytes, 64);
    assert_eq!(stats.slots, 1);
    assert_eq!(stats.peak_checked_out, 1);
    assert!(!stats.failed);
    println!(
        "REUSABLE_TRANSFER_PASS {}: upload pending polls={upload_polls}, readback pending polls={download_polls}, one registered slot reused, copy event point preserved, bounded capacity and cancellation release",
        B::BACKEND.name()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires explicit CUDA fixture, pinned-memory support and stream-ordered allocation"]
fn cuda_reusable_transfers() -> Result<()> {
    reusable(
        &std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE").expect("CUDA fixture"),
        cuda_launch,
    )
}
