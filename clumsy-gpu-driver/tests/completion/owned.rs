use super::*;
use clumsy_gpu_driver::TransferPool;

fn contract<B: GpuBackend>(image: &str, launch: Launch<B>) -> Result<()> {
    let device = Device::<B>::new(0)?;
    let mode = device.completion_mode();
    let stream = device.new_stream()?;
    let module = unsafe { Module::<B>::load(&device, std::fs::read(image).expect("explicit completion fixture"))? };
    // The public non-staging helper requires stable Rc backing, including when
    // the payload is an inline array. Selected subranges preserve exact bytes.
    let source = Rc::new([1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    let weak = Rc::downgrade(&source);
    let copied = stream.memcpy_htod_owned(source.clone(), 4..12, unsafe { stream.alloc::<u8>(8)? })?;
    assert_eq!(stream.clone_dtoh(&copied)?, [5u8, 6, 7, 8, 9, 10, 11, 12]);
    drop(copied);
    assert!(
        stream
            .memcpy_htod_owned(source.clone(), 15..18, unsafe { stream.alloc::<u8>(3)? })
            .is_err()
    );
    drop(source);
    assert!(weak.upgrade().is_none());
    let pool = TransferPool::new(stream.clone(), 8192, 2)?;
    assert_eq!(pool.stats().pinned_bytes, 16384);
    assert!(TransferPool::new(stream.clone(), usize::MAX, 2).is_err());
    let mut host = pool.acquire(8192)?;
    let held = pool.acquire(1)?;
    let address = host.as_bytes().as_ptr();
    host.truncate(4097);
    host.truncate(8192);
    assert_eq!(host.len(), 4097);
    assert_eq!(host.as_bytes().as_ptr(), address);
    assert!(pool.try_acquire(1)?.is_none());
    assert!(pool.try_acquire(8193).is_err());
    assert!(pool.acquire(1).is_err());
    assert!(pool.acquire(8193).is_err());
    drop(held);
    let expected = (0..4097usize)
        .map(|i| (i as u8).wrapping_mul(19).wrapping_add(3))
        .collect::<Vec<_>>();
    host.as_bytes_mut().copy_from_slice(&expected);
    let buffer = unsafe { stream.alloc::<u8>(4097)? };
    let identity = Rc::downgrade(buffer.allocation());
    let mut work = unsafe { stream.alloc::<u32>(1)? };
    let mut later = unsafe { stream.alloc::<u32>(1)? };
    launch(&stream, &module, &mut work, 2_000_000, 11)?;
    let mut upload = pool.upload(host, buffer)?;
    launch(&stream, &module, &mut later, 40_000_000, 13)?;
    let tail = stream.record_event()?;
    clumsy_completion_phase(1);
    let ((mut host, buffer), _, _) = drive(&mut upload, mode)?;
    clumsy_completion_phase(2);
    assert!(!tail.query()?, "upload fence must not wait for later work");
    assert!(Rc::ptr_eq(&identity.upgrade().unwrap(), buffer.allocation()));
    host.as_bytes_mut().fill(99); // No DMA uses host after completion.
    let mut download = pool.download(host, buffer)?;
    clumsy_completion_phase(1);
    let ((host, buffer), _, _) = drive(&mut download, mode)?;
    clumsy_completion_phase(2);
    assert_eq!(host.as_bytes(), expected);
    drop(upload);
    drop(download);
    assert_eq!(pool.stats().checked_out, 1);
    // Reuse the same host slot and device allocation across repeated DMA.
    let (mut host, mut buffer) = (host, buffer);
    for _ in 0..4 {
        (host, buffer) = pool.upload(host, buffer)?.wait()?;
        (host, buffer) = pool.download(host, buffer)?.wait()?;
        assert_eq!(host.as_bytes(), expected);
        assert!(Rc::ptr_eq(&identity.upgrade().unwrap(), buffer.allocation()));
    }
    drop(host);
    drop(buffer);
    assert_eq!(pool.stats().checked_out, 0);
    assert!(identity.upgrade().is_none());

    clumsy_runtime::block_on(async {
        let mut host = pool.acquire(expected.len())?;
        host.as_bytes_mut().copy_from_slice(&expected);
        let buffer = unsafe { stream.alloc::<u8>(expected.len())? };
        launch(&stream, &module, &mut work, 2_000_000, 29)?;
        let before = stream.record_event()?;
        pool.upload(host, buffer.clone())?.queue();
        assert_eq!(pool.stats().checked_out, 1, "queue must retain the staging lease");
        if mode == CompletionMode::Cooperative {
            assert!(!before.query()?, "queue must not wait for the upload");
        }
        launch(&stream, &module, &mut later, 40_000_000, 31)?;
        let tail = stream.record_event()?;
        while pool.stats().checked_out != 0 {
            clumsy_runtime::yield_now().await;
        }
        assert!(!tail.query()?, "cleanup waits for its copy, not later stream work");
        assert_eq!(stream.clone_dtoh(&buffer)?, expected);
        let mut host = pool.acquire(expected.len())?;
        host.as_bytes_mut().copy_from_slice(&expected);
        let pinned = host.freeze();
        assert_eq!(pinned.as_bytes(), expected);
        pinned.upload(buffer.clone())?.queue();
        assert!(!pinned.is_unique());
        while !pinned.is_unique() {
            clumsy_runtime::yield_now().await;
        }
        assert_eq!(pool.stats().checked_out, 1, "cache retains the frozen source for reuse");
        assert_eq!(stream.clone_dtoh(&buffer)?, expected);
        // Shutdown drops an unpolled cleanup task and drains its owned transfer.
        launch(&stream, &module, &mut work, 2_000_000, 37)?;
        pinned.upload(buffer)?.queue();
        drop(pinned);
        Ok::<_, Error>(())
    })?;
    assert_eq!(
        pool.stats().checked_out,
        0,
        "shutdown must release queued source owners"
    );
    clumsy_runtime::block_on(async {
        pool.upload(pool.acquire(16)?, unsafe { stream.alloc::<u8>(16)? })?
            .queue();
        device.record_err::<()>(Err(Error::Invalid("queued completion failure")));
        while pool.stats().checked_out != 0 {
            clumsy_runtime::yield_now().await;
        }
        assert!(device.check_err().is_err(), "background errors must remain observable");
        Ok::<_, Error>(())
    })?;

    let slot = pool.acquire(16)?;
    let other = TransferPool::new(stream.clone(), 16, 1)?;
    assert!(other.upload(slot, unsafe { stream.alloc::<u8>(16)? }).is_err());
    assert_eq!(pool.stats().checked_out, 0);
    let alien = device.new_stream()?;
    assert!(
        pool.upload(pool.acquire(16)?, unsafe { alien.alloc::<u8>(16)? })
            .is_err()
    );
    assert!(
        pool.upload(pool.acquire(16)?, unsafe { stream.alloc::<u8>(15)? })
            .is_err()
    );
    let (empty, empty_device) = pool
        .upload(pool.acquire(0)?, unsafe { stream.alloc::<u8>(0)? })?
        .wait()?;
    assert!(empty.is_empty() && empty_device.is_empty());
    drop(empty);
    device.record_err::<()>(Err(Error::Invalid("recorded staging acquisition failure")));
    assert!(
        pool.try_acquire(1).is_err(),
        "device failures are not temporary slot exhaustion"
    );

    launch(&stream, &module, &mut work, 2_000_000, 17)?;
    let before = stream.record_event()?;
    let pending = pool.upload(pool.acquire(16)?, unsafe { stream.alloc::<u8>(16)? })?;
    drop(pending);
    assert!(before.query()?);
    assert_eq!(pool.stats().checked_out, 0);

    if mode == CompletionMode::Cooperative {
        let pending = pool.upload(pool.acquire(16)?, unsafe { stream.alloc::<u8>(16)? })?;
        let mut pending = std::pin::pin!(pending);
        device.record_err::<()>(Err(Error::Invalid("owned transfer recorded error")));
        assert!(matches!(
            pending
                .as_mut()
                .poll(&mut Context::from_waker(std::task::Waker::noop())),
            Poll::Ready(Err(_))
        ));
        // The errored, still-owned completion drains when this scope ends.
    } else {
        // Blocking upload is already complete when it returns. Test failure at
        // submission, not by retroactively attaching an error to completed work.
        let host = pool.acquire(16)?;
        let buffer = unsafe { stream.alloc::<u8>(16)? };
        device.record_err::<()>(Err(Error::Invalid("owned transfer recorded error")));
        assert!(pool.upload(host, buffer).is_err());
        assert_eq!(pool.stats().checked_out, 0);
        let completed = pool.upload(pool.acquire(16)?, unsafe { stream.alloc::<u8>(16)? })?;
        device.record_err::<()>(Err(Error::Invalid("error after completed upload")));
        let result = completed.wait()?;
        assert!(
            device.check_err().is_err(),
            "later errors remain observable through the owner"
        );
        drop(result);
    }
    assert_eq!(pool.stats().checked_out, 0);
    let held = pool.acquire(16)?;
    let pending = pool.upload(pool.acquire(16)?, unsafe { stream.alloc::<u8>(16)? })?;
    std::mem::forget(pending);
    stream.synchronize()?;
    assert!(
        pool.acquire(16).is_err(),
        "forgotten and live requests retain both bounded slots"
    );
    drop(held);
    assert_eq!(pool.stats().checked_out, 1);
    println!(
        "OWNED_TRANSFER_PASS {}: exact 4097-byte DMA, fixed pinned budget, pending executor progress, owner checks, drop/error/forget retention",
        B::BACKEND.name()
    );
    Ok(())
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires explicit CUDA fixture and pinned-memory support"]
fn cuda_owned_transfers() -> Result<()> {
    contract(
        &std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE").expect("CUDA fixture"),
        cuda_launch,
    )
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires explicit HIP fixture and pinned-memory support"]
fn hip_owned_transfers() -> Result<()> {
    contract(
        &std::env::var("CLUMSY_COMPLETION_HIP_IMAGE").expect("HIP fixture"),
        hip_launch,
    )
}
