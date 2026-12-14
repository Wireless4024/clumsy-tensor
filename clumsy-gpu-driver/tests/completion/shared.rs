use super::*;
use clumsy_gpu_driver::TransferPool;

fn run<F: Future>(future: F) -> F::Output {
    let signal = Arc::new(Signal {
        thread: std::thread::current(),
        notified: AtomicBool::new(false),
        wakes: AtomicUsize::new(0),
    });
    let waker = std::task::Waker::from(signal.clone());
    let mut cx = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(value) => return value,
            Poll::Pending => {
                while !signal.notified.swap(false, Ordering::AcqRel) {
                    assert!(Instant::now() < deadline, "shared transfer failed to wake executor");
                    std::thread::park_timeout(Duration::from_millis(100));
                }
            }
        }
    }
}

fn contract<B: GpuBackend, C: GpuBackend>(image: &str, launch: Launch<B>) -> Result<()> {
    let device = Device::<B>::new(0)?;
    let stream = device.new_stream()?;
    let target = Device::<C>::new(0)?.new_stream()?;
    let pool = TransferPool::new(stream.clone(), 8192, 1)?;
    let peer = pool.share_with(target.clone())?;
    assert!(pool.shares_memory(&peer));
    let host = pool.acquire(1)?;
    let address = host.as_bytes().as_ptr();
    {
        let _borrow = host.as_bytes();
        assert!(pool.share_with(target.clone()).is_err());
    }
    assert!(peer.try_acquire(1)?.is_none());
    let host = peer.adopt(host)?;
    assert_eq!(host.as_bytes().as_ptr(), address);
    assert_eq!(pool.stats().checked_out, 1);
    assert_eq!(peer.stats().checked_out, 1);
    drop(host);
    for bytes in [0, 1, 4097, 8192, 8193, 1_048_593] {
        let expected = (0..bytes)
            .map(|i| (i as u8).wrapping_mul(19).wrapping_add(3))
            .collect::<Vec<_>>();
        let source = stream.clone_htod(&expected)?;
        let destination = unsafe { target.alloc::<u8>(bytes)? };
        let (source, destination) = run(pool.copy_to(source, &peer, destination))?;
        assert_eq!(target.clone_dtoh(&destination)?, expected);
        let (_, returned) = run(peer.copy_to(destination, &pool, unsafe { stream.alloc::<u8>(bytes)? }))?;
        assert_eq!(stream.clone_dtoh(&returned)?, expected);
        drop(source);
        assert_eq!(pool.stats().checked_out, 0);
        assert_eq!(peer.stats().pinned_bytes, 8192);
    }
    let unrelated = TransferPool::new(target.clone(), 8192, 1)?;
    assert!(!pool.shares_memory(&unrelated));
    assert!(unrelated.adopt(pool.acquire(1)?).is_err());
    assert!(
        run(pool.copy_to(unsafe { stream.alloc::<u8>(1)? }, &unrelated, unsafe {
            target.alloc::<u8>(1)?
        }))
        .is_err()
    );
    assert!(
        run(pool.copy_to(unsafe { stream.alloc::<u8>(1)? }, &peer, unsafe {
            target.alloc::<u8>(2)?
        }))
        .is_err()
    );
    let alien = device.new_stream()?;
    assert!(
        run(pool.copy_to(unsafe { alien.alloc::<u8>(1)? }, &peer, unsafe {
            target.alloc::<u8>(1)?
        }))
        .is_err()
    );
    assert_eq!(pool.stats().checked_out, 0);

    if device.completion_mode() == CompletionMode::Cooperative {
        let module = unsafe { Module::<B>::load(&device, std::fs::read(image).expect("explicit completion fixture"))? };
        let mut work = unsafe { stream.alloc::<u32>(1)? };
        // Cancellation/error while the source is pending must not release shared
        // bytes before DMA completes. Neither case publishes a destination.
        for recorded_error in [false, true] {
            let source = stream.clone_htod(&[7u8; 16])?;
            let source_weak = Rc::downgrade(source.allocation());
            let destination = unsafe { target.alloc::<u8>(16)? };
            let destination_weak = Rc::downgrade(destination.allocation());
            launch(&stream, &module, &mut work, 40_000_000, 17)?;
            let fence = stream.record_event()?;
            let mut transfer = Box::pin(pool.copy_to(source, &peer, destination));
            let mut cx = Context::from_waker(std::task::Waker::noop());
            assert!(transfer.as_mut().poll(&mut cx).is_pending());
            assert!(peer.try_acquire(1)?.is_none());
            if recorded_error {
                device.record_err::<()>(Err(Error::Invalid("shared transfer recorded error")));
                assert!(matches!(transfer.as_mut().poll(&mut cx), Poll::Ready(Err(_))));
            }
            drop(transfer);
            assert!(fence.query()?);
            assert_eq!(peer.stats().checked_out, 0);
            assert!(source_weak.upgrade().is_none() && destination_weak.upgrade().is_none());
        }
    }
    // A completed lease may outlive the first registration and still DMA through
    // the other. The payload address and single-slot budget are unchanged.
    let source = stream.clone_htod(&[11u8; 16])?;
    let (host, source) = pool.download(pool.acquire(16)?, source)?.wait()?;
    let host = peer.adopt(host)?;
    drop(source);
    drop(pool);
    assert_eq!(host.as_bytes().as_ptr(), address);
    let (host, destination) = peer.upload(host, unsafe { target.alloc::<u8>(16)? })?.wait()?;
    assert_eq!(target.clone_dtoh(&destination)?, [11u8; 16]);
    drop(host);
    let forgotten = peer.download(peer.acquire(16)?, destination)?;
    std::mem::forget(forgotten);
    target.synchronize()?;
    assert!(
        peer.try_acquire(1)?.is_none(),
        "forgotten DMA keeps shared bytes leased after the original registration is gone"
    );
    println!(
        "SHARED_POOL_PASS {}->{}: one budget, bidirectional chunks, owner rejection, drop/error/forget, independent registration lifetime",
        B::BACKEND.name(),
        C::BACKEND.name()
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA/HIP dual registration and explicit CUDA fixture"]
fn cuda_first() -> Result<()> {
    contract::<clumsy_gpu_driver::Cuda, clumsy_gpu_driver::Hip>(
        &std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE").expect("CUDA fixture"),
        cuda_launch,
    )
}
#[test]
#[ignore = "requires CUDA/HIP dual registration and explicit HIP fixture"]
fn hip_first() -> Result<()> {
    contract::<clumsy_gpu_driver::Hip, clumsy_gpu_driver::Cuda>(
        &std::env::var("CLUMSY_COMPLETION_HIP_IMAGE").expect("HIP fixture"),
        hip_launch,
    )
}
