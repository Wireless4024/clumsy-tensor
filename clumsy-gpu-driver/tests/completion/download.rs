use super::*;
use clumsy_gpu_driver::DeviceOptions;

fn contract<B: GpuBackend>(image: &str, launch: Launch<B>) -> Result<()> {
    let device = Device::<B>::with_options(
        0,
        DeviceOptions {
            completion: CompletionMode::Cooperative,
        },
    )?;
    let stream = device.new_stream()?;
    let module = unsafe { Module::<B>::load(&device, std::fs::read(image).expect("explicit download fixture"))? };
    let source = stream.clone_htod(&[2u32, 3, 5, 7])?;
    let mut work = source.slice(1..2)?;
    assert_eq!(
        clumsy_runtime::block_on(stream.clone_dtoh_async(&source))?,
        [2, 3, 5, 7]
    );

    launch(&stream, &module, &mut work, 2_000_000, 61)?;
    let mut prefix = [u32::MAX; 2];
    let mut download = Box::pin(stream.memcpy_dtoh_async(&source, &mut prefix));
    let ((), polls, wakes) = drive(&mut download, CompletionMode::Cooperative)?;
    drop(download);
    assert_eq!(prefix, [2, expected(61, 2_000_000)]);
    assert_eq!(
        clumsy_runtime::block_on(stream.clone_dtoh_async(&source))?,
        [2, expected(61, 2_000_000), 5, 7]
    );

    // SAFETY: u8 accepts every initialized byte of the retained source view.
    let bytes = unsafe { source.slice(1..3)?.reinterpret::<u8>()? };
    let mut raw = [0u8; 8];
    // SAFETY: raw remains writable for this complete eight-byte view until the
    // awaited read finishes; source and destination are independent allocations.
    unsafe {
        clumsy_runtime::block_on(stream.download_raw_async(bytes, &raw mut raw))?;
    }
    assert_eq!(&raw[..4], &expected(61, 2_000_000).to_ne_bytes());
    assert_eq!(&raw[4..], &5u32.to_ne_bytes());

    let mut oversized = [u32::MAX; 5];
    assert!(clumsy_runtime::block_on(stream.memcpy_dtoh_async(&source, &mut oversized)).is_err());
    assert_eq!(oversized, [u32::MAX; 5]);
    let other = device.new_stream()?;
    let mut wrong_stream = [u32::MAX; 2];
    assert!(clumsy_runtime::block_on(other.memcpy_dtoh_async(&source, &mut wrong_stream)).is_err());
    assert_eq!(wrong_stream, [u32::MAX; 2]);
    let empty = stream.clone_htod::<u32>(&[])?;
    assert!(clumsy_runtime::block_on(stream.clone_dtoh_async(&empty))?.is_empty());

    launch(&stream, &module, &mut work, 2_000_000, 67)?;
    let before = stream.record_event()?;
    let mut untouched = [u32::MAX; 2];
    let mut cancelled = Box::pin(stream.memcpy_dtoh_async(&source, &mut untouched));
    assert!(
        cancelled
            .as_mut()
            .poll(&mut Context::from_waker(std::task::Waker::noop()))
            .is_pending(),
        "cancellation must exercise a readback still waiting for prior work"
    );
    drop(cancelled);
    assert!(
        before.query()?,
        "pending readback drop must drain the submitted transfer"
    );
    assert_eq!(
        untouched,
        [u32::MAX; 2],
        "cancelled readback must not publish host bytes"
    );
    assert_eq!(
        clumsy_runtime::block_on(stream.clone_dtoh_async(&source))?,
        [2, expected(67, 2_000_000), 5, 7]
    );

    // A read into memory its caller owns, longer than two of its extents and
    // dropped while the card still has to write the first two of them.
    let pattern = (0..(70usize << 20) + 4099).map(|i| (i % 251) as u8).collect::<Vec<_>>();
    let mut long = stream.clone_htod(&pattern)?;
    launch(&stream, &module, &mut work, 2_000_000, 71)?;
    let mut dropped = Box::pin(stream.read_into(long.clone(), Vec::with_capacity(pattern.len())));
    assert!(
        dropped
            .as_mut()
            .poll(&mut Context::from_waker(std::task::Waker::noop()))
            .is_pending(),
        "cancellation must exercise a direct read still waiting for prior work"
    );
    let submitted = stream.record_event()?;
    let last = pattern.len() - 1..pattern.len();
    assert!(
        long.slice(last)?.device_ptr_mut(&stream).is_err(),
        "an extent not yet read is not written while the read is pending"
    );
    drop(dropped);
    assert!(
        submitted.query()?,
        "a dropped direct read waits for the card before its memory is released"
    );
    drop(long.device_ptr_mut(&stream)?);
    assert!(
        clumsy_runtime::block_on(stream.read_into(long, Vec::new())).is_err(),
        "a destination shorter than the source is refused"
    );
    println!(
        "ASYNC_DOWNLOAD_PASS {}: pending polls={polls}, wakeups={wakes}, independent task progressed, exact prefix/raw/clone bytes, bounds and stream checks, cancelled destination unchanged, dropped direct read drained",
        B::BACKEND.name()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires explicit CUDA fixture and pinned-memory support"]
fn cuda_async_download() -> Result<()> {
    contract(
        &std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE").expect("CUDA fixture"),
        cuda_launch,
    )
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires explicit HIP fixture and pinned-memory support"]
fn hip_async_download() -> Result<()> {
    contract(
        &std::env::var("CLUMSY_COMPLETION_HIP_IMAGE").expect("HIP fixture"),
        hip_launch,
    )
}
