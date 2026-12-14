use super::*;
use clumsy_gpu_driver::TransferPool;

fn expected(mut value: u32, iterations: u32) -> u32 {
    for _ in 0..iterations {
        value ^= value << 13;
        value ^= value >> 17;
        value ^= value << 5;
    }
    value
}

fn shared_slab<B: GpuBackend>(image: &str, launch: Launch<B>) -> Result<()> {
    let device = Device::<B>::new(0)?;
    let home = device.new_stream()?;
    let copy = device.new_stream()?;
    let bytes = 64 * 1024 * 1024;
    let pool = TransferPool::new(copy.clone(), bytes, 1)?;
    // SAFETY: this checked fixture has the completion_work packet used by launch.
    let module = unsafe { Module::<B>::load(&device, std::fs::read(image).expect("explicit completion fixture"))? };
    let slab = home.clone_htod(&vec![7u8; bytes + 4])?;
    // SAFETY: the selected initialized four-byte ranges are aligned u32 storage.
    let mut producer = unsafe { slab.slice(0..4)?.reinterpret::<u32>()? };
    // SAFETY: bytes is a multiple of four and this disjoint u32 is initialized.
    let mut independent = unsafe { slab.slice(bytes..bytes + 4)?.reinterpret::<u32>()? };
    let mut origin = device.new_event(true)?;
    let mut producer_end = device.new_event(true)?;
    let mut copy_start = device.new_event(true)?;
    let mut copy_end = device.new_event(true)?;
    let mut compute_start = device.new_event(true)?;
    let mut compute_end = device.new_event(true)?;
    // No explicit stream wait here: only the lease's producer dependency can
    // prevent an early read of the old initialization while this kernel runs.
    launch(&home, &module, &mut producer, 2_000_000, 31)?;
    let source = slab.lease_read(core::slice::from_ref(&(0..4)))?.slice(0..4)?;
    let (proof, _) = clumsy_runtime::block_on(pool.download_leased(pool.acquire(4)?, source)?)?;
    assert_eq!(proof.as_bytes(), expected(31, 2_000_000).to_ne_bytes());
    drop(proof);

    origin.record(&home)?;
    launch(&home, &module, &mut producer, 2_000_000, 17)?;
    producer_end.record(&home)?;
    let lease = slab.lease_read(core::slice::from_ref(&(0..bytes)))?.slice(0..bytes)?;
    assert!(slab.slice(0..4)?.device_ptr_mut(&home).is_err());
    drop(slab.slice(0..4)?.device_ptr(&home)?); // concurrent immutable read
    // Dependency correctness was checked above. This additional wait places the
    // timing start after the producer, so the DMA interval excludes its wait.
    copy.wait_event(&producer_end)?;
    copy_start.record(&copy)?;
    let download = pool.download_leased(pool.acquire(bytes)?, lease)?;
    copy_end.record(&copy)?;
    compute_start.record(&home)?;
    launch(&home, &module, &mut independent, 40_000_000, 23)?;
    compute_end.record(&home)?;
    let (mut host, _) = clumsy_runtime::block_on(download)?;
    if device.completion_mode() == CompletionMode::Cooperative {
        assert!(
            !compute_end.query()?,
            "source readback must not wait for disjoint compute"
        );
    }
    assert_eq!(&host.as_bytes()[..4], &expected(17, 2_000_000).to_ne_bytes());
    assert!(host.as_bytes()[4..].iter().all(|&value| value == 7));
    compute_end.synchronize()?;
    copy_end.synchronize()?;
    let copy_interval = (origin.elapsed_ms(&copy_start)?, origin.elapsed_ms(&copy_end)?);
    let compute_interval = (origin.elapsed_ms(&compute_start)?, origin.elapsed_ms(&compute_end)?);
    let overlap = (copy_interval.1.min(compute_interval.1) - copy_interval.0.max(compute_interval.0)).max(0.);
    eprintln!(
        "shared_slab_native bytes={bytes} producer_ms={:.3} copy_start_ms={:.3} copy_end_ms={:.3} compute_start_ms={:.3} compute_end_ms={:.3} overlap_ms={overlap:.3} pinned_bytes={} slots={}",
        origin.elapsed_ms(&producer_end)?,
        copy_interval.0,
        copy_interval.1,
        compute_interval.0,
        compute_interval.1,
        pool.stats().pinned_bytes,
        pool.stats().slots
    );
    if device.completion_mode() == CompletionMode::Cooperative {
        assert!(overlap > 0., "native event intervals must demonstrate overlap");
    }
    // Restore uses the same registration and copy stream. Its destination must
    // remain unreadable on the home stream until actual completion.
    host.truncate(16);
    host.as_bytes_mut().fill(99);
    let target = slab.lease_write(0..16)?;
    assert!(slab.slice(0..16)?.device_ptr(&home).is_err());
    let upload = pool.upload_leased(host, target)?;
    assert!(slab.slice(0..16)?.device_ptr(&home).is_err());
    drop(clumsy_runtime::block_on(upload)?);
    assert_eq!(home.clone_dtoh(&slab.slice(0..16)?)?, [99u8; 16]);
    assert_eq!((pool.stats().checked_out, pool.stats().peak_checked_out), (0, 1));
    Ok(())
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an explicitly built CUDA completion fixture"]
fn cuda_shared_slab_ranges_overlap_and_preserve_readiness() -> Result<()> {
    shared_slab::<clumsy_gpu_driver::Cuda>(
        &std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE").expect("CUDA fixture path"),
        cuda_launch,
    )
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires an explicitly built HIP completion fixture"]
fn hip_shared_slab_ranges_overlap_and_preserve_readiness() -> Result<()> {
    shared_slab::<clumsy_gpu_driver::Hip>(
        &std::env::var("CLUMSY_COMPLETION_HIP_IMAGE").expect("HIP fixture path"),
        hip_launch,
    )
}
