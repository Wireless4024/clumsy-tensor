//! Device memory lent between two processes on one card. The lender starts this test binary
//! again as the borrower and hands it the descriptor as its standard input.
#![cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]

use clumsy_gpu_driver::{
    Device,
    GpuBackend,
    Lent,
};
use std::{
    error::Error,
    os::fd::{
        FromRawFd,
        OwnedFd,
    },
    process::{
        Command,
        Stdio,
    },
};

const LENT: &str = "CLUMSY_TEST_LENT";

fn pattern(bytes: usize) -> Vec<u8> {
    (0..bytes).map(|at| (at * 31 + at / 4096 + 7) as u8).collect()
}

/// Lend a slab that is not a whole number of the card's units, let another process fill it and
/// leave, then read it back and release it.
fn lender<B: GpuBackend>(borrower: &str) -> Result<(), Box<dyn Error>> {
    let stream = Device::<B>::new(0)?.new_stream()?;
    let (slab, lent) = stream.lend((5 << 20) + 4096)?;
    assert!(lent.bytes >= (5 << 20) + 4096);
    assert_eq!(slab.len(), lent.bytes);
    let card = stream.context().card()?.map(|byte| format!("{byte:02x}")).concat();
    let description = format!("{}:{}:{card}", lent.offset, lent.bytes);
    let status = Command::new(std::env::current_exe()?)
        .args(["--exact", borrower, "--ignored", "--nocapture"])
        .env(LENT, description)
        .stdin(Stdio::from(lent.descriptor))
        .status()?;
    assert!(status.success(), "the borrower failed: {status}");
    assert!(stream.clone_dtoh(&slab)? == pattern(lent.bytes));
    drop(slab);
    stream.synchronize()?;
    Ok(())
}

/// Map what the lender described and fill it in two copies from this process's own memory.
fn borrower<B: GpuBackend>() -> Result<(), Box<dyn Error>> {
    let Ok(description) = std::env::var(LENT) else {
        return Ok(());
    };
    let mut fields = description.split(':');
    let offset = fields.next().ok_or("offset")?.parse()?;
    let bytes = fields.next().ok_or("bytes")?.parse()?;
    let card = fields.next().ok_or("card")?;
    // SAFETY: the lender passed the descriptor as this process's standard input.
    let descriptor = unsafe { OwnedFd::from_raw_fd(0) };
    let stream = Device::<B>::new(0)?.new_stream()?;
    assert_eq!(
        stream.context().card()?.map(|byte| format!("{byte:02x}")).concat(),
        card
    );
    // SAFETY: the lender's own description of the memory behind the descriptor.
    let slot = unsafe {
        stream.borrow(&Lent {
            descriptor,
            offset,
            bytes,
        })?
    };
    let source = stream.clone_htod(&pattern(bytes))?;
    let middle = bytes / 2 + 123;
    for range in [0..middle, middle..bytes] {
        let reading = source.lease_read(std::slice::from_ref(&range))?.slice(range.clone())?;
        let (read, written) = clumsy_runtime::block_on(stream.copy(reading, slot.lease_write(range.clone())?)?)?;
        assert_eq!((read.len(), written.len()), (range.len(), range.len()));
    }
    assert!(stream.clone_dtoh(&slot)? == pattern(bytes));
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and room for a second process on the card"]
fn cuda_lends_to_another_process() -> Result<(), Box<dyn Error>> {
    lender::<clumsy_gpu_driver::Cuda>("cuda_borrows_from_its_launcher")
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA; the lending test starts it with a descriptor"]
fn cuda_borrows_from_its_launcher() -> Result<(), Box<dyn Error>> {
    borrower::<clumsy_gpu_driver::Cuda>()
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP and room for a second process on the card"]
fn hip_lends_to_another_process() -> Result<(), Box<dyn Error>> {
    lender::<clumsy_gpu_driver::Hip>("hip_borrows_from_its_launcher")
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP; the lending test starts it with a descriptor"]
fn hip_borrows_from_its_launcher() -> Result<(), Box<dyn Error>> {
    borrower::<clumsy_gpu_driver::Hip>()
}
