#![cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]

use clumsy_gpu_driver::{
    Device,
    GpuBackend,
    TransferPool,
    file_io::{
        IoOptions,
        IoPolicy,
        IoProvider,
    },
};
use clumsy_runtime::{
    Backend,
    Runtime,
    fs::File,
    transfer,
};
use std::{
    error::Error,
    fs,
    io,
};

type Test = Result<(), Box<dyn Error>>;

fn staged<B: GpuBackend>() -> Test {
    let stream = Device::<B>::new(0)?.new_stream()?;
    let pool = TransferPool::new(stream.clone(), 4096, 1)?;
    let original = stream.clone_htod(&[0x55u8; 8192])?;
    let expected = (0..5000).map(|i| (i % 251) as u8).collect::<Vec<_>>();
    let path = std::env::temp_dir().join(format!("byte-transfer-{}-{}", B::BACKEND.name(), std::process::id()));
    fs::write(&path, &expected)?;
    Runtime::builder().backend(Backend::IoUring).build()?.block_on(async {
        let file = File::open(&path).await?;
        let generation = file.metadata().await?;
        fs::remove_file(&path)?;
        let view = original.slice(23..7123)?;
        let source = file.region(1, 4999)?.checked(generation)?;
        let strict = pool.destination(view.clone()).with_io_options(IoOptions {
            provider: IoProvider::Auto,
            policy: IoPolicy::DirectRequired,
        });
        let denied = transfer(source.clone(), strict).await;
        assert!(denied.result.is_err());
        assert!(!denied.report.io.submitted());
        assert_eq!(pool.stats().peak_checked_out, 0);
        let done = transfer(source, pool.destination(view.clone())).await;
        done.result?;
        assert!(done.report.fallback.is_some());
        assert_eq!(done.report.io.ordinary.reads, 2);
        assert_eq!(done.report.staged_bytes, 4999);
        let bytes = stream.clone_dtoh(&original)?;
        assert_eq!(&bytes[..23], &[0x55; 23]);
        assert_eq!(&bytes[23..5022], &expected[1..]);
        assert!(bytes[5022..].iter().all(|&b| b == 0x55));
        let done = transfer(&expected, done.destination).await;
        done.result?;
        assert_eq!(done.report.staged_bytes, expected.len());
        assert_eq!(stream.clone_dtoh(&view)?[..5000], expected);
        let short = transfer(file.region(0, 5001)?, pool.destination(view)).await;
        assert_eq!(short.result.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        assert_eq!(short.report.staged_bytes, 5000);
        assert_eq!(short.report.completed_bytes, 4096);
        assert_eq!(pool.stats().checked_out, 0);
        assert_eq!(pool.stats().peak_checked_out, 1);
        Ok(())
    })
}

/// A transfer longer than the staging registered for it crosses whole, an
/// extent at a time. A retained pool still refuses what its slot cannot hold.
fn extents<B: GpuBackend>() -> Test {
    const SLOT: usize = 8 << 20;
    let stream = Device::<B>::new(0)?.new_stream()?;
    let long = (0..2 * SLOT + 4099).map(|i| (i % 251) as u8).collect::<Vec<_>>();
    // One slot, a second for a single byte, two whole slots, and a tail after them.
    for bytes in [SLOT, SLOT + 1, 2 * SLOT, long.len()] {
        let expected = &long[long.len() - bytes..];
        let device = clumsy_runtime::block_on(stream.clone_htod_async(expected))?;
        assert!(stream.clone_dtoh(&device)? == expected, "{bytes} bytes up");
        assert!(
            clumsy_runtime::block_on(stream.clone_dtoh_async(&device))? == expected,
            "{bytes} bytes down"
        );
    }
    let device = stream.clone_htod(&long[..SLOT + 1])?;
    let mut short = vec![0xa5u8; SLOT];
    // SAFETY: `short` stays writable through the call, which refuses its length.
    assert!(
        unsafe { clumsy_runtime::block_on(stream.download_raw_async(device.clone(), &raw mut short[..])) }.is_err()
    );
    assert!(
        short.iter().all(|&byte| byte == 0xa5),
        "a refused readback writes nothing"
    );
    let pool = TransferPool::new(stream.clone(), 4096, 2)?;
    assert!(clumsy_runtime::block_on(pool.clone_htod_async(&long[..4097])).is_err());
    let mut read = vec![0u8; SLOT + 1];
    // SAFETY: `read` is as long as the source and stays writable through the call.
    assert!(unsafe { clumsy_runtime::block_on(pool.download_raw_async(device, &raw mut read[..])) }.is_err());
    assert_eq!(pool.stats().checked_out, 0);
    Ok(())
}

/// A read into memory its caller owns lands whole and gives the memory back,
/// whether the memory is new or was used before and wherever it begins.
fn direct<B: GpuBackend>() -> Test {
    const EXTENT: usize = 32 << 20;
    let stream = Device::<B>::new(0)?.new_stream()?;
    let long = (0..2 * EXTENT + (3 << 20) + 4099)
        .map(|i| (i % 251) as u8)
        .collect::<Vec<_>>();
    // A byte, a page and a byte, an extent, an extent and a byte, and a tail after two extents.
    for bytes in [1, 4097, EXTENT, EXTENT + 1, long.len()] {
        let expected = &long[long.len() - bytes..];
        let device = stream.clone_htod(expected)?;
        let mut host = clumsy_runtime::block_on(stream.read_into(device.clone(), Vec::with_capacity(bytes)))?;
        assert!(host == expected, "{bytes} bytes into new memory");
        host.fill(0);
        host.clear();
        let host = clumsy_runtime::block_on(stream.read_into(device.clone(), host))?;
        assert!(host == expected, "{bytes} bytes into memory used before");
        // Memory that begins three bytes into its allocation, after bytes that stay.
        let mut odd = vec![0x11u8; 3];
        odd.reserve_exact(bytes);
        let odd = clumsy_runtime::block_on(stream.read_into(device, odd))?;
        assert!(
            odd[..3] == [0x11; 3] && odd[3..] == *expected,
            "{bytes} bytes past a prefix"
        );
    }
    let empty = stream.clone_htod::<u8>(&[])?;
    assert!(clumsy_runtime::block_on(stream.read_into(empty, vec![7u8; 2]))? == [7, 7]);
    let device = stream.clone_htod(&long[..9])?;
    let full = clumsy_runtime::block_on(stream.read_into(device, Vec::from([7u8; 2])));
    assert!(full.is_err(), "bytes a buffer holds are not room for a read");
    let device = stream.clone_htod(&long[..4097])?;
    assert!(
        clumsy_runtime::block_on(stream.read_into(device.clone(), Vec::with_capacity(4096))).is_err(),
        "a destination shorter than the source is refused"
    );
    let other = Device::<B>::new(0)?.new_stream()?;
    assert!(
        clumsy_runtime::block_on(other.read_into(device, Vec::with_capacity(4097))).is_err(),
        "a source of another stream is refused"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and pinned-memory support"]
fn cuda_direct() -> Test {
    direct::<clumsy_gpu_driver::Cuda>()
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP and pinned-memory support"]
fn hip_direct() -> Test {
    direct::<clumsy_gpu_driver::Hip>()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and pinned-memory support"]
fn cuda_extents() -> Test {
    extents::<clumsy_gpu_driver::Cuda>()
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP and pinned-memory support"]
fn hip_extents() -> Test {
    extents::<clumsy_gpu_driver::Hip>()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and io_uring"]
fn cuda_staged() -> Test {
    staged::<clumsy_gpu_driver::Cuda>()
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP and io_uring"]
fn hip_staged() -> Test {
    staged::<clumsy_gpu_driver::Hip>()
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP, native io_uring DMA-BUF and an explicitly supplied read-only test source"]
fn hip_native() -> Test {
    use std::{
        io::{
            Seek,
            SeekFrom,
        },
        os::unix::fs::FileExt,
        path::PathBuf,
    };
    let path = PathBuf::from(std::env::var_os("CLUMSY_TEST_DMA_BUF_SOURCE").ok_or("missing DMA-BUF source")?);
    let stream = Device::<clumsy_gpu_driver::Hip>::new(0)?.new_stream()?;
    let pool = TransferPool::new(stream.clone(), 65536, 1)?;
    let bytes = 2 << 20;
    let mut expected = vec![0; bytes];
    let mut reference = fs::File::open(&path)?;
    reference.read_exact_at(&mut expected, 4096)?;
    let end = reference.seek(SeekFrom::End(0))?;
    let original = stream.clone_htod(&vec![0x55u8; bytes + 8192])?;
    Runtime::builder().backend(Backend::IoUring).build()?.block_on(async {
        let file = File::open(&path).await?;
        let view = original.slice(4096..4096 + bytes)?;
        let done = transfer(file.region(4096, bytes)?, pool.destination(view)).await;
        done.result?;
        eprintln!("native delivery: {:?}", done.report);
        assert_eq!(done.report.io.dma_buf.completed_bytes, bytes as u64);
        assert_eq!(done.report.staged_bytes, 0);
        assert_eq!(pool.stats().peak_checked_out, 0);
        let actual = stream.clone_dtoh(&original)?;
        assert!(actual[..4096].iter().chain(&actual[4096 + bytes..]).all(|&b| b == 0x55));
        assert!(actual[4096..4096 + bytes] == expected);
        // A later unaligned transfer must still have the buffered descriptor.
        let done = transfer(file.region(4097, 4095)?, done.destination).await;
        done.result?;
        assert_eq!(done.report.io.ordinary.completed_bytes, 4095);
        assert_eq!(done.report.staged_bytes, 4095);
        assert!(stream.clone_dtoh(&done.destination.buffer)?[..4095] == expected[1..4096]);
        let short = transfer(file.region(end - 4096, 8192)?, done.destination).await;
        assert_eq!(short.result.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        assert_eq!(short.report.completed_bytes, 4096);
        assert_eq!(short.report.io.dma_buf.completed_bytes, 4096);
        assert_eq!(short.report.io.ordinary.reads, 0);
        assert_eq!(short.report.staged_bytes, 0);
        Ok(())
    })
}
