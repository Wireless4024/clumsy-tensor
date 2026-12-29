#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_gpu_driver::{
    Device,
    GpuBackend,
    TransferPool,
    file_io::{
        IoOptions,
        IoReport,
        IoRoute,
    },
};
use clumsy_runtime::{
    Backend,
    Runtime,
    fs::{
        FixedIo,
        OpenOptions,
        ReadRequest,
        RegisteredBuffers,
        WriteRequest,
    },
};
use std::{
    error::Error,
    path::PathBuf,
    sync::atomic::{
        AtomicUsize,
        Ordering,
    },
};

struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn contract<B: GpuBackend>() -> Result<(), Box<dyn Error>> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let device = Device::<B>::new(0)?;
    let stream = device.new_stream()?;
    let arena = clumsy_runtime::buf::ReadBuffers::regions(4 * 8192, 2 * 8192)?;
    let pool = TransferPool::over(stream.clone(), arena)?;
    let mut neighbor = pool.acquire(8191)?;
    neighbor.as_bytes_mut().fill(0xd1);
    assert_eq!(pool.allocations().count(), 1);
    let allocation = pool.allocations().next().unwrap();
    let mut expected = (0..8192).map(|i| (i % 251) as u8).collect::<Vec<_>>();
    expected[..31].fill(7);
    for backend in [Backend::IoUring, Backend::Poll] {
        let fixture = Fixture(std::env::temp_dir().join(format!(
            "clumsy-file-gpu-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )));
        std::fs::write(&fixture.0, &expected)?;
        let mut runtime = Runtime::builder().backend(backend).build()?;
        runtime.block_on(async {
            let file = OpenOptions::new().read(true).write(true).open(&fixture.0).await?;
            let registered = RegisteredBuffers::new(pool.allocations());
            let policy = if backend == Backend::IoUring {
                assert_eq!(registered.unavailable_reason(), None);
                assert_eq!(registered.registered_bytes(), pool.stats().pinned_bytes);
                FixedIo::Require
            } else {
                assert!(registered.unavailable_reason().is_some());
                FixedIo::Prefer
            };
            for _ in 0..2 {
                let mut whole = pool.acquire(8192)?;
                whole.as_bytes_mut().fill(7);
                assert!(whole.allocation().same_allocation(&allocation));
                let (prefix, payload) = whole.split_at(31)?;
                let read = ReadRequest::new((), file.clone(), 31, payload)
                    .registered(&registered, policy)
                    .read()
                    .await;
                read.result.as_ref().map_err(|e| e.to_string())?;
                let report = IoReport::from_read(IoOptions::default(), &read);
                assert_eq!(report.route, IoRoute::PortableHost);
                assert_eq!(report.direct, Some(false));
                assert_eq!(report.io, read.io);
                let host = prefix.join(read.buffer)?;
                assert_eq!(
                    host.as_bytes().as_ptr(),
                    allocation.address().wrapping_add(8192).cast_const()
                );
                let destination = unsafe { stream.alloc::<u8>(8192)? };
                let (mut host, destination) = pool.upload(host, destination)?.await?;
                host.as_bytes_mut().fill(0);
                let (host, _destination) = pool.download(host, destination)?.await?;
                assert_eq!(host.as_bytes(), expected);
                assert!(host.allocation().same_allocation(&allocation));
                let write = WriteRequest::new((), file.clone(), 0, host)
                    .registered(&registered, policy)
                    .write()
                    .await;
                write.result?;
                assert_eq!(pool.stats().checked_out, 2);
                assert_eq!(pool.stats().pinned_bytes, 4 * 8192);
                if backend == Backend::IoUring {
                    assert_eq!(read.io.fixed.reads, 1);
                    assert_eq!(write.io.fixed.writes, 1);
                    assert_eq!(read.io.staging_copy_bytes + write.io.staging_copy_bytes, 0);
                } else {
                    assert_eq!(read.io.worker.reads, 1);
                    assert_eq!(write.io.worker.writes, 1);
                    assert_eq!(read.io.staging_copy_bytes + write.io.staging_copy_bytes, 8161 + 8192);
                }
                drop(write.buffer);
            }
            if let Some(stats) = registered.registration_stats() {
                assert_eq!(stats.registrations, 1);
            }
            assert_eq!(pool.stats().checked_out, 1);
            assert!(neighbor.as_bytes().iter().all(|&byte| byte == 0xd1));
            println!(
                "REGISTERED_FILE_GPU {} backend={backend:?} backing_bytes={} stats={:?}",
                B::BACKEND.name(),
                pool.stats().pinned_bytes,
                registered.io_stats()
            );
            Ok::<_, Box<dyn Error>>(())
        })?;
        assert_eq!(std::fs::read(&fixture.0)?, expected);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and native io_uring registration"]
fn cuda_registered_file_roundtrip() -> Result<(), Box<dyn Error>> {
    contract::<clumsy_gpu_driver::Cuda>()
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP and native io_uring registration"]
fn hip_registered_file_roundtrip() -> Result<(), Box<dyn Error>> {
    contract::<clumsy_gpu_driver::Hip>()
}
