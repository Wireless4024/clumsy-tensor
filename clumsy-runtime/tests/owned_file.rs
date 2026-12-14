use clumsy_runtime::{
    Backend,
    IoBufMut,
    Runtime,
    block_on,
    block_on_bare,
    buf::ReadBuffers,
    fs::{
        File,
        FixedIo,
        OpenOptions,
        ReadRequest,
        RegisteredBuffers,
        StdFile,
    },
    transfer,
};
use std::{
    fs,
    io,
    path::PathBuf,
};
struct Fixture(PathBuf);
impl Fixture {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("clumsy-range-{}-{label}", std::process::id()));
        let bytes = (0..20 * 4097).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        fs::write(&path, bytes).unwrap();
        Self(path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn transfer_embedded_and_leased_views_preserves_owners_and_guards() -> io::Result<()> {
    let bytes = [1u8, 2, 3, 4, 5];
    let pool = ReadBuffers::new(7, 1)?;
    let mut slot = pool.acquire(7)?;
    slot.as_bytes_mut().fill(99);
    let done = block_on_bare(transfer(&bytes[1..4], slot.slice_mut(2..6)));
    done.result?;
    assert_eq!(done.report.completed_bytes, 3);
    assert!(!done.report.io.submitted());
    let slot = done.destination.into_inner();
    assert_eq!(slot.as_bytes(), &[99, 99, 2, 3, 4, 99, 99]);
    let denied = block_on_bare(transfer(slot, vec![9u8; 2].into_boxed_slice()));
    assert_eq!(denied.result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
    assert_eq!(denied.report.completed_bytes, 0);
    assert_eq!(&*denied.destination, &[9; 2]);
    let done = block_on_bare(transfer(denied.source, Vec::with_capacity(17)));
    done.result?;
    assert_eq!(done.destination, done.source.as_bytes());
    drop(done.source);
    assert_eq!(pool.stats().checked_out, 0);
    Ok(())
}

#[test]
fn transfer_staging_forwards_only_complete_chunks() -> io::Result<()> {
    let input = Fixture::new("transfer-source");
    let output = Fixture::new("transfer-sink");
    fs::write(&input.0, b"0123456789")?;
    block_on_bare(async {
        let file = File::from(StdFile::open(&input.0).await?);
        let sink = File::from(StdFile::create(&output.0).await?);
        let pool = ReadBuffers::new(4, 1)?;
        let done = transfer(file.region(0, 11)?, sink.sink_at(0, &pool)).await;
        assert_eq!(done.result.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        assert_eq!(done.report.staged_bytes, 10);
        assert_eq!(done.report.completed_bytes, 8);
        assert_eq!(done.report.io.standard.writes, 2);
        assert_eq!(fs::read(&output.0)?, b"01234567");
        assert_eq!(pool.stats().checked_out, 0);
        let busy = pool.acquire(4)?;
        let denied = transfer(b"xyz", sink.sink_at(2, &pool)).await;
        assert_eq!(denied.result.unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert!(!denied.report.io.submitted());
        drop(busy);
        let done = transfer(denied.source, denied.destination).await;
        done.result?;
        assert_eq!(fs::read(&output.0)?, b"01xyz567");
        let invalid = transfer(b"abcde", sink.sink_at(i64::MAX as u64 - 4, &pool)).await;
        assert_eq!(invalid.result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        assert!(!invalid.report.io.submitted());
        let empty = transfer(file.region(u64::MAX, 0)?, sink.sink_at(u64::MAX, &pool)).await;
        empty.result?;
        assert!(!empty.report.io.submitted());
        Ok(())
    })
}

fn transfer_registered(backend: Backend, label: &str) -> io::Result<()> {
    let fixture = Fixture::new(label);
    let mut runtime = Runtime::builder().backend(backend).build()?;
    let pool = ReadBuffers::new(4096, 1)?;
    runtime.block_on(async {
        let file = OpenOptions::new().read(true).write(true).open(&fixture.0).await?;
        let meta = file.metadata().await?;
        let registration = RegisteredBuffers::new(pool.allocations());
        let region = file.region(11, 257)?.checked(meta)?;
        #[cfg(target_os = "linux")]
        {
            let strict = region.clone().registered(&registration, FixedIo::Require);
            assert!(matches!(
                strict.prepare_dma_buf(|| panic!("host registration is mandatory")).await,
                Err(e) if e.kind() == io::ErrorKind::Unsupported
            ));
        }
        let slot = pool.acquire(4096)?;
        let address = slot.as_bytes().as_ptr();
        let done = transfer(region.clone().registered(&registration, FixedIo::Prefer), slot).await;
        done.result?;
        assert_eq!(done.destination.as_bytes().as_ptr(), address);
        assert_eq!(done.destination.as_bytes()[..257], fs::read(&fixture.0)?[11..268]);
        assert_eq!(done.report.staged_bytes, 0);
        assert_eq!(done.report.completed_bytes, 257);
        if backend == Backend::Poll {
            assert_eq!(done.report.io.worker.reads, 1);
            assert_eq!(done.report.io.fallback_selections, 1);
            let strict = transfer(
                region.clone().registered(&registration, FixedIo::Require),
                done.destination,
            )
            .await;
            assert_eq!(strict.result.unwrap_err().kind(), io::ErrorKind::Unsupported);
            assert!(!strict.report.io.submitted());
        } else {
            assert_eq!(done.report.io.fixed.reads, 1);
            assert_eq!(done.report.io.fallback_selections, 0);
            drop(done.destination);
        }
        let overlap = transfer(region.clone(), file.sink_at(12, &pool)).await;
        assert_eq!(overlap.result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        assert!(!overlap.report.io.submitted());
        fs::OpenOptions::new().write(true).open(&fixture.0)?.set_len(300)?;
        let changed = transfer(region, Vec::with_capacity(300)).await;
        assert_eq!(changed.result.unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(!changed.report.io.submitted());
        assert!(changed.destination.is_empty());
        Ok::<_, io::Error>(())
    })?;
    assert_eq!(pool.stats().checked_out, 0);
    Ok(())
}

#[test]
fn transfer_poll_preserves_fixed_buffer_policy() -> io::Result<()> {
    transfer_registered(Backend::Poll, "transfer-poll")
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native io_uring fixed-buffer registration"]
fn transfer_uring_uses_registered_final_storage() -> io::Result<()> {
    transfer_registered(Backend::IoUring, "transfer-uring")
}

#[test]
fn direct_reads_reuse_buffer_and_validate_generation() -> io::Result<()> {
    block_on(async {
        let f = Fixture::new("blocking");
        let file = File::from(StdFile::open(&f.0).await?);
        let expected = file.metadata().await?;
        let pool = ReadBuffers::new(4097, 1)?;
        let mut bytes = pool.acquire(4097)?;
        let address = bytes.as_bytes().as_ptr();
        for i in 0..20 {
            let read = ReadRequest::new(i, file.clone(), (i * 4097) as u64, bytes)
                .checked(expected)
                .read()
                .await;
            read.result?;
            assert_eq!(read.completed_bytes, 4097);
            bytes = read.buffer;
            assert_eq!(address, bytes.as_bytes().as_ptr());
            assert!(
                bytes
                    .as_bytes()
                    .iter()
                    .enumerate()
                    .all(|(j, v)| *v == ((i * 4097 + j) % 251) as u8)
            );
        }
        bytes.as_bytes_mut().fill(9);
        let read = ReadRequest::new((), file.clone(), u64::MAX, bytes)
            .checked(expected)
            .read()
            .await;
        assert!(read.result.is_err());
        assert!(!read.submitted);
        assert_eq!(read.buffer.as_bytes(), &[9; 4097]);
        fs::OpenOptions::new().write(true).open(&f.0)?.set_len(8)?;
        let read = ReadRequest::new((), file, 0, read.buffer)
            .checked(expected)
            .read()
            .await;
        assert!(read.result.is_err());
        assert!(!read.submitted);
        Ok(())
    })
}
#[test]
fn leases_bound_memory_and_forget_never_reuses_an_active_slot() -> io::Result<()> {
    let pool = ReadBuffers::new(4097, 2)?;
    let mut a = pool.acquire(4097)?;
    let b = pool.acquire(17)?;
    a.as_bytes_mut().fill(7);
    let first = a.as_bytes().as_ptr();
    assert!(pool.acquire(1).is_err());
    drop(a);
    let a = pool.acquire(4097)?;
    assert_eq!(a.as_bytes().as_ptr(), first);
    assert_eq!(a.as_bytes(), &[7; 4097]);
    std::mem::forget(a);
    drop(b);
    let b = pool.acquire(17)?;
    assert_ne!(b.as_bytes().as_ptr(), first);
    assert_eq!(pool.stats().allocated_bytes, 8194);
    assert_eq!(pool.stats().peak_checked_out, 2);
    drop(pool);
    assert_eq!(b.as_bytes(), b.as_bytes());
    assert_eq!(b.as_bytes().len(), 17);
    Ok(())
}
#[test]
fn parallel_file_reads_fill_disjoint_regions_of_one_backing() -> io::Result<()> {
    use futures_util::StreamExt;
    let f = Fixture::new("regions");
    let mut runtime = clumsy_runtime::Runtime::builder()
        .backend(clumsy_runtime::Backend::Poll)
        .build()?;
    let pool = ReadBuffers::new(32, 1)?;
    runtime.block_on(async {
        let file = File::open(&f.0).await?;
        let mut buffer = pool.acquire(32)?;
        let base = buffer.as_bytes().as_ptr();
        buffer.as_bytes_mut().fill(0);
        let (prefix, tail) = buffer.split_at(3)?;
        let (first, tail) = tail.split_at(9)?;
        let (gap, tail) = tail.split_at(8)?;
        let (second, suffix) = tail.split_at(11)?;
        let mut regions = clumsy_runtime::fs::read_batch([
            ReadRequest::new(0, file.clone(), 100, first),
            ReadRequest::new(1, file, 217, second),
        ])
        .collect::<Vec<_>>()
        .await;
        regions.sort_by_key(|read| read.key);
        let mut regions = regions.into_iter();
        let first = regions.next().unwrap();
        first.result?;
        let second = regions.next().unwrap();
        second.result?;
        assert!(pool.try_acquire(1)?.is_none());
        let buffer = prefix
            .join(first.buffer)?
            .join(gap)?
            .join(second.buffer)?
            .join(suffix)?;
        let bytes = buffer.as_bytes();
        assert_eq!(bytes.as_ptr(), base);
        assert!(bytes[3..12].iter().copied().eq((100..109).map(|i| (i % 251) as u8)));
        assert!(bytes[20..31].iter().copied().eq((217..228).map(|i| (i % 251) as u8)));
        assert_eq!(&bytes[12..20], &[0; 8]);
        Ok(())
    })
}
