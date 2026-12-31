use super::{
    LocalBuf,
    TestFile,
};
use crate::{
    Backend,
    IoBuf,
    Runtime,
    buf::ReadBuffers,
    fs::{
        File,
        FixedFallback,
        FixedIo,
        IoStats,
        OpenOptions,
        ReadRequest,
        RegisteredBuffers,
        RouteStats,
        StdFile,
        WriteRequest,
        read_batch,
        write_batch,
    },
};
use futures_util::StreamExt;
use std::{
    io,
    rc::Rc,
};

#[test]
fn physical_deltas_merge_only_new_work_and_fallbacks() {
    let before = IoStats {
        dma_buf: RouteStats {
            reads: 2,
            ..RouteStats::default()
        },
        fallback_selections: 1,
        last_fallback: Some(FixedFallback::DifferentRuntime),
        ..IoStats::default()
    };
    let mut after = before;
    after.dma_buf.completed_bytes = 128;
    after.worker.writes = 1;
    let mut total = IoStats {
        last_fallback: Some(FixedFallback::OrdinaryBackend),
        ..before
    };
    total.merge(after.since(before));
    assert_eq!(total.last_fallback, Some(FixedFallback::OrdinaryBackend));
    assert_eq!(total.dma_buf, after.dma_buf);
    assert_eq!(total.worker.writes, 1);
    assert_eq!(before.since(after), IoStats::default());
    after.fallback_selections += 1;
    assert_eq!(after.since(before).last_fallback, before.last_fallback);
}

#[test]
fn fallback_exact_writes_and_registered_policy_preserve_local_owners() {
    let fixture = TestFile::new();
    let mut runtime = Runtime::builder()
        .backend(Backend::Poll)
        .blocking_workers(1)
        .blocking_capacity(1)
        .build()
        .unwrap();
    runtime.block_on(async {
        let length = 1024 * 1024 + 137;
        let expected = (0..length).map(|n| (n % 251) as u8).collect::<Vec<_>>();
        let owner = Rc::new(());
        let source = LocalBuf {
            bytes: expected.clone(),
            owner: owner.clone(),
            owner_thread: std::thread::current().id(),
        };
        let pointer = source.read_ptr();
        let pool = ReadBuffers::new(length, 1).unwrap();
        let registration = RegisteredBuffers::new(pool.allocations());
        assert!(registration.unavailable_reason().is_some());
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .read_concurrency(1)
            .open(&fixture.path())
            .await
            .unwrap();
        let mut writes =
            write_batch([WriteRequest::new(7, file.clone(), 17, source).registered(&registration, FixedIo::Prefer)]);
        let write = writes.next().await.unwrap();
        write.result.unwrap();
        assert_eq!(write.key, 7);
        assert_eq!(write.completed_bytes, length);
        assert_eq!(write.buffer.read_ptr(), pointer);
        assert_eq!(write.io.worker.writes, 2);
        assert_eq!(write.io.worker.completed_bytes, length as u64);
        assert_eq!(write.io.staging_copy_bytes, length as u64);
        assert_eq!(write.io.fixed.writes, 0);
        drop(write.buffer);
        assert_eq!(Rc::strong_count(&owner), 1);

        let buffer = pool.acquire(length).unwrap();
        let address = buffer.read_ptr();
        let read = ReadRequest::new(9, file.clone(), 17, buffer)
            .registered(&registration, FixedIo::Prefer)
            .read()
            .await;
        read.result.unwrap();
        assert_eq!(read.buffer.read_ptr(), address);
        assert_eq!(read.buffer.as_bytes(), expected);
        assert_eq!(read.io.worker.reads, 2);
        assert_eq!(read.io.staging_copy_bytes, length as u64);
        let denied = WriteRequest::new(0, file.clone(), 0, read.buffer)
            .registered(&registration, FixedIo::Require)
            .write()
            .await;
        assert_eq!(denied.result.unwrap_err().kind(), io::ErrorKind::Unsupported);
        assert!(!denied.submitted);
        assert_eq!(denied.io, IoStats::default());
        assert_eq!(denied.buffer.read_ptr(), address);
        let denied = ReadRequest::new(0, file.clone(), 0, denied.buffer)
            .registered(&registration, FixedIo::Require)
            .read()
            .await;
        assert_eq!(denied.result.unwrap_err().kind(), io::ErrorKind::Unsupported);
        assert!(!denied.submitted);
        drop(denied.buffer);
        assert_eq!(pool.stats().checked_out, 0);
        let empty = WriteRequest::new(0, file.clone(), u64::MAX, Vec::<u8>::new())
            .registered(&registration, FixedIo::Require)
            .write()
            .await;
        empty.result.unwrap();
        assert!(!empty.submitted);
        let invalid = WriteRequest::new(0, file, i64::MAX as u64, vec![1]).write().await;
        assert_eq!(invalid.result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        assert!(!invalid.submitted);
        let stats = registration.io_stats();
        assert_eq!(stats.worker.reads, 2);
        assert_eq!(stats.worker.writes, 2);
        assert_eq!(stats.worker.completions, 4);
        assert_eq!(stats.staging_copy_bytes, 2 * length as u64);
    });
}

#[test]
fn standard_exact_batches_report_actual_routes_and_partial_errors() {
    let fixture = TestFile::new();
    let mut runtime = Runtime::builder().backend(Backend::Poll).build().unwrap();
    runtime.block_on(async {
        let file = File::from(
            StdFile::open_with(
                &fixture.path(),
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .read_concurrency(1),
            )
            .await
            .unwrap(),
        );
        let registration = RegisteredBuffers::new(ReadBuffers::new(32, 1).unwrap().allocations());
        let mut writes = write_batch([
            WriteRequest::new(0, file.clone(), 0, vec![1, 2]).registered(&registration, FixedIo::Prefer),
            WriteRequest::new(1, file.clone(), 2, vec![3, 4]),
        ]);
        while let Some(write) = writes.next().await {
            write.result.unwrap();
            assert_eq!(write.io.standard.writes, 1);
            assert_eq!(write.io.staging_copy_bytes, 0);
        }
        let mut reads = read_batch([
            ReadRequest::new(0, file.clone(), 0, vec![9; 6]),
            ReadRequest::new(1, file.clone(), 0, vec![9; 4]).registered(&registration, FixedIo::Require),
        ]);
        while let Some(read) = reads.next().await {
            if read.key == 0 {
                assert_eq!(read.result.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
                assert_eq!(read.completed_bytes, 4);
                assert_eq!(read.buffer, [1, 2, 3, 4, 9, 9]);
                assert_eq!(read.io.standard.reads, 2);
            } else {
                assert_eq!(read.result.unwrap_err().kind(), io::ErrorKind::Unsupported);
                assert!(!read.submitted);
            }
        }
        let readonly = File::from(StdFile::open(&fixture.path()).await.unwrap());
        let failed = WriteRequest::new((), readonly, 0, vec![7, 8]).write().await;
        assert!(failed.result.is_err());
        assert_eq!(failed.completed_bytes, 0);
        assert_eq!(failed.io.standard.writes, 1);
        assert_eq!(failed.io.standard.errors, 1);
        assert_eq!(failed.buffer, [7, 8]);
    });
}

#[test]
fn fallback_abandoned_requests_report_work_without_inventing_read_copies() {
    use futures_util::FutureExt;
    for write in [false, true] {
        let fixture = TestFile::new();
        std::fs::write(fixture.path(), b"original").unwrap();
        let buffers = ReadBuffers::new(8, 1).unwrap();
        let mut runtime = Runtime::builder()
            .backend(Backend::Poll)
            .blocking_workers(1)
            .blocking_capacity(2)
            .build()
            .unwrap();
        let registered = runtime.block_on(async {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&fixture.path())
                .await
                .unwrap();
            let registered = RegisteredBuffers::new(buffers.allocations());
            let workers = crate::driver::blocking().unwrap();
            let (release, wait) = std::sync::mpsc::channel();
            let mut blocker = Box::pin(crate::blocking_io::execute(workers, (), move |_| {
                Ok(move || wait.recv().map_err(io::Error::other))
            }));
            assert!(blocker.as_mut().now_or_never().is_none());
            let mut buffer = buffers.acquire(8).unwrap();
            buffer.as_bytes_mut().copy_from_slice(b"replaced");
            let mut pending = Box::pin(async {
                if write {
                    WriteRequest::new((), file, 0, buffer)
                        .registered(&registered, FixedIo::Prefer)
                        .write()
                        .await
                } else {
                    ReadRequest::new((), file, 0, buffer)
                        .registered(&registered, FixedIo::Prefer)
                        .read()
                        .await
                }
            });
            assert!(pending.as_mut().now_or_never().is_none());
            drop(pending);
            assert_eq!(buffers.stats().checked_out, 1);
            drop(blocker);
            release.send(()).unwrap();
            registered
        });
        let stats = registered.io_stats();
        assert_eq!(stats.worker.reads, u64::from(!write));
        assert_eq!(stats.worker.writes, u64::from(write));
        assert_eq!(stats.worker.completions, 1);
        assert_eq!(stats.worker.completed_bytes, 8);
        assert_eq!(stats.staging_copy_bytes, if write { 8 } else { 0 });
        assert_eq!(buffers.stats().checked_out, 0);
        assert_eq!(
            std::fs::read(fixture.path()).unwrap(),
            if write { b"replaced" } else { b"original" }
        );
    }
}
