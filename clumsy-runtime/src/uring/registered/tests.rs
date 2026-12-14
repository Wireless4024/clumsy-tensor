use super::*;
use crate::{
    Backend,
    IoBuf,
    Runtime,
    buf::ReadBuffers,
    fs::registered::Observation,
    fs::{
        File,
        FixedIo,
        OpenOptions,
        ReadRequest,
        RegisteredBuffers,
        WriteRequest,
    },
    sync::pool::Pool,
    uring::{
        Transfer,
        read,
    },
};
use futures_util::FutureExt;
use io_uring::opcode;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{
            AtomicUsize,
            Ordering,
        },
    },
    time::Instant,
};

struct Fixture(PathBuf);
impl Fixture {
    fn new(bytes: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "clumsy-fixed-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn runtime() -> Runtime {
    Runtime::builder()
        .backend(Backend::IoUring)
        .io_entries(4)
        .build()
        .unwrap()
}
fn queued_opcode() -> u32 {
    let driver = crate::driver::uring().unwrap();
    let driver = driver.borrow();
    driver.operations[driver.queued.back().expect("queued payload")]
        .entry
        .get_opcode()
}

#[test]
#[ignore = "requires native io_uring fixed-buffer registration"]
fn native_fixed_regions_exact_progress_reuse_and_errors() {
    let fixture = Fixture::new(&[]);
    let mut runtime = runtime();
    runtime.block_on(async {
        let driver = crate::driver::uring().unwrap();
        driver.borrow_mut().registrations.region_bytes = 4096;
        let pool = ReadBuffers::new(12288, 1).unwrap();
        let registered = RegisteredBuffers::new(pool.allocations());
        assert_eq!(registered.unavailable_reason(), None);
        assert_eq!(registered.regions(), 3);
        assert_eq!(registered.registered_bytes(), 12288);
        let duplicate = RegisteredBuffers::new(pool.allocations());
        assert_eq!(registered.registration_stats().unwrap().registrations, 3);
        drop(registered);
        assert_eq!(duplicate.registration_stats().unwrap().active_regions, 3);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .read_concurrency(1)
            .open(&fixture.0)
            .await
            .unwrap();
        let mut whole = pool.acquire(12288).unwrap();
        whole.as_bytes_mut().fill(9);
        let (prefix, rest) = whole.split_at(31).unwrap();
        let (mut payload, suffix) = rest.split_at(8194).unwrap();
        let expected = (0..8194).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        payload.as_bytes_mut().copy_from_slice(&expected);
        let address = payload.read_ptr();
        let mut pending = Box::pin(
            WriteRequest::new(7, file.clone(), 17, payload)
                .registered(&duplicate, FixedIo::Require)
                .write(),
        );
        assert!(pending.as_mut().now_or_never().is_none());
        assert_eq!(queued_opcode(), opcode::WriteFixed::CODE as u32);
        let write = pending.await;
        write.result.unwrap();
        assert_eq!(write.completed_bytes, expected.len());
        assert_eq!(write.io.fixed.writes, 3);
        assert_eq!(write.io.region_splits, 2);
        assert_eq!(write.io.ordinary.writes, 0);
        assert_eq!(write.io.staging_copy_bytes, 0);
        let mut payload = write.buffer;
        payload.as_bytes_mut().fill(0);
        let mut pending = Box::pin(
            ReadRequest::new(9, file.clone(), 17, payload)
                .registered(&duplicate, FixedIo::Require)
                .read(),
        );
        assert!(pending.as_mut().now_or_never().is_none());
        assert_eq!(queued_opcode(), opcode::ReadFixed::CODE as u32);
        let read = pending.await;
        read.result.unwrap();
        assert_eq!(read.buffer.read_ptr(), address);
        assert_eq!(read.buffer.as_bytes(), expected);
        assert_eq!(read.io.fixed.reads, 3);
        assert_eq!(read.io.fixed.completions, 3);
        assert_eq!(read.io.fixed.completed_bytes, 8194);
        assert_eq!(read.io.region_splits, 2);
        let whole = prefix.join(read.buffer).unwrap().join(suffix).unwrap();
        assert!(whole.as_bytes()[..31].iter().all(|b| *b == 9));
        assert!(whole.as_bytes()[8225..].iter().all(|b| *b == 9));
        drop(whole);

        // A short final range followed by EOF reports completed bytes, never exact success.
        let partial = ReadRequest::new((), file.clone(), 17, pool.acquire(12288).unwrap())
            .registered(&duplicate, FixedIo::Require)
            .read()
            .await;
        assert_eq!(partial.result.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        assert_eq!(partial.completed_bytes, 8194);
        assert_eq!(partial.io.fixed.reads, 4);
        drop(partial.buffer);
        let readonly = File::open(&fixture.0).await.unwrap();
        let failed = WriteRequest::new((), readonly, 0, pool.acquire(8).unwrap())
            .registered(&duplicate, FixedIo::Prefer)
            .write()
            .await;
        assert!(failed.result.is_err());
        assert_eq!(failed.completed_bytes, 0);
        assert_eq!(failed.io.fixed.writes, 1);
        assert_eq!(failed.io.fixed.errors, 1);
        assert_eq!(failed.io.ordinary.writes, 0, "published errors must not replay");
        drop(failed.buffer);
        let denied = ReadRequest::new((), file.clone(), 17, vec![0; 4])
            .registered(&duplicate, FixedIo::Require)
            .read()
            .await;
        assert_eq!(denied.result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        assert!(!denied.submitted);
        let ordinary = ReadRequest::new((), file, 17, vec![0; 4])
            .registered(&duplicate, FixedIo::Prefer)
            .read()
            .await;
        ordinary.result.unwrap();
        assert_eq!(ordinary.io.ordinary.reads, 1);
        assert_eq!(ordinary.io.fixed.reads, 0);
        assert_eq!(
            ordinary.io.last_fallback,
            Some(crate::fs::FixedFallback::OutsideRegisteredAllocation)
        );
        assert_eq!(duplicate.registration_stats().unwrap().registrations, 3);
        assert_eq!(pool.stats().peak_checked_out, 1);
        drop(duplicate);
        assert_eq!(driver.borrow().registrations.stats.active_regions, 0);
        assert_eq!(driver.borrow().registrations.stats.active_bytes, 0);
    });
}

#[test]
#[ignore = "requires native io_uring fixed-buffer registration"]
fn native_fixed_table_admission_release_and_foreign_runtime() {
    let fixture = Fixture::new(b"abcd");
    let mut first = runtime();
    let pool = ReadBuffers::new(8192, 1).unwrap();
    let (retained, driver) = first.block_on(async {
        let driver = crate::driver::uring().unwrap();
        driver.borrow_mut().registrations.region_bytes = 4096;
        let retained = RegisteredBuffers::new(pool.allocations());
        assert_eq!(retained.unavailable_reason(), None);
        let other_pool = ReadBuffers::new(4096, 1).unwrap();
        let other = RegisteredBuffers::new(other_pool.allocations());
        assert_eq!(other.unavailable_reason(), None);
        assert_eq!(retained.registration_stats().unwrap().active_regions, 3);
        // Exercise bounded admission with a tiny bookkeeping capacity. The native
        // sparse table is still the ordinary bounded table; only three slots may be used.
        driver.borrow_mut().registrations.slots.truncate(3);
        let third_pool = ReadBuffers::new(4096, 1).unwrap();
        let denied = RegisteredBuffers::new(third_pool.allocations());
        assert!(denied.unavailable_reason().is_some());
        let file = File::open(&fixture.0).await.unwrap();
        let completion = ReadRequest::new((), file, 0, third_pool.acquire(4).unwrap())
            .registered(&denied, FixedIo::Require)
            .read()
            .await;
        assert_eq!(completion.result.unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert!(!completion.submitted);
        assert_eq!(retained.registration_stats().unwrap().peak_regions, 3);
        drop(other);
        assert_eq!(retained.registration_stats().unwrap().active_regions, 2);
        let replacement = RegisteredBuffers::new(third_pool.allocations());
        assert_eq!(replacement.unavailable_reason(), None);
        drop(replacement);
        (retained, driver)
    });
    let mut second = runtime();
    second.block_on(async {
        let file = File::open(&fixture.0).await.unwrap();
        let denied = ReadRequest::new((), file.clone(), 0, pool.acquire(4).unwrap())
            .registered(&retained, FixedIo::Require)
            .read()
            .await;
        assert_eq!(denied.result.unwrap_err().kind(), io::ErrorKind::Unsupported);
        assert!(!denied.submitted);
        let ordinary = ReadRequest::new((), file, 0, denied.buffer)
            .registered(&retained, FixedIo::Prefer)
            .read()
            .await;
        ordinary.result.unwrap();
        assert_eq!(ordinary.buffer.as_bytes(), b"abcd");
        assert_eq!(ordinary.io.ordinary.reads, 1);
        assert_eq!(
            ordinary.io.last_fallback,
            Some(crate::fs::FixedFallback::DifferentRuntime)
        );
    });
    // Release while its runtime is inactive: no later driver turn is required.
    drop(retained);
    assert_eq!(driver.borrow().registrations.stats.active_regions, 0);
}

#[test]
#[ignore = "requires native io_uring fixed-buffer registration"]
fn native_fixed_cancellation_retains_registration_and_slot() {
    let fixture = Fixture::new(b"abcd");
    for publish in [false, true] {
        let driver = Rc::new(RefCell::new(Uring::new(2).unwrap()));
        let buffers = ReadBuffers::new(4096, 1).unwrap();
        let registration = Registration::new(&driver, buffers.allocations()).unwrap();
        let buffer = buffers.acquire(4096).unwrap();
        let region = registration.select(&driver, buffer.read_ptr() as usize, 4096).unwrap();
        let file = Arc::new(std::fs::File::open(&fixture.0).unwrap());
        let file_owner = Arc::downgrade(&file);
        let admission = Pool::new([()]);
        let observation = Observation::default();
        let mut pending = Box::pin(read(
            driver.clone(),
            file,
            buffer,
            0,
            admission.acquire().now_or_never().unwrap(),
            Transfer::host(Some(region), Some(observation.clone())),
        ));
        assert!(pending.as_mut().now_or_never().is_none());
        if publish {
            let mut driver = driver.borrow_mut();
            driver.publish().unwrap();
            driver.submit(0).unwrap();
        }
        drop(registration);
        drop(pending);
        driver.borrow_mut().reclaim_registrations();
        assert_eq!(driver.borrow().registrations.stats.active_regions, 1);
        assert_eq!(buffers.stats().checked_out, 1);
        assert!(file_owner.upgrade().is_some());
        let wakes = driver.borrow_mut().shutdown().unwrap();
        let retired = driver.borrow_mut().take_retired();
        drop(retired);
        driver.borrow_mut().reclaim_registrations();
        drop(wakes);
        assert_eq!(driver.borrow().registrations.stats.active_regions, 0);
        assert_eq!(buffers.stats().checked_out, 0);
        assert_eq!(admission.checked_out(), 0);
        assert!(file_owner.upgrade().is_none());
        assert_eq!(observation.stats().fixed.reads, u64::from(publish));
        assert_eq!(observation.stats().fixed.completions, u64::from(publish));
    }
}

#[test]
#[ignore = "requires native io_uring; bounded buffered-file comparison"]
fn native_fixed_io_bounded_comparison() {
    let fixture = Fixture::new(&vec![7; 1024 * 1024]);
    let mut runtime = runtime();
    runtime.block_on(async {
        let file = File::open(&fixture.0).await.unwrap();
        let pool = ReadBuffers::new(1024 * 1024, 1).unwrap();
        let begin = Instant::now();
        let registered = RegisteredBuffers::new(pool.allocations());
        let setup_us = begin.elapsed().as_secs_f64() * 1e6;
        assert_eq!(registered.unavailable_reason(), None);
        println!("FIXED_IO_SETUP us={setup_us:.3} regions={} bytes={}", registered.regions(), registered.registered_bytes());
        for (bytes, iterations) in [(4096, 128), (1024 * 1024, 64)] {
            for (trial, fixed) in [false, true, true, false].into_iter().enumerate() {
                // Warm each route before measuring a matched sequential window.
                for _ in 0..8 {
                    let request = ReadRequest::new((), file.clone(), 0, pool.acquire(bytes).unwrap());
                    let request = if fixed { request.registered(&registered, FixedIo::Require) } else { request };
                    request.read().await.result.unwrap();
                }
                let begin = Instant::now();
                let mut observed = 0;
                for _ in 0..iterations {
                    let request = ReadRequest::new((), file.clone(), 0, pool.acquire(bytes).unwrap());
                    let request = if fixed { request.registered(&registered, FixedIo::Require) } else { request };
                    let result = request.read().await;
                    result.result.unwrap();
                    assert_eq!(result.buffer.as_bytes()[bytes - 1], 7);
                    observed += if fixed { result.io.fixed.reads } else { result.io.ordinary.reads };
                }
                let seconds = begin.elapsed().as_secs_f64();
                assert_eq!(observed, iterations);
                println!("FIXED_IO_COMPARE trial={trial} fixed={fixed} bytes={bytes} ops={iterations} us_per_op={:.3} mib_per_s={:.3}", seconds * 1e6 / iterations as f64, bytes as f64 * iterations as f64 / seconds / 1048576.0);
            }
        }
    });
}

#[test]
#[ignore = "requires native io_uring fixed-buffer registration"]
fn native_fixed_quarantine_never_reuses_uncertain_registration() {
    let driver = Rc::new(RefCell::new(Uring::new(2).unwrap()));
    let buffers = ReadBuffers::new(4096, 1).unwrap();
    let registration = Registration::new(&driver, buffers.allocations()).unwrap();
    {
        let mut driver = driver.borrow_mut();
        // State after a failed clear: the allocation/index remain occupied, but
        // no subsequent registration may assume that their kernel state is known.
        driver.registrations.slots[0].as_mut().unwrap().release_error =
            Some(io::Error::other("injected registration release failure"));
        driver.registrations.stats.last_error = Some("injected registration release failure".into());
    }
    drop(registration);
    assert_eq!(driver.borrow().registrations.stats.active_regions, 1);
    let retry = Registration::new(&driver, buffers.allocations());
    assert!(
        retry.is_err(),
        "failed release must quarantine its allocation, not resurrect it"
    );
    let other = ReadBuffers::new(4096, 1).unwrap();
    assert!(Registration::new(&driver, other.allocations()).is_ok());
}

#[test]
#[ignore = "requires native io_uring fixed-buffer registration"]
fn native_fixed_constructor_rolls_back_partial_registration() {
    let mut runtime = runtime();
    runtime.block_on(async {
        let driver = crate::driver::uring().unwrap();
        {
            let mut driver = driver.borrow_mut();
            driver.registrations.region_bytes = 4096;
            driver.registrations.register_error_after = Some(1);
        }
        let buffers = ReadBuffers::new(8192, 1).unwrap();
        let failed = RegisteredBuffers::new(buffers.allocations());
        assert!(failed.unavailable_reason().is_some());
        {
            let mut driver = driver.borrow_mut();
            let stats = &driver.registrations.stats;
            assert_eq!(stats.registrations, 1);
            assert_eq!(stats.failures, 1);
            assert_eq!(stats.active_regions, 0);
            assert_eq!(stats.active_bytes, 0);
            driver.registrations.register_error_after = None;
        }
        let good = RegisteredBuffers::new(buffers.allocations());
        assert_eq!(good.unavailable_reason(), None);
        assert_eq!(good.regions(), 2);
        assert_eq!(good.registration_stats().unwrap().registrations, 3);
        drop(good);
        assert_eq!(driver.borrow().registrations.stats.active_regions, 0);
    });
}

#[test]
#[ignore = "requires native io_uring"]
fn native_fixed_unavailable_keeps_ordinary_ring_usable() {
    let fixture = Fixture::new(b"abcd");
    let mut runtime = runtime();
    runtime.block_on(async {
        crate::driver::uring().unwrap().borrow_mut().registrations.supported = false;
        let buffers = ReadBuffers::new(4096, 1).unwrap();
        let unavailable = RegisteredBuffers::new(buffers.allocations());
        assert!(unavailable.unavailable_reason().is_some());
        let file = File::open(&fixture.0).await.unwrap();
        let required = ReadRequest::new((), file.clone(), 0, buffers.acquire(4).unwrap())
            .registered(&unavailable, FixedIo::Require)
            .read()
            .await;
        assert_eq!(required.result.unwrap_err().kind(), io::ErrorKind::Unsupported);
        assert!(!required.submitted);
        let preferred = ReadRequest::new((), file, 0, required.buffer)
            .registered(&unavailable, FixedIo::Prefer)
            .read()
            .await;
        preferred.result.unwrap();
        assert_eq!(preferred.buffer.as_bytes(), b"abcd");
        assert_eq!(preferred.io.ordinary.reads, 1);
        assert_eq!(preferred.io.fixed.reads, 0);
        assert_eq!(
            preferred.io.last_fallback,
            Some(crate::fs::FixedFallback::RegistrationUnavailable)
        );
    });
}

#[test]
#[ignore = "requires native io_uring; intentionally retains one uncertain 4 KiB operation until process exit"]
fn native_fixed_fatal_submission_retains_mapping_with_ring() {
    let fixture = Fixture::new(b"abcd");
    let driver = Rc::new(RefCell::new(Uring::new(2).unwrap()));
    let buffers = ReadBuffers::new(4096, 1).unwrap();
    let registration = Registration::new(&driver, buffers.allocations()).unwrap();
    let buffer = buffers.acquire(4096).unwrap();
    let region = registration.select(&driver, buffer.read_ptr() as usize, 4096).unwrap();
    let retained_entry = Rc::downgrade(&region.entry);
    let file = Arc::new(std::fs::File::open(&fixture.0).unwrap());
    let file_owner = Arc::downgrade(&file);
    let admission = Pool::new([()]);
    let observation = Observation::default();
    let mut pending = Box::pin(read(
        driver.clone(),
        file,
        buffer,
        0,
        admission.acquire().now_or_never().unwrap(),
        Transfer::host(Some(region), Some(observation.clone())),
    ));
    assert!(pending.as_mut().now_or_never().is_none());
    let error = {
        let mut driver = driver.borrow_mut();
        driver.submit_error = Some(libc::EIO);
        driver.turn(crate::driver::RingWait::No).unwrap_err()
    };
    drop(registration);
    drop(pending);
    assert_eq!(observation.stats().fixed.reads, 1);
    assert_eq!(observation.stats().fixed.completions, 0);
    driver.borrow_mut().retain_unresolved(&error);
    drop(driver);
    assert!(retained_entry.upgrade().is_some());
    assert!(file_owner.upgrade().is_some());
    assert_eq!(buffers.stats().checked_out, 1);
    assert_eq!(admission.checked_out(), 1);
}
