//! Count owner-thread allocations directly, not by timing the work.
#![feature(local_waker)]

use clumsy_runtime::{
    block_on,
    buf::ReadBuffers,
    fs::{
        File,
        ReadRequest,
        StdFile,
    },
    spawn,
    spawn_detached,
    spawn_local_detached,
};
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
    fs,
};
struct Count;
thread_local! {static ACTIVE:Cell<bool>=const{Cell::new(false)};static ALLOCS:Cell<usize>=const{Cell::new(0)};}
fn note() {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|n| n.set(n.get() + 1));
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note();
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOCATOR: Count = Count;

struct Counting;
impl Drop for Counting {
    fn drop(&mut self) {
        ACTIVE.with(|a| a.set(false));
    }
}
fn start_counting() -> Counting {
    ALLOCS.with(|n| n.set(0));
    ACTIVE.with(|a| a.set(true));
    Counting
}

#[test]
fn local_tasks_inline_through_the_limit_and_skip_detached_join_state() {
    use std::task::Poll;

    fn count_allocations<R>(f: impl FnOnce() -> R) -> (R, usize) {
        let _guard = start_counting();
        (f(), ALLOCS.with(Cell::get))
    }

    fn payload<const N: usize>() -> impl Future<Output = ()> {
        let bytes = [42u8; N];
        std::future::poll_fn(move |_| {
            std::hint::black_box(&bytes);
            Poll::Ready(())
        })
    }

    const LIMIT: usize = if cfg!(debug_assertions) { 2048 } else { 16384 };
    block_on(async {
        // Warm the queues. Measure submission separately from any growth of
        // the runner's task tree.
        spawn(async {}).await.unwrap();
        let (joined, count) = count_allocations(|| spawn(payload::<LIMIT>()));
        assert_eq!(count, 3, "join and cancellation share one allocation");
        joined.await.unwrap();
        let (_, count) = count_allocations(|| spawn_detached(payload::<LIMIT>()));
        assert_eq!(count, 2, "no separate future or join allocation");
        clumsy_runtime::yield_now().await;
        let (_, count) = count_allocations(|| spawn_detached(payload::<{ LIMIT + 1 }>()));
        assert_eq!(count, 3, "oversized futures get a separate allocation");
        clumsy_runtime::yield_now().await;
        let wakes = std::rc::Rc::new(Cell::new(None));
        let observed = wakes.clone();
        let (_, count) = count_allocations(|| {
            spawn_local_detached(move |wake| {
                let (_, count) = count_allocations(|| wake.clone().wake());
                observed.set(Some(count));
                Poll::Ready(())
            });
        });
        assert_eq!(count, 1, "the local callback and its wake share one allocation");
        clumsy_runtime::yield_now().await;
        assert_eq!(wakes.get(), Some(0), "cloning and scheduling a local wake");
    });
}

#[test]
fn twenty_blocking_reads_allocate_nothing_after_open() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join(format!("clumsy-bare-reads-{}", std::process::id()));
    struct Remove(std::path::PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let _remove = Remove(path.clone());
    fs::write(&path, [7u8; 4097])?;
    block_on(async {
        let file = File::from(StdFile::open(&path).await?);
        let expected = file.metadata().await?;
        let pool = ReadBuffers::new(4097, 1)?;
        let mut bytes = pool.acquire(4097)?;
        let stop = start_counting();
        for _ in 0..20 {
            let read = ReadRequest::new((), file.clone(), 0, bytes)
                .checked(expected)
                .read()
                .await;
            read.result?;
            assert_eq!(read.completed_bytes, 4097);
            bytes = read.buffer;
            assert_eq!(bytes.as_bytes(), &[7; 4097]);
        }
        drop(stop);
        assert_eq!(
            ALLOCS.with(Cell::get),
            0,
            "reused blocking requests must not allocate scheduling or payload objects"
        );
        Ok::<_, std::io::Error>(())
    })?;
    println!("BLOCKING_ALLOCATION_PASS: twenty positional reads, zero measured heap allocations");
    Ok(())
}
