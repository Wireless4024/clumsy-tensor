//! Count the complete pooled-owner publication path, not just raw checkout.
use clumsy_tensor::{
    Device,
    PoolCache,
    Result,
    TensorPool,
};
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
};
struct Count;
thread_local! {
    static ACTIVE:Cell<bool>=const{Cell::new(false)};
    static COUNTS:Cell<[usize;2]>=const{Cell::new([0;2])};
}
fn note(index: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        let _ = COUNTS.try_with(|c| {
            let mut n = c.get();
            n[index] += 1;
            c.set(n);
        });
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note(0);
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note(0);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note(0);
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        note(1);
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOCATOR: Count = Count;
fn measured(work: impl FnOnce()) -> [usize; 2] {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ACTIVE.with(|a| a.set(false));
        }
    }
    COUNTS.with(|c| c.set([0; 2]));
    ACTIVE.with(|a| a.set(true));
    let stop = Stop;
    work();
    drop(stop);
    COUNTS.with(Cell::get)
}
#[test]
fn warm_publication_and_release_perform_no_global_allocation() -> Result<()> {
    PoolCache::set_enabled(true);
    PoolCache::clear();
    let pool = TensorPool::new(4096);
    let publish = || -> Result<()> {
        let mut block = pool.acquire(72, Device::Cpu.as_ref())?;
        unsafe {
            block.cpu_mut()?.as_mut_ptr().write_bytes(0, 72);
        }
        drop(std::hint::black_box(unsafe { block.into_storage::<f64>()? }));
        Ok(())
    };
    publish()?;
    let counts = measured(|| {
        for _ in 0..1000 {
            publish().unwrap();
        }
    });
    assert_eq!(
        counts,
        [0, 0],
        "warm checkout -> initialize -> publish -> release must not allocate or free"
    );
    assert_eq!(pool.stats().hits, 1000);
    println!(
        "POOLED_PUBLICATION_PASS cycles=1000 allocations={} frees={}",
        counts[0], counts[1]
    );
    Ok(())
}

#[test]
fn disabling_only_the_box_cache_preserves_backing_reuse() -> Result<()> {
    PoolCache::set_enabled(false);
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            PoolCache::set_enabled(true);
        }
    }
    let _restore = Restore;
    let pool = TensorPool::new(4096);
    let publish = || {
        let mut block = pool.acquire(72, Device::Cpu.as_ref()).unwrap();
        unsafe {
            block.cpu_mut().unwrap().as_mut_ptr().write_bytes(0, 72);
        }
        drop(std::hint::black_box(unsafe { block.into_storage::<f64>().unwrap() }));
    };
    publish();
    let counts = measured(|| {
        for _ in 0..1000 {
            publish();
        }
    });
    assert_eq!(
        counts,
        [1000, 1000],
        "disabled cache retains the ordinary Box allocator path"
    );
    assert_eq!(pool.stats().hits, 1000);
    assert_eq!(PoolCache::cached_blocks(), 0);
    Ok(())
}

#[test]
fn cache_is_thread_local_and_bounded_to_one_fixed_record_type() {
    PoolCache::set_enabled(false);
    std::thread::spawn(|| {
        assert!(PoolCache::is_enabled());
        let pool = TensorPool::new(4096);
        let mut values = Vec::new();
        for _ in 0..600 {
            let mut block = pool.acquire(8, Device::Cpu.as_ref()).unwrap();
            unsafe {
                block.cpu_mut().unwrap().as_mut_ptr().write_bytes(0, 8);
            }
            values.push(unsafe { block.into_storage::<u64>().unwrap() });
        }
        drop(values);
        assert_eq!(PoolCache::cached_blocks(), 512);
        assert_eq!(
            pool.stats().cached_blocks,
            128,
            "the payload and Box limits are independent"
        );
        PoolCache::clear();
        assert_eq!(PoolCache::cached_blocks(), 0);
        assert_eq!(
            pool.stats().cached_blocks,
            128,
            "clearing raw Box slots must not clear payload backing"
        );
    })
    .join()
    .unwrap();
    assert!(!PoolCache::is_enabled());
    PoolCache::set_enabled(true);
}
