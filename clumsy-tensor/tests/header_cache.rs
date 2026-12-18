//! Count actual Tensor owner allocation and release, independently of numerical work.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    DeviceRef,
    DynLayout,
    Tensor,
    TensorPool,
};
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
    hint::black_box,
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
fn published(pool: &TensorPool) -> Tensor {
    let mut block = pool.acquire(72, DeviceRef::Cpu).unwrap();
    unsafe {
        block.cpu_mut().unwrap().as_mut_ptr().write_bytes(0, 72);
    }
    let storage = unsafe { block.into_storage::<f64>().unwrap() };
    Tensor::from_storage(storage, DynLayout::contiguous(&[9]).unwrap(), 0).unwrap()
}
#[test]
fn warm_tensor_publication_and_views_allocate_no_headers() {
    clumsy_tensor::cache::set_enabled(true);
    clumsy_tensor::cache::clear();
    let pool = TensorPool::new(4096);
    let work = || {
        let tensor = published(&pool);
        let view = tensor.reshape(&[3, 3]).unwrap();
        assert_eq!(view.numel(), 9);
        drop(black_box(tensor.clone()));
        drop(black_box(view));
        drop(black_box(tensor));
    };
    work();
    work();
    let counts = measured(|| {
        for _ in 0..1000 {
            work();
        }
    });
    assert_eq!(
        counts,
        [0, 0],
        "backing, boxed return record, Storage Rc, and Tensor Rc should all be warm"
    );
    assert_eq!(pool.stats().hits, 1001);
}

#[test]
fn disabling_header_caches_preserves_the_payload_and_box_cache_control() {
    clumsy_tensor::cache::set_enabled(false);
    clumsy_tensor::PoolCache::set_enabled(true);
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            clumsy_tensor::cache::set_enabled(true);
        }
    }
    let _restore = Restore;
    let pool = TensorPool::new(4096);
    let work = || {
        let tensor = published(&pool);
        drop(black_box(tensor.reshape(&[3, 3]).unwrap()));
        drop(black_box(tensor));
    };
    work();
    let counts = measured(|| {
        for _ in 0..1000 {
            work();
        }
    });
    assert_eq!(
        counts,
        [3000, 3000],
        "two Tensor headers and one Storage header per cycle"
    );
    assert_eq!(pool.stats().hits, 1000);
}

#[test]
fn ordinary_inputs_can_reuse_view_headers_without_joining_a_payload_pool() {
    clumsy_tensor::cache::set_enabled(true);
    clumsy_tensor::cache::clear();
    let input = Tensor::from_slice(&[3u32; 9], &[9]).unwrap();
    let address = input.as_slice::<u32>().unwrap().as_ptr();
    drop(input.reshape(&[3, 3]).unwrap());
    let counts = measured(|| {
        for _ in 0..1000 {
            let view = input.reshape(&[3, 3]).unwrap();
            assert!(view.shares_storage(&input));
            drop(black_box(view));
        }
    });
    assert_eq!(counts, [0, 0]);
    clumsy_tensor::cache::clear();
    assert_eq!(input.as_slice::<u32>().unwrap().as_ptr(), address);
    assert_eq!(input.as_slice::<u32>().unwrap(), [3; 9]);
}

#[clumsy_compute_macros::test]
async fn fresh_leaf_nodes_reuse_backprop_memory_without_reusing_tensor_ids() {
    clumsy_tensor::cache::set_enabled(true);
    clumsy_tensor::cache::clear();
    let input = Tensor::from_slice(&[2f64; 9], &[9]).unwrap();
    drop(input.with_grad().unwrap());
    let mut previous = None;
    let counts = measured(|| {
        for _ in 0..1000 {
            let leaf = input.with_grad().unwrap();
            assert_ne!(leaf.id(), previous);
            previous = leaf.id();
            assert!(leaf.shares_storage(&input));
            drop(black_box(leaf));
        }
    });
    assert_eq!(counts, [0, 0]);
    assert!(!input.requires_grad());
    let x = input.with_grad().unwrap();
    let gradients = backward(&x.mul(&x).await.unwrap(), None, BackwardMode::Detached)
        .await
        .unwrap();
    assert_eq!(gradients.get(&x).unwrap().unwrap().as_slice::<f64>().unwrap(), [4.; 9]);
}
