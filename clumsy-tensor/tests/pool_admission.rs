//! Deterministic external-owner admission, independent of malloc's incidental
//! alignment. Only two byte-array layouts are adjusted by this test allocator.
//! <https://doc.rust-lang.org/std/alloc/trait.GlobalAlloc.html>
use clumsy_tensor::{
    CpuAllocation,
    DeviceRef,
    DynLayout,
    Result,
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
};
struct Controlled;
thread_local! {static FREES:Cell<[usize;2]>=const{Cell::new([0;2])};}
fn backing(layout: Layout) -> (Layout, usize) {
    if layout.align() == 1 && layout.size() == 72 {
        (Layout::from_size_align(73, 8).unwrap(), 1)
    } else if layout.align() == 1 && layout.size() == 80 {
        (Layout::from_size_align(96, 64).unwrap(), 16)
    } else {
        (layout, 0)
    }
}
unsafe impl GlobalAlloc for Controlled {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let (actual, offset) = backing(layout);
        let p = unsafe { System.alloc(actual) };
        if p.is_null() { p } else { unsafe { p.add(offset) } }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let (actual, offset) = backing(layout);
        let p = unsafe { System.alloc_zeroed(actual) };
        if p.is_null() { p } else { unsafe { p.add(offset) } }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        if layout.align() == 1 && [72, 80].contains(&layout.size()) {
            let _ = FREES.try_with(|c| {
                let mut n = c.get();
                n[usize::from(layout.size() == 80)] += 1;
                c.set(n);
            });
        }
        let (actual, offset) = backing(layout);
        unsafe {
            System.dealloc(p.sub(offset), actual);
        }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, bytes: usize) -> *mut u8 {
        let next = unsafe { self.alloc(Layout::from_size_align_unchecked(bytes, layout.align())) };
        if !next.is_null() {
            unsafe {
                core::ptr::copy_nonoverlapping(p, next, layout.size().min(bytes));
                self.dealloc(p, layout);
            }
        }
        next
    }
}
#[global_allocator]
static ALLOCATOR: Controlled = Controlled;

#[test]
fn replacing_a_checked_out_owner_cannot_admit_misaligned_backing() -> Result<()> {
    let pool = TensorPool::new(4096);
    let mut lease = pool.acquire(72, DeviceRef::Cpu)?;
    let replacement = CpuAllocation::from_boxed_slice(vec![1u8; 72].into_boxed_slice());
    assert_eq!(replacement.as_ptr().addr() % 8, 1);
    drop(std::mem::replace(lease.cpu_mut()?, replacement));
    drop(lease);
    assert_eq!(
        pool.stats().cached_blocks,
        0,
        "return is an admission boundary after owner replacement"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn misaligned_import_stays_usable_but_aligned_import_recycles_with_original_layout() -> Result<()> {
    let pool = TensorPool::new(4096);
    let bytes = CpuAllocation::from_boxed_slice(vec![10u8; 72].into_boxed_slice());
    assert_eq!(bytes.layout().align(), 1);
    assert_eq!(bytes.as_ptr().addr() % 8, 1);
    let lease = pool.adopt_cpu(bytes);
    assert_eq!(lease.alignment(), 1);
    let tensor = Tensor::from_storage(unsafe { lease.into_storage::<u8>()? }, DynLayout::contiguous(&[72])?, 0)?;
    assert_eq!(tensor.as_slice::<u8>()?, [10u8; 72]);
    drop(tensor);
    assert_eq!(
        pool.stats().cached_blocks,
        0,
        "misaligned backing must never enter the uniform pool"
    );
    assert_eq!(FREES.with(Cell::get)[0], 1);

    let bytes = CpuAllocation::from_boxed_slice(vec![7u8; 80].into_boxed_slice());
    let pointer = bytes.as_ptr();
    assert_eq!(bytes.layout().align(), 1);
    assert_eq!(pointer.addr() % 32, 16);
    drop(pool.adopt_cpu(bytes));
    assert_eq!(pool.stats().cached_bytes, 80);
    let mut lease = pool.acquire(80, DeviceRef::Cpu)?;
    assert_eq!(lease.cpu_mut()?.as_ptr(), pointer);
    assert_eq!(lease.cpu_mut()?.layout().align(), 1);
    assert_eq!(lease.alignment(), 16);
    unsafe {
        for i in 0..10 {
            lease.cpu_mut()?.as_mut_ptr().cast::<f64>().add(i).write(i as f64);
        }
    }
    let tensor = Tensor::from_storage(
        unsafe { lease.into_storage::<f64>()? },
        DynLayout::contiguous(&[10])?,
        0,
    )?;
    assert_eq!(tensor.storage().alignment(), 16);
    assert_eq!(tensor.as_slice::<f64>()?[9], 9.);
    let mapped = tensor.apply(clumsy_compute::ops::UMul(2f64)).await?;
    assert_eq!(mapped.as_slice::<f64>()?, [0., 2., 4., 6., 8., 10., 12., 14., 16., 18.]);
    assert_eq!(
        tensor.copy().await?.as_slice::<f64>()?,
        tensor.as_slice::<f64>()?.as_ref()
    );
    drop(tensor);
    pool.clear();
    assert_eq!(
        FREES.with(Cell::get)[1],
        1,
        "free through the original byte-array layout"
    );
    Ok(())
}
