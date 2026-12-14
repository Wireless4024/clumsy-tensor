//! Count only execution after inputs and scratch have been acquired.
#[cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::{
    Contiguous,
    RawTensor,
    memory::Global,
    ops::{
        Add,
        Fma,
        Neg,
    },
};
#[cfg(feature = "alloc")]
use stack_memory::Buffer;
cfg_if::cfg_if! {if #[cfg(feature="alloc")] {use clumsy_compute::memory::Memory;}}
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
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static FREES: Cell<usize> = const { Cell::new(0) };
}
fn note() {
    if ACTIVE.try_with(|x| x.get()).unwrap_or(false) {
        let _ = ALLOCS.try_with(|n| n.set(n.get() + 1));
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note();
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note();
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note();
        System.realloc(p, l, n)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if ACTIVE.try_with(|x| x.get()).unwrap_or(false) {
            let _ = FREES.try_with(|n| n.set(n.get() + 1));
        }
        System.dealloc(p, l);
    }
}
#[global_allocator]
static ALLOCATOR: Count = Count;
#[test]
fn contiguous_ops_allocate_nothing_and_scratch_tracks_all_output_bytes() {
    let a = [2.0f32; 67];
    let b = [3.0f32; 67];
    let mut out = [0.0f32; 67];
    let aa = Global::from(&a);
    let bb = Global::from(&b);
    let dd = Global::from(&mut out);
    let layout = Contiguous::new(67);
    ALLOCS.with(|n| n.set(0));
    ACTIVE.with(|n| n.set(true));
    unsafe {
        RawTensor::new(aa, layout).map2(&RawTensor::new(bb, layout), &RawTensor::new(dd, layout), &Add);
        RawTensor::new(aa, layout).map3(
            &RawTensor::new(bb, layout),
            &RawTensor::new(aa, layout),
            &RawTensor::new(dd, layout),
            &Fma::default(),
        );
        RawTensor::new(aa, layout).map(&RawTensor::new(dd, layout), &Neg);
    }
    ACTIVE.with(|n| n.set(false));
    assert_eq!(ALLOCS.with(|n| n.get()), 0);
    assert_eq!(out, [-2.0; 67]);
    cfg_if::cfg_if! {if #[cfg(feature="alloc")] {
        let mut scratch_storage=Buffer::<f32,67>::new();let scratch=scratch_storage.memory();
        ALLOCS.with(|n|n.set(0));ACTIVE.with(|n|n.set(true));
        unsafe {
            RawTensor::new(aa, layout).map3(
                &RawTensor::new(bb, layout),
                &RawTensor::new(aa, layout),
                &RawTensor::new(scratch, layout),
                &Fma::default(),
            );
        }
        ACTIVE.with(|n|n.set(false));assert_eq!(ALLOCS.with(|n|n.get()),0);
        for i in 0..67 {assert_eq!(unsafe {scratch.get(i)},8.0);}
    }}
}
