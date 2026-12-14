//! Allocation observation around the actual common packet APIs.
#[cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::memory::Global;
use clumsy_compute::{
    Cast,
    F8E4M3FNx2,
    F16x2,
    Simd128,
    Simd512,
};
#[cfg(feature = "alloc")]
use stack_memory::Buffer;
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
fn buffer_splat_map_conversion_and_memory_access_allocate_nothing() {
    #[repr(align(64))]
    struct Output([u8; 128]);
    let mut output = Output([0; 128]);
    ALLOCS.with(|n| n.set(0));
    ACTIVE.with(|n| n.set(true));
    let p = Simd128::<F16x2>::splat(F16x2::from_bits(0x4000_3c00));
    let p = p.map(|x| x.conv::<F8E4M3FNx2>().conv::<F16x2>());
    let words = std::hint::black_box(p.into_words());
    let p = Simd128::<F16x2>::from_words(words);
    unsafe {
        p.reinterpret::<u8>().store(&Global::from(&mut output.0[1..]));
    }
    let q = unsafe { Simd128::load(&Global::from(&output.0[1..])) }.reinterpret::<F16x2>();
    std::hint::black_box(q.into_buffer());
    let a = std::hint::black_box(Simd512::splat(1.0f32));
    unsafe {
        (a + a).store_aligned(&Global::from(output.0.as_mut_ptr().cast::<f32>()));
    }
    std::hint::black_box(
        unsafe { Simd512::load_aligned(&Global::from(output.0.as_ptr().cast::<f32>())) }.into_buffer(),
    );
    ACTIVE.with(|n| n.set(false));
    assert_eq!(ALLOCS.with(|n| n.get()), 0);
}

#[cfg(feature = "alloc")]
#[test]
fn copied_stack_handles_and_io_allocate_nothing() {
    use clumsy_compute::memory::Memory;
    ALLOCS.with(|n| n.set(0));
    FREES.with(|n| n.set(0));
    ACTIVE.with(|n| n.set(true));
    let mut storage = Buffer::<u32, 16>::new();
    let base = storage.memory();
    let acquisition = ALLOCS.with(|n| n.get());
    let alias = base;
    let frees_before = FREES.with(|n| n.get());
    let mut cursor = alias.cast::<u8>().offset_elements(16).cast::<u32>();
    unsafe {
        Simd128::splat(7u32).store(&cursor);
    }
    for _ in 0..4 {
        assert_eq!(unsafe { cursor.load::<u32>() }, 7);
        cursor = cursor.offset_elements(1);
    }
    let after_io = ALLOCS.with(|n| n.get());
    let frees_after = FREES.with(|n| n.get());
    ACTIVE.with(|n| n.set(false));
    assert_eq!(acquisition, 0);
    assert_eq!(after_io, acquisition);
    assert_eq!(frees_before, 0);
    assert_eq!(frees_after, 0);
}

#[test]
fn indexed_views_and_partitions_allocate_nothing() {
    #[repr(align(16))]
    struct Input([u32; 19]);
    let input = Input(core::array::from_fn(|i| i as u32));
    let memory = Global::from(&input.0);
    ALLOCS.with(|n| n.set(0));
    ACTIVE.with(|n| n.set(true));
    let (body, tail) = unsafe { Simd128::split_simd::<true>(&memory, 19) };
    let (a, b) = body.split_at(2);
    let b = b.subslice(0..b.len());
    let mut sum = 0u32;
    for view in [a, b] {
        for i in 0..view.len() {
            sum += unsafe { view.load(i) }.into_buffer().iter().sum::<u32>();
        }
    }
    for i in 0..tail.len() {
        sum += unsafe { tail.load(i) };
    }
    std::hint::black_box(sum);
    ACTIVE.with(|n| n.set(false));
    assert_eq!(sum, 171);
    assert_eq!(ALLOCS.with(|n| n.get()), 0);
    cfg_if::cfg_if! {
        if #[cfg(feature="alloc")] {
            use clumsy_compute::memory::Memory;
            let mut storage=Buffer::<u32,19>::new();let scratch=storage.memory();
            for (i,value) in input.0.iter().enumerate() {unsafe {scratch.set(i, *value);}}
            ALLOCS.with(|n|n.set(0));ACTIVE.with(|n|n.set(true));
            let (body,tail)=unsafe {Simd128::split_simd::<true>(&scratch,19)};
            let mut sum=0u32;
            for i in 0..body.len() {sum+=unsafe {body.load(i)}.into_buffer().iter().sum::<u32>();}
            for i in 0..tail.len() {sum+=unsafe {tail.load(i)};}
            std::hint::black_box(sum);
            ACTIVE.with(|n|n.set(false));
            assert_eq!(sum,171);assert_eq!(ALLOCS.with(|n|n.get()),0);
        }
    }
}
