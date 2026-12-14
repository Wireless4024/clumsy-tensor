use clumsy_compute::{
    Contiguous,
    RawTensor,
    Strided,
    ops::{
        Add,
        Fma,
    },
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
thread_local! { static ACTIVE: Cell<bool> = const { Cell::new(false) }; static ALLOCS: Cell<usize> = const { Cell::new(0) }; }
fn note() {
    if ACTIVE.try_with(|v| v.get()).unwrap_or(false) {
        let _ = ALLOCS.try_with(|v| v.set(v.get() + 1));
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
        System.dealloc(p, l);
    }
}
#[global_allocator]
static ALLOC: Count = Count;

#[test]
fn views_mapping_and_generation_allocate_nothing() {
    let a = [2f32; 67];
    let b = [3f32; 67];
    let c = [4f32; 67];
    let mut output = [0f32; 67];
    ALLOCS.set(0);
    ACTIVE.set(true);
    let a = RawTensor::from_raw_parts(a.as_ptr(), Contiguous::new(67));
    let b = RawTensor::from_raw_parts(b.as_ptr(), Contiguous::new(67));
    let c = RawTensor::from_raw_parts(c.as_ptr(), Contiguous::new(67));
    let out = RawTensor::from_raw_parts_mut(output.as_mut_ptr(), Contiguous::new(67));
    unsafe {
        for _ in 0..100 {
            a.map(&out, &|x: f32| -x);
            a.map2(&b, &out, &Add);
            a.map3(&b, &c, &out, &Fma::default());
            a.copy_to(&out);
            out.fill(7.);
        }
    }
    ACTIVE.set(false);
    assert_eq!(ALLOCS.get(), 0);
    assert_eq!(output, [7.; 67]);
}

#[test]
fn shared_projection_and_strided_scalar_mapping_allocate_nothing() {
    let a = [2f32; 128];
    let b = [3f32; 128];
    let mut output = [0f32; 34];
    let a = RawTensor::from_raw_parts(a.as_ptr(), Strided::new([2, 17], [48, 2]));
    let b = RawTensor::from_raw_parts(b.as_ptr(), Strided::new([2, 17], [0, 2]));
    let out = RawTensor::from_raw_parts_mut(output.as_mut_ptr(), Contiguous::new(34));
    ALLOCS.set(0);
    ACTIVE.set(true);
    unsafe {
        a.map2_scalar(&b, &out, |a, b| a + b);
    }
    ACTIVE.set(false);
    assert_eq!(ALLOCS.get(), 0);
    assert_eq!(output, [5.; 34]);
}

#[cfg(feature = "alloc")]
#[test]
fn prepared_inline_axes_are_built_once_without_allocating() {
    use clumsy_compute::{
        DynLayout,
        LayoutError,
        prepared_axes::{
            PreparedAxes,
            contiguous_output,
        },
    };
    let input = DynLayout::strided(&[3, 17], &[24, 1]).unwrap();
    let calls = Cell::new(0);
    ALLOCS.set(0);
    ACTIVE.set(true);
    let output = contiguous_output::<LayoutError>(input.rank(), |axis| Ok(input.dim(axis))).unwrap();
    let axes = PreparedAxes::<2, _>::normalized::<6>(
        &output,
        |axis| [input.stride(axis), if axis == 0 { 0 } else { 1 }],
        |dims, [lhs, rhs]| {
            calls.set(calls.get() + 1);
            ([dims[0], dims[1]], [lhs[0], lhs[1]], [rhs[0], rhs[1]])
        },
    )
    .unwrap();
    ACTIVE.set(false);
    assert_eq!(ALLOCS.get(), 0);
    assert_eq!(calls.get(), 1);
    assert!(axes.metadata().is_empty());
    assert!(matches!(axes, PreparedAxes::Inline(([3, 17], [24, 1], [0, 1]))));
}
