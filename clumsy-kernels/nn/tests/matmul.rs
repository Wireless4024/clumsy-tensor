#![cfg(feature = "alloc")]
use clumsy_compute::{
    DynLayout,
    LayoutError,
};
use clumsy_kernels_nn::{
    PrepareError,
    PreparedMatmul,
};

#[test]
fn exported_cpu_entry_writes_only_its_output_domain() {
    let a = [99f32, 1., 2., 3., 4., 5., 6., 99.];
    let b = [99f32, 7., 8., 9., 10., 11., 12., 99.];
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[1, 2, 3]).unwrap(),
        &DynLayout::contiguous(&[1, 1, 3, 2]).unwrap(),
    )
    .unwrap();
    assert!(prepared.metadata().is_empty());
    assert!(prepared.output_layout().dims().eq([1, 1, 2, 2]));
    let mut output = [99f32; 6];
    let args = prepared.bind(
        a.as_ptr().wrapping_add(1),
        b.as_ptr().wrapping_add(1),
        output.as_mut_ptr().wrapping_add(1),
    );
    assert_eq!(args.kernel().name(), "clumsy_matmul_f32");
    unsafe {
        args.dispatch();
    }
    assert_eq!(output, [99., 58., 64., 139., 154., 99.]);
    assert_eq!(a, [99., 1., 2., 3., 4., 5., 6., 99.]);
    assert_eq!(b, [99., 7., 8., 9., 10., 11., 12., 99.]);
}

#[test]
fn empty_contractions_initialize_output_without_touching_input_or_strides() {
    let left = DynLayout::strided(&[1, 2, 0], &[usize::MAX; 3]).unwrap();
    let right = DynLayout::strided(&[1, 1, 0, 3], &[usize::MAX; 4]).unwrap();
    let prepared = PreparedMatmul::new(&left, &right).unwrap();
    assert!(prepared.metadata().is_empty());
    assert!(prepared.output_layout().dims().eq([1, 1, 2, 3]));
    let mut output = [f64::NAN; 6];
    unsafe {
        prepared
            .bind(core::ptr::null(), core::ptr::null(), output.as_mut_ptr())
            .dispatch();
    }
    assert!(output.iter().all(|v| v.to_bits() == 0));
    let empty = PreparedMatmul::new(
        &DynLayout::contiguous(&[0, 3]).unwrap(),
        &DynLayout::contiguous(&[3, 2]).unwrap(),
    )
    .unwrap();
    unsafe {
        empty
            .bind::<f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut())
            .dispatch();
    }
}

#[test]
fn preparation_checks_shapes_even_for_empty_work_and_rejects_output_overflow() {
    let layout = |dims: &[usize]| DynLayout::contiguous(dims).unwrap();
    assert!(matches!(
        PreparedMatmul::new(&layout(&[3]), &layout(&[3, 2])),
        Err(PrepareError::Rank { .. })
    ));
    assert!(matches!(
        PreparedMatmul::new(&layout(&[0, 3]), &layout(&[4, 2])),
        Err(PrepareError::Inner { .. })
    ));
    assert!(matches!(
        PreparedMatmul::new(&layout(&[0, 2, 3]), &layout(&[2, 3, 4])),
        Err(PrepareError::Broadcast { .. })
    ));
    let prepared = PreparedMatmul::new(&layout(&[0, 2, 3]), &layout(&[1, 3, 4])).unwrap();
    assert!(prepared.output_layout().dims().eq([0, 2, 4]));
    let huge = DynLayout::strided(&[usize::MAX, 0], &[0, 0]).unwrap();
    assert!(matches!(
        PreparedMatmul::new(&huge, &layout(&[0, 2])),
        Err(PrepareError::Layout(LayoutError::ArithmeticOverflow))
    ));
}
