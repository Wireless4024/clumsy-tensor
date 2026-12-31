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

#[cfg(target_pointer_width = "64")]
#[test]
fn gemm_rejects_wide_fields_needed_for_nonempty_output() {
    let wide = 1usize << 32;
    for (lhs, rhs) in [
        // K=0 still writes every row of the result.
        (DynLayout::contiguous(&[wide, 0]), DynLayout::contiguous(&[0, 1])),
        (DynLayout::strided(&[2, 1], &[wide, 1]), DynLayout::contiguous(&[1, 1])),
    ] {
        let prepared = PreparedMatmul::new(&lhs.unwrap(), &rhs.unwrap()).unwrap();
        let args = prepared.gemm::<f32, f32, f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
        assert!(matches!(args, Err(LayoutError::ArithmeticOverflow)));
    }
}
