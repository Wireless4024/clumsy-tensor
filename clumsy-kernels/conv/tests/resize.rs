#![cfg(feature = "alloc")]
use clumsy_compute::DynLayout;
use clumsy_kernels_conv::{
    PreparedResize2d,
    Resize2dMode as Mode,
    resize::{
        Bilinear,
        Nearest,
        Resize2dArgs,
    },
};
#[test]
fn sampling_bounds_empty_contract_and_guards() {
    let empty = DynLayout::strided(&[0, 1, 2, 3], &[usize::MAX; 4]).unwrap();
    for mode in [Mode::Nearest, Mode::Bilinear { align_corners: false }] {
        let p = PreparedResize2d::new(&empty, [usize::MAX; 2], mode).unwrap();
        let args = p.bind::<f32>(core::ptr::null(), core::ptr::null_mut());
        assert_eq!(args.source_strides, [0; 4]);
        unsafe {
            match mode {
                Mode::Nearest => <Resize2dArgs<f32> as clumsy_compute::Entry<Nearest>>::KERNEL.dispatch(args),
                _ => <Resize2dArgs<f32> as clumsy_compute::Entry<Bilinear>>::KERNEL.dispatch(args),
            }
        };
    }
    let s = DynLayout::contiguous(&[1, 1, 2, 2]).unwrap();
    let values = [1f32, 3., 5., 7.];
    let mut out = [97f32; 11];
    let p = PreparedResize2d::new(&s, [3, 3], Mode::Bilinear { align_corners: true }).unwrap();
    unsafe {
        <Resize2dArgs<f32> as clumsy_compute::Entry<Bilinear>>::KERNEL
            .dispatch(p.bind(values.as_ptr(), out.as_mut_ptr().add(1)));
    }
    assert_eq!(out, [97., 1., 2., 3., 3., 4., 5., 5., 6., 7., 97.]);
    let empty = DynLayout::contiguous(&[1, 1, 0, 2]).unwrap();
    assert!(PreparedResize2d::new(&empty, [1, 1], Mode::Nearest).is_err());
    let huge = DynLayout::strided(&[1, 1, usize::MAX, 1], &[0; 4]).unwrap();
    assert!(PreparedResize2d::new(&huge, [3, 1], Mode::Nearest).is_err());
}
