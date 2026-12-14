#![cfg(feature = "alloc")]
use clumsy_compute::DynLayout;
use clumsy_kernels_conv::{
    ConvTranspose2dConfig as Config,
    PreparedConvTranspose2d,
    arguments::ConvTranspose2dArgs,
};
#[test]
fn checked_shapes_and_empty_pointer_contract() {
    let s = DynLayout::contiguous(&[2, 4, 3, 4]).unwrap();
    let w = DynLayout::contiguous(&[4, 3, 2, 3]).unwrap();
    let c = Config {
        groups: 2,
        stride: [3, 2],
        dilation: [2, 3],
        padding: [[1, 2], [3, 1]],
        output_padding: [2, 1],
    };
    let p = PreparedConvTranspose2d::new(&s, &w, c).unwrap();
    assert!(p.output_layout().dims().eq([2, 6, 8, 10]));
    for bad in [
        Config {
            output_padding: [3, 1],
            ..c
        },
        Config {
            output_padding: [2, 3],
            ..c
        },
        Config { stride: [0, 1], ..c },
        Config { dilation: [1, 0], ..c },
        Config {
            padding: [[usize::MAX, 1], [0, 0]],
            ..c
        },
        Config {
            stride: [usize::MAX, 1],
            ..c
        },
    ] {
        assert!(PreparedConvTranspose2d::new(&s, &w, bad).is_err());
    }
    let empty = DynLayout::strided(&[2, 0, 2, 3], &[usize::MAX; 4]).unwrap();
    let weights = DynLayout::strided(&[0, 1, 2, 2], &[usize::MAX; 4]).unwrap();
    let p = PreparedConvTranspose2d::new(
        &empty,
        &weights,
        Config {
            groups: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let mut out = vec![97f32; p.output_layout().numel() + 2];
    unsafe {
        <ConvTranspose2dArgs<f32> as clumsy_compute::Entry>::KERNEL.dispatch(p.bind(
            core::ptr::null(),
            core::ptr::null(),
            out.as_mut_ptr().add(1),
        ));
    }
    assert_eq!(out[0], 97.);
    assert_eq!(*out.last().unwrap(), 97.);
    assert!(out[1..out.len() - 1].iter().all(|x| x.to_bits() == 0));
    let empty = DynLayout::contiguous(&[0, 1, 1, 1]).unwrap();
    let one = DynLayout::contiguous(&[1; 4]).unwrap();
    let p = PreparedConvTranspose2d::new(&empty, &one, Config::default()).unwrap();
    unsafe {
        <ConvTranspose2dArgs<f32> as clumsy_compute::Entry>::KERNEL.dispatch(p.bind(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
        ));
    }
}
