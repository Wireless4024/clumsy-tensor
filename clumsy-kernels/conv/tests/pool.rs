#![cfg(feature = "alloc")]
use clumsy_compute::DynLayout;
use clumsy_kernels_conv::{
    Pool2dConfig as Config,
    PreparedPool2d,
    pool::{
        Average,
        Maximum,
        Pool2dArgs,
        WithWinners,
    },
};
#[test]
fn full_window_preparation_and_empty_pointer_contract() {
    let s = DynLayout::contiguous(&[2, 3, 5, 7]).unwrap();
    let p = PreparedPool2d::new(
        &s,
        Config {
            kernel: [3, 2],
            stride: [2, 3],
        },
    )
    .unwrap();
    assert!(p.output_layout().dims().eq([2, 3, 2, 2]));
    for c in [
        Config::new([0, 1]),
        Config {
            kernel: [1; 2],
            stride: [1, 0],
        },
        Config::new([usize::MAX, 2]),
    ] {
        assert!(PreparedPool2d::new(&s, c).is_err());
    }
    let s = DynLayout::strided(&[0, 1, 5, 7], &[usize::MAX; 4]).unwrap();
    let p = PreparedPool2d::new(&s, Config::new([2; 2])).unwrap();
    let args = p.bind::<f32>(core::ptr::null(), core::ptr::null_mut());
    assert_eq!(args.source_strides, [0; 4]);
    unsafe {
        <Pool2dArgs<f32> as clumsy_compute::Entry<Average>>::KERNEL.dispatch(args);
        <Pool2dArgs<f32> as clumsy_compute::Entry<Maximum>>::KERNEL
            .dispatch(p.bind(core::ptr::null(), core::ptr::null_mut()));
    }
    let s = DynLayout::contiguous(&[1, 1, 2, 2]).unwrap();
    let p = PreparedPool2d::new(&s, Config::new([2; 2])).unwrap();
    let source = [-4f32, -3., -2., -1.];
    let mut out = [97f32; 3];
    unsafe {
        <Pool2dArgs<f32> as clumsy_compute::Entry<Maximum>>::KERNEL
            .dispatch(p.bind(source.as_ptr(), out.as_mut_ptr().add(1)));
    }
    assert_eq!(out, [97., -1., 97.]);
    unsafe {
        <Pool2dArgs<f32> as clumsy_compute::Entry<Average>>::KERNEL
            .dispatch(p.bind(source.as_ptr(), out.as_mut_ptr().add(1)));
    }
    assert_eq!(out, [97., -2.5, 97.]);
    let mut winners = [99u8; 3];
    let mut args = p.bind(source.as_ptr(), &mut out[1]);
    args.winners = clumsy_compute::memory::Global::new_mut(&mut winners[1]);
    // SAFETY: one full window; both guarded outputs have one writable slot.
    unsafe {
        <Pool2dArgs<f32> as clumsy_compute::Entry<WithWinners>>::KERNEL.dispatch(args);
    }
    assert_eq!(out, [97., -1., 97.]);
    assert_eq!(winners, [99, 3, 99]);
}
