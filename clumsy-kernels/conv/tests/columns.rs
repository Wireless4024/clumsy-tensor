#![cfg(feature = "alloc")]
use clumsy_compute::{
    BF16,
    DynLayout,
    F16,
};
use clumsy_kernels_conv::{
    Patch1dConfig,
    Patch2dConfig,
    PreparedColumns,
    columns::{
        ColumnsArgs,
        Fold,
        Unfold,
    },
};

#[test]
fn patch_copy_bits_and_ordered_overlap_sums() {
    let cfg = Patch1dConfig::new(3);
    let source = [1f32, 2., 3., 4.];
    let p = PreparedColumns::unfold1d(&DynLayout::contiguous(&[1, 1, 4]).unwrap(), cfg).unwrap();
    let mut columns = [97f32; 8];
    unsafe {
        <ColumnsArgs<f32> as clumsy_compute::Entry<Unfold>>::KERNEL
            .dispatch(p.bind(source.as_ptr(), columns.as_mut_ptr().add(1)));
    }
    assert_eq!(columns, [97., 1., 2., 2., 3., 3., 4., 97.]);
    let p = PreparedColumns::fold1d(p.output_layout(), 4, cfg).unwrap();
    let mut output = [97f32; 6];
    unsafe {
        <ColumnsArgs<f32> as clumsy_compute::Entry<Fold>>::KERNEL
            .dispatch(p.bind(columns.as_ptr().add(1), output.as_mut_ptr().add(1)));
    }
    assert_eq!(output, [97., 1., 4., 6., 4., 97.]);
    let bits = [f32::from_bits(0x7fc12345), -0., f32::from_bits(1)];
    let p = PreparedColumns::unfold1d(&DynLayout::contiguous(&[1, 1, 3]).unwrap(), Patch1dConfig::new(1)).unwrap();
    let mut copy = [0f32; 3];
    unsafe {
        <ColumnsArgs<f32> as clumsy_compute::Entry<Unfold>>::KERNEL.dispatch(p.bind(bits.as_ptr(), copy.as_mut_ptr()));
    }
    assert_eq!(copy.map(f32::to_bits), bits.map(f32::to_bits));
    // At image position two, taps 0/1/2 read source offsets 2/4/6.
    let p = PreparedColumns::fold1d(&DynLayout::contiguous(&[1, 3, 3]).unwrap(), 5, cfg).unwrap();
    macro_rules! narrow {($($ty:ty=>$large:expr),+) => {$(
        let mut values=[<$ty>::from_f32(0.);9];
        values[2]=<$ty>::from_f32($large);values[4]=<$ty>::from_f32(1.);values[6]=<$ty>::from_f32(-$large);
        let mut out=[<$ty>::from_f32(97.);5];unsafe {<ColumnsArgs<$ty> as clumsy_compute::Entry<Fold>>::KERNEL.dispatch(p.bind(values.as_ptr(),out.as_mut_ptr()));}
        assert_eq!(out[2],<$ty>::from_f32(1.));
    )+};}
    narrow!(F16=>2048.,BF16=>256.);
    for values in [[16_777_216f32, 1., -16_777_216.], [1., 16_777_216., -16_777_216.]] {
        let mut input = [0f32; 9];
        for (at, value) in [2, 4, 6].into_iter().zip(values) {
            input[at] = value;
        }
        let mut out = [0f32; 5];
        unsafe {
            <ColumnsArgs<f32> as clumsy_compute::Entry<Fold>>::KERNEL
                .dispatch(p.bind(input.as_ptr(), out.as_mut_ptr()));
        }
        assert_eq!(out[2], 0.);
    }
}
#[test]
fn patch_geometry_empty_initialization_and_rejection() {
    let image = DynLayout::contiguous(&[2, 3, 5, 7]).unwrap();
    let cfg = Patch2dConfig {
        kernel: [2, 3],
        stride: [2, 3],
        dilation: [2, 1],
        padding: [[1, 2], [2, 1]],
    };
    let p = PreparedColumns::unfold2d(&image, cfg).unwrap();
    assert!(p.output_layout().dims().eq([2, 18, 9]));
    assert!(
        PreparedColumns::fold2d(p.output_layout(), [5, 7], cfg)
            .unwrap()
            .output_layout()
            .dims()
            .eq([2, 3, 5, 7])
    );
    for bad in [
        Patch2dConfig { kernel: [0, 1], ..cfg },
        Patch2dConfig { stride: [1, 0], ..cfg },
        Patch2dConfig {
            dilation: [0, 1],
            ..cfg
        },
        Patch2dConfig {
            kernel: [usize::MAX, 2],
            ..cfg
        },
        Patch2dConfig {
            dilation: [usize::MAX, 1],
            ..cfg
        },
        Patch2dConfig {
            padding: [[0, 0], [usize::MAX, 1]],
            ..cfg
        },
    ] {
        assert!(PreparedColumns::unfold2d(&image, bad).is_err());
    }
    for shape in [[2, 17, 9], [2, 18, 8]] {
        assert!(PreparedColumns::fold2d(&DynLayout::contiguous(&shape).unwrap(), [5, 7], cfg).is_err());
    }
    assert!(PreparedColumns::unfold1d(&image, Patch1dConfig::new(2)).is_err());
    assert!(PreparedColumns::fold1d(&image, 3, Patch1dConfig::new(2)).is_err());
    // No windows nevertheless folds to a nonempty, fully initialized image.
    let cols = DynLayout::strided(&[2, 12, 0], &[usize::MAX; 3]).unwrap();
    let p = PreparedColumns::fold2d(&cols, [1, 1], Patch2dConfig::new([2, 2])).unwrap();
    let mut out = [97f32; 8];
    unsafe {
        <ColumnsArgs<f32> as clumsy_compute::Entry<Fold>>::KERNEL
            .dispatch(p.bind(core::ptr::null(), out.as_mut_ptr().add(1)));
    }
    assert_eq!(out, [97., 0., 0., 0., 0., 0., 0., 97.]);
    let empty = DynLayout::strided(&[2, 1, 0, 3], &[usize::MAX; 4]).unwrap();
    let p = PreparedColumns::unfold2d(
        &empty,
        Patch2dConfig {
            padding: [[1, 1], [0, 0]],
            ..Patch2dConfig::new([2, 2])
        },
    )
    .unwrap();
    let mut out = vec![97f32; p.output_layout().numel() + 2];
    unsafe {
        <ColumnsArgs<f32> as clumsy_compute::Entry<Unfold>>::KERNEL
            .dispatch(p.bind(core::ptr::null(), out.as_mut_ptr().add(1)));
    }
    assert_eq!(out[0], 97.);
    assert_eq!(*out.last().unwrap(), 97.);
    assert!(out[1..out.len() - 1].iter().all(|v| v.to_bits() == 0));
    let p = PreparedColumns::unfold2d(&DynLayout::contiguous(&[0, 2, 5, 7]).unwrap(), cfg).unwrap();
    unsafe {
        <ColumnsArgs<f32> as clumsy_compute::Entry<Unfold>>::KERNEL
            .dispatch(p.bind(core::ptr::null(), core::ptr::null_mut()));
    }
}
