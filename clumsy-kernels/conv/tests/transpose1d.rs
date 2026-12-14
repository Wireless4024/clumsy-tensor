#![cfg(feature = "alloc")]
use clumsy_compute::{
    BF16,
    DynLayout,
    F16,
};
use clumsy_kernels_conv::{
    ConvTranspose1dConfig as Config,
    PreparedConvTranspose1d,
    arguments::{
        ConvTranspose1dArgs,
        ConvValue,
    },
};

fn run<T: ConvValue + PartialEq + core::fmt::Debug>(
    source: &[T],
    shape: [usize; 3],
    weight: &[T],
    kernel: [usize; 3],
    config: Config,
    want: &[T],
    guard: T,
) where
    ConvTranspose1dArgs<T>: clumsy_compute::Entry,
{
    let p = PreparedConvTranspose1d::new(
        &DynLayout::contiguous(&shape).unwrap(),
        &DynLayout::contiguous(&kernel).unwrap(),
        config,
    )
    .unwrap();
    assert_eq!(p.output_layout().numel(), want.len());
    let mut output = vec![guard; want.len() + 2];
    unsafe {
        <ConvTranspose1dArgs<T> as clumsy_compute::Entry>::KERNEL.dispatch(p.bind(
            source.as_ptr(),
            weight.as_ptr(),
            output.as_mut_ptr().add(1),
        ));
    }
    assert_eq!(output[0], guard);
    assert_eq!(output[want.len() + 1], guard);
    assert_eq!(&output[1..want.len() + 1], want);
}
#[test]
fn overlap_groups_output_padding_and_ordered_arithmetic() {
    run(
        &[1f32, 2., 3.],
        [1, 1, 3],
        &[1., 10., 100.],
        [1, 1, 3],
        Config {
            stride: 2,
            padding: [1, 1],
            output_padding: 1,
            ..Default::default()
        },
        &[10., 102., 20., 203., 30., 300.],
        99.,
    );
    run(
        &[1f32, 2.],
        [1, 1, 2],
        &[1., 10.],
        [1, 1, 2],
        Config {
            dilation: 3,
            output_padding: 2,
            ..Default::default()
        },
        &[1., 2., 0., 10., 20., 0., 0.],
        99.,
    );
    run(
        &[1f32, 2., 10., 20.],
        [1, 2, 2],
        &[1., 2., 3., 4., 5., 6., 7., 8.],
        [2, 2, 2],
        Config {
            groups: 2,
            ..Default::default()
        },
        &[1., 4., 4., 3., 10., 8., 50., 160., 120., 70., 220., 160.],
        99.,
    );
    let cropped = Config {
        padding: [1, 1],
        ..Default::default()
    };
    run(
        &[-16_777_216f32, 16_777_216., 1., 1.],
        [1, 2, 2],
        &[1.; 4],
        [2, 1, 2],
        cropped,
        &[1.],
        99.,
    );
    run(
        &[-9_007_199_254_740_992f64, 9_007_199_254_740_992., 1., 1.],
        [1, 2, 2],
        &[1.; 4],
        [2, 1, 2],
        cropped,
        &[1.],
        99.,
    );
    run(
        &[-2048., 1., 2048.].map(F16::from_f32),
        [1, 1, 3],
        &[F16::from_f32(1.); 3],
        [1, 1, 3],
        Config {
            padding: [2, 2],
            ..Default::default()
        },
        &[F16::from_f32(1.)],
        F16::from_f32(99.),
    );
    run(
        &[-256., 1., 256.].map(BF16::from_f32),
        [1, 1, 3],
        &[BF16::from_f32(1.); 3],
        [1, 1, 3],
        Config {
            padding: [2, 2],
            ..Default::default()
        },
        &[BF16::from_f32(1.)],
        BF16::from_f32(99.),
    );
    macro_rules! integers {($($ty:ty),+) => {$(run(&[<$ty>::MAX,2],[1,1,2],&[2 as $ty;2],[1,1,2],cropped,&[2],99);)+};}
    integers!(u8, u16, u32, i64);
}
#[test]
fn checked_shape_empty_operands_and_full_cropping() {
    let s = DynLayout::contiguous(&[2, 4, 5]).unwrap();
    let w = DynLayout::contiguous(&[4, 3, 3]).unwrap();
    let c = Config {
        groups: 2,
        stride: 3,
        dilation: 2,
        padding: [1, 2],
        output_padding: 2,
    };
    let p = PreparedConvTranspose1d::new(&s, &w, c).unwrap();
    assert!(p.output_layout().dims().eq([2, 6, 16]));
    for bad in [
        Config { groups: 0, ..c },
        Config { groups: 3, ..c },
        Config { stride: 0, ..c },
        Config { dilation: 0, ..c },
        Config { output_padding: 3, ..c },
        Config {
            dilation: usize::MAX,
            ..c
        },
        Config {
            stride: usize::MAX,
            ..c
        },
        Config {
            padding: [usize::MAX, 1],
            ..c
        },
    ] {
        assert!(PreparedConvTranspose1d::new(&s, &w, bad).is_err());
    }
    for shape in [[3, 3, 3], [4, 3, 0]] {
        assert!(PreparedConvTranspose1d::new(&s, &DynLayout::contiguous(&shape).unwrap(), c).is_err());
    }
    assert!(PreparedConvTranspose1d::new(&DynLayout::contiguous(&[4, 5]).unwrap(), &w, c).is_err());
    let empty = DynLayout::contiguous(&[0, 0, 5]).unwrap();
    let huge = DynLayout::strided(&[0, usize::MAX, 1], &[0; 3]).unwrap();
    assert!(
        matches!(
            PreparedConvTranspose1d::new(&empty, &huge, c),
            Err(clumsy_kernels_conv::ConvError::Layout(
                clumsy_compute::LayoutError::ArithmeticOverflow
            ))
        ),
        "output channel overflow"
    );
    // The added output-padding extent is checked even when no batch executes.
    let zero = DynLayout::contiguous(&[0, 1, 2]).unwrap();
    let one = DynLayout::contiguous(&[1, 1, 1]).unwrap();
    assert!(
        PreparedConvTranspose1d::new(
            &zero,
            &one,
            Config {
                stride: usize::MAX - 1,
                output_padding: 1,
                ..Default::default()
            }
        )
        .is_err()
    );
    for (shape, kernel, c) in [
        (
            [2, 1, 0],
            [1, 3, 3],
            Config {
                stride: 2,
                output_padding: 1,
                ..Default::default()
            },
        ),
        (
            [2, 1, 2],
            [1, 3, 2],
            Config {
                padding: [100, 0],
                ..Default::default()
            },
        ),
        (
            [0, 1, 2],
            [1, 1, 1],
            Config {
                stride: usize::MAX - 1,
                ..Default::default()
            },
        ),
    ] {
        let p = PreparedConvTranspose1d::new(
            &DynLayout::contiguous(&shape).unwrap(),
            &DynLayout::contiguous(&kernel).unwrap(),
            c,
        )
        .unwrap();
        assert_eq!(p.output_layout().numel(), 0);
        unsafe {
            <ConvTranspose1dArgs<f32> as clumsy_compute::Entry>::KERNEL.dispatch(p.bind(
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null_mut(),
            ));
        }
    }
    let s = DynLayout::strided(&[2, 0, 3], &[usize::MAX; 3]).unwrap();
    let w = DynLayout::strided(&[0, 3, 2], &[usize::MAX; 3]).unwrap();
    let p = PreparedConvTranspose1d::new(
        &s,
        &w,
        Config {
            groups: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(p.output_layout().dims().eq([2, 6, 4]));
    let mut output = vec![97f32; p.output_layout().numel() + 2];
    let a = p.bind::<f32>(core::ptr::null(), core::ptr::null(), unsafe {
        output.as_mut_ptr().add(1)
    });
    assert_eq!(a.source_strides, [0; 3]);
    assert_eq!(a.weight_strides, [0; 3]);
    unsafe {
        <ConvTranspose1dArgs<f32> as clumsy_compute::Entry>::KERNEL.dispatch(a);
    }
    assert_eq!(output[0], 97.);
    assert_eq!(*output.last().unwrap(), 97.);
    assert!(output[1..output.len() - 1].iter().all(|v| v.to_bits() == 0));
}
