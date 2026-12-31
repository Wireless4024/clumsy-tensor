#![cfg(feature = "alloc")]
use clumsy_compute::{
    BF16,
    BigDecimal,
    BigInteger,
    DynLayout,
    F16,
};
use clumsy_kernels_conv::{
    Conv1dConfig,
    Conv1dPadding,
    PreparedConv1d,
    arguments::{
        Conv1dArgs,
        ConvValue,
    },
};

fn run<T: ConvValue + PartialEq + core::fmt::Debug>(
    source: &[T],
    shape: [usize; 3],
    weight: &[T],
    kernel: [usize; 3],
    config: Conv1dConfig,
    want: &[T],
    guard: T,
) where
    Conv1dArgs<T>: clumsy_compute::Entry,
{
    let p = PreparedConv1d::new(
        &DynLayout::contiguous(&shape).unwrap(),
        &DynLayout::contiguous(&kernel).unwrap(),
        config,
    )
    .unwrap();
    assert_eq!(p.output_layout().numel(), want.len());
    let mut output = vec![guard; want.len() + 2];
    unsafe {
        <Conv1dArgs<T> as clumsy_compute::Entry>::KERNEL.dispatch(p.bind(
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
fn decimal_contraction_keeps_the_last_digit_through_cancellation() {
    fn check<const N: usize>()
    where
        Conv1dArgs<BigDecimal<N>>: clumsy_compute::Entry,
    {
        let one = BigDecimal::ONE;
        let unit = BigDecimal::<N>::from_parts(BigInteger::ONE, BigDecimal::<N>::max_precision() as i32 - 1);
        // Read the least significant digit only after adding the first two products.
        run(
            &[one, unit, one],
            [1, 1, 3],
            &[one, one, -one],
            [1, 1, 3],
            Conv1dConfig::default(),
            &[unit],
            -one,
        );
    }
    check::<3>();
    check::<15>();
}

#[test]
fn direct_reference_groups_order_and_accumulation() {
    run(
        &[1f32, 2., 3., 4., 5., 6., 7., 8., 9.],
        [1, 1, 9],
        &[1., 10.],
        [1, 1, 2],
        Conv1dConfig {
            stride: 2,
            dilation: 2,
            ..Default::default()
        },
        &[31., 53., 75., 97.],
        99.,
    );
    run(
        &[1f32, 2., 3., 4., 10., 20., 30., 40.],
        [1, 2, 4],
        &[1., 0., 0., 1., 1., 1., 2., -1.],
        [4, 1, 2],
        Conv1dConfig {
            groups: 2,
            ..Default::default()
        },
        &[1., 2., 3., 2., 3., 4., 30., 50., 70., 0., 10., 20.],
        99.,
    );
    run(
        &[16_777_216f32, -16_777_216., 1., 1.],
        [1, 2, 2],
        &[1.; 4],
        [1, 2, 2],
        Conv1dConfig::default(),
        &[1.],
        99.,
    );
    run(
        &[9_007_199_254_740_992f64, -9_007_199_254_740_992., 1., 1.],
        [1, 2, 2],
        &[1.; 4],
        [1, 2, 2],
        Conv1dConfig::default(),
        &[1.],
        99.,
    );
    run(
        &[2048., 1., -2048.].map(F16::from_f32),
        [1, 1, 3],
        &[F16::from_f32(1.); 3],
        [1, 1, 3],
        Conv1dConfig::default(),
        &[F16::from_f32(1.)],
        F16::from_f32(99.),
    );
    run(
        &[256., 1., -256.].map(BF16::from_f32),
        [1, 1, 3],
        &[BF16::from_f32(1.); 3],
        [1, 1, 3],
        Conv1dConfig::default(),
        &[BF16::from_f32(1.)],
        BF16::from_f32(99.),
    );
    macro_rules! integers {($($ty:ty),+) => {$(
        run(&[<$ty>::MAX,2],[1,1,2],&[2 as $ty;2],[1,1,2],Conv1dConfig::default(),&[2],99);
    )+};}
    integers!(u8, u16, u32, i64);
}
#[test]
fn shape_checks_causal_padding_and_empty_pointer_contract() {
    let s = DynLayout::contiguous(&[2, 4, 9]).unwrap();
    let w = DynLayout::contiguous(&[6, 2, 3]).unwrap();
    let config = Conv1dConfig {
        groups: 2,
        stride: 2,
        dilation: 3,
        padding: Conv1dPadding::Causal,
    };
    let p = PreparedConv1d::new(&s, &w, config).unwrap();
    assert_eq!(p.padding(), [6, 0]);
    assert!(p.output_layout().dims().eq([2, 6, 5]));
    for bad in [
        Conv1dConfig { stride: 0, ..config },
        Conv1dConfig { dilation: 0, ..config },
        Conv1dConfig { groups: 0, ..config },
        Conv1dConfig { groups: 3, ..config },
        Conv1dConfig {
            dilation: usize::MAX,
            ..config
        },
        Conv1dConfig {
            padding: Conv1dPadding::Explicit([usize::MAX, 1]),
            ..config
        },
    ] {
        assert!(PreparedConv1d::new(&s, &w, bad).is_err());
    }
    assert!(PreparedConv1d::new(&s, &DynLayout::contiguous(&[5, 2, 3]).unwrap(), config).is_err());
    assert!(PreparedConv1d::new(&s, &DynLayout::contiguous(&[6, 2, 0]).unwrap(), config).is_err());
    assert!(PreparedConv1d::new(&DynLayout::contiguous(&[9]).unwrap(), &w, config).is_err());
    let huge = DynLayout::contiguous(&[0, usize::MAX, 2]).unwrap();
    assert!(PreparedConv1d::new(&s, &huge, config).is_err());
    for (shape, kernel, padding) in [([2, 0, 5], [3, 0, 2], [0, 0]), ([3, 1, 0], [1, 1, 2], [1, 1])] {
        let source = DynLayout::strided(&shape, &[usize::MAX, usize::MAX, 1]).unwrap();
        let weight = DynLayout::contiguous(&kernel).unwrap();
        let p = PreparedConv1d::new(
            &source,
            &weight,
            Conv1dConfig {
                padding: Conv1dPadding::Explicit(padding),
                ..Default::default()
            },
        )
        .unwrap();
        let mut output = vec![97f32; p.output_layout().numel() + 2];
        let a = p.bind::<f32>(core::ptr::null(), core::ptr::null(), unsafe {
            output.as_mut_ptr().add(1)
        });
        assert_eq!(a.source_strides, [0; 3]);
        unsafe {
            <Conv1dArgs<f32> as clumsy_compute::Entry>::KERNEL.dispatch(a);
        }
        assert_eq!(output[0], 97.);
        assert_eq!(*output.last().unwrap(), 97.);
        assert!(output[1..output.len() - 1].iter().all(|v| v.to_bits() == 0));
    }
    let p = PreparedConv1d::new(
        &DynLayout::contiguous(&[1, 1, 2]).unwrap(),
        &DynLayout::contiguous(&[1, 1, 3]).unwrap(),
        Conv1dConfig::default(),
    )
    .unwrap();
    assert_eq!(p.output_layout().numel(), 0);
    unsafe {
        <Conv1dArgs<f32> as clumsy_compute::Entry>::KERNEL.dispatch(p.bind(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
        ));
    }
}
