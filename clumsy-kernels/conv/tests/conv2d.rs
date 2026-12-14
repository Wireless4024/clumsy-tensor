#![cfg(feature = "alloc")]
use clumsy_compute::{
    BF16,
    DynLayout,
    F16,
};
use clumsy_kernels_conv::{
    Conv2dConfig,
    PreparedConv2d,
    arguments::{
        Conv2dArgs,
        ConvValue,
    },
};

fn run<T: ConvValue + PartialEq + core::fmt::Debug>(
    source: &[T],
    shape: [usize; 4],
    weight: &[T],
    kernel: [usize; 4],
    config: Conv2dConfig,
    want: &[T],
    guard: T,
) where
    Conv2dArgs<T>: clumsy_compute::Entry,
{
    let p = PreparedConv2d::new(
        &DynLayout::contiguous(&shape).unwrap(),
        &DynLayout::contiguous(&kernel).unwrap(),
        config,
    )
    .unwrap();
    assert_eq!(p.output_layout().numel(), want.len());
    let mut output = vec![guard; want.len() + 2];
    unsafe {
        <Conv2dArgs<T> as clumsy_compute::Entry>::KERNEL.dispatch(p.bind(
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
fn rectangular_windows_groups_and_ordered_arithmetic() {
    run(
        &(1..=15).map(|n| n as f32).collect::<Vec<_>>(),
        [1, 1, 3, 5],
        &[1., 10., 100., 1000.],
        [1, 1, 2, 2],
        Conv2dConfig {
            stride: [1, 2],
            dilation: [2, 1],
            ..Default::default()
        },
        &[13121., 15343.],
        99.,
    );
    run(
        &[1f32, 2., 3., 4., 10., 20., 30., 40.],
        [1, 2, 2, 2],
        &[1., 10.],
        [2, 1, 1, 1],
        Conv2dConfig {
            groups: 2,
            ..Default::default()
        },
        &[1., 2., 3., 4., 100., 200., 300., 400.],
        99.,
    );
    run(
        &[16_777_216f32, -16_777_216., 1., 1.],
        [1, 2, 1, 2],
        &[1.; 4],
        [1, 2, 1, 2],
        Conv2dConfig::default(),
        &[1.],
        99.,
    );
    run(
        &[16_777_216f32, -16_777_216., 1., 1.],
        [1, 1, 2, 2],
        &[1.; 4],
        [1, 1, 2, 2],
        Conv2dConfig::default(),
        &[2.],
        99.,
    );
    run(
        &[9_007_199_254_740_992f64, -9_007_199_254_740_992., 1., 1.],
        [1, 2, 1, 2],
        &[1.; 4],
        [1, 2, 1, 2],
        Conv2dConfig::default(),
        &[1.],
        99.,
    );
    run(
        &[2048., 1., -2048.].map(F16::from_f32),
        [1, 1, 1, 3],
        &[F16::from_f32(1.); 3],
        [1, 1, 1, 3],
        Conv2dConfig::default(),
        &[F16::from_f32(1.)],
        F16::from_f32(99.),
    );
    run(
        &[256., 1., -256.].map(BF16::from_f32),
        [1, 1, 1, 3],
        &[BF16::from_f32(1.); 3],
        [1, 1, 1, 3],
        Conv2dConfig::default(),
        &[BF16::from_f32(1.)],
        BF16::from_f32(99.),
    );
    macro_rules! integers {($($ty:ty),+) => {$(
        run(&[<$ty>::MAX,2],[1,1,1,2],&[2 as $ty;2],[1,1,1,2],Conv2dConfig::default(),&[2],99);
    )+};}
    integers!(u8, u16, u32, i64);
}

#[test]
fn pointwise_channel_tails_and_groups_match_exact_dyadic_products() {
    for (channels, positions, groups) in [(35, 1, 1), (64, 3, 2), (33, 16, 3), (127, 5, 1)] {
        let input_channels = channels * groups;
        let output_channels = 3 * groups;
        let source = (0..2 * input_channels * positions)
            .map(|i| (i as i32 % 17 - 8) as f32 / 8.)
            .collect::<Vec<_>>();
        let weight = (0..output_channels * channels)
            .map(|i| (i as i32 % 13 - 6) as f32 / 8.)
            .collect::<Vec<_>>();
        let mut expected = Vec::new();
        for batch in 0..2 {
            for output in 0..output_channels {
                for position in 0..positions {
                    let mut sum = 0.;
                    for channel in 0..channels {
                        let input = output / 3 * channels + channel;
                        sum += source[(batch * input_channels + input) * positions + position]
                            * weight[output * channels + channel];
                    }
                    expected.push(sum);
                }
            }
        }
        run(
            &source,
            [2, input_channels, 1, positions],
            &weight,
            [output_channels, channels, 1, 1],
            Conv2dConfig {
                groups,
                ..Default::default()
            },
            &expected,
            99.,
        );
        run(
            &source.iter().copied().map(BF16::from_f32).collect::<Vec<_>>(),
            [2, input_channels, 1, positions],
            &weight.iter().copied().map(BF16::from_f32).collect::<Vec<_>>(),
            [output_channels, channels, 1, 1],
            Conv2dConfig {
                groups,
                ..Default::default()
            },
            &expected.iter().copied().map(BF16::from_f32).collect::<Vec<_>>(),
            BF16::from_f32(99.),
        );
    }
}

#[test]
fn pointwise_matrix_tails_match_single_rounding() {
    let (channels, outputs, positions) = (65, 19, 17);
    let source = (0..channels * positions)
        .map(|i| BF16::from_f32((i as i32 % 17 - 8) as f32 / 8.))
        .collect::<Vec<_>>();
    let weight = (0..outputs * channels)
        .map(|i| BF16::from_f32((i as i32 % 13 - 6) as f32 / 8.))
        .collect::<Vec<_>>();
    let mut expected = Vec::new();
    for output in 0..outputs {
        for position in 0..positions {
            let sum = (0..channels)
                .map(|channel| {
                    source[channel * positions + position].to_f32() * weight[output * channels + channel].to_f32()
                })
                .sum();
            expected.push(BF16::from_f32(sum));
        }
    }
    run(
        &source,
        [1, channels, 1, positions],
        &weight,
        [outputs, channels, 1, 1],
        Conv2dConfig::default(),
        &expected,
        BF16::from_f32(99.),
    );
}
#[test]
fn singleton_and_broadcast_channel_strides_preserve_their_address_contract() {
    let source = [3f32, 4., 5.];
    let weight = [2f32, 3.];
    for (channels, channel_stride, wanted) in [(1, usize::MAX, [18., 23.]), (3, 0, [54., 69.])] {
        let prepared = PreparedConv2d::new(
            &DynLayout::strided(&[1, channels, 1, 3], &[0, channel_stride, 0, 1]).unwrap(),
            &DynLayout::strided(&[1, channels, 1, 2], &[0, channel_stride, 0, 1]).unwrap(),
            Conv2dConfig::default(),
        )
        .unwrap();
        let mut output = [99f32; 4];
        unsafe {
            clumsy_kernels_conv::conv2d::dispatch_checked(prepared.bind(
                source.as_ptr(),
                weight.as_ptr(),
                output.as_mut_ptr().add(1),
            ))
            .unwrap();
        }
        assert_eq!(output, [99., wanted[0], wanted[1], 99.]);
    }
}

#[test]
fn checked_spatial_extents_and_empty_pointer_contract() {
    let s = DynLayout::contiguous(&[2, 4, 5, 7]).unwrap();
    let w = DynLayout::contiguous(&[6, 2, 2, 3]).unwrap();
    let c = Conv2dConfig {
        groups: 2,
        stride: [2, 3],
        dilation: [2, 1],
        padding: [[1, 2], [2, 1]],
    };
    let p = PreparedConv2d::new(&s, &w, c).unwrap();
    assert!(p.output_layout().dims().eq([2, 6, 3, 3]));
    for bad in [
        Conv2dConfig { groups: 0, ..c },
        Conv2dConfig { groups: 3, ..c },
        Conv2dConfig { stride: [0, 1], ..c },
        Conv2dConfig { stride: [1, 0], ..c },
        Conv2dConfig { dilation: [0, 1], ..c },
        Conv2dConfig { dilation: [1, 0], ..c },
        Conv2dConfig {
            dilation: [usize::MAX, 1],
            ..c
        },
        Conv2dConfig {
            dilation: [1, usize::MAX],
            ..c
        },
        Conv2dConfig {
            padding: [[usize::MAX, 0], [0, 0]],
            ..c
        },
        Conv2dConfig {
            padding: [[0, 0], [0, usize::MAX]],
            ..c
        },
    ] {
        assert!(PreparedConv2d::new(&s, &w, bad).is_err());
    }
    for dims in [[6, 2, 0, 3], [6, 2, 2, 0], [5, 2, 2, 3], [6, 3, 2, 3]] {
        assert!(PreparedConv2d::new(&s, &DynLayout::contiguous(&dims).unwrap(), c).is_err());
    }
    assert!(PreparedConv2d::new(&DynLayout::contiguous(&[1, 2, 3]).unwrap(), &w, c).is_err());
    let huge = DynLayout::contiguous(&[0, usize::MAX, 1, 1]).unwrap();
    assert!(PreparedConv2d::new(&s, &huge, c).is_err());
    let zero = DynLayout::contiguous(&[0, 1, 1, 1]).unwrap();
    let one = DynLayout::contiguous(&[1; 4]).unwrap();
    let p = PreparedConv2d::new(
        &zero,
        &one,
        Conv2dConfig {
            padding: [[usize::MAX - 1, 0], [usize::MAX - 1, 0]],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(p.output_layout().numel(), 0);
    unsafe {
        <Conv2dArgs<f32> as clumsy_compute::Entry>::KERNEL.dispatch(p.bind(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
        ));
    }
    for (shape, kernel, padding) in [
        ([2, 0, 3, 4], [3, 0, 2, 2], [[0, 0], [0, 0]]),
        ([2, 1, 0, 3], [1, 1, 2, 2], [[1, 1], [0, 0]]),
        ([2, 1, 3, 0], [1, 1, 2, 2], [[0, 0], [1, 1]]),
    ] {
        let s = DynLayout::strided(&shape, &[usize::MAX; 4]).unwrap();
        let w = DynLayout::contiguous(&kernel).unwrap();
        let p = PreparedConv2d::new(
            &s,
            &w,
            Conv2dConfig {
                padding,
                ..Default::default()
            },
        )
        .unwrap();
        let mut output = vec![97f32; p.output_layout().numel() + 2];
        let a = p.bind::<f32>(core::ptr::null(), core::ptr::null(), unsafe {
            output.as_mut_ptr().add(1)
        });
        assert_eq!(a.source_strides, [0; 4]);
        unsafe {
            <Conv2dArgs<f32> as clumsy_compute::Entry>::KERNEL.dispatch(a);
        }
        assert_eq!(output[0], 97.);
        assert_eq!(*output.last().unwrap(), 97.);
        assert!(output[1..output.len() - 1].iter().all(|v| v.to_bits() == 0));
    }
}
