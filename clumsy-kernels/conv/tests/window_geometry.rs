#![cfg(feature = "alloc")]
use clumsy_compute::{
    DynLayout,
    LayoutError,
};
use clumsy_kernels_conv::{
    ColumnError,
    Conv1dConfig,
    ConvError,
    ConvTranspose1dConfig,
    ConvTranspose2dConfig,
    Patch2dConfig,
    Pool2dConfig,
    PoolError,
    PreparedColumns,
    PreparedConv1d,
    PreparedConvTranspose1d,
    PreparedConvTranspose2d,
    PreparedPool2d,
};

#[test]
fn empty_transposed_axes_still_reject_span_and_crop_overflow() {
    let source = DynLayout::contiguous(&[1, 1, 0]).unwrap();
    let two = DynLayout::contiguous(&[1, 1, 2]).unwrap();
    let one = DynLayout::contiguous(&[1, 1, 1]).unwrap();
    let overflow = Some(ConvError::Layout(LayoutError::ArithmeticOverflow));
    assert_eq!(
        PreparedConvTranspose1d::new(
            &source,
            &two,
            ConvTranspose1dConfig {
                dilation: usize::MAX,
                ..Default::default()
            }
        )
        .err(),
        overflow
    );
    assert_eq!(
        PreparedConvTranspose1d::new(
            &source,
            &one,
            ConvTranspose1dConfig {
                padding: [usize::MAX, 1],
                ..Default::default()
            }
        )
        .err(),
        overflow
    );

    let source = DynLayout::contiguous(&[1, 1, 0, 0]).unwrap();
    let two = DynLayout::contiguous(&[1, 1, 2, 2]).unwrap();
    let one = DynLayout::contiguous(&[1, 1, 1, 1]).unwrap();
    for axis in 0..2 {
        let mut dilation = [1; 2];
        dilation[axis] = usize::MAX;
        assert_eq!(
            PreparedConvTranspose2d::new(
                &source,
                &two,
                ConvTranspose2dConfig {
                    dilation,
                    ..Default::default()
                }
            )
            .err(),
            overflow
        );
        let mut padding = [[0; 2]; 2];
        padding[axis] = [usize::MAX, 1];
        assert_eq!(
            PreparedConvTranspose2d::new(
                &source,
                &one,
                ConvTranspose2dConfig {
                    padding,
                    ..Default::default()
                }
            )
            .err(),
            overflow
        );
    }
}

#[test]
fn family_error_priority_precedes_shared_window_arithmetic() {
    let wrong_rank = DynLayout::contiguous(&[1, 3]).unwrap();
    let source = DynLayout::contiguous(&[1, 1, 3]).unwrap();
    let weight = DynLayout::contiguous(&[1, 2, 2]).unwrap();
    assert_eq!(
        PreparedConv1d::new(
            &wrong_rank,
            &weight,
            Conv1dConfig {
                stride: 0,
                ..Default::default()
            }
        )
        .err(),
        Some(ConvError::Rank)
    );
    assert_eq!(
        PreparedConv1d::new(
            &source,
            &weight,
            Conv1dConfig {
                dilation: usize::MAX,
                ..Default::default()
            }
        )
        .err(),
        Some(ConvError::Channels)
    );
    let mismatched = DynLayout::contiguous(&[2, 1, 2]).unwrap();
    assert_eq!(
        PreparedConvTranspose1d::new(
            &source,
            &mismatched,
            ConvTranspose1dConfig {
                output_padding: 1,
                ..Default::default()
            }
        )
        .err(),
        Some(ConvError::OutputPadding)
    );
    let source = DynLayout::contiguous(&[1, 1, 3, 3]).unwrap();
    let mismatched = DynLayout::contiguous(&[2, 1, 2, 2]).unwrap();
    assert_eq!(
        PreparedConvTranspose2d::new(
            &source,
            &mismatched,
            ConvTranspose2dConfig {
                output_padding: [0, 1],
                ..Default::default()
            }
        )
        .err(),
        Some(ConvError::OutputPadding)
    );
}

#[test]
fn empty_pool_and_columns_keep_kernel_area_validation() {
    let source = DynLayout::contiguous(&[0, 0, 0, 0]).unwrap();
    assert_eq!(
        PreparedPool2d::new(
            &source,
            Pool2dConfig {
                kernel: [usize::MAX, 2],
                stride: [1, 1],
            }
        )
        .err(),
        Some(PoolError::Layout(LayoutError::ArithmeticOverflow))
    );
    assert_eq!(
        PreparedColumns::unfold2d(&source, Patch2dConfig::new([usize::MAX, 2])).err(),
        Some(ColumnError::Layout(LayoutError::ArithmeticOverflow))
    );
}
