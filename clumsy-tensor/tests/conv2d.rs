use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    BF16,
    Conv1dConfig,
    Conv1dPadding,
    Conv2dConfig,
    Device,
    DynLayout,
    F16,
    Result,
    Tensor,
};

// Independent finite oracle: construct actual zero padding, then enumerate full
// windows. No native packet, PreparedConv2d, or device-coordinate helper is used.
fn oracle(x: &Tensor, w: &Tensor, c: Conv2dConfig) -> Result<([usize; 4], Vec<f32>)> {
    let (n, ci, h, width) = (
        x.layout().dim(0),
        x.layout().dim(1),
        x.layout().dim(2),
        x.layout().dim(3),
    );
    let (co, ic, kh, kw) = (
        w.layout().dim(0),
        w.layout().dim(1),
        w.layout().dim(2),
        w.layout().dim(3),
    );
    let [[top, bottom], [left, right]] = c.padding;
    let (ph, pw) = (h + top + bottom, width + left + right);
    let mut padded = vec![0f32; n * ci * ph * pw];
    for b in 0..n {
        for channel in 0..ci {
            for y in 0..h {
                for col in 0..width {
                    padded[((b * ci + channel) * ph + y + top) * pw + col + left] =
                        x.get::<f32>(&[b, channel, y, col])?;
                }
            }
        }
    }
    let ys = (0..ph)
        .step_by(c.stride[0])
        .take_while(|at| at + (kh - 1) * c.dilation[0] < ph)
        .collect::<Vec<_>>();
    let xs = (0..pw)
        .step_by(c.stride[1])
        .take_while(|at| at + (kw - 1) * c.dilation[1] < pw)
        .collect::<Vec<_>>();
    let mut out = Vec::new();
    for b in 0..n {
        for channel in 0..co {
            for &y in &ys {
                for &col in &xs {
                    let group = channel / (co / c.groups);
                    let mut sum = 0f32;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            for input in 0..ic {
                                sum += padded[((b * ci + group * ic + input) * ph + y + ky * c.dilation[0]) * pw
                                    + col
                                    + kx * c.dilation[1]]
                                    * w.get::<f32>(&[channel, input, ky, kx])?;
                            }
                        }
                    }
                    out.push(sum);
                }
            }
        }
    }
    Ok(([n, co, ys.len(), xs.len()], out))
}
async fn host(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_conv2d_phase(phase: u32) {
    std::hint::black_box(phase);
}

async fn contract(device: &Device) -> Result<()> {
    let cases = [
        (
            [2, 4, 5, 7],
            [6, 2, 2, 3],
            Conv2dConfig {
                groups: 2,
                stride: [2, 3],
                dilation: [2, 1],
                padding: [[1, 2], [2, 1]],
            },
        ),
        (
            [1, 3, 4, 7],
            [6, 1, 3, 2],
            Conv2dConfig {
                groups: 3,
                stride: [1, 2],
                dilation: [1, 3],
                padding: [[2, 0], [1, 3]],
            },
        ),
        (
            [2, 2, 7, 9],
            [3, 2, 3, 2],
            Conv2dConfig {
                stride: [3, 2],
                dilation: [2, 3],
                ..Default::default()
            },
        ),
        (
            [1, 2, 3, 5],
            [4, 1, 1, 1],
            Conv2dConfig {
                groups: 2,
                stride: [2, 3],
                dilation: [17, usize::MAX],
                padding: [[1, 0], [2, 1]],
            },
        ),
        ([2, 0, 3, 4], [3, 0, 2, 2], Conv2dConfig::default()),
        (
            [2, 1, 0, 3],
            [2, 1, 2, 2],
            Conv2dConfig {
                padding: [[1, 1], [0, 0]],
                ..Default::default()
            },
        ),
        (
            [2, 1, 3, 0],
            [2, 1, 2, 2],
            Conv2dConfig {
                padding: [[0, 0], [1, 1]],
                ..Default::default()
            },
        ),
        ([0, 2, 3, 4], [3, 2, 2, 2], Conv2dConfig::default()),
        ([2, 2, 3, 4], [0, 2, 2, 2], Conv2dConfig::default()),
        ([1, 2, 2, 5], [3, 2, 3, 2], Conv2dConfig::default()),
        ([1, 2, 5, 2], [3, 2, 2, 3], Conv2dConfig::default()),
    ];
    for (case, (shape, kernel, config)) in cases.into_iter().enumerate() {
        let layout = DynLayout::strided(&shape, &[191, 1, 31, 4])?;
        let weights = DynLayout::strided(&kernel, &[1, 101, 23, 5])?;
        let x = Tensor::from_slice(
            &(0..layout.span_elements() + 3)
                .map(|i| (i % 5) as f32 - 2.)
                .collect::<Vec<_>>(),
            &[layout.span_elements() + 3],
        )?
        .view(layout, 2)?;
        let w = Tensor::from_slice(
            &(0..weights.span_elements() + 2)
                .map(|i| (i % 3) as f32 - 1.)
                .collect::<Vec<_>>(),
            &[weights.span_elements() + 2],
        )?
        .view(weights, 1)?;
        let (dims, want) = oracle(&x, &w, config)?;
        let a = x.to_device(device).await?;
        let b = w.to_device(device).await?;
        let before = [to_le_bytes(&a).await?, to_le_bytes(&b).await?];
        if case == 0 {
            clumsy_conv2d_phase(1);
        }
        let output = spatial::conv2d(&a, &b, config).await?;
        if case == 0 {
            clumsy_conv2d_phase(2);
        }
        assert!(output.layout().dims().eq(dims));
        assert_eq!(output.start_offset(), 0);
        assert!(output.layout().is_contiguous());
        assert!(!output.shares_storage(&a) && !output.shares_storage(&b));
        assert!(output.device().same_device(&device.as_ref()));
        assert_eq!(host(&output).await?, want, "Conv2D case {case}");
        assert_eq!([to_le_bytes(&a).await?, to_le_bytes(&b).await?], before);
    }
    // Independent spatial settings reduce to the accepted Conv1D path along
    // either singleton axis, including grouped and asymmetric padded inputs.
    let x = Tensor::from_slice_on(
        &(0..36).map(|i| i as f32 * 0.25).collect::<Vec<_>>(),
        &[2, 2, 9],
        device,
    )
    .await?;
    let w = Tensor::from_slice_on(
        &[0.25f32, 0.5, -1., 1., -0.25, 0.5, 2., 1., 0.25, -1., 0.5, 0.75],
        &[4, 1, 3],
        device,
    )
    .await?;
    let c = Conv1dConfig {
        groups: 2,
        stride: 2,
        dilation: 3,
        padding: Conv1dPadding::Explicit([2, 3]),
    };
    let expected = to_le_bytes(&spatial::conv1d(&x, &w, c).await?).await?;
    assert_eq!(
        to_le_bytes(
            &spatial::conv2d(
                &x.reshape(&[2, 2, 1, 9])?,
                &w.reshape(&[4, 1, 1, 3])?,
                Conv2dConfig {
                    groups: 2,
                    stride: [1, 2],
                    dilation: [1, 3],
                    padding: [[0, 0], [2, 3]]
                }
            )
            .await?
        )
        .await?,
        expected
    );
    assert_eq!(
        to_le_bytes(
            &spatial::conv2d(
                &x.reshape(&[2, 2, 9, 1])?,
                &w.reshape(&[4, 1, 3, 1])?,
                Conv2dConfig {
                    groups: 2,
                    stride: [2, 1],
                    dilation: [3, 1],
                    padding: [[2, 3], [0, 0]]
                }
            )
            .await?
        )
        .await?,
        expected
    );
    let x = Tensor::from_slice_on(&[2f32], &[1; 4], device)
        .await?
        .broadcast_as(&[2, 2, 3, 4])?;
    let w = Tensor::from_slice_on(&[3f32], &[1; 4], device)
        .await?
        .broadcast_as(&[4, 1, 2, 2])?;
    assert_eq!(
        host(
            &spatial::conv2d(
                &x,
                &w,
                Conv2dConfig {
                    groups: 2,
                    ..Default::default()
                }
            )
            .await?
        )
        .await?,
        [24.; 48]
    );
    let x = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[1, 1, 2, 2], device).await?;
    assert_eq!(
        host(&spatial::conv2d(&x, &x, Conv2dConfig::default()).await?).await?,
        [30.]
    );
    for (shape, padding) in [([2, 1, 0, 3], [[1, 1], [0, 0]]), ([2, 1, 3, 0], [[0, 0], [1, 1]])] {
        let x = Tensor::from_slice_on::<f32>(&[], &shape, device)
            .await?
            .view(DynLayout::strided(&shape, &[usize::MAX; 4])?, 0)?;
        let w = Tensor::from_slice_on(&[f32::NAN; 4], &[1, 1, 2, 2], device).await?;
        assert_eq!(
            to_le_bytes(
                &spatial::conv2d(
                    &x,
                    &w,
                    Conv2dConfig {
                        padding,
                        ..Default::default()
                    }
                )
                .await?
            )
            .await?,
            [0u8; 16]
        );
    }
    device.synchronize().await
}
async fn arithmetic(device: &Device) -> Result<()> {
    for (shape, want) in [([1, 2, 1, 2], 1.), ([1, 1, 2, 2], 2.)] {
        let x = Tensor::from_slice_on(&[16_777_216f32, -16_777_216., 1., 1.], &shape, device).await?;
        let w = Tensor::from_slice_on(&[1f32; 4], &shape, device).await?;
        assert_eq!(
            host(&spatial::conv2d(&x, &w, Conv2dConfig::default()).await?).await?,
            [want]
        );
        let x = Tensor::from_slice_on(
            &[9_007_199_254_740_992f64, -9_007_199_254_740_992., 1., 1.],
            &shape,
            device,
        )
        .await?;
        let w = Tensor::from_slice_on(&[1f64; 4], &shape, device).await?;
        assert_eq!(
            spatial::conv2d(&x, &w, Conv2dConfig::default())
                .await?
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f64>()?,
            [want as f64]
        );
    }
    macro_rules! narrow {($($ty:ty=>$big:expr),+) => {$(
        let x=Tensor::from_slice_on(&[$big,1.,-$big].map(<$ty>::from_f32),&[1,1,1,3],device).await?;
        let w=Tensor::from_slice_on(&[<$ty>::from_f32(1.);3],&[1,1,1,3],device).await?;
        assert_eq!(spatial::conv2d(&x, &w,Conv2dConfig::default()).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?,[<$ty>::from_f32(1.)]);
    )+};}
    narrow!(F16=>2048.,BF16=>256.);
    macro_rules! integers {($($ty:ty),+) => {$(
        let x=Tensor::from_slice_on(&[<$ty>::MAX,2],&[1,1,1,2],device).await?;
        let w=Tensor::from_slice_on(&[2 as $ty;2],&[1,1,1,2],device).await?;
        assert_eq!(spatial::conv2d(&x, &w,Conv2dConfig::default()).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?,[2]);
    )+};}
    integers!(u8, u16, u32, i64);
    let x = Tensor::from_slice_on(&[9_007_199_254_740_993i64], &[1; 4], device).await?;
    assert_eq!(
        to_le_bytes(
            &spatial::conv2d(
                &x,
                &Tensor::from_slice_on(&[1i64], &[1; 4], device).await?,
                Conv2dConfig::default()
            )
            .await?
        )
        .await?,
        to_le_bytes(&x).await?
    );
    let x = Tensor::from_slice_on(&[2f32], &[1; 4], device).await?;
    let w = Tensor::from_slice_on(
        &[
            f32::INFINITY,
            f32::NAN,
            f32::INFINITY,
            f32::NAN,
            3.,
            f32::NAN,
            f32::INFINITY,
            f32::NAN,
            f32::INFINITY,
        ],
        &[1, 1, 3, 3],
        device,
    )
    .await?;
    assert_eq!(
        host(
            &spatial::conv2d(
                &x,
                &w,
                Conv2dConfig {
                    padding: [[1, 1], [1, 1]],
                    ..Default::default()
                }
            )
            .await?
        )
        .await?,
        [6.]
    );
    let x = Tensor::from_slice_on(&[0f32], &[1; 4], device).await?;
    let w = Tensor::from_slice_on(&[f32::INFINITY], &[1; 4], device).await?;
    assert!(host(&spatial::conv2d(&x, &w, Conv2dConfig::default()).await?).await?[0].is_nan());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_conv2d() -> Result<()> {
    contract(&Device::Cpu).await?;
    arithmetic(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires the CUDA Conv2D image"]
async fn cuda_conv2d() -> Result<()> {
    let device = Device::cuda(0)?;
    contract(&device).await?;
    arithmetic(&device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires the rebuilt HIP Conv2D image"]
async fn hip_conv2d() -> Result<()> {
    let device = clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?;
    contract(&device).await?;
    arithmetic(&device).await
}
#[clumsy_compute_macros::test]
async fn invalid_conv2d_requests_preserve_guards() -> Result<()> {
    let x = Tensor::from_slice(&[1f32; 24], &[1, 2, 3, 4])?;
    let w = Tensor::from_slice(&[1f32; 16], &[2, 2, 2, 2])?;
    let c = Conv2dConfig::default();
    for bad in [
        Conv2dConfig { stride: [0, 1], ..c },
        Conv2dConfig { stride: [1, 0], ..c },
        Conv2dConfig { dilation: [0, 1], ..c },
        Conv2dConfig { dilation: [1, 0], ..c },
        Conv2dConfig { groups: 0, ..c },
        Conv2dConfig { groups: 2, ..c },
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
        assert!(spatial::conv2d(&x, &w, bad).await.is_err());
    }
    assert!(spatial::conv2d(&x.reshape(&[2, 3, 4])?, &w, c).await.is_err());
    assert!(spatial::conv2d(&x, &w.reshape(&[2, 2, 4])?, c).await.is_err());
    for shape in [[2, 2, 0, 2], [2, 2, 2, 0]] {
        assert!(
            spatial::conv2d(&x, &Tensor::from_slice::<f32>(&[], &shape)?, c)
                .await
                .is_err()
        );
    }
    assert!(
        spatial::conv2d(&x, &Tensor::from_slice(&[1f64; 16], &[2, 2, 2, 2])?, c)
            .await
            .is_err()
    );
    let unsupported = Tensor::from_slice(&[1u64], &[1; 4])?;
    assert!(spatial::conv2d(&unsupported, &unsupported, c).await.is_err());
    let one = Tensor::from_slice(&[1u8], &[1; 4])?;
    assert!(
        spatial::conv2d(&one.broadcast_as(&[usize::MAX, 1, 1, 1])?, &one, c)
            .await
            .is_err()
    );
    {
        assert!(spatial::conv2d(&x.with_grad()?, &w, c).await?.requires_grad());
        assert!(spatial::conv2d(&x, &w.with_grad()?, c).await?.requires_grad());
        assert!(
            clumsy_tensor::no_grad(async { spatial::conv2d(&x.with_grad()?, &w, c).await })
                .await
                .is_ok()
        );
    }
    assert!(
        clumsy_tensor::capture::with_capture(async { spatial::conv2d(&x, &w, c).await })
            .await
            .is_err()
    );
    let encoded = clumsy_tensor::quantized::with_fp8_scale(
        &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 32], &[1, 1, 4, 8])?,
        1.,
    )
    .await?;
    assert!(spatial::conv2d(&encoded, &encoded, c).await.is_err());
    assert_eq!(x.as_slice::<f32>()?, [1.; 24]);
    assert_eq!(w.as_slice::<f32>()?, [1.; 16]);
    Ok(())
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native owners deliberately without kernel images"]
async fn empty_conv2d_needs_no_images_but_nonempty_zeros_do() -> Result<()> {
    for device in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        let w = Tensor::from_slice_on(&[1f32; 12], &[2, 1, 2, 3], &device).await?;
        for shape in [[0, 1, 3, 4], [1, 1, 0, 4], [1, 1, 3, 0], [1, 1, 1, 4], [1, 1, 3, 2]] {
            let x = Tensor::from_slice_on(&vec![0f32; shape.iter().product()], &shape, &device).await?;
            assert_eq!(spatial::conv2d(&x, &w, Conv2dConfig::default()).await?.numel(), 0);
        }
        let x = Tensor::from_slice_on(&[1f32; 12], &[1, 1, 3, 4], &device).await?;
        let w = Tensor::from_slice_on::<f32>(&[], &[0, 1, 2, 3], &device).await?;
        assert_eq!(spatial::conv2d(&x, &w, Conv2dConfig::default()).await?.numel(), 0);
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 1, 3, 4], &device).await?;
        assert!(
            spatial::conv2d(
                &x,
                &Tensor::from_slice(&[1f32; 6], &[1, 1, 2, 3])?,
                Conv2dConfig::default()
            )
            .await
            .is_err()
        );
        assert!(
            spatial::conv2d(
                &x,
                &w,
                Conv2dConfig {
                    stride: [1, 0],
                    ..Default::default()
                }
            )
            .await
            .is_err()
        );
        #[cfg(not(feature = "built-in"))]
        {
            let x = Tensor::from_slice_on::<f32>(&[], &[2, 0, 3, 4], &device).await?;
            let w = Tensor::from_slice_on::<f32>(&[], &[3, 0, 2, 2], &device).await?;
            assert!(
                spatial::conv2d(&x, &w, Conv2dConfig::default()).await.is_err(),
                "nonempty zero output requires initialization"
            );
        }
    }
    Ok(())
}
