use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    BF16,
    Conv1dConfig,
    Conv1dPadding,
    ConvTranspose1dConfig as Config,
    Device,
    DynLayout,
    F16,
    Result,
    Tensor,
};

// Independent oracle: scatter each input/tap into a zeroed expanded array,
// then crop. It never decodes an output position or uses the production packet.
fn oracle(x: &Tensor, w: &Tensor, c: Config) -> Result<([usize; 3], Vec<f32>)> {
    let (n, ci, l) = (x.layout().dim(0), x.layout().dim(1), x.layout().dim(2));
    let (oc, k) = (w.layout().dim(1), w.layout().dim(2));
    let co = oc * c.groups;
    let span = if l == 0 {
        0
    } else {
        (l - 1) * c.stride + (k - 1) * c.dilation + 1 + c.output_padding
    };
    let length = span.saturating_sub(c.padding[0] + c.padding[1]);
    let mut full = vec![0f32; n * co * span];
    for b in 0..n {
        for input in 0..ci {
            for at in 0..l {
                for channel in 0..oc {
                    for tap in 0..k {
                        let group = input / (ci / c.groups);
                        let out = at * c.stride + tap * c.dilation;
                        full[(b * co + group * oc + channel) * span + out] +=
                            x.get::<f32>(&[b, input, at])? * w.get::<f32>(&[input, channel, tap])?;
                    }
                }
            }
        }
    }
    let mut values = Vec::new();
    for b in 0..n {
        for channel in 0..co {
            for at in 0..length {
                values.push(full[(b * co + channel) * span + c.padding[0] + at]);
            }
        }
    }
    Ok(([n, co, length], values))
}
async fn host(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_transpose1d_phase(phase: u32) {
    std::hint::black_box(phase);
}
async fn contract(device: &Device) -> Result<()> {
    let cases = [
        (
            [2, 4, 5],
            [4, 3, 3],
            Config {
                groups: 2,
                stride: 3,
                dilation: 2,
                padding: [1, 2],
                output_padding: 2,
            },
        ),
        (
            [1, 3, 4],
            [3, 2, 2],
            Config {
                groups: 3,
                stride: 2,
                dilation: 3,
                padding: [2, 1],
                output_padding: 1,
            },
        ),
        (
            [2, 2, 3],
            [2, 3, 3],
            Config {
                dilation: 3,
                output_padding: 2,
                padding: [1, 2],
                ..Default::default()
            },
        ),
        (
            [1, 1, 3],
            [1, 2, 1],
            Config {
                stride: 4,
                output_padding: 3,
                dilation: usize::MAX,
                ..Default::default()
            },
        ),
        (
            [2, 0, 3],
            [0, 2, 2],
            Config {
                groups: 2,
                ..Default::default()
            },
        ),
        (
            [2, 1, 0],
            [1, 2, 3],
            Config {
                stride: 2,
                output_padding: 1,
                ..Default::default()
            },
        ),
        ([0, 2, 3], [2, 3, 2], Config::default()),
        ([2, 2, 3], [2, 0, 2], Config::default()),
        (
            [1, 2, 3],
            [2, 3, 2],
            Config {
                padding: [2, 2],
                ..Default::default()
            },
        ),
        (
            [1, 2, 3],
            [2, 3, 2],
            Config {
                padding: [7, 0],
                ..Default::default()
            },
        ),
        (
            [1, 2, 3],
            [2, 3, 2],
            Config {
                padding: [0, 7],
                ..Default::default()
            },
        ),
    ];
    for (case, (shape, kernel, c)) in cases.into_iter().enumerate() {
        let sl = DynLayout::strided(&shape, &[53, 1, 6])?;
        let wl = DynLayout::strided(&kernel, &[1, 37, 8])?;
        let x = Tensor::from_slice(
            &(0..sl.span_elements() + 3)
                .map(|i| (i % 5) as f32 - 2.)
                .collect::<Vec<_>>(),
            &[sl.span_elements() + 3],
        )?
        .view(sl, 2)?;
        let w = Tensor::from_slice(
            &(0..wl.span_elements() + 2)
                .map(|i| (i % 3) as f32 - 1.)
                .collect::<Vec<_>>(),
            &[wl.span_elements() + 2],
        )?
        .view(wl, 1)?;
        let (dims, want) = oracle(&x, &w, c)?;
        let a = x.to_device(device).await?;
        let b = w.to_device(device).await?;
        let before = [to_le_bytes(&a).await?, to_le_bytes(&b).await?];
        if case == 0 {
            clumsy_transpose1d_phase(1);
        }
        let out = spatial::conv_transpose1d(&a, &b, c).await?;
        if case == 0 {
            clumsy_transpose1d_phase(2);
        }
        assert!(out.layout().dims().eq(dims));
        assert_eq!(out.start_offset(), 0);
        assert!(out.layout().is_contiguous());
        assert!(!out.shares_storage(&a) && !out.shares_storage(&b));
        assert!(out.device().same_device(&device.as_ref()));
        assert_eq!(host(&out).await?, want, "transpose case {case}");
        assert_eq!([to_le_bytes(&a).await?, to_le_bytes(&b).await?], before);
    }
    let x = Tensor::from_slice_on(&[1f32, 2., 3.], &[1, 1, 3], device).await?;
    let w = Tensor::from_slice_on(&[1f32, 10., 100.], &[1, 1, 3], device).await?;
    let c = Config {
        stride: 2,
        padding: [1, 1],
        ..Default::default()
    };
    assert_eq!(
        host(&spatial::conv_transpose1d(&x, &w, c).await?).await?,
        [10., 102., 20., 203., 30.]
    );
    assert_eq!(
        host(&spatial::conv_transpose1d(&x, &w, Config { output_padding: 1, ..c }).await?).await?,
        [10., 102., 20., 203., 30., 300.]
    );
    let x = Tensor::from_slice_on(&[2f32], &[1, 1, 1], device)
        .await?
        .broadcast_as(&[2, 2, 3])?;
    let w = Tensor::from_slice_on(&[3f32], &[1, 1, 1], device)
        .await?
        .broadcast_as(&[2, 2, 2])?;
    assert_eq!(
        host(
            &spatial::conv_transpose1d(
                &x,
                &w,
                Config {
                    groups: 2,
                    ..Default::default()
                }
            )
            .await?
        )
        .await?,
        [6., 12., 12., 6.].repeat(8)
    );
    let x = Tensor::from_slice_on(&[1f32, 2., 3.], &[1, 1, 3], device).await?;
    assert_eq!(
        host(&spatial::conv_transpose1d(&x, &x, Config::default()).await?).await?,
        [1., 4., 10., 12., 9.]
    );
    let x = Tensor::from_slice_on::<f32>(&[], &[2, 0, 3], device)
        .await?
        .view(DynLayout::strided(&[2, 0, 3], &[usize::MAX; 3])?, 0)?;
    let w = Tensor::from_slice_on::<f32>(&[], &[0, 2, 2], device)
        .await?
        .view(DynLayout::strided(&[0, 2, 2], &[usize::MAX; 3])?, 0)?;
    assert_eq!(
        to_le_bytes(
            &spatial::conv_transpose1d(
                &x,
                &w,
                Config {
                    groups: 2,
                    ..Default::default()
                }
            )
            .await?
        )
        .await?,
        [0u8; 128]
    );
    device.synchronize().await
}
async fn arithmetic(device: &Device) -> Result<()> {
    let c = Config {
        padding: [1, 1],
        ..Default::default()
    };
    let x = Tensor::from_slice_on(&[-16_777_216f32, 16_777_216., 1., 1.], &[1, 2, 2], device).await?;
    let w = Tensor::from_slice_on(&[1f32; 4], &[2, 1, 2], device).await?;
    assert_eq!(host(&spatial::conv_transpose1d(&x, &w, c).await?).await?, [1.]);
    let x = Tensor::from_slice_on(
        &[-9_007_199_254_740_992f64, 9_007_199_254_740_992., 1., 1.],
        &[1, 2, 2],
        device,
    )
    .await?;
    let w = Tensor::from_slice_on(&[1f64; 4], &[2, 1, 2], device).await?;
    assert_eq!(
        spatial::conv_transpose1d(&x, &w, c)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f64>()?,
        [1.]
    );
    macro_rules! narrow {($($ty:ty=>$big:expr),+) => {$(
        let x=Tensor::from_slice_on(&[-$big,1.,$big].map(<$ty>::from_f32),&[1,1,3],device).await?;
        let w=Tensor::from_slice_on(&[<$ty>::from_f32(1.);3],&[1,1,3],device).await?;
        assert_eq!(spatial::conv_transpose1d(&x, &w,Config {padding:[2,2],..Default::default()}).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?,[<$ty>::from_f32(1.)]);
    )+};}
    narrow!(F16=>2048.,BF16=>256.);
    macro_rules! integers {($($ty:ty),+) => {$(
        let x=Tensor::from_slice_on(&[<$ty>::MAX,2],&[1,1,2],device).await?;let w=Tensor::from_slice_on(&[2 as $ty;2],&[1,1,2],device).await?;
        assert_eq!(spatial::conv_transpose1d(&x, &w,c).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?,[2]);
    )+};}
    integers!(u8, u16, u32, i64);
    let x = Tensor::from_slice_on(&[9_007_199_254_740_993i64], &[1; 3], device).await?;
    assert_eq!(
        to_le_bytes(
            &spatial::conv_transpose1d(
                &x,
                &Tensor::from_slice_on(&[1i64], &[1; 3], device).await?,
                Config::default()
            )
            .await?
        )
        .await?,
        to_le_bytes(&x).await?
    );
    // Structurally absent taps/stride holes never multiply nonfinite weights.
    let x = Tensor::from_slice_on(&[2f32], &[1; 3], device).await?;
    let w = Tensor::from_slice_on(&[3f32, f32::NAN, f32::INFINITY], &[1, 1, 3], device).await?;
    assert_eq!(
        host(
            &spatial::conv_transpose1d(
                &x,
                &w,
                Config {
                    dilation: 2,
                    padding: [0, 4],
                    ..Default::default()
                }
            )
            .await?
        )
        .await?,
        [6.]
    );
    let x = Tensor::from_slice_on(&[0f32], &[1; 3], device).await?;
    let w = Tensor::from_slice_on(&[f32::INFINITY], &[1; 3], device).await?;
    let out = host(
        &spatial::conv_transpose1d(
            &x,
            &w,
            Config {
                stride: 3,
                output_padding: 2,
                ..Default::default()
            },
        )
        .await?,
    )
    .await?;
    assert!(out[0].is_nan());
    assert_eq!(out[1].to_bits(), 0);
    assert_eq!(out[2].to_bits(), 0);
    Ok(())
}
async fn adjoint(device: &Device) -> Result<()> {
    let x = Tensor::from_slice_on(
        &(0..72).map(|n| (n % 7) as f64 - 3.).collect::<Vec<_>>(),
        &[2, 4, 9],
        device,
    )
    .await?;
    let w = Tensor::from_slice_on(
        &(0..36).map(|n| (n % 3) as f64 - 1.).collect::<Vec<_>>(),
        &[6, 2, 3],
        device,
    )
    .await?;
    for (stride, dilation, padding) in [(3, 2, [1, 2]), (2, 3, [4, 1]), (1, 1, [0, 2])] {
        let y = spatial::conv1d(
            &x,
            &w,
            Conv1dConfig {
                groups: 2,
                stride,
                dilation,
                padding: Conv1dPadding::Explicit(padding),
            },
        )
        .await?;
        let shape = y.layout().dims().collect::<Vec<_>>();
        let u = Tensor::from_slice_on(
            &(0..y.numel()).map(|n| (n % 5) as f64 - 2.).collect::<Vec<_>>(),
            &shape,
            device,
        )
        .await?;
        let expected_len = (y.layout().dim(2) - 1) * stride + dilation * 2 + 1 - padding.iter().sum::<usize>();
        let t = spatial::conv_transpose1d(
            &u,
            &w,
            Config {
                groups: 2,
                stride,
                dilation,
                padding,
                output_padding: 9 - expected_len,
            },
        )
        .await?;
        assert!(t.layout().dims().eq(x.layout().dims()));
        let left = y.mul(&u).await?.sum(.., false).await?.to_device(&Device::Cpu).await?;
        let right = x.mul(&t).await?.sum(.., false).await?.to_device(&Device::Cpu).await?;
        assert_eq!(
            left.as_slice::<f64>()?,
            right.as_slice::<f64>()?,
            "grouped transpose dot identity"
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_conv_transpose1d() -> Result<()> {
    contract(&Device::Cpu).await?;
    arithmetic(&Device::Cpu).await?;
    adjoint(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires the CUDA transposed convolution image"]
async fn cuda_conv_transpose1d() -> Result<()> {
    let d = Device::cuda(0)?;
    contract(&d).await?;
    arithmetic(&d).await?;
    adjoint(&d).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires the rebuilt HIP transposed convolution image"]
async fn hip_conv_transpose1d() -> Result<()> {
    let d = clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?;
    contract(&d).await?;
    arithmetic(&d).await?;
    adjoint(&d).await
}
#[clumsy_compute_macros::test]
async fn invalid_transpose_requests_and_empty_configuration() -> Result<()> {
    let x = Tensor::from_slice(&[1f32; 8], &[1, 2, 4])?;
    let w = Tensor::from_slice(&[1f32; 12], &[2, 3, 2])?;
    let c = Config::default();
    for bad in [
        Config { stride: 0, ..c },
        Config { dilation: 0, ..c },
        Config { groups: 0, ..c },
        Config { groups: 3, ..c },
        Config { output_padding: 1, ..c },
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
        assert!(spatial::conv_transpose1d(&x, &w, bad).await.is_err());
    }
    assert!(spatial::conv_transpose1d(&x.reshape(&[2, 4])?, &w, c).await.is_err());
    assert!(spatial::conv_transpose1d(&x, &w.reshape(&[3, 2, 2])?, c).await.is_err());
    assert!(
        spatial::conv_transpose1d(&x, &Tensor::from_slice::<f32>(&[], &[2, 3, 0])?, c)
            .await
            .is_err()
    );
    assert!(
        spatial::conv_transpose1d(&x, &Tensor::from_slice(&[1f64; 12], &[2, 3, 2])?, c)
            .await
            .is_err()
    );
    let one = Tensor::from_slice(&[1u8], &[1; 3])?;
    assert!(
        spatial::conv_transpose1d(&one.broadcast_as(&[usize::MAX, 1, 1])?, &one, c)
            .await
            .is_err()
    );
    let unsupported = Tensor::from_slice(&[1u64], &[1; 3])?;
    assert!(spatial::conv_transpose1d(&unsupported, &unsupported, c).await.is_err());
    {
        assert!(spatial::conv_transpose1d(&x.with_grad()?, &w, c).await?.requires_grad());
        assert!(spatial::conv_transpose1d(&x, &w.with_grad()?, c).await?.requires_grad());
        assert!(
            clumsy_tensor::no_grad(async { spatial::conv_transpose1d(&x.with_grad()?, &w, c).await })
                .await
                .is_ok()
        );
    }
    assert!(
        clumsy_tensor::capture::with_capture(async { spatial::conv_transpose1d(&x, &w, c).await })
            .await
            .is_err()
    );
    let encoded = clumsy_tensor::quantized::with_fp8_scale(
        &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 32], &[1, 1, 32])?,
        1.,
    )
    .await?;
    assert!(spatial::conv_transpose1d(&encoded, &encoded, c).await.is_err());
    let empty = Tensor::from_slice::<f32>(&[], &[1, 2, 0])?;
    assert!(
        spatial::conv_transpose1d(&empty, &w, Config { output_padding: 1, ..c })
            .await
            .is_err()
    );
    assert_eq!(x.as_slice::<f32>()?, [1.; 8]);
    assert_eq!(w.as_slice::<f32>()?, [1.; 12]);
    Ok(())
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native owners deliberately without images"]
async fn empty_transpose_needs_no_images_but_nonempty_zeros_do() -> Result<()> {
    for d in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        let w = Tensor::from_slice_on(&[1f32; 6], &[1, 2, 3], &d).await?;
        for (shape, c) in [
            ([0, 1, 3], Config::default()),
            (
                [2, 1, 0],
                Config {
                    stride: 2,
                    output_padding: 1,
                    ..Default::default()
                },
            ),
            (
                [1, 1, 2],
                Config {
                    padding: [4, 0],
                    ..Default::default()
                },
            ),
            (
                [1, 1, 2],
                Config {
                    padding: [0, 7],
                    ..Default::default()
                },
            ),
        ] {
            let x = Tensor::from_slice_on(&vec![0f32; shape.iter().product()], &shape, &d).await?;
            assert_eq!(spatial::conv_transpose1d(&x, &w, c).await?.numel(), 0);
        }
        let x = Tensor::from_slice_on(&[1f32; 3], &[1, 1, 3], &d).await?;
        let w = Tensor::from_slice_on::<f32>(&[], &[1, 0, 2], &d).await?;
        assert_eq!(spatial::conv_transpose1d(&x, &w, Config::default()).await?.numel(), 0);
        let empty = Tensor::from_slice_on::<f32>(&[], &[1, 1, 0], &d).await?;
        assert!(
            spatial::conv_transpose1d(&empty, &Tensor::from_slice(&[1f32; 2], &[1, 1, 2])?, Config::default())
                .await
                .is_err()
        );
        assert!(
            spatial::conv_transpose1d(
                &empty,
                &w,
                Config {
                    stride: 0,
                    ..Default::default()
                }
            )
            .await
            .is_err()
        );
        #[cfg(not(feature = "built-in"))]
        {
            let x = Tensor::from_slice_on::<f32>(&[], &[2, 0, 3], &d).await?;
            let w = Tensor::from_slice_on::<f32>(&[], &[0, 2, 2], &d).await?;
            assert!(
                spatial::conv_transpose1d(&x, &w, Config::default()).await.is_err(),
                "nonempty zeros need initialization"
            );
        }
    }
    Ok(())
}
