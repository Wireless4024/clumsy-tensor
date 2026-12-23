use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    BF16,
    Conv1dConfig,
    Conv1dPadding,
    Device,
    DynLayout,
    F16,
    Result,
    Tensor,
};

// Independent oracle: materialize a padded CPU array, enumerate legal windows,
// then accumulate tap/channel terms. No PreparedConv1d or native argument fields.
fn oracle(x: &Tensor, w: &Tensor, c: Conv1dConfig) -> Result<([usize; 3], Vec<f32>)> {
    let (n, ci, l) = (x.layout().dim(0), x.layout().dim(1), x.layout().dim(2));
    let (co, ic, k) = (w.layout().dim(0), w.layout().dim(1), w.layout().dim(2));
    let effective = (k - 1) * c.dilation + 1;
    let [left, right] = match c.padding {
        Conv1dPadding::Explicit(p) => p,
        Conv1dPadding::Causal => [effective - 1, 0],
    };
    let padded_len = l + left + right;
    let mut padded = vec![0f32; n * ci * padded_len];
    for b in 0..n {
        for channel in 0..ci {
            for at in 0..l {
                padded[(b * ci + channel) * padded_len + left + at] = x.get::<f32>(&[b, channel, at])?;
            }
        }
    }
    let starts = (0..padded_len)
        .step_by(c.stride)
        .take_while(|&at| at + effective <= padded_len)
        .collect::<Vec<_>>();
    let mut output = Vec::new();
    for b in 0..n {
        for channel in 0..co {
            for &at in &starts {
                let group = channel / (co / c.groups);
                let mut sum = 0f32;
                for tap in 0..k {
                    for input in 0..ic {
                        sum += padded[(b * ci + group * ic + input) * padded_len + at + tap * c.dilation]
                            * w.get::<f32>(&[channel, input, tap])?;
                    }
                }
                output.push(sum);
            }
        }
    }
    Ok(([n, co, starts.len()], output))
}
async fn host(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_conv1d_phase(phase: u32) {
    std::hint::black_box(phase);
}

async fn contract(device: &Device) -> Result<()> {
    let cases = [
        (
            [2, 4, 7],
            [6, 2, 3],
            Conv1dConfig {
                groups: 2,
                stride: 2,
                dilation: 2,
                padding: Conv1dPadding::Explicit([1, 2]),
            },
        ),
        (
            [1, 4, 7],
            [8, 1, 3],
            Conv1dConfig {
                groups: 4,
                padding: Conv1dPadding::Causal,
                ..Default::default()
            },
        ),
        (
            [2, 2, 9],
            [3, 2, 2],
            Conv1dConfig {
                stride: 2,
                dilation: 3,
                ..Default::default()
            },
        ),
        (
            [1, 2, 5],
            [4, 1, 1],
            Conv1dConfig {
                groups: 2,
                stride: 3,
                dilation: 17,
                padding: Conv1dPadding::Explicit([2, 1]),
            },
        ),
        ([2, 0, 5], [3, 0, 2], Conv1dConfig::default()),
        (
            [3, 1, 0],
            [2, 1, 2],
            Conv1dConfig {
                padding: Conv1dPadding::Explicit([1, 2]),
                ..Default::default()
            },
        ),
        ([0, 2, 5], [3, 2, 3], Conv1dConfig::default()),
        ([2, 2, 5], [0, 2, 3], Conv1dConfig::default()),
        ([1, 2, 2], [3, 2, 4], Conv1dConfig::default()),
    ];
    for (case, (shape, kernel, config)) in cases.into_iter().enumerate() {
        let layout = DynLayout::strided(&shape, &[53, 1, 6])?;
        let weights = DynLayout::strided(&kernel, &[1, 37, 8])?;
        let x = Tensor::from_slice(
            &(0..layout.span_elements() + 3)
                .map(|i| (i % 7) as f32)
                .collect::<Vec<_>>(),
            &[layout.span_elements() + 3],
        )?
        .view(layout, 2)?;
        let w = Tensor::from_slice(
            &(0..weights.span_elements() + 2)
                .map(|i| (i % 3) as f32)
                .collect::<Vec<_>>(),
            &[weights.span_elements() + 2],
        )?
        .view(weights, 1)?;
        let (dims, want) = oracle(&x, &w, config)?;
        let a = x.to_device(device).await?;
        let b = w.to_device(device).await?;
        let before = [to_le_bytes(&a).await?, to_le_bytes(&b).await?];
        if case == 0 {
            clumsy_conv1d_phase(1);
        }
        let out = spatial::conv1d(&a, &b, config).await?;
        if case == 0 {
            clumsy_conv1d_phase(2);
        }
        assert!(out.layout().dims().eq(dims));
        assert_eq!(out.start_offset(), 0);
        assert!(out.layout().is_contiguous());
        assert!(!out.shares_storage(&a) && !out.shares_storage(&b));
        assert!(out.device().same_device(&device.as_ref()));
        assert_eq!(host(&out).await?, want, "case {case}");
        assert_eq!([to_le_bytes(&a).await?, to_le_bytes(&b).await?], before);
    }
    let x = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6., 7., 8., 9.], &[1, 1, 9], device).await?;
    let w = Tensor::from_slice_on(&[1f32, 10.], &[1, 1, 2], device).await?;
    assert_eq!(
        host(
            &spatial::conv1d(
                &x,
                &w,
                Conv1dConfig {
                    stride: 2,
                    dilation: 2,
                    ..Default::default()
                }
            )
            .await?
        )
        .await?,
        [31., 53., 75., 97.]
    );
    // Causal windows cannot observe future input, including with striding.
    let a = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5.], &[1, 1, 5], device).await?;
    let b = Tensor::from_slice_on(&[1f32, 2., 3., 400., 500.], &[1, 1, 5], device).await?;
    let w = Tensor::from_slice_on(&[1f32, 10., 100.], &[1, 1, 3], device).await?;
    let c = Conv1dConfig {
        padding: Conv1dPadding::Causal,
        ..Default::default()
    };
    assert_eq!(
        host(&spatial::conv1d(&a, &w, c).await?).await?,
        [100., 210., 321., 432., 543.]
    );
    assert_eq!(
        &host(&spatial::conv1d(&a, &w, c).await?).await?[..3],
        &host(&spatial::conv1d(&b, &w, c).await?).await?[..3]
    );
    assert_eq!(
        host(&spatial::conv1d(&a, &w, Conv1dConfig { stride: 2, ..c }).await?).await?,
        [100., 321., 543.]
    );
    // Both operands may be broadcast views or alias. Output stays independent.
    let x = Tensor::from_slice_on(&[2f32], &[1, 1, 1], device)
        .await?
        .broadcast_as(&[2, 2, 4])?;
    let w = Tensor::from_slice_on(&[3f32], &[1, 1, 1], device)
        .await?
        .broadcast_as(&[4, 1, 2])?;
    assert_eq!(
        host(
            &spatial::conv1d(
                &x,
                &w,
                Conv1dConfig {
                    groups: 2,
                    ..Default::default()
                }
            )
            .await?
        )
        .await?,
        [12.; 24]
    );
    let x = Tensor::from_slice_on(&[1f32, 2., 3.], &[1, 1, 3], device).await?;
    assert_eq!(
        host(&spatial::conv1d(&x, &x, Conv1dConfig::default()).await?).await?,
        [14.]
    );
    // Empty operands may legally carry unused strides that would overflow.
    let x = Tensor::from_slice_on::<f32>(&[], &[3, 1, 0], device)
        .await?
        .view(DynLayout::strided(&[3, 1, 0], &[usize::MAX, usize::MAX, 1])?, 0)?;
    let w = Tensor::from_slice_on(&[f32::NAN; 2], &[1, 1, 2], device).await?;
    let output = spatial::conv1d(
        &x,
        &w,
        Conv1dConfig {
            padding: Conv1dPadding::Explicit([1, 1]),
            ..Default::default()
        },
    )
    .await?;
    assert_eq!(to_le_bytes(&output).await?, [0u8; 12]);
    device.synchronize().await
}
async fn arithmetic(device: &Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[16_777_216f32, -16_777_216., 1., 1.], &[1, 2, 2], device).await?;
    let w = Tensor::from_slice_on(&[1f32; 4], &[1, 2, 2], device).await?;
    assert_eq!(
        host(&spatial::conv1d(&x, &w, Conv1dConfig::default()).await?).await?,
        [1.]
    );
    let x = Tensor::from_slice_on(
        &[9_007_199_254_740_992f64, -9_007_199_254_740_992., 1., 1.],
        &[1, 2, 2],
        device,
    )
    .await?;
    let w = Tensor::from_slice_on(&[1f64; 4], &[1, 2, 2], device).await?;
    assert_eq!(
        spatial::conv1d(&x, &w, Conv1dConfig::default())
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f64>()?,
        [1.]
    );
    let x = Tensor::from_slice_on(&[2048., 1., -2048.].map(F16::from_f32), &[1, 1, 3], device).await?;
    let w = Tensor::from_slice_on(&[F16::from_f32(1.); 3], &[1, 1, 3], device).await?;
    assert_eq!(
        spatial::conv1d(&x, &w, Conv1dConfig::default())
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<F16>()?,
        [F16::from_f32(1.)]
    );
    let x = Tensor::from_slice_on(&[256., 1., -256.].map(BF16::from_f32), &[1, 1, 3], device).await?;
    let w = Tensor::from_slice_on(&[BF16::from_f32(1.); 3], &[1, 1, 3], device).await?;
    assert_eq!(
        spatial::conv1d(&x, &w, Conv1dConfig::default())
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<BF16>()?,
        [BF16::from_f32(1.)]
    );
    macro_rules! integers {($($ty:ty),+) => {$(
        let x=Tensor::from_slice_on(&[<$ty>::MAX,2],&[1,1,2],device).await?;
        let w=Tensor::from_slice_on(&[2 as $ty;2],&[1,1,2],device).await?;
        assert_eq!(spatial::conv1d(&x, &w,Conv1dConfig::default()).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?,[2]);
    )+};}
    integers!(u8, u16, u32, i64);
    let x = Tensor::from_slice_on(&[9_007_199_254_740_993i64], &[1, 1, 1], device).await?;
    let w = Tensor::from_slice_on(&[1i64], &[1, 1, 1], device).await?;
    assert_eq!(
        to_le_bytes(&spatial::conv1d(&x, &w, Conv1dConfig::default()).await?).await?,
        to_le_bytes(&x).await?
    );
    // Structural padding skips absent taps; numerical zeros never skip products.
    let x = Tensor::from_slice_on(&[2f32], &[1, 1, 1], device).await?;
    let w = Tensor::from_slice_on(&[f32::INFINITY, 3., f32::INFINITY], &[1, 1, 3], device).await?;
    assert_eq!(
        host(
            &spatial::conv1d(
                &x,
                &w,
                Conv1dConfig {
                    padding: Conv1dPadding::Explicit([1, 1]),
                    ..Default::default()
                }
            )
            .await?
        )
        .await?,
        [6.]
    );
    let x = Tensor::from_slice_on(&[0f32], &[1, 1, 1], device).await?;
    let w = Tensor::from_slice_on(&[f32::INFINITY], &[1, 1, 1], device).await?;
    assert!(host(&spatial::conv1d(&x, &w, Conv1dConfig::default()).await?).await?[0].is_nan());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_conv1d() -> Result<()> {
    contract(&Device::Cpu).await?;
    arithmetic(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires the CUDA convolution image"]
async fn cuda_conv1d() -> Result<()> {
    let device = Device::cuda(0)?;
    contract(&device).await?;
    arithmetic(&device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires the HIP convolution image"]
async fn hip_conv1d() -> Result<()> {
    let device = clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?;
    contract(&device).await?;
    arithmetic(&device).await
}

#[clumsy_compute_macros::test]
async fn invalid_conv1d_requests_are_rejected_before_execution() -> Result<()> {
    let x = Tensor::from_slice(&[1f32; 8], &[1, 2, 4])?;
    let w = Tensor::from_slice(&[1f32; 8], &[2, 2, 2])?;
    let c = Conv1dConfig::default();
    for bad in [
        Conv1dConfig { stride: 0, ..c },
        Conv1dConfig { dilation: 0, ..c },
        Conv1dConfig { groups: 0, ..c },
        Conv1dConfig { groups: 2, ..c },
        Conv1dConfig {
            dilation: usize::MAX,
            ..c
        },
        Conv1dConfig {
            padding: Conv1dPadding::Explicit([usize::MAX, 0]),
            ..c
        },
    ] {
        assert!(spatial::conv1d(&x, &w, bad).await.is_err());
    }
    assert!(spatial::conv1d(&x.reshape(&[2, 4])?, &w, c).await.is_err());
    assert!(spatial::conv1d(&x, &w.reshape(&[2, 4])?, c).await.is_err());
    assert!(
        spatial::conv1d(&x, &Tensor::from_slice::<f32>(&[], &[2, 2, 0])?, c)
            .await
            .is_err()
    );
    assert!(
        spatial::conv1d(&x, &Tensor::from_slice(&[1f64; 8], &[2, 2, 2])?, c)
            .await
            .is_err()
    );
    let x64 = Tensor::from_slice(&[1u64; 2], &[1, 1, 2])?;
    assert!(spatial::conv1d(&x64, &x64, c).await.is_err());
    let scalar = Tensor::from_slice(&[1u8], &[1, 1, 1])?;
    let huge = scalar.broadcast_as(&[usize::MAX, 1, 1])?;
    assert!(
        spatial::conv1d(&huge, &scalar, c).await.is_err(),
        "output bytes must not exceed isize"
    );
    {
        assert!(spatial::conv1d(&x.with_grad()?, &w, c).await?.requires_grad());
        assert!(spatial::conv1d(&x, &w.with_grad()?, c).await?.requires_grad());
        assert!(
            clumsy_tensor::no_grad(async { spatial::conv1d(&x.with_grad()?, &w, c).await })
                .await
                .is_ok()
        );
    }
    assert!(
        clumsy_tensor::capture::with_capture(async { spatial::conv1d(&x, &w, c).await })
            .await
            .is_err()
    );
    let encoded = clumsy_tensor::quantized::with_fp8_scale(
        &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 32], &[1, 1, 32])?,
        1.,
    )
    .await?;
    assert!(spatial::conv1d(&encoded, &encoded, c).await.is_err());
    Ok(())
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native owners, deliberately without kernel images"]
async fn empty_conv1d_needs_no_images_but_nonempty_zeros_do() -> Result<()> {
    for device in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        let w = Tensor::from_slice_on(&[1f32; 6], &[2, 1, 3], &device).await?;
        for shape in [[0, 1, 5], [2, 1, 0], [1, 1, 2]] {
            let data = vec![0f32; shape.iter().product()];
            let x = Tensor::from_slice_on(&data, &shape, &device).await?;
            assert_eq!(spatial::conv1d(&x, &w, Conv1dConfig::default()).await?.numel(), 0);
        }
        let x = Tensor::from_slice_on(&[1f32; 5], &[1, 1, 5], &device).await?;
        let w = Tensor::from_slice_on::<f32>(&[], &[0, 1, 3], &device).await?;
        assert_eq!(spatial::conv1d(&x, &w, Conv1dConfig::default()).await?.numel(), 0);
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 1, 5], &device).await?;
        let host_weight = Tensor::from_slice(&[1f32; 3], &[1, 1, 3])?;
        assert!(
            spatial::conv1d(&x, &host_weight, Conv1dConfig::default())
                .await
                .is_err()
        );
        assert!(
            spatial::conv1d(
                &x,
                &w,
                Conv1dConfig {
                    stride: 0,
                    ..Default::default()
                }
            )
            .await
            .is_err()
        );
        #[cfg(not(feature = "built-in"))]
        {
            let x = Tensor::from_slice_on::<f32>(&[], &[2, 0, 5], &device).await?;
            let w = Tensor::from_slice_on::<f32>(&[], &[3, 0, 2], &device).await?;
            assert!(
                spatial::conv1d(&x, &w, Conv1dConfig::default()).await.is_err(),
                "nonempty zero output requires initialization"
            );
        }
    }
    Ok(())
}
