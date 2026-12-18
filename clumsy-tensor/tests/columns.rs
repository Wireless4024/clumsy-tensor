use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    BF16,
    Device,
    DynLayout,
    F16,
    Patch1dConfig,
    Patch2dConfig,
    Result,
    Tensor,
};

// Independent oracle iterates full windows, then scatters each selected image
// element into canonical columns and into the overlap image. Integer values keep
// these reference comparisons exact without sharing the native gather formula.
fn oracle(image: &Tensor, c: Patch2dConfig) -> Result<([usize; 3], Vec<f32>, Vec<f32>)> {
    let (n, channels, h, w) = (
        image.layout().dim(0),
        image.layout().dim(1),
        image.layout().dim(2),
        image.layout().dim(3),
    );
    let ph = h + c.padding[0][0] + c.padding[0][1];
    let pw = w + c.padding[1][0] + c.padding[1][1];
    let ys = (0..ph)
        .step_by(c.stride[0])
        .take_while(|y| y + (c.kernel[0] - 1) * c.dilation[0] < ph)
        .collect::<Vec<_>>();
    let xs = (0..pw)
        .step_by(c.stride[1])
        .take_while(|x| x + (c.kernel[1] - 1) * c.dilation[1] < pw)
        .collect::<Vec<_>>();
    let taps = c.kernel[0] * c.kernel[1];
    let windows = ys.len() * xs.len();
    let mut cols = vec![0f32; n * channels * taps * windows];
    let mut folded = vec![0f32; n * channels * h * w];
    for b in 0..n {
        for ch in 0..channels {
            for (gy, &y) in ys.iter().enumerate() {
                for (gx, &x) in xs.iter().enumerate() {
                    for ky in 0..c.kernel[0] {
                        for kx in 0..c.kernel[1] {
                            let py = y + ky * c.dilation[0];
                            let px = x + kx * c.dilation[1];
                            if py < c.padding[0][0] || px < c.padding[1][0] {
                                continue;
                            }
                            let iy = py - c.padding[0][0];
                            let ix = px - c.padding[1][0];
                            if iy >= h || ix >= w {
                                continue;
                            }
                            let value = image.get::<f32>(&[b, ch, iy, ix])?;
                            cols[((b * channels + ch) * taps + ky * c.kernel[1] + kx) * windows + gy * xs.len() + gx] =
                                value;
                            folded[((b * channels + ch) * h + iy) * w + ix] += value;
                        }
                    }
                }
            }
        }
    }
    Ok(([n, channels * taps, windows], cols, folded))
}
async fn host(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_reference_phase(phase: u32) {
    std::hint::black_box(phase);
}
async fn contract(device: &Device) -> Result<()> {
    for (case, (shape, c)) in [
        ([1, 1, 3, 4], Patch2dConfig::new([2, 2])),
        (
            [2, 3, 5, 7],
            Patch2dConfig {
                kernel: [2, 3],
                stride: [2, 3],
                dilation: [2, 1],
                padding: [[1, 2], [2, 1]],
            },
        ),
        (
            [1, 2, 4, 7],
            Patch2dConfig {
                kernel: [3, 2],
                stride: [1, 2],
                dilation: [1, 3],
                padding: [[2, 0], [1, 3]],
            },
        ),
        ([0, 2, 3, 4], Patch2dConfig::new([2, 2])),
        ([2, 0, 3, 4], Patch2dConfig::new([2, 2])),
        (
            [2, 1, 0, 3],
            Patch2dConfig {
                padding: [[1, 1], [0, 0]],
                ..Patch2dConfig::new([2, 2])
            },
        ),
        (
            [2, 1, 3, 0],
            Patch2dConfig {
                padding: [[0, 0], [1, 1]],
                ..Patch2dConfig::new([2, 2])
            },
        ),
        ([1, 2, 1, 1], Patch2dConfig::new([2, 2])),
    ]
    .into_iter()
    .enumerate()
    {
        let layout = DynLayout::strided(&shape, &[401, 1, 37, 5])?;
        let values = (0..layout.span_elements() + 2)
            .map(|i| (i % 7) as f32 - 3.)
            .collect::<Vec<_>>();
        let image = Tensor::from_slice(&values, &[values.len()])?.view(layout.clone(), 1)?;
        let (dims, want, folded) = oracle(&image, c)?;
        let input = Tensor::from_slice_on(&values, &[values.len()], device)
            .await?
            .view(layout, 1)?;
        let before = input.to_le_bytes().await?;
        if case == 0 {
            clumsy_reference_phase(1);
        }
        let columns = spatial::unfold2d(&input, c).await?;
        let output = spatial::fold2d(&columns, [shape[2], shape[3]], c).await?;
        if case == 0 {
            clumsy_reference_phase(2);
        }
        assert!(columns.layout().dims().eq(dims));
        assert!(output.layout().dims().eq(shape));
        assert_eq!(host(&columns).await?, want);
        assert_eq!(host(&output).await?, folded);
        assert_eq!(input.to_le_bytes().await?, before);
        assert!(!columns.shares_storage(&input) && !output.shares_storage(&columns));
        assert!(columns.device().same_device(&device.as_ref()));
        assert_eq!(columns.start_offset(), 0);
        // A padded/transposed column view must fold by its own strides.
        let transposed = columns.permute(&[0, 2, 1])?.contiguous().await?.permute(&[0, 2, 1])?;
        assert_eq!(
            host(&spatial::fold2d(&transposed, [shape[2], shape[3]], c).await?).await?,
            folded
        );
    }
    let x = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[1, 1, 4], device).await?;
    let c = Patch1dConfig::new(3);
    let cols = spatial::unfold1d(&x, c).await?;
    assert_eq!(host(&cols).await?, [1., 2., 2., 3., 3., 4.]);
    assert_eq!(host(&spatial::fold1d(&cols, 4, c).await?).await?, [1., 4., 6., 4.]);
    assert_eq!(
        spatial::unfold2d(&x.reshape(&[1, 1, 1, 4])?, Patch2dConfig::new([1, 3]))
            .await?
            .to_le_bytes()
            .await?,
        cols.to_le_bytes().await?
    );
    let c = Patch1dConfig {
        kernel: 2,
        stride: 2,
        dilation: 3,
        padding: [2, 1],
    };
    let cols = spatial::unfold1d(&x, c).await?;
    let c2 = Patch2dConfig {
        kernel: [1, 2],
        stride: [1, 2],
        dilation: [1, 3],
        padding: [[0, 0], [2, 1]],
    };
    assert_eq!(
        cols.to_le_bytes().await?,
        spatial::unfold2d(&x.reshape(&[1, 1, 1, 4])?, c2)
            .await?
            .to_le_bytes()
            .await?
    );
    assert_eq!(
        spatial::fold1d(&cols, 4, c).await?.to_le_bytes().await?,
        spatial::fold2d(&cols, [1, 4], c2).await?.to_le_bytes().await?
    );
    // The extraction/fold dot identity checks the transpose, not invertibility.
    let image = Tensor::from_slice_on(&(1..=12).map(|x| x as f32).collect::<Vec<_>>(), &[1, 1, 3, 4], device).await?;
    let c = Patch2dConfig {
        padding: [[1, 0], [0, 1]],
        ..Patch2dConfig::new([2, 2])
    };
    let u = spatial::unfold2d(&image, c).await?;
    let z = Tensor::from_slice_on(
        &(0..u.numel()).map(|i| (i % 5) as f32 - 2.).collect::<Vec<_>>(),
        &u.layout().dims().collect::<Vec<_>>(),
        device,
    )
    .await?;
    let left = host(&u)
        .await?
        .iter()
        .zip(host(&z).await?)
        .map(|(a, b)| a * b)
        .sum::<f32>();
    let right = host(&image)
        .await?
        .iter()
        .zip(host(&spatial::fold2d(&z, [3, 4], c).await?).await?)
        .map(|(a, b)| a * b)
        .sum::<f32>();
    assert_eq!(left, right);
    let repeated = Tensor::from_slice_on(&[2f32], &[1; 4], device)
        .await?
        .broadcast_as(&[2, 3, 3, 4])?;
    assert!(
        host(&spatial::unfold2d(&repeated, Patch2dConfig::new([2, 2])).await?)
            .await?
            .iter()
            .all(|v| *v == 2.)
    );
    device.synchronize().await
}
async fn arithmetic(device: &Device) -> Result<()> {
    let bits = [f32::from_bits(0x7fc12345), -0., f32::from_bits(1)];
    let x = Tensor::from_slice_on(&bits, &[1, 1, 3], device).await?;
    assert_eq!(
        spatial::unfold1d(&x, Patch1dConfig::new(1))
            .await?
            .to_le_bytes()
            .await?,
        x.to_le_bytes().await?
    );
    let cfg = Patch1dConfig::new(3);
    macro_rules! narrow {($($ty:ty=>$large:expr),+) => {$(
        let mut values=[<$ty>::from_f32(0.);9];for (i,v) in [2,4,6].into_iter().zip([$large,1.,-$large]) {values[i]=<$ty>::from_f32(v);}
        let x=Tensor::from_slice_on(&values,&[1,3,3],device).await?;
        assert_eq!(spatial::fold1d(&x, 5,cfg).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?[2],<$ty>::from_f32(1.));
    )+};}
    narrow!(F16=>2048.,BF16=>256.);
    macro_rules! floats {($($ty:ty=>$large:expr),+) => {$(
        let mut values=[0 as $ty;9];for (i,v) in [2,4,6].into_iter().zip([$large,1.,-$large]) {values[i]=v;}
        let x=Tensor::from_slice_on(&values,&[1,3,3],device).await?;
        assert_eq!(spatial::fold1d(&x, 5,cfg).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?[2],0.);
    )+};}
    floats!(f32=>16_777_216.,f64=>9_007_199_254_740_992.);
    macro_rules! integers {($($ty:ty),+) => {$(
        let x=Tensor::from_slice_on(&[0 as $ty,<$ty>::MAX,1,0],&[1,2,2],device).await?;
        assert_eq!(spatial::fold1d(&x, 3,Patch1dConfig::new(2)).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?[1],<$ty>::MAX.wrapping_add(1));
    )+};}
    integers!(u8, u16, u32, i64);
    let x = Tensor::from_slice_on(&[i64::MAX], &[1, 1, 1], device).await?;
    assert_eq!(
        spatial::unfold1d(&x, Patch1dConfig::new(1))
            .await?
            .to_le_bytes()
            .await?,
        x.to_le_bytes().await?
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_columns() -> Result<()> {
    contract(&Device::Cpu).await?;
    arithmetic(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA column entries"]
async fn cuda_columns() -> Result<()> {
    let d = Device::cuda(0)?;
    contract(&d).await?;
    arithmetic(&d).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP column entries"]
async fn hip_columns() -> Result<()> {
    let d = Device::hip(0)?;
    contract(&d).await?;
    arithmetic(&d).await
}
#[clumsy_compute_macros::test]
async fn column_validation_and_training_guards() -> Result<()> {
    let x = Tensor::from_slice(&[1f32; 12], &[1, 1, 3, 4])?;
    let c = Patch2dConfig::new([2, 2]);
    for bad in [
        Patch2dConfig { kernel: [0, 1], ..c },
        Patch2dConfig { stride: [0, 1], ..c },
        Patch2dConfig { dilation: [1, 0], ..c },
        Patch2dConfig {
            kernel: [usize::MAX, 2],
            ..c
        },
        Patch2dConfig {
            padding: [[usize::MAX, 0], [0, 0]],
            ..c
        },
    ] {
        assert!(spatial::unfold2d(&x, bad).await.is_err());
    }
    assert!(spatial::unfold1d(&x, Patch1dConfig::new(2)).await.is_err());
    assert!(spatial::fold2d(&x, [3, 4], c).await.is_err());
    let cols = spatial::unfold2d(&x, c).await?;
    assert!(spatial::fold2d(&cols, [3, 5], c).await.is_err());
    let wrong = Tensor::from_slice(&[1f32; 18], &[1, 3, 6])?;
    assert!(spatial::fold2d(&wrong, [3, 4], c).await.is_err());
    let u64 = Tensor::from_slice(&[1u64], &[1; 4])?;
    assert!(spatial::unfold2d(&u64, Patch2dConfig::new([1, 1])).await.is_err());
    {
        assert!(spatial::unfold2d(&x.with_grad()?, c).await?.requires_grad());
        assert!(spatial::fold2d(&cols.with_grad()?, [3, 4], c).await?.requires_grad());
    }
    assert!(
        clumsy_tensor::capture::with_capture(async { spatial::unfold2d(&x, c).await })
            .await
            .is_err()
    );
    assert!(
        spatial::unfold2d(
            &clumsy_tensor::quantized::with_fp8_scale(
                &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 32], &[1, 1, 4, 8])?,
                1.
            )
            .await?,
            c
        )
        .await
        .is_err()
    );
    Ok(())
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native owners deliberately without built-in images"]
async fn empty_columns_need_no_images_but_nonempty_zeros_do() -> Result<()> {
    for d in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 2, 3, 4], &d).await?;
        assert_eq!(spatial::unfold2d(&x, Patch2dConfig::new([2, 2])).await?.numel(), 0);
        let x = Tensor::from_slice_on::<f32>(&[], &[2, 1, 0], &d)
            .await?
            .view(DynLayout::strided(&[2, 1, 0], &[usize::MAX; 3])?, 0)?;
        assert_eq!(spatial::unfold1d(&x, Patch1dConfig::new(2)).await?.numel(), 0);
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 4, 6], &d).await?;
        assert_eq!(
            spatial::fold2d(&x, [3, 4], Patch2dConfig::new([2, 2])).await?.numel(),
            0
        );
        assert!(spatial::fold2d(&x, [3, 4], Patch2dConfig::new([0, 2])).await.is_err());
        #[cfg(not(feature = "built-in"))]
        {
            let cols = Tensor::from_slice_on::<f32>(&[], &[1, 4, 0], &d).await?;
            assert!(
                spatial::fold2d(&cols, [1, 1], Patch2dConfig::new([2, 2]))
                    .await
                    .is_err()
            );
            let x = Tensor::from_slice_on::<f32>(&[], &[1, 1, 0], &d).await?;
            assert!(
                spatial::unfold1d(
                    &x,
                    Patch1dConfig {
                        padding: [1, 1],
                        ..Patch1dConfig::new(2)
                    }
                )
                .await
                .is_err()
            );
        }
    }
    Ok(())
}
