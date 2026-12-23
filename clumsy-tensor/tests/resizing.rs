use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    BF16,
    Device,
    DynLayout,
    F16,
    Result,
    Tensor,
};
async fn host(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}
fn close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a as f64 - b).abs() <= 3e-6 * b.abs().max(1.), "{a} != {b}");
    }
}
// Rational pixel positions, rather than the production floating-coordinate code.
fn axis(p: usize, i: usize, o: usize, align: bool) -> (usize, usize, f64) {
    let (n, d) = if align {
        if o == 1 {
            (0, 1)
        } else {
            ((p * (i - 1)) as i64, (o - 1) as i64)
        }
    } else {
        (((2 * p + 1) * i) as i64 - o as i64, (2 * o) as i64)
    };
    let n = n.max(0).min((i - 1) as i64 * d);
    let lo = (n / d) as usize;
    (lo, (lo + 1).min(i - 1), (n % d) as f64 / d as f64)
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_reference_phase(phase: u32) {
    std::hint::black_box(phase);
}
async fn contract(d: &Device) -> Result<()> {
    for (case, (shape, size)) in [
        ([2, 2, 2, 3], [5, 7]),
        ([1, 3, 5, 7], [2, 3]),
        ([1, 1, 1, 3], [3, 8]),
        ([1, 1, 3, 1], [8, 3]),
        ([1, 2, 2, 3], [1, 1]),
        ([1, 1, 2, 3], [2, 3]),
        ([0, 1, 2, 3], [4, 5]),
        ([1, 0, 2, 3], [4, 5]),
        ([1, 1, 2, 3], [0, 5]),
    ]
    .into_iter()
    .enumerate()
    {
        let layout = DynLayout::strided(&shape, &[191, 1, 31, 4])?;
        let x = Tensor::from_slice(
            &(0..layout.span_elements() + 3)
                .map(|n| (n % 13) as f32 - 6.)
                .collect::<Vec<_>>(),
            &[layout.span_elements() + 3],
        )?
        .view(layout, 2)?;
        let mut near = Vec::new();
        let mut linear = [Vec::new(), Vec::new()];
        for b in 0..shape[0] {
            for c in 0..shape[1] {
                for y in 0..size[0] {
                    for x0 in 0..size[1] {
                        near.push(x.get::<f32>(&[b, c, y * shape[2] / size[0], x0 * shape[3] / size[1]])?);
                        for (out, align) in linear.iter_mut().zip([false, true]) {
                            let (y0, y1, ty) = axis(y, shape[2], size[0], align);
                            let (x1, x2, tx) = axis(x0, shape[3], size[1], align);
                            out.push(
                                x.get::<f32>(&[b, c, y0, x1])? as f64 * (1. - tx) * (1. - ty)
                                    + x.get::<f32>(&[b, c, y0, x2])? as f64 * tx * (1. - ty)
                                    + x.get::<f32>(&[b, c, y1, x1])? as f64 * (1. - tx) * ty
                                    + x.get::<f32>(&[b, c, y1, x2])? as f64 * tx * ty,
                            );
                        }
                    }
                }
            }
        }
        let input = x.to_device(d).await?;
        let before = to_le_bytes(&input).await?;
        if case == 0 {
            clumsy_reference_phase(1);
        }
        let nearest = spatial::upsample_nearest2d(&input, size).await?;
        let half = spatial::upsample_bilinear2d(&input, size, false).await?;
        let aligned = spatial::upsample_bilinear2d(&input, size, true).await?;
        if case == 0 {
            clumsy_reference_phase(2);
        }
        assert_eq!(host(&nearest).await?, near);
        close(&host(&half).await?, &linear[0]);
        close(&host(&aligned).await?, &linear[1]);
        for out in [&nearest, &half, &aligned] {
            assert!(out.layout().dims().eq([shape[0], shape[1], size[0], size[1]]));
            assert!(out.layout().is_contiguous());
            assert_eq!(out.start_offset(), 0);
            assert!(!out.shares_storage(&input));
        }
        assert_eq!(to_le_bytes(&input).await?, before);
    }
    let input = Tensor::from_slice_on(&[1f32, 3., 5., 7.], &[1, 1, 2, 2], d).await?;
    assert_eq!(
        host(&spatial::upsample_bilinear2d(&input, [3, 3], true).await?).await?,
        [1., 2., 3., 3., 4., 5., 5., 6., 7.]
    );
    assert_eq!(
        host(&spatial::upsample_bilinear2d(&input, [4, 4], false).await?).await?,
        [1., 1.5, 2.5, 3., 2., 2.5, 3.5, 4., 4., 4.5, 5.5, 6., 5., 5.5, 6.5, 7.]
    );
    assert_eq!(
        host(&spatial::upsample_bilinear2d(&input, [1, 1], false).await?).await?,
        [4.]
    );
    assert_eq!(
        host(&spatial::upsample_bilinear2d(&input, [1, 1], true).await?).await?,
        [1.]
    );
    assert_eq!(
        host(&spatial::upsample_nearest2d(&input, [3, 3]).await?).await?,
        [1., 1., 3., 1., 1., 3., 5., 5., 7.]
    );
    let x = Tensor::from_slice_on(&[2f32], &[1; 4], d)
        .await?
        .broadcast_as(&[2, 3, 2, 3])?;
    assert_eq!(
        host(&spatial::upsample_bilinear2d(&x, [4, 5], false).await?).await?,
        [2.; 120]
    );
    let nan = f32::from_bits(0x7fc12345);
    let x = Tensor::from_slice_on(&[-0f32, nan, f32::INFINITY], &[1, 1, 1, 3], d).await?;
    let wanted = [-0f32, -0., nan, nan, f32::INFINITY, f32::INFINITY]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<_>>();
    assert_eq!(
        to_le_bytes(&spatial::upsample_nearest2d(&x, [1, 6]).await?).await?,
        wanted
    );
    let x = Tensor::from_slice_on(&[9_007_199_254_740_993i64, i64::MIN, i64::MAX], &[1, 1, 1, 3], d).await?;
    assert_eq!(
        to_le_bytes(&spatial::upsample_nearest2d(&x, [1, 3]).await?).await?,
        to_le_bytes(&x).await?
    );
    let x = Tensor::from_slice_on(&[4_000_000_001u32, 4_000_000_003], &[1, 1, 1, 2], d).await?;
    assert_eq!(
        spatial::upsample_bilinear2d(&x, [1, 3], true)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u32>()?,
        [4_000_000_001, 4_000_000_002, 4_000_000_003]
    );
    let delta = 1. / (1u64 << 40) as f64;
    let x = Tensor::from_slice_on(&[1f64, 1. + 2. * delta], &[1, 1, 1, 2], d).await?;
    assert_eq!(
        spatial::upsample_bilinear2d(&x, [1, 3], true)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f64>()?,
        [1., 1. + delta, 1. + 2. * delta]
    );
    let x = Tensor::from_slice_on(&[0u8, 3, 6, 9], &[1, 1, 2, 2], d).await?;
    assert_eq!(
        spatial::upsample_bilinear2d(&x, [3, 3], true)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u8>()?,
        [0, 1, 3, 3, 4, 6, 6, 7, 9]
    );
    let x = Tensor::from_slice_on(&[1f32, f32::NAN, f32::INFINITY, 4.], &[1, 1, 2, 2], d).await?;
    let out = host(&spatial::upsample_bilinear2d(&x, [3, 3], true).await?).await?;
    assert!(out[..8].iter().all(|x| x.is_nan()));
    assert_eq!(out[8], 4.);
    // Narrow stores round once after both spatial interpolations.
    for align in [false, true] {
        let values = [1f32, 1.125, 7.5, -2.];
        let f = spatial::upsample_bilinear2d(&Tensor::from_slice_on(&values, &[1, 1, 2, 2], d).await?, [3, 5], align)
            .await?;
        macro_rules! narrow {($($ty:ty),+) => {$(
            let input=Tensor::from_slice_on(&values.map(<$ty>::from_f32),&[1,1,2,2],d).await?;
            let want=host(&f).await?.into_iter().map(<$ty>::from_f32).collect::<Vec<_>>();
            assert_eq!(&*spatial::upsample_bilinear2d(&input, [3,5],align).await?.to_device(&Device::Cpu).await?.as_slice::<$ty>()?,want);
        )+};}
        narrow!(F16, BF16);
    }
    d.synchronize().await
}
async fn pytorch_reference(device: &Device, backend: &str) -> Result<()> {
    let fixture: serde_json::Value = serde_json::from_str(include_str!("fixtures/bilinear-pytorch.json"))?;
    let decode = |value: &serde_json::Value| {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|v| f32::from_bits(v.as_u64().unwrap() as u32))
            .collect::<Vec<_>>()
    };
    for case in fixture["cases"].as_array().unwrap() {
        let shape = case["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let size = core::array::from_fn(|i| case["size"][i].as_u64().unwrap() as usize);
        let x = Tensor::from_slice_on(&decode(&case["input"]), &shape, device).await?;
        let x = x.with_grad()?;
        let y = spatial::upsample_bilinear2d(&x, size, case["align_corners"].as_bool().unwrap()).await?;
        let check = |actual: Vec<f32>, role: &str| {
            let expected = decode(&case["expected"][backend][role]);
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    a == b
                        || (a.is_nan() && b.is_nan())
                        || (a.is_finite() && b.is_finite() && (a - b).abs() <= 3e-6 * b.abs().max(1.)),
                    "{} {backend} {role}[{i}]: {a} != {b}",
                    case["name"]
                );
            }
        };
        check(host(&y).await?, "output");
        {
            let g = Tensor::from_slice_on(
                &decode(&case["gradient"]),
                &[shape[0], shape[1], size[0], size[1]],
                device,
            )
            .await?;
            check(
                host(
                    backward(&y, Some(&g), BackwardMode::Detached)
                        .await?
                        .get(&x)
                        .unwrap()
                        .unwrap(),
                )
                .await?,
                "gradient",
            );
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_resizing() -> Result<()> {
    contract(&Device::Cpu).await?;
    pytorch_reference(&Device::Cpu, "cpu").await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA resize exports"]
async fn cuda_resizing() -> Result<()> {
    let d = Device::cuda(0)?;
    contract(&d).await?;
    pytorch_reference(&d, "cuda").await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP resize exports"]
async fn hip_resizing() -> Result<()> {
    contract(&clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?).await
}
#[clumsy_compute_macros::test]
async fn invalid_resizing() -> Result<()> {
    let x = Tensor::from_slice(&[1f32; 6], &[1, 1, 2, 3])?;
    assert!(
        spatial::upsample_nearest2d(&x.reshape(&[1, 2, 3])?, [4, 5])
            .await
            .is_err()
    );
    let empty = Tensor::from_slice::<f32>(&[], &[1, 1, 0, 3])?;
    assert!(spatial::upsample_nearest2d(&empty, [2, 3]).await.is_err());
    assert!(spatial::upsample_bilinear2d(&empty, [2, 3], false).await.is_err());
    let one = Tensor::from_slice(&[1u8], &[1; 4])?;
    assert!(
        spatial::upsample_bilinear2d(&Tensor::from_slice(&[1u16], &[1; 4])?, [1, 1], false)
            .await
            .is_err()
    );
    assert!(spatial::upsample_nearest2d(&one, [usize::MAX, 2]).await.is_err());
    if let Ok(extent) = usize::try_from((1u64 << 53) + 1) {
        let f = Tensor::from_slice(&[1f32], &[1; 4])?;
        let huge = f.broadcast_as(&[1, 1, extent, 1])?;
        assert!(spatial::upsample_bilinear2d(&huge, [1, 1], false).await.is_err());
    }
    let huge = one.broadcast_as(&[1, 1, usize::MAX, 1])?;
    assert!(spatial::upsample_nearest2d(&huge, [3, 1]).await.is_err());
    {
        assert!(
            spatial::upsample_nearest2d(&x.with_grad()?, [2, 3])
                .await?
                .requires_grad()
        );
        assert!(
            spatial::upsample_bilinear2d(&x.with_grad()?, [2, 3], true)
                .await?
                .requires_grad()
        );
    }
    assert!(
        clumsy_tensor::capture::with_capture(async { spatial::upsample_bilinear2d(&x, [2, 3], false).await })
            .await
            .is_err()
    );
    let q = clumsy_tensor::quantized::with_fp8_scale(
        &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 32], &[1, 1, 4, 8])?,
        1.,
    )
    .await?;
    assert!(spatial::upsample_nearest2d(&q, [4, 8]).await.is_err());
    Ok(())
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "native owners without numerical images"]
async fn empty_resizing_no_images() -> Result<()> {
    for d in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        for (shape, size) in [
            ([0, 1, 2, 3], [4, 5]),
            ([1, 0, 2, 3], [4, 5]),
            ([1, 1, 0, 3], [0, 5]),
            ([1, 1, 2, 3], [4, 0]),
        ] {
            let x = Tensor::from_slice_on(&vec![0f32; shape.iter().product()], &shape, &d).await?;
            assert_eq!(spatial::upsample_nearest2d(&x, size).await?.numel(), 0);
            assert_eq!(spatial::upsample_bilinear2d(&x, size, false).await?.numel(), 0);
        }
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 1, 2, 3], &d)
            .await?
            .view(DynLayout::strided(&[0, 1, 2, 3], &[usize::MAX; 4])?, 0)?;
        assert_eq!(
            spatial::upsample_bilinear2d(&x, [usize::MAX; 2], true).await?.numel(),
            0
        );
        let x = Tensor::from_slice_on::<f32>(&[], &[1, 1, 0, 3], &d).await?;
        assert!(spatial::upsample_nearest2d(&x, [4, 5]).await.is_err());
    }
    Ok(())
}
