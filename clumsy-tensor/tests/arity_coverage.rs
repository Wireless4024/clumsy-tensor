use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
};

async fn selection(device: &Device) -> Result<()> {
    // Different input widths and nonzero offsets exercise byte-address binding.
    let mask = Tensor::from_slice_on(&[99u16, 0, 4, 0, 2, 0, 0, 99], &[8], device)
        .await?
        .view(DynLayout::strided(&[2, 2], &[1, 3])?, 1)?;
    let yes = Tensor::from_slice_on(&[999f64, 10., 11., 12., 13.], &[5], device)
        .await?
        .view(DynLayout::strided(&[2, 2], &[1, 2])?, 1)?;
    let no = Tensor::from_slice_on(&[100f64, 200.], &[2], device).await?;
    let before = [
        to_le_bytes(&mask).await?,
        to_le_bytes(&yes).await?,
        to_le_bytes(&no).await?,
    ];
    let result = mask.where_cond(&yes, &no).await?;
    assert!(result.layout().dims().eq([2, 2]));
    assert!(result.device().same_device(&device.as_ref()));
    assert_eq!(
        result.to_device(&Device::Cpu).await?.as_slice::<f64>()?,
        [100., 12., 11., 200.]
    );
    assert_eq!(
        [
            to_le_bytes(&mask).await?,
            to_le_bytes(&yes).await?,
            to_le_bytes(&no).await?
        ],
        before
    );
    for dtype in [DType::U8, DType::U16, DType::U32, DType::I64] {
        for len in [3, 4095, 4096, 4097] {
            let mask = (0..len).map(|i| (i % 3) as i64).collect::<Vec<_>>();
            let yes = (0..len).map(|i| [f32::NAN, -0., 3.][i % 3]).collect::<Vec<_>>();
            let no = (0..len).map(|i| [4f32, 5., f32::NAN][i % 3]).collect::<Vec<_>>();
            let expected = (0..len)
                .flat_map(|i| [4f32, -0., 3.][i % 3].to_le_bytes())
                .collect::<Vec<_>>();
            // Selection coverage must not depend on device integer-cast exports.
            let mask = Tensor::from_slice(&mask, &[len])?
                .to_dtype(dtype)
                .await?
                .to_device(device)
                .await?;
            let yes = Tensor::from_slice_on(&yes, &[len], device).await?;
            let no = Tensor::from_slice_on(&no, &[len], device).await?;
            assert_eq!(to_le_bytes(&mask.where_cond(&yes, &no).await?).await?, expected);
        }
    }
    let scalar = Tensor::from_slice_on(&[-1i64], &[], device).await?;
    // The last inline rank and external-metadata fallback use the same selection semantics.
    for rank in [6, 7] {
        let values = (0..1usize << rank).map(|i| i as f32).collect::<Vec<_>>();
        let yes = Tensor::from_slice_on(&values, &vec![2; rank], device).await?;
        let no = Tensor::from_slice_on(&[-1f32], &[], device).await?;
        assert_eq!(
            to_le_bytes(&scalar.where_cond(&yes, &no).await?).await?,
            to_le_bytes(&yes).await?
        );
    }
    let yes = Tensor::from_slice_on(&[1u32, 2, 3], &[1, 3], device).await?;
    let no = Tensor::from_slice_on(&[9u32, 8], &[2, 1], device).await?;
    assert_eq!(
        scalar
            .where_cond(&yes, &no)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u32>()?,
        [1, 2, 3, 1, 2, 3]
    );
    // Nonzero mask words must not be narrowed to their low byte. Chosen payloads
    // are copied rather than participating in floating arithmetic.
    let payload = f64::from_bits(0x7ff8_0000_0000_1234);
    let yes_bits = Tensor::from_slice_on(&[payload, -0.], &[2], device).await?;
    let no_bits = Tensor::from_slice_on(&[0f64, 1.], &[2], device).await?;
    let high = Tensor::from_slice_on(&[256u32, 65_536], &[2], device).await?;
    assert_eq!(
        to_le_bytes(&high.where_cond(&yes_bits, &no_bits).await?).await?,
        to_le_bytes(&yes_bits).await?
    );
    let empty = Tensor::from_slice_on::<u8>(&[], &[0, 3], device).await?;
    assert_eq!(empty.where_cond(&yes, &yes).await?.numel(), 0);
    assert!(
        Tensor::from_slice_on(&[1f32], &[], device)
            .await?
            .where_cond(&yes, &yes)
            .await
            .is_err()
    );
    let wrong_dtype = Tensor::from_slice_on(&[1f32, 2., 3.], &[1, 3], device).await?;
    assert!(scalar.where_cond(&yes, &wrong_dtype).await.is_err());
    assert!(
        Tensor::from_slice_on(&[1u8; 4], &[4], device)
            .await?
            .where_cond(&yes, &yes)
            .await
            .is_err()
    );
    Ok(())
}
async fn functions(device: &Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[-1f64, 0., 1.], &[3], device).await?;
    for (result, expected) in [
        (x.erf().await?, [-0.8427007929497149, 0., 0.8427007929497149]),
        (x.normcdf().await?, [0.15865525393145707, 0.5, 0.8413447460685429]),
        (x.elu(2f64).await?, [2. * ((-1f64).exp() - 1.), 0., 1.]),
    ] {
        for (&got, want) in result
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f64>()?
            .iter()
            .zip(expected)
        {
            assert!((got - want).abs() <= 4e-15, "{got} versus {want}");
        }
    }
    assert_eq!(
        to_le_bytes(&x.gelu_erf().await?).await?,
        to_le_bytes(
            &x.apply(clumsy_tensor::Gelu::new(clumsy_tensor::GeluVariant::Full))
                .await?
        )
        .await?
    );
    let edge = Tensor::from_slice_on(&[f32::NEG_INFINITY, -0., 0., f32::INFINITY, f32::NAN], &[5], device).await?;
    let erf = edge.erf().await?.to_device(&Device::Cpu).await?;
    let erf = erf.as_slice::<f32>()?;
    assert_eq!(&erf[..4], &[-1., -0., 0., 1.]);
    assert!(erf[1].is_sign_negative() && erf[4].is_nan());
    let cdf = edge.normcdf().await?.to_device(&Device::Cpu).await?;
    let cdf = cdf.as_slice::<f32>()?;
    assert_eq!(&cdf[..4], &[0., 0.5, 0.5, 1.]);
    assert!(cdf[4].is_nan());
    let elu = edge.elu(2f32).await?.to_device(&Device::Cpu).await?;
    let elu = elu.as_slice::<f32>()?;
    assert_eq!(&elu[..4], &[-2., -0., 0., f32::INFINITY]);
    assert!(elu[1].is_sign_negative() && elu[4].is_nan());
    let tail = Tensor::from_slice_on(&[-8f32], &[1], device)
        .await?
        .normcdf()
        .await?
        .to_device(&Device::Cpu)
        .await?;
    assert!((tail.as_slice::<f32>()?[0] / 6.2209606e-16 - 1.).abs() < 2e-5);
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let input = Tensor::from_slice_on(&[-1f32, 0., 1., 2., 3., -2.], &[2, 3], device)
            .await?
            .to_dtype(dtype)
            .await?
            .permute(&[1, 0])?;
        let expected = input.to_device(&Device::Cpu).await?;
        for (got, want) in [
            (input.erf().await?, expected.erf().await?),
            (input.normcdf().await?, expected.normcdf().await?),
            (input.elu(1.5f32).await?, expected.elu(1.5f32).await?),
            (input.gelu_erf().await?, expected.gelu_erf().await?),
        ] {
            let got = got.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
            let want = want.to_dtype(DType::F32).await?;
            for (&a, &b) in got.as_slice::<f32>()?.iter().zip(want.as_slice::<f32>()?.iter()) {
                assert!((a - b).abs() <= 3e-6, "{dtype:?}: {a} versus {b}");
            }
        }
    }
    // FMA, not a multiply rounded to 1 followed by subtraction.
    let value = 1f32 + 1. / 8_388_608.;
    let mul = 1f32 - 1. / 8_388_608.;
    let got = Tensor::from_slice_on(&[value], &[1], device)
        .await?
        .affine(mul, -1f32)
        .await?
        .to_device(&Device::Cpu)
        .await?;
    assert_eq!(got.as_slice::<f32>()?, [value.mul_add(mul, -1.)]);
    assert_ne!(got.as_slice::<f32>()?[0], 0.);
    let values = Tensor::from_slice_on(&[255u8, 0, 127], &[3], device).await?;
    assert_eq!(
        values
            .affine(2u8, 3u8)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u8>()?,
        [1, 3, 1]
    );
    macro_rules! wrapping_affine {
        ($ty:ty,$expected:expr) => {{
            let source = Tensor::from_slice_on(&[<$ty>::MAX, <$ty>::MAX - 1, <$ty>::MIN], &[3], device).await?;
            let result = source.affine(3 as $ty, 7 as $ty).await?.to_device(&Device::Cpu).await?;
            assert_eq!(result.as_slice::<$ty>()?, $expected);
        }};
    }
    wrapping_affine!(u16, [4, 1, 7]);
    wrapping_affine!(u32, [4, 1, 7]);
    wrapping_affine!(i64, [i64::MIN + 4, i64::MIN + 1, i64::MIN + 7]);
    assert!(x.elu(1f32).await.is_err());
    assert!(x.affine(2f32, 1f32).await.is_err());
    // Exercise production selection above the grouped cutoff: aligned origins,
    // packet tails, broadcasts, and scalar layout/alignment fallbacks.
    let n = 262144 + 3;
    let values = (0..2 * n + 4).map(|i| ((i % 31) as f32 - 15.) / 8.).collect::<Vec<_>>();
    let storage = Tensor::from_slice_on(&values, &[values.len()], device).await?;
    let mul = 1f32 + 1. / 8_388_608.;
    for (rows, columns, row_stride, column_stride, origin) in [
        (1, n, 0, 1, 4),
        (1024, 256, 0, 1, 4),
        (1024, 257, 0, 1, 4),
        (256, 1024, 1, 256, 4),
        (1, n, 0, 2, 1),
        (1, n, 0, 1, 1),
    ] {
        let input = storage.view(
            DynLayout::strided(&[rows, columns], &[row_stride, column_stride])?,
            origin,
        )?;
        let expected = (0..rows)
            .flat_map(|row| (0..columns).map(move |column| origin + row * row_stride + column * column_stride))
            .map(|at| values[at])
            .collect::<Vec<_>>();
        let abs = expected.iter().flat_map(|v| v.abs().to_le_bytes()).collect::<Vec<_>>();
        let affine = expected
            .iter()
            .flat_map(|v| v.mul_add(mul, -1.).to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(to_le_bytes(&input.abs().await?).await?, abs);
        assert_eq!(to_le_bytes(&input.affine(mul, -1f32).await?).await?, affine);
    }
    // Compare dense grouped Tanh (including its tail) with the same backend's
    // small scalar entry. The HIP specialization must not change the result.
    let reference = to_le_bytes(
        &Tensor::from_slice_on(&values[..31], &[31], device)
            .await?
            .tanh()
            .await?,
    )
    .await?;
    let input = storage.view(DynLayout::strided(&[n], &[1])?, 4)?;
    let expected = (4..n + 4)
        .flat_map(|at| reference[4 * (at % 31)..4 * (at % 31 + 1)].iter().copied())
        .collect::<Vec<_>>();
    assert_eq!(to_le_bytes(&input.tanh().await?).await?, expected);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_conditional_and_unary_coverage() -> Result<()> {
    selection(&Device::Cpu).await?;
    functions(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn expanded_value_operations_preserve_gradients() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2.], &[2])?.with_grad()?;
    let mask = Tensor::from_slice(&[1u8, 0], &[2])?;
    for result in [
        x.erf().await,
        x.normcdf().await,
        x.elu(1f32).await,
        x.affine(2f32, 1f32).await,
        mask.where_cond(&x, &x).await,
    ] {
        assert!(
            backward(&result?, None, BackwardMode::Detached)
                .await?
                .get(&x)
                .unwrap()
                .is_some()
        );
    }
    let alias = backward(&x.gelu_erf().await?.sum(.., false).await?, None, BackwardMode::Detached).await?;
    let full = backward(
        &x.apply(clumsy_tensor::Gelu::new(clumsy_tensor::GeluVariant::Full))
            .await?
            .sum(.., false)
            .await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert_eq!(
        to_le_bytes(alias.get(&x).unwrap().unwrap()).await?,
        to_le_bytes(full.get(&x).unwrap().unwrap()).await?
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn conditional_capture_is_rejected() -> Result<()> {
    let x = Tensor::from_slice(&[1f32], &[1])?;
    let mask = Tensor::from_slice(&[1u8], &[1])?;
    assert!(
        clumsy_tensor::capture::with_capture(async { mask.where_cond(&x, &x).await })
            .await
            .is_err()
    );
    Ok(())
}
#[cfg(any(feature = "cuda", feature = "hip"))]
fn images() -> Result<Vec<clumsy_tensor::Image>> {
    let path = std::env::var_os("CLUMSY_KERNEL_IMAGES").ok_or_else(|| {
        anyhow::anyhow!("set CLUMSY_KERNEL_IMAGES to the exact UNARY, BINARY, TERNARY and DATA images under test")
    })?;
    clumsy_tensor::Image::from_directory(std::path::Path::new(&path))
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires exact CUDA UNARY/BINARY/TERNARY and DATA images in CLUMSY_KERNEL_IMAGES"]
async fn cuda_conditional_coverage() -> Result<()> {
    selection(&Device::cuda_with_images(0, images()?)?).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires exact CUDA UNARY/BINARY/TERNARY and DATA images in CLUMSY_KERNEL_IMAGES"]
async fn cuda_unary_coverage() -> Result<()> {
    functions(&Device::cuda_with_images(0, images()?)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires exact HIP UNARY/BINARY/TERNARY and DATA images in CLUMSY_KERNEL_IMAGES"]
async fn hip_conditional_coverage() -> Result<()> {
    selection(&Device::hip_with_images(0, images()?)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires exact HIP UNARY/BINARY/TERNARY and DATA images in CLUMSY_KERNEL_IMAGES"]
async fn hip_unary_coverage() -> Result<()> {
    functions(&Device::hip_with_images(0, images()?)?).await
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA/HIP owners, deliberately without kernel images"]
async fn empty_new_operations_do_not_require_images() -> Result<()> {
    for device in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 3], &device).await?;
        let mask = Tensor::from_slice_on::<u16>(&[], &[0, 3], &device).await?;
        for out in [
            x.erf().await?,
            x.normcdf().await?,
            x.elu(1f32).await?,
            x.affine(2f32, 1f32).await?,
            x.gelu_erf().await?,
            x.eq(&x).await?,
            x.maximum(&x).await?,
            mask.where_cond(&x, &x).await?,
            x.to_dtype(DType::F64).await?,
        ] {
            assert_eq!(out.numel(), 0);
        }
    }
    Ok(())
}
