//! Named methods must be thin wrappers over the exact existing operation.
use clumsy_compute::ops::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    BF16,
    Cast,
    Device,
    F8E4M3FN,
    F8E5M2,
    F16,
    Result,
    Tensor,
};

async fn check(device: &Device) -> Result<()> {
    macro_rules! compare {($x:ident;$($name:ident=>$op:ident),+) => {$(
        assert_eq!(to_le_bytes(&$x.$name().await?).await?,to_le_bytes(&$x.apply($op::default()).await?).await?,stringify!($name));
    )+};}
    macro_rules! dtype {($ty:ty,$exponent:expr)=>{{
        let source:Vec<$ty>=(0..1031).map(|i|(0.25f32+(i%17) as f32*0.25).conv()).collect();
        let base=Tensor::from_slice(&source,&[source.len()])?.to_device(device).await?;
        let x=base.view(clumsy_tensor::DynLayout::strided(&[3,17],&[37,2])?,1)?;
        compare!(x;identity=>Identity,neg=>Neg,abs=>Abs,sqr=>Sqr,cube=>Cube,relu=>Relu,sign=>Sign,
            ceil=>Ceil,floor=>Floor,round=>Round,sqrt=>Sqrt,rsqrt=>Rsqrt,recip=>Recip,exp=>Exp,log=>Log);
        let value=0.75f32.conv::<$ty>();
        assert_eq!(to_le_bytes(&x.add_scalar(value).await?).await?,to_le_bytes(&x.apply(UAdd(value)).await?).await?);
        assert_eq!(to_le_bytes(&x.sub_scalar(value).await?).await?,to_le_bytes(&x.apply(USub(value)).await?).await?);
        assert_eq!(to_le_bytes(&x.mul_scalar(value).await?).await?,to_le_bytes(&x.apply(UMul(value)).await?).await?);
        assert_eq!(to_le_bytes(&x.div_scalar(value).await?).await?,to_le_bytes(&x.apply(UDiv(value)).await?).await?);
        assert_eq!(to_le_bytes(&x.powi(3).await?).await?,to_le_bytes(&x.apply(UPowi(3)).await?).await?);
        assert_eq!(to_le_bytes(&x.powf($exponent).await?).await?,to_le_bytes(&x.apply(UPowf($exponent)).await?).await?);
        assert_eq!(base.to_device(&Device::Cpu).await?.as_slice::<$ty>()?.len(),source.len());
    }};}
    dtype!(f32, 0.5f32);
    dtype!(f64, 0.5f64);
    dtype!(F16, 0.5f32);
    dtype!(BF16, 0.5f32);
    // Native FP8 exports cover polynomials and uniform powers, not plain unaries.
    macro_rules! fp8 {($ty:ty)=>{{
        let x=Tensor::from_slice(&[<$ty>::from_f32(0.5);17],&[17])?.to_device(device).await?;
        compare!(x;sqr=>Sqr,cube=>Cube);
        if matches!(device, Device::Cpu) {
            compare!(x;identity=>Identity,neg=>Neg,abs=>Abs,relu=>Relu,sign=>Sign,
                ceil=>Ceil,floor=>Floor,round=>Round,sqrt=>Sqrt,rsqrt=>Rsqrt,recip=>Recip,exp=>Exp,log=>Log);
        }
        assert_eq!(to_le_bytes(&x.powf(0.5f32).await?).await?,to_le_bytes(&x.apply(UPowf(0.5f32)).await?).await?);
    }};}
    fp8!(F8E4M3FN);
    fp8!(F8E5M2);
    let x = Tensor::from_slice(&[0.25f32, 1., 2.], &[3])?.to_device(device).await?;
    assert_eq!(
        to_le_bytes(&x.sin().await?).await?,
        to_le_bytes(&x.apply(Sin).await?).await?
    );
    assert_eq!(
        to_le_bytes(&x.cos().await?).await?,
        to_le_bytes(&x.apply(Cos).await?).await?
    );
    assert_eq!(
        to_le_bytes(&x.powf(0.5f32).await?).await?,
        to_le_bytes(&x.apply(UPowf(0.5f32)).await?).await?
    );
    assert!(
        x.powf(0.5f64).await.is_err(),
        "do not silently change exponent precision"
    );
    assert!(
        x.powf(0.5).await.is_err(),
        "Tensor storage does not infer an unsuffixed exponent's type"
    );
    let x64 = Tensor::from_slice(&[4f64], &[1])?.to_device(device).await?;
    assert!(x64.powf(0.5f32).await.is_err());
    let integers = Tensor::from_slice(&[-2i32, 0, 3], &[3])?.to_device(device).await?;
    assert_eq!(
        to_le_bytes(&integers.sqr().await?).await?,
        to_le_bytes(&integers.apply(Sqr).await?).await?
    );
    assert!(integers.exp().await.is_err());
    assert!(integers.powf(0.5f32).await.is_err());
    device.synchronize().await?;
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_shortcuts_preserve_the_unary_catalogue() -> Result<()> {
    check(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA; execute explicitly"]
async fn cuda_shortcuts_preserve_the_unary_catalogue() -> Result<()> {
    check(&Device::cuda(0)?).await
}

async fn configured_rounding_and_reciprocal(device: &Device) -> Result<()> {
    let source = [-3.5f32, -2.5, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 3.5, 4.25, 8.0];
    let base = Tensor::from_slice(&source, &[12])?.to_device(device).await?;
    for x in [
        base.clone(),
        base.view(clumsy_tensor::DynLayout::strided(&[4], &[3])?, 1)?,
    ] {
        let original = to_le_bytes(&x.to_device(&Device::Cpu).await?).await?;
        let values: Vec<f32> = original
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        for mode in [
            RoundMode::NearestEven,
            RoundMode::NearestAway,
            RoundMode::TowardZero,
            RoundMode::Up,
            RoundMode::Down,
        ] {
            let result = x.round_with(mode).await?.to_device(&Device::Cpu).await?;
            let expected: Vec<_> = values
                .iter()
                .map(|&x| match mode {
                    RoundMode::NearestEven => x.round_ties_even(),
                    RoundMode::NearestAway => x.round(),
                    RoundMode::TowardZero => x.trunc(),
                    RoundMode::Up => x.ceil(),
                    RoundMode::Down => x.floor(),
                })
                .map(f32::to_bits)
                .collect();
            assert_eq!(
                result
                    .as_slice::<f32>()?
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                expected
            );
        }
        for policy in [Policy::Full, Policy::Approx] {
            let result = x.recip_with(policy).await?.to_device(&Device::Cpu).await?;
            for (&got, &x) in result.as_slice::<f32>()?.iter().zip(&values) {
                let want = 1.0 / x;
                if want.is_finite() {
                    assert!(
                        got.to_bits().abs_diff(want.to_bits()) <= 3,
                        "{policy:?}: {x} -> {got}, expected {want}"
                    );
                } else {
                    assert_eq!(got, want);
                }
            }
        }
    }
    {
        let x = Tensor::from_slice(&[1.5f32, 2.5, 4.0], &[3])?
            .to_device(device)
            .await?
            .detach()
            .with_grad()?;
        for mode in [
            RoundMode::NearestEven,
            RoundMode::NearestAway,
            RoundMode::TowardZero,
            RoundMode::Up,
            RoundMode::Down,
        ] {
            let y = x.round_with(mode).await?;
            let gradients = backward(&y.sum(.., false).await?, None, BackwardMode::Detached).await?;
            assert_eq!(
                gradients
                    .get(&x)
                    .unwrap()
                    .unwrap()
                    .detach()
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<f32>()?,
                [0.0; 3]
            );
        }
        for policy in [Policy::Full, Policy::Approx] {
            let y = x.recip_with(policy).await?;
            let gradients = backward(&y.sum(.., false).await?, None, BackwardMode::Detached).await?;
            let y = y.detach().to_device(&Device::Cpu).await?;
            let g = gradients
                .get(&x)
                .unwrap()
                .unwrap()
                .detach()
                .to_device(&Device::Cpu)
                .await?;
            for (&v, &g) in y.as_slice::<f32>()?.iter().zip(g.as_slice::<f32>()?.iter()) {
                assert!((g + v * v).abs() < 1e-6);
            }
        }
    }
    device.synchronize().await
}
#[clumsy_compute_macros::test]
async fn cpu_rounding_modes_and_reciprocal_policies() -> Result<()> {
    configured_rounding_and_reciprocal(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA; execute explicitly"]
async fn cuda_rounding_modes_and_reciprocal_policies() -> Result<()> {
    configured_rounding_and_reciprocal(&Device::cuda(0)?).await
}
