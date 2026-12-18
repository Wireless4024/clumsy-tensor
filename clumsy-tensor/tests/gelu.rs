//! GELU conveniences use the ordinary allocation, parameter and capture path.
use clumsy_compute::{
    Cast,
    ops::UnaryOp,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    BF16,
    Device,
    DynLayout,
    F8E4M3FN,
    F8E5M2,
    F16,
    Gelu,
    GeluVariant,
    Result,
    Tensor,
};

async fn check(device: &Device) -> Result<()> {
    macro_rules! dtype {
        ($ty:ty,$tolerance:expr) => {{
            let source: Vec<$ty> = (0..1027).map(|i| ((i % 65) as f32 * 0.125 - 4.).conv()).collect();
            let base = Tensor::from_slice(&source, &[source.len()])?.to_device(device).await?;
            for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
                let op = Gelu::new(variant);
                let mut views = Vec::new();
                for n in [0, 1, 3, 4, 5, 17, 257, 1027] {
                    views.push((base.view(DynLayout::contiguous(&[n])?, 0)?, (0..n).collect::<Vec<_>>()));
                }
                views.push((base.view(DynLayout::contiguous(&[17])?, 1)?, (1..18).collect()));
                views.push((
                    base.view(DynLayout::strided(&[3, 17], &[24, 1])?, 1)?,
                    (0..51).map(|i| 1 + (i / 17) * 24 + i % 17).collect(),
                ));
                views.push((
                    base.view(DynLayout::strided(&[17, 3], &[1, 24])?, 1)?,
                    (0..51).map(|i| 1 + (i / 3) + (i % 3) * 24).collect(),
                ));
                views.push((
                    base.view(DynLayout::strided(&[3, 17], &[0, 1])?, 0)?,
                    (0..51).map(|i| i % 17).collect(),
                ));
                let strides = [364usize, 121, 59, 28, 13, 5, 2];
                views.push((
                    base.view(DynLayout::strided(&[2; 7], &strides)?, 1)?,
                    (0usize..128)
                        .map(|i| {
                            1 + strides
                                .iter()
                                .enumerate()
                                .map(|(axis, s)| ((i >> (6 - axis)) & 1) * s)
                                .sum::<usize>()
                        })
                        .collect(),
                ));
                for (view, indices) in views {
                    let output = view.apply(op).await?.to_device(&Device::Cpu).await?;
                    assert_eq!(output.dtype(), view.dtype());
                    assert_eq!(
                        output.layout().dims().collect::<Vec<_>>(),
                        view.layout().dims().collect::<Vec<_>>()
                    );
                    for (&actual, index) in output.as_slice::<$ty>()?.iter().zip(indices) {
                        let expected: $ty = op.scalar(source[index]);
                        let a = actual.conv::<f64>();
                        let b = expected.conv::<f64>();
                        assert!(
                            (a - b).abs() <= $tolerance * b.abs().max(1.0),
                            "{} {variant:?} index={index}: {a} != {b}",
                            stringify!($ty)
                        );
                    }
                }
            }
            assert_eq!(
                to_le_bytes(&base.gelu().await?).await?,
                to_le_bytes(&base.apply(Gelu::new(GeluVariant::Tanh)).await?).await?
            );
            assert_eq!(
                to_le_bytes(&base.gelu().await?).await?,
                to_le_bytes(&base.apply(Gelu::default()).await?).await?
            );
            assert_eq!(
                to_le_bytes(&base.to_device(&Device::Cpu).await?).await?,
                to_le_bytes(&Tensor::from_slice(&source, &[source.len()])?).await?
            );
        }};
    }
    dtype!(f32, 1e-3);
    dtype!(f64, 3e-14);
    dtype!(F16, 0.002);
    dtype!(BF16, 0.016);
    if matches!(device, Device::Cpu) {
        dtype!(F8E4M3FN, 0.25);
        dtype!(F8E5M2, 0.5);
    }
    let one = Tensor::from_slice(&[1f32], &[1])?.to_device(device).await?;
    assert_ne!(
        to_le_bytes(&one.gelu().await?).await?,
        to_le_bytes(&one.apply(Gelu::new(GeluVariant::Full)).await?).await?
    );
    assert_ne!(
        to_le_bytes(&one.gelu().await?).await?,
        to_le_bytes(&one.apply(Gelu::new(GeluVariant::Quick)).await?).await?
    );
    assert!(
        Tensor::from_slice(&[1u32], &[1])?
            .to_device(device)
            .await?
            .gelu()
            .await
            .is_err()
    );
    device.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_gelu_variants_and_views() -> Result<()> {
    check(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[test]
fn gelu_ptx_exports_are_independent_of_variant() {
    use std::collections::BTreeSet;
    let ptx = clumsy_kernels::catalogue::with_variant(
        &clumsy_kernels::UNARY,
        clumsy_kernels::BackendKey::CUDA,
        |_, variant| variant.and_then(clumsy_kernels::Variant::ptx).unwrap(),
    );
    let names: BTreeSet<_> = ptx
        .lines()
        .filter_map(|line| {
            line.split_once(".entry clumsy_gelu_")
                .map(|(_, tail)| tail.split('(').next().unwrap().trim())
        })
        .collect();
    let expected: BTreeSet<_> = ["f32", "f64", "f16", "bf16"]
        .into_iter()
        .flat_map(|dtype| ["contiguous", "strided"].map(move |entry| format!("{dtype}_{entry}")))
        .chain(
            [
                "bf16_backward_bf16",
                "bf16_backward_f32",
                "f32_backward",
                "f64_backward",
                "f32_grouped",
            ]
            .map(String::from),
        )
        .collect();
    assert_eq!(names, expected.iter().map(String::as_str).collect());
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA; execute explicitly"]
async fn cuda_gelu_variants_and_views() -> Result<()> {
    check(&Device::cuda(0)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and native unary artifacts; execute explicitly"]
async fn hip_gelu_variants_and_views() -> Result<()> {
    check(&Device::hip(0)?).await
}

#[clumsy_compute_macros::test]
async fn gelu_backward_retains_every_variant() -> Result<()> {
    use clumsy_compute::ops::UnaryBackward;
    let input = Tensor::from_slice(&[1f32], &[1])?.with_grad()?;
    for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
        let op = Gelu::new(variant);
        let y = input.apply(op).await?;
        assert_eq!(
            backward(&y, None, BackwardMode::Detached)
                .await?
                .get(&input)
                .unwrap()
                .unwrap()
                .as_slice::<f32>()?[0],
            op.backward(1f32, op.scalar(1f32), 1.)
        );
    }
    assert!(clumsy_tensor::no_grad(async { input.gelu().await }).await.is_ok());
    Ok(())
}
