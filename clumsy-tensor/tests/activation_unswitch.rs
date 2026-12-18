//! Configured activation dispatch keeps dtype, layout and numerical contracts.
use clumsy_compute::{
    Cast,
    ops::UnaryOp,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    Device,
    DynLayout,
    F8E4M3FN,
    F8E5M2,
    F16,
    Result,
    Sigmoid,
    SigmoidVariant,
    Silu,
    SiluVariant,
    Tanh,
    TanhVariant,
    Tensor,
};

async fn check(device: &Device) -> Result<()> {
    macro_rules! dtype {
        ($ty:ty) => {{
            macro_rules! exercise {
                ($op:expr,$accurate:expr) => {{
                    let op = $op;
                    let mut source: Vec<$ty> = (0..1027).map(|i| ((i % 65) as f32 * 0.25 - 8.).conv()).collect();
                    source.extend(
                        [
                            -100f32,
                            -88.,
                            -87.,
                            -86.5,
                            -0.,
                            0.,
                            1e-38,
                            86.5,
                            87.,
                            88.,
                            100.,
                            f32::INFINITY,
                            f32::NEG_INFINITY,
                            f32::NAN,
                        ]
                        .map(|x| x.conv::<$ty>()),
                    );
                    let base = Tensor::from_slice(&source, &[source.len()])?
                        .to_device(device)
                        .await?;
                    let mut views = Vec::new();
                    for n in [0, 1, 3, 4, 5, 17, 257, source.len()] {
                        views.push((
                            base.view(DynLayout::contiguous(&[n])?, 0)?,
                            (0..n).collect::<Vec<_>>(),
                        ));
                    }
                    views.push((base.view(DynLayout::contiguous(&[17])?, 1)?, (1..18).collect()));
                    for (dims, strides) in [([3, 17], [24, 1]), ([17, 3], [1, 24]), ([3, 17], [0, 1])] {
                        views.push((
                            base.view(DynLayout::strided(&dims, &strides)?, 1)?,
                            (0..51)
                                .map(|i| 1 + (i / dims[1]) * strides[0] + (i % dims[1]) * strides[1])
                                .collect(),
                        ));
                    }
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
                        let output = view.apply(op).await?;
                        let output = output.to_device(&Device::Cpu).await?;
                        assert_eq!(output.dtype(), view.dtype());
                        assert_eq!(
                            output.layout().dims().collect::<Vec<_>>(),
                            view.layout().dims().collect::<Vec<_>>()
                        );
                        for (&actual, index) in output.as_slice::<$ty>()?.iter().zip(indices) {
                            let x = source[index];
                            let expected: $ty = op.scalar(x);
                            let a = actual.conv::<f64>();
                            let b = expected.conv::<f64>();
                            let steps = actual.to_bits().abs_diff(expected.to_bits()) as u64;
                            let valid = if b.is_nan() {
                                a.is_nan()
                            } else if b == 0. || !b.is_finite() {
                                actual.to_bits() == expected.to_bits()
                            } else if $accurate {
                                a.is_finite() && steps <= if size_of::<$ty>() < 4 { 1 } else { 8 }
                            } else if size_of::<$ty>() < 4 {
                                a.is_finite() && (steps <= 2 || (a - b).abs() <= 2f64.powi(-20))
                            } else {
                                (a - b).abs()
                                    <= if size_of::<$ty>() == 8 {
                                        3e-14 * b.abs().max(1.)
                                    } else {
                                        2f64.powi(-10) * x.conv::<f64>().abs().max(1.)
                                    }
                            };
                            assert!(
                                valid,
                                "{} {op:?} input={x:?}: {actual:?} != {expected:?}, steps={steps}",
                                stringify!($ty)
                            );
                        }
                    }
                    assert_eq!(
                        base.to_device(&Device::Cpu).await?.to_le_bytes().await?,
                        Tensor::from_slice(&source, &[source.len()])?
                            .to_le_bytes()
                            .await?
                    );
                }};
            }
            for variant in [SigmoidVariant::Native, SigmoidVariant::Accurate] {
                exercise!(Sigmoid::new(variant), variant == SigmoidVariant::Accurate);
            }
            for variant in [SiluVariant::Native, SiluVariant::Accurate] {
                exercise!(Silu::new(variant), variant == SiluVariant::Accurate);
            }
            for variant in [TanhVariant::Native, TanhVariant::Accurate] {
                exercise!(Tanh::new(variant), variant == TanhVariant::Accurate);
            }
            let source = [-3f32, -1., -0., 0., 1., 3.].map(|x| x.conv::<$ty>());
            let input = Tensor::from_slice(&source, &[2, 3])?.to_device(device).await?;
            macro_rules! convenience {
                ($default:ident,$op:ident) => {{
                    assert_eq!(
                        input.$default().await?.to_le_bytes().await?,
                        input.apply($op::default()).await?.to_le_bytes().await?
                    );
                }};
            }
            convenience!(sigmoid, Sigmoid);
            convenience!(silu, Silu);
            convenience!(tanh, Tanh);
        }};
    }
    dtype!(f32);
    dtype!(f64);
    dtype!(F16);
    dtype!(BF16);
    if matches!(device, Device::Cpu) {
        dtype!(F8E4M3FN);
        dtype!(F8E5M2);
    }
    let integers = Tensor::from_slice(&[1u32], &[1])?.to_device(device).await?;
    assert!(integers.sigmoid().await.is_err());
    assert!(integers.silu().await.is_err());
    assert!(integers.tanh().await.is_err());
    assert!(integers.apply(Sigmoid::new(SigmoidVariant::Accurate)).await.is_err());
    assert!(integers.apply(Silu::new(SiluVariant::Accurate)).await.is_err());
    assert!(integers.apply(Tanh::new(TanhVariant::Accurate)).await.is_err());
    device.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_configured_activations_and_views() -> Result<()> {
    check(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA; execute explicitly"]
async fn cuda_configured_activations_and_views() -> Result<()> {
    check(&Device::cuda(0)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and a native pointwise artifacts; execute explicitly"]
async fn hip_configured_activations_and_views() -> Result<()> {
    check(&Device::hip(0)?).await
}

#[cfg(feature = "cuda")]
#[test]
fn activation_exports_do_not_multiply_by_configuration() {
    use std::collections::BTreeSet;
    let ptx = clumsy_kernels::catalogue::with_variant(
        &clumsy_kernels::UNARY,
        clumsy_kernels::BackendKey::CUDA,
        |_, variant| variant.and_then(clumsy_kernels::Variant::ptx).unwrap(),
    );
    for op in ["sigmoid", "silu", "tanh"] {
        let prefix = format!(".entry clumsy_{op}_");
        let names: BTreeSet<_> = ptx
            .lines()
            .filter_map(|line| {
                line.split_once(&prefix)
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
        assert_eq!(names, expected.iter().map(String::as_str).collect(), "{op}");
    }
}

#[clumsy_compute_macros::test]
async fn activation_conveniences_preserve_default_backward_rules() -> Result<()> {
    let input = Tensor::from_slice(&[1f32], &[1])?.with_grad()?;
    macro_rules! check {
        ($default:ident,$op:ident) => {{
            let expected = backward(&input.apply($op::default()).await?, None, BackwardMode::Detached).await?;
            let actual = backward(&input.$default().await?, None, BackwardMode::Detached).await?;
            assert_eq!(
                actual.get(&input).unwrap().unwrap().to_le_bytes().await?,
                expected.get(&input).unwrap().unwrap().to_le_bytes().await?
            );
            assert!(
                !clumsy_tensor::no_grad(async { input.$default().await })
                    .await?
                    .requires_grad()
            );
        }};
    }
    check!(sigmoid, Sigmoid);
    check!(silu, Silu);
    check!(tanh, Tanh);
    Ok(())
}
