//! Ordinary Tensor launches, independently checked against real-function slopes.
use super::numerical;
use clumsy_compute::ops::*;
use clumsy_kernels::UNARY;
use clumsy_kernels::unary::backward::BackwardKernel;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    Device,
    DynLayout,
    GradStore,
    Result,
    Tensor,
    TensorElement,
    TensorError,
};
use std::{
    collections::BTreeSet,
    fmt::Debug,
};

trait Scalar: TensorElement + Copy + Debug + PartialEq {
    fn from_f64(value: f64) -> Self;
    fn f64(self) -> f64;
}
impl Scalar for f32 {
    fn from_f64(value: f64) -> Self {
        value as Self
    }
    fn f64(self) -> f64 {
        self as f64
    }
}
impl Scalar for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }
    fn f64(self) -> f64 {
        self
    }
}
async fn values<T: TensorElement>(tensor: &Tensor) -> Result<Vec<T>> {
    Ok(tensor
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<T>()?
        .to_vec())
}
async fn check<T: Scalar, O: BackwardKernel<T> + Copy + 'static, R: UnaryOp<f64, Output = f64>>(
    device: &Device,
    op: O,
    reference: R,
    positive: bool,
    zero: bool,
    seen: &mut BTreeSet<String>,
) -> Result<()> {
    let points = [-2.375f64, -1.625, -0.875, -0.375, 0.375, 0.875, 1.625, 2.375];
    let data: Vec<_> = (0..1000)
        .map(|i| T::from_f64(if positive { points[i % 8].abs() } else { points[i % 8] }))
        .collect();
    let seed_data: Vec<_> = (0..520).map(|i| T::from_f64((i % 7) as f64 * 0.25 - 0.75)).collect();
    let base = Tensor::from_slice_on(&data, &[data.len()], device).await?;
    let seed_base = Tensor::from_slice_on(&seed_data, &[seed_data.len()], device).await?;
    let x = base.view(DynLayout::strided(&[257], &[3])?, 1)?.with_grad()?;
    let seed = seed_base.view(DynLayout::strided(&[257], &[2])?, 1)?;
    let y = x.apply(op).await?;
    let mut store = GradStore::new();
    let tolerance = if size_of::<T>() == 4 { 3e-6 } else { 2e-8 };
    let mut held = None;
    for round in [1, 2, 1] {
        if held.is_some() && round == 1 {
            store.reset();
        }
        store.accumulate(&y, Some(&seed)).await?;
        let gradient = store.get(&x).unwrap().unwrap();
        assert!(gradient.device().same_device(&device.as_ref()));
        if let Some(old) = &held {
            assert!(gradient.shares_storage(old));
        } else {
            held = Some(gradient.clone());
        }
        for (i, actual) in values::<T>(gradient).await?.into_iter().enumerate() {
            let slope = if zero {
                0.
            } else {
                numerical(&reference, data[1 + 3 * i].f64())
            };
            let expected = slope * seed_data[1 + 2 * i].f64() * f64::from(round);
            assert!(
                (actual.f64() - expected).abs() <= tolerance * expected.abs().max(1.),
                "{} {:?} i={i} round={round}: {:?} != {expected}",
                O::BACKWARD.name(),
                device,
                actual
            );
        }
    }
    assert_eq!(values::<T>(&base).await?, data);
    assert_eq!(values::<T>(&seed_base).await?, seed_data);
    seen.insert(O::BACKWARD.name().into());
    Ok(())
}

async fn catalogue(device: &Device, f64: bool) -> Result<()> {
    let mut seen = BTreeSet::new();
    let backend = match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => clumsy_kernels::BackendKey::CUDA,
        #[cfg(feature = "hip")]
        Device::Hip(_) => clumsy_kernels::BackendKey::HIP,
        other => anyhow::bail!("native unary catalogue requires CUDA or HIP, got {other}"),
    };
    macro_rules! plain {($ty:ty;$zero:expr;$($op:expr),+) => {$(check::<$ty,_,_>(device,$op,$op,false,$zero,&mut seen).await?;)+};}
    macro_rules! dtype {($ty:ty)=>{{
        plain!($ty;false;Identity,Neg,Abs,Sqr,Cube,Relu,Recip::default(),Exp,Sin,Cos,UPowi(3));
        plain!($ty;false;clumsy_compute::ops::backward::recipe::DerivativeExp::Libm);
        check::<$ty,_,_>(device,Sqrt(Policy::Full),Sqrt(Policy::Full),true,false,&mut seen).await?;
        check::<$ty,_,_>(device,Rsqrt(Policy::Full),Rsqrt(Policy::Full),true,false,&mut seen).await?;
        check::<$ty,_,_>(device,Log,Log,true,false,&mut seen).await?;
        check::<$ty,_,_>(device,UAdd(2 as $ty),UAdd(2f64),false,false,&mut seen).await?;
        check::<$ty,_,_>(device,USub(2 as $ty),USub(2f64),false,false,&mut seen).await?;
        check::<$ty,_,_>(device,UMul(2 as $ty),UMul(2f64),false,false,&mut seen).await?;
        check::<$ty,_,_>(device,UDiv(2 as $ty),UDiv(2f64),false,false,&mut seen).await?;
        check::<$ty,_,_>(device,UPowf(2.5 as $ty),UPowf(2.5f64),true,false,&mut seen).await?;
        plain!($ty;false;Erf,NormCdf);
        check::<$ty,_,_>(device,Elu(1.75 as $ty),Elu(1.75f64),false,false,&mut seen).await?;
        check::<$ty,_,_>(device,Affine {mul:-2.25 as $ty,add:0.75 as $ty},Affine {mul:-2.25f64,add:0.75f64},false,false,&mut seen).await?;
        check::<$ty,_,_>(device,Clamp::new(-1 as $ty,1 as $ty)?,Clamp::new(-1f64,1f64)?,false,false,&mut seen).await?;
        plain!($ty;true;Sign,Ceil,Floor,Round::default());
        for variant in [GeluVariant::Full,GeluVariant::Tanh,GeluVariant::Quick] {
            let op=Gelu::new(variant);check::<$ty,_,_>(device,op,op,false,false,&mut seen).await?;
        }
        for variant in [SigmoidVariant::Native,SigmoidVariant::Accurate] {
            let op=Sigmoid::new(variant);check::<$ty,_,_>(device,op,op,false,false,&mut seen).await?;
        }
        for variant in [SiluVariant::Native,SiluVariant::Accurate] {
            let op=Silu::new(variant);check::<$ty,_,_>(device,op,op,false,false,&mut seen).await?;
        }
        for variant in [TanhVariant::Native,TanhVariant::Accurate] {
            let op=Tanh::new(variant);check::<$ty,_,_>(device,op,op,false,false,&mut seen).await?;
        }
    }};}
    dtype!(f32);
    if f64 {
        dtype!(f64);
    }
    let operations = [
        "identity",
        "neg",
        "abs",
        "sqr",
        "cube",
        "relu",
        "sign",
        "ceil",
        "floor",
        "round",
        "sqrt",
        "rsqrt",
        "recip",
        "exp",
        "log",
        "sin",
        "cos",
        "uadd",
        "usub",
        "umul",
        "udiv",
        "powf",
        "powi",
        "gelu",
        "sigmoid",
        "silu",
        "tanh",
        "erf",
        "normcdf",
        "elu",
        "affine",
        "clamp",
        "derivative_exp",
    ];
    let expected: BTreeSet<_> = operations
        .iter()
        .flat_map(|op| {
            if f64 { &["f32", "f64"][..] } else { &["f32"][..] }
                .iter()
                .map(move |dtype| format!("clumsy_{op}_{dtype}_backward"))
        })
        .collect();
    assert_eq!(
        seen, expected,
        "every primitive backward export needs nonempty Tensor coverage"
    );
    let symbols = clumsy_kernels::catalogue::with_variant(&UNARY, backend, |_, variant| {
        variant.expect("unary has an implementation for this backend").symbols()
    });
    let embedded: BTreeSet<_> = symbols
        .iter()
        .map(|symbol| symbol.name)
        .filter(|name| name.ends_with("_backward") && (f64 || !name.contains("_f64_")))
        .map(str::to_owned)
        .collect();
    // The F32-only Log1p recipe is exercised by forward_primitives.
    let mut embedded_expected = expected;
    embedded_expected.insert("clumsy_log1p_f32_backward".into());
    assert_eq!(
        embedded, embedded_expected,
        "unexpected or missing embedded backward entry"
    );
    device.synchronize().await?;
    println!(
        "UNARY_BACKWARD {device:?}: {} primitive entries; {} operation/configuration cases; strided overwrite, add and reset",
        seen.len(),
        47 * if f64 { 2 } else { 1 }
    );
    Ok(())
}

async fn layouts_and_saved_output(device: &Device) -> Result<()> {
    let layouts = [
        (vec![0, 3], vec![3, 1], vec![3, 1]),
        (vec![], vec![], vec![]),
        (vec![17], vec![1], vec![1]),
        (vec![4099], vec![1], vec![1]),
        (vec![3, 17], vec![0, 1], vec![23, 1]),
        (vec![17, 3], vec![1, 24], vec![1, 0]),
        (
            vec![2; 7],
            vec![1093, 364, 121, 59, 28, 13, 5],
            vec![729, 243, 81, 27, 9, 3, 1],
        ),
    ];
    for (dims, xs, gs) in layouts {
        let xl = DynLayout::strided(&dims, &xs)?;
        let gl = DynLayout::strided(&dims, &gs)?;
        let data: Vec<_> = (0..xl.span_elements() + 2)
            .map(|i| ((i % 13) as f32 - 6.) * 0.125)
            .collect();
        let seeds: Vec<_> = (0..gl.span_elements() + 2)
            .map(|i| ((i % 7) as f32 - 3.) * 0.25)
            .collect();
        let x = Tensor::from_slice_on(&data, &[data.len()], device)
            .await?
            .view(xl, 1)?
            .with_grad()?;
        let seed = Tensor::from_slice_on(&seeds, &[seeds.len()], device)
            .await?
            .view(gl, 1)?;
        let y = x.exp().await?;
        let gradient = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        let actual = values::<f32>(gradient.get(&x).unwrap().unwrap()).await?;
        let expected: Vec<_> = values::<f32>(&y)
            .await?
            .into_iter()
            .zip(values::<f32>(&seed).await?)
            .map(|(y, g)| g.mul_add(y, 0.))
            .collect();
        assert_eq!(
            actual, expected,
            "Exp must consume the actual saved output, dims={dims:?}"
        );
    }
    // A view chain and a shared parent also use the ordinary reduction rule.
    let x = Tensor::from_slice_on(&[0.75f32], &[], device).await?.with_grad()?;
    let input = x.broadcast_as(&[3, 5])?.permute(&[1, 0])?;
    let y = input.sqr().await?.add(&input).await?;
    assert_eq!(
        values::<f32>(
            backward(&y, None, BackwardMode::Detached)
                .await?
                .get(&x)
                .unwrap()
                .unwrap()
        )
        .await?,
        [37.5]
    );
    Ok(())
}

async fn boundaries(device: &Device, f64: bool) -> Result<()> {
    let x = Tensor::from_slice_on(&[2f32; 17], &[17], device).await?.with_grad()?;
    let y = x.apply(UAdd(1f32)).await?;
    let mut store = GradStore::new();
    let nan = Tensor::from_slice_on(&[f32::NAN; 17], &[17], device).await?;
    store.accumulate(&y, Some(&nan)).await?;
    let held = store.get(&x).unwrap().unwrap().clone();
    store.reset();
    let negative_zero = Tensor::from_slice_on(&[-0f32; 17], &[17], device).await?;
    store.accumulate(&y, Some(&negative_zero)).await?;
    assert!(
        values::<f32>(&held)
            .await?
            .iter()
            .all(|value| value.to_bits() == (-0f32).to_bits())
    );
    store.reset();
    store.accumulate(&y, None).await?;
    assert!(held.shares_storage(store.get(&x).unwrap().unwrap()));
    assert_eq!(values::<f32>(&held).await?, [1.; 17]);
    let scaled = x.apply(UMul(3f32)).await?;
    store.reset();
    store.accumulate(&scaled, Some(&held)).await?;
    assert_eq!(values::<f32>(&held).await?, [3.; 17]);
    let root = x.apply(UMul(2f32)).await?.add(&scaled).await?;
    store.accumulate(&root, Some(&held)).await?;
    assert_eq!(values::<f32>(&held).await?, [18.; 17]);
    let saved = held.reshape(&[1, 17])?;
    let root = x.mul(&saved).await?;
    assert_eq!(
        store
            .accumulate(&root, None)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::AliasedMutation)
    );
    assert_eq!(values::<f32>(&held).await?, [18.; 17]);
    assert!(matches!(
        backward(
            &super::unsupported::terminal_only(&x).await?,
            None,
            BackwardMode::Recorded
        )
        .await
        .unwrap_err()
        .downcast_ref::<TensorError>(),
        Some(TensorError::HigherOrderNotSupported { .. })
    ));
    for (seed, error) in [
        (
            Tensor::from_slice_on(&[1f32; 16], &[16], device).await?,
            TensorError::ShapeMismatch,
        ),
        (
            Tensor::from_slice_on(&[1f64; 17], &[17], device).await?,
            TensorError::DType {
                expected: clumsy_tensor::DType::F32,
                actual: clumsy_tensor::DType::F64,
            },
        ),
        (Tensor::from_slice(&[1f32; 17], &[17])?, TensorError::BackendMismatch),
    ] {
        assert_eq!(
            store
                .accumulate(&y, Some(&seed))
                .await
                .unwrap_err()
                .downcast_ref::<TensorError>(),
            Some(&error)
        );
        assert_eq!(values::<f32>(&held).await?, [18.; 17]);
    }
    #[derive(Clone, Copy)]
    struct Custom;
    impl UnaryOp<f32> for Custom {
        type Output = f32;
        fn scalar(&self, _: f32) -> f32 {
            panic!("no CPU fallback")
        }
    }
    impl UnaryBackward<f32> for Custom {
        type InputGrad = f32;
        type OutputGrad = f32;
        fn backward(&self, _: f32, _: f32, _: f32) -> f32 {
            panic!("no CPU fallback")
        }
    }
    for n in [0, 1] {
        let x = Tensor::from_slice_on(&[1f32][..n], &[n], device).await?.with_grad()?;
        assert!(matches!(
            x.apply(Custom).await.unwrap_err().downcast_ref::<TensorError>(),
            Some(TensorError::BackwardNotSupported { .. })
        ));
        assert!(!clumsy_tensor::no_grad(async { x.exp().await }).await?.requires_grad());
        assert!(!x.detach().exp().await?.requires_grad());
        assert!(x.exp().await?.requires_grad());
    }
    assert!(Tensor::from_slice_on(&[1u32], &[1], device).await?.with_grad().is_err());
    let narrow = Tensor::from_slice_on(&[clumsy_tensor::BF16::from_f32(0.)], &[1], device)
        .await?
        .with_grad()?;
    assert_eq!(narrow.gradient_spec().unwrap().dtype(), clumsy_tensor::DType::F32);
    let gradients = backward(&narrow.exp().await?, None, BackwardMode::Detached).await?;
    assert_eq!(values::<f32>(gradients.get(&narrow)?.unwrap()).await?, [1.]);
    for (input, op) in [(20f32, 0), (10., 1)] {
        let x = Tensor::from_slice_on(&[input], &[1], device).await?.with_grad()?;
        let y = if op == 0 {
            x.apply(Sigmoid::new(SigmoidVariant::Accurate)).await?
        } else {
            x.apply(Tanh::new(TanhVariant::Accurate)).await?
        };
        assert_eq!(values::<f32>(&y).await?, [1.]);
        let actual = values::<f32>(
            backward(&y, None, BackwardMode::Detached)
                .await?
                .get(&x)
                .unwrap()
                .unwrap(),
        )
        .await?[0];
        let e = if op == 0 {
            (-f64::from(input)).exp()
        } else {
            (-2. * f64::from(input)).exp()
        };
        let expected = if op == 0 {
            e / (1. + e).powi(2)
        } else {
            4. * e / (1. + e).powi(2)
        };
        assert!(actual > 0. && (f64::from(actual) - expected).abs() <= expected * 3e-6);
    }
    async fn large_seeds<O: UnaryOp<f64, Output = f64> + Copy + 'static>(device: &Device, op: O) -> Result<()> {
        let x = Tensor::from_slice_on(&[2f32; 2], &[2], device).await?.with_grad()?;
        let seed = Tensor::from_slice_on(&[1e20f32, -1e20], &[2], device).await?;
        let actual = values::<f32>(
            backward(&x.apply(op).await?, Some(&seed), BackwardMode::Detached)
                .await?
                .get(&x)
                .unwrap()
                .unwrap(),
        )
        .await?;
        let expected = numerical(&op, 2.) * f64::from(1e20f32);
        for (actual, expected) in actual.into_iter().zip([expected, -expected]) {
            assert!(
                (f64::from(actual) - expected).abs() <= expected.abs() * 3e-6,
                "large cotangent preserves the derivative"
            );
        }
        Ok(())
    }
    large_seeds(device, Gelu::new(GeluVariant::Full)).await?;
    large_seeds(device, Sigmoid::new(SigmoidVariant::Accurate)).await?;
    large_seeds(device, Silu::new(SiluVariant::Accurate)).await?;
    let negative = Tensor::from_slice_on(&[-2f32], &[1], device).await?.with_grad()?;
    assert_eq!(
        values::<f32>(
            backward(&negative.apply(UPowf(3f32)).await?, None, BackwardMode::Detached)
                .await?
                .get(&negative)
                .unwrap()
                .unwrap()
        )
        .await?,
        [12.]
    );
    assert!(
        values::<f32>(
            backward(&negative.apply(UPowf(2.5f32)).await?, None, BackwardMode::Detached)
                .await?
                .get(&negative)
                .unwrap()
                .unwrap()
        )
        .await?[0]
            .is_nan()
    );
    if f64 {
        let x = Tensor::from_slice_on(&[1f64], &[1], device).await?.with_grad()?;
        let p = 1. + 2f64.powi(-30);
        for y in [x.apply(UMul(p)).await?, x.apply(UPowf(p)).await?] {
            assert_eq!(
                values::<f64>(
                    backward(&y, None, BackwardMode::Detached)
                        .await?
                        .get(&x)
                        .unwrap()
                        .unwrap()
                )
                .await?,
                [p]
            );
        }
        for p in [0, 1, u32::MAX] {
            assert_eq!(
                values::<f64>(
                    backward(&x.apply(UPowi(p)).await?, None, BackwardMode::Detached)
                        .await?
                        .get(&x)
                        .unwrap()
                        .unwrap()
                )
                .await?,
                [f64::from(p)]
            );
        }
        let negative = Tensor::from_slice_on(&[-2f64], &[1], device).await?.with_grad()?;
        assert_eq!(
            values::<f64>(
                backward(&negative.apply(UPowf(3f64)).await?, None, BackwardMode::Detached)
                    .await?
                    .get(&negative)
                    .unwrap()
                    .unwrap()
            )
            .await?,
            [12.]
        );
        assert!(
            values::<f64>(
                backward(&negative.apply(UPowf(p)).await?, None, BackwardMode::Detached)
                    .await?
                    .get(&negative)
                    .unwrap()
                    .unwrap()
            )
            .await?[0]
                .is_nan()
        );
    }
    device.synchronize().await
}
async fn run(device: Device, f64: bool) -> Result<()> {
    if !f64 {
        for n in [0, 1] {
            let x = Tensor::from_slice_on(&[1f64][..n], &[n], &device).await?;
            assert!(matches!(
                x.with_grad().unwrap_err().downcast_ref::<TensorError>(),
                Some(TensorError::UnsupportedOperation { .. })
            ));
        }
    }
    catalogue(&device, f64).await?;
    layouts_and_saved_output(&device).await?;
    boundaries(&device, f64).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA unary backward exports"]
async fn cuda_unary_backward() -> Result<()> {
    run(Device::cuda(0)?, true).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP unary backward exports"]
async fn hip_unary_backward() -> Result<()> {
    run(Device::hip(0)?, true).await
}
