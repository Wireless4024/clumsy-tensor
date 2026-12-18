use clumsy_compute::ops::{
    Cos,
    Log,
    Policy,
    Recip,
    Rsqrt,
    Sin,
    Sqrt,
    UAdd,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    grad_graph,
    hvp,
    hvp_graph,
    vjp,
    vjp_graph,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorElement,
};

#[derive(Clone, Copy, Debug)]
enum Rule {
    Log,
    Sqrt(Policy),
    Rsqrt,
    Recip(Policy),
    Sin,
    Cos,
}
const RULES: [Rule; 8] = [
    Rule::Log,
    Rule::Sqrt(Policy::Full),
    Rule::Sqrt(Policy::Approx),
    Rule::Rsqrt,
    Rule::Recip(Policy::Full),
    Rule::Recip(Policy::Approx),
    Rule::Sin,
    Rule::Cos,
];
impl Rule {
    async fn apply(self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Log => x.apply(Log).await,
            Self::Sqrt(policy) => x.apply(Sqrt(policy)).await,
            Self::Rsqrt => x.apply(Rsqrt(Policy::Full)).await,
            Self::Recip(policy) => x.apply(Recip(policy)).await,
            Self::Sin => x.apply(Sin).await,
            Self::Cos => x.apply(Cos).await,
        }
    }
    fn derivatives(self, x: f64) -> [f64; 3] {
        let r = 1. / x;
        let q = x.sqrt();
        match self {
            Self::Log => [r, -r * r, 2. * r * r * r],
            Self::Sqrt(_) => [0.5 / q, -0.25 * r / q, 0.375 * r * r / q],
            Self::Rsqrt => [-0.5 * r / q, 0.75 * r * r / q, -1.875 * r * r * r / q],
            Self::Recip(_) => [-r * r, 2. * r * r * r, -6. * r * r * r * r],
            Self::Sin => [x.cos(), -x.sin(), -x.cos()],
            Self::Cos => [-x.sin(), -x.cos(), x.sin()],
        }
    }
}

async fn values<T: TensorElement>(value: &Tensor) -> Result<Vec<T>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<T>()?
        .to_vec())
}
fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.),
        "{actual} != {expected}"
    );
}

#[clumsy_compute_macros::test]
async fn family_graph_admission() -> Result<()> {
    let mut failures = Vec::new();
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::from_slice(&[0.75f64], &[])?
            .to_dtype(dtype)
            .await?
            .with_grad()?;
        for rule in RULES {
            if let Err(error) = backward(&rule.apply(&x).await?, None, BackwardMode::Recorded).await {
                failures.push(format!("{rule:?}/{dtype:?}: {error:#}"));
            }
        }
        let mask = Tensor::from_slice(&[1u8], &[])?;
        if let Err(error) = backward(
            &mask.where_cond(&x, &x.sqr().await?).await?,
            None,
            BackwardMode::Recorded,
        )
        .await
        {
            failures.push(format!("Where/{dtype:?}: {error:#}"));
        }
    }
    assert!(
        failures.is_empty(),
        "missing family graph capability:\n{}",
        failures.join("\n")
    );
    Ok(())
}

macro_rules! cases {($name:ident,$ty:ty,$tolerance:expr) => {
    async fn $name(device:&Device)->Result<()> {
        let points:[$ty;16]=[-3.5,-1.,-<$ty>::MIN_POSITIVE,-<$ty>::from_bits(1),-0.,0.,
            <$ty>::from_bits(1),<$ty>::MIN_POSITIVE,0.25,0.75,1.25,3.5,<$ty>::MAX,
            <$ty>::INFINITY,<$ty>::NEG_INFINITY,<$ty>::NAN];
        let weights:[$ty;16]=[0.25,-0.,0.,-2.,1.5,<$ty>::MIN_POSITIVE,<$ty>::from_bits(1),-<$ty>::from_bits(1),
            <$ty>::MAX,-<$ty>::MAX,<$ty>::INFINITY,<$ty>::NEG_INFINITY,<$ty>::NAN,1.,-1.,0.5];
        let data:Vec<_>=(0..257).flat_map(|i|[99.,points[i%16],99.]).collect();
        let incoming:Vec<_>=(0..257).flat_map(|i|[99.,weights[(i/16)%16]]).collect();
        let x=Tensor::from_slice_on(&data,&[data.len()],device).await?.view(DynLayout::strided(&[257],&[3])?,1)?.with_grad()?;
        let seed=Tensor::from_slice_on(&incoming,&[incoming.len()],device).await?.view(DynLayout::strided(&[257],&[2])?,1)?.with_grad()?;
        for rule in RULES {
            let output=rule.apply(&x).await?;
            let graph=clumsy_tensor::no_grad(async {backward(&output, Some(&seed), BackwardMode::Recorded).await}).await?;
            let actual=graph.get(&x)?.unwrap();assert!(actual.requires_grad());
            assert!(actual.device().same_device(&device.as_ref()));
            // Default scalar arithmetic can reassociate across graph intermediates.
            if clumsy_compute::math::STRICT_MATH {
                let direct=backward(&output, Some(&seed), BackwardMode::Detached).await?;
                for (i,(a,b)) in values::<$ty>(actual).await?.into_iter().zip(values::<$ty>(direct.get(&x)?.unwrap()).await?).enumerate() {
                    if b.is_nan() {assert!(a.is_nan(),"{rule:?} parity at {i}: {a}");}
                    else {assert_eq!(a.to_bits(),b.to_bits(),"{rule:?} parity at {i}: {a} != {b}");}
                }
            }

            let data:[$ty;4]=[0.5,0.75,1.25,2.];let weights:[$ty;4]=[0.5,-1.,2.,-0.75];
            let direction:[$ty;4]=[0.25,-1.,2.,0.5];
            let x=Tensor::from_slice_on(&data,&[4],device).await?.with_grad()?;
            let seed=Tensor::from_slice_on(&weights,&[4],device).await?.with_grad()?;
            let v=Tensor::from_slice_on(&direction,&[4],device).await?.with_grad()?;
            let ones=Tensor::from_slice_on(&[1 as $ty;4],&[4],device).await?;
            // Both derivative values outlive their original output/loss handles.
            let first=backward(&rule.apply(&x).await?, Some(&seed), BackwardMode::Recorded).await?.get(&x)?.unwrap().clone();
            let next=vjp(&[(&first,&ones)],&[&x,&seed],ConstantOutputs::Reject).await?;
            let first=values::<$ty>(&first).await?;let dx=values::<$ty>(&next[0]).await?;let dg=values::<$ty>(&next[1]).await?;
            let h={let loss=rule.apply(&x).await?.mul(&seed).await?.sum(.., false).await?;hvp_graph(&loss,&[&x],&[&v]).await?};
            let third=vjp(&[(&h[0],&ones)],&[&x,&v,&seed],ConstantOutputs::Reject).await?;
            let h=values::<$ty>(&h[0]).await?;let hx=values::<$ty>(&third[0]).await?;
            let hv=values::<$ty>(&third[1]).await?;let hg=values::<$ty>(&third[2]).await?;
            for i in 0..4 {
                let [d1,d2,d3]=rule.derivatives(data[i] as f64);let g=weights[i] as f64;let v=direction[i] as f64;
                close(first[i] as f64,g*d1,$tolerance);close(dx[i] as f64,g*d2,$tolerance);
                close(dg[i] as f64,d1,$tolerance);close(h[i] as f64,g*d2*v,$tolerance);
                close(hx[i] as f64,g*d3*v,$tolerance);close(hv[i] as f64,g*d2,$tolerance);
                close(hg[i] as f64,d2*v,$tolerance);
            }
            let x=Tensor::from_slice_on(&[1.25 as $ty],&[],device).await?.with_grad()?;
            let loss=rule.apply(&x).await?;let h=hvp_graph(&loss,&[&x],&[&x]).await?;
            let [_,d2,d3]=rule.derivatives(1.25);
            close(values::<$ty>(&h[0]).await?[0] as f64,1.25*d2,$tolerance);
            close(values::<$ty>(&grad(&h[0],&[&x]).await?[0]).await?[0] as f64,d2+1.25*d3,$tolerance);
            let empty=Tensor::from_slice_on::<$ty>(&[],&[0],device).await?.with_grad()?;
            assert_eq!(backward(&rule.apply(&empty).await?, None, BackwardMode::Recorded).await?.get(&empty)?.unwrap().numel(),0);
            assert_eq!(hvp(&rule.apply(&empty).await?.sum(.., false).await?,&[&empty],&[&empty]).await?[0].numel(),0);
        }

        let data:[$ty;4]=[-0.75,-0.25,0.5,1.];let direction:[$ty;4]=[0.25,-1.,2.,0.5];
        let x=Tensor::from_slice_on(&data,&[4],device).await?.with_grad()?;
        let v=Tensor::from_slice_on(&direction,&[4],device).await?.with_grad()?;
        let (first,h)={
            let s=x.apply(UAdd(2 as $ty)).await?;
            let loss=s.apply(Sqrt(Policy::Full)).await?.log().await?.add(&s.rsqrt().await?).await?.add(&s.apply(Recip::default()).await?).await?
                .add(&x.sin().await?.mul(&x.cos().await?).await?).await?.sum(.., false).await?;
            (grad_graph(&loss,&[&x]).await?,hvp_graph(&loss,&[&x],&[&v]).await?)
        };
        let ones=Tensor::from_slice_on(&[1 as $ty;4],&[4],device).await?;
        let next=vjp(&[(&h[0],&ones)],&[&x,&v],ConstantOutputs::Reject).await?;
        let first=values::<$ty>(&first[0]).await?;let h=values::<$ty>(&h[0]).await?;
        let dx=values::<$ty>(&next[0]).await?;let dv=values::<$ty>(&next[1]).await?;
        for i in 0..4 {
            // Independent simplification: .5*log(s)+s^(-.5)+1/s+.5*sin(2*x).
            let x=data[i] as f64;let r=1./(x+2.);let q=1./(x+2.).sqrt();let v=direction[i] as f64;
            let d1=0.5*r-0.5*r*q-r*r+(2.*x).cos();
            let d2=-0.5*r*r+0.75*r*r*q+2.*r*r*r-2.*(2.*x).sin();
            let d3=r*r*r-1.875*r*r*r*q-6.*r*r*r*r-4.*(2.*x).cos();
            close(first[i] as f64,d1,$tolerance);close(h[i] as f64,d2*v,$tolerance);
            close(dx[i] as f64,d3*v,$tolerance);close(dv[i] as f64,d2,$tolerance);
        }
        device.synchronize().await?;
        println!("UNARY_GRAPH {device:?}: {}; eight configurations, 257 strided edge pairs each, HVP/third, tracked seeds/directions, composition and empties",stringify!($ty));
        Ok(())
    }
};}
cases!(f32_cases, f32, 3e-5);
cases!(f64_cases, f64, 3e-12);

macro_rules! selection {
    ($name:ident,$ty:ty,$tiny:expr,$seed:expr) => {
        async fn $name(device: &Device) -> Result<()> {
            for mask in [
                Tensor::from_slice_on(&[1u8, 0, 1, 0, 1, 0], &[2, 3], device).await?,
                Tensor::from_slice_on(&[1u16, 0, 1, 0, 1, 0], &[2, 3], device).await?,
                Tensor::from_slice_on(&[1u32, 0, 1, 0, 1, 0], &[2, 3], device).await?,
                Tensor::from_slice_on(&[-1i64, 0, 1, 0, -2, 0], &[2, 3], device).await?,
            ] {
                let a = Tensor::from_slice_on(&[2 as $ty, 3., 5.], &[3], device)
                    .await?
                    .with_grad()?;
                let b = Tensor::from_slice_on(&[7 as $ty], &[], device)
                    .await?
                    .with_grad()?;
                let seed = Tensor::from_slice_on(&[1 as $ty, 2., 3., 4., 5., 6.], &[2, 3], device)
                    .await?
                    .with_grad()?;
                let gradients = backward(
                    &mask.where_cond(&a, &b).await?,
                    Some(&seed),
                    BackwardMode::Recorded,
                )
                .await?;
                let da = gradients.get(&a)?.unwrap();
                let db = gradients.get(&b)?.unwrap();
                assert_eq!(values::<$ty>(da).await?, [1., 5., 3.]);
                assert_eq!(values::<$ty>(db).await?, [12.]);
                assert!(gradients.get(&mask)?.is_none());
                let next = grad(&da.sum(.., false).await?, &[&a, &b, &seed]).await?;
                assert_eq!(values::<$ty>(&next[0]).await?, [0., 0., 0.]);
                assert_eq!(values::<$ty>(&next[1]).await?, [0.]);
                assert_eq!(values::<$ty>(&next[2]).await?, [1., 0., 1., 0., 1., 0.]);
                assert_eq!(
                    values::<$ty>(&grad(db, &[&seed]).await?[0]).await?,
                    [0., 1., 0., 1., 0., 1.]
                );
                let repeated = backward(
                    &mask.where_cond(&a, &a).await?,
                    Some(&seed),
                    BackwardMode::Recorded,
                )
                .await?;
                let da = repeated.get(&a)?.unwrap();
                assert_eq!(values::<$ty>(da).await?, [5., 7., 9.]);
                assert_eq!(
                    values::<$ty>(&grad(&da.sum(.., false).await?, &[&seed]).await?[0]).await?,
                    [1.; 6]
                );
                let constant = backward(&mask.where_cond(&a, &b).await?, None, BackwardMode::Recorded).await?;
                let da = constant.get(&a)?.unwrap();
                assert!(!da.requires_grad());
                let ones = Tensor::from_slice_on(&[1 as $ty; 3], &[3], device).await?;
                assert_eq!(
                    values::<$ty>(&vjp_graph(&[(da, &ones)], &[&a], ConstantOutputs::Allow).await?[0]).await?,
                    [0.; 3]
                );
            }

            // A selected VJP is finite even when its discarded Log lane is negative.
            // Squaring the tiny negative denominator would underflow in Div's VJP.
            let x = Tensor::from_slice_on(&[$tiny as $ty, 1.], &[2], device)
                .await?
                .with_grad()?;
            let seed = Tensor::from_slice_on(&[$seed as $ty], &[], device)
                .await?
                .with_grad()?;
            let first = backward(
                &x.log().await?,
                Some(&seed.broadcast_as(&[2])?),
                BackwardMode::Recorded,
            )
            .await?
            .get(&x)?
            .unwrap()
            .clone();
            assert!(values::<$ty>(&first).await?[0].is_nan());
            let mask = Tensor::from_slice_on(&[0u8, 1], &[2], device).await?;
            let zero = Tensor::from_slice_on(&[0 as $ty], &[], device).await?;
            let selected = mask.where_cond(&first, &zero).await?.sum(.., false).await?;
            assert_eq!(values::<$ty>(&selected).await?, [$seed as $ty]);
            let next = grad(&selected, &[&x, &seed]).await?;
            assert_eq!(values::<$ty>(&next[0]).await?, [0., -($seed as $ty)]);
            assert_eq!(values::<$ty>(&next[1]).await?, [1.]);
            Ok(())
        }
    };
}
selection!(f32_selection, f32, -1e-30, 1e-20);
selection!(f64_selection, f64, -1e-200, 1e-100);

async fn domains(device: &Device) -> Result<()> {
    {
        for (primal, cotangent) in [(DType::F32, DType::F64), (DType::F64, DType::F32)] {
            let x = Tensor::from_slice_on(&[1.5f32], &[], device)
                .await?
                .to_dtype(primal)
                .await?
                .with_grad_dtype(cotangent)?;
            for rule in RULES {
                assert!(
                    (async { backward(&rule.apply(&x).await?, None, BackwardMode::Recorded).await })
                        .await
                        .is_err()
                );
            }
        }
    }
    let x = Tensor::from_slice_on(&[clumsy_tensor::F8E4M3FN::from_f32(1.5)], &[], device)
        .await?
        .with_grad()?;
    for rule in RULES {
        if matches!(rule, Rule::Sin | Rule::Cos) {
            assert!(rule.apply(&x).await.is_err());
            continue;
        }
        if !matches!(device, Device::Cpu) {
            // The existing native unary ABI is homogeneous F32/F64. The mixed
            // narrow-primal/F32-gradient first-order adapter is CPU-only.
            let error = rule.apply(&x).await.unwrap_err();
            assert!(matches!(
                error.downcast_ref::<clumsy_tensor::TensorError>(),
                Some(clumsy_tensor::TensorError::BackwardNotSupported { .. })
            ));
            continue;
        }
        let y = rule.apply(&x).await?;
        assert_eq!(
            backward(&y, None, BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap()
                .dtype(),
            DType::F32
        );
        assert!(backward(&y, None, BackwardMode::Recorded).await.is_err());
    }
    let mask = Tensor::from_slice_on(&[1u8], &[], device).await?;
    let half = Tensor::from_slice_on(&[clumsy_tensor::F16::from_f32(1.)], &[], device)
        .await?
        .with_grad()?;
    assert!(mask.where_cond(&half, &half).await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_f32_family() -> Result<()> {
    f32_cases(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_f64_family() -> Result<()> {
    f64_cases(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_selection_and_log_inactive_lane() -> Result<()> {
    f32_selection(&Device::Cpu).await?;
    f64_selection(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn graph_admission_remains_same_domain() -> Result<()> {
    domains(&Device::Cpu).await
}
