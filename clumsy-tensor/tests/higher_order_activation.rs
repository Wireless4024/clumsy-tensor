use clumsy_compute::ops::{
    Gelu,
    GeluVariant,
    NormCdf,
    Sigmoid,
    SigmoidVariant,
    Silu,
    SiluVariant,
    Tanh,
    TanhVariant,
    UnaryOp,
    backward::recipe::DerivativeExp,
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
    Sigmoid(Sigmoid),
    Silu(Silu),
    Tanh(Tanh),
    Gelu(Gelu),
    NormCdf,
}
fn rules() -> Vec<Rule> {
    let mut result = Vec::new();
    for variant in [SigmoidVariant::Native, SigmoidVariant::Accurate] {
        result.push(Rule::Sigmoid(Sigmoid::new(variant)));
    }
    for variant in [SiluVariant::Native, SiluVariant::Accurate] {
        result.push(Rule::Silu(Silu::new(variant)));
    }
    for variant in [TanhVariant::Native, TanhVariant::Accurate] {
        result.push(Rule::Tanh(Tanh::new(variant)));
    }
    for variant in [GeluVariant::Full, GeluVariant::Quick, GeluVariant::Tanh] {
        result.push(Rule::Gelu(Gelu::new(variant)));
    }
    result
}
impl Rule {
    fn ordered(self) -> bool {
        !clumsy_compute::math::ALGEBRAIC_ON_ACCURATE
            && match self {
                Self::Sigmoid(op) => op.variant == SigmoidVariant::Accurate,
                Self::Silu(op) => op.variant == SiluVariant::Accurate,
                Self::Tanh(op) => op.variant == TanhVariant::Accurate,
                Self::Gelu(op) => {
                    matches!(op.variant, GeluVariant::Full)
                }
                Self::NormCdf => false,
            }
    }
    async fn apply(self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Sigmoid(op) => x.apply(op).await,
            Self::Silu(op) => x.apply(op).await,
            Self::Tanh(op) => x.apply(op).await,
            Self::Gelu(op) => x.apply(op).await,
            Self::NormCdf => x.apply(NormCdf).await,
        }
    }
    fn derivatives(self, x: f64) -> [f64; 3] {
        let logistic = |z: f64| {
            let e = (-z.abs()).exp();
            let s = if z >= 0. { 1. / (1. + e) } else { e / (1. + e) };
            (s, e / ((1. + e) * (1. + e)))
        };
        let gate = |z: f64, k: f64, j: f64, l: f64| {
            let (s, p) = logistic(z);
            let q = 1. - 2. * s;
            [
                s + x * p * k,
                2. * p * k + x * (p * q * k * k + p * j),
                3. * (p * q * k * k + p * j) + x * (p * (1. - 6. * p) * k * k * k + 3. * p * q * k * j + p * l),
            ]
        };
        match self {
            Self::Sigmoid(_) => {
                let (s, p) = logistic(x);
                [p, p * (1. - 2. * s), p * (1. - 6. * p)]
            }
            Self::Tanh(_) => {
                let t = x.tanh();
                let e = (-2. * x.abs()).exp();
                let p = 4. * e / ((1. + e) * (1. + e));
                [p, -2. * t * p, (6. * t * t - 2.) * p]
            }
            Self::Silu(_) => gate(x, 1., 0., 0.),
            Self::Gelu(op) => match op.variant {
                GeluVariant::Full => {
                    let p = (-0.5 * x * x).exp() / (2. * core::f64::consts::PI).sqrt();
                    [NormCdf.scalar(x) + x * p, (2. - x * x) * p, (x * x * x - 4. * x) * p]
                }
                GeluVariant::Quick => gate(1.702 * x, 1.702, 0., 0.),
                GeluVariant::Tanh => {
                    let c = 1.5957691216057308;
                    let b = 0.044715;
                    gate(
                        c * (x + b * x * x * x),
                        c * (1. + 3. * b * x * x),
                        6. * c * b * x,
                        6. * c * b,
                    )
                }
            },
            Self::NormCdf => {
                let p = (-0.5 * x * x).exp() / (2. * core::f64::consts::PI).sqrt();
                [p, -x * p, (x * x - 1.) * p]
            }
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
        let x = Tensor::from_slice_on(&[0.75f64], &[], &Device::Cpu)
            .await?
            .to_dtype(dtype)
            .await?
            .with_grad()?;
        for rule in rules() {
            if let Err(error) = backward(&rule.apply(&x).await?, None, BackwardMode::Recorded).await {
                failures.push(format!("{rule:?}/{dtype:?}: {error:#}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "missing activation graph capability:\n{}",
        failures.join("\n")
    );
    Ok(())
}

macro_rules! cases {($name:ident,$ty:ty,$tolerance:expr) => {
    async fn $name(device:&Device,start:usize)->Result<()> {
        let mut family=rules();let configurations=family.len();family.push(Rule::NormCdf);
        assert!(start<family.len());
        let native_zero_signs=false;
        for rule in family.into_iter().skip(start) {
            // Algebraic scalar kernels and graph nodes can regroup differently.
            // Keep edge bit parity for ordered recipes and analytic checks for all.
            if rule.ordered() {
            let points:Vec<$ty>=vec![-<$ty>::MAX,-101.,-52.,-40.5,-32.5,-20.,-14.5390625,-10.7,-10.5,-8.,-1.,
                -<$ty>::MIN_POSITIVE,-<$ty>::from_bits(1),-0.,0.,<$ty>::from_bits(1),<$ty>::MIN_POSITIVE,
                0.75,8.,10.,20.,32.5,40.5,<$ty>::MAX,<$ty>::NEG_INFINITY,<$ty>::INFINITY,<$ty>::NAN];
            let weights:[$ty;10]=[-2.,-0.,0.,1.,4.,1e-12,<$ty>::from_bits(1),<$ty>::MAX,<$ty>::INFINITY,<$ty>::NAN];
            let count=points.len()*weights.len()+1;
            let data:Vec<_>=(0..count).flat_map(|i|[99.,points[i%points.len()],99.]).collect();
            let incoming:Vec<_>=(0..count).flat_map(|i|[99.,weights[(i/points.len())%weights.len()]]).collect();
            let x=Tensor::from_slice_on(&data,&[data.len()],device).await?.view(DynLayout::strided(&[count],&[3])?,1)?.with_grad()?;
            let seed=Tensor::from_slice_on(&incoming,&[incoming.len()],device).await?.view(DynLayout::strided(&[count],&[2])?,1)?.with_grad()?;
            let output=rule.apply(&x).await?;let direct=backward(&output, Some(&seed), BackwardMode::Detached).await?;
            let graph=clumsy_tensor::no_grad(async {backward(&output, Some(&seed), BackwardMode::Recorded).await}).await?;
            let actual=graph.get(&x)?.unwrap();assert!(actual.requires_grad());
            assert!(actual.device().same_device(&device.as_ref()));
            let mut zero_sign_differences=0;
            for (i,(a,b)) in values::<$ty>(actual).await?.into_iter().zip(values::<$ty>(direct.get(&x)?.unwrap()).await?).enumerate() {
                if b.is_nan() {assert!(a.is_nan(),"{rule:?} parity at {i}: {a}");}
                // Native F32/F64 arithmetic does not request signed-zero
                // preservation. Storage/selection still retain exact bits.
                else if native_zero_signs && b==0. {
                    assert_eq!(a,0.,"{rule:?} zero class at {i}");
                    if a.to_bits()!=b.to_bits() {zero_sign_differences+=1;}
                }
                else {assert_eq!(a.to_bits(),b.to_bits(),"{rule:?} parity at {i}: {a} != {b}");}
            }
            println!("ACTIVATION_PARITY {rule:?}: zero-sign differences={zero_sign_differences}; nonzero bits exact");
            }

            let data:[$ty;6]=[-2.,-0.75,-0.,0.,0.75,2.];let weights:[$ty;6]=[0.5,-1.,2.,-0.75,1.5,-2.];
            let direction:[$ty;6]=[0.25,-1.,2.,0.5,-0.5,1.5];
            let x=Tensor::from_slice_on(&data,&[6],device).await?.with_grad()?;
            let seed=Tensor::from_slice_on(&weights,&[6],device).await?.with_grad()?;
            let v=Tensor::from_slice_on(&direction,&[6],device).await?.with_grad()?;
            let ones=Tensor::from_slice_on(&[1 as $ty;6],&[6],device).await?;
            let first=backward(&rule.apply(&x).await?, Some(&seed), BackwardMode::Recorded).await?.get(&x)?.unwrap().clone();
            let next=vjp(&[(&first,&ones)],&[&x,&seed],ConstantOutputs::Reject).await?;
            let first=values::<$ty>(&first).await?;let dx=values::<$ty>(&next[0]).await?;let dg=values::<$ty>(&next[1]).await?;
            let h={let loss=rule.apply(&x).await?.mul(&seed).await?.sum(.., false).await?;hvp_graph(&loss,&[&x],&[&v]).await?};
            let third=vjp(&[(&h[0],&ones)],&[&x,&v,&seed],ConstantOutputs::Reject).await?;
            let h=values::<$ty>(&h[0]).await?;let hx=values::<$ty>(&third[0]).await?;
            let hv=values::<$ty>(&third[1]).await?;let hg=values::<$ty>(&third[2]).await?;
            for i in 0..6 {
                let [d1,d2,d3]=rule.derivatives(data[i] as f64);let g=weights[i] as f64;let v=direction[i] as f64;
                for (a,b) in [(first[i] as f64,g*d1),(dx[i] as f64,g*d2),(dg[i] as f64,d1),
                    (h[i] as f64,g*d2*v),(hx[i] as f64,g*d3*v),(hv[i] as f64,g*d2),(hg[i] as f64,d2*v)] {close(a,b,$tolerance);}
            }
            let empty=Tensor::from_slice_on::<$ty>(&[],&[0],device).await?.with_grad()?;
            assert_eq!(backward(&rule.apply(&empty).await?, None, BackwardMode::Recorded).await?.get(&empty)?.unwrap().numel(),0);
            assert_eq!(hvp(&rule.apply(&empty).await?.sum(.., false).await?,&[&empty],&[&empty]).await?[0].numel(),0);
            println!("ACTIVATION_RULE {} {rule:?}: strided parity, analytic VJP/HVP/third, tracked seed/direction and empty",stringify!($ty));
        }

        // Saved-output exponential leaves retain their own numerical evaluator.
        for op in [DerivativeExp::NativeNegative,DerivativeExp::Accurate,DerivativeExp::Libm] {
            let x=Tensor::from_slice_on(&[-2 as $ty,-0.,0.],&[3],device).await?.with_grad()?;
            let first=grad_graph(&x.apply(op).await?.sum(.., false).await?,&[&x]).await?.remove(0);
            let second=grad_graph(&first.sum(.., false).await?,&[&x]).await?.remove(0);
            let third=grad(&second.sum(.., false).await?,&[&x]).await?.remove(0);
            for value in [&first,&second,&third] {for (a,b) in values::<$ty>(value).await?.into_iter().zip([(-2f64).exp(),1.,1.]) {close(a as f64,b,$tolerance);}}
        }
        composition::<$ty>(device,$tolerance).await?;
        device.synchronize().await?;
        println!("ACTIVATION_GRAPH {device:?}: {}; family from index {start}, {} activation configurations plus NormCdf and three exponential leaves",stringify!($ty),configurations-start);Ok(())
    }
};}
cases!(f32_cases, f32, 5e-5);
cases!(f64_cases, f64, 8e-12);

async fn composition<T: TensorElement>(device: &Device, tolerance: f64) -> Result<()> {
    let dtype = T::DTYPE;
    let make = async |v: &[f64], shape: &[usize]| match dtype {
        DType::F32 => Tensor::from_slice_on(&v.iter().map(|x| *x as f32).collect::<Vec<_>>(), shape, device).await,
        DType::F64 => Tensor::from_slice_on(v, shape, device).await,
        _ => unreachable!(),
    };
    let data = [-1.25, -0.25, 0., 0.75];
    let x = make(&data, &[4]).await?.with_grad()?;
    let weight = make(&[1.5], &[]).await?.with_grad()?;
    let s = Rule::Sigmoid(Sigmoid::new(SigmoidVariant::Accurate));
    let t = Rule::Tanh(Tanh::new(TanhVariant::Accurate));
    let u = Rule::Silu(Silu::new(SiluVariant::Accurate));
    let g = Rule::Gelu(Gelu::new(GeluVariant::Full));
    let (first, h) = {
        let loss = s
            .apply(&x)
            .await?
            .mul(&t.apply(&x).await?)
            .await?
            .add(&g.apply(&u.apply(&x).await?).await?)
            .await?
            .mul(&weight)
            .await?
            .sum(.., false)
            .await?;
        (grad_graph(&loss, &[&x]).await?, hvp_graph(&loss, &[&x], &[&x]).await?)
    };
    let next = grad(&h[0].sum(.., false).await?, &[&x, &weight]).await?;
    let wide = async |value: &Tensor| {
        values::<f64>(
            &value
                .detach()
                .to_device(&Device::Cpu)
                .await?
                .to_dtype(DType::F64)
                .await?,
        )
        .await
    };
    let first = wide(&first[0]).await?;
    let h = wide(&h[0]).await?;
    let hx = wide(&next[0]).await?;
    let hw = wide(&next[1]).await?;
    let mut expected_w = 0.;
    for (i, x) in data.into_iter().enumerate() {
        let sy = 1. / (1. + (-x).exp());
        let ty = x.tanh();
        let uy = x * sy;
        let [s1, s2, s3] = s.derivatives(x);
        let [t1, t2, t3] = t.derivatives(x);
        let [u1, u2, u3] = u.derivatives(x);
        let [g1, g2, g3] = g.derivatives(uy);
        let d1 = s1 * ty + sy * t1 + g1 * u1;
        let d2 = s2 * ty + 2. * s1 * t1 + sy * t2 + g2 * u1 * u1 + g1 * u2;
        let d3 = s3 * ty + 3. * s2 * t1 + 3. * s1 * t2 + sy * t3 + g3 * u1 * u1 * u1 + 3. * g2 * u1 * u2 + g1 * u3;
        close(first[i], 1.5 * d1, tolerance);
        close(h[i], 1.5 * x * d2, tolerance);
        close(hx[i], 1.5 * (d2 + x * d3), tolerance);
        expected_w += x * d2;
    }
    close(hw[0], expected_w, tolerance);
    Ok(())
}

macro_rules! tails {
    ($name:ident,$ty:ty,$tolerance:expr) => {
        async fn $name(device: &Device) -> Result<()> {
            // CPU Accurate tail promises are stronger than the native GPU contract.
            // Native qualification keeps owner-local edge parity and limit guards.
            if matches!(device, Device::Cpu) && !clumsy_compute::math::ALGEBRAIC_ON_ACCURATE {
                for (rule, point) in [
                    (Rule::Sigmoid(Sigmoid::new(SigmoidVariant::Accurate)), 20.),
                    (Rule::Tanh(Tanh::new(TanhVariant::Accurate)), 10.),
                    (Rule::Silu(Silu::new(SiluVariant::Accurate)), -87.),
                    (Rule::Gelu(Gelu::new(GeluVariant::Full)), -12.),
                ] {
                    let x = Tensor::from_slice_on(&[point as $ty], &[], device)
                        .await?
                        .with_grad()?;
                    let first = grad_graph(&rule.apply(&x).await?, &[&x]).await?.remove(0);
                    let second = grad_graph(&first, &[&x]).await?.remove(0);
                    let third = grad(&second, &[&x]).await?.remove(0);
                    for (value, expected) in [&first, &second, &third].into_iter().zip(rule.derivatives(point)) {
                        let actual = values::<$ty>(value).await?[0] as f64;
                        // Relative comparison: an all-zero tail must not pass.
                        assert!(actual != 0. && actual.signum() == expected.signum());
                        assert!(
                            (actual - expected).abs() <= expected.abs() * $tolerance,
                            "tail {rule:?}/{point}: {actual} != {expected}"
                        );
                    }
                }
            }
            // Limit lanes share a tracked scalar seed with a finite control lane.
            for rule in [
                Rule::Silu(Silu::new(SiluVariant::Accurate)),
                Rule::Gelu(Gelu::new(GeluVariant::Quick)),
                Rule::Gelu(Gelu::new(GeluVariant::Full)),
                Rule::NormCdf,
            ] {
                if !rule.ordered() {
                    continue;
                }
                let data = [
                    <$ty>::NEG_INFINITY,
                    -<$ty>::MAX,
                    -40.5,
                    -32.5,
                    0.75,
                    32.5,
                    40.5,
                    <$ty>::MAX,
                    <$ty>::INFINITY,
                ];
                let x = Tensor::from_slice_on(&data, &[9], device).await?.with_grad()?;
                let seed = Tensor::from_slice_on(&[0.75 as $ty], &[], device)
                    .await?
                    .with_grad()?;
                let first = backward(
                    &rule.apply(&x).await?,
                    Some(&seed.broadcast_as(&[9])?),
                    BackwardMode::Recorded,
                )
                .await?
                .get(&x)?
                .unwrap()
                .clone();
                let second = grad_graph(&first.sum(.., false).await?, &[&x, &seed]).await?;
                let third = grad(&second[0].sum(.., false).await?, &[&x, &seed]).await?;
                for output in second.iter().chain(third.iter()) {
                    assert!(
                        values::<$ty>(output).await?.iter().all(|x| x.is_finite()),
                        "inactive tail {rule:?}"
                    );
                }
                let dx = values::<$ty>(&second[0]).await?;
                let dxx = values::<$ty>(&third[0]).await?;
                for i in [0, 1, 7, 8] {
                    assert_eq!(dx[i], 0.);
                    assert_eq!(dxx[i], 0.);
                }
                let [_, d2, d3] = rule.derivatives(0.75);
                close(dx[4] as f64, 0.75 * d2, $tolerance);
                close(dxx[4] as f64, 0.75 * d3, $tolerance);
            }
            Ok(())
        }
    };
}
tails!(f32_tails, f32, 3e-4);
tails!(f64_tails, f64, 3e-11);

async fn domains(device: &Device) -> Result<()> {
    {
        for (primal, cotangent) in [(DType::F32, DType::F64), (DType::F64, DType::F32)] {
            let x = Tensor::from_slice_on(&[1.5f32], &[], device)
                .await?
                .to_dtype(primal)
                .await?
                .with_grad_dtype(cotangent)?;
            for rule in rules() {
                assert!(
                    async { backward(&rule.apply(&x).await?, None, BackwardMode::Recorded).await }
                        .await
                        .is_err()
                );
            }
        }
    }
    let x = Tensor::from_slice_on(&[clumsy_tensor::F8E4M3FN::from_f32(1.5)], &[], device)
        .await?
        .with_grad()?;
    for rule in rules() {
        if matches!(device, Device::Cpu) {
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
        } else {
            assert!(matches!(
                rule.apply(&x)
                    .await
                    .unwrap_err()
                    .downcast_ref::<clumsy_tensor::TensorError>(),
                Some(clumsy_tensor::TensorError::BackwardNotSupported { .. })
            ));
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_f32_family() -> Result<()> {
    f32_cases(&Device::Cpu, 0).await
}
#[clumsy_compute_macros::test]
async fn cpu_f64_family() -> Result<()> {
    f64_cases(&Device::Cpu, 0).await
}
#[clumsy_compute_macros::test]
async fn cpu_tails_and_domains() -> Result<()> {
    f32_tails(&Device::Cpu).await?;
    f64_tails(&Device::Cpu).await?;
    domains(&Device::Cpu).await
}
