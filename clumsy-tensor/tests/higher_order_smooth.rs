use clumsy_compute::ops::{
    Elu,
    Erf,
    UPowf,
    UPowi,
    backward::recipe::DerivativeSign,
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
    Erf,
    Elu(f64),
    Powf(f64),
    Powi(u32),
}
fn rules() -> Vec<Rule> {
    let mut result = vec![Rule::Erf];
    for alpha in [-2., 0., 0.5, 1., 2.] {
        result.push(Rule::Elu(alpha));
    }
    for p in [-3., -2., -1., -0.5, 0., 0.5, 1., 1.5, 2., 3., 4., 5.] {
        result.push(Rule::Powf(p));
    }
    for n in [0, 1, 2, 3, 4, 5, 8] {
        result.push(Rule::Powi(n));
    }
    result
}
impl Rule {
    async fn apply(self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Erf => x.apply(Erf).await,
            Self::Elu(alpha) => {
                if x.dtype() == DType::F64 {
                    x.apply(Elu(alpha)).await
                } else {
                    x.apply(Elu(alpha as f32)).await
                }
            }
            Self::Powf(p) => {
                if x.dtype() == DType::F64 {
                    x.apply(UPowf(p)).await
                } else {
                    x.apply(UPowf(p as f32)).await
                }
            }
            Self::Powi(n) => x.apply(UPowi(n)).await,
        }
    }
    fn structural_zero(self) -> bool {
        matches!(self, Self::Powf(0.) | Self::Powi(0))
    }
    fn derivatives(self, x: f64) -> [f64; 3] {
        match self {
            Self::Erf => {
                let d = core::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp();
                [d, -2. * x * d, (4. * x * x - 2.) * d]
            }
            Self::Elu(alpha) => {
                if x >= 0. {
                    [1., 0., 0.]
                } else {
                    [alpha * x.exp(); 3]
                }
            }
            Self::Powf(p) => power_derivatives(x, p),
            Self::Powi(n) => power_derivatives(x, f64::from(n)),
        }
    }
}
fn power_derivatives(x: f64, p: f64) -> [f64; 3] {
    let mut coefficient = 1.;
    core::array::from_fn(|i| {
        coefficient *= p - i as f64;
        if coefficient == 0. {
            0.
        } else {
            coefficient * x.powf(p - i as f64 - 1.)
        }
    })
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
        "missing smooth/power graph capability:\n{}",
        failures.join("\n")
    );
    Ok(())
}

macro_rules! cases {
    ($name:ident,$ty:ty,$tolerance:expr) => {
        async fn $name(device: &Device, start: usize, elu_only: bool) -> Result<()> {
            let family = rules();
            assert!(start <= family.len());
            for rule in family
                .into_iter()
                .skip(start)
                .filter(|rule| !elu_only || matches!(rule, Rule::Elu(_)))
            {
                let points: [$ty; 23] = [
                    -<$ty>::MAX,
                    -40.5,
                    -6.,
                    -2.,
                    -0.75,
                    -<$ty>::MIN_POSITIVE,
                    -<$ty>::from_bits(1),
                    -0.,
                    0.,
                    <$ty>::from_bits(1),
                    <$ty>::MIN_POSITIVE,
                    0.25,
                    0.75,
                    1.,
                    2.,
                    6.,
                    10.,
                    32.5,
                    40.5,
                    <$ty>::MAX,
                    <$ty>::NEG_INFINITY,
                    <$ty>::INFINITY,
                    <$ty>::NAN,
                ];
                let weights: [$ty; 10] = [
                    -2.,
                    -0.,
                    0.,
                    1.,
                    1e-12,
                    <$ty>::from_bits(1),
                    <$ty>::MAX,
                    <$ty>::NEG_INFINITY,
                    <$ty>::INFINITY,
                    <$ty>::NAN,
                ];
                let count = points.len() * weights.len() + 1;
                let data: Vec<_> = (0..count)
                    .flat_map(|i| [99., points[i % points.len()], 99.])
                    .collect();
                let incoming: Vec<_> = (0..count)
                    .flat_map(|i| [99., weights[(i / points.len()) % weights.len()]])
                    .collect();
                let x = Tensor::from_slice_on(&data, &[data.len()], device)
                    .await?
                    .view(DynLayout::strided(&[count], &[3])?, 1)?
                    .with_grad()?;
                let seed = Tensor::from_slice_on(&incoming, &[incoming.len()], device)
                    .await?
                    .view(DynLayout::strided(&[count], &[2])?, 1)?
                    .with_grad()?;
                let output = rule.apply(&x).await?;
                let graph =
                    clumsy_tensor::no_grad(async { backward(&output, Some(&seed), BackwardMode::Recorded).await })
                        .await?;
                let actual = graph.get(&x)?.unwrap();
                assert_eq!(actual.requires_grad(), !rule.structural_zero());
                assert_eq!(actual.numel(), count);
                assert!(actual.device().same_device(&device.as_ref()));
                // Powers zero and one return zero or the seed without arithmetic to reassociate.
                if clumsy_compute::math::STRICT_MATH || matches!(rule, Rule::Powf(0. | 1.) | Rule::Powi(0 | 1)) {
                    let direct = backward(&output, Some(&seed), BackwardMode::Detached).await?;
                    for (i, (a, b)) in values::<$ty>(actual)
                        .await?
                        .into_iter()
                        .zip(values::<$ty>(direct.get(&x)?.unwrap()).await?)
                        .enumerate()
                    {
                        if b.is_nan() {
                            assert!(a.is_nan(), "{rule:?} parity at {i}: {a}");
                        } else {
                            assert_eq!(a.to_bits(), b.to_bits(), "{rule:?} parity at {i}: {a} != {b}");
                        }
                    }
                    println!("SMOOTH_PARITY {rule:?}: exact scalar/graph edge parity");
                }
                let data: [$ty; 6] = match rule {
                    Rule::Powf(p) if p.fract() != 0. => [0.25, 0.5, 0.75, 1., 1.5, 2.],
                    Rule::Powf(p) if p < 0. => [-2., -0.75, -0.25, 0.25, 0.75, 2.],
                    _ => [-2., -0.75, -0., 0., 0.75, 2.],
                };
                let weights: [$ty; 6] = [0.5, -1., 2., -0.75, 1.5, -2.];
                let direction: [$ty; 6] = [0.25, -1., 2., 0.5, -0.5, 1.5];
                let x = Tensor::from_slice_on(&data, &[6], device).await?.with_grad()?;
                let seed = Tensor::from_slice_on(&weights, &[6], device).await?.with_grad()?;
                let v = Tensor::from_slice_on(&direction, &[6], device)
                    .await?
                    .with_grad()?;
                let ones = Tensor::from_slice_on(&[1 as $ty; 6], &[6], device).await?;
                let first = backward(&rule.apply(&x).await?, Some(&seed), BackwardMode::Recorded)
                    .await?
                    .get(&x)?
                    .unwrap()
                    .clone();
                let next = vjp(&[(&first, &ones)], &[&x, &seed], ConstantOutputs::Allow).await?;
                let first = values::<$ty>(&first).await?;
                let dx = values::<$ty>(&next[0]).await?;
                let dg = values::<$ty>(&next[1]).await?;
                let h = {
                    let loss = rule.apply(&x).await?.mul(&seed).await?.sum(.., false).await?;
                    hvp_graph(&loss, &[&x], &[&v]).await?
                };
                let third = vjp(&[(&h[0], &ones)], &[&x, &v, &seed], ConstantOutputs::Allow).await?;
                let h = values::<$ty>(&h[0]).await?;
                let hx = values::<$ty>(&third[0]).await?;
                let hv = values::<$ty>(&third[1]).await?;
                let hg = values::<$ty>(&third[2]).await?;
                for i in 0..6 {
                    let [d1, d2, d3] = rule.derivatives(data[i] as f64);
                    let g = weights[i] as f64;
                    let v = direction[i] as f64;
                    for (a, b) in [
                        (first[i] as f64, g * d1),
                        (dx[i] as f64, g * d2),
                        (dg[i] as f64, d1),
                        (h[i] as f64, g * d2 * v),
                        (hx[i] as f64, g * d3 * v),
                        (hv[i] as f64, g * d2),
                        (hg[i] as f64, d2 * v),
                    ] {
                        close(a, b, $tolerance);
                    }
                }
                let empty = Tensor::from_slice_on::<$ty>(&[], &[0], device)
                    .await?
                    .with_grad()?;
                assert_eq!(
                    backward(&rule.apply(&empty).await?, None, BackwardMode::Recorded)
                        .await?
                        .get(&empty)?
                        .unwrap()
                        .numel(),
                    0
                );
                assert_eq!(
                    hvp(
                        &rule.apply(&empty).await?.sum(.., false).await?,
                        &[&empty],
                        &[&empty]
                    )
                    .await?[0]
                        .numel(),
                    0
                );
                println!(
                    "SMOOTH_RULE {} {rule:?}: analytic VJP/HVP/third, tracked seed/direction and empty",
                    stringify!($ty)
                );
            }
            composition::<$ty>(device, $tolerance).await?;
            device.synchronize().await?;
            println!(
                "SMOOTH_GRAPH {device:?}: {}; family from index {start}",
                stringify!($ty)
            );
            Ok(())
        }
    };
}
cases!(f32_cases, f32, 6e-5);
cases!(f64_cases, f64, 8e-12);

async fn composition<T: TensorElement>(device: &Device, tolerance: f64) -> Result<()> {
    let make = async |v: &[f64], shape: &[usize]| match T::DTYPE {
        DType::F32 => Tensor::from_slice_on(&v.iter().map(|x| *x as f32).collect::<Vec<_>>(), shape, device).await,
        DType::F64 => Tensor::from_slice_on(v, shape, device).await,
        _ => unreachable!(),
    };
    let data = [-1.25, -0.25, 0.5, 1.5];
    let x = make(&data, &[4]).await?.with_grad()?;
    let weight = make(&[1.5], &[]).await?.with_grad()?;
    let two = make(&[2.], &[]).await?;
    let third = make(&[1. / 3.], &[]).await?;
    let (first, h) = {
        let y = Rule::Erf
            .apply(&Rule::Elu(0.75).apply(&x).await?)
            .await?
            .add(&Rule::Powf(1.5).apply(&x.mul(&x).await?.add(&two).await?).await?)
            .await?
            .add(&Rule::Powi(5).apply(&x).await?.mul(&third).await?)
            .await?;
        let loss = y.mul(&weight).await?.sum(.., false).await?;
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
        let y = if x >= 0. { x } else { 0.75 * x.exp_m1() };
        let [h1, h2, h3] = Rule::Elu(0.75).derivatives(x);
        let [e1, e2, e3] = Rule::Erf.derivatives(y);
        let u = x * x + 2.;
        let root = u.sqrt();
        let d1 = e1 * h1 + 3. * x * root + (5. / 3.) * x.powi(4);
        let d2 = e2 * h1 * h1 + e1 * h2 + 3. * root + 3. * x * x / root + (20. / 3.) * x.powi(3);
        let d3 =
            e3 * h1 * h1 * h1 + 3. * e2 * h1 * h2 + e1 * h3 + 9. * x / root - 3. * x * x * x / (u * root) + 20. * x * x;
        close(first[i], 1.5 * d1, tolerance);
        close(h[i], 1.5 * x * d2, tolerance);
        close(hx[i], 1.5 * (d2 + x * d3), tolerance);
        expected_w += x * d2;
    }
    close(hw[0], expected_w, tolerance);
    Ok(())
}

macro_rules! edges {
    ($name:ident,$ty:ty,$tolerance:expr) => {
        async fn $name(device: &Device, elu_only: bool) -> Result<()> {
            let one = Tensor::from_slice_on(&[1 as $ty], &[], device).await?;
            // A positive ELU VJP is the seed itself, including subnormal encodings.
            let weights = [<$ty>::from_bits(1), -<$ty>::from_bits(1), -0., 0., 1., -2.];
            let x = Tensor::from_slice_on(&[0.75 as $ty; 6], &[6], device)
                .await?
                .with_grad()?;
            let seed = Tensor::from_slice_on(&weights, &[6], device).await?.with_grad()?;
            let ones = one.broadcast_as(&[6])?;
            for alpha in [-2., 0., 0.5, 1., 2., f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
                let first = backward(
                    &Rule::Elu(alpha).apply(&x).await?,
                    Some(&seed),
                    BackwardMode::Recorded,
                )
                .await?
                .get(&x)?
                .unwrap()
                .clone();
                for (actual, expected) in values::<$ty>(&first).await?.into_iter().zip(weights) {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
                let next = vjp_graph(&[(&first, &ones)], &[&x, &seed], ConstantOutputs::Allow).await?;
                assert!(values::<$ty>(&next[0]).await?.iter().all(|x| *x == 0.));
                assert_eq!(values::<$ty>(&next[1]).await?, [1.; 6]);
                let third = vjp(
                    &[(&next[0], &ones), (&next[1], &ones)],
                    &[&x, &seed],
                    ConstantOutputs::Allow,
                )
                .await?;
                for value in third {
                    assert!(values::<$ty>(&value).await?.iter().all(|x| *x == 0.));
                }
                println!(
                    "SMOOTH_ELU_COEFFICIENT {} {alpha}: exact seed and finite seed/primal continuation",
                    stringify!($ty)
                );
            }
            // A rounded saturated forward must not erase the density.
            if !elu_only && matches!(device, Device::Cpu) {
                let x = Tensor::from_slice_on(&[6 as $ty], &[], device)
                    .await?
                    .with_grad()?;
                let first = grad_graph(&x.apply(Erf).await?, &[&x]).await?.remove(0);
                let second = grad_graph(&first, &[&x]).await?.remove(0);
                let third = grad(&second, &[&x]).await?.remove(0);
                for (value, expected) in [&first, &second, &third]
                    .into_iter()
                    .zip(Rule::Erf.derivatives(6.))
                {
                    let actual = values::<$ty>(value).await?[0] as f64;
                    assert!(actual != 0. && actual.signum() == expected.signum());
                    assert!(
                        (actual - expected).abs() <= expected.abs() * $tolerance,
                        "Erf tail {actual} != {expected}"
                    );
                }
            }
            for rule in [Rule::Erf, Rule::Elu(-2.), Rule::Elu(0.), Rule::Elu(0.5)]
                .into_iter()
                .filter(|rule| !elu_only || matches!(rule, Rule::Elu(_)))
            {
                let data = [
                    <$ty>::NEG_INFINITY,
                    -<$ty>::MAX,
                    -40.5,
                    -0.75,
                    0.75,
                    40.5,
                    <$ty>::MAX,
                    <$ty>::INFINITY,
                ];
                let x = Tensor::from_slice_on(&data, &[8], device).await?.with_grad()?;
                let seed = Tensor::from_slice_on(&[0.75 as $ty], &[], device)
                    .await?
                    .with_grad()?;
                let first = backward(
                    &rule.apply(&x).await?,
                    Some(&seed.broadcast_as(&[8])?),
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
                for i in [0, 1, 6, 7] {
                    assert_eq!(dx[i], 0.);
                    assert_eq!(dxx[i], 0.);
                }
                for i in [3, 4] {
                    let [_, d2, d3] = rule.derivatives(data[i] as f64);
                    close(dx[i] as f64, 0.75 * d2, $tolerance);
                    close(dxx[i] as f64, 0.75 * d3, $tolerance);
                }
            }
            if elu_only {
                device.synchronize().await?;
                println!("SMOOTH_ELU_EDGES {device:?}: {}", stringify!($ty));
                return Ok(());
            }
            // Discard an invalid fractional-power lane before a further VJP.
            let x = Tensor::from_slice_on(&[-2 as $ty, 4.], &[2], device)
                .await?
                .with_grad()?;
            let seed = Tensor::from_slice_on(&[0.75 as $ty], &[], device)
                .await?
                .with_grad()?;
            let first = backward(
                &Rule::Powf(0.5).apply(&x).await?,
                Some(&seed.broadcast_as(&[2])?),
                BackwardMode::Recorded,
            )
            .await?
            .get(&x)?
            .unwrap()
            .clone();
            let mask = Tensor::from_slice_on(&[0u8, 1], &[2], device).await?;
            let zero = Tensor::from_slice_on(&[0 as $ty], &[], device).await?;
            let selected = mask.where_cond(&first, &zero).await?.sum(.., false).await?;
            let second = grad_graph(&selected, &[&x, &seed]).await?;
            let third = grad(&second[0].sum(.., false).await?, &[&x, &seed]).await?;
            for output in second.iter().chain(third.iter()) {
                assert!(values::<$ty>(output).await?.iter().all(|x| x.is_finite()));
            }
            let dx = values::<$ty>(&second[0]).await?;
            assert_eq!(dx[0], 0.);
            close(dx[1] as f64, -0.75 / 32., $tolerance);
            close(values::<$ty>(&second[1]).await?[0] as f64, 0.25, $tolerance);
            close(
                values::<$ty>(&third[0]).await?[1] as f64,
                0.75 * 3. / 256.,
                $tolerance,
            );
            // Structural constants terminate, including non-scalar signed-zero inputs.
            for rule in [Rule::Powf(2.), Rule::Powf(3.), Rule::Powi(2), Rule::Powi(3)] {
                let x = Tensor::from_slice_on(&[-0. as $ty, 0.], &[2], device)
                    .await?
                    .with_grad()?;
                let ones = one.broadcast_as(&[2])?;
                let mut derivative = rule.apply(&x).await?;
                for order in 1..=4 {
                    derivative = vjp_graph(&[(&derivative, &ones)], &[&x], ConstantOutputs::Allow)
                        .await?
                        .remove(0);
                    let expected = match (rule, order) {
                        (Rule::Powf(2.) | Rule::Powi(2), 2) => 2.,
                        (Rule::Powf(3.) | Rule::Powi(3), 3) => 6.,
                        _ => 0.,
                    };
                    for value in values::<$ty>(&derivative).await? {
                        assert_eq!(value, expected);
                    }
                }
            }
            for n in [16_777_217, 1 << 31, u32::MAX] {
                let x = Tensor::from_slice_on(&[-1 as $ty, 1.], &[2], device)
                    .await?
                    .with_grad()?;
                let ones = one.broadcast_as(&[2])?;
                let mut derivative = x.apply(UPowi(n)).await?;
                let mut coefficient = 1f64;
                for order in 1..=3 {
                    derivative = vjp_graph(&[(&derivative, &ones)], &[&x], ConstantOutputs::Allow)
                        .await?
                        .remove(0);
                    coefficient *= f64::from(n - order + 1);
                    let actual = values::<$ty>(&derivative).await?;
                    let sign = if (n - order) % 2 == 0 { 1. } else { -1. };
                    close(actual[0] as f64, sign * coefficient, $tolerance);
                    close(actual[1] as f64, coefficient, $tolerance);
                }
            }
            // The original exponent decides the domain and sign even when p - 1 rounds.
            for p in [<$ty>::EPSILON * 0.125, -4. / <$ty>::EPSILON, 4. / <$ty>::EPSILON] {
                let x = Tensor::from_slice_on(&[-2 as $ty, -1., -0., 0., 1.], &[5], device)
                    .await?
                    .with_grad()?;
                let y = x.apply(UPowf(p)).await?;
                let inf = <$ty>::INFINITY;
                let expected = if p.fract() != 0. {
                    // Negative nonzero bases are outside the domain; p - 1 rounds to -1.
                    [<$ty>::NAN, <$ty>::NAN, -inf, inf, p]
                } else if p < 0. {
                    [0., -p, inf, -inf, p]
                } else {
                    [-inf, -p, 0., 0., p]
                };
                for gradients in [
                    backward(&y, None, BackwardMode::Detached).await?,
                    backward(&y, None, BackwardMode::Recorded).await?,
                ] {
                    for (lane, (dx, want)) in values::<$ty>(gradients.get(&x)?.unwrap())
                        .await?
                        .into_iter()
                        .zip(expected)
                        .enumerate()
                    {
                        if want.is_nan() {
                            assert!(dx.is_nan(), "p={p} lane={lane}: {dx}");
                        } else {
                            assert_eq!(dx, want, "p={p} lane={lane}");
                        }
                    }
                }
            }
            let bits = Tensor::from_slice_on(
                &[
                    -0. as $ty,
                    0.,
                    <$ty>::NEG_INFINITY,
                    <$ty>::INFINITY,
                    -<$ty>::NAN,
                    <$ty>::NAN,
                ],
                &[6],
                device,
            )
            .await?;
            assert_eq!(
                values::<$ty>(&bits.apply(DerivativeSign).await?).await?,
                [-1., 1., -1., 1., -1., 1.]
            );
            device.synchronize().await?;
            println!("SMOOTH_EDGES {device:?}: {}", stringify!($ty));
            Ok(())
        }
    };
}
edges!(f32_edges, f32, 3e-4);
edges!(f64_edges, f64, 3e-11);

async fn domains(device: &Device) -> Result<()> {
    {
        for (primal, cotangent) in [(DType::F32, DType::F64), (DType::F64, DType::F32)] {
            let x = if primal == DType::F64 {
                Tensor::from_slice_on(&[1.5f64], &[], device).await?
            } else {
                Tensor::from_slice_on(&[1.5f32], &[], device).await?
            };
            let x = x.with_grad_dtype(cotangent)?;
            for rule in rules() {
                assert!(
                    async { backward(&rule.apply(&x).await?, None, BackwardMode::Recorded).await }
                        .await
                        .is_err()
                );
            }
        }
    }
    for dtype in [DType::F16, DType::BF16, DType::F8E4M3FN, DType::F8E5M2] {
        let x = match dtype {
            DType::F16 => Tensor::from_slice_on(&[clumsy_tensor::F16::from_f32(1.5)], &[], device).await?,
            DType::BF16 => Tensor::from_slice_on(&[clumsy_tensor::BF16::from_f32(1.5)], &[], device).await?,
            DType::F8E4M3FN => Tensor::from_slice_on(&[clumsy_tensor::F8E4M3FN::from_f32(1.5)], &[], device).await?,
            DType::F8E5M2 => Tensor::from_slice_on(&[clumsy_tensor::F8E5M2::from_f32(1.5)], &[], device).await?,
            _ => unreachable!(),
        }
        .with_grad()?;
        for rule in rules() {
            if matches!(dtype, DType::F8E4M3FN | DType::F8E5M2) && matches!(rule, Rule::Erf | Rule::Elu(_)) {
                continue;
            }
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
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_f32_family() -> Result<()> {
    f32_cases(&Device::Cpu, 0, false).await
}
#[clumsy_compute_macros::test]
async fn cpu_f64_family() -> Result<()> {
    f64_cases(&Device::Cpu, 0, false).await
}
#[clumsy_compute_macros::test]
async fn cpu_edges_and_domains() -> Result<()> {
    f32_edges(&Device::Cpu, false).await?;
    f64_edges(&Device::Cpu, false).await?;
    domains(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_elu_seed_identity_correction() -> Result<()> {
    f32_cases(&Device::Cpu, 1, true).await?;
    f64_cases(&Device::Cpu, 1, true).await?;
    f32_edges(&Device::Cpu, true).await?;
    f64_edges(&Device::Cpu, true).await
}
