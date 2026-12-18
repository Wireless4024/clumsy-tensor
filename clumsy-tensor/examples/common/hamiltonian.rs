//! Shared Hamiltonian demonstration and acceptance cases; uses only public APIs.
use anyhow::ensure;
use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::autograd::{
    self,
    ConstantOutputs,
};
use clumsy_tensor::dynamics::{
    energy_gradient_graph,
    verlet_step,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
    TensorElement,
    no_grad,
};
use serde_json::{
    Value,
    json,
};
use std::fmt::{
    Debug,
    Display,
};

pub(super) trait Number: TensorElement + PartialEq + Debug + Display {
    fn decimal(coefficient: i32, scale: i32) -> Self;
    fn diagnostic(self) -> Result<f64>;
}
impl Number for f32 {
    fn decimal(c: i32, s: i32) -> Self {
        c as f32 * 10f32.powi(-s)
    }
    fn diagnostic(self) -> Result<f64> {
        Ok(f64::from(self))
    }
}
impl Number for f64 {
    fn decimal(c: i32, s: i32) -> Self {
        f64::from(c) * 10f64.powi(-s)
    }
    fn diagnostic(self) -> Result<f64> {
        Ok(self)
    }
}
impl<const N: usize> Number for BigDecimal<N>
where
    BigDecimal<N>: TensorElement,
{
    fn decimal(c: i32, s: i32) -> Self {
        Self::from_parts(BigInteger::from(c), s)
    }
    fn diagnostic(self) -> Result<f64> {
        Ok(self.to_string().parse()?)
    }
}
pub(super) async fn tensor<T: Number>(device: &Device, data: &[(i32, i32)], shape: &[usize]) -> Result<Tensor> {
    Tensor::from_slice_on(
        &data.iter().map(|&(c, s)| T::decimal(c, s)).collect::<Vec<_>>(),
        shape,
        device,
    )
    .await
}
pub(super) async fn scalar<T: Number>(device: &Device, c: i32, s: i32) -> Result<Tensor> {
    tensor::<T>(device, &[(c, s)], &[]).await
}
pub(super) async fn read<T: Number>(value: &Tensor, device: &Device) -> Result<Vec<T>> {
    ensure!(
        value.dtype() == T::DTYPE && value.device().same_device(&device.as_ref()),
        "result changed dtype or owner"
    );
    Ok(value
        .detach()
        .contiguous()
        .await?
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<T>()?
        .to_vec())
}
pub(super) async fn numbers<T: Number>(value: &Tensor, device: &Device) -> Result<Vec<f64>> {
    let values = read::<T>(value, device)
        .await?
        .into_iter()
        .map(Number::diagnostic)
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "nonfinite Hamiltonian diagnostic"
    );
    Ok(values)
}
pub(super) async fn number<T: Number>(value: &Tensor, device: &Device) -> Result<f64> {
    ensure!(value.layout().rank() == 0, "expected scalar");
    Ok(numbers::<T>(value, device).await?[0])
}
async fn exact<T: Number>(value: &Tensor, device: &Device, c: i32, s: i32) -> Result<()> {
    ensure!(
        read::<T>(value, device).await? == [T::decimal(c, s)],
        "exact Hamiltonian history value differs from {c}e-{s}"
    );
    Ok(())
}
fn close(actual: f64, expected: f64, tolerance: f64) -> Result<()> {
    ensure!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= tolerance * expected.abs().max(1.),
        "Hamiltonian mismatch: {actual} != {expected}; tolerance {tolerance}"
    );
    Ok(())
}
pub(super) async fn scaled(value: &Tensor, factor: f64) -> Result<Tensor> {
    value.mul(&creation::full_like(value, factor).await?).await
}
async fn quadratic_gradient(input: &Tensor, weight: &Tensor, energies: bool) -> Result<Tensor> {
    if energies {
        energy_gradient_graph(input, ConstantOutputs::Reject, async |x: &Tensor| {
            scaled(&x.sqr().await?.mul(weight).await?.sum(.., false).await?, 0.5).await
        })
        .await
    } else {
        input.mul(weight).await
    }
}
async fn quadratic_step(
    q: &Tensor,
    p: &Tensor,
    h: &Tensor,
    theta: &Tensor,
    energies: bool,
) -> Result<(Tensor, Tensor)> {
    verlet_step(
        q,
        p,
        h,
        async |p: &Tensor| {
            if energies {
                energy_gradient_graph(p, ConstantOutputs::Reject, async |x: &Tensor| {
                    scaled(&x.sqr().await?.sum(.., false).await?, 0.5).await
                })
                .await
            } else {
                Ok(p.clone())
            }
        },
        async |q: &Tensor| quadratic_gradient(q, theta, energies).await,
    )
    .await
}
async fn exact_history<T: Number>(device: &Device) -> Result<Value> {
    for energies in [false, true] {
        let root = scalar::<T>(device, 1, 0).await?.with_grad()?;
        let p = scalar::<T>(device, 5, 1).await?.with_grad()?;
        let parameter = scalar::<T>(device, 1, 0).await?.with_grad()?;
        let clock = scalar::<T>(device, 25, 2).await?.with_grad()?;
        let q = root.sqr().await?;
        let theta = parameter.add(&parameter).await?;
        let h = clock.add(&clock).await?;
        let (next_q, next_p) = quadratic_step(&q, &p, &h, &theta, energies).await?;
        exact::<T>(&next_q, device, 1, 0).await?;
        exact::<T>(&next_p, device, -5, 1).await?;
        let loss = next_q.add(&next_p.add(&next_p).await?).await?;
        exact::<T>(&loss, device, 0, 0).await?;
        drop(next_q);
        drop(next_p);
        drop(q);
        drop(theta);
        drop(h);
        let gradients = autograd::grad_graph(&loss, &[&root, &p, &parameter, &clock]).await?;
        for (gradient, expected) in gradients.iter().zip([-2, 2, -2, -8]) {
            exact::<T>(gradient, device, expected, 0).await?;
        }
        let later = autograd::grad(&gradients[0], &[&root]).await?;
        exact::<T>(&later[0], device, -2, 0).await?;
        exact::<T>(&root, device, 1, 0).await?;
        exact::<T>(&p, device, 5, 1).await?;
        exact::<T>(&parameter, device, 1, 0).await?;
        exact::<T>(&clock, device, 25, 2).await?;
    }
    Ok(json!({"inputs":"q=w^2, theta=2*a, h=2*b; w=1, p=0.5, a=1, b=0.25",
        "loss":"q_next + 2*p_next","state":["1","-0.5"],"gradients_w_p_a_b":["-2","2","-2","-8"],
        "second_w":"-2","callbacks":["analytic","retained scalar energies"],"comparison":"exact in the original dtype"}))
}
async fn oscillator<T: Number>(device: &Device) -> Result<Value> {
    let f32 = T::DTYPE == DType::F32;
    let tolerance = if f32 { 2e-6 } else { 2e-12 };
    let theta = scalar::<T>(device, 1, 0).await?;
    let h = scalar::<T>(device, 1, 1).await?;
    let q = scalar::<T>(device, 1, 0).await?;
    let p = scalar::<T>(device, 25, 2).await?;
    let (q1, p1) = quadratic_step(&q, &p, &h, &theta, false).await?;
    let a = 1. - 0.1 * 0.1 / 2.;
    close(number::<T>(&q1, device).await?, a + 0.1 * 0.25, tolerance)?;
    close(
        number::<T>(&p1, device).await?,
        -0.1 * (1. - 0.1 * 0.1 / 4.) + a * 0.25,
        tolerance,
    )?;
    let mut errors = Vec::new();
    for (steps, c, s) in [(10, 1, 1), (20, 5, 2)] {
        let h = scalar::<T>(device, c, s).await?;
        let mut q = scalar::<T>(device, 1, 0).await?;
        let mut p = scalar::<T>(device, 0, 0).await?;
        for _ in 0..steps {
            (q, p) = quadratic_step(&q, &p, &h, &theta, false).await?;
        }
        let q = number::<T>(&q, device).await?;
        let p = number::<T>(&p, device).await?;
        errors.push((q - 1f64.cos()).hypot(p + 1f64.sin()));
    }
    let ratio = errors[0] / errors[1];
    ensure!((3.5..=4.5).contains(&ratio), "oscillator refinement ratio {ratio}");
    let forward = scalar::<T>(device, 5, 2).await?;
    let backward = scalar::<T>(device, -5, 2).await?;
    let mut q = scalar::<T>(device, 1, 0).await?;
    let mut p = scalar::<T>(device, 25, 2).await?;
    for step in [&forward, &backward] {
        for _ in 0..32 {
            (q, p) = quadratic_step(&q, &p, step, &theta, false).await?;
        }
    }
    let reversal = (number::<T>(&q, device).await? - 1.)
        .abs()
        .max((number::<T>(&p, device).await? - 0.25).abs());
    ensure!(
        reversal <= if f32 { 5e-5 } else { 1e-10 },
        "oscillator reversal error {reversal}"
    );
    let mut q = scalar::<T>(device, 1, 0).await?;
    let mut p = scalar::<T>(device, 0, 0).await?;
    let mut maximum = 0f64;
    let mut trace = vec![json!({"step":0,"q":1.,"p":0.,"energy":0.5})];
    for step in 1..=1000 {
        (q, p) = quadratic_step(&q, &p, &h, &theta, false).await?;
        let qv = number::<T>(&q, device).await?;
        let pv = number::<T>(&p, device).await?;
        ensure!(qv.is_finite() && pv.is_finite(), "nonfinite oscillator trajectory");
        let energy = 0.5 * (qv * qv + pv * pv);
        maximum = maximum.max((energy - 0.5).abs() / 0.5);
        if step % 100 == 0 {
            trace.push(json!({"step":step,"q":qv,"p":pv,"energy":energy}));
        }
    }
    let envelope = 0.0025;
    let rounding = if f32 { 0.0003 } else { 1e-10 };
    ensure!(
        maximum <= envelope + rounding,
        "oscillator energy error {maximum} exceeds {}",
        envelope + rounding
    );
    Ok(
        json!({"one_step":"passed","convergence_errors":errors,"refinement_ratio":ratio,
        "reversal_max_error":reversal,"energy_steps":1000,"step_size":0.1,"maximum_relative_energy_error":maximum,
        "exact_arithmetic_energy_envelope":envelope,"rounding_allowance":rounding,"trajectory_samples":trace}),
    )
}
async fn coupled_energy(x: &Tensor, sum_weight: f64) -> Result<Tensor> {
    scaled(&x.sqr().await?.sum(.., false).await?, 0.5)
        .await?
        .add(&scaled(&x.sum(.., false).await?.sqr().await?, sum_weight).await?)
        .await
}
fn canonical_defect(matrix: &[[f64; 4]; 4]) -> Result<f64> {
    let mut defect = 0f64;
    for i in 0..4 {
        for j in 0..4 {
            let value = (0..2)
                .map(|k| matrix[k][i] * matrix[k + 2][j] - matrix[k + 2][i] * matrix[k][j])
                .sum::<f64>();
            ensure!(value.is_finite(), "nonfinite symplectic product");
            let expected = if i < 2 && j == i + 2 {
                1.
            } else if i >= 2 && j + 2 == i {
                -1.
            } else {
                0.
            };
            defect = defect.max((value - expected).abs());
        }
    }
    Ok(defect)
}
async fn symplectic_jacobian<T: Number>(device: &Device) -> Result<Value> {
    let q = tensor::<T>(device, &[(3, 1), (-4, 1)], &[2]).await?.with_grad()?;
    let p = tensor::<T>(device, &[(2, 1), (1, 1)], &[2]).await?.with_grad()?;
    let h = scalar::<T>(device, 125, 3).await?;
    let (q1, p1) = verlet_step(
        &q,
        &p,
        &h,
        async |p: &Tensor| {
            energy_gradient_graph(p, ConstantOutputs::Reject, async |x: &Tensor| {
                coupled_energy(x, 0.25).await
            })
            .await
        },
        async |q: &Tensor| {
            energy_gradient_graph(q, ConstantOutputs::Reject, async |x: &Tensor| {
                coupled_energy(x, 0.5).await
            })
            .await
        },
    )
    .await?;
    let blocks = autograd::jacfwd(&[&q1, &p1], &[&q, &p], ConstantOutputs::Reject).await?;
    let mut matrix = [[0f64; 4]; 4];
    for (out, row) in blocks.iter().enumerate() {
        for (input, block) in row.iter().enumerate() {
            let values = numbers::<T>(block, device).await?;
            for i in 0..2 {
                for j in 0..2 {
                    matrix[2 * out + i][2 * input + j] = values[2 * i + j];
                }
            }
        }
    }
    let defect = canonical_defect(&matrix)?;
    let tolerance = if T::DTYPE == DType::F32 { 2e-5 } else { 1e-11 };
    ensure!(defect <= tolerance, "coupled symplectic Jacobian defect {defect}");
    // Independent host stage calculation, with both nontrivial kinetic coupling
    // and potential coupling. Symplecticity alone would also admit a wrong map.
    let q0 = [0.3, -0.4];
    let p0 = [0.2, 0.1];
    let dt = 0.125;
    let mut mid = [0.; 2];
    for i in 0..2 {
        mid[i] = p0[i] - dt / 2. * (q0[i] + q0.iter().sum::<f64>());
    }
    let mut expected_q = [0.; 2];
    for i in 0..2 {
        expected_q[i] = q0[i] + dt * (mid[i] + 0.5 * mid.iter().sum::<f64>());
    }
    let mut expected_p = [0.; 2];
    for i in 0..2 {
        expected_p[i] = mid[i] - dt / 2. * (expected_q[i] + expected_q.iter().sum::<f64>());
    }
    for (actual, expected) in numbers::<T>(&q1, device)
        .await?
        .into_iter()
        .zip(expected_q)
        .chain(numbers::<T>(&p1, device).await?.into_iter().zip(expected_p))
    {
        close(actual, expected, tolerance)?;
    }
    Ok(json!({"degrees_of_freedom":2,"jacobian":matrix,"maximum_symplectic_defect":defect,"tolerance":tolerance}))
}
async fn pendulum_step(q: &Tensor, p: &Tensor, h: &Tensor, theta: &Tensor, energies: bool) -> Result<(Tensor, Tensor)> {
    verlet_step(
        q,
        p,
        h,
        async |p: &Tensor| {
            if energies {
                energy_gradient_graph(p, ConstantOutputs::Reject, async |x: &Tensor| {
                    scaled(&x.sqr().await?.sum(.., false).await?, 0.5).await
                })
                .await
            } else {
                Ok(p.clone())
            }
        },
        async |q: &Tensor| {
            if energies {
                energy_gradient_graph(q, ConstantOutputs::Reject, async |x: &Tensor| {
                    creation::ones_like(x)
                        .await?
                        .sub(&x.cos().await?)
                        .await?
                        .mul(theta)
                        .await?
                        .sum(.., false)
                        .await
                })
                .await
            } else {
                q.sin().await?.mul(theta).await
            }
        },
    )
    .await
}
async fn pendulum_loss(q: &Tensor, p: &Tensor, theta: &Tensor, h: &Tensor, energies: bool) -> Result<Tensor> {
    let (mut q, mut p) = (q.clone(), p.clone());
    for _ in 0..8 {
        (q, p) = pendulum_step(&q, &p, h, theta, energies).await?;
    }
    // A terminal position/momentum observation keeps parameter sensitivity
    // visible; an almost-conserved energy can mask it through cancellation.
    q.add(&p.add(&p).await?).await?.sum(.., false).await
}
async fn pendulum<T: Number>(device: &Device) -> Result<Value> {
    let h = scalar::<T>(device, 5, 2).await?;
    let initial = vec![
        scalar::<T>(device, 7, 1).await?,
        scalar::<T>(device, 2, 1).await?,
        scalar::<T>(device, 13, 1).await?,
    ];
    let mut reports = Vec::new();
    let mut gradients = Vec::new();
    for energies in [false, true] {
        let roots = initial.iter().map(Tensor::with_grad).collect::<Result<Vec<_>>>()?;
        let loss = pendulum_loss(&roots[0], &roots[1], &roots[2], &h, energies).await?;
        let derivative = autograd::grad(&loss, &roots.iter().collect::<Vec<_>>()).await?;
        let mut values = Vec::new();
        for value in derivative {
            values.push(number::<T>(&value, device).await?);
        }
        ensure!(
            values.iter().all(|v| v.is_finite() && v.abs() > 1e-5),
            "vacuous pendulum sensitivity"
        );
        reports.push(
            json!({"energy_callbacks":energies,"loss":number::<T>(&loss,device).await?,"gradients_q0_p0_theta":values}),
        );
        gradients.push(values);
    }
    let f32 = T::DTYPE == DType::F32;
    let equality = if f32 { 2e-5 } else { 1e-11 };
    for (&a, &b) in gradients[0].iter().zip(&gradients[1]) {
        close(a, b, equality)?;
    }
    let epsilons = if f32 { [(1, 2), (5, 3)] } else { [(1, 4), (1, 5)] };
    let tolerance = if f32 { 1e-3 } else { 3e-6 };
    let mut differences = Vec::new();
    for (c, s) in epsilons {
        let epsilon = scalar::<T>(device, c, s).await?;
        let e = number::<T>(&epsilon, device).await?;
        for coordinate in 0..3 {
            let mut plus = initial.clone();
            let mut minus = initial.clone();
            plus[coordinate] = plus[coordinate].add(&epsilon).await?;
            minus[coordinate] = minus[coordinate].sub(&epsilon).await?;
            let a = no_grad(pendulum_loss(&plus[0], &plus[1], &plus[2], &h, false)).await?;
            let b = no_grad(pendulum_loss(&minus[0], &minus[1], &minus[2], &h, false)).await?;
            let finite_difference = (number::<T>(&a, device).await? - number::<T>(&b, device).await?) / (2. * e);
            close(gradients[0][coordinate], finite_difference, tolerance)?;
            differences.push(
                json!({"coordinate":coordinate,"epsilon":e,"finite_difference":finite_difference,
                "absolute_error":(gradients[0][coordinate]-finite_difference).abs()}),
            );
        }
    }
    Ok(
        json!({"steps":8,"step_size":0.05,"initial_q_p_theta":[0.7,0.2,1.3],"loss":"q_final + 2*p_final",
        "paths":reports,"finite_differences":differences,"finite_difference_tolerance":tolerance}),
    )
}
async fn verify<T: Number>(device: &Device) -> Result<Value> {
    let history = exact_history::<T>(device).await?;
    let mut result = json!({"status":"verified","device":device.to_string(),"dtype":format!("{:?}",T::DTYPE),
        "exact_history":history,"configuration":{"method":"kick-drift-kick Verlet","timestep":"fixed and state-independent"}});
    if matches!(T::DTYPE, DType::F32 | DType::F64) {
        result["oscillator"] = no_grad(oscillator::<T>(device)).await?;
        result["coupled_system"] = symplectic_jacobian::<T>(device).await?;
        result["pendulum"] = pendulum::<T>(device).await?;
        result["scope"] = json!(
            "exact retained histories, oscillator integration, coupled symplectic Jacobian and pendulum sensitivities"
        );
    } else {
        result["scope"] = json!(
            "exact polynomial step and retained histories; long integration and transcendental diagnostics use floating dtypes"
        );
    }
    Ok(result)
}
pub async fn run(device: &Device, dtype: DType) -> Result<Value> {
    match dtype {
        DType::F32 => verify::<f32>(device).await,
        DType::F64 => verify::<f64>(device).await,
        DType::DECIMAL128 => verify::<BigDecimal<3>>(device).await,
        DType::DECIMAL512 => verify::<BigDecimal<15>>(device).await,
        _ => anyhow::bail!("Hamiltonian example requires F32/F64/DECIMAL128/DECIMAL512"),
    }
}

#[cfg(test)]
#[clumsy_tensor::test]
async fn diagnostics_reject_nonfinite_values_and_products() -> Result<()> {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let tensor = Tensor::from_slice(&[value], &[])?;
        assert!(numbers::<f64>(&tensor, &Device::Cpu).await.is_err());
    }
    let mut matrix = [[0.; 4]; 4];
    matrix[0][0] = f64::MAX;
    matrix[2][1] = 2.;
    assert!(
        canonical_defect(&matrix).is_err(),
        "finite entries overflowed the symplectic product"
    );
    Ok(())
}
