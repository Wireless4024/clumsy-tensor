//! CPU F64: Newtonian gravity and a two-state wavefunction, one Verlet step.
use anyhow::ensure;
use clumsy_tensor::{
    Complex,
    Device,
    Result,
    Tensor,
    dynamics::verlet_step,
    no_grad,
    operation::{
        creation,
        shape,
    },
};
use std::f64::consts::TAU;

// G = 1, all masses = 1. Verlet subtracts the potential gradient, so the
// displacement is q_i - q_j. Only one step's [body, neighbour, xy] pairs live.
async fn gravity(q: &Tensor, diagonal: &Tensor) -> Result<Tensor> {
    let delta = q.unsqueeze(1)?.sub(&q.unsqueeze(0)?).await?;
    let distance2 = delta.sqr().await?.sum(2, true).await?;
    // Self-displacements are zero. Give only those denominators a finite
    // value, without softening the interaction between distinct bodies.
    let r2 = distance2.add(diagonal).await?;
    let r3 = r2.mul(&r2.sqrt().await?).await?;
    delta.div(&r3).await?.sum(1, false).await
}

async fn orbit(n: usize, steps: usize) -> Result<f64> {
    // A diameter or equilateral triangle with unit pair separation.
    // The forces sum to -n*q_i, so the exact motion is uniform rotation.
    let radius = match n {
        2 => 0.5,
        3 => 1. / 3f64.sqrt(),
        _ => unreachable!("the reference orbits have two or three bodies"),
    };
    let omega = (n as f64).sqrt();
    let dt = TAU / (omega * steps as f64);
    let h = Tensor::from_slice(&[dt], &[])?;
    let mut positions = Vec::with_capacity(2 * n);
    let mut momenta = Vec::with_capacity(2 * n);
    for j in 0..n {
        let (s, c) = (TAU * j as f64 / n as f64).sin_cos();
        positions.extend([radius * c, radius * s]);
        momenta.extend([-omega * radius * s, omega * radius * c]);
    }
    let mut q = Tensor::from_vec(positions, &[n, 2])?;
    let mut p = Tensor::from_vec(momenta, &[n, 2])?;
    let diagonal = creation::eye::<f64>(n, &Device::Cpu).await?.unsqueeze(2)?;
    let energy0 = -(n as f64) * (n - 1) as f64 / 4.;
    let angular0 = n as f64 * omega * radius * radius;
    let mut max_position = 0f64;
    let mut max_energy = 0f64;
    let mut max_angular = 0f64;
    let mut closure = 0f64;
    for step in 1..=steps {
        (q, p) = verlet_step(
            &q,
            &p,
            &h,
            async |p| Ok(p.clone()),
            async |q| gravity(q, &diagonal).await,
        )
        .await?;
        // Independent scalar diagnostics, visiting each potential pair once.
        let q = q.as_slice::<f64>()?;
        let p = p.as_slice::<f64>()?;
        let mut energy = 0.;
        let mut angular = 0.;
        for j in 0..n {
            let (x, y) = (q[2 * j], q[2 * j + 1]);
            let (px, py) = (p[2 * j], p[2 * j + 1]);
            energy += 0.5 * (px * px + py * py);
            angular += x * py - y * px;
            for k in 0..j {
                energy -= 1. / (x - q[2 * k]).hypot(y - q[2 * k + 1]);
            }
            let angle = TAU * (j as f64 / n as f64 + step as f64 / steps as f64);
            let (s, c) = angle.sin_cos();
            let error = (x - radius * c).hypot(y - radius * s);
            max_position = max_position.max(error);
            if step == steps {
                closure = closure.max(error);
            }
        }
        ensure!(
            energy.is_finite() && angular.is_finite(),
            "nonfinite orbit at step {step}"
        );
        max_energy = max_energy.max(((energy - energy0) / energy0).abs());
        max_angular = max_angular.max(((angular - angular0) / angular0).abs());
    }
    println!(
        "{n}-body steps={steps} dt={dt:.6} max_position_error={max_position:.3e} closure={closure:.3e} max_relative_energy_drift={max_energy:.3e} max_relative_angular_drift={max_angular:.3e}"
    );
    ensure!(
        max_position < 0.01 && max_energy < 1e-5 && max_angular < 1e-10,
        "{n}-body orbit failed"
    );
    Ok(max_position)
}

async fn quantum(steps: usize) -> Result<f64> {
    // With ℏ = 1 and real symmetric H, i ψ' = H ψ splits exactly into
    // q' = H p and p' = -H q for ψ = q + i p. Both gradients are H x.
    let g = 1.25f64;
    let hamiltonian = Tensor::from_slice(&[0., g, g, 0.], &[2, 2])?;
    let apply_h = async |x: &Tensor| hamiltonian.matmul(x, None).await;
    let dt = TAU / (g * steps as f64);
    let h = Tensor::from_slice(&[dt], &[])?;
    let initial = Tensor::from_slice(&[Complex::new(1f64, 0.), Complex::new(0., 0.)], &[2, 1])?;
    let (mut q, mut p) = (initial.real()?, initial.imag()?);
    let mut max_error = 0f64;
    let mut max_drift = 0f64;
    for step in 1..=steps {
        (q, p) = verlet_step(&q, &p, &h, &apply_h, &apply_h).await?;
        // Do not renormalize: the finite step is not exactly unitary.
        let psi = shape::stack(&[&q, &p], 2).await?.view_as_complex()?;
        let probabilities = psi.abs_squared().await?;
        let values = probabilities.as_slice::<f64>()?;
        let total = values[0] + values[1];
        ensure!(total.is_finite(), "nonfinite probability at step {step}");
        let angle = g * dt * step as f64;
        max_drift = max_drift.max((total - 1.).abs());
        max_error = max_error.max((values[1] - angle.sin().powi(2)).abs());
        // Probabilities alone cannot distinguish forward from backward time.
        let amplitudes = psi.as_slice::<Complex<f64>>()?;
        ensure!((amplitudes[0] - Complex::new(angle.cos(), 0.)).abs() < 0.001);
        ensure!((amplitudes[1] - Complex::new(0., -angle.sin())).abs() < 0.001);
    }
    println!(
        "two-state steps={steps} dt={dt:.6} max_transition_error={max_error:.3e} max_probability_drift={max_drift:.3e}"
    );
    ensure!(max_drift < 0.001 && max_error < 0.001, "two-state evolution failed");
    Ok(max_error)
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    no_grad(async {
        for n in [2, 3] {
            let coarse = orbit(n, 128).await?;
            let fine = orbit(n, 256).await?;
            ensure!(fine < coarse / 3., "{n}-body position error did not converge");
        }
        let coarse = quantum(128).await?;
        let fine = quantum(256).await?;
        ensure!(fine < coarse / 3., "transition error did not converge");
        Ok(())
    })
    .await
}
