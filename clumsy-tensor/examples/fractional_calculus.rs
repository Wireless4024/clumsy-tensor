//! Uniform-grid fractional calculus. Run with `cargo run --locked -p clumsy-tensor
//! --no-default-features --example fractional_calculus`.
use anyhow::ensure;
use clumsy_tensor::autograd::{
    ConstantOutputs,
    TaylorRows,
    direction_coefficients,
    taylor_with,
};
use clumsy_tensor::operation::{
    creation::ones_like,
    fractional::{
        caputo_from_taylor,
        caputo_l1,
        riemann_liouville,
    },
    shape::stack,
};
use clumsy_tensor::{
    Result,
    Tensor,
};
use std::f64::consts::PI;

// 6/Gamma(1.9) from Python math.gamma, independent of the L1 weights.
const CUBIC_21: f64 = 6.238_524_806_085_819;

fn unit_grid(n: usize) -> Result<Tensor> {
    Tensor::from_boxed_slice((0..=n).map(|i| i as f64 / n as f64).collect(), &[n + 1])
}

async fn integrals() -> Result<()> {
    let a = 2.5;
    let h = 0.25;
    let ones = Tensor::from_slice(&[1f64; 9], &[9])?;
    // A derivative of order q < 0 is a single integral of order -q.
    // The last factor is 1/Gamma(3.1), evaluated with Python math.gamma.
    for (q, factor) in [
        (-0.5, 2. / PI.sqrt()),
        (-1., 1.),
        (-2., 0.5),
        (-2.1, 0.455_037_664_983_453_55),
    ] {
        let y = riemann_liouville(&ones, 0, -q, h).await?;
        let values = y.as_slice::<f64>()?;
        for (i, &v) in values.iter().enumerate() {
            let t = a + i as f64 * h;
            ensure!((v - factor * (t - a).powf(-q)).abs() < 1e-13);
        }
        println!("D^{q} 1 from a={a}: at a = {}, at a+2 = {:.6}", values[0], values[8]);
    }

    // With left endpoints the continuous identity I^0.5 I^0.5 = I^1 holds
    // in the refinement limit, not as an exact equality of discrete operators.
    let mut previous = [f64::INFINITY; 3];
    println!("Ramp t-a at t=a+1: I^0.5 -> 4/(3 sqrt(pi)), both full integrals -> 0.5");
    for n in [8, 32, 128] {
        let h = 1. / n as f64;
        let ramp = unit_grid(n)?;
        let half = riemann_liouville(&ramp, 0, 0.5, h).await?;
        let twice = riemann_liouville(&half, 0, 0.5, h).await?.as_slice::<f64>()?[n];
        let once = riemann_liouville(&ramp, 0, 1., h).await?.as_slice::<f64>()?[n];
        let half = half.as_slice::<f64>()?[n];
        println!("  n={n:3}: half={half:.6}, two halves={twice:.6}, once={once:.6}");
        for (last, error) in previous
            .iter_mut()
            .zip([4. / (3. * PI.sqrt()) - half, 0.5 - once, once - twice])
        {
            ensure!(error > 0. && error < *last / 3. && error < h);
            *last = error;
        }
    }
    Ok(())
}

// Unit time direction, not a displacement by one grid interval. Every element
// is a separate expansion point, including the lower limit.
async fn polynomials(time: &Tensor, degree: usize) -> Result<TaylorRows> {
    let seeds = direction_coefficients(&ones_like(time).await?, degree).await?;
    let seeds = seeds.iter().collect::<Box<[_]>>();
    TaylorRows::new(
        taylor_with(&[time], &[&seeds], ConstantOutputs::Reject, async |q| {
            let square = q[0].sqr().await?;
            let cube = square.mul(&q[0]).await?;
            Ok(vec![square, cube])
        })
        .await?,
    )
}

async fn derivatives() -> Result<()> {
    let mut previous = [f64::INFINITY; 2];
    for n in [8, 32, 128] {
        let h = 1. / n as f64;
        let time = unit_grid(n)?;
        let rows = polynomials(&time, 2).await?;
        let d15 = caputo_from_taylor(&rows, 1, 0, 1.5, h).await?;
        let d21 = caputo_from_taylor(&rows, 1, 0, 2.1, h).await?;
        // D^alpha t³ = 6 t^(3-alpha) / Gamma(4-alpha). L1 sees 3t² at
        // order 1.5 and a straight line 6t at 2.1.
        for (last, i) in previous.iter_mut().zip([n / 2, n]) {
            let t = i as f64 * h;
            let error = (d15.as_slice::<f64>()?[i] - 8. * t.powf(1.5) / PI.sqrt()).abs();
            let linear_error = (d21.as_slice::<f64>()?[i] - CUBIC_21 * t.powf(0.9)).abs();
            ensure!(error < *last / 4. && error < 2. * h.powf(1.5));
            ensure!(linear_error < 1e-12);
            println!("t³ at t={t}, n={n:3}: |error| at 1.5 = {error:.3e}, at 2.1 = {linear_error:.3e}");
            *last = error;
        }
    }
    Ok(())
}

async fn shared_orders() -> Result<()> {
    let n = 64;
    let time = unit_grid(n)?;
    let h = 1. / n as f64;
    let rows = polynomials(&time, 4).await?;
    let ordinary = caputo_from_taylor(&rows, 0, 0, 2., h).await?;
    let fractional = caputo_from_taylor(&rows, 0, 0, 2.1, h).await?;
    ensure!(ordinary.as_slice::<f64>()?.iter().all(|&x| x == 2.));
    ensure!(fractional.as_slice::<f64>()?.iter().all(|&x| x == 0.));
    println!("t²: ordinary second derivative = 2, Caputo order 2.1 = 0");

    // Differentiate once through degree four. Stacking the derivative
    // histories shares the same 0.1 weights, not the individual weighted sums.
    let mut histories = Vec::with_capacity(5);
    for m in 0..=4 {
        histories.push(rows.derivative(m, 1).await?);
    }
    let rates = caputo_l1(&stack(&histories, 0).await?, 1, 0.1, h).await?;
    for (m, history) in rates.as_slice::<f64>()?.chunks_exact(n + 1).enumerate() {
        println!("D^{m}.1 t³ at t=1: {:.6}", history[n]);
        // At m=3 the input to L1 is constant; at m=4 it is zero.
        match m {
            2 => ensure!((history[n] - CUBIC_21).abs() < 1e-12),
            3 | 4 => ensure!(history.iter().all(|&x| x == 0.)),
            _ => (),
        }
    }
    Ok(())
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    integrals().await?;
    derivatives().await?;
    shared_orders().await
}
