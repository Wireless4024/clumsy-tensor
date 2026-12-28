//! Five small, synthetic examples of memory in physical systems. All times are in seconds.
use anyhow::ensure;
use clumsy_compute::math::gamma_f64;
use clumsy_tensor::operation::fractional::caputo_l1;
use clumsy_tensor::{
    Result,
    Tensor,
};
use std::array;
use std::f64::consts::PI;

const TRUE_ORDER: f64 = 0.8;
type Trace = [f64; 9];

// LED temperature rise above ambient: warm at 4 K/s for three seconds, hold,
// then cool at 1 K/s from t=6. Generate power analytically, not with L1:
// D^alpha (t-b)_+ = (t-b)_+^(1-alpha) / Gamma(2-alpha).
fn led(start: f64) -> (Trace, Trace) {
    let path = |power: f64| -> Trace {
        array::from_fn(|i| {
            let ramp = |b: f64| (i as f64 - b).max(0.0).powf(power);
            4.0 * (ramp(start) - ramp(start + 3.0)) - ramp(6.0)
        })
    };
    let rise = path(1.0);
    let memory = path(1.0 - TRUE_ORDER);
    let scale = 2.0 / gamma_f64(2.0 - TRUE_ORDER);
    let watts = array::from_fn(|i| rise[i] + scale * memory[i]);
    (rise, watts)
}

// P = G * rise + C * D^alpha rise, G = 1 W/K, C = 2 W s^alpha/K.
// Compare with the same one-second calibration and an ordinary backward difference.
fn first_order(rise: &Trace) -> Trace {
    array::from_fn(|i| rise[i] + 2.0 * (rise[i] - rise[i.saturating_sub(1)]))
}

async fn fractional_power(rise: &Tensor, alpha: f64) -> Result<Trace> {
    let rate = caputo_l1(rise, 0, alpha, 1.0).await?;
    let rate = rate.as_slice::<f64>()?;
    let rise = rise.as_slice::<f64>()?;
    Ok(array::from_fn(|i| rise[i] + 2.0 * rate[i]))
}

fn rmse(predicted: &Trace, observed: &Trace) -> f64 {
    let squared: f64 = (1..observed.len()).map(|i| (predicted[i] - observed[i]).powi(2)).sum();
    (squared / (observed.len() - 1) as f64).sqrt()
}

async fn thermal_memory_and_fit() -> Result<()> {
    let (early, watts) = led(0.0);
    let (late, held_out) = led(3.0);
    let early_rc = first_order(&early);
    let late_rc = first_order(&late);
    println!("LED rise (K), sampled every second: early={early:?}, late={late:?}");
    println!("Both end at +10 K and -1 K/s. Only the model with memory should distinguish them.");
    println!("First-order final power: {:.3} vs {:.3} W", early_rc[8], late_rc[8]);
    ensure!(early_rc[8] == late_rc[8]);

    // Only the early warm-up enters the fit. The order is a fixed scalar in each evaluation.
    let train = Tensor::from_slice(&early, &[early.len()])?;
    let mut best = f64::INFINITY;
    let mut fitted = 0.0;
    let mut early_final = 0.0;
    for tick in 1..20 {
        let alpha = tick as f64 / 20.0;
        let prediction = fractional_power(&train, alpha).await?;
        let error = rmse(&prediction, &watts);
        if error < best {
            best = error;
            fitted = alpha;
            early_final = prediction[8];
        }
    }
    let test = Tensor::from_slice(&late, &[late.len()])?;
    let prediction = fractional_power(&test, fitted).await?;
    let error = (fitted - TRUE_ORDER).abs();
    let fractional = rmse(&prediction, &held_out);
    let baseline = rmse(&late_rc, &held_out);
    println!("Fractional final power: {early_final:.3} vs {:.3} W", prediction[8]);
    println!("Fit early power {watts:.3?} W: true alpha={TRUE_ORDER}, fitted={fitted}, absolute error={error:.3}");
    println!("Held-out late warm-up, power RMSE: fractional={fractional:.3e} W, first-order={baseline:.3} W");
    ensure!(early_final < prediction[8] && error < 1e-12 && fractional < 1e-12 && fractional < baseline);
    Ok(())
}

async fn heat_flux() -> Result<()> {
    // A uniformly initialized semi-infinite solid with effusivity e = sqrt(k rho c).
    // Incoming flux is e D^(1/2) T. For T = 2 sqrt(t) the exact half derivative is sqrt(pi).
    let e = 1000.0;
    let exact = e * PI.sqrt();
    println!("Surface rise 2 sqrt(t) K, effusivity {e} W s^0.5/(m² K): expect {exact:.3} W/m² for all t > 0.");
    println!("The first step moves toward the singular slope at t=0. Compare fixed times for convergence:");
    let mut previous = [f64::INFINITY; 2];
    for n in [8, 32, 128] {
        let h = 1.0 / n as f64;
        let rise = Tensor::from_vec((0..=n).map(|i| 2.0 * (i as f64 * h).sqrt()).collect(), &[n + 1])?;
        let rate = caputo_l1(&rise, 0, 0.5, h).await?;
        let rate = rate.as_slice::<f64>()?;
        let flux = |i: usize| e * rate[i];
        println!(
            "h={h:.6}: q(h)={:.3}, q(0.25)={:.3}, q(1)={:.3} W/m²",
            flux(1),
            flux(n / 4),
            flux(n)
        );
        ensure!((flux(1) / exact - 4.0 / PI).abs() < 1e-12);
        for (last, i) in previous.iter_mut().zip([n / 4, n]) {
            let error = (flux(i) / exact - 1.0).abs();
            ensure!(error < *last);
            *last = error;
        }
    }
    ensure!(previous.into_iter().all(|error| error < 0.001));
    Ok(())
}

// L1 is exact for a linear ramp. Return the response at 1, 2 and 4 seconds.
async fn ramp_rate(slope: f64, alpha: f64) -> Result<[f64; 3]> {
    let ramp: [f64; 5] = array::from_fn(|i| slope * i as f64);
    let x = Tensor::from_slice(&ramp, &[ramp.len()])?;
    let rate = caputo_l1(&x, 0, alpha, 1.0).await?;
    let rate = rate.as_slice::<f64>()?;
    let scale = slope / gamma_f64(2.0 - alpha);
    for i in 1..ramp.len() {
        ensure!((rate[i] - scale * (i as f64).powf(1.0 - alpha)).abs() < 1e-12);
    }
    Ok([rate[1], rate[2], rate[4]])
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    thermal_memory_and_fit().await?;
    heat_flux().await?;

    // i = Q D^alpha V, Q = 1 A s^alpha/V; the ideal capacitor has C = 1 F.
    let current = ramp_rate(0.1, 0.8).await?;
    println!(
        "Battery voltage ramp 0.1 V/s at t=[1,2,4] s: ideal 0.1 A throughout; CPE grows as t^0.2: {current:.4?} A"
    );

    // sigma = K D^alpha strain, K = 100 kPa s^alpha. Spring and damper use the endpoint units.
    println!("Rubber strain 0.01 t at t=[1,2,4] s: spring [1,2,4] kPa, damper [1,1,1] kPa.");
    println!("Higher springpot order gives slower stress growth (t^(1-alpha)):");
    for alpha in [0.2, 0.5, 0.8] {
        let stress = ramp_rate(0.01, alpha).await?.map(|rate| 100.0 * rate);
        println!("alpha={alpha}: {stress:.3?} kPa");
    }
    Ok(())
}
