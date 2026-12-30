//! Search in the fitted Pauli model. Validate the frozen pulses in density coordinates.
use super::{
    C,
    FRAC_PI_2,
    ONE,
    Pulse,
    TOL,
    ZERO,
    contract,
    initial_density,
    inverse::Model,
    memory::{
        Bloch,
        Grid,
        check_density,
    },
    products,
    rotation,
    unitary,
};
use anyhow::ensure;
use clumsy_compute::math::gamma_f64;
use clumsy_tensor::{
    Result,
    Tensor,
};
use std::array;

const LIMIT: f64 = 2.5;
const SEARCH_STEPS: usize = 32;
const CHECK_STEPS: usize = 64;

// For dimension four, F_avg = (4 + Tr(U† E))/20 with U and E acting on
// operators. The identity contributes one; the other 15 terms are the row
// overlaps in the orthogonal Pauli basis.
fn gate_fidelity(grid: &Grid, target: &[Bloch], drive: [f64; 2]) -> f64 {
    let mut trace = 1.;
    for (i, ideal) in target.iter().enumerate() {
        let mut input = [0.; 15];
        input[i] = 1.;
        let path = grid.path(input, drive);
        let actual = path.last().unwrap();
        trace += actual.iter().zip(ideal).map(|(x, y)| x * y).sum::<f64>();
    }
    (4. + trace) / 20.
}

// Search the eight neighbors of the incumbent, halving the spacing each round.
// The bounds apply to commanded amplitudes, not the gain-scaled rates.
async fn optimize(fitted: Model, start: [f64; 2]) -> Result<([f64; 2], f64)> {
    let grid = Grid::new(fitted.alpha, SEARCH_STEPS).await?;
    let ideal = rotation(Pulse::XX, FRAC_PI_2)?
        .matmul(&rotation(Pulse::ZI, FRAC_PI_2)?, None)
        .await?;
    let rows = ideal.as_slice::<f64>()?;
    let score = |u: [f64; 2]| {
        let drive = array::from_fn(|j| fitted.gains[j] * u[j]);
        gate_fidelity(&grid, rows.as_chunks::<15>().0, drive)
    };
    let mut best = (start, score(start));
    let mut step = 0.25;
    for _ in 0..6 {
        let [x, y] = best.0;
        for dx in [-step, 0., step] {
            for dy in [-step, 0., step] {
                let u = [x + dx, y + dy];
                if (dx == 0. && dy == 0.) || !u.iter().all(|v| (0.0..=LIMIT).contains(v)) {
                    continue;
                }
                let value = score(u);
                if value > best.1 {
                    best = (u, value);
                }
            }
        }
        step *= 0.5;
    }
    Ok(best)
}

// Direct C128 commutator Lρ = -i(Pρ - ρP)/2 in the computational basis.
fn generator(pulse: Pulse, rho: &[C; 16]) -> [C; 16] {
    let z = [ONE, ONE, -ONE, -ONE];
    array::from_fn(|k| {
        let (i, j) = (k / 4, k % 4);
        let commutator = match pulse {
            Pulse::XX => rho[4 * (3 - i) + j] - rho[4 * i + (3 - j)],
            Pulse::ZI => (z[i] - z[j]) * rho[k],
        };
        C::new(0., -0.5) * commutator
    })
}

struct Reference {
    inputs: Tensor,
    target_dual: Tensor,
}

impl Reference {
    async fn new() -> Result<Self> {
        // Products of |0>, |1>, |+x>, |+y> projectors span operator space but
        // aren't orthogonal. Their local trace-duals are ρ₀−(X+Y)/2, ρ₁−(X+Y)/2,
        // X and Y. Tr(D_i ρ_j) = δ_ij, so Σ Tr((U D_i U†) E(ρ_i)) is the
        // superoperator trace, not a biased average of 16 state fidelities.
        let h = C::new(-0.5, 0.5);
        let i = C::new(0., 1.);
        let dual = products([
            [ONE, h, h.conj(), ZERO],
            [ZERO, h, h.conj(), ONE],
            [ZERO, ONE, ONE, ZERO],
            [ZERO, -i, i, ZERO],
        ])?;
        let u = contract(&unitary(Pulse::ZI, FRAC_PI_2)?, &unitary(Pulse::XX, FRAC_PI_2)?).await?;
        let adjoint = u.conj().await?.transpose(0, 1)?;
        Ok(Self {
            inputs: initial_density()?,
            target_dual: contract(&contract(&u, &dual).await?, &adjoint).await?,
        })
    }

    // Recompute L1 from scalar powers and past density differences, without
    // Grid, its unit-jump weights, or the real model's rotating planes.
    fn simulate(&self, model: Model, u: [f64; 2], steps: usize) -> Result<(f64, f64)> {
        let beta = 1. - model.alpha;
        let scale = gamma_f64(2. - model.alpha) / (steps as f64).powf(model.alpha);
        let weights: Box<[_]> = (1..2 * steps)
            .map(|j| ((j + 1) as f64).powf(beta) - (j as f64).powf(beta))
            .collect();
        let inputs = self.inputs.as_slice::<C>()?;
        let dual = self.target_dual.as_slice::<C>()?;
        let mut deltas: Vec<[C; 16]> = Vec::with_capacity(2 * steps);
        let mut trace = ZERO;
        let mut bell = 0.;
        for (input, &initial) in inputs.as_chunks::<16>().0.iter().enumerate() {
            let mut rho = initial;
            deltas.clear();
            for (j, pulse) in [Pulse::XX, Pulse::ZI].into_iter().enumerate() {
                let a = scale * model.gains[j] * u[j];
                let factor = C::new(a / (1. + a * a), 0.);
                for _ in 0..steps {
                    let mut rhs = rho;
                    for (&w, delta) in weights.iter().zip(deltas.iter().rev()) {
                        for k in 0..16 {
                            rhs[k].re -= w * delta[k].re;
                            rhs[k].im -= w * delta[k].im;
                        }
                    }
                    // L³ = -L since P² = I, hence (I−aL)⁻¹ = I + (aL+a²L²)/(1+a²).
                    let l = generator(pulse, &rhs);
                    let ll = generator(pulse, &l);
                    let next = array::from_fn(|k| rhs[k] + factor * (l[k] + C::new(a, 0.) * ll[k]));
                    check_density(next)?;
                    deltas.push(array::from_fn(|k| next[k] - rho[k]));
                    rho = next;
                }
            }
            for (d, value) in dual.as_chunks::<16>().0[input].iter().zip(rho) {
                trace = trace + d.conj() * value;
            }
            if input == 0 {
                bell = (rho[0].re + rho[15].re + 2. * rho[3].re) / 2.;
            }
        }
        let gate = (4. + trace.re) / 20.;
        ensure!(
            trace.im.abs() < TOL && (0.0..=1. + TOL).contains(&gate),
            "invalid gate trace {trace:?}"
        );
        Ok((gate, bell))
    }
}

pub(super) async fn verify(fitted: Model, hidden: Model) -> Result<()> {
    let raw = [FRAC_PI_2; 2];
    let gain_only = fitted.gains.map(|g| (FRAC_PI_2 / g).min(LIMIT));
    let (u, predicted) = optimize(fitted, gain_only).await?;
    ensure!(u.iter().all(|v| (0.0..=LIMIT).contains(v)), "invalid amplitudes");
    let reference = Reference::new().await?;
    let (matched, _) = reference.simulate(fitted, u, SEARCH_STEPS)?;
    let error = (matched - predicted).abs();
    ensure!(error < TOL, "gate fidelity disagrees with C128 by {error}");

    let (before, _) = reference.simulate(hidden, raw, CHECK_STEPS)?;
    let (calibrated, _) = reference.simulate(hidden, gain_only, CHECK_STEPS)?;
    let (after, bell) = reference.simulate(hidden, u, CHECK_STEPS)?;
    println!("control u={u:.6?} fitted_gate={predicted:.6} c128_error={error:.3e}");
    println!("hidden raw={before:.6} gain_only={calibrated:.6} optimized={after:.6} bell={bell:.6}");
    ensure!(after > before && after > calibrated, "no gate improvement");
    ensure!(bell > 0.5, "no Bell witness for the optimized gate");

    // No refitting: compare the same commands at all eight corners.
    let mut worst = 1f64;
    let mut min_vs_raw = 1f64;
    let mut min_vs_calibrated = 1f64;
    for alpha in [hidden.alpha - 0.02, hidden.alpha + 0.02] {
        for xx in [0.95, 1.05] {
            for zi in [0.95, 1.05] {
                let model = Model {
                    alpha,
                    gains: [hidden.gains[0] * xx, hidden.gains[1] * zi],
                };
                let (baseline, _) = reference.simulate(model, raw, CHECK_STEPS)?;
                let (calibrated, _) = reference.simulate(model, gain_only, CHECK_STEPS)?;
                let (gate, bell) = reference.simulate(model, u, CHECK_STEPS)?;
                worst = worst.min(gate);
                min_vs_raw = min_vs_raw.min(gate - baseline);
                min_vs_calibrated = min_vs_calibrated.min(gate - calibrated);
                ensure!(
                    gate > baseline && bell > 0.5,
                    "control failed at α={alpha} gains={:?}",
                    model.gains
                );
            }
        }
    }
    println!("corners=8 worst_gate={worst:.6} min_vs_raw={min_vs_raw:.6} min_vs_gain_only={min_vs_calibrated:.6}");
    Ok(())
}

#[clumsy_tensor::test]
async fn idle_gate_is_not_bell_preparation() -> Result<()> {
    // Identity vs the target U: |Tr U|² = 4, whereas |<Φ+|00>|² = 1/2.
    let model = Model {
        alpha: 0.9,
        gains: [1.; 2],
    };
    let (gate, bell) = Reference::new().await?.simulate(model, [0.; 2], 4)?;
    ensure!((gate - 0.4).abs() < TOL && (bell - 0.5).abs() < TOL);
    Ok(())
}
