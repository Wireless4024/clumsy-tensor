//! Implicit L1 evolution in dimensionless time s=t/τ, with a single lower limit s=0.
use super::{
    C,
    FRAC_PI_2,
    ONE,
    Pulse,
    TOL,
    X,
    Y,
    Z,
    ZERO,
    initial_bloch,
    observables,
    planes,
    rotation,
    slot,
};
use anyhow::ensure;
use clumsy_tensor::{
    Result,
    Tensor,
    operation::fractional::caputo_l1,
};

pub(super) type Bloch = [f64; 15];

// Two unit-duration pulses. The response to a unit jump supplies all L1 taps
// w_j, including the scale. At α=1 only w_0=1/h survives (backward Euler).
pub(super) struct Grid {
    weights: Box<[f64]>,
}

impl Grid {
    pub(super) async fn new(alpha: f64, steps: usize) -> Result<Self> {
        ensure!(steps > 0 && alpha > 0. && alpha <= 1.);
        let mut weights = vec![0.; 2 * steps].into_boxed_slice();
        if alpha == 1. {
            weights[0] = steps as f64;
        } else {
            let mut jump = vec![1f64; 2 * steps + 1];
            jump[0] = 0.;
            let input = Tensor::from_vec(jump, &[2 * steps + 1])?;
            let response = caputo_l1(&input, 0, alpha, 1. / steps as f64).await?;
            weights.copy_from_slice(&response.as_slice::<f64>()?[1..]);
        }
        Ok(Self { weights })
    }

    // Solve D^α r = drive * L_P r. Move past differences to the right:
    // (I - drive/w0 L_P) r_n = Σ_j (w_j - w_{j+1}) r_{n-1-j}/w0,
    // taking w_n=0 for this sum. Decreasing taps give a convex combination.
    pub(super) fn path(&self, initial: Bloch, drive: [f64; 2]) -> Box<[Bloch]> {
        let w = &self.weights;
        let mut history = Vec::with_capacity(w.len() + 1);
        history.push(initial);
        for (pulse, rate) in [Pulse::XX, Pulse::ZI].into_iter().zip(drive) {
            let pairs = planes(pulse);
            let a = rate / w[0];
            for _ in 0..w.len() / 2 {
                let n = history.len();
                let mut r = initial.map(|x| x * (w[n - 1] / w[0]));
                for (tap, past) in w.windows(2).zip(history[1..].iter().rev()) {
                    let weight = (tap[0] - tap[1]) / w[0];
                    for j in 0..15 {
                        r[j] += weight * past[j];
                    }
                }
                // Exact 2x2 inverse on each active plane, identity elsewhere.
                for (i, j) in pairs {
                    let (x, y) = (r[i], r[j]);
                    r[i] = (x - a * y) / (1. + a * a);
                    r[j] = (y + a * x) / (1. + a * a);
                }
                history.push(r);
            }
        }
        history.into_boxed_slice()
    }
}

// Reconstruct ρ = (II + Σ r_j P_j)/4.
fn check_state(r: &Bloch, basis: &[C]) -> Result<()> {
    check_density(std::array::from_fn(|k| {
        let mut sum = basis[k];
        for (p, &x) in r.iter().enumerate() {
            sum = sum + C::new(x, 0.) * basis[16 * (p + 1) + k];
        }
        sum * C::new(0.25, 0.)
    }))
}

// Test ρ + tol I by Hermitian elimination: strictly positive pivots certify
// λ_min(ρ) > -tol. The shift is only in the diagnostic; the evolution never
// clips or normalizes a state.
pub(super) fn check_density(mut matrix: [C; 16]) -> Result<()> {
    let rho = matrix.as_chunks_mut::<4>().0;
    let trace = (0..4).fold(ZERO, |sum, i| sum + rho[i][i]);
    ensure!((trace - ONE).abs() < TOL, "trace {trace:?}");
    for i in 0..4 {
        for j in 0..=i {
            ensure!((rho[i][j] - rho[j][i].conj()).abs() < TOL, "non-Hermitian density");
        }
        rho[i][i].re += TOL;
    }
    for k in 0..4 {
        let pivot = rho[k][k].re;
        ensure!(pivot > 0., "nonpositive shifted pivot {pivot} at {k}");
        for i in k + 1..4 {
            for j in k + 1..4 {
                rho[i][j] = rho[i][j] - rho[i][k] * rho[k][j] * C::new(1. / pivot, 0.);
            }
        }
    }
    Ok(())
}

fn difference(a: &Bloch, b: &Bloch) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0., f64::max)
}

pub(super) async fn verify() -> Result<()> {
    let initial = initial_bloch()?;
    let basis = observables()?;
    let exact = initial
        .matmul(&rotation(Pulse::XX, FRAC_PI_2)?, None)
        .await?
        .matmul(&rotation(Pulse::ZI, FRAC_PI_2)?, None)
        .await?;
    for alpha in [1., 0.9] {
        let grids = [
            Grid::new(alpha, 16).await?,
            Grid::new(alpha, 32).await?,
            Grid::new(alpha, 64).await?,
        ];
        let inputs = initial.as_slice::<f64>()?;
        let target = exact.as_slice::<f64>()?;
        let basis = basis.as_slice::<C>()?;
        let mut changes = [0f64; 2];
        let mut endpoint = 0f64;
        let mut fidelity = 0.;
        for (i, &input) in inputs.as_chunks::<15>().0.iter().enumerate() {
            let paths = grids.each_ref().map(|grid| grid.path(input, [FRAC_PI_2; 2]));
            for r in paths.iter().flatten() {
                check_state(r, &basis)?;
            }
            for (change, pair) in changes.iter_mut().zip(paths.windows(2)) {
                for (a, b) in pair[0].iter().zip(pair[1].iter().step_by(2)) {
                    *change = change.max(difference(a, b));
                }
            }
            let r = paths[2].last().unwrap();
            endpoint = endpoint.max(difference(r, &target.as_chunks::<15>().0[i]));
            if i == 0 {
                fidelity = (1. + r[slot(X, X)] - r[slot(Y, Y)] + r[slot(Z, Z)]) / 4.;
            }
        }
        println!(
            "memory alpha={alpha} steps_per_pulse=64 refinement={:.3e}->{:.3e} distance_to_ordinary={endpoint:.3e} bell_fidelity={fidelity:.6}",
            changes[0], changes[1]
        );
        ensure!(changes[1] < 0.75 * changes[0], "grid refinement failed");
        if alpha == 1. {
            ensure!(endpoint < 0.05, "ordinary limit failed");
        } else {
            ensure!(
                fidelity > 0.5 && fidelity < 0.95,
                "expected a detectable memory effect and entanglement"
            );
        }
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn caputo_history_spans_the_switch_and_approaches_backward_euler() -> Result<()> {
    let n = 16;
    let drive = [1.2, -0.8];
    let start = initial_bloch()?.as_slice::<f64>()?.as_chunks::<15>().0[0];
    let path = Grid::new(0.8, n).await?.path(start, drive);
    let samples = Tensor::from_slice(path.as_flattened(), &[path.len(), 15])?;
    let derivative = caputo_l1(&samples, 0, 0.8, 1. / n as f64).await?.contiguous().await?;
    let values = derivative.as_slice::<f64>()?;
    for (step, r) in path.iter().enumerate().skip(1) {
        let (pulse, rate) = if step <= n {
            (Pulse::XX, drive[0])
        } else {
            (Pulse::ZI, drive[1])
        };
        let mut rhs = [0.; 15];
        for (i, j) in planes(pulse) {
            rhs[i] = -rate * r[j];
            rhs[j] = rate * r[i];
        }
        ensure!(difference(&values.as_chunks::<15>().0[step], &rhs) < TOL);
    }
    let limit = Grid::new(1., n).await?.path(start, drive);
    let near = Grid::new(1. - 1e-8, n).await?.path(start, drive);
    for (a, b) in limit.iter().zip(&*near) {
        ensure!(difference(a, b) < 1e-7);
    }
    // A Hermitian, trace-one operator with a negative eigenvalue must fail.
    let mut invalid = start;
    invalid[slot(Z, super::I)] = 1.1;
    ensure!(check_state(&invalid, &observables()?.as_slice::<C>()?).is_err());
    Ok(())
}
