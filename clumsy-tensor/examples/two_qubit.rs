//! CPU: infer two-qubit memory, optimize a gate in Pauli coordinates and verify it in C128.
use anyhow::ensure;
use clumsy_tensor::{
    Complex,
    Result,
    Tensor,
    no_grad,
};
use std::{
    array,
    f64::consts::FRAC_PI_2,
};

#[path = "two_qubit/control.rs"]
mod control;
#[path = "two_qubit/inverse.rs"]
mod inverse;
#[path = "two_qubit/memory.rs"]
mod memory;

const TOL: f64 = 1e-12;
const I: usize = 0;
const X: usize = 1;
const Y: usize = 2;
const Z: usize = 3;

#[derive(Clone, Copy, Debug)]
enum Pulse {
    XX,
    ZI,
}

// Lexicographic (I, X, Y, Z) products, omitting II because its expectation is one.
fn slot(a: usize, b: usize) -> usize {
    4 * a + b - 1
}

fn initial_bloch() -> Result<Tensor> {
    // |0>, |1>, |+x>, |+y>. Their 16 products span the two-qubit operator space.
    let local = [[1., 0., 0., 1.], [1., 0., 0., -1.], [1., 1., 0., 0.], [1., 0., 1., 0.]];
    let rows: [[f64; 15]; 16] =
        array::from_fn(|input| array::from_fn(|j| local[input / 4][(j + 1) / 4] * local[input % 4][(j + 1) % 4]));
    Tensor::from_slice(rows.as_flattened(), &[16, 15])
}

// For H = P/2, each pair (A, B) satisfies -i[P, A]/2 = B and -i[P, B]/2 = -A.
// These are the four rotating planes. All other Pauli products commute with P.
fn planes(pulse: Pulse) -> [(usize, usize); 4] {
    let planes = match pulse {
        Pulse::XX => [((Y, I), (Z, X)), ((Y, X), (Z, I)), ((I, Y), (X, Z)), ((X, Y), (I, Z))],
        Pulse::ZI => [((X, I), (Y, I)), ((X, X), (Y, X)), ((X, Y), (Y, Y)), ((X, Z), (Y, Z))],
    };
    planes.map(|((a, b), (c, d))| (slot(a, b), slot(c, d)))
}

fn rotation(pulse: Pulse, angle: f64) -> Result<Tensor> {
    let mut rotation = [[0.; 15]; 15];
    for (i, row) in rotation.iter_mut().enumerate() {
        row[i] = 1.;
    }
    let (sin, cos) = angle.sin_cos();
    for (from, to) in planes(pulse) {
        // Each input is a row vector, so the source labels the row.
        rotation[from][from] = cos;
        rotation[from][to] = sin;
        rotation[to][from] = -sin;
        rotation[to][to] = cos;
    }
    Tensor::from_slice(rotation.as_flattened(), &[15, 15])
}

type C = Complex<f64>;
const ZERO: C = C::new(0., 0.);
const ONE: C = C::new(1., 0.);

// All ordered products of four single-qubit matrices, in |00>, |01>, |10>, |11> order.
fn products(local: [[C; 4]; 4]) -> Result<Tensor> {
    let matrices: [[C; 16]; 16] = array::from_fn(|pair| {
        array::from_fn(|j| {
            let (row, col) = (j / 4, j % 4);
            local[pair / 4][2 * (row / 2) + col / 2] * local[pair % 4][2 * (row % 2) + col % 2]
        })
    });
    Tensor::from_slice(matrices.as_flattened(), &[16, 4, 4])
}

fn initial_density() -> Result<Tensor> {
    let half = C::new(0.5, 0.);
    let ih = C::new(0., 0.5);
    products([
        [ONE, ZERO, ZERO, ZERO],
        [ZERO, ZERO, ZERO, ONE],
        [half; 4],
        [half, -ih, ih, half],
    ])
}

fn observables() -> Result<Tensor> {
    let i = C::new(0., 1.);
    products([
        [ONE, ZERO, ZERO, ONE],
        [ZERO, ONE, ONE, ZERO],
        [ZERO, -i, i, ZERO],
        [ONE, ZERO, ZERO, -ONE],
    ])
}

// U = cos(angle/2) I - i sin(angle/2) P. XX flips both bits; ZI reads the first.
fn unitary(pulse: Pulse, angle: f64) -> Result<Tensor> {
    let (sin, cos) = (angle / 2.).sin_cos();
    let mut u = [[ZERO; 4]; 4];
    for (row, values) in u.iter_mut().enumerate() {
        match pulse {
            Pulse::XX => {
                values[row] = C::new(cos, 0.);
                values[3 - row] = C::new(0., -sin);
            }
            Pulse::ZI => values[row] = C::new(cos, if row < 2 { -sin } else { sin }),
        }
    }
    Tensor::from_slice(u.as_flattened(), &[4, 4])
}

// Contract the shared index of the 4x4 C128 matrices, broadcasting over inputs.
async fn contract(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    a.unsqueeze(-1)?.mul(&b.unsqueeze(-3)?).await?.sum(-2, false).await
}

async fn compare(bloch: &Tensor, rho: &Tensor, pauli_t: &Tensor, step: usize) -> Result<f64> {
    // Tr(ρ P) = sum_ij ρ_ij P_ji. Keep the imaginary residual; it should vanish.
    let traces = rho.unsqueeze(1)?.mul(pauli_t).await?.sum((2, 3), false).await?;
    let reference = traces.as_slice::<C>()?;
    let rows = bloch.as_slice::<f64>()?;
    let mut worst = 0f64;
    for input in 0..16 {
        let r = &rows[15 * input..][..15];
        let p = &reference[16 * input..][..16];
        ensure!((p[0] - ONE).abs() < TOL, "trace at step {step}, input {input}");
        for (j, &value) in r.iter().enumerate() {
            let error = (p[j + 1] - C::new(value, 0.)).abs();
            ensure!(error < TOL, "step {step}, input {input}, component {j}: error {error}");
            worst = worst.max(error);
        }
    }
    Ok(worst)
}

async fn ordinary() -> Result<()> {
    no_grad(async {
        let mut bloch = initial_bloch()?;
        let mut rho = initial_density()?;
        let pauli_t = observables()?.transpose(1, 2)?;
        let mut step = 0;
        let mut worst = compare(&bloch, &rho, &pauli_t, step).await?;
        let steps_per_pulse = 8;
        let angle = FRAC_PI_2 / steps_per_pulse as f64;
        for pulse in [Pulse::XX, Pulse::ZI] {
            let rotation = rotation(pulse, angle)?;
            let u = unitary(pulse, angle)?;
            let adjoint = u.conj().await?.transpose(0, 1)?;
            for _ in 0..steps_per_pulse {
                bloch = bloch.matmul(&rotation, None).await?;
                rho = contract(&contract(&u, &rho).await?, &adjoint).await?;
                step += 1;
                worst = worst.max(compare(&bloch, &rho, &pauli_t, step).await?);
            }
            // The first input is |00>. Populations alone miss the relative phase.
            let coherence = rho.as_slice::<C>()?[3];
            let expected = match pulse {
                Pulse::XX => C::new(0., 0.5),
                Pulse::ZI => C::new(0.5, 0.),
            };
            ensure!(
                (coherence - expected).abs() < TOL,
                "{pulse:?}: ρ[00,11] = {coherence:?}"
            );
        }
        // |Φ+><Φ+| = (II + XX - YY + ZZ)/4. Both single-qubit states must be I/2.
        let r = bloch.as_slice::<f64>()?;
        let fidelity = (1. + r[slot(X, X)] - r[slot(Y, Y)] + r[slot(Z, Z)]) / 4.;
        let mut local = 0f64;
        for axis in [X, Y, Z] {
            local = local.max(r[slot(axis, I)].abs()).max(r[slot(I, axis)].abs());
        }
        println!(
            "inputs=16 steps={step} max_pauli_error={worst:.3e} bell_fidelity={fidelity:.15} max_local={local:.3e}"
        );
        ensure!((1. - fidelity).abs() < TOL && local < TOL, "Bell preparation failed");
        Ok(())
    })
    .await
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    ordinary().await?;
    memory::verify().await?;
    let hidden = inverse::Model {
        alpha: 0.91,
        gains: [1.38, 0.94],
    };
    let fitted = inverse::recover(hidden).await?;
    control::verify(fitted, hidden).await
}

#[test]
fn two_qubit_dynamics() -> Result<()> {
    main()
}
