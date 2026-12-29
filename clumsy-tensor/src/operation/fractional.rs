//! Left-sided fractional differentiation and integration on uniform histories.
use super::spatial::conv1d;
use crate::autograd::TaylorRows;
use crate::{
    Conv1dConfig,
    Conv1dPadding,
    DType,
    Dim,
    Result,
    Tensor,
};
use anyhow::ensure;
use clumsy_compute::math::gamma_f64;

/// Left-sided Caputo derivative by the L1 scheme for `0 < alpha < 1`.
///
/// Sample `n` on `axis` represents `f(a + n*h)` for finite `h > 0`. The first
/// sample fixes the lower limit `a`. Each other axis is a batch dimension.
/// Returns the same shape, dtype and device, with zero at index 0 (empty history),
/// not an estimate of the right-hand limit. At least one sample is required.
///
/// For `n > 0` the result is the sum of `w[j] * (f[n-j] - f[n-j-1])` for `0 <= j < n`,
/// where `w[j] = ((j+1)^(1-alpha) - j^(1-alpha)) / (Gamma(2-alpha) * h^alpha)`.
/// This integrates the piecewise-linear interpolant's slope against the Caputo kernel.
/// The weights are computed once in F64, then differences and sums use the sample
/// dtype (F32 or F64). A leading weight outside that dtype's positive finite range
/// is rejected. Small differences can lose precision, especially in F32.
///
/// Gradients flow to samples, not to `alpha` or `h`. For N intervals, all prefixes
/// cost O(N²) per history and share O(N) weights across the batch.
pub async fn caputo_l1(samples: &Tensor, axis: impl Dim, alpha: f64, h: f64) -> Result<Tensor> {
    ensure!(alpha > 0.0 && alpha < 1.0, "caputo_l1 requires 0 < alpha < 1");
    let axis = history_axis(samples, axis, h, "caputo_l1")?;
    quadrature(samples, axis, h, Rule::Caputo(alpha)).await
}

/// Left-sided Caputo derivative of a smooth pointwise function, from Taylor rows.
///
/// Expand the chosen output at **every** `a + i*h` along the unit linear time
/// path, holding other coordinates fixed. Time samples must not interact within
/// the function. Use [`crate::autograd::taylor_graph_with`] for later parameter
/// gradients. The grid, dtype and axis requirements are those of [`caputo_l1`].
///
/// For finite `alpha = m + beta >= 0`, `m = floor(alpha)`, the rows must reach
/// degree `m`. Restore `m!` before applying L1 of order `beta` to this ordinary
/// derivative history, including its value at `a`. Exact integers return the
/// ordinary derivative everywhere (order zero is the identity). No rounding
/// to nearby integers or inference of missing coefficients is performed.
pub async fn caputo_from_taylor(
    rows: &TaylorRows,
    output: usize,
    axis: impl Dim,
    alpha: f64,
    h: f64,
) -> Result<Tensor> {
    ensure!(
        alpha.is_finite() && alpha >= 0.,
        "caputo_from_taylor requires finite alpha >= 0"
    );
    let m = alpha.floor() as usize;
    let axis = history_axis(rows.coefficient(m, output)?, axis, h, "caputo_from_taylor")?;
    let derivative = rows.derivative(m, output).await?;
    let beta = alpha.fract();
    if beta == 0. {
        return Ok(derivative);
    }
    quadrature(&derivative, axis, h, Rule::Caputo(beta)).await
}

/// Left-sided Riemann–Liouville integral of positive order `beta`.
/// For a negative derivative order `q`, pass `beta = -q`, including for integers.
///
/// Each interval `[a + i*h, a + (i+1)*h)` holds sample `i` constant. At index `n`
/// sum `w[j] * samples[n-1-j]` over `0 <= j < n`, with
/// `w[j] = h^beta * ((j+1)^beta - j^beta) / Gamma(beta+1)`.
/// The lower limit gives zero; the final sample never contributes. This is a
/// single quadrature even for `beta > 1`, not repeated first-order integration.
///
/// The selected axis must be nonempty, `beta` and `h` finite and positive.
/// Shape, F32/F64 dtype, device, sample gradients and costs match [`caputo_l1`].
/// Weights use F64 powers and Gamma before conversion. An unrepresentable
/// leading weight or a nonfinite tap is an error; small tails can underflow
/// and sums can still overflow in the sample dtype.
pub async fn riemann_liouville(samples: &Tensor, axis: impl Dim, beta: f64, h: f64) -> Result<Tensor> {
    ensure!(
        beta.is_finite() && beta > 0.,
        "riemann_liouville requires finite beta > 0"
    );
    let axis = history_axis(samples, axis, h, "riemann_liouville")?;
    quadrature(samples, axis, h, Rule::Integral(beta)).await
}

enum Rule {
    Caputo(f64),
    Integral(f64),
}

fn history_axis(samples: &Tensor, axis: impl Dim, h: f64, op: &'static str) -> Result<usize> {
    ensure!(h.is_finite() && h > 0.0, "{op} requires positive finite spacing");
    samples.storage().require_dense(op)?;
    ensure!(
        matches!(samples.dtype(), DType::F32 | DType::F64),
        "{op} requires F32 or F64"
    );
    let axis = axis.to_index(samples.layout(), op)?;
    ensure!(samples.layout().dim(axis) > 0, "{op} requires at least one sample");
    Ok(axis)
}

async fn quadrature(samples: &Tensor, axis: usize, h: f64, rule: Rule) -> Result<Tensor> {
    let len = samples.layout().dim(axis);
    if samples.is_empty() {
        return samples.narrow(axis, 0, len);
    }
    let n = len - 1;
    if n == 0 {
        // An empty sum keeps the endpoint zero connected to its input.
        return samples.narrow(axis, 0, 0)?.sum(axis, true).await;
    }

    // L1 integrates slopes: absorb the division by h into the shared weights
    // instead of scaling every sample or forming a potentially huge slope.
    let (beta, scale) = match rule {
        Rule::Caputo(alpha) => (1. - alpha, h.powf(-alpha) / gamma_f64(2. - alpha)),
        Rule::Integral(beta) => (beta, h.powf(beta) / gamma_f64(1. + beta)),
    };
    let weights = reversed_weights(n, beta, scale, samples.dtype())?
        .to_device(&samples.device().to_owned())
        .await?;
    let x = samples.movedim(axis, -1)?;
    let batch = x.numel() / len;
    let histories = match rule {
        Rule::Caputo(_) => x
            .narrow(-1, 1, n)?
            .sub_same_shape(&x.narrow(-1, 0, n)?)
            .await?
            .reshape([batch, 1, n])?,
        // Flatten before narrowing: conv1d reads the resulting strided rows
        // directly, without packing otherwise contiguous histories.
        Rule::Integral(_) => x.contiguous().await?.reshape([batch, 1, len])?.narrow(-1, 0, n)?,
    };
    // conv1d is cross-correlation. One extra virtual zero beyond causal padding
    // makes the first window empty and aligns each interval with its right endpoint.
    let config = Conv1dConfig {
        padding: Conv1dPadding::Explicit([n, 0]),
        ..Default::default()
    };
    conv1d(&histories, &weights, config)
        .await?
        .reshape(x.layout())?
        .movedim(-1, axis)
}

fn reversed_weights(n: usize, beta: f64, scale: f64, dtype: DType) -> Result<Tensor> {
    let leading = if dtype == DType::F32 {
        f64::from(scale as f32)
    } else {
        scale
    };
    ensure!(
        leading.is_finite() && leading > 0.0,
        "leading fractional weight out of range for {dtype:?}"
    );
    let taps = (0..n).rev().map(|lag| -> Result<f64> {
        if lag == 0 || beta == 1. {
            return Ok(scale);
        }
        // Avoid subtracting nearly equal powers for old samples or alpha near one.
        let j = lag as f64;
        let weight = scale * (j.powf(beta) * (beta * j.recip().ln_1p()).exp_m1());
        // For beta > 1 the oldest intervals can outweigh the leading tap.
        ensure!(
            weight.is_finite() && (dtype != DType::F32 || (weight as f32).is_finite()),
            "fractional weight at lag {lag} out of range for {dtype:?}"
        );
        Ok(weight)
    });
    let shape = &[1, 1, n];
    if dtype == DType::F32 {
        Tensor::from_boxed_slice(taps.map(|w| w.map(|v| v as f32)).collect::<Result<_>>()?, shape)
    } else {
        Tensor::from_boxed_slice(taps.collect::<Result<_>>()?, shape)
    }
}
