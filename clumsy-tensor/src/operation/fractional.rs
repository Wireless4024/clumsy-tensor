//! Fractional derivatives of uniformly sampled histories.
use super::spatial::conv1d;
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
    ensure!(h.is_finite() && h > 0.0, "caputo_l1 requires positive finite spacing");
    samples.storage().require_dense("caputo_l1")?;
    let dtype = samples.dtype();
    ensure!(
        matches!(dtype, DType::F32 | DType::F64),
        "caputo_l1 requires F32 or F64"
    );
    let axis = axis.to_index(samples.layout(), "caputo_l1")?;
    let len = samples.layout().dim(axis);
    ensure!(len > 0, "caputo_l1 requires at least one sample");
    if samples.is_empty() {
        return samples.narrow(axis, 0, len);
    }
    let n = len - 1;
    if n == 0 {
        // An empty sum keeps the zero derivative connected to its input.
        return samples.narrow(axis, 0, 0)?.sum(axis, true).await;
    }

    let weights = reversed_weights(n, alpha, h, dtype)?
        .to_device(&samples.device().to_owned())
        .await?;
    let x = samples.movedim(axis, -1)?;
    let differences = x.narrow(-1, 1, n)?.sub_same_shape(&x.narrow(-1, 0, n)?).await?;
    let histories = differences.reshape([x.numel() / len, 1, n])?;
    // conv1d is cross-correlation. One extra virtual zero beyond causal padding
    // makes the first window empty and aligns each difference with its right endpoint.
    let config = Conv1dConfig {
        padding: Conv1dPadding::Explicit([n, 0]),
        ..Default::default()
    };
    conv1d(&histories, &weights, config)
        .await?
        .reshape(x.layout())?
        .movedim(-1, axis)
}

fn reversed_weights(n: usize, alpha: f64, h: f64, dtype: DType) -> Result<Tensor> {
    let scale = h.powf(-alpha) / gamma_f64(2.0 - alpha);
    let leading = if dtype == DType::F32 {
        f64::from(scale as f32)
    } else {
        scale
    };
    ensure!(
        leading.is_finite() && leading > 0.0,
        "caputo_l1 weight out of range for {dtype:?}"
    );
    let beta = 1.0 - alpha;
    let taps = (0..n).rev().map(|lag| {
        if lag == 0 {
            return scale;
        }
        // Avoid subtracting nearly equal powers for old samples or alpha near one.
        let j = lag as f64;
        scale * (j.powf(beta) * (beta * j.recip().ln_1p()).exp_m1())
    });
    let shape = &[1, 1, n];
    if dtype == DType::F32 {
        Tensor::from_boxed_slice(taps.map(|w| w as f32).collect(), shape)
    } else {
        Tensor::from_boxed_slice(taps.collect(), shape)
    }
}
