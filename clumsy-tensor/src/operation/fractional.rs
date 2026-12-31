//! Left-sided fractional differentiation and integration on uniform histories.
use super::creation::ScalarValue;
use super::spatial::conv1d;
use crate::autograd::TaylorRows;
use crate::{
    Cast,
    Conv1dConfig,
    Conv1dPadding,
    DType,
    Dim,
    Result,
    Tensor,
    TensorElement,
};
use anyhow::ensure;
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalElementary,
    DecimalError,
    MathContext,
    RoundingMode,
    math::gamma_f64,
};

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
/// F32/F64 histories use F64 weights rounded to the sample dtype. CPU Decimal
/// histories use the sample precision throughout. Supply parsed Decimal values
/// for exact inputs; binary literals import their stored values. Complex samples
/// share the real weights across both components and do not support gradients.
/// A leading weight outside the positive finite range is rejected.
///
/// For real inputs, gradients flow to samples, not to `alpha` or `h`. All prefixes
/// cost O(N²) per N-interval history and share O(N) weights across the batch.
pub async fn caputo_l1(
    samples: &Tensor,
    axis: impl Dim,
    alpha: impl ScalarValue,
    h: impl ScalarValue,
) -> Result<Tensor> {
    let axis = history_axis(samples, axis, "caputo_l1")?;
    let grid = Grid::new(samples.dtype(), alpha, h)?;
    quadrature(samples, axis, grid, Rule::Caputo).await
}

/// Left-sided Caputo derivative of a smooth pointwise function, from Taylor rows.
///
/// Expand the chosen output at **every** `a + i*h` along the unit linear time
/// path, holding other coordinates fixed. Time samples must not interact within
/// the function. Use [`crate::autograd::taylor_graph_with`] for later parameter
/// gradients. Use real rows with the grid and axis requirements of [`caputo_l1`].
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
    alpha: impl ScalarValue,
    h: impl ScalarValue,
) -> Result<Tensor> {
    let dtype = rows.coefficient(0, output)?.dtype();
    ensure!(dtype.complex_component().is_none(), "Caputo Taylor rows must be real");
    let (m, fraction) = Grid::new(dtype, alpha, h)?.split()?;
    let samples = rows.coefficient(m, output)?;
    ensure!(samples.dtype() == dtype, "Caputo Taylor rows must share a dtype");
    let axis = history_axis(samples, axis, "caputo_from_taylor")?;
    let derivative = rows.derivative(m, output).await?;
    match fraction {
        None => Ok(derivative),
        Some(grid) => quadrature(&derivative, axis, grid, Rule::Caputo).await,
    }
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
/// Shape, dtype, device, weight precision, gradients and costs match [`caputo_l1`].
/// Weight construction is checked; tiny tails can underflow and sums can still
/// overflow in the sample dtype.
pub async fn riemann_liouville(
    samples: &Tensor,
    axis: impl Dim,
    beta: impl ScalarValue,
    h: impl ScalarValue,
) -> Result<Tensor> {
    let axis = history_axis(samples, axis, "riemann_liouville")?;
    let grid = Grid::new(samples.dtype(), beta, h)?;
    quadrature(samples, axis, grid, Rule::Integral).await
}

#[derive(Clone, Copy)]
enum Rule {
    Caputo,
    Integral,
}

// Convert once to the working precision, before splitting any Taylor order.
enum Grid {
    Binary(f64, f64),
    Short(BigDecimal<3>, BigDecimal<3>),
    Wide(BigDecimal<15>, BigDecimal<15>),
}

impl Grid {
    fn new(dtype: DType, order: impl ScalarValue, h: impl ScalarValue) -> Result<Self> {
        let grid = match dtype.complex_component().unwrap_or(dtype) {
            DType::F32 | DType::F64 => Self::Binary(order.conv(), h.conv()),
            DType::DECIMAL128 => Self::Short(order.decimal128()?, h.decimal128()?),
            DType::DECIMAL512 => Self::Wide(order.decimal512()?, h.decimal512()?),
            _ => anyhow::bail!("unsupported fractional history dtype {dtype:?}"),
        };
        let valid = match grid {
            Self::Binary(a, h) => a.is_finite() && a >= 0. && h.is_finite() && h > 0.,
            Self::Short(a, h) => a >= BigDecimal::ZERO && h > BigDecimal::ZERO,
            Self::Wide(a, h) => a >= BigDecimal::ZERO && h > BigDecimal::ZERO,
        };
        ensure!(
            valid,
            "fractional histories require finite order >= 0 and finite spacing > 0"
        );
        Ok(grid)
    }

    fn split(self) -> Result<(usize, Option<Self>)> {
        fn decimal<const N: usize>(
            a: BigDecimal<N>,
            h: BigDecimal<N>,
            grid: fn(BigDecimal<N>, BigDecimal<N>) -> Grid,
        ) -> Result<(usize, Option<Grid>)> {
            let integer = a.rescale(0, RoundingMode::TowardZero)?;
            let degree = usize::from(integer.coefficient());
            ensure!(
                BigInteger::from(degree) == integer.coefficient(),
                "Taylor degree out of range"
            );
            let beta = a.exact_sub(integer)?;
            Ok((degree, (beta != BigDecimal::ZERO).then(|| grid(beta, h))))
        }
        match self {
            Self::Binary(a, h) => {
                let beta = a.fract();
                Ok((a.floor() as usize, (beta != 0.).then_some(Self::Binary(beta, h))))
            }
            Self::Short(a, h) => decimal(a, h, Self::Short),
            Self::Wide(a, h) => decimal(a, h, Self::Wide),
        }
    }
}

fn history_axis(samples: &Tensor, axis: impl Dim, op: &'static str) -> Result<usize> {
    samples.storage().require_dense(op)?;
    let axis = axis.to_index(samples.layout(), op)?;
    ensure!(samples.layout().dim(axis) > 0, "{op} requires at least one sample");
    Ok(axis)
}

async fn quadrature(samples: &Tensor, axis: usize, grid: Grid, rule: Rule) -> Result<Tensor> {
    let (positive, below_one) = match grid {
        Grid::Binary(a, _) => (a > 0., a < 1.),
        Grid::Short(a, _) => (a > BigDecimal::ZERO, a < BigDecimal::ONE),
        Grid::Wide(a, _) => (a > BigDecimal::ZERO, a < BigDecimal::ONE),
    };
    match rule {
        Rule::Caputo => ensure!(positive && below_one, "caputo_l1 requires 0 < alpha < 1"),
        Rule::Integral => ensure!(positive, "riemann_liouville requires beta > 0"),
    }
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
    let dtype = samples.dtype();
    let component = dtype.complex_component();
    let weights = match grid {
        Grid::Binary(a, h) => {
            let (beta, scale) = match rule {
                Rule::Caputo => (1. - a, h.powf(-a) / gamma_f64(2. - a)),
                Rule::Integral => (a, h.powf(a) / gamma_f64(1. + a)),
            };
            reversed_weights(n, beta, scale, component.unwrap_or(dtype))?
        }
        Grid::Short(a, h) => decimal_weights(n, rule, a, h, BigDecimal::<3>::gamma_with_context)?,
        Grid::Wide(a, h) => decimal_weights(n, rule, a, h, BigDecimal::<15>::gamma_with_context)?,
    };
    let weights = weights.to_device(&samples.device().to_owned()).await?;
    let x = samples.movedim(axis, -1)?;
    let batch = x.numel() / len;
    let histories = match rule {
        Rule::Caputo => x
            .narrow(-1, 1, n)?
            .sub_same_shape(&x.narrow(-1, 0, n)?)
            .await?
            .reshape([batch, 1, n])?,
        // Flatten before narrowing: conv1d reads the resulting strided rows
        // directly, without packing otherwise contiguous histories.
        Rule::Integral => x.contiguous().await?.reshape([batch, 1, len])?.narrow(-1, 0, n)?,
    };
    // A real kernel acts independently on each component. Keep the original
    // interleaved strides on input and broadcast one set of taps to both groups.
    let (histories, weights, groups) = if component.is_some() {
        let pairs = histories.view_as_real()?.squeeze(1)?.transpose(1, 2)?;
        (pairs, weights.broadcast_as(&[2, 1, n])?, 2)
    } else {
        (histories, weights, 1)
    };
    // conv1d is cross-correlation. One extra virtual zero beyond causal padding
    // makes the first window empty and aligns each interval with its right endpoint.
    let config = Conv1dConfig {
        padding: Conv1dPadding::Explicit([n, 0]),
        groups,
        ..Default::default()
    };
    let y = conv1d(&histories, &weights, config).await?;
    let y = if component.is_some() {
        y.transpose(1, 2)?.contiguous().await?.view_as_complex()?
    } else {
        y
    };
    y.reshape(x.layout())?.movedim(-1, axis)
}

fn decimal_weights<const N: usize>(
    n: usize,
    rule: Rule,
    order: BigDecimal<N>,
    h: BigDecimal<N>,
    gamma: fn(BigDecimal<N>, &MathContext) -> Result<BigDecimal<N>, DecimalError>,
) -> Result<Tensor>
where
    BigDecimal<N>: DecimalElementary + TensorElement,
{
    let ctx = &BigDecimal::<N>::default_context();
    let one = BigDecimal::ONE;
    let (beta, power) = match rule {
        Rule::Caputo => (one.try_sub(order)?, order.try_neg()?),
        Rule::Integral => (order, order),
    };
    let scale = h
        .powf_with_context(power, ctx)?
        .try_div(gamma(one.try_add(beta)?, ctx)?)?;
    ensure!(scale > BigDecimal::ZERO, "leading fractional weight out of range");
    let taps = (0..n).rev().map(|lag| -> Result<_> {
        if lag == 0 || beta == one {
            return Ok(scale);
        }
        let j = BigDecimal::<N>::from(BigInteger::from(lag));
        let log_ratio = j.recip_with_context(ctx)?.log1p_with_context(ctx)?;
        let increment = beta.try_mul(log_ratio)?.expm1_with_context(ctx)?;
        Ok(scale.try_mul(j.powf_with_context(beta, ctx)?.try_mul(increment)?)?)
    });
    Tensor::from_boxed_slice(taps.collect::<Result<_>>()?, &[1, 1, n])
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
