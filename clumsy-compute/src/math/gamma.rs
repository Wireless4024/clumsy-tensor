//! Positive-real CPU Gamma leaves. Pinned libm adapters own Gamma values,
//! and libm owns log-Gamma values;
//! recurrence plus a scaled Hurwitz tail owns their local derivatives.
//! The formulas are DLMF 5.11.2, 5.15.5 and 25.11.43, not copied coefficients
//! from another implementation: <https://dlmf.nist.gov/5.11>,
//! <https://dlmf.nist.gov/5.15>, <https://dlmf.nist.gov/25.11>.
//! F32 derivative leaves use F64 working arithmetic and one final F32 rounding.
//! These leaves use ordinary arithmetic, independently of approximate math
//! policies; terminal/recorded VJPs use the arithmetic recipes.
// Negated positive-domain checks intentionally reject unordered (NaN) inputs.
#![allow(clippy::neg_cmp_op_on_partial_ord)]
use super::MAX_FLOAT_GAMMA_ORDER;

// B_(2k)/(2k)!, k=1..8. At n<=16 and y>=32 the first omitted Hurwitz-tail
// term is below 2.1e-17 times its leading term; rounding remains separate.
const BERNOULLI: [f64; 8] = [
    1. / 12.,
    -1. / 720.,
    1. / 30240.,
    -1. / 1209600.,
    1. / 47900160.,
    -691. / 1307674368000.,
    1. / 74724249600.,
    -3617. / 10670622842880000.,
];

// Dividing an already scaled value avoids underflowing x^-n before a factorial
// can lift the result back into the representable range. No x^n is formed.
fn inverse_power(mut scale: f64, x: f64, power: u32) -> f64 {
    for _ in 0..power {
        scale /= x;
    }
    scale
}

// scale * sum_(j>=0) (x+j)^-n for n>=2. Every recurrence term is nonnegative.
// The tail factors out y^(1-n), preserving the integral term at very large y.
fn scaled_hurwitz(mut x: f64, n: u32, scale: f64) -> f64 {
    let mut sum = 0.;
    while x < 32. {
        sum += inverse_power(scale, x, n);
        x += 1.;
    }
    let inverse = 1. / x;
    let square = inverse * inverse;
    let mut power = square;
    let mut rising = n as f64;
    let mut tail = 1. / (n - 1) as f64 + 0.5 * inverse;
    for (index, coefficient) in BERNOULLI.into_iter().enumerate() {
        tail += coefficient * rising * power;
        let k = index as u32 + 1;
        rising *= (n + 2 * k - 1) as f64 * (n + 2 * k) as f64;
        power *= square;
    }
    sum + inverse_power(scale, x, n - 1) * tail
}

fn digamma(mut x: f64) -> f64 {
    let mut removed = 0.;
    while x < 32. {
        removed += 1. / x;
        x += 1.;
    }
    let inverse = 1. / x;
    let square = inverse * inverse;
    let mut power = square;
    let mut factorial = 1.;
    let mut series = 0.;
    for (index, coefficient) in BERNOULLI.into_iter().enumerate() {
        // B_(2k)/(2k) = [B_(2k)/(2k)!] * (2k-1)!.
        series += coefficient * factorial * power;
        let k = index as u32 + 1;
        factorial *= (2 * k) as f64 * (2 * k + 1) as f64;
        power *= square;
    }
    libm::log(x) - 0.5 * inverse - series - removed
}

fn signed(value: f64, degree: u32) -> f64 {
    if degree % 2 == 0 { value } else { -value }
}

/// Gamma(x) on x>0. NaN/nonpositive inputs return NaN; +infinity and positive
/// overflow return +infinity. Negative-real reflection is outside this domain.
pub fn gamma_f64(x: f64) -> f64 {
    if !(x > 0.) {
        f64::NAN
    } else if x == f64::INFINITY {
        x
    } else {
        super::full::gamma_f64(x)
    }
}
/// F32 counterpart of gamma_f64, using the local libm-derived F32 Gamma leaf.
pub fn gamma_f32(x: f32) -> f32 {
    if !(x > 0.) {
        f32::NAN
    } else if x == f32::INFINITY {
        x
    } else {
        super::full::gamma_f32(x)
    }
}

/// Ordinary coefficient (d^order log Gamma(x))/order!, for x>0 and order<=16.
/// Invalid domains/orders return NaN. At +infinity, orders 0/1 return +infinity
/// and higher orders return alternating signed zeros; ordinary underflow and
/// overflow are preserved.
pub fn log_gamma_coefficient_f64(x: f64, order: u32) -> f64 {
    if !(x > 0.) || order > MAX_FLOAT_GAMMA_ORDER {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return if order < 2 { x } else { signed(0., order) };
    }
    match order {
        0 => libm::lgamma(x),
        1 => digamma(x),
        _ => signed(scaled_hurwitz(x, order, 1. / order as f64), order),
    }
}
/// F32 log-Gamma value uses libm's F32 leaf. Derivative coefficients use the
/// F64 evaluator and are rounded once to F32, without decimal conversion.
pub fn log_gamma_coefficient_f32(x: f32, order: u32) -> f32 {
    if !(x > 0.) || order > MAX_FLOAT_GAMMA_ORDER {
        return f32::NAN;
    }
    if order == 0 {
        return if x == f32::INFINITY { x } else { libm::lgammaf(x) };
    }
    log_gamma_coefficient_f64(f64::from(x), order) as f32
}

/// Order-th derivative of digamma(x), for x>0 and order<16. Uses its own
/// factorial scaling before inverse powers, so a representable derivative
/// survives even when the corresponding normalized log-Gamma coefficient does
/// not. Invalid domains/orders return NaN. At +infinity order zero is +infinity;
/// positive orders return +0 for odd orders and -0 for even orders.
pub fn polygamma_f64(x: f64, order: u32) -> f64 {
    if !(x > 0.) || order >= MAX_FLOAT_GAMMA_ORDER {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return if order == 0 { x } else { signed(0., order + 1) };
    }
    if order == 0 {
        return digamma(x);
    }
    let mut factorial = 1.;
    for factor in 2..=order {
        factorial *= factor as f64;
    }
    signed(scaled_hurwitz(x, order + 1, factorial), order + 1)
}
/// F32 polygamma with F64 working arithmetic and one final F32 rounding.
pub fn polygamma_f32(x: f32, order: u32) -> f32 {
    polygamma_f64(f64::from(x), order) as f32
}
