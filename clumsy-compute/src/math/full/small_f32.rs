// Reduction remains F64/double-double; only polynomial evaluation is F32.
// Degree-11 sin and degree-10 cos Taylor polynomials on [-pi/4, pi/4].
// Exact-arithmetic truncation bounds are (pi/4)^13/13! < 7e-12 and
// (pi/4)^12/12! < 1.2e-10. These are not floating-point total-error bounds;
// coefficient rounding, evaluation and reduction still require reference checks.
use crate::math::constants::{
    COS_TAYLOR_F32 as C,
    SIN_TAYLOR_F32 as S,
};
use core::f32::math::mul_add as fma;

#[inline(always)]
pub fn sin_cos(value: f64, tail: f64) -> (f32, f32) {
    let x = value as f32;
    // Retain the input-rounding residual rather than treating a narrowed
    // remainder as exact, especially near output rounding boundaries.
    let dx = ((value - x as f64) + tail) as f32;
    let z = x * x;
    let square_tail = fma(x, x, -z);
    let sp = fma(z, S[4], S[3]);
    let sp = fma(z, sp, S[2]);
    let sp = fma(z, sp, S[1]);
    let sp = fma(z, sp, S[0]);
    let cp = fma(z, C[4], C[3]);
    let cp = fma(z, cp, C[2]);
    let cp = fma(z, cp, C[1]);
    let cp = fma(z, cp, C[0]);
    let c0 = fma(z, cp, 1.0);
    let s = x + fma(x * z, sp, dx * c0);
    // Correct the leading square error and the input residual before the final
    // addition, so neither small correction is independently rounded away at 1.
    let correction = fma(-dx, s, -0.5 * square_tail);
    let c = 1.0 + fma(z, cp, correction);
    (s, c)
}
