// Copyright Naoki Shibata and contributors 2010 - 2025.
// Distributed under the Boost Software License, Version 1.0.
// See LICENSE-sleef.txt in this directory.
// Scalar adaptation of SLEEF XSINCOSPI_U35 with bounded half-turn reduction.
// https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimddp.c
#![allow(clippy::excessive_precision, clippy::approx_constant)]
use core::f64::math::mul_add;

/// Sine and cosine of pi times a finite input in [-1, 1]. RNG supplies this
/// bound; exact half-turn reduction avoids a general radian reducer.
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
pub fn sin_cos_pi_f64_bounded(a: f64) -> (f64, f64) {
    let quadrant = if a > 0.75 {
        2
    } else if a > 0.25 {
        1
    } else if a < -0.75 {
        -2
    } else if a < -0.25 {
        -1
    } else {
        0
    };
    let t = (a - quadrant as f64 * 0.5) * 4.0;
    let z = t * t;
    let s = mul_add(0.6880638894766060136e-11, z, -0.1757159564542310199e-8);
    let s = mul_add(s, z, 0.3133616327257867311e-6);
    let s = mul_add(s, z, -0.3657620416388486452e-4);
    let s = mul_add(s, z, 0.2490394570189932103e-2);
    let s = mul_add(s, z, -0.8074551218828056320e-1);
    let s = t * mul_add(s, z, super::constants::FRAC_PI_4_F64);
    let c = mul_add(-0.3860141213683794352e-12, z, 0.1150057888029681415e-9);
    let c = mul_add(c, z, -0.2461136493006663553e-7);
    let c = mul_add(c, z, 0.3590860446623516713e-5);
    let c = mul_add(c, z, -0.3259918869269435942e-3);
    let c = mul_add(c, z, 0.1585434424381541169e-1);
    let c = mul_add(c, z, -0.3084251375340424373e+0);
    let c = mul_add(c, z, 1.0);
    match quadrant {
        1 => (c, -s),
        -1 => (-c, s),
        2 | -2 => (-s, -c),
        _ => (s, c),
    }
}
