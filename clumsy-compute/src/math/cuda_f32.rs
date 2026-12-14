// Copyright Naoki Shibata and contributors 2010 - 2025.
// Distributed under the Boost Software License, Version 1.0; see LICENSE-sleef.txt.
// Scalar adaptation of SLEEF xexpf (FMA branch), with the
// existing full-domain implementation outside the selected ordinary ranges.
// https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimdsp.c
// Supporting formulas/constants: src/common/{df.h,misc.h} at the same commit.
#![allow(clippy::excessive_precision, clippy::approx_constant)]
use super::exp_f32_bounded;
use core::f32::math::mul_add as fma;

/// Full-domain F32 exponential. The bounded core is separately callable.
#[inline(always)]
pub fn exp_f32(x: f32) -> f32 {
    if (-87.0..=88.0).contains(&x) {
        exp_f32_bounded(x)
    } else {
        exp_tail(x)
    }
}

/// Full-domain F32 sine, one-output-ULP target, signed zeros and no FTZ.
#[inline(always)]
pub fn sin_f32(x: f32) -> f32 {
    if x.abs() < 125.0 {
        trig_bounded::<false>(x)
    } else {
        sin_tail(x)
    }
}
/// Full-domain F32 cosine under the same contract as sin_f32.
#[inline(always)]
pub fn cos_f32(x: f32) -> f32 {
    if x.abs() < 125.0 {
        trig_bounded::<true>(x)
    } else {
        cos_tail(x)
    }
}

// Copyright (c) 2022, Norbert Juffa. All rights reserved.
// Distributed under the two-clause BSD license; see LICENSE-juffa.txt.
// Adapted from the FMA reduction and sinf_poly/cosf_poly in:
// https://forums.developer.nvidia.com/t/accuracy-optimized-implementation-of-tanf-without-performance-impact/219720
// The bias preserves the rounded quadrant in its low bits for abs(x)<125.
// Selecting coefficients evaluates only the requested result, without a
// divergent polynomial branch or a sine/cosine pair. Tiny inputs retain the
// original signed-zero/subnormal rule; full-domain tails are unchanged.
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
fn trig_bounded<const COS: bool>(x: f32) -> f32 {
    let j = fma(x, 6.36619747e-1, 12582912.0);
    let u = j - 12582912.0;
    let q = j.to_bits().wrapping_add(COS as u32);
    let r = fma(u, -1.57079601e0, x);
    let r = fma(u, -3.13916473e-7, r);
    let r = fma(u, -5.39030253e-15, r);
    let s = r * r;
    let cosine = q & 1 != 0;
    let p = fma(
        if cosine { 2.44677067e-5 } else { 2.86567956e-6 },
        s,
        if cosine { -1.38877297e-3 } else { -1.98559923e-4 },
    );
    let p = fma(p, s, if cosine { 4.16666567e-2 } else { 8.33338592e-3 });
    let p = fma(p, s, if cosine { -0.5 } else { -1.66666672e-1 });
    let y = fma(p, if cosine { s } else { fma(r, s, 0.0) }, if cosine { 1.0 } else { r });
    let y = f32::from_bits(y.to_bits() ^ ((q & 2) << 30));
    if x.abs() < f32::from_bits(0x3980_0000) {
        if COS { 1.0 } else { x }
    } else {
        y
    }
}

#[cold]
#[inline(never)]
fn exp_tail(x: f32) -> f32 {
    super::full::exp_f32(x)
}
#[cold]
#[inline(never)]
fn sin_tail(x: f32) -> f32 {
    super::full::sin_f32(x)
}
#[cold]
#[inline(never)]
fn cos_tail(x: f32) -> f32 {
    super::full::cos_f32(x)
}

/// Candle/libm Tanh arithmetic with a shared Expm1 call across input regions.
/// This factors control flow only; thresholds and returned-value expressions
/// are from full/tanhf.rs under the retained LICENSE-libm.txt.
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
pub fn tanh_f32(x: f32) -> f32 {
    let bits = x.to_bits() & 0x7fff_ffff;
    let a = f32::from_bits(bits);
    if bits < 0x0080_0000 {
        return x;
    }
    if bits > 0x4120_0000 {
        return (1.0 + 0.0 / a).copysign(x);
    }
    let negative = bits <= 0x3e82_c578;
    let t = super::full::expm1_f32(if negative { -2.0 * a } else { 2.0 * a });
    let y = if bits > 0x3f0c_9f54 {
        1.0 - 2.0 / (t + 2.0)
    } else {
        (if negative { -t } else { t }) / (t + 2.0)
    };
    y.copysign(x)
}
