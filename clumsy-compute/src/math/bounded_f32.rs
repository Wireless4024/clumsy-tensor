// Copyright Naoki Shibata and contributors 2010 - 2025.
// Distributed under the Boost Software License, Version 1.0; see LICENSE-sleef.txt.
// Bounded scalar adaptations of SLEEF xexpf and XSINCOSF_U1 (FMA branch).
// https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimdsp.c
// Supporting formulas/constants: src/common/{df.h,misc.h} at the same commit.
#![allow(clippy::excessive_precision, clippy::approx_constant)]
// Shared by full/accurate callers. Bounded inputs alone do not permit
// reassociation; the documented error bounds assume the algebraic opt-in is Off.
use super::constants;
use core::f32::math::{
    mul_add as fma,
    round_ties_even,
};

/// Exponential for finite `x` in `[-87, 88]`, with a one-output-ULP target.
/// No domain check, assertion, clamping, or full-domain fallback is performed.
/// Outside this range the numerical result is unspecified. This is not a
/// memory-safety precondition. Use `exp_f32` when the range is not established.
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
pub fn exp_f32_bounded(x: f32) -> f32 {
    // The declared finite domain keeps the rounded exponent inside i32. CUDA's
    // direct ties-to-even conversion avoids the general Rust cast's saturation
    // and NaN guards without changing the exponent or the polynomial.
    #[cfg(clumsy_cuda)]
    let q = unsafe { clumsy_gpu_intrinsics::nvvm::f2i_rn(x * constants::LOG2_E_F32) as i32 };
    #[cfg(not(clumsy_cuda))]
    let q = round_ties_even(x * constants::LOG2_E_F32) as i32;
    let r = fma(q as f32, -constants::LN2_HI_F32, x);
    let r = fma(q as f32, -constants::LN2_LO_F32, r);
    let p = fma(0.000198527617612853646278381, r, 0.00139304355252534151077271);
    let p = fma(p, r, 0.00833336077630519866943359);
    let p = fma(p, r, 0.0416664853692054748535156);
    let p = fma(p, r, 0.166666671633720397949219);
    let p = fma(p, r, 0.5);
    let p = 1.0 + fma(r * r, p, r);
    // In this domain q is in [-126,127] and the result is normal. One exact
    // power-of-two scale suffices; SLEEF's split is needed for wider tails.
    p * f32::from_bits((q.wrapping_add(127) as u32) << 23)
}
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
fn two_sum(a: f32, b: f32) -> (f32, f32) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
fn add_small(a: (f32, f32), b: f32) -> (f32, f32) {
    let s = a.0 + b;
    (s, ((a.0 - s) + b) + a.1)
}

/// Sine/cosine in radians for finite `abs(x) < 125`, including signed zeros.
/// One-output-ULP target, F32 arithmetic only. No domain check or fallback.
/// Outside the documented domain the numerical result is unspecified.
/// This is a numerical precondition, not a Rust memory-safety precondition.
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
pub fn sin_cos_f32_bounded(x: f32) -> (f32, f32) {
    let tiny = x.abs() < f32::from_bits(0x3980_0000);
    let u = round_ties_even(x * constants::FRAC_2_PI_F32);
    let q = u as i32;
    let (pi_hi, pi_mid, pi_lo) = constants::PI_REDUCTION_F32;
    let v = fma(u, -pi_hi * 0.5, x);
    let s = two_sum(v, u * (-pi_mid * 0.5));
    let t = add_small(s, u * (-pi_lo * 0.5));
    let product = t.0 * t.1;
    let square = fma(t.0, t.0, product + product);
    let p = fma(-0.000195169282960705459117889, square, 0.00833215750753879547119141);
    let p = fma(p, square, -0.166666537523269653320312);
    let sine = add_small(t, p * (square * t.0));
    let sine = sine.0 + sine.1;
    let p = fma(-2.71811842367242206819355e-7, square, 2.47990446951007470488548e-5);
    let p = fma(p, square, -0.00138888787478208541870117);
    let p = fma(p, square, 0.0416666641831398010253906);
    let p = fma(p, square, -0.5);
    let product = square * p;
    let sum = 1.0 + product;
    let cosine = sum + (((1.0 - sum) + product) + fma(square, p, -product));
    // Swaps and sign-bit toggles expose predication instead of four divergent
    // quadrants. The tiny-value selection preserves signed zero and subnormals.
    let s = if q & 1 == 0 { sine } else { cosine };
    let c = if q & 1 == 0 { cosine } else { sine };
    let s = f32::from_bits(s.to_bits() ^ ((q as u32 & 2) << 30));
    let c = f32::from_bits(c.to_bits() ^ (((q + 1) as u32 & 2) << 30));
    (if tiny { x } else { s }, if tiny { 1.0 } else { c })
}

/// Sine for finite `abs(x) < 125`; see [`sin_cos_f32_bounded`].
#[inline(always)]
pub fn sin_f32_bounded(x: f32) -> f32 {
    sin_cos_f32_bounded(x).0
}
/// Cosine for finite `abs(x) < 125`; see [`sin_cos_f32_bounded`].
#[inline(always)]
pub fn cos_f32_bounded(x: f32) -> f32 {
    sin_cos_f32_bounded(x).1
}

// Private to the bounded activations: denominator is finite in [1,2] and the
// numerator is finite with magnitude <=87. A reciprocal seed plus an FMA
// residual correction avoids general division's exceptional-range machinery.
// FTZ affects only the reciprocal of the NORMAL denominator; numerator and
// result arithmetic still preserve subnormals. Not a correctly-rounded Div API.
// https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-rcp
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
fn activation_divide(numerator: f32, denominator: f32) -> f32 {
    #[cfg(clumsy_cuda)]
    {
        let reciprocal = unsafe { clumsy_gpu_intrinsics::nvvm::rcp_approx_ftz_f(denominator) };
        let quotient = numerator * reciprocal;
        // A zero residual can otherwise turn -0 into +0 in the final FMA.
        fma(reciprocal, fma(-quotient, denominator, numerator), quotient).copysign(numerator)
    }
    #[cfg(not(clumsy_cuda))]
    {
        numerator / denominator
    }
}

/// Logistic sigmoid for finite `abs(x) <= 87`, two-output-ULP target.
/// No range check or fallback. Outside this domain the result is unspecified.
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
pub fn sigmoid_f32_bounded(x: f32) -> f32 {
    let t = exp_f32_bounded(-x.abs());
    activation_divide(if x >= 0. { 1.0 } else { t }, 1.0 + t)
}

/// SiLU for finite `abs(x) <= 87`, three-output-ULP target.
/// No range check or exponential-tail fallback. Signed zeros and tiny positive
/// outputs follow the full-domain operation. Outside the domain is unspecified.
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
pub fn silu_f32_bounded(x: f32) -> f32 {
    let t = exp_f32_bounded(-x.abs());
    let result = activation_divide(if x >= 0. { x } else { x * t }, 1.0 + t);
    if result == 0. && x > 0. {
        f32::from_bits(1)
    } else {
        result
    }
}
