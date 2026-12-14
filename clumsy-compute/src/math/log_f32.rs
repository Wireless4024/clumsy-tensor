// Copyright Naoki Shibata and contributors 2010 - 2025.
// Distributed under the Boost Software License, Version 1.0; see LICENSE-sleef.txt.
// Scalar adaptation of SLEEF xlogf, with integer reduction for normal unit inputs.
// https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimdsp.c
use core::f32::math::mul_add;

/// Logarithm for RNG's normal inputs in [2^-33, 1].
/// Reduction keeps m in [0.75, 1.5), with an exact m-1 near one. Unlike raw
/// lg2.approx, this does not lose the tiny logarithm that Box-Muller needs there.
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
pub(crate) fn log_f32_unit(value: f32) -> f32 {
    let bits = value.to_bits();
    let exponent = ((bits + 0x0040_0000) >> 23) as i32 - 127;
    let m = f32::from_bits(bits.wrapping_sub((exponent as u32) << 23));
    let x = crate::Division::div_approx(m - 1.0, m + 1.0);
    let z = x * x;
    let t = mul_add(0.239_282_85, z, 0.285_182_12);
    let t = mul_add(t, z, 0.400_005_88);
    let t = mul_add(t, z, 0.666_666_7);
    let t = mul_add(t, z, 2.0);
    mul_add(x, t, super::constants::LN_2_F32 * exponent as f32)
}
