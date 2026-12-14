// Copyright Naoki Shibata and contributors 2010 - 2025.
// Distributed under the Boost Software License, Version 1.0.
// See LICENSE-sleef.txt in this directory.
// Scalar adaptation of SLEEF xlog; retain its fused Estrin evaluation order.
// https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimddp.c
use core::f64::math::mul_add;

/// Natural logarithm for RNG's finite radial inputs in [2^-65, 1]. Integer
/// reduction gives m in [0.75, 1.5); m - 1 is exact near one.
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
pub(crate) fn log_f64_unit(value: f64) -> f64 {
    let bits = value.to_bits();
    let exponent = ((bits + 0x0008_0000_0000_0000) >> 52) as i32 - 1023;
    let m = f64::from_bits(bits.wrapping_sub((exponent as u64) << 52));
    let x = (m - 1.0) / (m + 1.0);
    let x2 = x * x;
    let x4 = x2 * x2;
    let x8 = x4 * x4;
    let high = mul_add(
        x4,
        0.153_487_338_491_425_07,
        mul_add(x2, 0.152_519_917_006_351_95, 0.181_863_266_251_982_99),
    );
    let low = mul_add(
        x4,
        mul_add(x2, 0.222_221_366_518_767_37, 0.285_714_294_746_548),
        mul_add(x2, 0.399_999_999_950_799_6, 0.666_666_666_666_777_9),
    );
    let t = mul_add(x8, high, low);
    let base = mul_add(x, 2.0, super::constants::LN_2_F64 * exponent as f64);
    mul_add(x * x2, t, base)
}
