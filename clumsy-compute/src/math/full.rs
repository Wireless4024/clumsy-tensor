//! Full-domain scalar math and pinned libm adapters for F32/F64.
//!
//! Sine/cosine finite inputs target at most one ULP from the nearest-even reference result.
//! Sine preserves signed zero; cosine returns one for either zero. Infinities
//! and NaNs return a quiet NaN, with no payload or sign preservation guarantee.
//! Subnormal inputs are not flushed. Arithmetic assumes round-to-nearest-even;
//! floating exception flags are not part of this interface.
//!
//! Both precisions use scalar F64 range reduction with an exact streaming
//! fixed-point fallback. F32 uses F32 FMA polynomials and remainder corrections;
//! F64 uses the libm 0.2.15 small-angle polynomials. No hardware approximate
//! trig instruction or policy-dependent behavior is used.

mod k_cos;
mod k_sin;
mod medium;
mod small_f32;

// These adapters keep libm's result arithmetic but omit discarded exception-forcing
// evaluations, which allocate CUDA local memory. See math/full/README.md.
#[cfg(not(clumsy_cuda))]
use libm::floor;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
use libm::pow;
use libm::{
    fabs,
    scalbn,
    scalbnf,
};
macro_rules! i {
    ($array:expr, $index:expr) => {
        unsafe { *$array.get_unchecked($index) }
    };
    ($array:expr, $index:expr, =, $rhs:expr) => {
        unsafe { *$array.get_unchecked_mut($index) = $rhs }
    };
    ($array:expr, $index:expr, +=, $rhs:expr) => {
        unsafe { *$array.get_unchecked_mut($index) += $rhs }
    };
    ($array:expr, $index:expr, -=, $rhs:expr) => {
        unsafe { *$array.get_unchecked_mut($index) -= $rhs }
    };
    ($array:expr, $index:expr, &=, $rhs:expr) => {
        unsafe { *$array.get_unchecked_mut($index) &= $rhs }
    };
    ($array:expr, $index:expr, ==, $rhs:expr) => {
        unsafe { *$array.get_unchecked_mut($index) == $rhs }
    };
}
mod atan;
mod atan2;
mod erf;
mod ilogb;
// Preserve donor arithmetic that produces NaN for inputs outside the domain.
#[allow(clippy::eq_op)]
mod log1pf;
use atan::atan;
pub use atan2::atan2 as atan2_f64;
pub use erf::{
    erf as erf_f64,
    erfc as erfc_f64,
};
pub use ilogb::ilogb as ilogb_f64;
pub use log1pf::log1pf as log1p_f32;
#[cfg(not(clumsy_cuda))]
mod exp2f;
#[cfg(not(clumsy_cuda))]
pub use exp2f::exp2f as exp2_f32;
#[cfg(not(clumsy_cuda))]
mod k_cosf;
#[cfg(not(clumsy_cuda))]
mod k_sinf;
#[cfg(not(clumsy_cuda))]
// Keep the donor's paired signed and unsigned range-reduction counters.
#[allow(clippy::explicit_counter_loop)]
mod rem_pio2_large;
#[cfg(not(clumsy_cuda))]
#[allow(clippy::eq_op)]
mod rem_pio2f;
#[cfg(not(clumsy_cuda))]
#[allow(clippy::eq_op)]
mod sincosf;
#[cfg(not(clumsy_cuda))]
pub use sincosf::sincosf as sincos_f32;
#[cfg(not(clumsy_cuda))]
use {
    k_cosf::k_cosf,
    k_sinf::k_sinf,
    rem_pio2_large::rem_pio2_large,
    rem_pio2f::rem_pio2f,
};
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
// Keep the donor's exceptional results and bounded integer reduction unchanged.
#[allow(clippy::eq_op, clippy::zero_divided_by_zero, clippy::manual_div_ceil)]
mod tgamma;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
mod tgammaf;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
use {
    k_cos::k_cos,
    k_sin::k_sin,
    tgamma::tgamma,
};
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub use {
    tgamma::tgamma as gamma_f64,
    tgammaf::tgammaf as gamma_f32,
};

#[inline]
fn get_high_word(x: f64) -> u32 {
    (x.to_bits() >> 32) as u32
}
#[inline]
fn with_set_low_word(f: f64, lo: u32) -> f64 {
    let mut tmp = f.to_bits();
    tmp &= 0xffffffff_00000000;
    tmp |= lo as u64;
    f64::from_bits(tmp)
}
#[allow(unexpected_cfgs)]
mod exp;
#[allow(unexpected_cfgs)]
mod expf;
pub use exp::exp as exp_f64;
use exp::exp;
pub use expf::expf as exp_f32;
// Keep Erf/Erfc's internal exponentials on the same exception-free adapters.
#[allow(unexpected_cfgs, clippy::needless_return)]
mod erff;
pub use erff::{
    erfcf as erfc_f32,
    erff as erf_f32,
};
#[allow(unexpected_cfgs)]
mod expm1;
#[allow(unexpected_cfgs)]
mod expm1f;
#[allow(unexpected_cfgs)]
mod tanh;
#[allow(unexpected_cfgs)]
#[cfg(not(clumsy_cuda))]
mod tanhf;
use expm1::expm1;
pub use expm1::expm1 as expm1_f64;
#[cfg(not(clumsy_cuda))]
use expm1f::expm1f;
pub use expm1f::expm1f as expm1_f32;
pub use tanh::tanh as tanh_f64;
#[cfg(not(clumsy_cuda))]
pub use tanhf::tanhf as tanh_f32;

#[cfg(test)]
mod software_tests;

// 1584 generated fractional bits of 2/pi, in libm 0.2.15's 24-bit digit layout.
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this software is freely
// granted, provided that this notice is preserved.
static TWO_OVER_PI: [u32; 66] = super::constants::TWO_OVER_PI_F64;

#[inline(always)]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let bp = hi - a;
    let lo = (a - (hi - bp)) + (b - bp);
    (hi, lo)
}

// Streams the base-2^24 integer product from least to most significant digit.
// Each column has at most three 24x24-bit products plus carry: u64 suffices.
// No mutable indexed array or address-taken output state is required.
#[derive(Clone, Copy)]
struct Product {
    m0: u64,
    m1: u64,
    m2: u64,
    previous: u64,
    previous2: u64,
    carry: u64,
}

impl Product {
    #[inline(always)]
    fn new(significand: u64) -> Self {
        Self {
            m0: significand & 0xffffff,
            m1: (significand >> 24) & 0xffffff,
            m2: significand >> 48,
            previous: 0,
            previous2: 0,
            carry: 0,
        }
    }

    #[inline(always)]
    fn next(self, column: usize) -> (Self, u32) {
        let constant = if column < 66 {
            TWO_OVER_PI[65 - column] as u64
        } else {
            0
        };
        let product = self.m0 * constant + self.m1 * self.previous + self.m2 * self.previous2 + self.carry;
        (
            Self {
                previous: constant,
                previous2: self.previous,
                carry: product >> 24,
                ..self
            },
            (product & 0xffffff) as u32,
        )
    }
}

// The fallback receives positive finite x greater than pi/4.
// x*(2/pi) = significand*floor((2/pi)*2^1584)*2^-shift plus a positive error
// below 2^-560 even at the largest finite F64. Fixed-point multiplication is
// exact; independent numerical tests also cover table truncation and
// double-double rounding near represented quadrant boundaries.
#[inline(always)]
fn reduce(x: f64) -> (u32, f64, f64) {
    if x.to_bits() <= super::constants::FRAC_PI_4_F64.to_bits() {
        return (0, x, 0.0);
    }
    if x.to_bits() < medium::LIMIT_BITS {
        return medium::reduce(x);
    }
    let bits = x.to_bits();
    let significand = (bits & 0x000fffffffffffff) | 0x0010000000000000;
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let shift = 1584 + 52 - exponent;
    let mut product = Product::new(significand);
    let mut quadrant_bits = 0;
    // Quadrant/rounding consume bits shift-1 through shift+1. Higher product
    // columns cannot carry backwards into these already computed bits.
    let quadrant_columns = ((shift + 1) / 24 + 1) as usize;
    for column in 0..quadrant_columns {
        let (next, digit) = product.next(column);
        product = next;
        let position = 24 * column as i32 - (shift - 1);
        if position >= 0 && position < 3 {
            quadrant_bits |= (digit << position) & 7;
        } else if position < 0 && position > -24 {
            quadrant_bits |= (digit >> -position) & 7;
        }
    }
    let round_up = quadrant_bits & 1;
    let quadrant = ((quadrant_bits >> 1) + round_up) & 3;

    // A second pass forms the magnitude of the signed nearest-integer
    // remainder before float conversion. This avoids subtracting nearly equal
    // floats when the positive fraction is close to one.
    let mut product = Product::new(significand);
    let mut complement_carry = round_up;
    let (mut hi, mut lo) = (0.0, 0.0);
    for column in 0..69 {
        let remaining = shift - 24 * column as i32;
        if remaining <= 0 {
            break;
        }
        let width = if remaining < 24 { remaining } else { 24 };
        let mask = (1u32 << width) - 1;
        let (next, digit) = product.next(column);
        product = next;
        let mut fraction_digit = digit & mask;
        if round_up != 0 {
            let value = (fraction_digit ^ mask) + complement_carry;
            fraction_digit = value & mask;
            complement_carry = value >> width;
        }
        let (sum, error) = two_sum(fraction_digit as f64, hi);
        let (sum, error) = two_sum(sum, error + lo);
        let scale = f64::from_bits(((1023 - width) as u64) << 52);
        hi = sum * scale;
        lo = error * scale;
    }
    if round_up != 0 {
        hi = -hi;
        lo = -lo;
    }
    let (pi_over_two, pi_over_two_tail) = super::constants::FRAC_PI_2_F64;
    let value = hi * pi_over_two;
    let error = core::f64::math::mul_add(hi, pi_over_two, -value) + (lo * pi_over_two + hi * pi_over_two_tail);
    let (value, tail) = two_sum(value, error);
    (quadrant, value, tail)
}

#[inline(always)]
fn sin_cos_f64(x: f64) -> (f64, f64) {
    let bits = x.to_bits();
    let magnitude = bits & 0x7fffffffffffffff;
    if magnitude >= 0x7ff0000000000000 {
        return (f64::NAN, f64::NAN);
    }
    if magnitude < 0x3e40000000000000 {
        return (x, 1.0);
    }
    let (quadrant, value, tail) = reduce(f64::from_bits(magnitude));
    let s = k_sin::k_sin(value, tail, 1);
    let c = k_cos::k_cos(value, tail);
    let (s, c) = match quadrant {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    (if bits >> 63 != 0 { -s } else { s }, c)
}

#[inline(always)]
fn sin_cos_f32(x: f32) -> (f32, f32) {
    let bits = x.to_bits();
    let magnitude = bits & 0x7fffffff;
    if magnitude >= 0x7f800000 {
        return (f32::NAN, f32::NAN);
    }
    if magnitude < 0x39800000 {
        return (x, 1.0);
    }
    let (quadrant, value, tail) = reduce(f32::from_bits(magnitude) as f64);
    let (s, c) = small_f32::sin_cos(value, tail);
    let (s, c) = match quadrant {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    (if bits >> 31 != 0 { -s } else { s }, c)
}

/// Sine in radians under the module's numerical contract.
#[inline(always)]
pub fn sin_f32(x: f32) -> f32 {
    sin_cos_f32(x).0
}

/// Cosine in radians under the module's numerical contract.
#[inline(always)]
pub fn cos_f32(x: f32) -> f32 {
    sin_cos_f32(x).1
}

/// Sine in radians under the module's numerical contract.
#[inline(always)]
pub fn sin_f64(x: f64) -> f64 {
    sin_cos_f64(x).0
}

/// Cosine in radians under the module's numerical contract.
#[inline(always)]
pub fn cos_f64(x: f64) -> f64 {
    sin_cos_f64(x).1
}
