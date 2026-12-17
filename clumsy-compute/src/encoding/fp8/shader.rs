//! A shader may replace `x / 448` with `x * (1 / 448)`. Even one ULP
//! changes the stored scale or which side of an FP8 tie a code lands on.
//! It can also flush a subnormal decode scale before multiplying it by a
//! large code, losing a normal result. Keep these repairs local to the codec.

// Shift the sign out here and in `parts`. Masking the exponent or sign
// instead lets LLVM form FAbs and reuse its flushed subnormal for division.
#[inline(always)]
pub(super) fn finite_input(value: f32) -> bool {
    value.to_bits() << 1 < 0xff00_0000
}

/// Split a nonzero finite magnitude into a 24-bit significand and biased exponent.
#[inline(always)]
fn parts(bits: u32) -> (u32, i32) {
    let magnitude = bits << 1;
    let exponent = (magnitude >> 24) as i32;
    let shift = if exponent == 0 {
        magnitude.leading_zeros() - 7
    } else {
        0
    };
    let fraction = (bits << shift) & 0x7f_ffff;
    (fraction | 0x80_0000, exponent.max(1) - shift as i32)
}

/// Round a finite value divided by a positive finite scale to nearest-even.
#[inline(always)]
pub(super) fn scale_div(value: f32, divisor: f32) -> f32 {
    let sign = value.to_bits() & 0x8000_0000;
    let denominator = divisor.to_bits();
    if !finite_input(value) || denominator == 0 || denominator >= 0x7f80_0000 {
        // Grid fitting also visits invalid cells before publishing status.
        return value / divisor;
    }
    if value.to_bits() << 1 == 0 {
        return value;
    }
    let (a, ea) = parts(value.to_bits());
    let (b, eb) = parts(denominator);
    let normalize = u32::from(a < b);
    let exponent = ea - eb - normalize as i32;
    // The normalized quotient is in [1, 2). Each remainder fits 24 bits,
    // so three U32 steps give 23 fraction bits and one rounding bit.
    let mut quotient = 1u32;
    let mut remainder = (a << normalize) - b;
    for _ in 0..3 {
        let dividend = remainder << 8;
        quotient = (quotient << 8) | (dividend / b);
        remainder = dividend % b;
    }
    rounded(sign, exponent, quotient, remainder != 0)
}

/// Reconstruct one E4M3FN or E5M2 value with its F32 decode scale.
#[inline(always)]
pub(super) fn decode_value(value: f32, scale: f32) -> f32 {
    // The smallest nonzero FP8 magnitude is 2^-16. At scales >= 2^-110
    // neither the scale nor a nonzero product can be subnormal.
    if scale.to_bits() == 0 || scale.to_bits() >= (17 << 23) {
        return value * scale;
    }
    if value == 0. || !finite_input(value) {
        return value;
    }
    let (a, ea) = parts(value.to_bits());
    let (b, eb) = parts(scale.to_bits());
    // Four significant bits suffice even for E4M3FN, so this product
    // fits exactly in 27 or 28 bits, including the leading one.
    let product = (a >> 20) * b;
    let carry = product >> 27;
    let shift = 2 + carry;
    rounded(
        value.to_bits() & 0x8000_0000,
        ea + eb - 254 + carry as i32,
        product >> shift,
        product & ((1 << shift) - 1) != 0,
    )
}

/// Round a normalized 25-bit significand (including one guard bit) once,
/// even when the result is subnormal. Adding the leading bit to the
/// exponent field lets a rounding carry advance the exponent too.
#[inline(always)]
fn rounded(sign: u32, exponent: i32, significand: u32, sticky: bool) -> f32 {
    if exponent < -150 {
        return f32::from_bits(sign);
    }
    let shift = (-126 - exponent).max(0) as u32;
    let sticky = sticky || significand & ((1 << shift) - 1) != 0;
    let bits = significand >> shift;
    let round_up = bits & 1 != 0 && (sticky || bits & 2 != 0);
    let base = ((exponent + 126).max(0) as u32) << 23;
    // Clamp the integer magnitude before the bitcast: WGSL cannot
    // represent an infinite floating-point literal.
    let magnitude = base + (bits >> 1) + u32::from(round_up);
    f32::from_bits(sign | magnitude.min(f32::INFINITY.to_bits()))
}

#[test]
fn fp8_shader_decode_preserves_tiny_scales() {
    for code in 0..=255 {
        for value in [
            crate::F8E4M3FN::from_bits(code).to_f32(),
            crate::F8E5M2::from_bits(code).to_f32(),
        ] {
            for scale in [
                f32::from_bits(1),
                1e-37 / 448.,
                f32::MIN_POSITIVE,
                f32::from_bits((17 << 23) - 1),
            ] {
                let got = decode_value(value, scale);
                if value.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), (value * scale).to_bits(), "{value:e} * {scale:e}");
                }
            }
        }
    }
}

#[test]
fn fp8_shader_division_matches_f32_at_scale_and_underflow_boundaries() {
    let values = [
        0.,
        -0.,
        1.,
        2.,
        -1.0625,
        36.,
        96.,
        163.,
        448.,
        57344.,
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(0x7f_ffff),
        f32::from_bits(1),
        f32::from_bits(3),
    ];
    for a in values {
        for b in values.into_iter().filter(|&b| b > 0.) {
            assert_eq!(scale_div(a, b).to_bits(), (a / b).to_bits(), "{a:e} / {b:e}");
        }
    }
}
