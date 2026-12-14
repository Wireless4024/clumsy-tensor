//! Independent integer half-FMA and FP8 rounding oracle for CPU and GPU qualification.
pub fn nan16(x: u16) -> bool {
    x & 0x7fff > 0x7c00
}
pub fn same16(a: u16, b: u16) {
    assert!(a == b || nan16(a) && nan16(b), "half {a:04x} != {b:04x}");
}
fn units(x: u16) -> i128 {
    let e = (x >> 10) & 31;
    let m = i128::from(x & 1023);
    let u = if e == 0 { m } else { (1024 + m) << (e - 1) };
    if x & 0x8000 != 0 { -u } else { u }
}
fn rounded(x: u128, shift: u32) -> u128 {
    let q = x >> shift;
    let mask = (1u128 << shift) - 1;
    let rest = x & mask;
    let mid = 1u128 << (shift - 1);
    q + u128::from(rest > mid || rest == mid && q & 1 != 0)
}
pub fn half_fma_reference(a: u16, b: u16, c: u16, round_f32: bool) -> u16 {
    let sign = (a ^ b) & 0x8000;
    let inf = |x: u16| x & 0x7fff == 0x7c00;
    let zero = |x: u16| x & 0x7fff == 0;
    if nan16(a) || nan16(b) || nan16(c) || (inf(a) && zero(b)) || (inf(b) && zero(a)) {
        return 0x7e00;
    }
    if inf(a) || inf(b) {
        return if inf(c) && ((c ^ sign) & 0x8000 != 0) {
            0x7e00
        } else {
            sign | 0x7c00
        };
    }
    if inf(c) {
        return c;
    }
    let x = units(a) * units(b) + (units(c) << 24);
    if x == 0 {
        return (a ^ b) & c & 0x8000;
    }
    let sign = if x < 0 { 0x8000 } else { 0 };
    let mut v = x.unsigned_abs();
    let top = 127 - v.leading_zeros();
    // Finite half inputs give an exact sum in units of 2^-48. Round that
    // integer to F32's 24 significant bits before the independent half rounding.
    // This range needs neither F32 subnormal nor overflow emulation.
    if round_f32 && top > 23 {
        let shift = top - 23;
        v = rounded(v, shift) << shift;
    }
    let top = 127 - v.leading_zeros();
    let mut e = top as i32 - 48;
    if e < -14 {
        return sign | rounded(v, 24) as u16;
    }
    let mut m = rounded(v, top - 10);
    if m == 2048 {
        m = 1024;
        e += 1;
    }
    if e > 15 {
        return sign | 0x7c00;
    }
    sign | (((e + 15) as u16) << 10) | (m as u16 - 1024)
}
pub fn exact_half(a: u16, b: u16, c: u16) -> u16 {
    half_fma_reference(a, b, c, false)
}
pub fn fp8_half(code: u8, e4: bool) -> u16 {
    let sign = u16::from(code & 128) << 8;
    let v = code & 127;
    if !e4 {
        return sign | (u16::from(v) << 8);
    }
    if v == 127 {
        return 0x7e00;
    }
    let e = v >> 3;
    let m = v & 7;
    if e != 0 {
        return sign | ((u16::from(e) + 8) << 10) | (u16::from(m) << 7);
    }
    if m == 0 {
        return sign;
    }
    let top = 7 - m.leading_zeros() as u16;
    sign | ((top + 6) << 10) | ((u16::from(m) << (10 - top)) & 1023)
}
pub fn half_value(x: u16) -> f64 {
    if x & 0x7fff == 0x7c00 {
        return if x & 0x8000 != 0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if nan16(x) {
        return f64::NAN;
    }
    (units(x) as f64) * 2f64.powi(-24)
}
pub fn fp8_round(half: u16, e4: bool) -> u8 {
    if nan16(half) {
        return 127;
    }
    let sign = (half >> 8) as u8 & 128;
    let value = half_value(half).abs();
    let max = if e4 { 126 } else { 123 };
    if value >= half_value(fp8_half(max, e4)) {
        return sign | max;
    }
    let (mut low, mut high) = (0u8, max);
    while high - low > 1 {
        let m = low + (high - low) / 2;
        if half_value(fp8_half(m, e4)) <= value {
            low = m
        } else {
            high = m
        }
    }
    let a = value - half_value(fp8_half(low, e4));
    let b = half_value(fp8_half(high, e4)) - value;
    sign | if a < b || a == b && low & 1 == 0 { low } else { high }
}
pub fn same8(a: u8, b: u8, e4: bool) {
    let nan = |x: u8| if e4 { x & 127 == 127 } else { x & 127 > 124 };
    assert!(a == b || nan(a) && nan(b), "fp8 {a:02x}!={b:02x}");
}

/// Independent FP8 nearest/even encoding of an already-rounded F32 value.
/// Searching the representable code points avoids the production converter.
pub fn fp8_from_f32(value: f32, e4: bool) -> u8 {
    if value.is_nan() {
        return 127;
    }
    let sign = if value.is_sign_negative() { 128 } else { 0 };
    let value = f64::from(value).abs();
    let max = if e4 { 126 } else { 123 };
    if value >= half_value(fp8_half(max, e4)) {
        return sign | max;
    }
    let (mut low, mut high) = (0u8, max);
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if half_value(fp8_half(mid, e4)) <= value {
            low = mid;
        } else {
            high = mid;
        }
    }
    let a = value - half_value(fp8_half(low, e4));
    let b = half_value(fp8_half(high, e4)) - value;
    sign | if a < b || a == b && low & 1 == 0 { low } else { high }
}
/// FP8 products are exact in F64. The F64 sum retains the bits needed to round
/// these low-significand inputs to F32, before independent FP8 encoding.
pub fn fp8_fma(a: u8, b: u8, c: u8, e4: bool, native_half: bool) -> u8 {
    let [a, b, c] = [a, b, c].map(|x| fp8_half(x, e4));
    if native_half {
        return fp8_round(exact_half(a, b, c), e4);
    }
    let value = |x: u16| {
        if x & 0x7fff == 0 {
            if x & 0x8000 != 0 { -0.0 } else { 0.0 }
        } else {
            half_value(x)
        }
    };
    fp8_from_f32((value(a) * value(b) + value(c)) as f32, e4)
}
