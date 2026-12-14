//! Portable, allocation-free floating representations and explicit conversions.
//!
//! The bit encodings follow ONNX FP8 and the Open Compute MX formats:
//! <https://onnx.ai/onnx/technical/float8.html>
//! <https://github.com/jax-ml/ml_dtypes#specifications-of-implemented-floating-point-formats>
//! No target-specific arithmetic, implicit promotion or kernel support is implied.

use core::cmp::Ordering;

const IEEE: u8 = 0;
const FINITE_NAN: u8 = 1;

// Parameters are compile-time constants; no format descriptor is carried by a value.
pub(crate) struct Binary<const E: u32, const M: u32, const B: i32, const K: u8>;
impl<const E: u32, const M: u32, const B: i32, const K: u8> Binary<E, M, B, K> {
    const SIGN: u16 = 1 << (E + M);
    const MAGNITUDE: u16 = Self::SIGN - 1;
    const EXPONENT: u16 = (1 << E) - 1;
    const FRACTION: u16 = (1 << M) - 1;
    const MAX: u16 = if K == IEEE {
        ((Self::EXPONENT - 1) << M) | Self::FRACTION
    } else {
        Self::MAGNITUDE - 1
    };
    const NAN: u16 = if K == FINITE_NAN {
        Self::MAGNITUDE
    } else {
        (Self::EXPONENT << M) | (1 << (M - 1))
    };

    #[inline]
    const fn is_nan(bits: u16) -> bool {
        if K == FINITE_NAN {
            bits & Self::MAGNITUDE == Self::MAGNITUDE
        } else {
            bits & Self::MAGNITUDE > Self::EXPONENT << M
        }
    }

    #[inline]
    #[cfg_attr(
        clumsy_cuda,
        allow(dead_code, reason = "native device conversions can leave this portable leaf unused")
    )]
    pub(crate) fn decode(bits: u16) -> f32 {
        let sign = u32::from(bits & Self::SIGN) << (31 - E - M);
        let exponent = (bits >> M) & Self::EXPONENT;
        let fraction = bits & Self::FRACTION;
        if Self::is_nan(bits) {
            return f32::from_bits(sign | 0x7fc0_0000);
        }
        if K == IEEE && exponent == Self::EXPONENT {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        let (significand, power) = if exponent == 0 {
            (u32::from(fraction), 1 - B - M as i32)
        } else {
            (u32::from(fraction) | (1 << M), i32::from(exponent) - B - M as i32)
        };
        if significand == 0 {
            return f32::from_bits(sign);
        }
        let top = 31 - significand.leading_zeros();
        let exponent = power + top as i32;
        let magnitude = if exponent >= -126 {
            (((exponent + 127) as u32) << 23) | ((significand << (23 - top)) & 0x007f_ffff)
        } else {
            // Scale the significand to F32's 2^-149 subnormal units.
            significand << (power + 149)
        };
        f32::from_bits(sign | magnitude)
    }

    #[inline]
    fn finish(sign: u16, code: u64, saturate: bool) -> u16 {
        if code > u64::from(Self::MAX) {
            return if saturate {
                sign | Self::MAX
            } else if K == IEEE {
                sign | (Self::EXPONENT << M)
            } else {
                sign | Self::NAN
            };
        }
        sign | code as u16
    }

    // Quantize an exact source significand, rather than narrowing F64 through F32.
    #[inline]
    fn finite(sign: u16, exponent: i32, significand: u64, source_fraction: u32, saturate: bool) -> u16 {
        let target_exponent = exponent + B;
        let code = if target_exponent <= 0 {
            round_right(significand, source_fraction - M + (1 - target_exponent) as u32)
        } else {
            (((target_exponent - 1) as u64) << M) + round_right(significand, source_fraction - M)
        };
        Self::finish(sign, code, saturate)
    }

    #[inline]
    pub(crate) fn encode32(value: f32, saturate: bool) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 31) as u16) << (E + M);
        let e = (bits >> 23) & 255;
        let fraction = bits & 0x007f_ffff;
        if e == 255 {
            if fraction != 0 {
                return sign | Self::NAN;
            }
            return Self::finish(sign, u64::MAX, saturate);
        }
        let (exponent, significand) = if e == 0 {
            (-126, fraction)
        } else {
            (e as i32 - 127, fraction | (1 << 23))
        };
        Self::finite(sign, exponent, u64::from(significand), 23, saturate)
    }

    #[inline]
    pub(crate) fn encode64(value: f64, saturate: bool) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 63) as u16) << (E + M);
        let e = (bits >> 52) & 2047;
        let fraction = bits & 0x000f_ffff_ffff_ffff;
        if e == 2047 {
            if fraction != 0 {
                return sign | Self::NAN;
            }
            return Self::finish(sign, u64::MAX, saturate);
        }
        let (exponent, significand) = if e == 0 {
            (-1022, fraction)
        } else {
            (e as i32 - 1023, fraction | (1 << 52))
        };
        Self::finite(sign, exponent, significand, 52, saturate)
    }

    #[inline]
    fn encode_integer(value: u64, negative: bool, saturate: bool) -> u16 {
        let sign = if negative { Self::SIGN } else { 0 };
        if value == 0 {
            return sign;
        }
        let top = 63 - value.leading_zeros();
        let significand = if top <= M {
            value << (M - top)
        } else {
            round_right(value, top - M)
        };
        let code = (((top as i32 + B - 1) as u64) << M) + significand;
        Self::finish(sign, code, saturate)
    }
}

#[inline]
fn round_right(value: u64, shift: u32) -> u64 {
    if shift >= 64 {
        return 0;
    }
    if shift == 0 {
        return value;
    }
    let truncated = value >> shift;
    let remainder = value & ((1u64 << shift) - 1);
    let midpoint = 1u64 << (shift - 1);
    truncated + u64::from(remainder > midpoint || (remainder == midpoint && truncated & 1 != 0))
}

macro_rules! floating_type {
    ($name:ident, $bits:ty, $e:literal, $m:literal, $bias:literal, $kind:ident, $backend:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// `from_bits`/`to_bits` preserve every encoding. Conversions to/from F32
        /// and F64 preserve NaN classification, not necessarily its sign or
        /// payload. Equality is numerical, so NaN
        /// is unequal to itself and the two signed zeros compare equal.
        #[derive(Clone, Copy, Default)]
        #[repr(transparent)]
        pub struct $name($bits);

        /// The shader argument form is the encoding's bits.
        impl crate::shader_arg::ShaderArg for $name {
            const BINDINGS: u32 = 0;
            #[inline(always)]
            unsafe fn decode<S: crate::shader_arg::ShaderArgSource>(source: &S, byte: u32, binding: u32) -> Option<Self> {
                Some(Self(unsafe { <$bits as crate::shader_arg::ShaderArg>::decode(source, byte, binding) }?))
            }
            #[inline(always)]
            fn encode<K: crate::shader_arg::ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
                crate::shader_arg::ShaderArg::encode(&self.0, sink, byte);
            }
        }

        impl $name {
            pub const ZERO: Self = Self(0);
            pub const ONE: Self = Self(($bias as $bits) << $m);
            pub const NAN: Self = Self(Binary::<$e, $m, $bias, $kind>::NAN as $bits);
            pub const MAX: Self = Self(Binary::<$e, $m, $bias, $kind>::MAX as $bits);
            pub const MIN: Self = Self((Binary::<$e, $m, $bias, $kind>::MAX
                | Binary::<$e, $m, $bias, $kind>::SIGN) as $bits);
            #[inline]
            pub const fn from_bits(bits: $bits) -> Self { Self(bits) }
            #[inline]
            pub const fn to_bits(self) -> $bits { self.0 }
            #[inline]
            pub const fn is_nan(self) -> bool { Binary::<$e, $m, $bias, $kind>::is_nan(self.0 as u16) }
            #[inline]
            pub const fn is_infinite(self) -> bool {
                $kind == IEEE && (self.0 as u16 & Binary::<$e, $m, $bias, $kind>::MAGNITUDE)
                    == Binary::<$e, $m, $bias, $kind>::EXPONENT << $m
            }
            #[inline]
            pub const fn is_finite(self) -> bool { !self.is_nan() && !self.is_infinite() }
            #[inline]
            pub fn to_f32(self) -> f32 { crate::conversion_native::$backend::to_f32(self.0 as u16) }
            #[inline]
            pub fn to_f64(self) -> f64 { self.to_f32() as f64 }
            /// Round to nearest, ties to even. Rounded overflow becomes infinity
            /// for IEEE formats, NaN for finite-only formats. A stored input's
            /// signed zero is preserved. On AMDGPU without `strict-math`, F16
            /// conversion may combine with preceding F32 arithmetic, which can
            /// change finite rounding and the sign of a zero result.
            #[inline]
            pub fn from_f32(value: f32) -> Self {
                Self(crate::conversion_native::$backend::from_f32(value, false) as $bits)
            }
            /// Direct F64 rounding; does not round through an intermediate F32.
            #[inline]
            pub fn from_f64(value: f64) -> Self {
                Self(crate::conversion_native::$backend::from_f64(value, false) as $bits)
            }
            /// Round to nearest, ties to even; clamp overflow/infinities to the
            /// signed largest finite value. NaN remains NaN.
            #[inline]
            pub fn from_f32_saturating(value: f32) -> Self {
                Self(crate::conversion_native::$backend::from_f32(value, true) as $bits)
            }
            #[inline]
            pub fn from_f64_saturating(value: f64) -> Self {
                Self(crate::conversion_native::$backend::from_f64(value, true) as $bits)
            }
            /// Round directly from integer bits; no F32/F64 double rounding.
            /// FP8 saturates overflow; F16/BF16 use IEEE overflow-to-infinity.
            #[inline]
            pub fn from_u64(value: u64) -> Self {
                Self(Binary::<$e, $m, $bias, $kind>::encode_integer(value, false, <$bits>::BITS == 8) as $bits)
            }
            #[inline]
            pub fn from_i64(value: i64) -> Self {
                Self(Binary::<$e, $m, $bias, $kind>::encode_integer(value.unsigned_abs(), value < 0, <$bits>::BITS == 8) as $bits)
            }
        }
        impl PartialEq for $name {
            #[inline]
            fn eq(&self, rhs: &Self) -> bool { self.to_f32() == rhs.to_f32() }
        }
        impl PartialOrd for $name {
            #[inline]
            fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> { self.to_f32().partial_cmp(&rhs.to_f32()) }
        }
        impl core::fmt::Debug for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_tuple(stringify!($name)).field(&self.to_f32()).finish()
            }
        }
        impl From<$name> for f32 {
            #[inline]
            fn from(value: $name) -> Self { value.to_f32() }
        }
        impl From<$name> for f64 {
            #[inline]
            fn from(value: $name) -> Self { value.to_f64() }
        }
    };
}

floating_type!(
    F16,
    u16,
    5,
    10,
    15,
    IEEE,
    f16,
    "IEEE binary16: signed zero, subnormals, infinities and NaNs."
);
floating_type!(
    BF16,
    u16,
    8,
    7,
    127,
    IEEE,
    bf16,
    "Bfloat16: eight exponent bits, seven fraction bits, IEEE exceptional values."
);
floating_type!(
    F8E4M3FN,
    u8,
    4,
    3,
    7,
    FINITE_NAN,
    e4m3,
    "FP8 E4M3FN: finite range up to 448; 0x7f/0xff are NaNs, no infinity."
);
floating_type!(
    F8E5M2,
    u8,
    5,
    2,
    15,
    IEEE,
    e5m2,
    "FP8 E5M2: finite range up to 57344; IEEE signed zeros, infinities and NaNs."
);

/// `value` kept to 24 significant bits, with the bits below folded into the
/// last one kept (round to odd). Its F32 conversion is then exact, so the
/// only rounding left is the one into a format of at most 22 significand bits,
/// which lands as rounding the integer directly does. Small values return
/// early rather than clamp the shift with a saturating subtraction, which
/// LLVM's SPIR-V backend cannot select.
#[inline]
fn odd24(value: u32) -> u32 {
    if value < 1 << 24 {
        return value;
    }
    let dropped = 8 - value.leading_zeros();
    let lost = value & ((1 << dropped) - 1) != 0;
    ((value >> dropped) | u32::from(lost)) << dropped
}

macro_rules! from_words {
    ($($name:ident),+) => {$(
        impl $name {
            /// The bits [`Self::from_u64`] gives, through the F32 conversion:
            /// no 64-bit arithmetic, and the target's native conversion
            /// where it has one.
            #[inline]
            pub fn from_u32(value: u32) -> Self {
                Self::from_f32(odd24(value) as f32)
            }
            /// The bits [`Self::from_i64`] gives; see [`Self::from_u32`].
            #[inline]
            pub fn from_i32(value: i32) -> Self {
                let magnitude = odd24(value.unsigned_abs()) as f32;
                Self::from_f32(if value < 0 { -magnitude } else { magnitude })
            }
        }
    )+};
}
from_words!(F16, BF16);

/// Unsigned exponent-only MX scale. Codes 0..=254 mean 2^(code-127);
/// 255 is NaN. There is no zero or infinity. Not a block-quantization recipe.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct F8E8M0FNU(u8);

/// Invalid input to a strictly positive, finite scale conversion.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("E8M0 scale conversion requires a strictly positive finite value")]
pub struct InvalidScale;

impl F8E8M0FNU {
    pub const ONE: Self = Self(127);
    pub const MIN_POSITIVE: Self = Self(0);
    pub const MAX: Self = Self(254);
    pub const NAN: Self = Self(255);
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }
    #[inline]
    pub const fn to_bits(self) -> u8 {
        self.0
    }
    #[inline]
    pub const fn is_nan(self) -> bool {
        self.0 == 255
    }
    #[inline]
    pub const fn is_finite(self) -> bool {
        !self.is_nan()
    }
    #[inline]
    pub const fn to_f32(self) -> f32 {
        if self.0 == 255 {
            f32::NAN
        } else if self.0 == 0 {
            f32::from_bits(0x0040_0000)
        } else {
            f32::from_bits((self.0 as u32) << 23)
        }
    }
    #[inline]
    pub fn to_f64(self) -> f64 {
        self.to_f32() as f64
    }
    /// Round UP to a power of two and clamp to the finite scale range.
    /// Zero, negatives, infinities and NaNs are rejected, not silently made into
    /// valid scales. This is not the saturating signed FP8 conversion policy.
    #[inline]
    pub fn from_f32_round_up(value: f32) -> Result<Self, InvalidScale> {
        if !value.is_finite() || value <= 0.0 {
            return Err(InvalidScale);
        }
        Ok(Self::from_f32_saturating(value))
    }
    /// CUDA E8M0 conversion: round the magnitude upward and saturate the range.
    /// Zero maps to the least positive scale, infinities to MAX, and NaNs to NAN.
    /// This is distinct from the checked positive-finite scale constructor.
    #[inline]
    pub fn from_f32_saturating(value: f32) -> Self {
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda_cap = "e8m0_conversion")] {
                let bits = unsafe { clumsy_gpu_intrinsics::nvvm::ff_to_ue8m0x2_rp_satfinite(0.0, value) };
                Self(bits as u8)
            } else {
                if value.is_nan() { return Self::NAN; }
                let value = value.abs();
                let bits = value.to_bits();
                if bits <= 0x0040_0000 { return Self::MIN_POSITIVE; }
                let exponent = bits >> 23;
                let rounded = exponent + u32::from(bits & 0x007f_ffff != 0);
                Self(rounded.min(254) as u8)
            }
        }
    }
    /// Direct F64 magnitude rounding, without a potentially misleading F32 tie.
    #[inline]
    pub fn from_f64_saturating(value: f64) -> Self {
        if value.is_nan() {
            return Self::NAN;
        }
        let bits = value.to_bits() & 0x7fff_ffff_ffff_ffff;
        if bits <= ((1023u64 - 127) << 52) {
            return Self::MIN_POSITIVE;
        }
        let exponent = ((bits >> 52) as i32 - 1023) + 127;
        let rounded = exponent + i32::from(bits & 0x000f_ffff_ffff_ffff != 0);
        Self(rounded.min(254) as u8)
    }
}
impl PartialEq for F8E8M0FNU {
    #[inline]
    fn eq(&self, rhs: &Self) -> bool {
        !self.is_nan() && self.0 == rhs.0
    }
}
impl PartialOrd for F8E8M0FNU {
    #[inline]
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        if self.is_nan() || rhs.is_nan() {
            None
        } else {
            self.0.partial_cmp(&rhs.0)
        }
    }
}
impl core::fmt::Debug for F8E8M0FNU {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("F8E8M0FNU").field(&self.to_f32()).finish()
    }
}
impl From<F8E8M0FNU> for f32 {
    fn from(value: F8E8M0FNU) -> Self {
        value.to_f32()
    }
}

#[cfg(test)]
mod tests {
    use super::Binary;

    /// Integers of 32 bits and below reach F16 and BF16 through F32 with the
    /// bits the integer codec gives: every 17-bit value, the neighbours of
    /// each power of two, a double-rounding case and a stride through the rest.
    #[test]
    fn word_integers_round_as_the_integer_codec_does() {
        let near = (8..32).flat_map(|bit| (-300i64..=300).map(move |by| ((1i64 << bit) + by) as u32));
        let stride = (0..u32::MAX).step_by(4099);
        for value in (0..1 << 17).chain(near).chain(stride).chain([0x8080_0001, u32::MAX]) {
            assert_eq!(
                super::F16::from_u32(value).to_bits(),
                super::F16::from_u64(u64::from(value)).to_bits(),
                "{value:#x}"
            );
            assert_eq!(
                super::BF16::from_u32(value).to_bits(),
                super::BF16::from_u64(u64::from(value)).to_bits(),
                "{value:#x}"
            );
            for signed in [value as i32, (value as i32).wrapping_neg()] {
                assert_eq!(
                    super::F16::from_i32(signed).to_bits(),
                    super::F16::from_i64(i64::from(signed)).to_bits(),
                    "{signed:#x}"
                );
                assert_eq!(
                    super::BF16::from_i32(signed).to_bits(),
                    super::BF16::from_i64(i64::from(signed)).to_bits(),
                    "{signed:#x}"
                );
            }
        }
    }

    /// Above 32 bits the integer rounds once, straight into the format. BF16
    /// keeps eight significant bits: a tie goes to the even neighbour, one
    /// above a tie goes up (through an F32, or for the one beside 2^62 an
    /// F64, it would fall back onto the tie and go down), and the top of each
    /// 64-bit type carries into the next
    /// power of two. Nothing that wide fits an F16, which overflows to
    /// infinity.
    #[test]
    fn wide_integers_round_once_into_half_formats() {
        let tie = (1u64 << 40) + (1 << 32);
        for (value, bits) in [
            (tie, 0x5380),
            (tie + 1, 0x5381),
            (tie + (1 << 33), 0x5382),
            ((1 << 62) + (1 << 54), 0x5e80),
            ((1 << 62) + (1 << 54) + 1, 0x5e81),
            (u64::MAX, 0x5f80),
        ] {
            assert_eq!(super::BF16::from_u64(value).to_bits(), bits, "{value:#x}");
            assert_eq!(super::F16::from_u64(value).to_bits(), 0x7c00, "{value:#x}");
        }
        for (value, bits) in [
            (tie as i64 + 1, 0x5381),
            (-(tie as i64) - 1, 0xd381),
            (-(tie as i64), 0xd380),
            ((1 << 62) + (1 << 54) + 1, 0x5e81),
            (-(1 << 62) - (1 << 54) - 1, 0xde81),
            (i64::MAX, 0x5f00),
            (i64::MIN, 0xdf00),
        ] {
            assert_eq!(super::BF16::from_i64(value).to_bits(), bits, "{value:#x}");
            let infinity = if value < 0 { 0xfc00 } else { 0x7c00 };
            assert_eq!(super::F16::from_i64(value).to_bits(), infinity, "{value:#x}");
        }
    }

    /// Compare the ordinary codec with the host's native half/bfloat leaves,
    /// including every stored code and F32 exponent/significand boundaries.
    /// Saturation clamps the native reference input; it never calls the
    /// public saturating wrapper, which would reuse the codec under test.
    fn codec_matches_native<const E: u32, const M: u32, const B: i32>(
        native_encode: fn(f32, bool) -> u16,
        native_decode: fn(u16) -> f32,
    ) {
        for code in 0..=u16::MAX {
            let got = Binary::<E, M, B, 0>::decode(code);
            let expected = native_decode(code);
            if expected.is_nan() {
                assert!(got.is_nan(), "decode {code:#06x}");
            } else {
                assert_eq!(got.to_bits(), expected.to_bits(), "decode {code:#06x}");
            }
        }
        let max = native_decode(Binary::<E, M, B, 0>::MAX);
        let check = |bits: u32| {
            let value = f32::from_bits(bits);
            for saturate in [false, true] {
                let clamped = if saturate && value > max {
                    max
                } else if saturate && value < -max {
                    -max
                } else {
                    value
                };
                let got = Binary::<E, M, B, 0>::encode32(value, saturate);
                let expected = native_encode(clamped, false);
                if value.is_nan() {
                    assert!(Binary::<E, M, B, 0>::is_nan(got));
                    assert!(Binary::<E, M, B, 0>::is_nan(expected));
                } else {
                    assert_eq!(got, expected, "encode {bits:#010x} saturate {saturate}");
                }
            }
        };
        for high in 0..512u32 {
            for fraction in [0, 0x007f_ffff] {
                check(high << 23 | fraction);
            }
            for position in 0..23 {
                let bit = 1u32 << position;
                for fraction in [
                    bit,
                    bit - 1,
                    bit + 1,
                    bit | bit >> 1,
                    0x007f_ffff ^ bit,
                    bit << 1 | bit >> 1,
                ] {
                    check(high << 23 | (fraction & 0x007f_ffff));
                }
            }
        }
        for bits in (0..=u32::MAX).step_by(65_521) {
            check(bits);
        }
    }

    #[test]
    fn ordinary_half_codecs_match_native_leaves() {
        use crate::conversion_native::{
            bf16,
            f16,
        };
        codec_matches_native::<5, 10, 15>(f16::from_f32, f16::to_f32);
        codec_matches_native::<8, 7, 127>(bf16::from_f32, bf16::to_f32);
    }
}
