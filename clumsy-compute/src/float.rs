//! Representation capabilities, not arithmetic or a universal working precision.
//!
//! Bit access/classification is const-capable on the selected nightly. Constants
//! are real values, never optional placeholders. E8M0 implements only ScalarBits.
//! <https://doc.rust-lang.org/unstable-book/language-features/const-trait-impl.html>
use crate::{
    BF16,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
    Scalar,
};

/// Bit storage without arithmetic promises. For FP4, upper input bits are masked.
///
/// ```
/// #![feature(const_trait_impl)]
/// use clumsy_compute::{ScalarBits, F16};
/// const fn decode<T: [const] ScalarBits>(bits: T::Bits) -> T { T::from_bits(bits) }
/// const ONE: F16 = decode::<F16>(0x3c00);
/// assert_eq!(ONE, F16::ONE);
/// ```
pub const trait ScalarBits: Scalar {
    type Bits: Copy;
    fn from_bits(bits: Self::Bits) -> Self;
    fn to_bits(self) -> Self::Bits;
}

/// Classification shared by signed floating encodings, including finite-only FP4.
/// It does not promise that NaN or infinity can be constructed.
pub const trait FloatBits: ScalarBits {
    fn is_nan(self) -> bool;
    fn is_infinite(self) -> bool;
    fn is_sign_negative(self) -> bool;
    fn is_finite(self) -> bool {
        !self.is_nan() && !self.is_infinite()
    }
}

/// Constants representable by every supported signed floating format.
/// MIN_POSITIVE is the least positive normal value, not the least subnormal.
pub trait FloatConstants: FloatBits {
    const ZERO: Self;
    const NEG_ZERO: Self;
    const ONE: Self;
    const NEG_ONE: Self;
    const MIN: Self;
    const MAX: Self;
    const MIN_POSITIVE: Self;
    const MIN_SUBNORMAL: Self;
    const EPSILON: Self;
}

/// Signed floating formats with NaN. This trait adds no arithmetic operators.
///
/// ```compile_fail
/// use clumsy_compute::{Float, F4E2M1FN};
/// fn require_float<T: Float>() {}
/// require_float::<F4E2M1FN>();
/// ```
/// ```compile_fail
/// use clumsy_compute::{Float, F8E8M0FNU};
/// fn require_float<T: Float>() {}
/// require_float::<F8E8M0FNU>();
/// ```
pub trait Float: FloatConstants {
    const NAN: Self;
}

/// Infinity capability is separate: E4M3FN has NaN, but has no infinity.
///
/// ```compile_fail
/// use clumsy_compute::{IeeeFloat, F8E4M3FN};
/// fn infinity<T: IeeeFloat>() -> T { T::INFINITY }
/// let _ = infinity::<F8E4M3FN>();
/// ```
pub trait IeeeFloat: Float {
    const INFINITY: Self;
    const NEG_INFINITY: Self;
}

/// Signed finite-only encoding, independent of Float. Currently FP4 E2M1 only.
/// E8M0 is an exponent scale, not a member of either floating family.
///
/// ```compile_fail
/// use clumsy_compute::{FiniteFloat, F8E8M0FNU};
/// fn require_finite<T: FiniteFloat>() {}
/// require_finite::<F8E8M0FNU>();
/// ```
pub trait FiniteFloat: FloatConstants {}

macro_rules! storage_bits {
    ($ty:ty, $bits:ty) => {
        const impl ScalarBits for $ty {
            type Bits = $bits;
            fn from_bits(bits: $bits) -> Self {
                Self::from_bits(bits)
            }
            fn to_bits(self) -> $bits {
                self.to_bits()
            }
        }
    };
}
storage_bits!(F16, u16);
storage_bits!(BF16, u16);
storage_bits!(F8E4M3FN, u8);
storage_bits!(F8E5M2, u8);
storage_bits!(F4E2M1FN, u8);
storage_bits!(F8E8M0FNU, u8);
storage_bits!(f32, u32);
storage_bits!(f64, u64);

macro_rules! integer_bits {
    ($($ty:ty),+) => { $(const impl ScalarBits for $ty {
        type Bits = Self;
        fn from_bits(bits: Self) -> Self { bits }
        fn to_bits(self) -> Self { self }
    })+ };
}
integer_bits!(u8, i8, u16, i16, u32, i32, u64, i64);

macro_rules! binary_float {
    ($ty:ty, $sign:expr, $one:expr, $normal:expr, $epsilon:expr) => {
        const impl FloatBits for $ty {
            fn is_nan(self) -> bool {
                self.is_nan()
            }
            fn is_infinite(self) -> bool {
                self.is_infinite()
            }
            fn is_sign_negative(self) -> bool {
                self.to_bits() & $sign != 0
            }
        }
        impl FloatConstants for $ty {
            const ZERO: Self = Self::ZERO;
            const NEG_ZERO: Self = Self::from_bits($sign);
            const ONE: Self = Self::ONE;
            const NEG_ONE: Self = Self::from_bits($one | $sign);
            const MIN: Self = Self::MIN;
            const MAX: Self = Self::MAX;
            const MIN_POSITIVE: Self = Self::from_bits($normal);
            const MIN_SUBNORMAL: Self = Self::from_bits(1);
            const EPSILON: Self = Self::from_bits($epsilon);
        }
        impl Float for $ty {
            const NAN: Self = Self::NAN;
        }
    };
}
binary_float!(F16, 0x8000, 0x3c00, 0x0400, 0x1400);
binary_float!(BF16, 0x8000, 0x3f80, 0x0080, 0x3c00);
binary_float!(F8E4M3FN, 0x80, 0x38, 0x08, 0x20);
binary_float!(F8E5M2, 0x80, 0x3c, 0x04, 0x34);

macro_rules! infinity {
    ($ty:ty, $pos:expr, $neg:expr) => {
        impl IeeeFloat for $ty {
            const INFINITY: Self = Self::from_bits($pos);
            const NEG_INFINITY: Self = Self::from_bits($neg);
        }
    };
}
infinity!(F16, 0x7c00, 0xfc00);
infinity!(BF16, 0x7f80, 0xff80);
infinity!(F8E5M2, 0x7c, 0xfc);

macro_rules! primitive_float {
    ($ty:ty) => {
        const impl FloatBits for $ty {
            fn is_nan(self) -> bool {
                self.is_nan()
            }
            fn is_infinite(self) -> bool {
                self.is_infinite()
            }
            fn is_sign_negative(self) -> bool {
                self.is_sign_negative()
            }
        }
        impl FloatConstants for $ty {
            const ZERO: Self = 0.0;
            const NEG_ZERO: Self = -0.0;
            const ONE: Self = 1.0;
            const NEG_ONE: Self = -1.0;
            const MIN: Self = Self::MIN;
            const MAX: Self = Self::MAX;
            const MIN_POSITIVE: Self = Self::MIN_POSITIVE;
            const MIN_SUBNORMAL: Self = Self::from_bits(1);
            const EPSILON: Self = Self::EPSILON;
        }
        impl Float for $ty {
            const NAN: Self = Self::NAN;
        }
        impl IeeeFloat for $ty {
            const INFINITY: Self = Self::INFINITY;
            const NEG_INFINITY: Self = Self::NEG_INFINITY;
        }
    };
}
primitive_float!(f32);
primitive_float!(f64);

const impl FloatBits for F4E2M1FN {
    fn is_nan(self) -> bool {
        false
    }
    fn is_infinite(self) -> bool {
        false
    }
    fn is_sign_negative(self) -> bool {
        self.to_bits() & 8 != 0
    }
}
impl FloatConstants for F4E2M1FN {
    const ZERO: Self = Self::ZERO;
    const NEG_ZERO: Self = Self::NEG_ZERO;
    const ONE: Self = Self::ONE;
    const NEG_ONE: Self = Self::from_bits(10);
    const MIN: Self = Self::MIN;
    const MAX: Self = Self::MAX;
    const MIN_POSITIVE: Self = Self::ONE;
    const MIN_SUBNORMAL: Self = Self::from_bits(1);
    const EPSILON: Self = Self::from_bits(1);
}
impl FiniteFloat for F4E2M1FN {}
