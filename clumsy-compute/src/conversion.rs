//! Explicit source/destination conversions, separate from scalar identity and arithmetic.
//!
//! Native primitives use Rust cast semantics. Narrow floats round nearest/even;
//! FP8 destinations use CUDA finite saturation, F16/BF16 overflow to infinity,
//! and FP4 uses CUDA finite saturation with NaN -> +MAX. E8M0's explicit scale
//! conversions round magnitudes upward. No graph composes arbitrary conversions.
//! <https://doc.rust-lang.org/reference/expressions/operator-expr.html#type-cast-expressions>
//! <https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP8__MISC.html>
mod expansion;
pub use expansion::ExpansionCastError;

use crate::{
    BF16,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
    Scalar,
};

/// Implementation point for one supported source/destination conversion.
///
/// Neither type must implement [`Scalar`] or `Copy`. Implementors define only
/// this trait; the blanket [`Cast`] facade supplies `.conv::<T>()` automatically.
/// The built-in scalar pairs preserve every bit on identity; nonidentity NaNs
/// preserve class, not payload or sign. No implicit conversion chain is supplied.
///
/// ```
/// use clumsy_compute::{Cast, CastImpl, F16};
/// struct Inputs([f32; 2]);
/// impl CastImpl<[F16; 2]> for Inputs {
///     fn cast_into(self) -> [F16; 2] { self.0.map(F16::from_f32) }
/// }
/// let values: [F16; 2] = Inputs([1.0, 2.0]).conv();
/// assert_eq!(values.map(F16::to_bits), [0x3c00, 0x4000]);
/// ```
pub trait CastImpl<T>: Sized {
    fn cast_into(self) -> T;
}

/// Implementation point for a fallible conversion. No implicit conversion chain
/// or blanket bridge from `CastImpl` is provided. Expansion destinations reject
/// nonfinite input and a leading component that rounds to infinity; finite
/// precision loss and underflow are allowed. The exported expansion destinations
/// are F32/F64 x2/x4. Components are extracted by rounding the exact residual
/// nearest/even, not by casting each source limb independently.
///
/// ```
/// use clumsy_compute::{Cast, FloatExpansion32, FloatExpansion64, ExpansionCastError};
/// let input = FloatExpansion64 { limbs: [1.0 + 2f64.powi(-30), 0.0] };
/// let output = input.try_conv::<FloatExpansion32<2>>()?;
/// assert_eq!(output.limbs, [1.0, 2f32.powi(-30)]);
/// # Ok::<(), ExpansionCastError>(())
/// ```
pub trait TryCastImpl<T>: Sized {
    type Error;
    fn try_cast_into(self) -> Result<T, Self::Error>;
}

/// Fluent access to explicitly implemented conversions.
///
/// Import this trait for inferred destinations or method-level type arguments.
/// Generic bounds and conversion implementations use [`CastImpl<T>`], not
/// `Scalar`. The facade adds no rounding, allocation, or intermediate format.
/// `.conv()` avoids the native floating-point `.cast()` method name.
///
/// ```
/// use clumsy_compute::{Cast, F16, BF16, F8E4M3FN, F4E2M1FN};
/// let h: F16 = 1.5f32.conv();
/// assert_eq!(h.to_bits(), 0x3e00);
/// let b: BF16 = h.conv();
/// assert_eq!(b.to_f32(), 1.5);
/// let x: F8E4M3FN = 1000.0f32.conv();
/// assert_eq!(x, F8E4M3FN::MAX);
/// let p: F4E2M1FN = (-5.0f32).conv();
/// assert_eq!(p.to_f32(), -4.0);
/// let y = h.conv::<f32>().mul_add(2.0, 0.5).conv::<F8E4M3FN>();
/// assert_eq!(y.to_f32(), 3.5);
/// ```
/// ```compile_fail
/// use clumsy_compute::{Cast, F8E8M0FNU};
/// // Scale encoders are explicit; integer -> scale is not a blanket chain.
/// let _: F8E8M0FNU = 2u32.conv();
/// ```
/// ```compile_fail
/// use clumsy_compute::{Cast, CastImpl};
/// struct A;
/// struct B;
/// struct C;
/// impl CastImpl<B> for A { fn cast_into(self) -> B { B } }
/// impl CastImpl<C> for B { fn cast_into(self) -> C { C } }
/// let _: C = A.conv(); // A -> B and B -> C do not implement A -> C.
/// ```
pub trait Cast: Sized {
    #[inline(always)]
    fn conv<T>(self) -> T
    where
        Self: CastImpl<T>,
    {
        <Self as CastImpl<T>>::cast_into(self)
    }
    /// Checked numerical conversion; see the particular pair's range and rounding
    /// contract. This does not imply that a narrowing conversion is lossless.
    #[inline(always)]
    fn try_conv<T>(self) -> Result<T, <Self as TryCastImpl<T>>::Error>
    where
        Self: TryCastImpl<T>,
    {
        <Self as TryCastImpl<T>>::try_cast_into(self)
    }
}
impl<S> Cast for S {}

impl<T: Scalar> CastImpl<T> for T {
    #[inline]
    fn cast_into(self) -> T {
        self
    }
}

macro_rules! native_pairs {
    ($source:ty; $($destination:ty),+) => { $(impl CastImpl<$destination> for $source {
        #[inline]
        fn cast_into(self) -> $destination { self as $destination }
    })+ };
}
native_pairs!(u8; i8, u16, i16, u32, i32, u64, i64, f32, f64);
native_pairs!(i8; u8, u16, i16, u32, i32, u64, i64, f32, f64);
native_pairs!(u16; u8, i8, i16, u32, i32, u64, i64, f32, f64);
native_pairs!(i16; u8, i8, u16, u32, i32, u64, i64, f32, f64);
native_pairs!(u32; u8, i8, u16, i16, i32, u64, i64, f32, f64);
native_pairs!(i32; u8, i8, u16, i16, u32, u64, i64, f32, f64);
native_pairs!(u64; u8, i8, u16, i16, u32, i32, i64, f32, f64);
native_pairs!(i64; u8, i8, u16, i16, u32, i32, u64, f32, f64);
native_pairs!(f32; u8, i8, u16, i16, u32, i32, u64, i64);
native_pairs!(f64; u8, i8, u16, i16, u32, i32, u64, i64, f32);

impl CastImpl<f64> for f32 {
    #[inline]
    fn cast_into(self) -> f64 {
        self as f64
    }
}

macro_rules! floating_pairs {
    ($ty:ty, $encode32:ident, $encode64:ident) => {
        impl CastImpl<$ty> for f32 {
            #[inline]
            fn cast_into(self) -> $ty {
                <$ty>::$encode32(self)
            }
        }
        impl CastImpl<$ty> for f64 {
            #[inline]
            fn cast_into(self) -> $ty {
                <$ty>::$encode64(self)
            }
        }
        impl CastImpl<f32> for $ty {
            #[inline]
            fn cast_into(self) -> f32 {
                self.to_f32()
            }
        }
        impl CastImpl<f64> for $ty {
            #[inline]
            fn cast_into(self) -> f64 {
                self.to_f64()
            }
        }
    };
}
floating_pairs!(F16, from_f32, from_f64);
floating_pairs!(BF16, from_f32, from_f64);
floating_pairs!(F8E4M3FN, from_f32_saturating, from_f64_saturating);
floating_pairs!(F8E5M2, from_f32_saturating, from_f64_saturating);
floating_pairs!(F4E2M1FN, from_f32, from_f64);
floating_pairs!(F8E8M0FNU, from_f32_saturating, from_f64_saturating);

macro_rules! integer_narrow {
    ($ty:ty, unsigned: [$($unsigned:ty),+], signed: [$($signed:ty),+]) => {
        $(impl CastImpl<$ty> for $unsigned { #[inline] fn cast_into(self) -> $ty { <$ty>::from_u64(self as u64) } }
        impl CastImpl<$unsigned> for $ty { #[inline] fn cast_into(self) -> $unsigned { self.to_f32() as $unsigned } })+
        $(impl CastImpl<$ty> for $signed { #[inline] fn cast_into(self) -> $ty { <$ty>::from_i64(self as i64) } }
        impl CastImpl<$signed> for $ty { #[inline] fn cast_into(self) -> $signed { self.to_f32() as $signed } })+
    };
}
integer_narrow!(F16, unsigned: [u64], signed: [i64]);
integer_narrow!(BF16, unsigned: [u64], signed: [i64]);
// Sources of 32 bits and below reach F16 and BF16 through F32, which needs no
// 64-bit arithmetic and gives the bits the integer codec does.
macro_rules! word_narrow {
    ($ty:ty, unsigned: [$($unsigned:ty),+], signed: [$($signed:ty),+]) => {
        $(impl CastImpl<$ty> for $unsigned { #[inline] fn cast_into(self) -> $ty { <$ty>::from_u32(self as u32) } }
        impl CastImpl<$unsigned> for $ty { #[inline] fn cast_into(self) -> $unsigned { self.to_f32() as $unsigned } })+
        $(impl CastImpl<$ty> for $signed { #[inline] fn cast_into(self) -> $ty { <$ty>::from_i32(self as i32) } }
        impl CastImpl<$signed> for $ty { #[inline] fn cast_into(self) -> $signed { self.to_f32() as $signed } })+
    };
}
word_narrow!(F16, unsigned: [u8,u16,u32], signed: [i8,i16,i32]);
word_narrow!(BF16, unsigned: [u8,u16,u32], signed: [i8,i16,i32]);
integer_narrow!(F8E4M3FN, unsigned: [u8,u16,u32,u64], signed: [i8,i16,i32,i64]);
integer_narrow!(F8E5M2, unsigned: [u8,u16,u32,u64], signed: [i8,i16,i32,i64]);
integer_narrow!(F4E2M1FN, unsigned: [u8,u16,u32,u64], signed: [i8,i16,i32,i64]);

// Every source here has an EXACT finite F32 decoding. This list is explicit:
// it is not a blanket conversion chain and never handles arbitrary F64 inputs.
macro_rules! narrow_pair {
    ($source:ty => $destination:ty, $method:ident) => {
        impl CastImpl<$destination> for $source {
            #[inline]
            fn cast_into(self) -> $destination {
                <$destination>::$method(self.to_f32())
            }
        }
    };
}
narrow_pair!(F16 => BF16, from_f32);
narrow_pair!(F16 => F4E2M1FN, from_f32);
narrow_pair!(BF16 => F16, from_f32);
narrow_pair!(BF16 => F8E4M3FN, from_f32_saturating);
narrow_pair!(BF16 => F8E5M2, from_f32_saturating);
narrow_pair!(BF16 => F4E2M1FN, from_f32);
narrow_pair!(F8E4M3FN => BF16, from_f32);
narrow_pair!(F8E4M3FN => F8E5M2, from_f32_saturating);
narrow_pair!(F8E4M3FN => F4E2M1FN, from_f32);
narrow_pair!(F8E5M2 => BF16, from_f32);
narrow_pair!(F8E5M2 => F8E4M3FN, from_f32_saturating);
narrow_pair!(F8E5M2 => F4E2M1FN, from_f32);
narrow_pair!(F4E2M1FN => BF16, from_f32);
narrow_pair!(F4E2M1FN => F8E4M3FN, from_f32_saturating);
narrow_pair!(F4E2M1FN => F8E5M2, from_f32_saturating);
narrow_pair!(F16 => F8E8M0FNU, from_f32_saturating);
narrow_pair!(BF16 => F8E8M0FNU, from_f32_saturating);

macro_rules! half_fp8 {
    ($ty:ty, $backend:ident) => {
        impl $ty {
            #[inline]
            pub fn to_f16(self) -> F16 {
                F16::from_bits(crate::conversion_native::$backend::to_f16(self.to_bits()))
            }
            #[inline]
            pub fn from_f16_saturating(value: F16) -> Self {
                Self::from_bits(crate::conversion_native::$backend::from_f16(value.to_bits()))
            }
        }
        impl CastImpl<F16> for $ty {
            #[inline]
            fn cast_into(self) -> F16 {
                self.to_f16()
            }
        }
        impl CastImpl<$ty> for F16 {
            #[inline]
            fn cast_into(self) -> $ty {
                <$ty>::from_f16_saturating(self)
            }
        }
    };
}
half_fp8!(F8E4M3FN, e4m3);
half_fp8!(F8E5M2, e5m2);
impl CastImpl<F16> for F4E2M1FN {
    #[inline]
    fn cast_into(self) -> F16 {
        self.to_f16()
    }
}

impl F4E2M1FN {
    #[inline]
    pub fn from_u64(value: u64) -> Self {
        Self::from_f32(value.min(7) as f32)
    }
    #[inline]
    pub fn from_i64(value: i64) -> Self {
        Self::from_f32(value.clamp(-7, 7) as f32)
    }
}
