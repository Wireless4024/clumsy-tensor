//! Forward square/cube and separately typed power operands.
//! Powi uses integer exponentiation by squaring, never an exponent-to-float cast.
use super::{
    Binary,
    BinaryOp,
    Mul,
    UnaryOp,
};
use crate::{
    BF16,
    Cast,
    F8E4M3FN,
    F8E5M2,
    F16,
};

/// Same-dtype `x * x`. Primitive integers wrap; other types use the built-in Mul rule.
/// Floating arithmetic preserves the existing working precision and conversion
/// policy, including FP8 finite saturation. This is not a call to Powf.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sqr;
super::configuration::unit_op!(Sqr, "clumsy.math.sqr", ["input"]);
/// Same-dtype `(x * x) * x`, including the intermediate narrow stored-value rounding.
/// Primitive integers wrap after each product. F32/F64 products are algebraic
/// unless `strict-math` is enabled; arithmetic NaNs preserve class, not payload.
/// Narrow Cube need not equal F32-working Powi with exponent three.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cube;
super::configuration::unit_op!(Cube, "clumsy.math.cube", ["input"]);
impl<T: Copy + core::ops::Mul<Output = T>> UnaryOp<T> for Sqr {
    type Output = T;
    #[inline(always)]
    default fn scalar(&self, x: T) -> T {
        Mul.scalar(x, x)
    }
}
impl<T: Copy + core::ops::Mul<Output = T>> UnaryOp<T> for Cube {
    type Output = T;
    #[inline(always)]
    default fn scalar(&self, x: T) -> T {
        Mul.scalar(Mul.scalar(x, x), x)
    }
}
macro_rules! integers {
    ($($ty:ty),+) => {$(
        impl UnaryOp<$ty> for Sqr {
            #[inline(always)] fn scalar(&self,x:$ty)->$ty {x.wrapping_mul(x)}
        }
        impl UnaryOp<$ty> for Cube {
            #[inline(always)] fn scalar(&self,x:$ty)->$ty {x.wrapping_mul(x).wrapping_mul(x)}
        }
    )+};
}
integers!(u8, i8, u16, i16, u32, i32, u64, i64);

/// Real-exponent power. F16/BF16/E4M3FN/E5M2 and F32 accept only an F32 exponent;
/// F64 and registered decimals require the base's dtype. No implicit promotion.
/// Decimal power rounds once, half-even. Negative bases require integral
/// exponents; zero to a negative exponent fails. `0^0` is one. Use
/// `DecimalElementary::powf_with_context` to handle errors instead of panicking.
/// Binary floating point uses `libm` by default; opt-in GPU `vendor-math` selects the vendor
/// F32/F64 power functions and their accuracy contracts. Explicit Powf::approx
/// computes exp2(log2(base)*exponent) at F32 precision. F64 is never narrowed.
/// F16/BF16 work in F32. FP8 uses a final half intermediate only with native
/// half support, otherwise it narrows directly from F32. E5M2 preserves mathematical
/// infinities from zero/nonfinite inputs; finite-input overflow saturates.
/// SPIR-V F32 uses native shader power and its numerical contract.
/// <https://docs.rs/libm/0.2.15/libm/fn.powf.html>
///
/// ```
/// use clumsy_compute::{F16, ops::{BinaryOp, Powf}};
/// assert_eq!(Powf.scalar(F16::from_f32(4.0), 0.5f32).to_f32(), 2.0);
/// assert_eq!(Powf.scalar(-2.0f64, 3.0f64), -8.0);
/// ```
/// ```compile_fail
/// use clumsy_compute::{F16, ops::{BinaryOp, Powf}};
/// let x = F16::from_f32(2.0);
/// let _ = Powf.scalar(x, x); // Exponent must remain F32, not F16.
/// ```
/// ```compile_fail
/// use clumsy_compute::ops::{BinaryOp, Powf};
/// let _ = Powf.scalar(2.0f64, 3.0f32);
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct Powf;
super::configuration::unit_op!(Powf, "clumsy.math.powf", ["base", "exponent"]);
impl BinaryOp<f32> for Powf {
    type Output = f32;
    const COMPLEX: bool = true;
    const OP: Option<Binary> = Some(Binary::Powf);
    #[inline(always)]
    fn scalar(&self, x: f32, n: f32) -> f32 {
        crate::math::pow_f32(x, n)
    }
}
impl Powf {
    /// Explicit exp2(log2(x)*n) approximation for positive finite x and finite n.
    /// No fixed error bound or general Pow special-value guarantee. Narrow
    /// callers choose their final conversion explicitly; no hidden math tier.
    #[inline(always)]
    pub fn approx(&self, x: f32, n: f32) -> f32 {
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda)] {
                unsafe {clumsy_gpu_intrinsics::nvvm::ex2_approx_f(
                    Mul.scalar(clumsy_gpu_intrinsics::nvvm::lg2_approx_f(x),n))}
            } else if #[cfg(clumsy_spirv)] {
                crate::math::spirv::exp2_f32(Mul.scalar(crate::math::spirv::log2_f32(x), n))
            } else {crate::math::full::exp2_f32(Mul.scalar(libm::log2f(x),n))}
        }
    }
}
impl BinaryOp<f64> for Powf {
    type Output = f64;
    const COMPLEX: bool = true;
    const OP: Option<Binary> = Some(Binary::Powf);
    #[inline(always)]
    fn scalar(&self, x: f64, n: f64) -> f64 {
        crate::math::pow_f64(x, n)
    }
}
macro_rules! narrow_powf {
    ($($ty:ty),+) => {$(
        impl BinaryOp<$ty,f32> for Powf {
            type Output=$ty;
            const COMPLEX:bool=<Self as BinaryOp<f32>>::COMPLEX;
            const OP:Option<Binary>=Some(Binary::Powf);
            #[inline(always)] fn scalar(&self,x:$ty,n:f32)->$ty {Powf.scalar(x.to_f32(),n).conv()}
                }
    )+};
}
narrow_powf!(F16, BF16);
#[inline(always)]
fn e5m2_result(base: F8E5M2, exceptional_exponent: bool, result: f32) -> F8E5M2 {
    let magnitude = base.to_bits() & 0x7f;
    if result.is_infinite() && (magnitude == 0 || magnitude >= 0x7c || exceptional_exponent) {
        F8E5M2::from_bits(0x7c | ((result.to_bits() >> 24) as u8 & 0x80))
    } else if crate::FP16_NATIVE {
        result.conv::<F16>().conv()
    } else {
        result.conv()
    }
}
impl BinaryOp<F8E4M3FN, f32> for Powf {
    type Output = F8E4M3FN;
    const COMPLEX: bool = <Self as BinaryOp<f32>>::COMPLEX;
    const OP: Option<Binary> = Some(Binary::Powf);
    #[inline(always)]
    fn scalar(&self, x: F8E4M3FN, n: f32) -> F8E4M3FN {
        let y = Powf.scalar(x.to_f32(), n);
        if crate::FP16_NATIVE {
            y.conv::<F16>().conv()
        } else {
            y.conv()
        }
    }
}
impl BinaryOp<F8E5M2, f32> for Powf {
    type Output = F8E5M2;
    const COMPLEX: bool = <Self as BinaryOp<f32>>::COMPLEX;
    const OP: Option<Binary> = Some(Binary::Powf);
    #[inline(always)]
    fn scalar(&self, x: F8E5M2, n: f32) -> F8E5M2 {
        e5m2_result(x, !n.is_finite(), Powf.scalar(x.to_f32(), n))
    }
}

/// Nonnegative integer power; the exponent is exactly U32 for every base dtype.
/// No signed-exponent reinterpretation, floating conversion, logarithm or
/// reciprocal is used. Zero exponent returns one, including zero/NaN/infinity
/// bases. Positive exponents preserve negative-base parity, including U32::MAX.
///
/// Left-to-right binary exponentiation starts with the base, then squares the
/// accumulator and multiplies by the base for each remaining set bit. It takes
/// at most 31 squares and 31 further products. Products use algebraic F32 for
/// F32/narrow bases, or F64 for F64 (`strict-math` preserves product order and
/// rounding); narrow conversion occurs once at the end
/// through Powf's existing conversion path. Registered decimals round each
/// product half-even in the base width's default context. No correctly-rounded
/// power or fixed ULP guarantee is implied. Exponent zero still returns one.
///
/// ```
/// use clumsy_compute::{F16, ops::{BinaryOp, Powi}};
/// assert_eq!(Powi.scalar(-1.0f32, u32::MAX), -1.0);
/// assert_eq!(Powi.scalar(f64::NAN, 0u32), 1.0);
/// assert_eq!(Powi.scalar(F16::from_f32(-2.0), 3u32).to_f32(), -8.0);
/// ```
/// ```compile_fail
/// use clumsy_compute::ops::{BinaryOp, Powi};
/// let _ = Powi.scalar(2.0f32, -1i32);
/// ```
/// ```compile_fail
/// use clumsy_compute::ops::{BinaryOp, Powi};
/// let _ = Powi.scalar(2.0f32, 3.0f32);
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct Powi;
super::configuration::unit_op!(Powi, "clumsy.math.powi", ["base", "exponent"]);
#[inline(always)]
fn integer_power<T: Copy + core::ops::Mul<Output = T>>(base: T, n: u32, one: T) -> T {
    if n == 0 {
        return one;
    }
    let mut result = base;
    let mut bit = (1u32 << (31 - n.leading_zeros())) >> 1;
    while bit != 0 {
        result = Mul.scalar(result, result);
        if n & bit != 0 {
            result = Mul.scalar(result, base);
        }
        bit >>= 1;
    }
    result
}
macro_rules! wide_powi {
    ($($ty:ty),+) => {$(
        impl BinaryOp<$ty,u32> for Powi {
            type Output=$ty;
            const OP:Option<Binary>=Some(Binary::Powi);
            #[inline(always)] fn scalar(&self,x:$ty,n:u32)->$ty {integer_power(x,n,<$ty as crate::ArithmeticIdentity>::ONE)}
        }
    )+};
}
wide_powi!(f32, f64, crate::BigDecimal<3>, crate::BigDecimal<15>);
macro_rules! narrow_powi {
    ($($ty:ty),+) => {$(
        impl BinaryOp<$ty,u32> for Powi {
            type Output=$ty;
            const OP:Option<Binary>=Some(Binary::Powi);
            #[inline(always)] fn scalar(&self,x:$ty,n:u32)->$ty {Powi.scalar(x.to_f32(),n).conv()}
        }
    )+};
}
narrow_powi!(F16, BF16);
impl BinaryOp<F8E4M3FN, u32> for Powi {
    type Output = F8E4M3FN;
    const OP: Option<Binary> = Some(Binary::Powi);
    #[inline(always)]
    fn scalar(&self, x: F8E4M3FN, n: u32) -> F8E4M3FN {
        let y = Powi.scalar(x.to_f32(), n);
        if crate::FP16_NATIVE {
            y.conv::<F16>().conv()
        } else {
            y.conv()
        }
    }
}
impl BinaryOp<F8E5M2, u32> for Powi {
    type Output = F8E5M2;
    const OP: Option<Binary> = Some(Binary::Powi);
    #[inline(always)]
    fn scalar(&self, x: F8E5M2, n: u32) -> F8E5M2 {
        e5m2_result(x, false, Powi.scalar(x.to_f32(), n))
    }
}
