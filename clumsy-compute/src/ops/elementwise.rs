//! Reference scalar operations. Reuse the selected math and fused-value contracts;
//! no implicit dtype conversion is selected here. Opt-in GPU `vendor-math`
//! replaces F32/F64 erf, erfc and ELU's expm1 with ordinary vendor functions;
//! shader builds take F32 erf and erfc from the port in `math/full`.
//! <https://docs.rs/libm/0.2.15/libm/>
use super::{
    Operation,
    UnaryOp,
};
use crate::{
    BF16,
    F16,
    FusedMulAdd,
};

/// Error function. Narrow values work in F32; registered decimals round half-even.
#[derive(Clone, Copy, Debug, Default)]
pub struct Erf;
super::configuration::unit_op!(Erf, "clumsy.math.erf", ["input"]);
/// Standard normal CDF. Binary floats use `0.5 * erfc(-x / sqrt(2))`;
/// registered decimals enclose the negative tail directly and round half-even.
#[derive(Clone, Copy, Debug, Default)]
pub struct NormCdf;
super::configuration::unit_op!(NormCdf, "clumsy.math.normcdf", ["input"]);

macro_rules! functions {
    ($ty:ty,$erf:path,$erfc:path,$scale:expr) => {
        impl UnaryOp<$ty> for Erf {
            type Output = $ty;
            const COMPLEX: bool = true;
            #[inline(always)]
            fn scalar(&self, x: $ty) -> $ty {
                $erf(x)
            }
        }
        impl UnaryOp<$ty> for NormCdf {
            type Output = $ty;
            const COMPLEX: bool = true;
            #[crate::algebraic]
            #[inline(always)]
            fn scalar(&self, x: $ty) -> $ty {
                0.5 * $erfc(-x * $scale)
            }
        }
    };
}
functions!(
    f32,
    crate::math::erf_f32,
    crate::math::erfc_f32,
    crate::math::constants::FRAC_1_SQRT_2_F32
);
functions!(
    f64,
    crate::math::erf_f64,
    crate::math::erfc_f64,
    crate::math::constants::FRAC_1_SQRT_2_F64
);
macro_rules! narrow {
    ($($ty:ty),+) => {$(
        impl UnaryOp<$ty> for Erf {
            type Output=$ty;
            const COMPLEX:bool=<Self as UnaryOp<f32>>::COMPLEX;
            #[inline(always)] fn scalar(&self,x:$ty)->$ty {<$ty>::from_f32(self.scalar(x.to_f32()))}
        }
        impl UnaryOp<$ty> for NormCdf {
            type Output=$ty;
            const COMPLEX:bool=<Self as UnaryOp<f32>>::COMPLEX;
            #[inline(always)] fn scalar(&self,x:$ty)->$ty {<$ty>::from_f32(self.scalar(x.to_f32()))}
        }
    )+};
}
narrow!(F16, BF16);

/// x for x >= 0, alpha * expm1(x) otherwise. F16/BF16 inputs use an F32 alpha
/// and F32 working arithmetic with one final narrowing; F64 is never narrowed.
/// Registered decimals require a same-width alpha and round the product once.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Elu<T: Copy>(pub T);
impl<T: Copy + 'static> Operation for Elu<T> {
    const KEY: &'static str = "clumsy.math.elu";
    const INPUTS: &'static [&'static str] = &["input"];
}
#[cfg(feature = "serde")]
impl<T: crate::LiteralValue> super::OperationConfig for Elu<T> {
    type Config = super::ScalarConfig;
    type Error = crate::LiteralError;
    fn config(&self) -> Self::Config {
        super::ScalarConfig {
            value: self.0.literal(),
        }
    }
    fn from_config(config: Self::Config) -> Result<Self, Self::Error> {
        Ok(Self(config.value.get()?))
    }
}
impl UnaryOp<f32> for Elu<f32> {
    type Output = f32;
    #[crate::algebraic]
    #[inline(always)]
    fn scalar(&self, x: f32) -> f32 {
        if x >= 0. {
            x
        } else {
            self.0 * crate::math::expm1_f32_native(x)
        }
    }
}
impl UnaryOp<f64> for Elu<f64> {
    type Output = f64;
    #[crate::algebraic]
    #[inline(always)]
    fn scalar(&self, x: f64) -> f64 {
        if x >= 0. {
            x
        } else {
            self.0 * crate::math::expm1_f64_native(x)
        }
    }
}
macro_rules! narrow_elu {
    ($($ty:ty),+) => {$(
        impl UnaryOp<$ty> for Elu<f32> {
            type Output=$ty;
            #[inline(always)] fn scalar(&self,x:$ty)->$ty {<$ty>::from_f32(self.scalar(x.to_f32()))}
        }
    )+};
}
narrow_elu!(F16, BF16);

/// One fused multiply-add for binary floats and registered decimals, or
/// wrapping integer multiply then add.
/// Constants retain their dtype and do not become Tensor operands.
#[repr(C)]
#[derive(Clone, Copy, Debug, crate::ShaderArg)]
pub struct Affine<T: Copy> {
    pub mul: T,
    pub add: T,
}
impl<T: Copy + 'static> Operation for Affine<T> {
    const KEY: &'static str = "clumsy.math.affine";
    const INPUTS: &'static [&'static str] = &["input"];
}
#[cfg(feature = "serde")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AffineConfig {
    pub mul: crate::Literal,
    pub add: crate::Literal,
}
#[cfg(feature = "serde")]
impl<T: crate::LiteralValue> super::OperationConfig for Affine<T> {
    type Config = AffineConfig;
    type Error = crate::LiteralError;
    fn config(&self) -> Self::Config {
        AffineConfig {
            mul: self.mul.literal(),
            add: self.add.literal(),
        }
    }
    fn from_config(config: Self::Config) -> Result<Self, Self::Error> {
        Ok(Self {
            mul: config.mul.get()?,
            add: config.add.get()?,
        })
    }
}
macro_rules! affine_float {
    ($($ty:ty),+) => {$(
        impl UnaryOp<$ty> for Affine<$ty> {
            type Output=$ty;
            #[inline(always)] fn scalar(&self,x:$ty)->$ty {x.mul_add_full(self.mul,self.add)}
        }
    )+};
}
affine_float!(f32, f64, F16, BF16);
macro_rules! affine_integer {
    ($($ty:ty),+) => {$(
        impl UnaryOp<$ty> for Affine<$ty> {
            type Output=$ty;
            #[inline(always)] fn scalar(&self,x:$ty)->$ty {x.wrapping_mul(self.mul).wrapping_add(self.add)}
        }
    )+};
}
affine_integer!(u8, i8, u16, i16, u32, i32, u64, i64);
