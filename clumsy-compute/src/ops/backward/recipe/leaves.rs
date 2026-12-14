//! Numerical leaves retained by activation adjoints and their recorded graphs.
use super::{
    AsyncUnaryVjpAlgebra,
    AsyncUnaryVjpRecipe,
    UnaryVjpAlgebra,
    UnaryVjpRecipe,
};
use crate::ops::{
    Operation,
    UnaryBackward,
    UnaryOp,
};

/// Internal sign-bit value for detached predicates. Unlike Sign, -0 maps to -1.
/// Forward-only: this representational choice is not a differentiable value.
#[derive(Clone, Copy, Debug, Default)]
pub struct DerivativeSign;
crate::ops::configuration::unit_op!(DerivativeSign, "clumsy.autograd.derivative_sign", ["input"]);
macro_rules! sign {
    ($ty:ty) => {
        impl UnaryOp<$ty> for DerivativeSign {
            type Output = $ty;
            #[inline(always)]
            fn scalar(&self, x: $ty) -> $ty {
                if x.is_sign_negative() { -1. } else { 1. }
            }
        }
    };
}
sign!(f32);
sign!(f64);

/// Internal exponential evaluator for derivative recipes. NativeNegative promises
/// a nonpositive exponent and differentiates the analytic exponential at zero.
/// This is a caller promise, not a clamp; positive NativeNegative inputs have
/// unspecified numerical results.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DerivativeExp {
    NativeNegative = 0,
    Accurate = 1,
    Libm = 3,
    Native = 4,
}
crate::shader_arg::variant_shader_arg!(DerivativeExp: NativeNegative, Accurate, Libm, Native);
impl Operation for DerivativeExp {
    const KEY: &'static str = "clumsy.autograd.derivative_exp";
    const VERSION: u32 = 2;
    const INPUTS: &'static [&'static str] = &["input"];
}
#[cfg(feature = "serde")]
impl crate::ops::OperationConfig for DerivativeExp {
    type Config = Self;
    type Error = core::convert::Infallible;
    fn config(&self) -> Self {
        *self
    }
    fn from_config(config: Self) -> Result<Self, Self::Error> {
        Ok(config)
    }
}
macro_rules! leaf {
    ($ty:ty,$native:path,$accurate:path,$libm:path,$general:path) => {
        impl UnaryOp<$ty> for DerivativeExp {
            type Output = $ty;
            const COMPLEX: bool = true;
            #[inline(always)]
            fn scalar(&self, x: $ty) -> $ty {
                match self {
                    Self::NativeNegative => $native(x),
                    Self::Accurate => $accurate(x),
                    Self::Libm => $libm(x),
                    Self::Native => $general(x),
                }
            }
            #[inline(always)]
            fn unswitch<R>(&self, run: impl FnOnce(&Self) -> R) -> R {
                match self {
                    Self::NativeNegative => run(&Self::NativeNegative),
                    Self::Accurate => run(&Self::Accurate),
                    Self::Libm => run(&Self::Libm),
                    Self::Native => run(&Self::Native),
                }
            }
        }
        #[clumsy_compute_macros::scalar_recipe]
        impl AsyncUnaryVjpRecipe<$ty> for DerivativeExp {
            #[inline(always)]
            async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                &self,
                a: &A,
                _x: &A::Value,
                y: &A::Value,
                g: &A::Value,
            ) -> Result<A::Value, A::Error> {
                a.mul(g, y).await
            }
        }
        impl UnaryBackward<$ty> for DerivativeExp {
            type InputGrad = $ty;
            type OutputGrad = $ty;
            #[inline(always)]
            fn backward(&self, x: $ty, y: $ty, g: $ty) -> $ty {
                super::scalar(self, x, y, g)
            }
        }
    };
}
leaf!(
    f32,
    crate::math::activation_negative_exp,
    crate::math::activation_exp_f32_accurate,
    crate::math::full::exp_f32,
    crate::math::exp_f32_native
);
leaf!(
    f64,
    crate::math::exp_f64_native,
    crate::math::exp_f64,
    crate::math::exp_f64_native,
    crate::math::exp_f64_native
);
