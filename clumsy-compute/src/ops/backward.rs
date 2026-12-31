//! Executable, scalar reference rules for learning and conformance tests.
//!
//! These rules do not allocate a tape, retain storage, reduce broadcasts, or
//! accumulate contributions. A tensor runtime may use ordinary tensor expressions
//! or optimized kernels instead. Inputs and `output` are the actual forward values;
//! retain the operation configuration when a custom rule depends on it.
//!
//! Built-in Add/Sub/Mul/Div/Neg/Fma have F32/F64 rules. F16, BF16, F8E4M3FN and
//! F8E5M2 arithmetic uses decoded F32 inputs and F32 incoming/outgoing gradients,
//! not gradients rounded back into the primal storage format. These are unscaled
//! arithmetic rules, not quantization, clipping, scale updates or a straight-through
//! estimator for an encoder. Integer, bitwise and packed tuples remain unsupported.
//! Rules differentiate the mathematical operation, not floating-point rounding.
//! Fma's forward follows [FusedMulAdd](crate::FusedMulAdd); backward products use
//! the built-in Mul, including same-width multiplication for registered decimals.
//! No rule skips arithmetic just because an incoming gradient is numerically zero.
//! <https://docs.jax.dev/en/latest/_autosummary/jax.custom_vjp.defvjp.html>
//!
//! ```
//! use clumsy_compute::ops::{BinaryOp, BinaryBackward, Mul};
//! let output = Mul.scalar(2.0f32, 3.0);
//! assert_eq!(Mul.backward(2.0f32, 3.0, output, 4.0), (12.0, 8.0));
//! ```
//! ```
//! use clumsy_compute::{BF16, ops::{Mul, BinaryOp, BinaryBackward}};
//! let a = BF16::from_f32(2.0); let b = BF16::from_f32(3.0);
//! let seed = 1e-12f32;
//! let (da, db): (f32, f32) = Mul.backward(a, b, Mul.scalar(a, b), seed);
//! assert_eq!((da, db), (seed * 3.0, seed * 2.0));
//! ```
//! ```compile_fail
//! use clumsy_compute::ops::{BinaryBackward, Add};
//! let _ = <Add as BinaryBackward<u32>>::backward(&Add, 1, 2, 3, 1);
//! ```
use super::{
    Add,
    BinaryOp,
    Div,
    Exp,
    Fma,
    Mul,
    Neg,
    Sub,
    TernaryOp,
    UnaryOp,
};
mod elementwise;
pub mod recipe;
pub mod row;
mod unary;

/// Local contribution from a one-input operation; no memory or graph ownership.
pub trait UnaryBackward<T: Copy>: UnaryOp<T> {
    type InputGrad: Copy;
    type OutputGrad: Copy;
    /// Validate derivative configuration before a runtime writes or launches.
    fn validate_backward(&self) -> Result<(), &'static str> {
        Ok(())
    }
    fn backward(&self, input: T, output: Self::Output, grad: Self::OutputGrad) -> Self::InputGrad;
}
/// Local contributions in lhs/rhs order. Broadcasting is the caller's responsibility.
pub trait BinaryBackward<T: Copy>: BinaryOp<T> {
    type InputGrad: Copy;
    type OutputGrad: Copy;
    fn backward(
        &self,
        lhs: T,
        rhs: T,
        output: Self::Output,
        grad: Self::OutputGrad,
    ) -> (Self::InputGrad, Self::InputGrad);
}
/// Local contributions in the same order as the three forward operands.
pub trait TernaryBackward<T: Copy>: TernaryOp<T> {
    type InputGrad: Copy;
    type OutputGrad: Copy;
    fn backward(
        &self,
        lhs: T,
        multiplier: T,
        addend: T,
        output: Self::Output,
        grad: Self::OutputGrad,
    ) -> (Self::InputGrad, Self::InputGrad, Self::InputGrad);
}

macro_rules! real_rules {
    ($ty:ty, $grad:ty, $decode:expr) => {
        impl BinaryBackward<$ty> for Add {
            type InputGrad = $grad;
            type OutputGrad = $grad;
            #[inline(always)]
            fn backward(&self, _: $ty, _: $ty, _: $ty, grad: $grad) -> ($grad, $grad) {
                (grad, grad)
            }
        }
        impl BinaryBackward<$ty> for Sub {
            type InputGrad = $grad;
            type OutputGrad = $grad;
            #[inline(always)]
            fn backward(&self, _: $ty, _: $ty, _: $ty, grad: $grad) -> ($grad, $grad) {
                (grad, Neg.scalar(grad))
            }
        }
        impl BinaryBackward<$ty> for Mul {
            type InputGrad = $grad;
            type OutputGrad = $grad;
            #[inline(always)]
            fn backward(&self, lhs: $ty, rhs: $ty, _: $ty, grad: $grad) -> ($grad, $grad) {
                (Mul.scalar(grad, ($decode)(rhs)), Mul.scalar(grad, ($decode)(lhs)))
            }
        }
        impl BinaryBackward<$ty> for Div {
            type InputGrad = $grad;
            type OutputGrad = $grad;
            // The divisor's gradient divides twice, multiplies, then negates.
            // PyTorch's `div_tensor_other_backward` does the same, negating
            // the incoming gradient first to the same value. This stays in
            // range wherever the quotient and the derivative do; a squared
            // divisor does not. An out-of-range quotient takes the gradient
            // with it, to zero or to a non-finite value, even where the
            // incoming gradient would have scaled it back. No reassociation
            // or reciprocal substitution is implied.
            #[inline(always)]
            fn backward(&self, lhs: $ty, rhs: $ty, _: $ty, grad: $grad) -> ($grad, $grad) {
                let lhs = ($decode)(lhs);
                let rhs = ($decode)(rhs);
                (grad / rhs, -(grad * ((lhs / rhs) / rhs)))
            }
        }
        impl UnaryBackward<$ty> for Neg {
            type InputGrad = $grad;
            type OutputGrad = $grad;
            #[inline(always)]
            fn backward(&self, _: $ty, _: $ty, grad: $grad) -> $grad {
                recipe::scalar(&Neg, grad, grad, grad)
            }
        }
        fma_rule!($ty, $grad, $decode);
    };
}
macro_rules! fma_rule {
    ($ty:ty, $grad:ty, $decode:expr) => {
        impl TernaryBackward<$ty> for Fma {
            type InputGrad = $grad;
            type OutputGrad = $grad;
            #[inline(always)]
            fn backward(&self, lhs: $ty, multiplier: $ty, _: $ty, _: $ty, grad: $grad) -> ($grad, $grad, $grad) {
                (
                    Mul.scalar(grad, ($decode)(multiplier)),
                    Mul.scalar(grad, ($decode)(lhs)),
                    grad,
                )
            }
        }
    };
}
real_rules!(
    f32,
    f32,
    #[inline(always)]
    |value| value
);
real_rules!(
    f64,
    f64,
    #[inline(always)]
    |value| value
);
real_rules!(crate::F16, f32, crate::F16::to_f32);
real_rules!(crate::BF16, f32, crate::BF16::to_f32);
real_rules!(crate::F8E4M3FN, f32, crate::F8E4M3FN::to_f32);
real_rules!(crate::F8E5M2, f32, crate::F8E5M2::to_f32);
macro_rules! decimal_fma {
    ($n:literal, $($_rest:tt)*) => {
        fma_rule!(
            crate::BigDecimal<$n>,
            crate::BigDecimal<$n>,
            core::convert::identity
        );
    };
}
crate::registered_decimal_widths!(decimal_fma);

/// The donor's F32 Exp adjoint uses the actual output, never a recomputed Exp.
/// FMA with negative zero preserves product semantics, without a zero-seed shortcut.
impl UnaryBackward<f32> for Exp {
    type InputGrad = f32;
    type OutputGrad = f32;
    #[inline(always)]
    fn backward(&self, input: f32, output: f32, grad: f32) -> f32 {
        recipe::scalar(self, input, output, grad)
    }
}
