//! Local first-order rules for constant-RHS unary operations.
//! Captured values receive no gradient. Narrow primals use decoded F32 gradients,
//! ignoring storage rounding/saturation as in the existing arithmetic references.
//! Division explicitly uses full math whatever the forward policy.
//! Power differentiates the ideal real operation on its differentiable domain;
//! the formula is evaluated in the gradient working format, not from output/x.
//! Structural exponents zero/one return +0/the seed directly, even for nonfinite
//! inputs/seeds. Other singular/non-real cases follow the stated arithmetic.
//! <https://github.com/pytorch/pytorch/blob/main/torch/csrc/autograd/FunctionsManual.cpp>
use super::{
    UAdd,
    UDiv,
    UMul,
    UPowf,
    UPowi,
    USub,
};
use crate::ops::UnaryBackward;

// Shared base-gradient helpers; a future tensor-exponent rule can reuse these
// without calculating (or accidentally taking log(x) for) the unused RHS gradient.
macro_rules! power_gradient {
    ($name:ident,$ty:ty) => {
        #[inline(always)]
        fn $name(x: $ty, p: $ty, grad: $ty) -> $ty {
            crate::ops::backward::recipe::scalar(&UPowf(p), x, x, grad)
        }
    };
}
power_gradient!(powf_base_f32, f32);
power_gradient!(powf_base_f64, f64);

macro_rules! rules {
    ($ty:ty,$grad:ty,$decode:expr,$powf:ident) => {
        impl UnaryBackward<$ty> for UAdd<$ty> {
            type InputGrad = $grad;
            type OutputGrad = $grad;
            #[inline(always)]
            fn backward(&self, _: $ty, _: $ty, grad: $grad) -> $grad {
                crate::ops::backward::recipe::identity(&grad)
            }
        }
        impl UnaryBackward<$ty> for USub<$ty> {
            type InputGrad = $grad;
            type OutputGrad = $grad;
            #[inline(always)]
            fn backward(&self, _: $ty, _: $ty, grad: $grad) -> $grad {
                crate::ops::backward::recipe::identity(&grad)
            }
        }
        impl UnaryBackward<$ty> for UMul<$ty> {
            type InputGrad = $grad;
            type OutputGrad = $grad;
            #[inline(always)]
            fn backward(&self, _: $ty, _: $ty, grad: $grad) -> $grad {
                crate::ops::backward::recipe::scalar(&UMul(($decode)(self.0)), grad, grad, grad)
            }
        }
        impl UnaryBackward<$ty> for UDiv<$ty> {
            type InputGrad = $grad;
            type OutputGrad = $grad;
            #[inline(always)]
            fn backward(&self, _: $ty, _: $ty, grad: $grad) -> $grad {
                crate::ops::backward::recipe::scalar(&UDiv(($decode)(self.0)), grad, grad, grad)
            }
        }
        impl UnaryBackward<$ty> for UPowf<$grad> {
            type InputGrad = $grad;
            type OutputGrad = $grad;
            #[inline(always)]
            fn backward(&self, x: $ty, _: $ty, grad: $grad) -> $grad {
                $powf(($decode)(x), self.0, grad)
            }
        }
        impl UnaryBackward<$ty> for UPowi {
            type InputGrad = $grad;
            type OutputGrad = $grad;
            #[inline(always)]
            fn backward(&self, x: $ty, _: $ty, grad: $grad) -> $grad {
                crate::ops::backward::recipe::scalar(self, ($decode)(x), grad, grad)
            }
        }
    };
}
rules!(
    f32,
    f32,
    #[inline(always)]
    |x| x,
    powf_base_f32
);
rules!(
    f64,
    f64,
    #[inline(always)]
    |x| x,
    powf_base_f64
);
rules!(crate::F16, f32, crate::F16::to_f32, powf_base_f32);
rules!(crate::BF16, f32, crate::BF16::to_f32, powf_base_f32);
rules!(crate::F8E4M3FN, f32, crate::F8E4M3FN::to_f32, powf_base_f32);
rules!(crate::F8E5M2, f32, crate::F8E5M2::to_f32, powf_base_f32);
