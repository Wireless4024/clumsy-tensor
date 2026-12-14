//! Configuration-aware analytic VJPs, not derivatives of storage rounding.
//! Native uses native exponential leaves; Accurate uses retained full/bounded
//! leaves. Backward has its own error tests, not the forward's ULP promise.
//! Accurate uses half exponentials and ordered arithmetic to preserve small
//! derivative tails unless `clumsy.math.algebraic_on_accurate` permits relaxation.
//! Native sigmoid/SiLU retain the reference formulas with algebraic arithmetic.
//! `strict-math` restores ordinary evaluation. Input bounds never constrain the seed.
//! Full/Quick/Tanh select distinct formulas.
//! Infinities use analytic derivative limits (then multiply by the seed).
//! <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/ActivationGeluKernel.cu>
use super::*;
use crate::ops::UnaryBackward;

macro_rules! shared {($ty:ty;$($op:ident),+) => {$(
    impl UnaryBackward<$ty> for $op {
        type InputGrad=$ty;type OutputGrad=$ty;
        #[inline(always)] fn backward(&self,x:$ty,y:$ty,g:$ty)->$ty {
            crate::ops::backward::recipe::scalar(self,x,y,g)
        }
    }
)+};}
shared!(f32;Sigmoid,Silu,Tanh,Gelu);
shared!(f64;Sigmoid,Silu,Tanh,Gelu);

macro_rules! narrow {
    ($ty:ty;$($op:ident),+) => {$(
        impl UnaryBackward<$ty> for $op {
            type InputGrad=f32;type OutputGrad=f32;
            #[inline(always)] fn backward(&self,x:$ty,y:$ty,g:f32)->f32 {
                // Accurate recomputes derivative tails; Native sigmoid uses
                // the stored forward output, as does the reference.
                <Self as UnaryBackward<f32>>::backward(self,x.to_f32(),y.to_f32(),g)
            }
        }
    )+};
}
narrow!(F16;Gelu,Sigmoid,Silu,Tanh);
narrow!(BF16;Gelu,Sigmoid,Silu,Tanh);
narrow!(F8E4M3FN;Gelu,Sigmoid,Silu,Tanh);
narrow!(F8E5M2;Gelu,Sigmoid,Silu,Tanh);
