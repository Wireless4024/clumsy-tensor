//! Derivatives of the real functions, not of rounding. ELU selects its
//! nonnegative branch at zero. Scalar affine parameters are not Tensor inputs.
use crate::ops::{
    Affine,
    Clamp,
    Elu,
    Erf,
    NormCdf,
    UnaryBackward,
};

macro_rules! real {
    ($ty:ty) => {
        impl UnaryBackward<$ty> for Erf {
            type InputGrad = $ty;
            type OutputGrad = $ty;
            #[inline(always)]
            fn backward(&self, x: $ty, y: $ty, g: $ty) -> $ty {
                super::recipe::scalar(self, x, y, g)
            }
        }
        impl UnaryBackward<$ty> for NormCdf {
            type InputGrad = $ty;
            type OutputGrad = $ty;
            #[inline(always)]
            fn backward(&self, x: $ty, y: $ty, g: $ty) -> $ty {
                super::recipe::scalar(self, x, y, g)
            }
        }
        impl UnaryBackward<$ty> for Elu<$ty> {
            type InputGrad = $ty;
            type OutputGrad = $ty;
            #[inline(always)]
            fn backward(&self, x: $ty, y: $ty, g: $ty) -> $ty {
                super::recipe::scalar(self, x, y, g)
            }
        }
        impl UnaryBackward<$ty> for Affine<$ty> {
            type InputGrad = $ty;
            type OutputGrad = $ty;
            #[inline(always)]
            fn backward(&self, x: $ty, y: $ty, g: $ty) -> $ty {
                super::recipe::scalar(self, x, y, g)
            }
        }
        impl UnaryBackward<$ty> for Clamp<$ty> {
            type InputGrad = $ty;
            type OutputGrad = $ty;
            #[inline(always)]
            fn backward(&self, x: $ty, y: $ty, g: $ty) -> $ty {
                super::recipe::scalar(self, x, y, g)
            }
        }
    };
}
real!(f32);
real!(f64);

macro_rules! narrow {($($ty:ty),+) => {$(
    impl UnaryBackward<$ty> for Erf {
        type InputGrad=f32;type OutputGrad=f32;
        #[inline(always)] fn backward(&self,x:$ty,_y:$ty,g:f32)->f32 {self.backward(x.to_f32(),0.,g)}
    }
    impl UnaryBackward<$ty> for NormCdf {
        type InputGrad=f32;type OutputGrad=f32;
        #[inline(always)] fn backward(&self,x:$ty,_y:$ty,g:f32)->f32 {self.backward(x.to_f32(),0.,g)}
    }
    impl UnaryBackward<$ty> for Elu<f32> {
        type InputGrad=f32;type OutputGrad=f32;
        #[inline(always)] fn backward(&self,x:$ty,_y:$ty,g:f32)->f32 {self.backward(x.to_f32(),0.,g)}
    }
    impl UnaryBackward<$ty> for Affine<$ty> {
        type InputGrad=f32;type OutputGrad=f32;
        #[inline(always)] fn backward(&self,_x:$ty,_y:$ty,g:f32)->f32 {g*self.mul.to_f32()}
    }
    impl UnaryBackward<$ty> for Clamp<$ty> {
        type InputGrad=f32;type OutputGrad=f32;
        #[inline(always)] fn backward(&self,x:$ty,_y:$ty,g:f32)->f32 {
            if x >= self.min() && x <= self.max() {g} else {0.0}
        }
    }
)+};}
narrow!(crate::F16, crate::BF16);
