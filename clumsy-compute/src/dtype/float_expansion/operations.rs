//! Thin scalar adapters; the inherent expansion methods own every algorithm.
//! Full/Approx and Native/Accurate reuse that implementation.
use super::{
    ExpansionBase,
    FloatExpansion,
};
use crate::ops::*;

macro_rules! unary {
    ($($op:ty => $method:ident),+ $(,)?) => {$(
        impl<T: ExpansionBase, const N: usize> UnaryOp<FloatExpansion<T, N>> for $op {
            type Output = FloatExpansion<T, N>;
            fn scalar(&self, x: FloatExpansion<T, N>) -> Self::Output { x.$method() }
        }
    )+};
}
unary!(Abs => abs, Sign => signum, Ceil => ceil, Floor => floor, Trunc => trunc,
    Recip => recip, Sqrt => sqrt, Rsqrt => rsqrt, Cbrt => cbrt,
    Exp => exp, Exp2 => exp2, Expm1 => expm1, Log => ln, Log1p => log1p,
    Log2 => log2, Log10 => log10, Sin => sin, Cos => cos, Tan => tan,
    Asin => asin, Acos => acos, Atan => atan, Sinh => sinh, Cosh => cosh,
    Tanh => tanh, Asinh => asinh, Acosh => acosh, Atanh => atanh);
impl<T: ExpansionBase, const N: usize> UnaryOp<FloatExpansion<T, N>> for Neg {
    type Output = FloatExpansion<T, N>;
    fn scalar(&self, x: FloatExpansion<T, N>) -> Self::Output {
        -x
    }
}
impl<T: ExpansionBase, const N: usize> UnaryOp<FloatExpansion<T, N>> for Round {
    type Output = FloatExpansion<T, N>;
    fn scalar(&self, x: FloatExpansion<T, N>) -> Self::Output {
        x.round(self.0)
    }
}
macro_rules! binary {
    ($op:ty, $rhs:ty, $method:ident) => {
        impl<T: ExpansionBase, const N: usize> BinaryOp<FloatExpansion<T, N>, $rhs> for $op {
            type Output = FloatExpansion<T, N>;
            fn scalar(&self, x: FloatExpansion<T, N>, y: $rhs) -> Self::Output {
                x.$method(y)
            }
        }
    };
}
binary!(Powi, u32, powi);
binary!(Pown, i32, pown);
binary!(Nroot, u32, nroot);
binary!(Ldexp, i32, ldexp);
binary!(Powf, FloatExpansion<T, N>, powf);
binary!(Hypot, FloatExpansion<T, N>, hypot);
binary!(Atan2, FloatExpansion<T, N>, atan2);
