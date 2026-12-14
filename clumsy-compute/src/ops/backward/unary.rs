//! Unary VJP adapters. Differentiate the named real function, not rounding.
//! Shared [recipes](super::recipe) own domain and seed-handling conventions;
//! piecewise selection and structural zeros need not multiply by the seed.
//! Narrow primals recompute required intermediates in F32 and return F32 grads.
//! Decimal-specific rules below retain their finite-arithmetic contract.
//! <https://docs.pytorch.org/docs/stable/notes/autograd.html#gradients-for-non-differentiable-functions>
use crate::ops::{
    Abs,
    Ceil,
    Cos,
    Cube,
    Exp,
    Floor,
    Identity,
    Log,
    Log1p,
    Recip,
    Relu,
    Round,
    Rsqrt,
    Sign,
    Sin,
    Sqr,
    Sqrt,
    UnaryBackward,
    UnaryOp,
};

macro_rules! rule {
    ($ty:ty,$op:ident,|$x:ident,$y:ident,$g:ident|$value:expr) => {
        impl UnaryBackward<$ty> for $op {
            type InputGrad = $ty;
            type OutputGrad = $ty;
            #[inline(always)]
            fn backward(&self, $x: $ty, $y: $ty, $g: $ty) -> $ty {
                $value
            }
        }
    };
}
macro_rules! recipe_rule {
    ($ty:ty,$op:ident) => {
        impl UnaryBackward<$ty> for $op {
            type InputGrad = $ty;
            type OutputGrad = $ty;
            #[inline(always)]
            fn backward(&self, x: $ty, y: $ty, g: $ty) -> $ty {
                super::recipe::scalar(self, x, y, g)
            }
        }
    };
}
macro_rules! real {
    ($ty:ty) => {
        rule!($ty, Identity, |_x, _y, g| super::recipe::identity(&g));
        recipe_rule!($ty, Abs);
        recipe_rule!($ty, Relu);
        rule!($ty, Sqr, |x, y, g| super::recipe::scalar(&Sqr, x, y, g));
        rule!($ty, Cube, |x, y, g| super::recipe::scalar(&Cube, x, y, g));
        recipe_rule!($ty, Sqrt);
        recipe_rule!($ty, Rsqrt);
        recipe_rule!($ty, Recip);
        recipe_rule!($ty, Log);
        recipe_rule!($ty, Sin);
        recipe_rule!($ty, Cos);
        recipe_rule!($ty, Sign);
        recipe_rule!($ty, Ceil);
        recipe_rule!($ty, Floor);
        recipe_rule!($ty, Round);
    };
}
real!(f32);
real!(f64);
recipe_rule!(f32, Log1p);
// Preserve the existing actual-output F32 Exp VJP in backward.rs.
rule!(f64, Exp, |x, y, g| super::recipe::scalar(&Exp, x, y, g));

macro_rules! narrow {
    ($ty:ty;$($op:ident),+) => {$(
        impl UnaryBackward<$ty> for $op {
            type InputGrad=f32;type OutputGrad=f32;
            #[inline(always)] fn backward(&self,x:$ty,_y:$ty,g:f32)->f32 {
                let x=x.to_f32();
                <Self as UnaryBackward<f32>>::backward(self,x,self.scalar(x),g)
            }
        }
    )+};
}
// Sin/Cos intentionally have no narrow forward capability.
narrow!(crate::F16;Identity,Abs,Sqr,Cube,Relu,Sign,Ceil,Floor,Round,Sqrt,Rsqrt,Recip,Exp,Log);
narrow!(crate::BF16;Identity,Abs,Sqr,Cube,Relu,Sign,Ceil,Floor,Round,Sqrt,Rsqrt,Recip,Exp,Log);
narrow!(crate::F8E4M3FN;Identity,Abs,Sqr,Cube,Relu,Sign,Ceil,Floor,Round,Sqrt,Rsqrt,Recip,Exp,Log);
narrow!(crate::F8E5M2;Identity,Abs,Sqr,Cube,Relu,Sign,Ceil,Floor,Round,Sqrt,Rsqrt,Recip,Exp,Log);

// Decimal derivatives use the primal precision and half-even arithmetic.
macro_rules! decimal_rule {
    ($op:ty,|$op_value:ident,$x:ident,$g:ident|$value:expr) => {
        impl<const N: usize> UnaryBackward<crate::BigDecimal<N>> for $op {
            type InputGrad = crate::BigDecimal<N>;
            type OutputGrad = crate::BigDecimal<N>;
            #[inline(always)]
            fn backward(
                &self,
                $x: crate::BigDecimal<N>,
                _: crate::BigDecimal<N>,
                $g: crate::BigDecimal<N>,
            ) -> crate::BigDecimal<N> {
                let $op_value = self;
                $value
            }
        }
    };
}
decimal_rule!(Identity, |_op, _x, g| g);
decimal_rule!(crate::ops::Neg, |_op, _x, g| -g);
decimal_rule!(Abs, |_op, x, g| g * if x > crate::BigDecimal::ZERO {
    crate::BigDecimal::ONE
} else if x < crate::BigDecimal::ZERO {
    crate::BigDecimal::NEG_ONE
} else {
    crate::BigDecimal::ZERO
});
decimal_rule!(Sqr, |_op, x, g| g * (crate::BigDecimal::TWO * x));
decimal_rule!(Cube, |_op, x, g| g
    * ((crate::BigDecimal::from(crate::BigInteger::from(3i32)) * x) * x));
decimal_rule!(crate::ops::UAdd<crate::BigDecimal<N>>, |_op, _x, g| g);
decimal_rule!(crate::ops::USub<crate::BigDecimal<N>>, |_op, _x, g| g);
decimal_rule!(crate::ops::UMul<crate::BigDecimal<N>>, |op, _x, g| g * op.0);
decimal_rule!(crate::ops::UDiv<crate::BigDecimal<N>>, |op, _x, g| g / op.0);
