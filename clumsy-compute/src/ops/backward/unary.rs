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
    ($ty:ty,$op:ty,|$this:ident,$x:ident,$y:ident,$g:ident|$value:expr) => {
        impl UnaryBackward<$ty> for $op {
            type InputGrad = $ty;
            type OutputGrad = $ty;
            #[inline(always)]
            fn backward(&self, $x: $ty, $y: $ty, $g: $ty) -> $ty {
                let $this = self;
                $value
            }
        }
    };
}
macro_rules! recipe_rule {
    ($ty:ty,$op:ty) => {
        rule!($ty, $op, |op, x, y, g| super::recipe::scalar(op, x, y, g));
    };
}
macro_rules! real {
    ($ty:ty) => {
        rule!($ty, Identity, |_op, _x, _y, g| super::recipe::identity(&g));
        recipe_rule!($ty, Abs);
        recipe_rule!($ty, Relu);
        recipe_rule!($ty, Sqr);
        recipe_rule!($ty, Cube);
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
recipe_rule!(f64, Exp);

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

macro_rules! basic_rules {
    ($n:literal, $($_rest:tt)*) => {
        recipe_rule!(crate::BigDecimal<$n>, crate::ops::Sigmoid);
        recipe_rule!(crate::BigDecimal<$n>, crate::ops::Silu);
        recipe_rule!(crate::BigDecimal<$n>, crate::ops::Gelu);
        recipe_rule!(crate::BigDecimal<$n>, crate::ops::Elu<crate::BigDecimal<$n>>);
        recipe_rule!(crate::BigDecimal<$n>, crate::ops::Erf);
        recipe_rule!(crate::BigDecimal<$n>, crate::ops::NormCdf);
        rule!(
            crate::BigDecimal<$n>,
            crate::ops::Affine<crate::BigDecimal<$n>>,
            |op, _x, _y, g| g * op.mul
        );
        rule!(crate::BigDecimal<$n>, Sign, |_op, _x, _y, _g| {
            crate::BigDecimal::ZERO
        });
        rule!(crate::BigDecimal<$n>, Floor, |_op, _x, _y, _g| {
            crate::BigDecimal::ZERO
        });
        rule!(crate::BigDecimal<$n>, Ceil, |_op, _x, _y, _g| {
            crate::BigDecimal::ZERO
        });
        rule!(crate::BigDecimal<$n>, Round, |_op, _x, _y, _g| {
            crate::BigDecimal::ZERO
        });
        rule!(
            crate::BigDecimal<$n>,
            Relu,
            |_op, x, _y, g| if x > crate::BigDecimal::ZERO {
                g
            } else {
                crate::BigDecimal::ZERO
            }
        );
        rule!(
            crate::BigDecimal<$n>,
            crate::ops::Clamp<crate::BigDecimal<$n>>,
            |op, x, _y, g| {
                if op.min() <= x && x <= op.max() {
                    g
                } else {
                    crate::BigDecimal::ZERO
                }
            }
        );
        rule!(
            crate::BigDecimal<$n>,
            crate::ops::UPowf<crate::BigDecimal<$n>>,
            |op, x, y, g| {
                use super::recipe::{
                    DecimalPowerSlope,
                    decimal_power_slope,
                };
                use crate::BigDecimal;
                let power = match decimal_power_slope(op.0) {
                    DecimalPowerSlope::Zero => return BigDecimal::ZERO,
                    DecimalPowerSlope::Identity => return g,
                    DecimalPowerSlope::Power(p) => crate::ops::UPowf(p).scalar(x),
                    DecimalPowerSlope::Quotient if op.0 > BigDecimal::ONE && x == BigDecimal::ZERO => BigDecimal::ZERO,
                    DecimalPowerSlope::Quotient => y / x,
                };
                g * (op.0 * power)
            }
        );
        rule!(
            crate::BigDecimal<$n>,
            crate::ops::UPowi,
            |op, x, _y, g| match op.0 {
                0 => crate::BigDecimal::ZERO,
                1 => g,
                n => g * (crate::Cast::conv::<crate::BigDecimal<$n>>(n) * crate::ops::UPowi(n - 1).scalar(x)),
            }
        );
    };
}
crate::registered_decimal_widths!(basic_rules);
