//! Registered decimal elementary operations share one certified scalar body.
use super::{
    Asin,
    Binary,
    BinaryOp,
    Cbrt,
    Cos,
    Elu,
    Erf,
    Exp,
    Exp2,
    Expm1,
    Gelu,
    Log,
    Log1p,
    Log2,
    Log10,
    NormCdf,
    Powf,
    Recip,
    Rsqrt,
    Sigmoid,
    Silu,
    Sin,
    Sqrt,
    Tanh,
    UnaryOp,
};
use crate::DecimalElementary;
macro_rules! activation {
    ($n:literal, $op:ty, $method:ident $(, $field:tt)?) => {
        impl UnaryOp<crate::BigDecimal<$n>> for $op {
            type Output = crate::BigDecimal<$n>;
            const COMPLEX: bool = true;
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.$method($(self.$field,)? &Self::Output::default_context())
                    .expect(concat!("decimal ", stringify!($op), " failed"))
            }
        }
    };
}
macro_rules! registered {
    ($n:literal, $($_rest:tt)*) => {
        activation!($n, Sigmoid, sigmoid_with_context);
        activation!($n, Silu, silu_with_context);
        activation!($n, Gelu, gelu_with_context, variant);
        activation!($n, Elu<crate::BigDecimal<$n>>, elu_with_context, 0);
        activation!($n, Erf, erf_with_context);
        activation!($n, NormCdf, normcdf_with_context);
        impl BinaryOp<crate::BigDecimal<$n>> for Powf {
            type Output = crate::BigDecimal<$n>;
            const OP: Option<Binary> = Some(Binary::Powf);
            const COMPLEX: bool = true;
            #[inline(always)]
            fn scalar(&self, x: Self::Output, exponent: Self::Output) -> Self::Output {
                x.powf(exponent)
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Asin {
            type Output = crate::BigDecimal<$n>;
            const COMPLEX: bool = true;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.asin()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Exp2 {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.exp2()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Cbrt {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.cbrt()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Log2 {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.log2()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Log10 {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.log10()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Recip {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.recip()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Rsqrt {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.rsqrt()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Log1p {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.log1p()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Sin {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.sin()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Cos {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.cos()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Sqrt {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.sqrt()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Log {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.ln()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Exp {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.exp()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Expm1 {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.expm1()
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Tanh {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.tanh()
            }
        }
    };
}
crate::registered_decimal_widths!(registered);

/// Stable decimal sech(x)^2. Its derivatives follow the real function while
/// arithmetic rounds in the stored decimal context. Supported at DECIMAL128/512.
#[derive(Clone, Copy, Debug, Default)]
pub struct TanhSlope;
super::configuration::unit_op!(TanhSlope, "clumsy.math.tanh_slope", ["input"]);
macro_rules! derivatives {
    ($n:literal, $($_rest:tt)*) => {
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Exp2 {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, _x: Self::InputGrad, y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                (g * y) * Self::InputGrad::ln_2(&Self::InputGrad::default_context()).expect("decimal ln(2) constant")
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Cbrt {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, _x: Self::InputGrad, y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                g / (crate::BigDecimal::from(crate::BigInteger::from(3i32)) * (y * y))
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Log2 {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, _y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                (g / x) / Self::InputGrad::ln_2(&Self::InputGrad::default_context()).expect("decimal ln(2) constant")
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Log10 {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, _y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                (g / x) / Self::InputGrad::ln_10(&Self::InputGrad::default_context()).expect("decimal ln(10) constant")
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Recip {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, _x: Self::InputGrad, y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                (-(g * y)) * y
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Rsqrt {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                ((crate::BigDecimal::from_parts(crate::BigInteger::from(-5i32), 1) * g) * y) / x
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Log1p {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, _y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                g / (crate::BigDecimal::ONE + x)
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Sin {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, _y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                g * x.cos()
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Cos {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, _y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                g * (-x.sin())
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Sqrt {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, _x: Self::InputGrad, y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                g / (crate::BigDecimal::TWO * y)
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Log {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, _y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                g / x
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for TanhSlope {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.tanh_slope()
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Exp {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, _x: Self::InputGrad, y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                g * y
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Expm1 {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, _y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                g * x.exp()
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for Tanh {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, _y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                g * x.tanh_slope()
            }
        }
        impl super::UnaryBackward<crate::BigDecimal<$n>> for TanhSlope {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                g * ((-crate::BigDecimal::TWO * x.tanh()) * y)
            }
        }
    };
}
crate::registered_decimal_widths!(derivatives);
