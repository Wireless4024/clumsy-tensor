//! Complex arithmetic uses the same homogeneous binary operators as real
//! arithmetic. Mixed pairs keep the complex operand's component precision.
use super::{
    Abs,
    Add,
    Binary,
    BinaryOp,
    Div,
    Mul,
    Neg,
    Sub,
    UnaryOp,
};
use crate::{
    ArithmeticIdentity,
    BigDecimal,
    Complex,
};

/// Complex conjugate, including the sign of an imaginary zero.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Conj;
super::configuration::unit_op!(Conj, "clumsy.math.conj", ["input"]);

/// Sum of component squares in the real dtype, without rounding a magnitude first.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AbsSquared;
super::configuration::unit_op!(AbsSquared, "clumsy.math.abs_squared", ["input"]);

macro_rules! mixed {
    ($op:ident, $lhs:ident: $left:ty, $rhs:ident: $right:ty, $real:ty, $value:expr) => {
        impl BinaryOp<$left, $right> for $op {
            type Output = Complex<$real>;
            const OP: Option<Binary> = Some(Binary::$op);
            fn scalar(&self, $lhs: $left, $rhs: $right) -> Self::Output {
                $value
            }
        }
    };
}

macro_rules! complex_ops {
    ($real:ty) => {
        impl UnaryOp<Complex<$real>> for Conj {
            type Output = Complex<$real>;
            fn scalar(&self, z: Self::Output) -> Self::Output {
                z.conj()
            }
        }
        impl UnaryOp<Complex<$real>> for Neg {
            type Output = Complex<$real>;
            fn scalar(&self, z: Self::Output) -> Self::Output {
                -z
            }
        }
        impl UnaryOp<Complex<$real>> for Abs {
            type Output = $real;
            fn scalar(&self, z: Complex<$real>) -> $real {
                z.abs()
            }
        }
        impl UnaryOp<Complex<$real>> for AbsSquared {
            type Output = $real;
            fn scalar(&self, z: Complex<$real>) -> $real {
                z.abs_squared()
            }
        }

        mixed!(Add, z: Complex<$real>, x: $real, $real, Complex::new(z.re + x, z.im));
        mixed!(Add, x: $real, z: Complex<$real>, $real, Complex::new(x + z.re, z.im));
        mixed!(Sub, z: Complex<$real>, x: $real, $real, Complex::new(z.re - x, z.im));
        mixed!(Sub, x: $real, z: Complex<$real>, $real, Complex::new(x - z.re, -z.im));
        mixed!(Mul, z: Complex<$real>, x: $real, $real, Complex::new(z.re * x, z.im * x));
        mixed!(Mul, x: $real, z: Complex<$real>, $real, Complex::new(x * z.re, x * z.im));
        mixed!(Div, z: Complex<$real>, x: $real, $real, Complex::new(z.re / x, z.im / x));
        mixed!(Div, x: $real, z: Complex<$real>, $real, Complex::new(x, <$real>::ZERO) / z);
    };
}
complex_ops!(f32);
complex_ops!(f64);
complex_ops!(BigDecimal<3>);
complex_ops!(BigDecimal<15>);
