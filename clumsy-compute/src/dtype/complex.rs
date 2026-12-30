use super::{
    ArithmeticIdentity,
    DType,
    OptionalDType,
    Scalar,
    sealed,
};
use crate::memory::MemoryValue;
use core::ops::{
    Add,
    Div,
    Mul,
    Neg,
    Sub,
};

/// One interleaved complex scalar. The real component precedes the imaginary
/// component, with the alignment of a single component. Only `f32` and `f64`
/// pairs are registered as storage elements.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}

impl<T> Complex<T> {
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
}

impl<T: Neg<Output = T>> Complex<T> {
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
}

impl<T: Neg<Output = T>> Neg for Complex<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl<T: Add<Output = T>> Add for Complex<T> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl<T: Sub<Output = T>> Sub for Complex<T> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl<T: Copy + Mul<Output = T> + Add<Output = T> + Sub<Output = T>> Mul for Complex<T> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.re * rhs.re - self.im * rhs.im, self.re * rhs.im + self.im * rhs.re)
    }
}

macro_rules! component {
    ($real:ty, $dtype:ident, $hypot:path) => {
        impl sealed::Scalar for Complex<$real> {}
        impl Scalar for Complex<$real> {
            const DTYPE: DType = DType::$dtype;
        }
        impl OptionalDType for Complex<$real> {
            fn dtype() -> Option<DType> {
                Some(Self::DTYPE)
            }
        }
        // SAFETY: two identical IEEE floats in repr(C) have no padding or pointers.
        unsafe impl MemoryValue for Complex<$real> {}
        impl ArithmeticIdentity for Complex<$real> {
            const ZERO: Self = Self::new(0., 0.);
            const ONE: Self = Self::new(1., 0.);
        }
        impl Complex<$real> {
            pub fn abs(self) -> $real {
                $hypot(self.re, self.im)
            }

            /// Sum of component squares, not the square of a rounded magnitude.
            pub fn abs_squared(self) -> $real {
                self.re * self.re + self.im * self.im
            }
        }
    };
}
component!(f32, C64, crate::math::hypot_f32);
component!(f64, C128, libm::hypot);

impl Div for Complex<f32> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        // Every product of two finite F32 values fits exactly in F64.
        let (a, b) = (self.re as f64, self.im as f64);
        let (c, d) = (rhs.re as f64, rhs.im as f64);
        let norm = c * c + d * d;
        Self::new(((a * c + b * d) / norm) as f32, ((b * c - a * d) / norm) as f32)
    }
}

impl Div for Complex<f64> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        // Keep the exponent separate until after division. Scaling each input
        // pair as a whole can erase a small but representable quotient component.
        fn dot(a: f64, c: f64, b: f64, d: f64) -> (f64, i32) {
            let (a, ea) = libm::frexp(a);
            let (b, eb) = libm::frexp(b);
            let (c, ec) = libm::frexp(c);
            let (d, ed) = libm::frexp(d);
            let (x, y) = (a * c, b * d);
            let (ex, ey) = (ea + ec, eb + ed);
            if x == 0. {
                return (x + y, ey);
            }
            if y == 0. {
                return (x + y, ex);
            }
            let e = ex.max(ey);
            (libm::scalbn(x, ex - e) + libm::scalbn(y, ey - e), e)
        }
        let (a, b) = (self.re, self.im);
        let (c, d) = (rhs.re, rhs.im);
        let (norm, e) = dot(c, c, d, d);
        let (re, er) = dot(a, c, b, d);
        let (im, ei) = dot(b, c, -a, d);
        Self::new(libm::scalbn(re / norm, er - e), libm::scalbn(im / norm, ei - e))
    }
}
