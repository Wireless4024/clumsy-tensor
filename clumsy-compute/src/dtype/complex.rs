use super::{
    ArithmeticIdentity,
    DType,
    OptionalDType,
    Scalar,
    sealed,
};
use crate::FusedMulAdd;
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
    default fn mul(self, rhs: Self) -> Self {
        Self::new(self.re * rhs.re - self.im * rhs.im, self.re * rhs.im + self.im * rhs.re)
    }
}

// Subtract the rounding error of c*d. Rounding both products before adding
// can erase a component near cancellation.
fn compensated_dot<T>(a: T, b: T, c: T, d: T) -> T
where
    T: FusedMulAdd + Mul<Output = T> + Neg<Output = T> + Sub<Output = T>,
{
    let p = c * d;
    a.mul_add_full(b, p) - (-c).mul_add_full(d, p)
}

// Represent a*b + c*d as a significand and a power of two.
fn scaled_dot(a: f64, b: f64, c: f64, d: f64) -> (f64, i32) {
    let (a, ea) = libm::frexp(a);
    let (b, eb) = libm::frexp(b);
    let (c, ec) = libm::frexp(c);
    let (d, ed) = libm::frexp(d);
    let (ex, ey) = (ea + eb, ec + ed);
    // Nonzero finite significand products are normal. Zero must not set
    // the scale, and infinities have no finite rounding error to subtract.
    let (x, y) = (a * b, c * d);
    if !x.is_normal() {
        return (x + y, ey);
    }
    if !y.is_normal() {
        return (x + y, ex);
    }

    // Align the smaller product by scaling one factor before the fused
    // operation. Scaling the rounded product would lose its low bits.
    if ex < ey {
        (compensated_dot(libm::scalbn(a, ex - ey), b, c, d), ey)
    } else {
        (compensated_dot(a, b, libm::scalbn(c, ey - ex), d), ex)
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
        unsafe impl MemoryValue for Complex<$real> {
            // A view of adjacent components can start one component into an allocation.
            const ALIGN_AS_PACKET: bool = false;
        }
        impl ArithmeticIdentity for Complex<$real> {
            const ZERO: Self = Self::new(0., 0.);
            const ONE: Self = Self::new(1., 0.);
        }
        impl Mul for Complex<$real> {
            fn mul(self, rhs: Self) -> Self {
                fn dot(a: $real, b: $real, c: $real, d: $real) -> $real {
                    let sum = a * b + c * d;
                    // A product can overflow before cancellation. Rescale only
                    // the affected component, preserving ordinary IEEE arithmetic.
                    if !sum.is_finite() && [a, b, c, d].into_iter().all(<$real>::is_finite) {
                        let (s, e) = scaled_dot(a as f64, b as f64, c as f64, d as f64);
                        libm::scalbn(s, e) as $real
                    } else {
                        sum
                    }
                }
                let (a, b) = (self.re, self.im);
                let (c, d) = (rhs.re, rhs.im);
                Self::new(dot(a, c, -b, d), dot(a, d, b, c))
            }
        }
        impl Complex<$real> {
            pub fn abs(self) -> $real {
                $hypot(self.re, self.im)
            }

            /// Sum of component squares, not the square of a rounded magnitude.
            pub fn abs_squared(self) -> $real {
                self.re * self.re + self.im * self.im
            }

            // Compute self * conj(rhs) and |rhs|² only when all the products
            // and their rounding errors fit without rescaling.
            fn division_terms(self, rhs: Self, limit: $real) -> Option<(Self, $real)> {
                let ordinary = |x: $real| x == 0. || (1. / limit..limit).contains(&x.abs());
                let (a, b) = (self.re, self.im);
                let (c, d) = (rhs.re, rhs.im);
                if ordinary(a) && ordinary(b) && ordinary(c) && ordinary(d) {
                    let num = Self::new(compensated_dot(a, c, b, d), compensated_dot(b, c, -a, d));
                    Some((num, compensated_dot(c, c, d, d)))
                } else {
                    None
                }
            }
        }
    };
}
component!(f32, C64, crate::math::hypot_f32);
component!(f64, C128, libm::hypot);

impl Div for Complex<f32> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        // Nonzero products lie in [2^-62, 2^62), so their lowest bit
        // (2^-108) stays normal and even a sum divided by 2^-62 fits.
        const LIMIT: f32 = (1u32 << 31) as f32;
        if let Some((num, norm)) = self.division_terms(rhs, LIMIT) {
            return Self::new(num.re / norm, num.im / norm);
        }

        // Scaling alone can still round a finite quotient to infinity or a
        // subnormal to zero. Every product of finite F32s fits exactly in F64.
        let (a, b) = (self.re as f64, self.im as f64);
        let (c, d) = (rhs.re as f64, rhs.im as f64);
        let norm = c * c + d * d;
        Self::new(((a * c + b * d) / norm) as f32, ((b * c - a * d) / norm) as f32)
    }
}

impl Div for Complex<f64> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        // Products are multiples of 2^-552 and the norm is below 2^449.
        // Even a single surviving low bit yields a normal quotient.
        const LIMIT: f64 = f64::from_bits((1023 + 224) << 52);
        if let Some((num, norm)) = self.division_terms(rhs, LIMIT) {
            // Share one reciprocal, then correct each quotient using its
            // fused residual. Subtracting the excess preserves signed zero.
            let inv = 1. / norm;
            let divide = |x: f64| {
                let q = x * inv;
                let excess = q.mul_add_full(norm, -x);
                (-inv).mul_add_full(excess, q)
            };
            return Self::new(divide(num.re), divide(num.im));
        }

        let (a, b) = (self.re, self.im);
        let (c, d) = (rhs.re, rhs.im);
        let (norm, e) = scaled_dot(c, c, d, d);
        let (re, er) = scaled_dot(a, c, b, d);
        let (im, ei) = scaled_dot(b, c, -a, d);
        Self::new(libm::scalbn(re / norm, er - e), libm::scalbn(im / norm, ei - e))
    }
}
