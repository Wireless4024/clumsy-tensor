use super::{
    ArithmeticIdentity,
    BigDecimal,
    DType,
    OptionalDType,
    Scalar,
    sealed,
};
use crate::FusedMulAdd;
use crate::math::full::two_sum;
use crate::memory::MemoryValue;
use core::ops::{
    Add,
    Div,
    Mul,
    Neg,
    Sub,
};

/// One interleaved complex scalar. The real component precedes the imaginary
/// component, with the alignment of a single component. Registered pairs use
/// `f32`, `f64`, `BigDecimal<3>` or `BigDecimal<15>`.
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

// (hi + lo) * 2^exp. The low part matters when a numerator and norm
// round to the same significand but their quotient is just below overflow.
#[derive(Clone, Copy)]
struct ScaledDot {
    hi: f64,
    lo: f64,
    exp: i32,
}

impl ScaledDot {
    fn quotient(self, norm: Self) -> f64 {
        let q = self.hi / norm.hi;
        if q == 0. || !q.is_finite() {
            return q;
        }
        let residual = (-q).mul_add_full(norm.hi, self.hi) + (-q).mul_add_full(norm.lo, self.lo);
        libm::scalbn(q + residual / norm.hi, self.exp - norm.exp)
    }
}

fn scaled_dot(a: f64, b: f64, c: f64, d: f64) -> ScaledDot {
    let (a, ea) = libm::frexp(a);
    let (b, eb) = libm::frexp(b);
    let (c, ec) = libm::frexp(c);
    let (d, ed) = libm::frexp(d);
    let (ex, ey) = (ea + eb, ec + ed);
    // A zero product must not set the scale. Preserve the other product's
    // rounding error; nonfinite sums only use the high part.
    let (x, y) = (a * b, c * d);
    if !x.is_normal() {
        return ScaledDot {
            hi: x + y,
            lo: c.mul_add_full(d, -y),
            exp: ey,
        };
    }
    if !y.is_normal() {
        return ScaledDot {
            hi: x + y,
            lo: a.mul_add_full(b, -x),
            exp: ex,
        };
    }

    // Align one factor before multiplying. Recover both product errors
    // and the addition error before rounding the high part for rescaling.
    let (a, c, exp) = if ex < ey {
        (libm::scalbn(a, ex - ey), c, ey)
    } else {
        (a, libm::scalbn(c, ey - ex), ex)
    };
    let (x, y) = (a * b, c * d);
    let (sum, carry) = two_sum(x, y);
    let errors = a.mul_add_full(b, -x) + c.mul_add_full(d, -y);
    let (hi, lo) = two_sum(sum, carry + errors);
    ScaledDot { hi, lo, exp }
}

macro_rules! component {
    ($real:ty, $dtype:ident) => {
        impl sealed::Scalar for Complex<$real> {}
        impl Scalar for Complex<$real> {
            const DTYPE: DType = DType::$dtype;
        }
        impl OptionalDType for Complex<$real> {
            fn dtype() -> Option<DType> {
                Some(Self::DTYPE)
            }
        }
        // SAFETY: the two identical padding-free components have no pointers,
        // and repr(C) adds no padding between or after them.
        unsafe impl MemoryValue for Complex<$real> {
            // A view of adjacent components can start one component into an allocation.
            const ALIGN_AS_PACKET: bool = false;
        }
        impl ArithmeticIdentity for Complex<$real> {
            const ZERO: Self = Self::new(<$real>::ZERO, <$real>::ZERO);
            const ONE: Self = Self::new(<$real>::ONE, <$real>::ZERO);
        }
    };
}
component!(f32, C64);
component!(f64, C128);
component!(BigDecimal<3>, CDECIMAL128);
component!(BigDecimal<15>, CDECIMAL512);

macro_rules! float_component {
    ($real:ty, $hypot:path) => {
        impl Mul for Complex<$real> {
            fn mul(self, rhs: Self) -> Self {
                fn dot(a: $real, b: $real, c: $real, d: $real) -> $real {
                    let sum = a * b + c * d;
                    // A product can overflow before cancellation. Rescale only
                    // the affected component, preserving ordinary IEEE arithmetic.
                    if !sum.is_finite() && [a, b, c, d].into_iter().all(<$real>::is_finite) {
                        let s = scaled_dot(a as f64, b as f64, c as f64, d as f64);
                        libm::scalbn(s.hi, s.exp) as $real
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
float_component!(f32, crate::math::hypot_f32);
float_component!(f64, libm::hypot);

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
        let norm = scaled_dot(c, c, d, d);
        let re = scaled_dot(a, c, b, d);
        let im = scaled_dot(b, c, -a, d);
        Self::new(re.quotient(norm), im.quotient(norm))
    }
}
