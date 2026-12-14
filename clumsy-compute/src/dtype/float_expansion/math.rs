use super::{
    ExpansionBase,
    FloatExpansion,
    base::Constant,
};
use crate::FusedMulAdd;

impl<T: ExpansionBase, const N: usize> FloatExpansion<T, N> {
    fn root2(self, reciprocal: bool) -> Self {
        if !self.finite() {
            return Self::invalid();
        }
        let x = self.normalized();
        if x.head() < 0.0 || (reciprocal && x.is_zero()) {
            return Self::invalid();
        }
        if x.is_zero() {
            return x;
        }
        let exponent = crate::math::full::ilogb_f64(x.head()).div_euclid(2);
        let a = x.ldexp(-2 * exponent);
        let mut y = Self::number(libm::sqrt(a.head()));
        for _ in 0..Self::iterations() {
            let residual = (-y).mul_add_full(y, a);
            let next = y + residual / y.ldexp(1);
            if next.same(y) {
                break;
            }
            y = next;
        }
        if reciprocal {
            y.recip().ldexp(-exponent)
        } else {
            y.ldexp(exponent)
        }
    }
    /// Nonnegative square root. Scaling keeps the Newton iteration near one,
    /// including for subnormal input; corrections use a fused square residual.
    pub fn sqrt(self) -> Self {
        self.root2(false)
    }
    /// Reciprocal square root of a strictly positive input.
    pub fn rsqrt(self) -> Self {
        self.root2(true)
    }
    /// Real positive-degree integer root. Negative inputs require odd degree.
    ///
    /// Degree two uses square-root Newton; other degrees use the shared
    /// logarithm/exponential algorithms, not a base-precision power.
    pub fn nroot(self, degree: u32) -> Self {
        if degree == 0 || !self.finite() {
            return Self::invalid();
        }
        let x = self.normalized();
        if degree == 1 || x.is_zero() {
            return x;
        }
        if degree == 2 {
            return x.sqrt();
        }
        let negative = x.head() < 0.0;
        if negative && degree & 1 == 0 {
            return Self::invalid();
        }
        let result = (x.abs().ln() / Self::integer(degree)).exp();
        if negative { -result } else { result }
    }
    /// Real cube root, including negative values.
    pub fn cbrt(self) -> Self {
        self.nroot(3)
    }
    /// Real power of a strictly positive base. Use `pown` for negative bases.
    pub fn powf(self, exponent: Self) -> Self {
        if self <= Self::zero() || !self.finite() || !exponent.finite() {
            return Self::invalid();
        }
        (exponent * self.ln()).exp()
    }
    /// Scaled Euclidean norm of two values. Avoids squaring unscaled extremes.
    /// Repeated `hypot` calls also form a scaled multi-component norm.
    pub fn hypot(self, other: Self) -> Self {
        if !self.finite() || !other.finite() {
            return Self::invalid();
        }
        let a = self.abs();
        let b = other.abs();
        let largest = a.head().max(b.head());
        if largest == 0.0 {
            return Self::zero();
        }
        let e = crate::math::full::ilogb_f64(largest);
        let x = a.ldexp(-e);
        let y = b.ldexp(-e);
        x.mul_add_full(x, y.sqr()).sqrt().ldexp(e)
    }

    // Expm1 Taylor series on |x| <= 1/2; bounded even outside the input contract.
    fn expm1_small(self) -> Self {
        let mut term = self;
        let mut sum = self;
        for k in 2..Self::bits() + 32 {
            term = term * self / Self::number(k as f64);
            let next = sum + term;
            if next.same(sum) {
                break;
            }
            sum = next;
        }
        sum
    }
    /// Natural exponential. Reduces by ln(2), then evaluates a Taylor series on
    /// [-ln(2)/2, ln(2)/2]. Avoiding further scaling preserves subnormal series
    /// terms at large limb counts. Underflow may yield zero; overflow is outside
    /// the finite-range contract.
    pub fn exp(self) -> Self {
        self.exp_scaled(0)
    }
    // Share the reduction with exp(|x|)/2 in hyperbolic functions. Subtracting
    // a rounded ln(2) from x first can cross the finite-result boundary at N=1.
    fn exp_scaled(self, scale: i32) -> Self {
        if !self.finite() {
            return Self::invalid();
        }
        let x = self.normalized();
        if x.head() < (T::MIN_EXP - 2 - scale) as f64 * crate::math::constants::LN_2_F64 {
            return Self::zero();
        }
        // This coarse bound only rejects values safely beyond overflow and
        // bounds the integer conversion. It is not a truncated exact cutoff.
        if x.head() > (T::MAX_EXP + 2 - scale) as f64 * crate::math::constants::LN_2_F64 {
            return Self::invalid();
        }
        let k = libm::round(x.head() / crate::math::constants::LN_2_F64) as i32;
        let factor = Self::number(-k as f64);
        let mut r = x;
        // Retain the product residual and constant tail before cancellation,
        // even with one output limb. Otherwise 1024*rounded_ln2 gives r=0
        // instead of a small negative remainder and spuriously overflows F64.
        for component in T::constant(Constant::Ln2) {
            r = factor.mul_add_full(Self::from(*component), r);
        }
        let y = Self::one() + r.expm1_small();
        if !y.limbs[0].scale(k + scale).is_finite() {
            return Self::invalid();
        }
        y.ldexp(k + scale)
    }
    /// `exp(x) - 1` without cancellation for small x.
    pub fn expm1(self) -> Self {
        if !self.finite() {
            return Self::invalid();
        }
        let x = self.normalized();
        if x.head().abs() <= 0.5 {
            x.expm1_small()
        } else {
            x.exp() - Self::one()
        }
    }
    /// Base-two exponential. Integral powers of two are scaled directly.
    pub fn exp2(self) -> Self {
        if !self.finite() {
            return Self::invalid();
        }
        let x = self.normalized();
        if x.head() < (T::MIN_EXP - 2) as f64 {
            return Self::zero();
        }
        if x >= Self::number((T::MAX_EXP + 1) as f64) {
            return Self::invalid();
        }
        let k = libm::round(x.head()) as i32;
        ((x - Self::number(k as f64)) * Self::ln_2()).exp().ldexp(k)
    }
    /// Natural logarithm of a strictly positive value. Separates the binary
    /// exponent, then refines a native seed using expansion exp and a fused
    /// residual; the seed never determines the final precision.
    pub fn ln(self) -> Self {
        if !self.finite() {
            return Self::invalid();
        }
        let x = self.normalized();
        if x.head() <= 0.0 {
            return Self::invalid();
        }
        if x >= Self::number(0.5) && x <= Self::number(1.5) {
            return (x - Self::one()).log1p();
        }
        let e = crate::math::full::ilogb_f64(x.head());
        let m = x.ldexp(-e);
        let mut y = Self::number(libm::log(m.head()));
        for _ in 0..Self::iterations() {
            let correction = m.mul_add_full((-y).exp(), -Self::one());
            let next = y + correction;
            if next.same(y) {
                break;
            }
            y = next;
        }
        y + Self::ln_2() * Self::number(e as f64)
    }
    /// `ln(1 + x)` for x > -1, preserving small increments.
    pub fn log1p(self) -> Self {
        if !self.finite() {
            return Self::invalid();
        }
        let x = self.normalized();
        if x <= -Self::one() {
            return Self::invalid();
        }
        if x.head().abs() < libm::sqrt(T::MIN_SUBNORMAL.native()) {
            return x;
        }
        if x.head().abs() > 0.5 {
            return (Self::one() + x).ln();
        }
        let t = x / (Self::number(2.0) + x);
        let square = t.sqr();
        let mut term = t;
        let mut sum = t;
        for k in 1..Self::bits() + 32 {
            term = term * square;
            let next = sum + term / Self::number((2 * k + 1) as f64);
            if next.same(sum) {
                break;
            }
            sum = next;
        }
        sum.ldexp(1)
    }
    /// Base-two logarithm of a strictly positive input.
    pub fn log2(self) -> Self {
        self.ln() / Self::ln_2()
    }
    /// Base-ten logarithm of a strictly positive input.
    pub fn log10(self) -> Self {
        self.ln() / Self::ln_10()
    }

    /// Simultaneous hyperbolic sine and cosine, in that order. Small inputs use
    /// expm1; large inputs form exp(|x|)/2 without overflowing exp(|x|).
    pub fn sinh_cosh(self) -> (Self, Self) {
        if !self.finite() {
            return (Self::invalid(), Self::invalid());
        }
        let x = self.normalized();
        let a = x.abs();
        let (s, c) = if a.head() <= 0.5 {
            let t = a.expm1();
            let d = (t + Self::one()).ldexp(1);
            (t * (t + Self::number(2.0)) / d, Self::one() + t.sqr() / d)
        } else {
            let t = a.exp_scaled(-1);
            let q = t.recip().ldexp(-2);
            (t - q, t + q)
        };
        (if x.head() < 0.0 { -s } else { s }, c)
    }
    /// Hyperbolic sine.
    pub fn sinh(self) -> Self {
        self.sinh_cosh().0
    }
    /// Hyperbolic cosine.
    pub fn cosh(self) -> Self {
        self.sinh_cosh().1
    }
    /// Hyperbolic tangent, without overflowing an intermediate exponential.
    pub fn tanh(self) -> Self {
        if !self.finite() {
            return Self::invalid();
        }
        let x = self.normalized();
        let a = x.abs();
        let y = if a.head() <= 0.5 {
            let t = a.ldexp(1).expm1();
            t / (t + Self::number(2.0))
        } else if a.head() > (-T::MIN_EXP + 2) as f64 * crate::math::constants::LN_2_F64 / 2.0 {
            Self::one()
        } else {
            let t = (-a.ldexp(1)).exp();
            (Self::one() - t) / (Self::one() + t)
        };
        if x.head() < 0.0 { -y } else { y }
    }
    /// Inverse hyperbolic sine. Uses log1p near zero and reciprocal scaling for
    /// large inputs, avoiding squares or sums that overflow before the log.
    pub fn asinh(self) -> Self {
        if !self.finite() {
            return Self::invalid();
        }
        let x = self.normalized();
        let a = x.abs();
        let y = if a.head() <= 1.0 {
            (a + a.sqr() / (Self::one() + a.hypot(Self::one()))).log1p()
        } else {
            a.ln() + (Self::one() + a.recip().sqr()).sqrt().log1p()
        };
        if x.head() < 0.0 { -y } else { y }
    }
    /// Inverse hyperbolic cosine for x >= 1.
    pub fn acosh(self) -> Self {
        if !self.finite() || self < Self::one() {
            return Self::invalid();
        }
        let x = self.normalized();
        if x.head() <= 2.0 {
            let t = x - Self::one();
            (t + (t * (t + Self::number(2.0))).sqrt()).log1p()
        } else {
            x.ln() + (Self::one() - x.recip().sqr()).sqrt().log1p()
        }
    }
    /// Inverse hyperbolic tangent for |x| < 1.
    pub fn atanh(self) -> Self {
        if !self.finite() {
            return Self::invalid();
        }
        let x = self.normalized();
        let a = x.abs();
        if a >= Self::one() {
            return Self::invalid();
        }
        let y = (a.log1p() - (-a).log1p()).ldexp(-1);
        if x.head() < 0.0 { -y } else { y }
    }
}
