use super::{
    ExpansionBase,
    FloatExpansion,
    base::Constant,
};
use crate::ops::RoundMode;
use core::{
    cmp::Ordering,
    ops::Neg,
};

impl<T: ExpansionBase, const N: usize> FloatExpansion<T, N> {
    pub(super) fn number(value: f64) -> Self {
        Self::from(T::component(value))
    }
    pub(super) fn integer(value: u32) -> Self {
        Self::number((value >> 16) as f64).ldexp(16) + Self::number((value & 0xffff) as f64)
    }
    pub(super) fn zero() -> Self {
        Self::from(T::ZERO)
    }
    pub(super) fn one() -> Self {
        Self::from(T::ONE)
    }
    pub(super) fn head(self) -> f64 {
        self.limbs[0].native()
    }
    pub(super) fn same(self, rhs: Self) -> bool {
        self.limbs == rhs.limbs
    }
    pub(super) fn bits() -> usize {
        N.saturating_mul(T::MANTISSA)
            .min((T::MAX_EXP - T::MIN_EXP + 1) as usize)
    }
    pub(super) fn iterations() -> usize {
        Self::bits().ilog2() as usize + 3
    }
    pub(super) fn invalid() -> Self {
        // Domain violations are outside the prototype contract, but still
        // terminate when assertions are disabled.
        crate::device_assert!(false, "FloatExpansion math domain or finite range");
        Self {
            limbs: [T::component(f64::NAN); N],
        }
    }
    pub(super) fn finite(self) -> bool {
        self.limbs.iter().all(|x| x.is_finite())
    }
    pub(super) fn constant(which: Constant) -> Self {
        let mut value = Self::zero();
        for (out, input) in value.limbs.iter_mut().zip(T::constant(which)) {
            *out = *input;
        }
        value
    }

    /// Pi, with components through this base's subnormal range.
    pub fn pi() -> Self {
        Self::constant(Constant::Pi)
    }
    /// Pi / 2. Additional limbs past the component exponent range are zero.
    pub fn frac_pi_2() -> Self {
        Self::pi().ldexp(-1)
    }
    /// Pi / 4.
    pub fn frac_pi_4() -> Self {
        Self::pi().ldexp(-2)
    }
    /// Euler's number, not a base-precision constant widened to an expansion.
    pub fn e() -> Self {
        Self::constant(Constant::E)
    }
    /// Natural logarithm of two.
    pub fn ln_2() -> Self {
        Self::constant(Constant::Ln2)
    }
    /// Natural logarithm of ten.
    pub fn ln_10() -> Self {
        Self::constant(Constant::Ln10)
    }

    /// Scale every component by `2^exponent`, then normalize.
    ///
    /// Scaling is exact unless a component underflows. Overflow is outside the
    /// finite-range contract. The exponent range is that of `T`, not of `N`.
    pub fn ldexp(self, exponent: i32) -> Self {
        Self {
            limbs: self.limbs.map(|x| x.scale(exponent)),
        }
        .normalized()
    }
    /// Absolute value of the numerical sum, including unordered input limbs.
    pub fn abs(self) -> Self {
        let x = self.normalized();
        if x.head() < 0.0 { -x } else { x }
    }
    /// -1, 0, or 1 according to the numerical sum. Signed zero is not preserved.
    pub fn signum(self) -> Self {
        let x = self.normalized().head();
        if x > 0.0 {
            Self::one()
        } else if x < 0.0 {
            -Self::one()
        } else {
            Self::zero()
        }
    }
    /// Numerical zero, not a raw-array comparison.
    pub fn is_zero(self) -> bool {
        self.normalized().head() == 0.0
    }

    /// Round to an integer using the requested tie/direction rule.
    ///
    /// Lower components participate even when the leading component is already
    /// an integer. Unlike native scalar Round, expansion arithmetic drops signed
    /// zero and requires finite input.
    pub fn round(self, mode: RoundMode) -> Self {
        let x = self.normalized();
        let integer = Self {
            limbs: x.limbs.map(|v| T::component(libm::trunc(v.native()))),
        }
        .normalized();
        let fraction = x - integer;
        let mut k = libm::floor(fraction.head());
        if fraction < Self::number(k) {
            k -= 1.0;
        } else if fraction >= Self::number(k + 1.0) {
            k += 1.0;
        }
        let floor = integer + Self::number(k);
        // `fraction` lies in [k, k + 1) and both ends are single components, so
        // it is compared with them directly. The remainder `x - floor` can need
        // one component more than `N` holds and then rounds onto one half.
        if fraction == Self::number(k) {
            return floor;
        }
        match mode {
            RoundMode::Down => floor,
            RoundMode::Up => floor + Self::one(),
            RoundMode::TowardZero => {
                if x.head() < 0.0 {
                    floor + Self::one()
                } else {
                    floor
                }
            }
            RoundMode::NearestEven | RoundMode::NearestAway => {
                let middle = Self::number(k + 0.5);
                if fraction < middle {
                    floor
                } else if fraction > middle {
                    floor + Self::one()
                } else {
                    let odd = floor.limbs.iter().map(|x| x.native() % 2.0).sum::<f64>() % 2.0 != 0.0;
                    let up = if mode == RoundMode::NearestEven {
                        odd
                    } else {
                        x.head() > 0.0
                    };
                    if up { floor + Self::one() } else { floor }
                }
            }
        }
    }
    /// Greatest integer no larger than the input.
    pub fn floor(self) -> Self {
        self.round(RoundMode::Down)
    }
    /// Least integer no smaller than the input.
    pub fn ceil(self) -> Self {
        self.round(RoundMode::Up)
    }
    /// Integer part, rounded toward zero.
    pub fn trunc(self) -> Self {
        self.round(RoundMode::TowardZero)
    }
    /// Square, using expansion multiplication.
    pub fn sqr(self) -> Self {
        self * self
    }
    /// Cube, using expansion multiplication.
    pub fn cube(self) -> Self {
        self.sqr() * self
    }
    /// Reciprocal of a nonzero finite input.
    pub fn recip(self) -> Self {
        Self::one() / self
    }

    /// Unsigned integer power, including the full `u32` exponent range.
    /// `x^0` is one, including `0^0`. Intermediates must remain finite.
    pub fn powi(self, mut exponent: u32) -> Self {
        let mut base = self;
        let mut value = Self::one();
        while exponent != 0 {
            if exponent & 1 != 0 {
                value = value * base;
            }
            exponent >>= 1;
            if exponent != 0 {
                base = base.sqr();
            }
        }
        value
    }
    /// Signed integer power. Negative powers take the reciprocal first to avoid
    /// overflowing a positive power whose reciprocal is representable.
    pub fn pown(self, exponent: i32) -> Self {
        let base = if exponent < 0 { self.recip() } else { self };
        base.powi(exponent.unsigned_abs())
    }

    /// Construct a uniform binary-grid value in `[0, 1)` from caller-supplied
    /// independent uniform random words. No global RNG or allocation is used.
    ///
    /// Uses `min(N * T::MANTISSA, -T::MIN_EXP)` random bits, taken from the low
    /// bits of successive words. More components do not extend exponent range.
    pub fn random(mut next_u64: impl FnMut() -> u64) -> Self {
        let bits = Self::bits().min((-T::MIN_EXP) as usize);
        let mut value = Self::zero();
        let mut used = 0;
        while used < bits {
            let count = (bits - used).min(T::MANTISSA).min(32);
            let digit = next_u64() & ((1u64 << count) - 1);
            used += count;
            value = value + Self::number(digit as f64).ldexp(-(used as i32));
        }
        value
    }
}

impl<T: ExpansionBase, const N: usize> Neg for FloatExpansion<T, N> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            limbs: self.limbs.map(|x| -x),
        }
    }
}
impl<T: ExpansionBase, const N: usize> PartialEq for FloatExpansion<T, N> {
    fn eq(&self, rhs: &Self) -> bool {
        self.partial_cmp(rhs) == Some(Ordering::Equal)
    }
}
impl<T: ExpansionBase, const N: usize> PartialOrd for FloatExpansion<T, N> {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        if !self.finite() || !rhs.finite() {
            return None;
        }
        let a = self.normalized();
        let b = rhs.normalized();
        // Opposite signs need no subtraction that could overflow.
        if (a.head() < 0.0) != (b.head() < 0.0) {
            return a.head().partial_cmp(&b.head());
        }
        (a - b).head().partial_cmp(&0.0)
    }
}
