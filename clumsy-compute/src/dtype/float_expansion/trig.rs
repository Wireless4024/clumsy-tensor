use super::{
    ExpansionBase,
    FloatExpansion,
    constants::TWO_OVER_PI,
};
use crate::FusedMulAdd;

// Retain 1152 fractional bits and two integer bits (modulo four). F64 finite
// components have exponents in [-1074, 1023]. The 2304-bit 2/pi table leaves
// more than 1280 absolute phase bits even at the largest input. These bounds
// follow the base exponent range, independently of the expansion limb count.
const FRACTION_WORDS: usize = 36;
fn phase_component(value: f64) -> [u32; FRACTION_WORDS + 1] {
    let bits = value.to_bits();
    let field = (bits >> 52) & 0x7ff;
    let mantissa = (bits & ((1u64 << 52) - 1)) | if field == 0 { 0 } else { 1u64 << 52 };
    let exponent = if field == 0 { -1074 } else { field as i32 - 1075 };
    let mut product = [0u32; 74];
    for j in 0..2 {
        let digit = (mantissa >> (32 * j)) as u32;
        let mut carry = 0u64;
        for (i, word) in TWO_OVER_PI.iter().enumerate() {
            let p = *word as u64 * digit as u64 + product[i + j] as u64 + carry;
            product[i + j] = p as u32;
            carry = p >> 32;
        }
        product[72 + j] = carry as u32;
    }
    let shift = (1152 - exponent) as usize;
    let mut result = [0; FRACTION_WORDS + 1];
    for (i, out) in result.iter_mut().enumerate() {
        let offset = shift + 32 * i;
        let word = offset / 32;
        let bit = offset % 32;
        let low = product.get(word).copied().unwrap_or(0);
        let high = product.get(word + 1).copied().unwrap_or(0);
        *out = low >> bit;
        if bit != 0 {
            *out |= high << (32 - bit);
        }
    }
    result
}

impl<T: ExpansionBase, const N: usize> FloatExpansion<T, N> {
    fn reduce_angle(self) -> (u32, Self) {
        let x = self.normalized();
        // Besides being cheaper, the direct path preserves subnormal angles
        // without first rounding x * (2/pi) to the component exponent range.
        if x.head().abs() <= 0.5 {
            return (0, x);
        }
        let mut phase = [0u32; FRACTION_WORDS + 1];
        for limb in x.limbs {
            let component = phase_component(limb.native());
            let mut carry = false;
            for (out, input) in phase.iter_mut().zip(component) {
                let (a, c1) = if limb.native() < 0.0 {
                    out.overflowing_sub(input)
                } else {
                    out.overflowing_add(input)
                };
                let (b, c2) = if limb.native() < 0.0 {
                    a.overflowing_sub(carry as u32)
                } else {
                    a.overflowing_add(carry as u32)
                };
                *out = b;
                carry = c1 || c2;
            }
        }
        let negative = phase[FRACTION_WORDS - 1] >> 31 != 0;
        let quadrant = phase[FRACTION_WORDS].wrapping_add(negative as u32) & 3;
        if negative {
            let mut carry = true;
            for word in &mut phase[..FRACTION_WORDS] {
                let (next, overflow) = (!*word).overflowing_add(carry as u32);
                *word = next;
                carry = overflow;
            }
        }
        let mut fraction = Self::zero();
        for i in (0..FRACTION_WORDS).rev() {
            // Sixteen-bit digits are exact in either component format.
            let exponent = 32 * i as i32 - 1152;
            fraction = fraction + Self::number((phase[i] >> 16) as f64).ldexp(exponent + 16);
            fraction = fraction + Self::number((phase[i] & 0xffff) as f64).ldexp(exponent);
        }
        let r = fraction * Self::frac_pi_2();
        (quadrant, if negative { -r } else { r })
    }
    /// Sine and cosine in radians, in that order.
    ///
    /// A fixed-point Payne-Hanek-style reducer retains the phase of all finite
    /// F32/F64 inputs, including low expansion limbs at huge magnitudes. Taylor
    /// evaluation on [-pi/4, pi/4] uses expansion arithmetic. There is no
    /// correct-rounding claim, especially near zeros and subnormal results.
    pub fn sin_cos(self) -> (Self, Self) {
        if !self.finite() {
            return (Self::invalid(), Self::invalid());
        }
        let (quadrant, r) = self.reduce_angle();
        let z = -r.sqr();
        let mut s = r;
        let mut c = Self::one();
        let mut st = r;
        let mut ct = Self::one();
        for k in 1..Self::bits() + 32 {
            st = st * z / Self::number(((2 * k) * (2 * k + 1)) as f64);
            ct = ct * z / Self::number(((2 * k - 1) * (2 * k)) as f64);
            let ns = s + st;
            let nc = c + ct;
            if ns.same(s) && nc.same(c) {
                break;
            }
            s = ns;
            c = nc;
        }
        match quadrant {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        }
    }
    /// Sine in radians, using full finite-range reduction.
    pub fn sin(self) -> Self {
        self.sin_cos().0
    }
    /// Cosine in radians, using full finite-range reduction.
    pub fn cos(self) -> Self {
        self.sin_cos().1
    }
    /// Tangent in radians. The quotient must remain finite.
    pub fn tan(self) -> Self {
        let (s, c) = self.sin_cos();
        s / c
    }
    /// Four-quadrant arctangent, `atan2(y, x)`, in [-pi, pi].
    ///
    /// `self` is y. The origin is outside the domain; signed zero is not
    /// retained. A native angle seeds Newton corrections using both coordinates.
    pub fn atan2(self, x: Self) -> Self {
        if !self.finite() || !x.finite() {
            return Self::invalid();
        }
        let y = self.normalized();
        let x = x.normalized();
        if y.is_zero() {
            return if x.head() > 0.0 {
                Self::zero()
            } else if x.head() < 0.0 {
                Self::pi()
            } else {
                Self::invalid()
            };
        }
        if x.is_zero() {
            return if y.head() < 0.0 {
                -Self::frac_pi_2()
            } else {
                Self::frac_pi_2()
            };
        }
        let e = crate::math::full::ilogb_f64(x.head().abs().max(y.head().abs()));
        let below = y.head() < 0.0;
        let x = x.ldexp(-e);
        let y = y.ldexp(-e);
        if y.is_zero() {
            // `y / x` is below the component range, so the angle rounds onto the
            // x axis. `y` still decides from which side: -pi, not +pi, below it.
            return if x.head() > 0.0 {
                Self::zero()
            } else if below {
                -Self::pi()
            } else {
                Self::pi()
            };
        }
        let mut angle = Self::number(crate::math::full::atan2_f64(y.head(), x.head()));
        for _ in 0..Self::iterations() {
            let (s, c) = angle.sin_cos();
            let error = y.mul_add_full(c, -(x * s));
            let slope = x.mul_add_full(c, y * s);
            let next = angle + error / slope;
            if next.same(angle) {
                break;
            }
            angle = next;
        }
        angle
    }
    /// Arctangent in [-pi/2, pi/2].
    pub fn atan(self) -> Self {
        self.atan2(Self::one())
    }
    /// Arcsine for |x| <= 1, in [-pi/2, pi/2].
    pub fn asin(self) -> Self {
        if !self.finite() || self.abs() > Self::one() {
            return Self::invalid();
        }
        self.atan2(((Self::one() - self) * (Self::one() + self)).sqrt())
    }
    /// Arccosine for |x| <= 1, in [0, pi].
    pub fn acos(self) -> Self {
        if !self.finite() || self.abs() > Self::one() {
            return Self::invalid();
        }
        ((Self::one() - self) * (Self::one() + self)).sqrt().atan2(self)
    }
}
