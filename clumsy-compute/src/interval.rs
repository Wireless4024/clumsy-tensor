//! Integer-backed fixed-point enclosures, independent of generated constants.
//! Arithmetic rounds outwards at the chosen binary grid, without allocation or
//! floating transcendental inputs. Conversion to a target format succeeds only
//! when both endpoints select the same value.
use crate::{
    BigInteger as Int,
    UBigInteger as Uint,
    ops::RoundMode,
};

fn small<const N: usize>(value: u64) -> Int<N> {
    assert!(
        u64::from(64 - value.leading_zeros()) < 32 * N as u64,
        "interval signed capacity exhausted"
    );
    Int::from(value)
}
fn magnitude<const N: usize>(value: Int<N>) -> Uint<N> {
    assert!(value != Int::MIN, "interval signed capacity exhausted");
    Uint {
        limbs: if value < Int::ZERO { (-value).limbs } else { value.limbs },
    }
}
fn add<const N: usize>(a: Int<N>, b: Int<N>) -> Int<N> {
    let result = a + b;
    assert!(
        (a < Int::ZERO) != (b < Int::ZERO) || (result < Int::ZERO) == (a < Int::ZERO),
        "interval addition overflow"
    );
    assert!(result != Int::MIN, "interval signed capacity exhausted");
    result
}
fn product<const N: usize>(a: Int<N>, b: Int<N>) -> Int<N> {
    assert!(
        magnitude(a).bits() + magnitude(b).bits() < 32 * N as u64,
        "interval multiplication capacity exhausted"
    );
    a * b
}
fn shift<const N: usize>(value: Int<N>, bits: u32) -> Int<N> {
    assert!(
        magnitude(value).bits() + u64::from(bits) < 32 * N as u64,
        "interval shift capacity exhausted"
    );
    value << bits
}

/// Failure to certify a finite target value; increase calculation precision
/// when the enclosure still straddles a rounding or truncation boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum IntervalError {
    #[error("precision insufficient to certify the target value")]
    InsufficientPrecision,
    #[error("value or quantization grid is out of range")]
    OutOfRange,
    #[error("target format must be binary32 or binary64")]
    InvalidFormat,
}
type Result<T> = core::result::Result<T, IntervalError>;

/// Closed bounds `[lo, hi] * 2^-bits` with fixed-width signed integer endpoints.
///
/// Binary operations require the same grid. Capacity checks panic rather than
/// wrapping an enclosure; callers must reserve space for widened products and
/// shifts. Division currently requires a nonnegative dividend and strictly
/// positive divisor; square root requires nonnegative bounds. This is numerical
/// working storage, not a tensor dtype or an automatically growing bigint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Interval<const N: usize> {
    lo: Int<N>,
    hi: Int<N>,
    bits: u32,
}
impl<const N: usize> Interval<N> {
    /// Endpoints exclude `Int::MIN`, whose positive magnitude is not signed-representable.
    pub fn from_bounds(lo: Int<N>, hi: Int<N>, bits: u32) -> Self {
        assert!(lo > Int::MIN && lo <= hi, "invalid interval bounds");
        assert!(u64::from(bits) + 1 < 32 * N as u64, "interval grid exceeds capacity");
        Self { lo, hi, bits }
    }
    pub fn lower(&self) -> Int<N> {
        self.lo
    }
    pub fn upper(&self) -> Int<N> {
        self.hi
    }
    pub fn fractional_bits(&self) -> u32 {
        self.bits
    }
    pub fn integer(value: u32, bits: u32) -> Self {
        let value = shift(small(u64::from(value)), bits);
        Self::from_bounds(value, value, bits)
    }
    pub fn ratio(numerator: u32, denominator: u32, bits: u32) -> Self {
        Self::integer(numerator, bits).div_small(denominator)
    }
    pub fn dyadic(value: Dyadic, bits: u32) -> Self {
        let negative = Self::integer(0, bits).subtract_dyadic(value);
        Self {
            lo: -negative.hi,
            hi: -negative.lo,
            bits,
        }
    }
    /// Widen by nonnegative counts of grid units, e.g. a bounded series tail.
    pub fn widen(self, lower: u32, upper: u32) -> Self {
        Self {
            lo: add(self.lo, -small(u64::from(lower))),
            hi: add(self.hi, small(u64::from(upper))),
            ..self
        }
    }
    #[allow(
        clippy::should_implement_trait,
        reason = "intentional inherent outward-rounded arithmetic API"
    )]
    pub fn add(self, rhs: Self) -> Self {
        assert_eq!(self.bits, rhs.bits);
        Self {
            lo: add(self.lo, rhs.lo),
            hi: add(self.hi, rhs.hi),
            ..self
        }
    }
    #[allow(
        clippy::should_implement_trait,
        reason = "intentional inherent outward-rounded arithmetic API"
    )]
    pub fn sub(self, rhs: Self) -> Self {
        assert_eq!(self.bits, rhs.bits);
        Self {
            lo: add(self.lo, -rhs.hi),
            hi: add(self.hi, -rhs.lo),
            ..self
        }
    }
    pub fn mul_small(self, value: u32) -> Self {
        let value = small(u64::from(value));
        Self {
            lo: product(self.lo, value),
            hi: product(self.hi, value),
            ..self
        }
    }
    pub fn div_small(self, value: u32) -> Self {
        let value = small(u64::from(value));
        Self {
            lo: self.lo.div_floor(value),
            hi: self.hi.div_ceil(value),
            ..self
        }
    }
    pub fn scale(self, exponent: i32) -> Self {
        if exponent >= 0 {
            Self {
                lo: shift(self.lo, exponent as u32),
                hi: shift(self.hi, exponent as u32),
                ..self
            }
        } else {
            let divisor = shift(Int::ONE, exponent.unsigned_abs());
            Self {
                lo: self.lo.div_floor(divisor),
                hi: self.hi.div_ceil(divisor),
                ..self
            }
        }
    }
    #[allow(
        clippy::should_implement_trait,
        reason = "intentional inherent outward-rounded arithmetic API"
    )]
    pub fn mul(self, rhs: Self) -> Self {
        assert_eq!(self.bits, rhs.bits);
        let values = [
            product(self.lo, rhs.lo),
            product(self.lo, rhs.hi),
            product(self.hi, rhs.lo),
            product(self.hi, rhs.hi),
        ];
        let scale = shift(Int::ONE, self.bits);
        Self {
            lo: values.iter().min().unwrap().div_floor(scale),
            hi: values.iter().max().unwrap().div_ceil(scale),
            ..self
        }
    }
    #[allow(
        clippy::should_implement_trait,
        reason = "intentional inherent outward-rounded arithmetic API"
    )]
    pub fn div(self, rhs: Self) -> Self {
        assert_eq!(self.bits, rhs.bits);
        assert!(self.lo >= Int::ZERO && rhs.lo > Int::ZERO);
        Self {
            lo: shift(self.lo, self.bits).div_floor(rhs.hi),
            hi: shift(self.hi, self.bits).div_ceil(rhs.lo),
            ..self
        }
    }
    pub fn sqrt(self) -> Self {
        assert!(self.lo >= Int::ZERO);
        let lower = Uint {
            limbs: shift(self.lo, self.bits).limbs,
        }
        .isqrt();
        let radicand = Uint {
            limbs: shift(self.hi, self.bits).limbs,
        };
        let upper = radicand.isqrt();
        let upper = if upper * upper == radicand {
            upper
        } else {
            upper + Uint::ONE
        };
        Self {
            lo: Int { limbs: lower.limbs },
            hi: Int { limbs: upper.limbs },
            ..self
        }
    }
    /// Deliberate nonnegative binary truncation, e.g. a range-reduction head.
    pub fn truncate(self, fractional_bits: i32) -> Result<Dyadic> {
        let discarded = i64::from(self.bits) - i64::from(fractional_bits);
        if discarded < 0 || self.lo < Int::ZERO {
            return Err(IntervalError::OutOfRange);
        }
        let lo = self.lo >> discarded as u64;
        let hi = self.hi >> discarded as u64;
        if lo != hi {
            return Err(IntervalError::InsufficientPrecision);
        }
        let value = magnitude(lo);
        if value.bits() > 64 {
            return Err(IntervalError::OutOfRange);
        }
        let exponent = fractional_bits.checked_neg().ok_or(IntervalError::OutOfRange)?;
        Ok(Dyadic::new(false, u64::from(value), exponent))
    }
    /// Certified nearest-even rounding to a finite binary32 or binary64 value.
    pub fn rounded(self, base: u32) -> Result<Dyadic> {
        self.rounded_with(base, RoundMode::NearestEven)
    }
    pub fn rounded_with(self, base: u32, mode: RoundMode) -> Result<Dyadic> {
        let lo = round(self.lo, self.bits, base, mode)?;
        let hi = round(self.hi, self.bits, base, mode)?;
        if lo != hi {
            return Err(IntervalError::InsufficientPrecision);
        }
        Ok(lo)
    }
    /// Return a decimal coefficient whose value `coefficient * 10^-places`
    /// rounds identically to this enclosure in the requested binary format.
    /// Text formatting is left to the caller; no allocation is required.
    pub fn decimal_coefficient(self, base: u32, places: u32) -> Result<Int<N>> {
        let mut scale = Int::ONE;
        for _ in 0..places {
            scale = product(scale, Int::TEN);
        }
        let midpoint = add(self.lo, self.hi) >> 1u32;
        let numerator = product(midpoint, scale);
        let decimal = if self.bits == 0 {
            numerator
        } else {
            let half = shift(Int::ONE, self.bits - 1);
            add(numerator, half) >> self.bits
        };
        let scaled = shift(decimal, self.bits);
        let emitted = Self {
            lo: scaled.div_floor(scale),
            hi: scaled.div_ceil(scale),
            ..self
        };
        if emitted.rounded(base)? != self.rounded(base)? {
            return Err(IntervalError::InsufficientPrecision);
        }
        Ok(decimal)
    }
    pub fn subtract_dyadic(self, value: Dyadic) -> Self {
        let exponent = i64::from(self.bits) + i64::from(value.exponent);
        let exponent = u32::try_from(exponent).expect("dyadic does not fit the interval grid");
        let integer = shift(small(value.mantissa), exponent);
        let integer = if value.negative { -integer } else { integer };
        Self {
            lo: add(self.lo, -integer),
            hi: add(self.hi, -integer),
            ..self
        }
    }
    /// Certify `floor(value * 2^width)` for a nonnegative enclosure.
    pub fn floor_bits(self, width: u32) -> Result<Uint<N>> {
        if self.lo < Int::ZERO || width > self.bits {
            return Err(IntervalError::OutOfRange);
        }
        let lo = self.lo >> (self.bits - width);
        let hi = self.hi >> (self.bits - width);
        if lo != hi {
            return Err(IntervalError::InsufficientPrecision);
        }
        Ok(Uint { limbs: lo.limbs })
    }
}
impl<const N: usize> core::ops::Add for Interval<N> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::add(self, rhs)
    }
}
impl<const N: usize> core::ops::Sub for Interval<N> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::sub(self, rhs)
    }
}
impl<const N: usize> core::ops::Mul for Interval<N> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::mul(self, rhs)
    }
}
impl<const N: usize> core::ops::Div for Interval<N> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self::div(self, rhs)
    }
}

/// Exactly `mantissa * 2^exponent`, with a separate sign. `new` canonicalizes
/// the mantissa to odd (or zero), so rounded values across a binade compare equal.
/// Signed zero is not represented.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Dyadic {
    pub negative: bool,
    pub mantissa: u64,
    pub exponent: i32,
}
impl Dyadic {
    pub fn new(negative: bool, mut mantissa: u64, mut exponent: i32) -> Self {
        if mantissa == 0 {
            return Self {
                negative: false,
                mantissa: 0,
                exponent: 0,
            };
        }
        let shift = mantissa.trailing_zeros();
        mantissa >>= shift;
        exponent = exponent.checked_add(shift as i32).expect("dyadic exponent overflow");
        Self {
            negative,
            mantissa,
            exponent,
        }
    }
    /// Exact IEEE encoding. Panics unless this value fits the finite target grid.
    pub fn encoding(self, base: u32) -> u64 {
        let (precision, minimum, maximum) = format(base).expect("invalid target format");
        if self.mantissa == 0 {
            return 0;
        }
        let digits = 64 - self.mantissa.leading_zeros();
        let exponent = i64::from(self.exponent) + i64::from(digits) - 1;
        assert!(
            digits <= precision && self.exponent >= minimum && exponent <= i64::from(maximum),
            "dyadic is not representable in the target format"
        );
        let fraction = precision - 1;
        let normal_minimum = minimum + fraction as i32;
        let sign = u64::from(self.negative) << (base - 1);
        if exponent < i64::from(normal_minimum) {
            sign | (self.mantissa << (self.exponent - minimum) as u32)
        } else {
            sign | (((exponent + i64::from(maximum)) as u64) << fraction)
                | ((self.mantissa << (precision - digits)) & ((1u64 << fraction) - 1))
        }
    }
}
fn format(base: u32) -> Result<(u32, i32, i32)> {
    match base {
        32 => Ok((24, -149, 127)),
        64 => Ok((53, -1074, 1023)),
        _ => Err(IntervalError::InvalidFormat),
    }
}
fn round<const N: usize>(value: Int<N>, bits: u32, base: u32, mode: RoundMode) -> Result<Dyadic> {
    let (digits, minimum, maximum) = format(base)?;
    let negative = value < Int::ZERO;
    let magnitude = magnitude(value);
    if magnitude == Uint::ZERO {
        return Ok(Dyadic::new(false, 0, 0));
    }
    let exponent = (magnitude.bits() as i64 - i64::from(bits) - i64::from(digits)).max(i64::from(minimum));
    let exponent = i32::try_from(exponent).map_err(|_| IntervalError::OutOfRange)?;
    let shift = i64::from(bits) + i64::from(exponent);
    if shift < 0 {
        return Ok(Dyadic::new(negative, u64::from(magnitude), -(bits as i32)));
    }
    let mut mantissa = magnitude >> shift as u64;
    if shift != 0 {
        let remainder = magnitude - (mantissa << shift as u64);
        let half = Uint::ONE << (shift - 1) as u64;
        let increase = match mode {
            RoundMode::NearestEven => remainder > half || remainder == half && mantissa.limbs[0] & 1 != 0,
            RoundMode::NearestAway => remainder >= half,
            RoundMode::TowardZero => false,
            RoundMode::Down => negative && remainder != Uint::ZERO,
            RoundMode::Up => !negative && remainder != Uint::ZERO,
        };
        if increase {
            mantissa = mantissa + Uint::ONE;
        }
    }
    if mantissa.bits() > 54 || i64::from(exponent) + mantissa.bits() as i64 - 1 > i64::from(maximum) {
        return Err(IntervalError::OutOfRange);
    }
    Ok(Dyadic::new(negative, u64::from(mantissa), exponent))
}
