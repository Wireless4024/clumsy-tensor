//! Direct decimal conversions. Only the destination determines the rounding.
//! Integer-only decisions preserve subnormals independently of hardware FTZ.
use super::{
    BigDecimal,
    BigInteger,
    DecimalError,
    Magnitude,
    uint,
};
use crate::{
    CastImpl,
    Complex,
    TryCastImpl,
    memory::Memory,
};

/// Failure of a checked cast to or from a registered decimal.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum DecimalCastError {
    #[error("decimal conversion requires a finite input")]
    NonFinite = 1,
    #[error("decimal conversion exceeds the destination range")]
    Overflow = 2,
    #[error("integer conversion requires a decimal with no fractional part")]
    Fractional = 3,
}
impl DecimalCastError {
    /// Decode a checked-cast status byte. Zero (success) and unknown codes return `None`.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::NonFinite),
            2 => Some(Self::Overflow),
            3 => Some(Self::Fractional),
            _ => None,
        }
    }
}
impl From<DecimalCastError> for u8 {
    fn from(error: DecimalCastError) -> Self {
        error as u8
    }
}

// An exact F64 import needs at most 53+1074*log2(5)<2548 bits.
// Remaining export ratios, after decimal-exponent checks, need under 1600 bits.
const WORDS: usize = 80;
type Words = [u32; WORDS];
type Decimal<const N: usize> = BigDecimal<N>;
fn bits(value: &Words) -> usize {
    value
        .iter()
        .rposition(|&word| word != 0)
        .map_or(0, |i| 32 * i + 32 - value[i].leading_zeros() as usize)
}
fn shift(value: &mut Words, count: usize) {
    assert!(bits(value) + count <= WORDS * 32, "decimal conversion shift capacity");
    let words = count / 32;
    let lane = count % 32;
    for i in (0..WORDS).rev() {
        let low = if i >= words { value[i - words] } else { 0 };
        let high = if lane != 0 && i > words {
            value[i - words - 1] >> (32 - lane)
        } else {
            0
        };
        value[i] = (low << lane) | high;
    }
}
fn power(value: &mut Words, base: u32, mut count: usize) {
    let chunk = if base == 5 { 13 } else { 9 };
    while count != 0 {
        let step = count.min(chunk);
        assert_eq!(
            uint::mul_small(value, base.pow(step as u32)),
            0,
            "decimal conversion power capacity"
        );
        count -= step;
    }
}
fn import<const N: usize>(
    bits: u64,
    fraction: u32,
    exponent_bits: u32,
    bias: i32,
) -> Result<Decimal<N>, DecimalCastError> {
    const {
        assert!(N > 0 && N <= WORDS, "decimal import scratch width");
    }
    let negative = bits >> (fraction + exponent_bits) != 0;
    let field = (bits >> fraction) & ((1u64 << exponent_bits) - 1);
    if field == (1u64 << exponent_bits) - 1 {
        return Err(DecimalCastError::NonFinite);
    }
    let significand = (bits & ((1u64 << fraction) - 1)) | if field == 0 { 0 } else { 1u64 << fraction };
    if significand == 0 {
        return Ok(Decimal::<N>::ZERO);
    }
    let exponent = if field == 0 { 1 - bias } else { field as i32 - bias } - fraction as i32;
    let mut coefficient = BigInteger::<WORDS>::from(significand);
    let scale = if exponent < 0 {
        power(&mut coefficient.limbs, 5, (-exponent) as usize);
        -exponent
    } else {
        shift(&mut coefficient.limbs, exponent as usize);
        0
    };
    if negative {
        coefficient = -coefficient;
    }
    let wide = BigDecimal::<WORDS>::from_parts(coefficient, scale)
        .round(&Decimal::<N>::default_context())
        .expect("finite binary input fits the registered decimal context");
    let coefficient = super::width::coefficient(&wide.coefficient).expect("decimal conversion coefficient capacity");
    Ok(Decimal::<N>::from_parts(coefficient, wide.scale()))
}
fn export<const N: usize>(
    value: Decimal<N>,
    fraction: u32,
    exponent_bits: u32,
    bias: i32,
    maximum_decimal: i64,
    minimum_decimal: i64,
) -> u64 {
    const {
        assert!(N > 0 && N <= WORDS.saturating_sub(34), "decimal export scratch width");
    }
    let (magnitude, negative) = Magnitude::from_signed(value.coefficient);
    let sign = u64::from(negative) << (fraction + exponent_bits);
    if magnitude.is_zero() {
        return 0;
    }
    let infinity = ((1u64 << exponent_bits) - 1) << fraction;
    let adjusted = magnitude.digits() as i64 - 1 - i64::from(value.scale);
    if adjusted > maximum_decimal {
        return sign | infinity;
    }
    if adjusted < minimum_decimal {
        return sign;
    }
    let mut numerator = [0u32; WORDS];
    let mut denominator = [0u32; WORDS];
    denominator[0] = 1;
    let coefficient = if negative {
        -value.coefficient
    } else {
        value.coefficient
    };
    unsafe {
        Memory::copy_to(&coefficient.limbs.as_ptr(), &numerator.as_mut_ptr(), N);
    }
    if value.scale >= 0 {
        power(&mut denominator, 10, value.scale as usize);
    } else {
        power(&mut numerator, 10, (-i64::from(value.scale)) as usize);
    }
    let mut exponent = bits(&numerator) as i32 - bits(&denominator) as i32;
    let mut shifted = if exponent >= 0 { denominator } else { numerator };
    shift(&mut shifted, exponent.unsigned_abs() as usize);
    if (if exponent >= 0 {
        uint::cmp(&numerator, &shifted)
    } else {
        uint::cmp(&shifted, &denominator)
    })
    .is_lt()
    {
        exponent -= 1;
    }
    let maximum = bias;
    let minimum = 1 - bias;
    if exponent > maximum {
        return sign | infinity;
    }
    let unit = exponent.max(minimum) - fraction as i32;
    if unit < 0 {
        shift(&mut numerator, (-unit) as usize);
    } else {
        shift(&mut denominator, unit as usize);
    }
    let mut normalized = denominator;
    let mut quotient = [0u32; WORDS];
    uint::div_rem(&mut numerator, &mut normalized, &mut quotient);
    assert!(
        quotient[2..].iter().all(|&word| word == 0),
        "decimal conversion quotient capacity"
    );
    let mut significand = u64::from(quotient[0]) | (u64::from(quotient[1]) << 32);
    assert_eq!(
        uint::mul_small(&mut numerator, 2),
        0,
        "decimal conversion remainder capacity"
    );
    let comparison = uint::cmp(&numerator, &denominator);
    if comparison.is_gt() || (comparison.is_eq() && significand & 1 != 0) {
        significand += 1;
    }
    if exponent < minimum {
        return sign | significand;
    }
    if significand == 1u64 << (fraction + 1) {
        significand >>= 1;
        exponent += 1;
    }
    if exponent > maximum {
        return sign | infinity;
    }
    sign | (((exponent + bias) as u64) << fraction) | (significand - (1u64 << fraction))
}

impl CastImpl<Decimal<15>> for Decimal<3> {
    fn cast_into(self) -> Decimal<15> {
        Decimal::from_parts(self.widen::<15>().coefficient(), self.scale())
    }
}
impl TryCastImpl<Decimal<3>> for Decimal<15> {
    type Error = DecimalCastError;
    fn try_cast_into(self) -> Result<Decimal<3>, Self::Error> {
        self.widen::<15>()
            .round_then_narrow()
            .map_err(|_| DecimalCastError::Overflow)
    }
}

macro_rules! integer_conversions {
    ($limbs:literal; $($int:ty),+) => {$(
        impl CastImpl<Decimal<$limbs>> for $int {
            fn cast_into(self) -> Decimal<$limbs> {
                BigInteger::from(self).into()
            }
        }
        impl TryCastImpl<$int> for Decimal<$limbs> {
            type Error = DecimalCastError;
            fn try_cast_into(self) -> Result<$int, Self::Error> {
                let integer = self.exact_rescale(0).map_err(|error| match error {
                    DecimalError::Inexact => DecimalCastError::Fractional,
                    _ => DecimalCastError::Overflow,
                })?.coefficient();
                // BigInteger's primitive conversions truncate. Round-trip all limbs
                // to reject both lost high bits and a changed sign.
                let value = <$int>::from(integer);
                (BigInteger::from(value) == integer).then_some(value).ok_or(DecimalCastError::Overflow)
            }
        }
    )+};
}
// A pair fails as one scalar if either component fails. In the reverse
// direction the two component conversions are both infallible.
macro_rules! complex_pair {
    ($source:ty, $target:ty) => {
        impl TryCastImpl<Complex<$target>> for Complex<$source> {
            type Error = DecimalCastError;
            fn try_cast_into(self) -> Result<Complex<$target>, Self::Error> {
                Ok(Complex::new(self.re.try_cast_into()?, self.im.try_cast_into()?))
            }
        }
        impl CastImpl<Complex<$source>> for Complex<$target> {
            fn cast_into(self) -> Complex<$source> {
                Complex::new(self.re.cast_into(), self.im.cast_into())
            }
        }
    };
}
complex_pair!(Decimal<15>, Decimal<3>);

macro_rules! conversions {
    ($limbs:literal, $($_rest:tt)*) => {
        complex_pair!(f32, Decimal<$limbs>);
        complex_pair!(f64, Decimal<$limbs>);
        integer_conversions!($limbs; u8, i8, u16, i16, u32, i32, u64, i64);
        impl TryCastImpl<BigDecimal<$limbs>> for f32 {
            type Error = DecimalCastError;
            fn try_cast_into(self) -> Result<BigDecimal<$limbs>, Self::Error> {
                import(u64::from(self.to_bits()), 23, 8, 127)
            }
        }
        impl TryCastImpl<BigDecimal<$limbs>> for f64 {
            type Error = DecimalCastError;
            fn try_cast_into(self) -> Result<BigDecimal<$limbs>, Self::Error> {
                import(self.to_bits(), 52, 11, 1023)
            }
        }
        impl CastImpl<f32> for BigDecimal<$limbs> {
            fn cast_into(self) -> f32 {
                f32::from_bits(export(self, 23, 8, 127, 38, -46) as u32)
            }
        }
        impl CastImpl<f64> for BigDecimal<$limbs> {
            fn cast_into(self) -> f64 {
                f64::from_bits(export(self, 52, 11, 1023, 308, -324))
            }
        }
    };
}
crate::registered_decimal_widths!(conversions);
