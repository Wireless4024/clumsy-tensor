use super::big_integer::limbs;
use super::{
    BigDecimal,
    BigInteger,
    DecimalScale,
};
use core::str::FromStr;

/// Failure to parse an exact, base-ten `BigInteger` or `BigDecimal`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ParseDecimalError {
    #[error("invalid decimal syntax")]
    Syntax,
    #[error("decimal value is outside the representable range")]
    Range,
}

fn split_sign(text: &str) -> (bool, &str) {
    match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    }
}

// The caller has validated the digits. Accumulate the unsigned magnitude
// before applying the sign: the magnitude of MIN is one larger than MAX.
fn coefficient<const N: usize>(
    negative: bool,
    digits: impl Iterator<Item = u8>,
) -> Result<BigInteger<N>, ParseDecimalError> {
    let mut magnitude = BigInteger::ZERO;
    for byte in digits {
        if limbs::mul_small(&mut magnitude.limbs, 10) != 0
            || limbs::add(&mut magnitude.limbs, &[u32::from(byte - b'0')])
        {
            return Err(ParseDecimalError::Range);
        }
    }
    if magnitude.limbs[N - 1] >> 31 != 0 && !(negative && magnitude == BigInteger::MIN) {
        return Err(ParseDecimalError::Range);
    }
    Ok(if negative { -magnitude } else { magnitude })
}

/// Parses an optional sign and one or more ASCII decimal digits, without wrapping.
impl<const N: usize> FromStr for BigInteger<N> {
    type Err = ParseDecimalError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (negative, digits) = split_sign(text);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(ParseDecimalError::Syntax);
        }
        coefficient(negative, digits.bytes())
    }
}

/// Parses exact plain decimal notation: an optional sign, at most one decimal
/// point and at least one ASCII digit. No whitespace, exponents or rounding.
/// The fractional digit count is retained as the scale when the parts fit.
impl<const N: usize, S: DecimalScale> FromStr for BigDecimal<N, S> {
    type Err = ParseDecimalError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (negative, unsigned) = split_sign(text);
        let (whole, fraction) = unsigned.split_once('.').unwrap_or((unsigned, ""));
        let digits = whole.bytes().chain(fraction.bytes());
        let count = whole.len() + fraction.len();
        if count == 0 || !digits.clone().all(|b| b.is_ascii_digit()) {
            return Err(ParseDecimalError::Syntax);
        }
        let parse = |omit: usize| {
            let scale = S::try_from(fraction.len() as i128 - omit as i128).map_err(|_| ParseDecimalError::Range)?;
            let value = coefficient(negative, digits.clone().take(count - omit))?;
            Ok(Self::from_parts(value, scale))
        };
        parse(0).or_else(|error| {
            // Display expands a negative scale into zeros that need not fit in
            // the coefficient. Only trailing zeros can move into the scale exactly.
            let zeros = digits.clone().rev().take_while(|&b| b == b'0').count();
            let room = fraction.len() as i128 - S::MIN.text_scale();
            let omit = (zeros as i128).min(room) as usize;
            if omit == 0 { Err(error) } else { parse(omit) }
        })
    }
}
