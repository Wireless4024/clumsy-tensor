//! Allocation-free decimal conversion. Integer scratch follows the F64 exponent
//! range, not a supported-N list. Parsing successively rounds exact rational
//! residuals to native components; formatting starts from the exact limb sum.
use super::{
    ExpansionBase,
    FloatExpansion,
};
use core::{
    cmp::Ordering,
    fmt,
    fmt::Write,
    str::FromStr,
};

/// Decimal syntax or finite component-range failure. NaN/Infinity spellings,
/// whitespace and separators are not accepted; underflow may produce zero.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParseFloatExpansionError {
    Syntax,
    Range,
}
impl fmt::Display for ParseFloatExpansionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Syntax => "invalid expansion decimal",
            Self::Range => "expansion decimal out of finite range",
        })
    }
}
impl core::error::Error for ParseFloatExpansionError {}

// Every rounding boundary of a component is a multiple of 2^-1075, half of
// F64's smallest subnormal, and so ends at the 10^-1075 decimal digit. A finite
// value starts at or below the 10^308 digit. Keeping 309 + 1075 significant
// digits therefore holds any boundary exactly, and the digits after them can
// only break a tie. The decimal denominator then stays below 10^1734, under
// 5760 bits; binary extraction shifts the numerator at most 53 bits past it.
const INPUT_DIGITS: usize = 1384;
const WORDS: usize = 192;
#[derive(Clone, Copy)]
struct Integer([u32; WORDS]);
impl Integer {
    fn zero() -> Self {
        Self([0; WORDS])
    }
    fn from_u64(x: u64) -> Self {
        let mut value = Self::zero();
        value.0[0] = x as u32;
        value.0[1] = (x >> 32) as u32;
        value
    }
    fn bits(&self) -> usize {
        self.0
            .iter()
            .rposition(|x| *x != 0)
            .map_or(0, |i| i * 32 + 32 - self.0[i].leading_zeros() as usize)
    }
    fn cmp(&self, rhs: &Self) -> Ordering {
        self.0.iter().rev().cmp(rhs.0.iter().rev())
    }
    fn shift(self, bits: usize) -> Self {
        assert!(self.bits() + bits <= WORDS * 32, "decimal integer bound");
        let mut out = Self::zero();
        for (i, &limb) in self.0.iter().take(self.bits().div_ceil(32)).enumerate() {
            let j = i + bits / 32;
            out.0[j] |= limb << (bits % 32);
            if !bits.is_multiple_of(32) && j + 1 < WORDS {
                out.0[j + 1] |= limb >> (32 - bits % 32);
            }
        }
        out
    }
    fn add(&mut self, rhs: &Self) {
        let mut carry = 0u64;
        for (a, b) in self.0.iter_mut().zip(rhs.0) {
            let sum = *a as u64 + b as u64 + carry;
            *a = sum as u32;
            carry = sum >> 32;
        }
        assert_eq!(carry, 0, "decimal integer bound");
    }
    fn sub(&mut self, rhs: &Self) {
        let mut borrow = false;
        for (a, b) in self.0.iter_mut().zip(rhs.0) {
            let (v, b1) = a.overflowing_sub(b);
            let (v, b2) = v.overflowing_sub(borrow as u32);
            *a = v;
            borrow = b1 || b2;
        }
        assert!(!borrow, "decimal integer sign");
    }
    fn mul_small(&mut self, factor: u32) {
        let mut carry = 0u64;
        for word in &mut self.0 {
            let product = *word as u64 * factor as u64 + carry;
            *word = product as u32;
            carry = product >> 32;
        }
        assert_eq!(carry, 0, "decimal integer bound");
    }
    fn div_small(&mut self, divisor: u32) -> u32 {
        let mut remainder = 0u64;
        for word in self.0.iter_mut().rev() {
            let v = (remainder << 32) | *word as u64;
            *word = (v / divisor as u64) as u32;
            remainder = v % divisor as u64;
        }
        remainder as u32
    }
    fn quotient(&mut self, divisor: &Self) -> u64 {
        let mut quotient = 0;
        if self.cmp(divisor) == Ordering::Less {
            return quotient;
        }
        let shift = self.bits() - divisor.bits();
        assert!(shift < 64, "decimal component quotient bound");
        for bit in (0..=shift).rev() {
            let d = divisor.shift(bit);
            if self.cmp(&d) != Ordering::Less {
                self.sub(&d);
                quotient |= 1u64 << bit;
            }
        }
        quotient
    }
}

impl<T: ExpansionBase, const N: usize> FromStr for FloatExpansion<T, N> {
    type Err = ParseFloatExpansionError;
    /// Parse `[+-]?digits[.digits][e[+-]digits]` (also `.digits` or `digits.`).
    /// Up to 1384 significant decimal digits decide every component rounding
    /// exactly; later digits act as a sticky tail. A value whose components
    /// would normalize beyond the finite range is a [`Range`] error, like one
    /// whose leading component overflows. Storage is independent of text length.
    ///
    /// [`Range`]: ParseFloatExpansionError::Range
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        use ParseFloatExpansionError::{
            Range,
            Syntax,
        };
        let bytes = text.as_bytes();
        let negative = bytes.first() == Some(&b'-');
        let start = usize::from(negative || bytes.first() == Some(&b'+'));
        let mut i = start;
        let mut dot = false;
        let mut digits = 0i64;
        let mut before_dot = 0i64;
        let mut first = None;
        let mut kept = 0usize;
        let mut sticky = false;
        let mut numerator = Integer::zero();
        while let Some(&ch) = bytes.get(i) {
            if ch == b'.' && !dot {
                dot = true;
                i += 1;
                continue;
            }
            if !ch.is_ascii_digit() {
                break;
            }
            if !dot {
                before_dot += 1;
            }
            if ch != b'0' && first.is_none() {
                first = Some(digits);
            }
            if first.is_some() {
                if kept < INPUT_DIGITS {
                    numerator.mul_small(10);
                    numerator.add(&Integer::from_u64((ch - b'0') as u64));
                    kept += 1;
                } else {
                    sticky |= ch != b'0';
                }
            }
            digits += 1;
            i += 1;
        }
        if digits == 0 {
            return Err(Syntax);
        }
        let mut exponent = 0i64;
        if matches!(bytes.get(i), Some(b'e' | b'E')) {
            i += 1;
            let minus = bytes.get(i) == Some(&b'-');
            if minus || bytes.get(i) == Some(&b'+') {
                i += 1;
            }
            let beginning = i;
            while let Some(&ch) = bytes.get(i) {
                if !ch.is_ascii_digit() {
                    break;
                }
                exponent = exponent.saturating_mul(10).saturating_add((ch - b'0') as i64);
                i += 1;
            }
            if i == beginning {
                return Err(Syntax);
            }
            if minus {
                exponent = -exponent;
            }
        }
        if i != bytes.len() {
            return Err(Syntax);
        }
        let Some(first) = first else {
            return Ok(Self::zero());
        };
        let leading = exponent.saturating_add(before_dot - first - 1);
        if leading > 309 {
            return Err(Range);
        }
        if leading < -350 {
            return Ok(Self::zero());
        }
        let decimal_scale = leading + 1 - kept as i64;
        let mut denominator = Integer::from_u64(1);
        for _ in 0..decimal_scale.unsigned_abs() {
            if decimal_scale >= 0 {
                numerator.mul_small(10);
            } else {
                denominator.mul_small(10);
            }
        }
        let mut result = Self::zero();
        let mut binary_scale = 0i32;
        let mut residual_negative = false;
        for out in &mut result.limbs {
            if numerator.bits() == 0 {
                break;
            }
            let delta = numerator.bits() as i32 - denominator.bits() as i32;
            let smaller = if delta >= 0 {
                numerator.cmp(&denominator.shift(delta as usize)) == Ordering::Less
            } else {
                numerator.shift((-delta) as usize).cmp(&denominator) == Ordering::Less
            };
            let exponent = delta - smaller as i32 + binary_scale;
            let unit = (exponent - T::MANTISSA as i32 + 1).max(T::MIN_EXP);
            let shift = unit - binary_scale;
            let divisor = if shift >= 0 {
                denominator.shift(shift as usize)
            } else {
                numerator = numerator.shift((-shift) as usize);
                binary_scale = unit;
                denominator
            };
            let mut mantissa = numerator.quotient(&divisor);
            let halfway = numerator.shift(1).cmp(&divisor);
            let up = halfway == Ordering::Greater
                || (halfway == Ordering::Equal && if sticky { !residual_negative } else { mantissa & 1 != 0 });
            if up {
                mantissa += 1;
                let mut rest = divisor;
                rest.sub(&numerator);
                numerator = rest;
            }
            let component = T::component(libm::scalbn(mantissa as f64, unit));
            if !component.is_finite() {
                return Err(Range);
            }
            if component == T::ZERO {
                break;
            }
            *out = if negative != residual_negative {
                -component
            } else {
                component
            };
            if up {
                residual_negative = !residual_negative;
            }
        }
        // Each component above is a rounded residual, so the lower components
        // sum to at most half of the leading component's last place.
        // `normalized()` adds their rounded running sum to the leading
        // component. The rounded sum is that half when the second component
        // rounded up to it, or when a later component rounded up to a tie
        // that carries into it, and adding the half overflows a leading
        // component that is the largest finite one. Components after that are
        // too small to move the rounded sum off the half, so the lower
        // components normalized alone have it as their leading component.
        let mut lower = result;
        lower.limbs[0] = T::ZERO;
        if !(result.limbs[0] + lower.normalized().limbs[0]).is_finite() {
            return Err(Range);
        }
        Ok(result.normalized())
    }
}

// Exact finite decimal expansion: at most 309 integer and 1074 fractional digits.
struct Decimal {
    digits: [u8; 1400],
    len: usize,
    exponent: i32,
}
impl Decimal {
    fn from_expansion<T: ExpansionBase, const N: usize>(value: FloatExpansion<T, N>) -> Self {
        let mut integer = Integer::zero();
        for limb in value.limbs {
            let native = limb.native();
            let bits = native.to_bits();
            let field = (bits >> 52) & 0x7ff;
            let mut mantissa = (bits & ((1u64 << 52) - 1)) | if field == 0 { 0 } else { 1u64 << 52 };
            if mantissa == 0 {
                continue;
            }
            let mut exponent = if field == 0 { -1074 } else { field as i32 - 1075 };
            let zeros = mantissa.trailing_zeros();
            mantissa >>= zeros;
            exponent += zeros as i32;
            let part = Integer::from_u64(mantissa).shift((exponent - T::MIN_EXP) as usize);
            if native < 0.0 {
                integer.sub(&part);
            } else {
                integer.add(&part);
            }
        }
        let mut out = Self {
            digits: [0; 1400],
            len: 0,
            exponent: 0,
        };
        while integer.bits() != 0 {
            out.digits[out.len] = integer.div_small(10) as u8;
            out.len += 1;
        }
        if out.len == 0 {
            out.len = 1;
            return out;
        }
        for _ in 0..-T::MIN_EXP {
            let mut carry = 0;
            for digit in &mut out.digits[..out.len] {
                let product = *digit * 5 + carry;
                *digit = product % 10;
                carry = product / 10;
            }
            if carry != 0 {
                out.digits[out.len] = carry;
                out.len += 1;
            }
        }
        out.exponent = out.len as i32 - 1 + T::MIN_EXP;
        out
    }
    fn round(&mut self, significant: usize) {
        if significant >= self.len {
            return;
        }
        let cut = self.len - significant;
        let halfway = self.digits[cut - 1];
        let up = halfway > 5
            || (halfway == 5 && (self.digits[..cut - 1].iter().any(|d| *d != 0) || self.digits[cut] & 1 != 0));
        self.digits[..cut].fill(0);
        if up {
            let mut i = cut;
            while i < self.len && self.digits[i] == 9 {
                self.digits[i] = 0;
                i += 1;
            }
            self.digits[i] += 1;
            if i == self.len {
                self.len += 1;
                self.exponent += 1;
            }
        }
    }
    fn digit(&self, position: usize) -> char {
        (b'0'
            + if position < self.len {
                self.digits[self.len - 1 - position]
            } else {
                0
            }) as char
    }
}

impl<T: ExpansionBase, const N: usize> FloatExpansion<T, N> {
    fn decimal_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.finite() {
            return f.write_str("NaN");
        }
        let value = self.normalized();
        let negative = value.head() < 0.0;
        let mut decimal = Decimal::from_expansion(value.abs());
        let default_digits = Self::bits().saturating_mul(30103).div_ceil(100000) + 1;
        let mut significant = f.precision().map_or(default_digits, |p| p.saturating_add(1));
        decimal.round(significant);
        if f.precision().is_none() {
            significant = significant.min(decimal.len);
            while significant > 1 && decimal.digit(significant - 1) == '0' {
                significant -= 1;
            }
        }
        let sign = if negative {
            Some('-')
        } else if f.sign_plus() {
            Some('+')
        } else {
            None
        };
        let exp_digits = decimal.exponent.unsigned_abs().checked_ilog10().unwrap_or(0) as usize + 1;
        let length = significant
            .saturating_add(usize::from(significant > 1))
            .saturating_add(usize::from(sign.is_some()) + 1 + exp_digits + usize::from(decimal.exponent < 0));
        let padding = f.width().unwrap_or(0).saturating_sub(length);
        let (left, right) = match f.align().unwrap_or(fmt::Alignment::Right) {
            fmt::Alignment::Left => (0, padding),
            fmt::Alignment::Right => (padding, 0),
            fmt::Alignment::Center => (padding / 2, padding - padding / 2),
        };
        if !f.sign_aware_zero_pad() {
            for _ in 0..left {
                f.write_char(f.fill())?;
            }
        }
        if let Some(sign) = sign {
            f.write_char(sign)?;
        }
        if f.sign_aware_zero_pad() {
            for _ in 0..padding {
                f.write_char('0')?;
            }
        }
        f.write_char(decimal.digit(0))?;
        if significant > 1 {
            f.write_char('.')?;
            for i in 1..significant {
                f.write_char(decimal.digit(i))?;
            }
        }
        write!(f, "e{}", decimal.exponent)?;
        if !f.sign_aware_zero_pad() {
            for _ in 0..right {
                f.write_char(f.fill())?;
            }
        }
        Ok(())
    }
}
/// Scientific decimal notation. Precision is the number of fractional digits;
/// the default uses nominal expansion precision, trimming trailing zeroes.
/// Explicit larger precision can display sparse low limbs exactly. Decimal
/// rounding is nearest-even on the exact limb sum, not on a base-float cast.
impl<T: ExpansionBase, const N: usize> fmt::Display for FloatExpansion<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.decimal_fmt(f)
    }
}
impl<T: ExpansionBase, const N: usize> fmt::LowerExp for FloatExpansion<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.decimal_fmt(f)
    }
}
