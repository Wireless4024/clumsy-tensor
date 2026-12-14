//! Constant formulas and Rust-source formatting over Clumsy's integer intervals.
//! Formulas: Machin's pi identity; the power series for atan, atanh and exp.
//! See NIST DLMF 4.6, 4.24 and 4.45. No generated table or floating
//! transcendental is an input; numerical enclosure arithmetic lives in compute.
use anyhow::Result;
use clumsy_compute::{
    BigInteger as Int,
    UBigInteger as Uint,
};
pub(super) use clumsy_compute::{
    Interval,
    interval::Dyadic,
    ops::RoundMode as Rounding,
};

/// Extra decimal digits for rustc to round directly to the declared format.
/// The library certifies the coefficient; this layer only spells it as text.
pub(super) fn decimal<const N: usize>(value: Interval<N>, base: u32, places: u32) -> Result<String> {
    let decimal = value.decimal_coefficient(base, places)?;
    let negative = decimal < Int::ZERO;
    let magnitude = Uint {
        limbs: if negative { (-decimal).limbs } else { decimal.limbs },
    };
    let mut text = magnitude.to_string();
    let places = places as usize;
    if text.len() <= places {
        text = format!("{}{}", "0".repeat(places + 1 - text.len()), text);
    }
    text.insert(text.len() - places, '.');
    while text.ends_with('0') {
        text.pop();
    }
    if text.ends_with('.') {
        text.push('0');
    }
    if negative {
        text.insert(0, '-');
    }
    Ok(text)
}

pub(super) fn components<const N: usize>(
    mut value: Interval<N>,
    base: u32,
    count: Option<usize>,
) -> Result<Vec<Dyadic>> {
    let mut values = Vec::new();
    while count.is_none_or(|count| values.len() < count) {
        let component = value.rounded(base)?;
        if component.mantissa == 0 && count.is_none() {
            break;
        }
        values.push(component);
        value = value.subtract_dyadic(component);
    }
    Ok(values)
}

/// Exact decimal spelling first, then Rust's own shortest round-trip
/// formatting. No bit-pattern reinterpretation or floating math is needed.
pub(super) fn literal<const N: usize>(value: Dyadic, base: u32) -> Result<String> {
    let mut integer = Uint::<N>::from(value.mantissa);
    let exponent = value.exponent.min(0);
    if value.exponent >= 0 {
        assert!(integer.bits() + value.exponent as u64 <= 32 * N as u64);
        integer = integer << value.exponent as u32;
    } else {
        for _ in 0..value.exponent.unsigned_abs() {
            assert!(integer.bits() + 3 <= 32 * N as u64);
            integer = integer * Uint::from(5u8);
        }
    }
    let sign = if value.negative { "-" } else { "" };
    let text = format!("{sign}{integer}e{exponent}");
    Ok(match base {
        32 => format!("{:?}_f32", text.parse::<f32>()?),
        64 => format!("{:?}_f64", text.parse::<f64>()?),
        _ => unreachable!(),
    })
}

/// atan(1/divisor), or atanh(1/divisor), from its power series. Each term is
/// enclosed independently; the final omitted tail is bounded, not discarded.
fn series<const N: usize>(divisor: u32, alternating: bool, bits: u32) -> Interval<N> {
    assert!(divisor >= 2);
    let mut power = Interval::ratio(1, divisor, bits);
    let mut sum = Interval::integer(0, bits);
    for index in 0u32.. {
        let term = power.div_small(2 * index + 1);
        sum = if alternating && index & 1 != 0 {
            sum - term
        } else {
            sum + term
        };
        power = power.div_small(divisor * divisor);
        if power.upper() <= Int::ONE {
            // Alternating remainder <= next power/(2*index+3) <= one grid unit.
            // Positive remainder <= next power/(1-1/divisor²) < two grid units.
            return if alternating && index & 1 == 0 {
                sum.widen(1, 0)
            } else {
                sum.widen(0, if alternating { 1 } else { 2 })
            };
        }
    }
    unreachable!()
}
fn e<const N: usize>(bits: u32) -> Interval<N> {
    let mut term = Interval::integer(1, bits);
    let mut sum = term;
    for divisor in 1u32.. {
        term = term.div_small(divisor);
        sum = sum + term;
        if term.upper() <= Int::ONE {
            // Subsequent factorial terms decrease by at least 1/2 each time.
            return sum.widen(0, 2);
        }
    }
    unreachable!()
}

pub(super) struct Constants<const N: usize> {
    pub pi: Interval<N>,
    pub ln_2: Interval<N>,
    pub ln_10: Interval<N>,
    pub e: Interval<N>,
    pub ln_3: Interval<N>,
    pub ln_5_3: Interval<N>,
}
impl<const N: usize> Constants<N> {
    pub fn calculate(bits: u32) -> Self {
        assert!(
            bits >= 32 && 2 * u64::from(bits) + 32 < 32 * N as u64,
            "constant precision needs double-width intermediates and guard capacity"
        );
        let pi = series(5, true, bits).mul_small(16) - series(239, true, bits).mul_small(4);
        let ln_2 = series(3, false, bits).mul_small(2);
        let ln_10 = ln_2.mul_small(3) + series(9, false, bits).mul_small(2);
        Self {
            pi,
            ln_2,
            ln_10,
            e: e(bits),
            ln_3: series(2, false, bits).mul_small(2),
            ln_5_3: series(4, false, bits).mul_small(2),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn output_formatting_retains_certified_target_values() -> Result<()> {
        let root = Interval::<256>::integer(2, 2048).sqrt();
        let text = decimal(root, 64, 80)?;
        assert_eq!(text.parse::<f64>()?.to_bits(), core::f64::consts::SQRT_2.to_bits());
        assert_eq!(text.parse::<f32>()?.to_bits(), core::f32::consts::SQRT_2.to_bits());
        let values = components(root, 64, Some(2))?;
        assert_eq!(values.len(), 2);
        assert!(values[1].negative);
        let text = literal::<256>(values[0], 64)?;
        assert_eq!(
            text.trim_end_matches("_f64").parse::<f64>()?.to_bits(),
            values[0].encoding(64)
        );
        Ok(())
    }
}
