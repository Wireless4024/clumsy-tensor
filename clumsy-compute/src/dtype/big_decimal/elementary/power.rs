//! Decimal powers can land exactly on a rounding boundary. A logarithm and
//! exponential alone cannot distinguish that case from either neighbor.
use super::{
    BigDecimal,
    BigInteger,
    Bounds,
    DecimalError,
    Directed,
    MathContext,
    Work,
    certified,
    exponential,
    integer,
    logarithm,
    negate,
    reduced_expm1,
};
use crate::UBigInteger;

/// The reduced denominator of a decimal exponent has only factors 2 and 5.
/// If x^(m/n) is rational, x must be an exact nth power. In a decimal with
/// trailing zeros stripped, the coefficient and scale can be tested separately.
fn exact_root<const A: usize>(x: Work<A>, degree: u32) -> Option<Work<A>> {
    if x.scale() % i64::from(degree) != 0 {
        return None;
    }
    let c = UBigInteger {
        limbs: x.coefficient().limbs,
    };
    let root = if degree == 2 {
        let root = c.isqrt();
        (root * root == c).then_some(root)?
    } else {
        // A candidate fifth power uses at most four bits beyond the original
        // stored coefficient. All products fit the widened coefficient.
        let mut root = UBigInteger::ZERO;
        #[rustc_unroll(never)]
        for bit in (0..c.bits().div_ceil(5)).rev() {
            let trial = root + (UBigInteger::ONE << bit);
            let square = trial * trial;
            let fifth = square * square * trial;
            if fifth == c {
                return Some(Work::from_parts(BigInteger { limbs: trial.limbs }, x.scale() / 5));
            }
            if fifth < c {
                root = trial;
            }
        }
        return None;
    };
    Some(Work::from_parts(
        BigInteger { limbs: root.limbs },
        x.scale() / i64::from(degree),
    ))
}

/// Find every terminating result that can be a stored value or a midpoint.
/// x and y are positive, normalized and x != 1. Each cancellation consumes
/// numerator bits, and each root reduces the coefficient or the nonzero scale,
/// so even a billion fractional places cannot require a billion iterations.
#[inline(never)]
fn exact_power<const A: usize>(mut x: Work<A>, y: Work<A>, reciprocal: bool) -> Option<Work<A>> {
    let mut numerator = if y.scale() < 0 { y.exact_rescale(0).ok()? } else { y }.coefficient();
    for prime in [2, 5] {
        #[rustc_unroll(never)]
        for _ in 0..y.scale() {
            let mut quotient = numerator;
            if super::super::uint::div_small(&mut quotient.limbs, prime) == 0 {
                numerator = quotient;
            } else {
                x = exact_root(x, prime)?;
            }
        }
    }
    // A larger numerator either exceeds the I32 scale range (powers of ten)
    // or produces more than p+1 significant digits. Canonical coefficients
    // cannot acquire trailing zeros by raising them to a positive power.
    let mut n = u32::from(numerator);
    if BigInteger::from(n) != numerator {
        return None;
    }
    if reciprocal {
        x = Work::ONE.exact_div(x).ok()?;
    }
    let mut result = Work::ONE;
    #[rustc_unroll(never)]
    while n != 0 {
        if n & 1 != 0 {
            result = result.exact_mul(x).ok()?;
        }
        n >>= 1;
        if n != 0 {
            x = x.exact_mul(x).ok()?;
        }
    }
    Some(result)
}

#[inline(never)]
pub(super) fn evaluate<const N: usize, const A: usize>(
    base: BigDecimal<N>,
    exponent: BigDecimal<N>,
    context: &MathContext,
) -> Result<BigDecimal<N>, DecimalError> {
    BigDecimal::<N>::context_mode(context)?;
    if exponent == BigDecimal::ZERO {
        return Ok(BigDecimal::ONE);
    }
    let reciprocal = exponent < BigDecimal::ZERO;
    if base == BigDecimal::ZERO {
        return if reciprocal {
            Err(DecimalError::DivisionByZero)
        } else {
            Ok(BigDecimal::ZERO)
        };
    }
    // Widen before taking magnitudes: abs normalizes without losing any
    // stored digits, including for the most negative signed coefficient.
    let x = base.widen::<A>().abs();
    let y = exponent.widen::<A>().abs();
    if base < BigDecimal::ZERO && y.scale() > 0 {
        return Err(DecimalError::Domain);
    }
    let negative = base < BigDecimal::ZERO && y.scale() == 0 && y.coefficient().limbs[0] & 1 != 0;
    if x == Work::ONE {
        return Ok(if negative { BigDecimal::NEG_ONE } else { BigDecimal::ONE });
    }
    if let Some(value) = exact_power(x, y, reciprocal) {
        let signed = if negative { value.exact_neg()? } else { value };
        return signed.round(context)?.narrow_then_round(context);
    }
    certified(context, |precision| {
        let d = Directed::new(precision)?;
        let log = logarithm(x, &d)?;
        let magnitude = if x < Work::ONE { negate(log)? } else { log };
        let mut r = Bounds {
            lo: magnitude.lo.mul_with_context(y, &d.down)?,
            hi: magnitude.hi.mul_with_context(y, &d.up)?,
        };
        // e³ > 10. Reject impossible scales before halving a huge argument.
        if r.lo > integer(3 * (i64::from(i32::MAX) + i64::from(context.precision()) + 4)) {
            return Err(DecimalError::ScaleOverflow);
        }
        let mut squarings = 0;
        #[rustc_unroll(never)]
        while r.hi > Work::from_parts(BigInteger::from(625), 4) {
            // The logarithm may already fill the work width. Unlike an exact
            // stored argument, its endpoints must be divided outwards.
            r.lo = r.lo.div_with_context(Work::TWO, &d.down)?;
            r.hi = r.hi.div_with_context(Work::TWO, &d.up)?;
            squarings += 1;
        }
        let u = reduced_expm1(r, squarings, &d)?;
        let result = exponential(u, reciprocal ^ (x < Work::ONE), &d)?;
        if negative { negate(result) } else { Ok(result) }
    })
}
