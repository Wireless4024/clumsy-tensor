//! Correct rounding is accepted only when a strict decimal enclosure selects
//! one output. All arithmetic is shared by host and native device targets.
//! Keep substantial evaluators outlined and series/limb loops rolled so callers
//! do not replicate wide-coefficient arithmetic during optimization.
use super::{
    BigDecimal,
    BigInteger,
    DecimalError,
    MathContext,
    RoundingMode,
};
mod activation;
mod power;

pub(super) type Work<const A: usize> = BigDecimal<A, i64>;
#[derive(Clone, Copy)]
enum Function {
    Exp,
    Exp2,
    Expm1,
    Tanh,
    TanhSlope,
    Log,
    Log1p,
    Log2,
    Log10,
    Sin,
    Cos,
}
#[derive(Clone, Copy)]
pub(super) struct Bounds<const A: usize> {
    pub(super) lo: Work<A>,
    pub(super) hi: Work<A>,
}
pub(super) struct Directed {
    pub(super) down: MathContext,
    pub(super) up: MathContext,
}
impl Directed {
    pub(super) fn new(precision: u32) -> Result<Self, DecimalError> {
        Ok(Self {
            down: MathContext::new(precision, RoundingMode::TowardNegative)?,
            up: MathContext::new(precision, RoundingMode::TowardPositive)?,
        })
    }
}
pub(super) fn integer<const A: usize>(value: i64) -> Work<A> {
    Work::from(BigInteger::from(value))
}
pub(super) fn integer_bounds<const A: usize>(value: i64, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    if A >= 2 || (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&value) {
        let value = integer(value);
        return Ok(Bounds { lo: value, hi: value });
    }
    // A one-limb coefficient may not hold an I64 exponent multiplier. Seed the
    // four-width magnitude directly, then round outward without truncating bits.
    let mut magnitude = super::Magnitude::<A>::zero();
    let absolute = value.unsigned_abs();
    magnitude.words_mut()[0] = absolute as u32;
    magnitude.words_mut()[1] = (absolute >> 32) as u32;
    let scale = super::Scale::new(0);
    Ok(Bounds {
        lo: Work::finish(magnitude, value < 0, scale, Work::<A>::context_mode(&d.down)?, false)?,
        hi: Work::finish(magnitude, value < 0, scale, Work::<A>::context_mode(&d.up)?, false)?,
    })
}
/// One guard digit plus an exact sticky bit rounds sqrt once, including exact
/// decimal ties. floor(sqrt(floor(v))) = floor(sqrt(v)) for nonnegative v.
/// The scaled radicand has at most 2*p+2 digits, independent of the input scale.
/// `tail` marks a positive remainder below the retained radicand digits.
#[inline(never)]
pub(super) fn square_root<const N: usize, const A: usize>(
    x: Work<A>,
    tail: bool,
    context: &MathContext,
) -> Result<BigDecimal<N>, DecimalError> {
    if context.precision() > BigDecimal::<N>::max_precision() {
        return Err(DecimalError::InvalidPrecision);
    }
    if x < Work::ZERO {
        return Err(DecimalError::Domain);
    }
    if x == Work::ZERO {
        return Ok(BigDecimal::ZERO);
    }
    let digits = super::Magnitude::from_signed(x.coefficient()).0.digits() as i64;
    let exponent = (digits - 1 - x.scale()).div_euclid(2);
    let scale = i64::from(context.precision()) - exponent;
    let scaled = x.rescale(2 * scale, RoundingMode::TowardZero)?;
    let radicand = crate::UBigInteger {
        limbs: scaled.coefficient().limbs,
    };
    let root = radicand.isqrt();
    // Numeric limb comparison avoids a raw array-equality libc call on devices.
    let sticky = tail || scaled != x || (root * root).cmp(&radicand) != core::cmp::Ordering::Equal;
    let magnitude = super::Magnitude::from_signed(BigInteger { limbs: root.limbs }).0;
    let rounded = Work::<A>::finish(
        magnitude,
        false,
        super::Scale::new(scale),
        Work::<A>::context_mode(context)?,
        sticky,
    )?;
    rounded.narrow_then_round::<N>(context)
}

/// Scale to p+1 root digits, then retain the exact remainder as one sticky bit.
/// The integer radicand has at most 3*p+3 digits regardless of the input scale;
/// C=10/46 supplies separate cube-root scratch without widening other leaves.
#[inline(never)]
fn cube_root<const N: usize, const C: usize>(
    input: BigDecimal<N>,
    context: &MathContext,
) -> Result<BigDecimal<N>, DecimalError> {
    const {
        assert!(C > 3 * N, "decimal cube-root scratch");
    }
    if context.precision() > BigDecimal::<N>::max_precision() {
        return Err(DecimalError::InvalidPrecision);
    }
    if input == BigDecimal::ZERO {
        return Ok(BigDecimal::ZERO);
    }
    let negative = input < BigDecimal::ZERO;
    let wide = input.widen::<C>();
    let x = if negative { wide.exact_neg()? } else { wide };
    let digits = super::Magnitude::from_signed(x.coefficient()).0.digits() as i64;
    let exponent = (digits - 1 - x.scale()).div_euclid(3);
    let scale = i64::from(context.precision()) - exponent;
    let scaled = x.rescale(3 * scale, RoundingMode::TowardZero)?;
    let radicand = crate::UBigInteger {
        limbs: scaled.coefficient().limbs,
    };
    let root = radicand.icbrt();
    let sticky = scaled != x || (root * root * root).cmp(&radicand) != core::cmp::Ordering::Equal;
    let magnitude = super::Magnitude::from_signed(BigInteger { limbs: root.limbs }).0;
    let rounded = Work::<C>::finish(
        magnitude,
        negative,
        super::Scale::new(scale),
        Work::<C>::context_mode(context)?,
        sticky,
    )?;
    rounded.narrow_then_round::<N>(context)
}

/// floor(sqrt(floor(10^(s+2t)/c))) supplies guard digits for 1/sqrt(c*10^-s).
/// The exact division remainder and integer-square remainder give one sticky bit.
/// With t=p+floor((d-1-s)/2)+1 and d=digits(c), the numerator has at most
/// 2p+d+2 digits in Magnitude<A>'s four-width scratch; its quotient has at most 2p+3
/// digits and fits A=9/33. No work grows with the raw input scale.
#[inline(never)]
fn reciprocal_square_root<const N: usize, const A: usize>(
    input: BigDecimal<N>,
    context: &MathContext,
) -> Result<BigDecimal<N>, DecimalError> {
    if context.precision() > BigDecimal::<N>::max_precision() {
        return Err(DecimalError::InvalidPrecision);
    }
    if input < BigDecimal::ZERO {
        return Err(DecimalError::Domain);
    }
    if input == BigDecimal::ZERO {
        return Err(DecimalError::DivisionByZero);
    }
    let x = input.widen::<A>();
    let mut denominator = super::Magnitude::from_signed(x.coefficient()).0;
    let digits = denominator.digits() as i64;
    let scale = i64::from(context.precision()) + (digits - 1 - x.scale()).div_euclid(2) + 1;
    let mut numerator = super::Magnitude::<A>::from_signed(BigInteger::ONE).0;
    numerator.mul_pow10((x.scale() + 2 * scale) as usize)?;
    let mut quotient = super::Magnitude::<A>::zero();
    super::uint::div_rem(numerator.words_mut(), denominator.words_mut(), quotient.words_mut());
    let radicand = crate::UBigInteger { limbs: quotient.0[0] };
    let root = radicand.isqrt();
    let sticky = !numerator.is_zero() || (root * root).cmp(&radicand) != core::cmp::Ordering::Equal;
    let magnitude = super::Magnitude::from_signed(BigInteger { limbs: root.limbs }).0;
    let rounded = Work::<A>::finish(
        magnitude,
        false,
        super::Scale::new(scale),
        Work::<A>::context_mode(context)?,
        sticky,
    )?;
    rounded.narrow_then_round::<N>(context)
}

/// Positive odd-power series for atanh or asin. The omitted tail is less
/// than twice the next term: z² < 1/2 and the coefficients decrease.
#[inline(never)]
fn odd_series<const A: usize>(z: Bounds<A>, d: &Directed, arcsine: bool) -> Result<Bounds<A>, DecimalError> {
    let square = Bounds {
        lo: z.lo.mul_with_context(z.lo, &d.down)?,
        hi: z.hi.mul_with_context(z.hi, &d.up)?,
    };
    if square.hi >= Work::from_parts(BigInteger::from(5i32), 1) {
        return Err(DecimalError::RoundingUncertain);
    }
    let epsilon = Work::from_parts(BigInteger::ONE, i64::from(d.down.precision()));
    let mut sum = z;
    let mut power = z;
    let mut degree = 3u32;
    #[rustc_unroll(never)]
    loop {
        power = Bounds {
            lo: power.lo.mul_with_context(square.lo, &d.down)?,
            hi: power.hi.mul_with_context(square.hi, &d.up)?,
        };
        if arcsine {
            // Integrate the binomial series for (1-z²)^(-1/2). Its successive
            // coefficients have ratio (degree-2)/(degree-1) before integration.
            let numerator = integer(i64::from(degree - 2));
            let denominator = integer(i64::from(degree - 1));
            power.lo = power
                .lo
                .mul_with_context(numerator, &d.down)?
                .div_with_context(denominator, &d.down)?;
            power.hi = power
                .hi
                .mul_with_context(numerator, &d.up)?
                .div_with_context(denominator, &d.up)?;
        }
        let divisor = integer(i64::from(degree));
        let upper = power.hi.div_with_context(divisor, &d.up)?;
        let tail = upper.mul_with_context(Work::TWO, &d.up)?;
        if tail <= sum.lo.mul_with_context(epsilon, &d.down)? {
            sum.hi = sum.hi.add_with_context(tail, &d.up)?;
            break;
        }
        sum.lo = sum
            .lo
            .add_with_context(power.lo.div_with_context(divisor, &d.down)?, &d.down)?;
        sum.hi = sum.hi.add_with_context(upper, &d.up)?;
        degree = degree.checked_add(2).ok_or(DecimalError::RoundingUncertain)?;
    }
    Ok(sum)
}

fn atanh_log<const A: usize>(z: Bounds<A>, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    let sum = odd_series(z, d, false)?;
    Ok(Bounds {
        lo: sum.lo.mul_with_context(Work::TWO, &d.down)?,
        hi: sum.hi.mul_with_context(Work::TWO, &d.up)?,
    })
}
/// ln(x)=2*atanh((x-1)/(x+1)), for 1/2<=x<=2. Subtraction before rounding preserves
/// inputs close to one; this is the same series used by the Log1p small branch.
#[inline(never)]
fn unit_log<const A: usize>(x: Work<A>, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    if x == Work::ONE {
        return Ok(Bounds {
            lo: Work::ZERO,
            hi: Work::ZERO,
        });
    }
    let negative = x < Work::ONE;
    let (a, b) = if negative { (Work::ONE, x) } else { (x, Work::ONE) };
    let numerator = Bounds {
        lo: a.sub_with_context(b, &d.down)?,
        hi: a.sub_with_context(b, &d.up)?,
    };
    let denominator = Bounds {
        lo: x.add_with_context(Work::ONE, &d.down)?,
        hi: x.add_with_context(Work::ONE, &d.up)?,
    };
    let result = atanh_log(
        Bounds {
            lo: numerator.lo.div_with_context(denominator.hi, &d.down)?,
            hi: numerator.hi.div_with_context(denominator.lo, &d.up)?,
        },
        d,
    )?;
    if negative { negate(result) } else { Ok(result) }
}
fn scaled_bounds<const A: usize>(bounds: Bounds<A>, factor: i64, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    // Callers supply positive log(2) or log(5/4) bounds.
    let (lo, hi) = if factor < 0 {
        (bounds.hi, bounds.lo)
    } else {
        (bounds.lo, bounds.hi)
    };
    let factor = integer_bounds(factor, d)?;
    Ok(Bounds {
        lo: lo.mul_with_context(factor.lo, &d.down)?,
        hi: hi.mul_with_context(factor.hi, &d.up)?,
    })
}
pub(super) fn logarithm<const A: usize>(x: Work<A>, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    logarithm_with(x, d, |_, base| unit_log(base, d))
}
/// Reuse complete directed constant bounds only within one working context.
/// Construction is lazy, and precision retries create a new instance.
pub(super) struct LogarithmCache<'d, const A: usize> {
    directed: &'d Directed,
    constants: [Option<Bounds<A>>; 2],
}
impl<'d, const A: usize> LogarithmCache<'d, A> {
    pub(super) fn new(directed: &'d Directed) -> Self {
        Self {
            directed,
            constants: [None, None],
        }
    }
    pub(super) fn logarithm(&mut self, x: Work<A>) -> Result<Bounds<A>, DecimalError> {
        let d = self.directed;
        logarithm_with(x, d, |slot, base| {
            if let Some(value) = self.constants[slot] {
                return Ok(value);
            }
            let value = unit_log(base, d)?;
            self.constants[slot] = Some(value);
            Ok(value)
        })
    }
}
#[inline(never)]
fn logarithm_with<const A: usize>(
    x: Work<A>,
    d: &Directed,
    mut constant: impl FnMut(usize, Work<A>) -> Result<Bounds<A>, DecimalError>,
) -> Result<Bounds<A>, DecimalError> {
    let half = Work::from_parts(BigInteger::from(5i32), 1);
    if x >= half && x <= Work::TWO {
        return unit_log(x, d);
    }
    let digits = super::Magnitude::from_signed(x.coefficient()).0.digits() as i64;
    let exponent = digits - 1 - x.scale();
    let mantissa = Work::from_parts(x.coefficient(), digits - 1);
    let mut mantissa = Bounds {
        lo: mantissa,
        hi: mantissa,
    };
    let mut binary = 0;
    #[rustc_unroll(never)]
    while mantissa.hi >= Work::TWO {
        mantissa = Bounds {
            lo: mantissa.lo.div_with_context(Work::TWO, &d.down)?,
            hi: mantissa.hi.div_with_context(Work::TWO, &d.up)?,
        };
        binary += 1;
    }
    let mut result = unit_log(mantissa.lo, d)?;
    if mantissa.hi != mantissa.lo {
        result.hi = unit_log(mantissa.hi, d)?.hi;
    }
    // x=m*2^binary*10^exponent and ln(10)=3*ln(2)+ln(5/4).
    // A bounded number of directed halvings supports full-width guard endpoints;
    // no work is proportional to the stored exponent.
    #[rustc_unroll(never)]
    for (slot, (base, factor)) in [
        (Work::TWO, 3 * exponent + binary),
        (Work::from_parts(BigInteger::from(125i32), 2), exponent),
    ]
    .into_iter()
    .enumerate()
    {
        if factor != 0 {
            let term = scaled_bounds(constant(slot, base)?, factor, d)?;
            result = Bounds {
                lo: result.lo.add_with_context(term.lo, &d.down)?,
                hi: result.hi.add_with_context(term.hi, &d.up)?,
            };
        }
    }
    Ok(result)
}

/// A rational input has a rational base-two or base-ten logarithm only at an
/// integer power. Inspect the unrounded positive coefficient; work is bounded
/// by its width, never by the stored scale. The caller validates the domain.
#[inline(never)]
fn exact_log_power<const N: usize>(x: BigDecimal<N>, decimal: bool) -> Option<i64> {
    if !decimal && x.scale() < 0 {
        return None;
    }
    let mut coefficient = x.coefficient().limbs;
    let mut count = 0i64;
    #[rustc_unroll(never)]
    loop {
        let mut quotient = coefficient;
        if super::uint::div_small(&mut quotient, if decimal { 10 } else { 5 }) != 0 {
            break;
        }
        coefficient = quotient;
        count += 1;
    }
    if decimal {
        return if super::uint::cmp(&coefficient, &[1]) == core::cmp::Ordering::Equal {
            Some(count - i64::from(x.scale()))
        } else {
            None
        };
    }
    if count != i64::from(x.scale()) {
        return None;
    }
    let mut exponent = None;
    #[rustc_unroll(never)]
    for (index, limb) in coefficient.iter().enumerate() {
        if *limb != 0 {
            if exponent.is_some() || !limb.is_power_of_two() {
                return None;
            }
            exponent = Some((index * 32) as i64 + i64::from(limb.trailing_zeros()));
        }
    }
    exponent.map(|value| value - count)
}
#[inline(never)]
fn logarithm_base<const A: usize>(x: Work<A>, decimal: bool, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    let value = logarithm(x, d)?;
    let base = if decimal {
        Bounds {
            lo: Work::ln_10(&d.down)?,
            hi: Work::ln_10(&d.up)?,
        }
    } else {
        Bounds {
            lo: Work::ln_2(&d.down)?,
            hi: Work::ln_2(&d.up)?,
        }
    };
    // Division by a positive interval reverses the denominator choice for a
    // negative numerator. Keep the constants at working precision throughout.
    Ok(Bounds {
        lo: value
            .lo
            .div_with_context(if value.lo < Work::ZERO { base.lo } else { base.hi }, &d.down)?,
        hi: value
            .hi
            .div_with_context(if value.hi < Work::ZERO { base.hi } else { base.lo }, &d.up)?,
    })
}

/// Preserve x before adding one: ln(1+x)=2*atanh(x/(2+x)) for |x|<=1/2.
/// For larger inputs, monotonic logarithm bounds enclose the directed sum 1+x.
#[inline(never)]
fn logarithm_one_plus<const A: usize>(x: Work<A>, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    let negative = x < Work::ZERO;
    let a = if negative { x.exact_neg()? } else { x };
    if a <= Work::from_parts(BigInteger::from(5i32), 1) {
        let denominator = Bounds {
            lo: Work::TWO.add_with_context(x, &d.down)?,
            hi: Work::TWO.add_with_context(x, &d.up)?,
        };
        let result = atanh_log(
            Bounds {
                lo: a.div_with_context(denominator.hi, &d.down)?,
                hi: a.div_with_context(denominator.lo, &d.up)?,
            },
            d,
        )?;
        let result = if negative { negate(result)? } else { result };
        // ln(1+x)<x strictly for nonzero x>-1, including arbitrarily tiny x.
        return Ok(Bounds {
            lo: result.lo,
            hi: result.hi.min(x),
        });
    }
    let lo = Work::ONE.add_with_context(x, &d.down)?;
    let hi = Work::ONE.add_with_context(x, &d.up)?;
    if lo == hi {
        return logarithm(lo, d);
    }
    Ok(Bounds {
        lo: logarithm(lo, d)?.lo,
        hi: logarithm(hi, d)?.hi,
    })
}

/// Certified reduction to the nearest multiple of pi/2. The integer quadrant
/// count stays wide; even useful angles need more than an I64 quotient.
#[inline(never)]
fn reduce_angle<const A: usize>(a: Work<A>, d: &Directed) -> Result<(Bounds<A>, u32), DecimalError> {
    if a <= Work::ONE {
        return Ok((Bounds { lo: a, hi: a }, 0));
    }
    let half_pi = Bounds {
        lo: Work::frac_pi_2(&d.down)?,
        hi: Work::frac_pi_2(&d.up)?,
    };
    let integral = |value: Work<A>| {
        value.rescale(0, RoundingMode::HalfEven).map_err(|error| {
            if error == DecimalError::CoefficientOverflow {
                DecimalError::RoundingUncertain
            } else {
                error
            }
        })
    };
    let lower = integral(a.div_with_context(half_pi.hi, &d.down)?)?;
    let upper = integral(a.div_with_context(half_pi.lo, &d.up)?)?;
    if lower != upper {
        return Err(DecimalError::RoundingUncertain);
    }
    let remainder = Bounds {
        lo: a.sub_with_context(lower.mul_with_context(half_pi.hi, &d.up)?, &d.down)?,
        hi: a.sub_with_context(lower.mul_with_context(half_pi.lo, &d.down)?, &d.up)?,
    };
    if remainder.lo < Work::NEG_ONE || remainder.hi > Work::ONE {
        return Err(DecimalError::RoundingUncertain);
    }
    Ok((remainder, lower.coefficient().limbs[0] & 3))
}
/// Alternating series for sinc(r) or cos(r), with |r|<=1. The first omitted
/// term bounds the tail with its known sign. Sinc is multiplied by r afterward
/// to retain relative precision at tiny inputs and near reduced roots.
#[inline(never)]
fn unit_trig<const A: usize>(r: Bounds<A>, sine: bool, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    let left = if r.lo < Work::ZERO { r.lo.exact_neg()? } else { r.lo };
    let right = if r.hi < Work::ZERO { r.hi.exact_neg()? } else { r.hi };
    let low = if r.lo <= Work::ZERO && r.hi >= Work::ZERO {
        Work::ZERO
    } else {
        left.min(right)
    };
    let high = left.max(right);
    let square = Bounds {
        lo: low.mul_with_context(low, &d.down)?,
        hi: high.mul_with_context(high, &d.up)?,
    };
    let mut sum = Bounds {
        lo: Work::ONE,
        hi: Work::ONE,
    };
    let mut term = sum;
    let epsilon = Work::from_parts(BigInteger::ONE, i64::from(d.down.precision()));
    let mut degree = if sine { 2i64 } else { 1i64 };
    let mut negative = true;
    #[rustc_unroll(never)]
    loop {
        let divisor = integer(
            degree
                .checked_mul(degree.checked_add(1).ok_or(DecimalError::RoundingUncertain)?)
                .ok_or(DecimalError::RoundingUncertain)?,
        );
        term = Bounds {
            lo: term
                .lo
                .mul_with_context(square.lo, &d.down)?
                .div_with_context(divisor, &d.down)?,
            hi: term
                .hi
                .mul_with_context(square.hi, &d.up)?
                .div_with_context(divisor, &d.up)?,
        };
        if term.hi <= sum.lo.mul_with_context(epsilon, &d.down)? {
            if negative {
                sum.lo = sum.lo.sub_with_context(term.hi, &d.down)?;
            } else {
                sum.hi = sum.hi.add_with_context(term.hi, &d.up)?;
            }
            break;
        }
        sum = if negative {
            Bounds {
                lo: sum.lo.sub_with_context(term.hi, &d.down)?,
                hi: sum.hi.sub_with_context(term.lo, &d.up)?,
            }
        } else {
            Bounds {
                lo: sum.lo.add_with_context(term.lo, &d.down)?,
                hi: sum.hi.add_with_context(term.hi, &d.up)?,
            }
        };
        degree = degree.checked_add(2).ok_or(DecimalError::RoundingUncertain)?;
        negative = !negative;
    }
    sum.hi = sum.hi.min(Work::ONE);
    if !sine {
        return Ok(sum);
    }
    Ok(Bounds {
        lo: r
            .lo
            .mul_with_context(if r.lo < Work::ZERO { sum.hi } else { sum.lo }, &d.down)?,
        hi: r
            .hi
            .mul_with_context(if r.hi > Work::ZERO { sum.hi } else { sum.lo }, &d.up)?,
    })
}
#[inline(never)]
fn trigonometric<const A: usize>(x: Work<A>, function: Function, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    let sine = matches!(function, Function::Sin);
    let negative = x < Work::ZERO;
    let a = if negative { x.exact_neg()? } else { x };
    let (remainder, quadrant) = reduce_angle(a, d)?;
    let result = unit_trig(remainder, sine ^ (quadrant & 1 != 0), d)?;
    let flip = if sine {
        quadrant & 2 != 0
    } else {
        quadrant == 1 || quadrant == 2
    };
    if flip ^ (sine && negative) {
        negate(result)
    } else {
        Ok(result)
    }
}

/// Keep the series argument at most 1/2. Near either endpoint the subtraction
/// is exact, before taking a directed square root at working precision.
#[inline(never)]
fn arcsine<const N: usize, const A: usize, const B: usize>(
    input: BigDecimal<N>,
    context: &MathContext,
) -> Result<BigDecimal<N>, DecimalError> {
    BigDecimal::<N>::context_mode(context)?;
    let negative = input < BigDecimal::ZERO;
    let x = input.widen::<A>().abs();
    if x > Work::ONE {
        return Err(DecimalError::Domain);
    }
    if x == Work::ZERO {
        return Ok(BigDecimal::ZERO);
    }
    let complement = if x > Work::from_parts(BigInteger::from(5), 1) {
        let t = Work::ONE.exact_sub(x)?.exact_div(Work::TWO)?;
        // In [1/2,1] even an unrounded input has at most N's coefficient
        // digit count in fractional places. The halving adds at most one.
        Some(BigDecimal::from_parts(
            t.coefficient(),
            i32::try_from(t.scale()).map_err(|_| DecimalError::ScaleOverflow)?,
        ))
    } else {
        None
    };
    certified(context, |precision| {
        let d = Directed::new(precision)?;
        let result = if let Some(t) = complement {
            let z = Bounds {
                lo: square_root::<A, B>(t.widen(), false, &d.down)?.widen::<A>(),
                hi: square_root::<A, B>(t.widen(), false, &d.up)?.widen::<A>(),
            };
            let angle = odd_series(z, &d, true)?;
            Bounds {
                lo: Work::frac_pi_2(&d.down)?
                    .sub_with_context(angle.hi.mul_with_context(Work::TWO, &d.up)?, &d.down)?,
                hi: Work::frac_pi_2(&d.up)?.sub_with_context(angle.lo.mul_with_context(Work::TWO, &d.down)?, &d.up)?,
            }
        } else {
            odd_series(Bounds { lo: x, hi: x }, &d, true)?
        };
        if negative { negate(result) } else { Ok(result) }
    })
}

/// exp(a)-1 for a>0. Exact binary reduction fits the registered guard widths:
/// range admission needs at most 37 halvings and therefore at most 37 added
/// coefficient digits. The positive series has tail < 2*next_term for r<=1/16.
#[inline(never)]
pub(super) fn positive_expm1<const A: usize>(mut r: Work<A>, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    let small = Work::from_parts(BigInteger::from(625i32), 4);
    let mut squarings = 0;
    #[rustc_unroll(never)]
    while r > small {
        r = r.exact_div(Work::TWO)?;
        squarings += 1;
    }
    reduced_expm1(Bounds { lo: r, hi: r }, squarings, d)
}

/// Enclose exp(r * 2^squarings) - 1 for 0 < r <= 1/16.
#[inline(never)]
fn reduced_expm1<const A: usize>(r: Bounds<A>, squarings: u32, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    let mut sum = r;
    let mut term = sum;
    let epsilon = Work::from_parts(BigInteger::ONE, i64::from(d.down.precision()));
    let mut degree = 2u32;
    #[rustc_unroll(never)]
    loop {
        let divisor = integer(i64::from(degree));
        term = Bounds {
            lo: term
                .lo
                .mul_with_context(r.lo, &d.down)?
                .div_with_context(divisor, &d.down)?,
            hi: term
                .hi
                .mul_with_context(r.hi, &d.up)?
                .div_with_context(divisor, &d.up)?,
        };
        let tail = term.hi.mul_with_context(Work::TWO, &d.up)?;
        if tail <= sum.lo.mul_with_context(epsilon, &d.down)? {
            sum.hi = sum.hi.add_with_context(tail, &d.up)?;
            break;
        }
        sum.lo = sum.lo.add_with_context(term.lo, &d.down)?;
        sum.hi = sum.hi.add_with_context(term.hi, &d.up)?;
        degree = degree.checked_add(1).ok_or(DecimalError::RoundingUncertain)?;
    }
    #[rustc_unroll(never)]
    for _ in 0..squarings {
        sum = Bounds {
            lo: sum
                .lo
                .mul_with_context(sum.lo.add_with_context(Work::TWO, &d.down)?, &d.down)?,
            hi: sum
                .hi
                .mul_with_context(sum.hi.add_with_context(Work::TWO, &d.up)?, &d.up)?,
        };
    }
    Ok(sum)
}
#[inline(never)]
pub(super) fn negative_exp<const A: usize>(u: Bounds<A>, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    Ok(Bounds {
        lo: Work::ONE.div_with_context(u.hi.add_with_context(Work::ONE, &d.up)?, &d.down)?,
        hi: Work::ONE.div_with_context(u.lo.add_with_context(Work::ONE, &d.down)?, &d.up)?,
    })
}
fn negate<const A: usize>(value: Bounds<A>) -> Result<Bounds<A>, DecimalError> {
    Ok(Bounds {
        lo: value.hi.exact_neg()?,
        hi: value.lo.exact_neg()?,
    })
}
/// Integral exponents include exact decimal midpoints. Powers beyond these
/// caps have more than p+1 coefficient digits and cannot be exact or halfway.
/// Scratch is bounded by p, never by the input's stored scale.
#[inline(never)]
fn exact_exp2<const N: usize, const A: usize>(
    input: BigDecimal<N>,
    context: &MathContext,
) -> Result<Option<BigDecimal<N>>, DecimalError> {
    let x = input.widen::<A>();
    let negative = x < Work::ZERO;
    let a = if negative { x.exact_neg()? } else { x };
    let cap = if negative { 2 } else { 4 } * i64::from(context.precision() + 1);
    if a > integer(cap) {
        return Ok(None);
    }
    let integral = match a.exact_rescale(0) {
        Ok(value) => value,
        Err(DecimalError::Inexact) => return Ok(None),
        Err(error) => return Err(error),
    };
    let exponent = integral.coefficient().limbs[0];
    let mut magnitude = super::Magnitude::<N>::from_signed(BigInteger::ONE).0;
    #[rustc_unroll(never)]
    for _ in 0..exponent {
        if super::uint::mul_small(magnitude.words_mut(), if negative { 5 } else { 2 }) != 0 {
            return Err(DecimalError::CoefficientOverflow);
        }
    }
    BigDecimal::<N>::finish(
        magnitude,
        false,
        super::Scale::new(if negative { exponent as i32 } else { 0 }),
        BigDecimal::<N>::context_mode(context)?,
        false,
    )
    .map(Some)
}
#[inline(never)]
fn exponential_two<const A: usize>(x: Work<A>, d: &Directed, output_precision: u32) -> Result<Bounds<A>, DecimalError> {
    let negative = x < Work::ZERO;
    let mut r = if negative { x.exact_neg()? } else { x };
    let range = integer::<A>(4 * (i64::from(i32::MAX) + i64::from(output_precision) + 4));
    if r > range {
        return Err(DecimalError::ScaleOverflow);
    }
    let small = Work::from_parts(BigInteger::from(625i32), 4);
    let mut squarings = 0;
    // Halve the original exact coefficient before multiplying by ln(2).
    // At most 38 added digits fit A=9/33 even for unrounded source coefficients.
    // Halving a full-precision ln(2) product instead could exhaust that width.
    #[rustc_unroll(never)]
    while r > small {
        r = r.exact_div(Work::TWO)?;
        squarings += 1;
    }
    let lo = r.mul_with_context(Work::<A>::ln_2(&d.down)?, &d.down)?;
    let hi = r.mul_with_context(Work::<A>::ln_2(&d.up)?, &d.up)?;
    let u = reduced_expm1(Bounds { lo, hi }, squarings, d)?;
    exponential(u, negative, d)
}

fn exponential<const A: usize>(u: Bounds<A>, negative: bool, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    if negative {
        negative_exp(u, d)
    } else {
        Ok(Bounds {
            lo: u.lo.add_with_context(Work::ONE, &d.down)?,
            hi: u.hi.add_with_context(Work::ONE, &d.up)?,
        })
    }
}
#[inline(never)]
fn enclosure<const A: usize>(
    x: Work<A>,
    function: Function,
    precision: u32,
    output_precision: u32,
) -> Result<Bounds<A>, DecimalError> {
    let d = Directed::new(precision)?;
    if matches!(function, Function::Exp2) {
        return exponential_two(x, &d, output_precision);
    }
    if matches!(function, Function::Log) {
        return logarithm(x, &d);
    }
    if matches!(function, Function::Log1p) {
        return logarithm_one_plus(x, &d);
    }
    if matches!(function, Function::Log2 | Function::Log10) {
        return logarithm_base(x, matches!(function, Function::Log10), &d);
    }
    if matches!(function, Function::Sin | Function::Cos) {
        return trigonometric(x, function, &d);
    }
    let negative = x < Work::ZERO;
    let a = if negative { x.exact_neg()? } else { x };
    // e^3>10. These strict bounds prove saturation, including the directed
    // neighbor of +/-1, without reducing a potentially enormous argument.
    let saturation = integer::<A>(3 * i64::from(output_precision + 2));
    if matches!(function, Function::Tanh) && a >= saturation {
        let gap = Work::from_parts(BigInteger::ONE, i64::from(output_precision + 1));
        let result = Bounds {
            lo: Work::ONE.exact_sub(gap)?,
            hi: Work::ONE,
        };
        return if negative { negate(result) } else { Ok(result) };
    }
    if matches!(function, Function::Expm1) && negative && a >= saturation {
        let gap = Work::from_parts(BigInteger::ONE, i64::from(output_precision + 1));
        return Ok(Bounds {
            lo: Work::NEG_ONE,
            hi: Work::NEG_ONE.exact_add(gap)?,
        });
    }
    let argument = if matches!(function, Function::Tanh | Function::TanhSlope) {
        a.exact_mul(Work::TWO)?
    } else {
        a
    };
    // Beyond this conservative bound even the minimum/maximum stored exponent
    // cannot hold the answer. I64 work scales retain all admitted intermediates.
    let range = integer::<A>(3 * (i64::from(i32::MAX) + i64::from(output_precision) + 4));
    if argument > range {
        return Err(DecimalError::ScaleOverflow);
    }
    let u = positive_expm1(argument, &d)?;
    match function {
        Function::Exp2
        | Function::Log
        | Function::Log1p
        | Function::Log2
        | Function::Log10
        | Function::Sin
        | Function::Cos => unreachable!("enclosure returned above"),
        Function::Exp => exponential(u, negative, &d),
        Function::Expm1 => {
            if !negative {
                Ok(u)
            } else {
                let result = Bounds {
                    lo: u
                        .hi
                        .div_with_context(u.hi.add_with_context(Work::ONE, &d.down)?, &d.up)?
                        .exact_neg()?,
                    hi: u
                        .lo
                        .div_with_context(u.lo.add_with_context(Work::ONE, &d.up)?, &d.down)?
                        .exact_neg()?,
                };
                // expm1(x)>x strictly for every nonzero real x.
                Ok(Bounds {
                    lo: result.lo.max(x),
                    hi: result.hi,
                })
            }
        }
        Function::Tanh => {
            let result = Bounds {
                lo: u
                    .lo
                    .div_with_context(u.lo.add_with_context(Work::TWO, &d.up)?, &d.down)?,
                hi: u
                    .hi
                    .div_with_context(u.hi.add_with_context(Work::TWO, &d.down)?, &d.up)?
                    .min(a)
                    .min(Work::ONE),
            };
            if negative { negate(result) } else { Ok(result) }
        }
        Function::TanhSlope => {
            let q = negative_exp(u, &d)?;
            let denominator_lo = q.lo.add_with_context(Work::ONE, &d.down)?;
            let denominator_hi = q.hi.add_with_context(Work::ONE, &d.up)?;
            let four = integer(4);
            Ok(Bounds {
                lo: four
                    .mul_with_context(q.lo, &d.down)?
                    .div_with_context(denominator_hi.mul_with_context(denominator_hi, &d.up)?, &d.down)?,
                hi: four
                    .mul_with_context(q.hi, &d.up)?
                    .div_with_context(denominator_lo.mul_with_context(denominator_lo, &d.down)?, &d.up)?
                    .min(Work::ONE),
            })
        }
    }
}
/// Round the one-sided limit inside a strict endpoint. The added decimal is
/// smaller than the distance between any distinct endpoint and output rounding
/// boundary: both are finite decimals with at most A's precision (plus a tie
/// digit). Rounding the exact sum therefore supplies the infinitesimal limit,
/// including directed modes and endpoints exactly at a half-way boundary.
#[inline(never)]
pub(super) fn inward_round<const A: usize>(
    value: Work<A>,
    lower: bool,
    context: &MathContext,
) -> Result<Work<A>, DecimalError> {
    let scale = value
        .scale()
        .checked_add(i64::from(Work::<A>::max_precision()) + 3)
        .ok_or(DecimalError::ScaleOverflow)?;
    let epsilon = Work::from_parts(if lower { BigInteger::ONE } else { -BigInteger::ONE }, scale);
    value.add_with_context(epsilon, context)
}
#[inline(never)]
fn evaluate<const N: usize, const A: usize>(
    input: BigDecimal<N>,
    context: &MathContext,
    function: Function,
) -> Result<BigDecimal<N>, DecimalError> {
    if context.precision() > BigDecimal::<N>::max_precision() {
        return Err(DecimalError::InvalidPrecision);
    }
    if matches!(function, Function::Log | Function::Log2 | Function::Log10) {
        if input <= BigDecimal::ZERO {
            return Err(DecimalError::Domain);
        }
        if input == BigDecimal::ONE {
            return Ok(BigDecimal::ZERO);
        }
    }
    if matches!(function, Function::Log2 | Function::Log10)
        && let Some(exponent) = exact_log_power(input, matches!(function, Function::Log10))
    {
        return BigDecimal::from(BigInteger::from(exponent)).round(context);
    }
    if matches!(function, Function::Log1p) && input <= BigDecimal::NEG_ONE {
        return Err(DecimalError::Domain);
    }
    if input == BigDecimal::ZERO {
        return Ok(
            if matches!(
                function,
                Function::Exp | Function::Exp2 | Function::TanhSlope | Function::Cos
            ) {
                BigDecimal::ONE
            } else {
                BigDecimal::ZERO
            },
        );
    }
    if matches!(function, Function::Exp2)
        && let Some(value) = exact_exp2::<N, A>(input, context)?
    {
        return Ok(value);
    }
    let x = input.widen::<A>();
    certified(context, |precision| {
        enclosure(x, function, precision, context.precision())
    })
}

/// Exact results and rounding boundaries must be handled before this point.
/// A nonzero value strictly inside one rounding cell can be certified from
/// either side even if a directed bound itself lies on the boundary.
fn certified<const N: usize, const A: usize>(
    context: &MathContext,
    mut enclose: impl FnMut(u32) -> Result<Bounds<A>, DecimalError>,
) -> Result<BigDecimal<N>, DecimalError> {
    if context.rounding() == RoundingMode::Unnecessary {
        return Err(DecimalError::Inexact);
    }
    super::certify::with_precision(context, Work::<A>::max_precision(), 16, |precision| {
        let bounds = match enclose(precision) {
            Ok(bounds) => bounds,
            Err(DecimalError::RoundingUncertain) => return Ok(None),
            Err(error) => return Err(error),
        };
        if bounds.lo <= Work::ZERO && bounds.hi >= Work::ZERO {
            return Ok(None);
        }
        let lo = inward_round(bounds.lo, true, context)?;
        let hi = inward_round(bounds.hi, false, context)?;
        if lo == hi {
            return lo.narrow_then_round::<N>(context).map(Some);
        }
        Ok(None)
    })
}
/// Certified elementary functions for registered decimals. Methods without a
/// context use the width's default half-even context and panic on failure.
pub trait DecimalElementary: super::RegisteredDecimal {
    /// Logistic sigmoid. Both operation variants use this same decimal evaluator.
    fn sigmoid_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// x times its logistic sigmoid, rounded once.
    fn silu_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Identity on nonnegative inputs, alpha * expm1(x) elsewhere.
    fn elu_with_context(self, alpha: Self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Round the selected GELU formula, including its gate, only at the end.
    fn gelu_with_context(self, variant: crate::ops::GeluVariant, context: &MathContext) -> Result<Self, DecimalError>;
    /// Gaussian error function.
    fn erf_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Standard normal cumulative probability, including the negative tail.
    fn normcdf_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Real power, rounded once. Negative bases require integral exponents;
    /// zero to a negative power returns DivisionByZero, and 0^0 is one.
    fn powf_with_context(self, exponent: Self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Real power in the default half-even context; panics on numerical failure.
    fn powf(self, exponent: Self) -> Self {
        self.powf_with_context(exponent, &Self::default_context())
            .expect("decimal power failed")
    }
    /// Correctly rounded principal arcsine in radians. Requires -1 <= x <= 1.
    fn asin_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Arcsine in the default half-even context; panics on numerical failure.
    fn asin(self) -> Self {
        self.asin_with_context(&Self::default_context())
            .expect("decimal arcsine failed")
    }
    /// Correctly rounded sine in radians. Argument reduction retries within the
    /// fixed guard capacity; an unresolved phase returns RoundingUncertain.
    fn sin_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Correctly rounded cosine in radians, with certified argument reduction.
    fn cos_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Sine in the default half-even context; panics on numerical failure.
    fn sin(self) -> Self {
        self.sin_with_context(&Self::default_context())
            .expect("decimal sine failed")
    }
    /// Cosine in the default half-even context; panics on numerical failure.
    fn cos(self) -> Self {
        self.cos_with_context(&Self::default_context())
            .expect("decimal cosine failed")
    }
    /// Correctly rounded real cube root, including negative inputs and exact ties.
    fn cbrt_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Cube root in the default half-even context; panics on numerical failure.
    fn cbrt(self) -> Self {
        self.cbrt_with_context(&Self::default_context())
            .expect("decimal cube root failed")
    }
    /// Correctly rounded nonnegative square root, with exact midpoint detection.
    fn sqrt_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Correctly rounded reciprocal square root, with exact midpoint detection.
    /// Zero returns DivisionByZero; negative inputs return Domain.
    fn rsqrt_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Correctly rounded natural logarithm for positive finite inputs.
    /// Returns RoundingUncertain if the fixed guard capacity cannot certify it.
    fn ln_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Correctly rounded ln(1+x) for x>-1, preserving tiny signed inputs.
    /// Returns RoundingUncertain if fixed guard capacity cannot certify rounding.
    fn log1p_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Correctly rounded base-two logarithm for positive finite inputs.
    /// Exact powers are recognized before the guarded interval evaluation.
    fn log2_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Correctly rounded base-ten logarithm for positive finite inputs.
    /// Returns RoundingUncertain if fixed guard capacity cannot certify rounding.
    fn log10_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Square root in the default half-even context; panics on numerical failure.
    fn sqrt(self) -> Self {
        self.sqrt_with_context(&Self::default_context())
            .expect("decimal square root failed")
    }
    /// Reciprocal square root in the default context; panics on numerical failure.
    fn rsqrt(self) -> Self {
        self.rsqrt_with_context(&Self::default_context())
            .expect("decimal reciprocal square root failed")
    }
    /// Natural logarithm in the default context; panics on numerical failure.
    fn ln(self) -> Self {
        self.ln_with_context(&Self::default_context())
            .expect("decimal logarithm failed")
    }
    /// Natural log of one plus the input in the default context.
    fn log1p(self) -> Self {
        self.log1p_with_context(&Self::default_context())
            .expect("decimal log1p failed")
    }
    /// Base-two logarithm in the default context; panics on numerical failure.
    fn log2(self) -> Self {
        self.log2_with_context(&Self::default_context())
            .expect("decimal log2 failed")
    }
    /// Base-ten logarithm in the default context; panics on numerical failure.
    fn log10(self) -> Self {
        self.log10_with_context(&Self::default_context())
            .expect("decimal log10 failed")
    }
    /// Correctly rounded exponential. Returns RoundingUncertain if the fixed
    /// guard capacity cannot certify rounding; finite scale limits still apply.
    fn exp_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Correctly rounded 2^x, including exact integer-exponent values and ties.
    /// Returns RoundingUncertain if the fixed guard capacity cannot certify it.
    fn exp2_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Base-two exponential in the default half-even context.
    fn exp2(self) -> Self {
        self.exp2_with_context(&Self::default_context())
            .expect("decimal exp2 failed")
    }
    /// Correctly rounded exp(x)-1, preserving small inputs without cancellation.
    fn expm1_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Correctly rounded hyperbolic tangent, including directed saturation.
    fn tanh_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Correctly rounded sech(x)^2, retaining representable saturated tails.
    fn tanh_slope_with_context(self, context: &MathContext) -> Result<Self, DecimalError>;
    /// Exponential in the default half-even context; panics on numerical failure.
    fn exp(self) -> Self {
        self.exp_with_context(&Self::default_context())
            .expect("decimal exponential failed")
    }
    /// Exponential minus one in the default context; panics on numerical failure.
    fn expm1(self) -> Self {
        self.expm1_with_context(&Self::default_context())
            .expect("decimal expm1 failed")
    }
    /// Hyperbolic tangent in the default context; panics on numerical failure.
    fn tanh(self) -> Self {
        self.tanh_with_context(&Self::default_context())
            .expect("decimal tanh failed")
    }
    /// Stable tanh slope in the default context; panics on numerical failure.
    fn tanh_slope(self) -> Self {
        self.tanh_slope_with_context(&Self::default_context())
            .expect("decimal tanh slope failed")
    }
}
macro_rules! registered {
    ($n:literal, $a:literal, $c:literal, $_special:literal, $_tag:ident) => {
        impl DecimalElementary for BigDecimal<$n> {
            fn sigmoid_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                activation::evaluate::<$n, $a, { 2 * $a + 1 }>(self, activation::Function::Sigmoid, context)
            }
            fn silu_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                activation::evaluate::<$n, $a, { 2 * $a + 1 }>(self, activation::Function::Silu, context)
            }
            fn elu_with_context(self, alpha: Self, context: &MathContext) -> Result<Self, DecimalError> {
                activation::elu::<$n, $a>(self, alpha, context)
            }
            fn gelu_with_context(
                self,
                variant: crate::ops::GeluVariant,
                context: &MathContext,
            ) -> Result<Self, DecimalError> {
                activation::evaluate::<$n, $a, { 2 * $a + 1 }>(self, activation::Function::Gelu(variant), context)
            }
            fn erf_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                activation::evaluate::<$n, $a, { 2 * $a + 1 }>(self, activation::Function::Erf, context)
            }
            fn normcdf_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                activation::evaluate::<$n, $a, { 2 * $a + 1 }>(self, activation::Function::NormCdf, context)
            }
            fn powf_with_context(self, exponent: Self, context: &MathContext) -> Result<Self, DecimalError> {
                power::evaluate::<$n, $a>(self, exponent, context)
            }
            fn asin_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                // The integer square root needs at most 2p+2 radicand digits.
                arcsine::<$n, $a, { 2 * $a + 1 }>(self, context)
            }
            fn sin_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Sin)
            }
            fn cos_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Cos)
            }
            fn cbrt_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                cube_root::<$n, $c>(self, context)
            }
            fn sqrt_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                square_root::<$n, $a>(self.widen(), false, context)
            }
            fn rsqrt_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                reciprocal_square_root::<$n, $a>(self, context)
            }
            fn ln_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Log)
            }
            fn log1p_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Log1p)
            }
            fn log2_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Log2)
            }
            fn log10_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Log10)
            }
            fn exp_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Exp)
            }
            fn exp2_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Exp2)
            }
            fn expm1_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Expm1)
            }
            fn tanh_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Tanh)
            }
            fn tanh_slope_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::TanhSlope)
            }
        }
    };
}
crate::registered_decimal_widths!(registered);

#[cfg(test)]
mod exp2_guard_tests {
    use super::*;
    #[test]
    fn logarithm_cache_preserves_directed_endpoints_per_context() {
        fn check<const A: usize>(precisions: [u32; 2]) {
            for precision in precisions {
                let d = Directed::new(precision).unwrap();
                let mut cache = LogarithmCache::<A>::new(&d);
                let one = cache.logarithm(Work::ONE).unwrap();
                assert_eq!((one.lo, one.hi), (Work::ZERO, Work::ZERO));
                assert!(cache.constants.iter().all(Option::is_none));
                for x in [
                    integer(10),
                    integer(4),
                    Work::from_parts(BigInteger::from(25), 2),
                    Work::ONE,
                    integer(10),
                ] {
                    let expected = logarithm(x, &d).unwrap();
                    let actual = cache.logarithm(x).unwrap();
                    assert_eq!((actual.lo, actual.hi), (expected.lo, expected.hi));
                }
                assert!(cache.constants.iter().all(Option::is_some));
            }
        }
        check::<9>([48, 72]);
        check::<33>([164, 246]);
    }
    #[test]
    fn narrow_work_width_preserves_large_scale_sign() {
        let d = Directed::new(Work::<1>::max_precision()).unwrap();
        let x = Work::<1>::from_parts(BigInteger::ONE, 1000000000);
        let result = logarithm(x, &d).unwrap();
        assert!(result.hi < Work::ZERO);
        let reference = MathContext::new(40, RoundingMode::HalfEven).unwrap();
        let ln_10 = Work::<5>::ln_10(&reference).unwrap();
        let expected = Work::<5>::from_parts(-ln_10.coefficient(), ln_10.scale() - 9);
        let lower = Work::<5>::from_parts(
            BigInteger::from(result.lo.coefficient().limbs[0] as i32),
            result.lo.scale(),
        );
        let upper = Work::<5>::from_parts(
            BigInteger::from(result.hi.coefficient().limbs[0] as i32),
            result.hi.scale(),
        );
        assert!(lower <= expected && expected <= upper);
    }
    #[test]
    fn logarithm_accepts_full_width_guard_endpoints() {
        let d = Directed::new(Work::<33>::max_precision()).unwrap();
        for context in [&d.down, &d.up] {
            let tau = Work::<33>::tau(context).unwrap();
            let result = logarithm(tau, &d).unwrap();
            assert!(result.lo > Work::ONE && result.hi < Work::TWO);
        }
        let d = Directed::new(Work::<1>::max_precision()).unwrap();
        let result = logarithm(Work::<1>::from_parts(BigInteger::from(1999999999), 9), &d).unwrap();
        assert!(
            result.lo > Work::from_parts(BigInteger::from(69), 2)
                && result.hi < Work::from_parts(BigInteger::from(70), 2)
        );
    }
    fn check<const A: usize>(precision: u32) {
        let context = MathContext::new(precision, RoundingMode::HalfEven).unwrap();
        let directed = Directed::new(Work::<A>::max_precision()).unwrap();
        for exponent in [117i64, -59] {
            let bounds = exponential_two(integer::<A>(exponent), &directed, precision).unwrap();
            let mut exact = Work::<A>::ONE;
            for _ in 0..exponent.unsigned_abs() {
                exact = exact.exact_mul(integer(if exponent < 0 { 5 } else { 2 })).unwrap();
            }
            if exponent < 0 {
                exact = Work::from_parts(exact.coefficient(), -exponent);
            }
            assert!(bounds.lo <= exact && exact <= bounds.hi);
            let expected = exact.round(&context).unwrap();
            assert_eq!(inward_round(bounds.lo, true, &context).unwrap(), expected);
            assert_eq!(inward_round(bounds.hi, false, &context).unwrap(), expected);
        }
    }
    #[test]
    fn full_guard_precision_keeps_exact_range_reduction() {
        check::<9>(28);
        check::<33>(144);
    }
}
