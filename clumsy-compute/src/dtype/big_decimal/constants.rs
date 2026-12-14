//! Context-aware irrational constants from certified decimal prefixes or
//! integer-only fixed-point series. The fallback works at any coefficient width.
use super::{
    BigDecimal,
    DecimalError,
    DecimalScale,
    Magnitude,
    MathContext,
    RoundingMode,
    Scale,
    uint,
};
mod precomputed;
#[derive(Clone, Copy)]
enum Constant {
    Pi,
    E,
    Ln2,
    Ln10,
}
#[derive(Clone, Copy)]
struct Fixed<const N: usize> {
    lo: Magnitude<N>,
    hi: Magnitude<N>,
}
fn add<const N: usize>(mut a: Magnitude<N>, b: Magnitude<N>) -> Result<Magnitude<N>, DecimalError> {
    if uint::add(a.words_mut(), b.words()) {
        return Err(DecimalError::CoefficientOverflow);
    }
    Ok(a)
}
fn sub<const N: usize>(mut a: Magnitude<N>, b: Magnitude<N>) -> Result<Magnitude<N>, DecimalError> {
    if uint::sub(a.words_mut(), b.words()) {
        return Err(DecimalError::CoefficientOverflow);
    }
    Ok(a)
}
fn small<const N: usize>(value: u32) -> Magnitude<N> {
    let mut x = Magnitude::zero();
    x.0[0][0] = value;
    x
}
impl<const N: usize> Fixed<N> {
    fn zero() -> Self {
        Self {
            lo: Magnitude::zero(),
            hi: Magnitude::zero(),
        }
    }
    fn one(places: usize) -> Result<Self, DecimalError> {
        let mut value = small(1);
        value.mul_pow10(places)?;
        Ok(Self { lo: value, hi: value })
    }
    fn add(self, rhs: Self) -> Result<Self, DecimalError> {
        Ok(Self {
            lo: add(self.lo, rhs.lo)?,
            hi: add(self.hi, rhs.hi)?,
        })
    }
    fn sub(self, rhs: Self) -> Result<Self, DecimalError> {
        Ok(Self {
            lo: sub(self.lo, rhs.hi)?,
            hi: sub(self.hi, rhs.lo)?,
        })
    }
    fn mul(mut self, factor: u32) -> Result<Self, DecimalError> {
        if uint::mul_small(self.lo.words_mut(), factor) != 0 || uint::mul_small(self.hi.words_mut(), factor) != 0 {
            return Err(DecimalError::CoefficientOverflow);
        }
        Ok(self)
    }
    fn div(mut self, divisor: u32) -> Result<Self, DecimalError> {
        uint::div_small(self.lo.words_mut(), divisor);
        if uint::div_small(self.hi.words_mut(), divisor) != 0 {
            self.hi = add(self.hi, small(1))?;
        }
        Ok(self)
    }
    fn widen(self, lower: u32, upper: u32) -> Result<Self, DecimalError> {
        Ok(Self {
            lo: sub(self.lo, small(lower))?,
            hi: add(self.hi, small(upper))?,
        })
    }
    fn upper_unit(&self) -> bool {
        uint::cmp(self.hi.words(), &[1]) != core::cmp::Ordering::Greater
    }
}
fn series<const N: usize>(one: Fixed<N>, divisor: u32, alternating: bool) -> Result<Fixed<N>, DecimalError> {
    let mut power = one.div(divisor)?;
    let mut sum = Fixed::zero();
    let mut index = 0u32;
    loop {
        let degree = index
            .checked_mul(2)
            .and_then(|x| x.checked_add(1))
            .ok_or(DecimalError::RoundingUncertain)?;
        let term = power.div(degree)?;
        sum = if alternating && index & 1 != 0 {
            sum.sub(term)?
        } else {
            sum.add(term)?
        };
        power = power.div(divisor * divisor)?;
        if power.upper_unit() {
            // Alternating remainder <= next power <= one grid unit.
            // Positive atanh remainder < 2*next power <= two grid units.
            return if alternating && index & 1 == 0 {
                sum.widen(1, 0)
            } else {
                sum.widen(0, if alternating { 1 } else { 2 })
            };
        }
        index = index.checked_add(1).ok_or(DecimalError::RoundingUncertain)?;
    }
}
fn generate<const N: usize>(constant: Constant, places: usize) -> Result<Fixed<N>, DecimalError> {
    let one = Fixed::one(places)?;
    match constant {
        Constant::Pi => series(one, 5, true)?.mul(16)?.sub(series(one, 239, true)?.mul(4)?),
        Constant::Ln2 => series(one, 3, false)?.mul(2),
        Constant::Ln10 => series(one, 3, false)?.mul(6)?.add(series(one, 9, false)?.mul(2)?),
        Constant::E => {
            let mut term = one;
            let mut sum = one;
            let mut divisor = 1u32;
            loop {
                term = term.div(divisor)?;
                sum = sum.add(term)?;
                if term.upper_unit() {
                    return sum.widen(0, 2);
                }
                divisor = divisor.checked_add(1).ok_or(DecimalError::RoundingUncertain)?;
            }
        }
    }
}
fn cached<const N: usize>(constant: Constant, places: usize) -> Result<Fixed<N>, DecimalError> {
    let chunks = match constant {
        Constant::Pi => &precomputed::PI,
        Constant::E => &precomputed::E,
        Constant::Ln2 => &precomputed::LN_2,
        Constant::Ln10 => &precomputed::LN_10,
    };
    let mut lo = small(chunks[0]);
    let mut done = 0usize;
    let mut index = 1usize;
    while done < places {
        let step = (places - done).min(9);
        lo.mul_pow10(step)?;
        lo = add(lo, small(chunks[index] / 10u32.pow((9 - step) as u32)))?;
        done += step;
        index += 1;
    }
    Ok(Fixed {
        lo,
        hi: add(lo, small(1))?,
    })
}
fn evaluate<const N: usize, S: DecimalScale>(
    constant: Constant,
    context: &MathContext,
    multiplier: u32,
    divisor: u32,
) -> Result<BigDecimal<N, S>, DecimalError> {
    let mode = BigDecimal::<N, S>::context_mode(context)?;
    if context.rounding() == RoundingMode::Unnecessary {
        return Err(DecimalError::Inexact);
    }
    let output = context.precision() as usize;
    // Three output widths plus four decimal places fit in the four-width
    // unsigned scratch even for N=1, with room for all factors and carries.
    let capacity = (BigDecimal::<N, S>::max_precision() as usize)
        .checked_mul(3)
        .and_then(|x| x.checked_add(4))
        .ok_or(DecimalError::InvalidPrecision)?;
    let mut first = output.saturating_add(16);
    if output.saturating_add(2) <= precomputed::PLACES {
        first = first.min(precomputed::PLACES);
    }
    super::certify::retry(first, capacity, 16, |places| {
        let bounds = if places <= precomputed::PLACES {
            cached(constant, places)?
        } else {
            generate(constant, places)?
        };
        let bounds = bounds.mul(multiplier)?.div(divisor)?;
        let scale = Scale::new(S::ZERO).offset(places, false);
        let lo = BigDecimal::finish(bounds.lo, false, scale, mode, false)?;
        let hi = BigDecimal::finish(bounds.hi, false, scale, mode, false)?;
        Ok((lo == hi).then_some(lo))
    })
}
impl<const N: usize, S: DecimalScale> BigDecimal<N, S> {
    /// Correctly rounded pi in the supplied context, at any valid limb width.
    /// A certified cached prefix is used when sufficient; otherwise an
    /// allocation-free integer series increases precision within fixed scratch.
    pub fn pi(context: &MathContext) -> Result<Self, DecimalError> {
        evaluate(Constant::Pi, context, 1, 1)
    }
    /// Correctly rounded 2*pi, rounded once from its enclosure.
    pub fn tau(context: &MathContext) -> Result<Self, DecimalError> {
        evaluate(Constant::Pi, context, 2, 1)
    }
    /// Correctly rounded pi/2, rounded once from its enclosure.
    pub fn frac_pi_2(context: &MathContext) -> Result<Self, DecimalError> {
        evaluate(Constant::Pi, context, 1, 2)
    }
    /// Correctly rounded pi/4, rounded once from its enclosure.
    pub fn frac_pi_4(context: &MathContext) -> Result<Self, DecimalError> {
        evaluate(Constant::Pi, context, 1, 4)
    }
    /// Correctly rounded Euler number e, with generic fixed-capacity generation.
    pub fn e(context: &MathContext) -> Result<Self, DecimalError> {
        evaluate(Constant::E, context, 1, 1)
    }
    /// Correctly rounded natural logarithm of two.
    pub fn ln_2(context: &MathContext) -> Result<Self, DecimalError> {
        evaluate(Constant::Ln2, context, 1, 1)
    }
    /// Correctly rounded natural logarithm of ten.
    pub fn ln_10(context: &MathContext) -> Result<Self, DecimalError> {
        evaluate(Constant::Ln10, context, 1, 1)
    }
}
