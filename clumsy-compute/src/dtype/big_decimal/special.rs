//! Positive-real gamma functions and the real Riemann zeta continuation.
//! Original implementation of DLMF 5.11 and Johansson, "Rigorous high-precision
//! computation of the Hurwitz zeta function and its derivatives", final paper,
//! <https://fredrikj.net/math/hurwitz_zeta.pdf>, equations 5--13.
//! Directed arithmetic and an explicit remainder enclose every returned scalar.
use super::elementary::{
    Bounds,
    Directed,
    LogarithmCache,
    Work,
    integer,
    integer_bounds,
    inward_round,
    negative_exp,
    positive_expm1,
};
use super::{
    BigDecimal,
    BigInteger,
    DecimalError,
    MathContext,
    RoundingMode,
};
// Preserve generated constant-table lowering across host and device targets.
#[allow(clippy::large_const_arrays)]
mod bernoulli;
mod bootstrap;
mod prefix;
pub use bootstrap::{
    BernoulliCoefficients,
    DecimalSpecialFunctions,
};
pub use prefix::DecimalCoefficientScratch;

trait Coefficients<const A: usize> {
    fn prepare(&mut self, precision: u32) -> Result<(), DecimalError>;
    fn capacity(&self) -> usize;
    fn get(&mut self, k: usize, d: &Directed) -> Result<Bounds<A>, DecimalError>;
}
struct Cached;
impl<const A: usize> Coefficients<A> for Cached {
    fn prepare(&mut self, precision: u32) -> Result<(), DecimalError> {
        if precision > 324 {
            Err(DecimalError::RoundingUncertain)
        } else {
            Ok(())
        }
    }
    fn capacity(&self) -> usize {
        bernoulli::COEFFICIENTS.len()
    }
    fn get(&mut self, k: usize, d: &Directed) -> Result<Bounds<A>, DecimalError> {
        bernoulli(k, d)
    }
}

// A fixed-capacity scalar has fixed scratch. The public coefficient request
// reports an error above this bound, before indexing or numerical work.
pub(crate) const MAX_SPECIAL_ORDER: u32 = 128;

impl<const N: usize> BigDecimal<N> {
    /// Maximum log-Gamma/zeta coefficient order for registered decimal widths.
    /// A later derivative needs one additional coefficient order.
    pub const MAX_SPECIAL_ORDER: u32 = MAX_SPECIAL_ORDER;
}

impl<const A: usize> Bounds<A> {
    pub(super) fn point(value: Work<A>) -> Self {
        Self { lo: value, hi: value }
    }
    pub(super) fn int(value: i64) -> Self {
        Self::point(integer(value))
    }
    pub(super) fn neg(self) -> Result<Self, DecimalError> {
        Ok(Self {
            lo: self.hi.exact_neg()?,
            hi: self.lo.exact_neg()?,
        })
    }
    pub(super) fn add(self, rhs: Self, d: &Directed) -> Result<Self, DecimalError> {
        Ok(Self {
            lo: self.lo.add_with_context(rhs.lo, &d.down)?,
            hi: self.hi.add_with_context(rhs.hi, &d.up)?,
        })
    }
    pub(super) fn sub(self, rhs: Self, d: &Directed) -> Result<Self, DecimalError> {
        self.add(rhs.neg()?, d)
    }
    #[inline(never)]
    pub(super) fn mul(mut self, mut rhs: Self, d: &Directed) -> Result<Self, DecimalError> {
        if (self.lo == Work::ZERO && self.hi == Work::ZERO) || (rhs.lo == Work::ZERO && rhs.hi == Work::ZERO) {
            return Ok(Self::int(0));
        }
        let mut negative = false;
        if self.hi <= Work::ZERO {
            self = self.neg()?;
            negative = !negative;
        }
        if rhs.hi <= Work::ZERO {
            rhs = rhs.neg()?;
            negative = !negative;
        }
        if self.lo >= Work::ZERO && rhs.lo >= Work::ZERO {
            let result = Self {
                lo: self.lo.mul_with_context(rhs.lo, &d.down)?,
                hi: self.hi.mul_with_context(rhs.hi, &d.up)?,
            };
            return if negative { result.neg() } else { Ok(result) };
        }
        let products = [(self.lo, rhs.hi), (self.hi, rhs.lo), (self.hi, rhs.hi)];
        let mut lo = self.lo.mul_with_context(rhs.lo, &d.down)?;
        let mut hi = self.lo.mul_with_context(rhs.lo, &d.up)?;
        #[rustc_unroll(never)]
        for (a, b) in products {
            lo = lo.min(a.mul_with_context(b, &d.down)?);
            hi = hi.max(a.mul_with_context(b, &d.up)?);
        }
        let result = Self { lo, hi };
        if negative { result.neg() } else { Ok(result) }
    }
    pub(super) fn div(mut self, mut rhs: Self, d: &Directed) -> Result<Self, DecimalError> {
        if rhs.hi < Work::ZERO {
            self = self.neg()?;
            rhs = rhs.neg()?;
        }
        if rhs.lo <= Work::ZERO {
            return Err(DecimalError::DivisionByZero);
        }
        let inverse = Self {
            lo: Work::ONE.div_with_context(rhs.hi, &d.down)?,
            hi: Work::ONE.div_with_context(rhs.lo, &d.up)?,
        };
        self.mul(inverse, d)
    }
    fn pow(self, mut exponent: u32, d: &Directed) -> Result<Self, DecimalError> {
        let mut base = self;
        let mut result = Self::int(1);
        while exponent != 0 {
            if exponent & 1 != 0 {
                result = result.mul(base, d)?;
            }
            exponent >>= 1;
            if exponent != 0 {
                base = base.mul(base, d)?;
            }
        }
        Ok(result)
    }
    fn log(self, cache: &mut LogarithmCache<'_, A>) -> Result<Self, DecimalError> {
        if self.lo <= Work::ZERO {
            return Err(DecimalError::Domain);
        }
        Ok(Self {
            lo: cache.logarithm(self.lo)?.lo,
            hi: cache.logarithm(self.hi)?.hi,
        })
    }
    pub(super) fn exp(mut self, d: &Directed) -> Result<Self, DecimalError> {
        fn small<const A: usize>(x: Work<A>, d: &Directed) -> Result<Bounds<A>, DecimalError> {
            if x == Work::ZERO {
                return Ok(Bounds::int(1));
            }
            let negative = x < Work::ZERO;
            let a = if negative { x.exact_neg()? } else { x };
            let u = positive_expm1(a, d)?;
            if negative {
                negative_exp(u, d)
            } else {
                u.add(Bounds::int(1), d)
            }
        }
        if self.magnitude()? > integer_bounds(3 * (i64::from(i32::MAX) + i64::from(d.down.precision()) + 4), d)?.hi {
            return Err(DecimalError::ScaleOverflow);
        }
        let threshold = Work::from_parts(BigInteger::from(625), 4);
        let mut squarings = 0;
        // Endpoints can already use every guard digit. Directed halvings enclose
        // them without requiring additional exact coefficient digits.
        while self.magnitude()? > threshold {
            self = Self {
                lo: self.lo.div_with_context(Work::TWO, &d.down)?,
                hi: self.hi.div_with_context(Work::TWO, &d.up)?,
            };
            squarings += 1;
        }
        let mut result = Self {
            lo: small(self.lo, d)?.lo,
            hi: small(self.hi, d)?.hi,
        };
        for _ in 0..squarings {
            result = result.mul(result, d)?;
        }
        Ok(result)
    }
    fn magnitude(self) -> Result<Work<A>, DecimalError> {
        Ok(self.lo.abs().max(self.hi.abs()))
    }
    fn widen(self, radius: Work<A>, d: &Directed) -> Result<Self, DecimalError> {
        Ok(Self {
            lo: self.lo.sub_with_context(radius, &d.down)?,
            hi: self.hi.add_with_context(radius, &d.up)?,
        })
    }
}

// Parse only the working precision prefix, keeping the large table in read-only
// storage. Each endpoint is a finite decimal; no F32/F64 conversion occurs.
fn bernoulli<const A: usize>(k: usize, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    if k == 0 || k > bernoulli::COEFFICIENTS.len() || d.down.precision() > 324 {
        return Err(DecimalError::RoundingUncertain);
    }
    let (exponent, chunks) = &bernoulli::COEFFICIENTS[k - 1];
    let precision = d.down.precision() as usize;
    let mut coefficient = BigInteger::<A>::ZERO;
    let mut done = 0;
    while done < precision {
        let step = (precision - done).min(9);
        coefficient = coefficient * BigInteger::from(10u32.pow(step as u32));
        coefficient = coefficient + BigInteger::from(chunks[done / 9] / 10u32.pow((9 - step) as u32));
        done += step;
    }
    let scale = precision as i64 - 1 - i64::from(*exponent);
    let bounds = Bounds {
        lo: Work::from_parts(coefficient, scale),
        hi: Work::from_parts(coefficient + BigInteger::ONE, scale),
    };
    if k & 1 == 0 { bounds.neg() } else { Ok(bounds) }
}
fn epsilon<const A: usize>(d: &Directed) -> Work<A> {
    Work::from_parts(BigInteger::ONE, i64::from(d.down.precision()) - 8)
}
fn acceptable<const A: usize>(sum: Bounds<A>, error: Work<A>, d: &Directed) -> Result<bool, DecimalError> {
    Ok(error <= sum.magnitude()?.mul_with_context(epsilon(d), &d.down)?)
}
// Stirling's series is asymptotic and its coefficient table finite, so beside
// a zero of the result no term may pass `acceptable`. The remainder is below
// the first omitted term wherever the series stops, and rounding has already
// given the partial sum a width that later terms cannot remove. The series
// therefore also stops once that term is within that width: the enclosure is
// then at most three times as wide as rounding alone makes it, and the caller
// decides whether it rounds.
fn stirling_stops<const A: usize>(partial: Bounds<A>, error: Work<A>, d: &Directed) -> Result<bool, DecimalError> {
    Ok(acceptable(partial, error, d)? || error <= partial.hi.sub_with_context(partial.lo, &d.up)?)
}

// Normalized local log-Gamma coefficients. For k>=2, C_k=(-1)^k*zeta(k,x)/k.
// Shifting x is bounded by working precision and derivative order, not its scale.
#[inline(never)]
fn log_gamma<const A: usize>(
    x: Work<A>,
    order: u32,
    d: &Directed,
    coefficients: &mut impl Coefficients<A>,
) -> Result<Bounds<A>, DecimalError> {
    let mut logarithms = LogarithmCache::new(d);
    let one = Bounds::int(1);
    let half = Bounds::point(Work::from_parts(BigInteger::from(5), 1));
    let target = integer::<A>(i64::from(d.down.precision() + order) / 2 + 24);
    let mut y = Bounds::point(x);
    let mut correction = Bounds::int(0);
    while y.lo < target {
        let term = if order == 0 {
            y.log(&mut logarithms)?
        } else {
            let term = one.div(y, d)?.pow(order, d)?.div(Bounds::int(i64::from(order)), d)?;
            if order & 1 == 0 { term.neg()? } else { term }
        };
        correction = correction.add(term, d)?;
        y = y.add(one, d)?;
    }
    let inverse = one.div(y, d)?;
    let square = inverse.mul(inverse, d)?;
    let mut sum = if order == 0 {
        let tau = Bounds {
            lo: Work::tau(&d.down)?,
            hi: Work::tau(&d.up)?,
        };
        y.sub(half, d)?
            .mul(y.log(&mut logarithms)?, d)?
            .sub(y, d)?
            .add(tau.log(&mut logarithms)?.mul(half, d)?, d)?
    } else if order == 1 {
        y.log(&mut logarithms)?.sub(inverse.mul(half, d)?, d)?
    } else {
        let first = inverse
            .pow(order - 1, d)?
            .div(Bounds::int(i64::from(order) * (i64::from(order) - 1)), d)?;
        let second = inverse.pow(order, d)?.div(Bounds::int(2 * i64::from(order)), d)?;
        let result = first.add(second, d)?;
        if order & 1 != 0 { result.neg()? } else { result }
    };
    let mut power = inverse.pow(if order == 0 { 1 } else { order + 1 }, d)?;
    // B_(2k)/(2k)! times (2k-2)! at order zero, or
    // (-1)^order * (2k+order-2)! / order! for positive orders.
    let mut factor = one;
    for k in 1..=coefficients.capacity() {
        let signed = if order & 1 != 0 { factor.neg()? } else { factor };
        let term = coefficients.get(k, d)?.mul(signed, d)?.mul(power, d)?;
        let error = term.magnitude()?;
        let corrected = sum.sub(correction, d)?;
        if stirling_stops(corrected, error, d)? {
            return corrected.widen(error, d);
        }
        sum = sum.add(term, d)?;
        power = power.mul(square, d)?;
        let start = 2 * k as i64 + i64::from(order) - 1;
        factor = factor.mul(Bounds::int(start), d)?.mul(Bounds::int(start + 1), d)?;
    }
    Err(DecimalError::RoundingUncertain)
}

// Coefficient of (q^(1-s)-1)/(s-1), including the removable point s=1.
// Expanding the entire exponential moment avoids powers of 1/(s-1).
fn deflated_integral<const A: usize>(
    delta: Bounds<A>,
    logq: Bounds<A>,
    order: u32,
    d: &Directed,
) -> Result<Bounds<A>, DecimalError> {
    let negative_log = logq.neg()?;
    let argument = negative_log.mul(delta, d)?;
    // Away from the pole the exponential quotient avoids an alternating
    // entire series with cancellation proportional to (s-1)*log(q).
    if delta.lo > Work::ZERO && argument.hi < integer(-2 * (i64::from(order) + 1)) {
        let inverse = Bounds::int(1).div(delta, d)?;
        let mut exponential = Bounds::int(1);
        let mut quotient = inverse;
        for k in 1..=order {
            exponential = exponential.mul(negative_log, d)?.div(Bounds::int(i64::from(k)), d)?;
            quotient = exponential.sub(quotient, d)?.mul(inverse, d)?;
        }
        let mut pole = inverse.pow(order + 1, d)?;
        if order & 1 != 0 {
            pole = pole.neg()?;
        }
        return quotient.mul(argument.exp(d)?, d)?.sub(pole, d);
    }
    let mut factor = negative_log;
    for k in 1..=order {
        factor = factor.mul(negative_log, d)?.div(Bounds::int(i64::from(k)), d)?;
    }
    let mut power = Bounds::int(1);
    let mut sum = power.div(Bounds::int(i64::from(order) + 1), d)?;
    let magnitude = argument.magnitude()?;
    let mut j = 0u32;
    loop {
        j = j.checked_add(1).ok_or(DecimalError::RoundingUncertain)?;
        power = power.mul(argument, d)?.div(Bounds::int(i64::from(j)), d)?;
        let term = power.div(Bounds::int(i64::from(j) + i64::from(order) + 1), d)?;
        // For j+1>2*|argument|, subsequent absolute ratios are below 1/2.
        if integer::<A>(i64::from(j) + 1) > magnitude.mul_with_context(Work::TWO, &d.up)? {
            let tail = term.magnitude()?.mul_with_context(Work::TWO, &d.up)?;
            if acceptable(sum, tail, d)? {
                return factor.mul(sum.widen(tail, d)?, d);
            }
        }
        sum = sum.add(term, d)?;
    }
}

// For s>1 the terms after the first sum to less than
// 2^-s + integral_2^inf x^-s dx = 2^-s*(s+1)/(s-1), which is below 1/(s-1) and,
// from s=3, below 2^(1-s). Order zero therefore lies strictly inside
//     1 < zeta(s) < 1 + 1/(s-1),      1 - 1/(s-1) < zeta(s) - 1/(s-1) < 1.
// Once 2^-s is below the working precision the series cannot show on which
// side of 1, or of 1-1/(s-1), its value lies. Directed rounding needs that
// side, so the enclosure is cut at 1 for zeta and at both of its bounds for
// the deflated form.
#[inline(never)]
fn zeta_limits<const A: usize>(
    value: Bounds<A>,
    s: Work<A>,
    order: usize,
    deflated: bool,
    d: &Directed,
) -> Result<Bounds<A>, DecimalError> {
    if order != 0 || s <= Work::ONE {
        return Ok(value);
    }
    if !deflated {
        return Ok(Bounds {
            lo: value.lo.max(Work::ONE),
            hi: value.hi,
        });
    }
    let pole = Bounds::int(1).div(Bounds::point(s).sub(Bounds::int(1), d)?, d)?;
    Ok(Bounds {
        lo: value.lo.max(Work::ONE.sub_with_context(pole.hi, &d.down)?),
        hi: value.hi.min(Work::ONE),
    })
}

// Order zero without the series. Beyond s=4p+1 at working precision p the
// terms after the first sum to less than 2^(1-s) < 16^-p < 10^-p, so 1+10^-p
// rounded up is a strict upper endpoint, and q^-s may no longer fit the
// exponent range that the series needs.
#[inline(never)]
fn zeta_without_series<const A: usize>(
    s: Work<A>,
    deflated: bool,
    d: &Directed,
) -> Result<Option<Bounds<A>>, DecimalError> {
    let precision = i64::from(d.down.precision());
    if s <= integer(4 * precision + 1) {
        return Ok(None);
    }
    let mut value = Bounds {
        lo: Work::ONE,
        hi: Work::ONE.add_with_context(Work::from_parts(BigInteger::ONE, precision), &d.up)?,
    };
    if deflated {
        value = value.sub(Bounds::int(1).div(Bounds::point(s).sub(Bounds::int(1), d)?, d)?, d)?;
    }
    zeta_limits(value, s, 0, deflated, d).map(Some)
}

// C_n(s)=zeta^(n)(s)/n!, using polynomial arithmetic only in the short
// rising factorial. Its fixed scratch is shared by CPU/CUDA/HIP.
#[inline(never)]
fn zeta<const A: usize>(
    s: Work<A>,
    order: u32,
    deflated: bool,
    d: &Directed,
    coefficients: &mut impl Coefficients<A>,
) -> Result<Bounds<A>, DecimalError> {
    if order > MAX_SPECIAL_ORDER {
        return Err(DecimalError::InvalidOrder);
    }
    if order == 0
        && let Some(value) = zeta_without_series(s, deflated, d)?
    {
        return Ok(value);
    }
    let n = order as usize;
    let q = i64::from(d.down.precision() + order) + 24;
    let mut logarithms = LogarithmCache::new(d);
    let logq = logarithms.logarithm(integer(q))?;
    let base = logq.mul(Bounds::point(s), d)?.neg()?.exp(d)?;
    let delta = Bounds::point(s).sub(Bounds::int(1), d)?;
    let mut sum = if deflated {
        deflated_integral(delta, logq, order, d)?
    } else {
        let inverse = Bounds::int(1).div(delta, d)?;
        let mut e = Bounds::int(1);
        let mut value = inverse;
        for k in 1..=order {
            e = e.mul(logq.neg()?, d)?.div(Bounds::int(i64::from(k)), d)?;
            value = e.sub(value, d)?.mul(inverse, d)?;
        }
        value.mul(base, d)?.mul(Bounds::int(q), d)?
    };
    let mut exponential = base;
    for k in 1..=order {
        exponential = exponential.mul(logq.neg()?, d)?.div(Bounds::int(i64::from(k)), d)?;
    }
    sum = sum.add(exponential.div(Bounds::int(2), d)?, d)?;
    for k in 1..q {
        let logarithm = logarithms.logarithm(integer(k))?;
        let mut term = logarithm.mul(Bounds::point(s), d)?.neg()?.exp(d)?;
        for j in 1..=order {
            term = term.mul(logarithm.neg()?, d)?.div(Bounds::int(i64::from(j)), d)?;
        }
        sum = sum.add(term, d)?;
    }
    let mut rising = [Bounds::int(0); MAX_SPECIAL_ORDER as usize + 1];
    rising[0] = Bounds::int(1);
    let divisor = Bounds::int(q);
    for k in 1..=coefficients.capacity() {
        // Add factors s+2k-2 then (after the correction) s+2k-1.
        #[rustc_unroll(never)]
        for r in [2 * k - 2, 2 * k - 1] {
            let factor = Bounds::point(s).add(Bounds::int(r as i64), d)?;
            for j in (0..=n.min(r + 1)).rev() {
                let previous = if j == 0 { Bounds::int(0) } else { rising[j - 1] };
                rising[j] = rising[j].mul(factor, d)?.add(previous, d)?.div(divisor, d)?;
            }
            if r & 1 == 0 {
                let mut e = base;
                let mut term = Bounds::int(0);
                for j in 0..=n {
                    term = term.add(rising[n - j].mul(e, d)?, d)?;
                    if j < n {
                        e = e.mul(logq.neg()?, d)?.div(Bounds::int(j as i64 + 1), d)?;
                    }
                }
                // This k's correction is not included until its remainder test.
                // Keep it in one scalar while finishing the rising factorial.
                let correction = coefficients.get(k, d)?.mul(term, d)?;
                // At degree zero the sign-known real remainder permits testing
                // the first omitted correction; higher degrees use Theorem 1.
                if n == 0 && acceptable(sum, correction.magnitude()?, d)? {
                    return zeta_limits(sum.widen(correction.magnitude()?, d)?, s, n, deflated, d);
                }
                sum = sum.add(correction, d)?;
            }
        }
        // Bound the remainder after k corrections. P=(s+t)_(2k)/q^(2k).
        // J_j/q^(1-s-2k)=(L^j/j! + previous)/(s+2k-1).
        let b = Bounds::point(s).add(Bounds::int(2 * k as i64 - 1), d)?;
        let mut logpower = Bounds::int(1);
        let mut integral = logpower.div(b, d)?;
        let mut error = rising[n].mul(integral, d)?.hi;
        for j in 1..=n {
            logpower = logpower.mul(logq, d)?.div(Bounds::int(j as i64), d)?;
            integral = logpower.add(integral, d)?.div(b, d)?;
            error = error.add_with_context(rising[n - j].mul(integral, d)?.hi, &d.up)?;
        }
        // |periodic B_(2k)| <= |B_(2k)| (Fourier-series triangle inequality).
        error = error
            .mul_with_context(coefficients.get(k, d)?.magnitude()?, &d.up)?
            .mul_with_context(base.hi, &d.up)?
            .mul_with_context(integer(q), &d.up)?;
        if acceptable(sum, error, d)? {
            return zeta_limits(sum.widen(error, d)?, s, n, deflated, d);
        }
    }
    Err(DecimalError::RoundingUncertain)
}

#[derive(Clone, Copy)]
enum Function {
    Gamma,
    LogGamma(u32),
    Polygamma(u32),
    Zeta(u32, bool),
}
#[inline(never)]
fn evaluate<const N: usize, const A: usize>(
    input: BigDecimal<N>,
    context: &MathContext,
    function: Function,
    coefficients: &mut impl Coefficients<A>,
) -> Result<BigDecimal<N>, DecimalError> {
    if context.precision() > BigDecimal::<N>::max_precision() {
        return Err(DecimalError::InvalidPrecision);
    }
    match function {
        Function::LogGamma(order) | Function::Zeta(order, _) if order > MAX_SPECIAL_ORDER => {
            return Err(DecimalError::InvalidOrder);
        }
        Function::Polygamma(order) if order >= MAX_SPECIAL_ORDER => {
            return Err(DecimalError::InvalidOrder);
        }
        _ => {}
    }
    let is_zeta = matches!(function, Function::Zeta(..));
    if input < BigDecimal::ZERO || (!is_zeta && input == BigDecimal::ZERO) {
        return Err(DecimalError::Domain);
    }
    if matches!(function, Function::Zeta(_, false)) && input == BigDecimal::ONE {
        return Err(DecimalError::DivisionByZero);
    }
    if matches!(function, Function::LogGamma(0)) && (input == BigDecimal::ONE || input == BigDecimal::TWO) {
        return Ok(BigDecimal::ZERO);
    }
    if let Function::Zeta(0, deflated) = function
        && input == BigDecimal::ZERO
    {
        return BigDecimal::from_parts(BigInteger::from(if deflated { 5 } else { -5 }), 1).round(context);
    }
    let x = input.widen::<A>();
    if matches!(function, Function::Gamma)
        && x >= Work::ONE
        && (x.scale() <= 0 || x == x.rescale(0, RoundingMode::TowardZero)?)
    {
        let mut result = Work::<A>::ONE;
        let mut k = Work::<A>::ONE;
        while k < x {
            match result.exact_mul(k) {
                Ok(value) => result = value,
                Err(DecimalError::CoefficientOverflow) => break,
                Err(error) => return Err(error),
            }
            k = k.exact_add(Work::ONE)?;
        }
        if k == x {
            return result.round(context)?.narrow_then_round::<N>(context);
        }
    }
    super::certify::with_precision(context, Work::<A>::max_precision(), 20, |precision| {
        let d = Directed::new(precision)?;
        coefficients.prepare(precision)?;
        let bounds = match function {
            Function::Gamma => log_gamma(x, 0, &d, coefficients).and_then(|v| v.exp(&d)),
            Function::LogGamma(order) => log_gamma(x, order, &d, coefficients),
            Function::Polygamma(order) => {
                let degree = order.checked_add(1).ok_or(DecimalError::InvalidOrder)?;
                log_gamma(x, degree, &d, coefficients).and_then(|mut v| {
                    for k in 2..=degree {
                        v = v.mul(Bounds::int(i64::from(k)), &d)?;
                    }
                    Ok(v)
                })
            }
            Function::Zeta(order, deflated) => zeta(x, order, deflated, &d, coefficients),
        };
        match bounds {
            Ok(bounds) => {
                if context.rounding() == RoundingMode::Unnecessary {
                    let nearest = MathContext::new(context.precision(), RoundingMode::HalfEven)?;
                    let lo = bounds.lo.round(&nearest)?;
                    let hi = bounds.hi.round(&nearest)?;
                    // A common rounded candidate outside the enclosure proves
                    // inexactness. An enclosure containing it is inconclusive.
                    if lo == hi && (lo < bounds.lo || lo > bounds.hi) {
                        return Err(DecimalError::Inexact);
                    }
                } else if bounds.lo > Work::ZERO || bounds.hi < Work::ZERO {
                    let lo = inward_round(bounds.lo, true, context)?;
                    let hi = inward_round(bounds.hi, false, context)?;
                    if lo == hi {
                        return lo.narrow_then_round::<N>(context).map(Some);
                    }
                }
            }
            Err(DecimalError::RoundingUncertain) => {}
            Err(error) => return Err(error),
        }
        Ok(None)
    })
}

macro_rules! registered {
    ($n:literal, $_e:literal, $_c:literal, $a:literal, $_tag:ident) => {
        impl BigDecimal<$n> {
            /// Correctly rounded Gamma(x) for x>0, or an explicit numerical error.
            pub fn gamma_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Gamma, &mut Cached)
            }
            /// Correctly rounded real log(Gamma(x)) for x>0, or an explicit numerical error.
            pub fn log_gamma_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::LogGamma(0), &mut Cached)
            }
            /// Correctly rounded digamma(x) for x>0, or an explicit numerical error.
            pub fn digamma_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                self.polygamma_with_context(0, context)
            }
            /// Correctly rounded order-th derivative of digamma(x) for x>0, or an
            /// explicit numerical error.
            pub fn polygamma_with_context(self, order: u32, context: &MathContext) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Polygamma(order), &mut Cached)
            }
            /// Normalized local log-Gamma coefficient, d^order log(Gamma(x))/order!.
            pub fn log_gamma_coefficient_with_context(
                self,
                order: u32,
                context: &MathContext,
            ) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::LogGamma(order), &mut Cached)
            }
            /// Riemann zeta for real x>=0, x!=1, including analytic continuation below one.
            pub fn zeta_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                self.zeta_coefficient_with_context(0, false, context)
            }
            /// Zeta(x)-1/(x-1), evaluated directly and finite at x=1.
            pub fn deflated_zeta_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
                self.zeta_coefficient_with_context(0, true, context)
            }
            /// Normalized derivative of zeta or its deflated form. Orders 0..=128 have
            /// fixed scratch; greater requests return InvalidOrder before evaluation.
            /// Order zero has no upper argument limit: past the reach of the series
            /// it is enclosed from its first term. Positive orders evaluate `q^-x`
            /// and return ScaleOverflow where that leaves the exponential's range,
            /// from about x=1.2e9 depending on the precision.
            pub fn zeta_coefficient_with_context(
                self,
                order: u32,
                deflated: bool,
                context: &MathContext,
            ) -> Result<Self, DecimalError> {
                evaluate::<$n, $a>(self, context, Function::Zeta(order, deflated), &mut Cached)
            }
        }
    };
}
crate::registered_decimal_widths!(registered);

#[cfg(test)]
mod tests {
    use super::super::elementary::logarithm;
    use super::*;
    #[test]
    fn mixed_sign_product_preserves_directed_parts_and_first_error() {
        let d = Directed::new(3).unwrap();
        let lhs = Bounds::<1> {
            lo: Work::from_parts(BigInteger::from(-4321), 3),
            hi: Work::from_parts(BigInteger::from(2345), 3),
        };
        let rhs = Bounds::<1> {
            lo: Work::from_parts(BigInteger::from(-321), 2),
            hi: Work::from_parts(BigInteger::from(123), 2),
        };
        let result = lhs.mul(rhs, &d).unwrap();
        // Exact extrema are -7.52745 and 13.87041; round outwards to three digits.
        assert_eq!(
            (result.lo.coefficient(), result.lo.scale()),
            (BigInteger::from(-753), 2)
        );
        assert_eq!((result.hi.coefficient(), result.hi.scale()), (BigInteger::from(139), 1));

        let lhs = Bounds::<1> {
            lo: Work::from_parts(BigInteger::NEG_ONE, i64::MAX),
            hi: Work::ONE,
        };
        let rhs = Bounds::<1> {
            lo: Work::from_parts(BigInteger::NEG_ONE, 1),
            hi: Work::ONE,
        };
        assert_eq!(lhs.mul(rhs, &d).err(), Some(DecimalError::ScaleOverflow));
    }

    #[test]
    fn narrow_work_width_exponential_has_positive_limit() {
        let d = Directed::new(Work::<1>::max_precision()).unwrap();
        let result = Bounds::<1>::point(Work::from_parts(BigInteger::from(5), 1))
            .exp(&d)
            .unwrap();
        let target = MathContext::new(6, RoundingMode::HalfEven).unwrap();
        let expected = Work::from_parts(BigInteger::from(164872), 5);
        assert_eq!(result.lo.round(&target).unwrap(), expected);
        assert_eq!(result.hi.round(&target).unwrap(), expected);
    }
    #[test]
    fn full_precision_interval_exponential() {
        for precision in [48, 72, 86] {
            let d = Directed::new(precision).unwrap();
            let logq = logarithm(integer::<9>(i64::from(precision) + 64 + 24), &d).unwrap();
            let argument = logq
                .mul(Bounds::point(Work::from_parts(BigInteger::from(5), 1)), &d)
                .unwrap();
            let result = argument.exp(&d).unwrap();
            let q = integer::<9>(i64::from(precision) + 64 + 24);
            assert!(result.lo.mul_with_context(result.lo, &d.down).unwrap() <= q);
            assert!(result.hi.mul_with_context(result.hi, &d.up).unwrap() >= q);
        }
    }
}
