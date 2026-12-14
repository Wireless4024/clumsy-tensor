//! Original directed-decimal recurrence for the coefficients of tan(z/4)/4.
//! The tangent/Bernoulli identity is Brent and Harvey (2013), equation (14):
//! <https://maths-people.anu.edu.au/~brent/pd/rpb242.pdf>. No implementation code
//! or precomputed numerical input is imported by this generator.
use super::{
    BigDecimal,
    BigInteger,
    Bounds,
    Coefficients,
    DecimalError,
    Directed,
    Function,
    MathContext,
    Work,
    evaluate,
};

/// Generate certified closed bounds for B_(2k)/(2k)!, starting at k=1.
///
/// Uses only directed BigDecimal arithmetic, for any coefficient width. There
/// is no zeta, pi, floating-point, table, allocation or registered-dtype
/// dependency. Caller-owned slices hold the positive tangent coefficients;
/// keep returned Bernoulli bounds separately if a reusable table is needed.
/// The slice length determines the number of available coefficients.
///
/// With a_n=[z^(2n-1)] tan(z/4)/4, the differential equation gives
/// a_1=1/16 and a_n=sum_(i=1)^(n-1) a_i*a_(n-i)/(2n-1). All terms are positive.
/// B_(2n)/(2n)!=(-1)^(n-1)*a_n/(1-4^(-n)). Generating K coefficients uses
/// O(K^2) decimal arithmetic and O(K) caller-owned storage. A wider context
/// narrows the certified intervals; callers accept target rounding only when
/// both endpoints round identically. Insufficient guard digits are not hidden.
pub struct BernoulliCoefficients<'a, const N: usize> {
    lower: &'a mut [BigDecimal<N, i64>],
    upper: &'a mut [BigDecimal<N, i64>],
    count: usize,
    inverse_four: Bounds<N>,
    directed: Directed,
}
impl<'a, const N: usize> BernoulliCoefficients<'a, N> {
    /// Initialize scratch without reading its contents. Precision must fit N;
    /// unequal scratch lengths or an unrepresentable index return InvalidOrder.
    pub fn new(
        lower: &'a mut [BigDecimal<N, i64>],
        upper: &'a mut [BigDecimal<N, i64>],
        precision: u32,
    ) -> Result<Self, DecimalError> {
        if precision > Work::<N>::max_precision() {
            return Err(DecimalError::InvalidPrecision);
        }
        if lower.len() != upper.len() || lower.len() > i32::MAX as usize / 2 {
            return Err(DecimalError::InvalidOrder);
        }
        Ok(Self {
            lower,
            upper,
            count: 0,
            inverse_four: Bounds::int(1),
            directed: Directed::new(precision)?,
        })
    }
    pub fn generated_count(&self) -> usize {
        self.count
    }
    pub fn capacity(&self) -> usize {
        self.lower.len()
    }
    /// Retrieve a one-based coefficient, generating the missing prefix as needed.
    pub fn coefficient_bounds(&mut self, k: usize) -> Result<(BigDecimal<N, i64>, BigDecimal<N, i64>), DecimalError> {
        if k == 0 || k > self.capacity() {
            return Err(DecimalError::InvalidOrder);
        }
        while self.count < k {
            if let Some(bounds) = self.next_bounds()?
                && self.count == k
            {
                return Ok(bounds);
            }
        }
        let d = &self.directed;
        let inverse_four = Bounds::int(1).div(Bounds::int(4), d)?.pow(k as u32, d)?;
        let a = Bounds {
            lo: self.lower[k - 1],
            hi: self.upper[k - 1],
        };
        let mut coefficient = a.div(Bounds::int(1).sub(inverse_four, d)?, d)?;
        if k & 1 == 0 {
            coefficient = coefficient.neg()?;
        }
        Ok((coefficient.lo, coefficient.hi))
    }
    /// Return the next closed enclosure, or None when scratch capacity is used.
    /// An arithmetic error leaves the generated prefix and index unchanged.
    pub fn next_bounds(&mut self) -> Result<Option<(BigDecimal<N, i64>, BigDecimal<N, i64>)>, DecimalError> {
        if self.count == self.lower.len() {
            return Ok(None);
        }
        let n = self.count + 1;
        let d = &self.directed;
        let a = if n == 1 {
            Bounds::point(Work::from_parts(BigInteger::from(625), 4))
        } else {
            let mut sum = Bounds::int(0);
            for i in 1..=n / 2 {
                let left = Bounds {
                    lo: self.lower[i - 1],
                    hi: self.upper[i - 1],
                };
                let right = Bounds {
                    lo: self.lower[n - i - 1],
                    hi: self.upper[n - i - 1],
                };
                let mut term = left.mul(right, d)?;
                if i != n - i {
                    term = term.mul(Bounds::int(2), d)?;
                }
                sum = sum.add(term, d)?;
            }
            sum.div(Bounds::int((2 * n - 1) as i64), d)?
        };
        let inverse_four = self.inverse_four.div(Bounds::int(4), d)?;
        let mut coefficient = a.div(Bounds::int(1).sub(inverse_four, d)?, d)?;
        if n & 1 == 0 {
            coefficient = coefficient.neg()?;
        }
        self.lower[self.count] = a.lo;
        self.upper[self.count] = a.hi;
        self.inverse_four = inverse_four;
        self.count = n;
        Ok(Some((coefficient.lo, coefficient.hi)))
    }
}

impl<const N: usize> Coefficients<N> for BernoulliCoefficients<'_, N> {
    fn prepare(&mut self, precision: u32) -> Result<(), DecimalError> {
        if precision > Work::<N>::max_precision() {
            return Err(DecimalError::InvalidPrecision);
        }
        if precision != self.directed.down.precision() {
            self.directed = Directed::new(precision)?;
            self.count = 0;
            self.inverse_four = Bounds::int(1);
        }
        Ok(())
    }
    fn capacity(&self) -> usize {
        self.capacity()
    }
    fn get(&mut self, k: usize, _: &Directed) -> Result<Bounds<N>, DecimalError> {
        let (lo, hi) = self.coefficient_bounds(k)?;
        Ok(Bounds { lo, hi })
    }
}

/// Shared gamma/zeta algorithms with caller-owned, generated Bernoulli storage.
///
/// A is the working coefficient width; each result's width N may be any N<=A.
/// No registered dtype or cached-prefix limit is required. Precision retries
/// rebuild the coefficient prefix at their working precision; subsequent calls
/// reuse it while that precision is unchanged. Insufficient working precision
/// or coefficient capacity returns an error, never an uncertified answer.
/// This is scalar workspace, not a new Tensor dtype or an implicit allocation.
pub struct DecimalSpecialFunctions<'a, const A: usize> {
    coefficients: BernoulliCoefficients<'a, A>,
}
impl<'a, const A: usize> DecimalSpecialFunctions<'a, A> {
    pub fn new(lower: &'a mut [BigDecimal<A, i64>], upper: &'a mut [BigDecimal<A, i64>]) -> Result<Self, DecimalError> {
        if lower.is_empty() {
            return Err(DecimalError::InvalidOrder);
        }
        Ok(Self {
            coefficients: BernoulliCoefficients::new(lower, upper, 1)?,
        })
    }
    pub fn coefficient_capacity(&self) -> usize {
        self.coefficients.capacity()
    }
    pub fn gamma<const N: usize>(
        &mut self,
        x: BigDecimal<N>,
        context: &MathContext,
    ) -> Result<BigDecimal<N>, DecimalError> {
        evaluate::<N, A>(x, context, Function::Gamma, &mut self.coefficients)
    }
    pub fn log_gamma<const N: usize>(
        &mut self,
        x: BigDecimal<N>,
        context: &MathContext,
    ) -> Result<BigDecimal<N>, DecimalError> {
        self.log_gamma_coefficient(x, 0, context)
    }
    pub fn digamma<const N: usize>(
        &mut self,
        x: BigDecimal<N>,
        context: &MathContext,
    ) -> Result<BigDecimal<N>, DecimalError> {
        self.polygamma(x, 0, context)
    }
    pub fn polygamma<const N: usize>(
        &mut self,
        x: BigDecimal<N>,
        order: u32,
        context: &MathContext,
    ) -> Result<BigDecimal<N>, DecimalError> {
        evaluate::<N, A>(x, context, Function::Polygamma(order), &mut self.coefficients)
    }
    pub fn log_gamma_coefficient<const N: usize>(
        &mut self,
        x: BigDecimal<N>,
        order: u32,
        context: &MathContext,
    ) -> Result<BigDecimal<N>, DecimalError> {
        evaluate::<N, A>(x, context, Function::LogGamma(order), &mut self.coefficients)
    }
    pub fn zeta<const N: usize>(
        &mut self,
        x: BigDecimal<N>,
        context: &MathContext,
    ) -> Result<BigDecimal<N>, DecimalError> {
        self.zeta_coefficient(x, 0, false, context)
    }
    pub fn deflated_zeta<const N: usize>(
        &mut self,
        x: BigDecimal<N>,
        context: &MathContext,
    ) -> Result<BigDecimal<N>, DecimalError> {
        self.zeta_coefficient(x, 0, true, context)
    }
    pub fn zeta_coefficient<const N: usize>(
        &mut self,
        x: BigDecimal<N>,
        order: u32,
        deflated: bool,
        context: &MathContext,
    ) -> Result<BigDecimal<N>, DecimalError> {
        evaluate::<N, A>(x, context, Function::Zeta(order, deflated), &mut self.coefficients)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MathContext,
        RoundingMode,
    };
    #[test]
    fn generated_coefficients_match_independent_rational_prefixes() {
        let mut lower = [Work::<33>::ZERO; 512];
        let mut upper = lower;
        let mut generator = BernoulliCoefficients::new(&mut lower, &mut upper, 300).unwrap();
        let d = Directed::new(300).unwrap();
        let target = MathContext::new(270, RoundingMode::HalfEven).unwrap();
        for k in 1..=512 {
            let (lo, hi) = generator.next_bounds().unwrap().unwrap();
            if k <= 320 {
                let reference = super::super::bernoulli(k, &d).unwrap();
                let expected = reference.lo.round(&target).unwrap();
                assert_eq!(expected, reference.hi.round(&target).unwrap());
                assert_eq!(lo.round(&target).unwrap(), expected, "lower k={k}");
                assert_eq!(hi.round(&target).unwrap(), expected, "upper k={k}");
            } else if [321, 384, 512].contains(&k) {
                // Independent even-zeta identity (DLMF 25.6.2), using only pi
                // and the integral bound 1 < zeta(r) < 1+2^-r*(1+2/(r-1)).
                // The production zeta evaluator and Bernoulli table are unused.
                let r = 2 * k as u32;
                let one = Bounds::int(1);
                let two = Bounds::int(2);
                let tau = Bounds {
                    lo: Work::tau(&d.down).unwrap(),
                    hi: Work::tau(&d.up).unwrap(),
                };
                let tail = one
                    .add(two.div(Bounds::int(i64::from(r) - 1), &d).unwrap(), &d)
                    .unwrap()
                    .div(two.pow(r, &d).unwrap(), &d)
                    .unwrap();
                let zeta = Bounds {
                    lo: Work::ONE,
                    hi: Work::ONE.add_with_context(tail.hi, &d.up).unwrap(),
                };
                let mut reference = two.div(tau.pow(r, &d).unwrap(), &d).unwrap().mul(zeta, &d).unwrap();
                if k & 1 == 0 {
                    reference = reference.neg().unwrap();
                }
                let target = MathContext::new(150, RoundingMode::HalfEven).unwrap();
                let expected = reference.lo.round(&target).unwrap();
                assert_eq!(reference.hi.round(&target).unwrap(), expected);
                assert_eq!(lo.round(&target).unwrap(), expected, "extended lower k={k}");
                assert_eq!(hi.round(&target).unwrap(), expected, "extended upper k={k}");
            }
        }
        assert_eq!(generator.generated_count(), generator.capacity());
        assert_eq!(generator.next_bounds().unwrap(), None);
    }
    #[test]
    fn unregistered_8160_bit_coefficients_bootstrap_without_a_table() {
        let mut lower = [Work::<255>::ZERO; 8];
        let mut upper = lower;
        let mut generator = BernoulliCoefficients::new(&mut lower, &mut upper, 2400).unwrap();
        let target = MathContext::new(2300, RoundingMode::HalfEven).unwrap();
        // Exact independent rational identities, with ample capacity for each
        // checked (unrounded) denominator product used in the enclosure proof.
        for (p, q) in [
            (1i64, 12i64),
            (-1, 720),
            (1, 30240),
            (-1, 1209600),
            (1, 47900160),
            (-691, 1307674368000),
            (1, 74724249600),
            (-3617, 10670622842880000),
        ] {
            let (lo, hi) = generator.next_bounds().unwrap().unwrap();
            let numerator = Work::from(BigInteger::from(p));
            let denominator = Work::from(BigInteger::from(q));
            assert!(lo.exact_mul(denominator).unwrap() < numerator);
            assert!(hi.exact_mul(denominator).unwrap() > numerator);
            assert_eq!(lo.round(&target).unwrap(), hi.round(&target).unwrap());
        }
    }
}
