//! Gates stay in the widened interval until after any multiplication by x.
//! In particular, neither 1 + erf(x) nor 1 + tanh(x) can recover a rounded-away tail.
use super::{
    BigDecimal,
    BigInteger,
    Bounds,
    DecimalError,
    Directed,
    MathContext,
    Work,
    certified,
    enclosure,
    integer,
    reciprocal_square_root,
};
use crate::ops::GeluVariant;

#[derive(Clone, Copy)]
pub(super) enum Function {
    Sigmoid,
    Silu,
    Gelu(GeluVariant),
    Erf,
    NormCdf,
}

// The same exact decimal parameters enter the gate and its derivative.
impl<const N: usize> BigDecimal<N> {
    pub(crate) fn gelu_quick() -> Self {
        Self::from_parts(BigInteger::from(1702), 3)
    }
    pub(crate) fn gelu_cubic() -> Self {
        Self::from_parts(BigInteger::from(44715), 6)
    }
}

/// The density at zero is 2/sqrt(pi) for erf and 1/sqrt(2*pi) for Phi.
/// Reciprocal square root reverses the endpoints. B holds the integer radicand.
fn density<const A: usize, const B: usize>(erf: bool, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    let period = if erf {
        BigDecimal::<A>::frac_pi_4
    } else {
        BigDecimal::<A>::tau
    };
    Ok(Bounds {
        lo: reciprocal_square_root::<A, B>(period(&d.up)?, &d.down)?.widen(),
        hi: reciprocal_square_root::<A, B>(period(&d.down)?, &d.up)?.widen(),
    })
}

macro_rules! constants {
    ($n:literal, $a:literal, $($_rest:tt)*) => {
        impl BigDecimal<$n> {
            pub(crate) fn gaussian_coefficient(erf: bool, multiplier: i64) -> Self {
                certified(&Self::default_context(), |precision| {
                    let d = Directed::new(precision)?;
                    density::<$a, { 2 * $a + 1 }>(erf, &d)?.mul(Bounds::int(multiplier), &d)
                })
                .expect("decimal Gaussian coefficient")
            }
        }
    };
}
crate::registered_decimal_widths!(constants);

/// For k >= 3*(p+3), exp(-k) < 10^(-p-3). This bounds both the logistic
/// complement and the Gaussian tail (whose integral factor is < 1 here).
/// Keep the open side for directed rounding and exact half-way input products.
fn near_one<const A: usize>(p: u32) -> Result<Bounds<A>, DecimalError> {
    let gap = Work::from_parts(BigInteger::ONE, i64::from(p + 3));
    Ok(Bounds {
        lo: Work::ONE.exact_sub(gap)?,
        hi: Work::ONE,
    })
}

/// Integral from zero to a, divided by a times the density at a. Integrating
/// the positive expansion of exp(b*(a²-t²)/2) gives the term ratio b*a²/(2n+1).
#[inline(never)]
fn central<const A: usize>(twice_z: Work<A>, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    let mut term = Bounds::int(1);
    let mut sum = term;
    let epsilon = Work::from_parts(BigInteger::ONE, i64::from(d.down.precision()));
    let half_ratio_at = twice_z.exact_mul(Work::TWO)?;
    let mut denominator = 3;
    #[rustc_unroll(never)]
    loop {
        let divisor = integer(denominator);
        term = Bounds {
            lo: term
                .lo
                .mul_with_context(twice_z, &d.down)?
                .div_with_context(divisor, &d.down)?,
            hi: term
                .hi
                .mul_with_context(twice_z, &d.up)?
                .div_with_context(divisor, &d.up)?,
        };
        // Once the ratio falls below 1/2 the rest is less than twice this term.
        if half_ratio_at <= divisor {
            let tail = term.hi.mul_with_context(Work::TWO, &d.up)?;
            if tail <= sum.lo.mul_with_context(epsilon, &d.down)? {
                sum.hi = sum.hi.add_with_context(tail, &d.up)?;
                return Ok(sum);
            }
        }
        sum = sum.add(term, d)?;
        denominator += 2;
    }
}

/// Integral from a to infinity divided by the density at a. For moments
/// I_n = integral_0^inf v^n exp(-b*(a*v+v²/2)) dv, integration by parts gives
/// I_0 = 1/(b*a + b/(b*a + 2b/(b*a + ...))). All tails are positive, so
/// adjacent convergents enclose I_0. This avoids subtracting near-equals.
#[inline(never)]
fn mills<const A: usize>(a: Work<A>, b: i64, d: &Directed) -> Result<Bounds<A>, DecimalError> {
    let t = Bounds::point(a.exact_mul(integer(b))?);
    let (mut p0, mut p) = (Bounds::int(0), Bounds::int(1));
    let (mut q0, mut q) = (Bounds::int(1), t);
    let mut determinant = Work::ONE;
    let epsilon = Work::from_parts(BigInteger::ONE, i64::from(d.down.precision()));
    let mut n = 1;
    #[rustc_unroll(never)]
    loop {
        let k = Bounds::int(b * n);
        (p0, p) = (p, t.mul(p, d)?.add(k.mul(p0, d)?, d)?);
        (q0, q) = (q, t.mul(q, d)?.add(k.mul(q0, d)?, d)?);
        // |p/q - p0/q0| = determinant / (q*q0); divide only at the end.
        determinant = determinant.mul_with_context(k.hi, &d.up)?;
        if determinant
            <= p.lo
                .mul_with_context(q0.lo, &d.down)?
                .mul_with_context(epsilon, &d.down)?
        {
            let last = p.div(q, d)?;
            let previous = p0.div(q0, d)?;
            return Ok(Bounds {
                lo: last.lo.min(previous.lo),
                hi: last.hi.max(previous.hi),
            });
        }
        n += 1;
    }
}

#[inline(never)]
fn gaussian<const A: usize, const B: usize>(
    x: Work<A>,
    erf: bool,
    p: u32,
    d: &Directed,
) -> Result<Bounds<A>, DecimalError> {
    let a = x.abs();
    let b = if erf { 2 } else { 1 };
    // Two raw coefficients and the factor two fit A, even before rounding.
    let twice_z = a.exact_mul(a)?.exact_mul(integer(b))?;
    let z = twice_z.exact_div(Work::TWO)?;
    let negative = x < Work::ZERO;
    let value = if (erf || !negative) && z >= integer(3 * i64::from(p + 3)) {
        near_one(p)?
    } else {
        let pdf = density::<A, B>(erf, d)?.mul(Bounds::point(z.exact_neg()?).exp(d)?, d)?;
        // Limit cancellation in the central series to less than one quarter
        // of the working digits. Certification can request more guard digits.
        if twice_z <= integer(i64::from(d.down.precision())) {
            let mass = pdf.mul(Bounds::point(a), d)?.mul(central(twice_z, d)?, d)?;
            if erf {
                mass
            } else {
                let half = Bounds::point(Work::from_parts(BigInteger::from(5), 1));
                if negative {
                    half.sub(mass, d)?
                } else {
                    half.add(mass, d)?
                }
            }
        } else {
            let tail = pdf.mul(mills(a, b, d)?, d)?;
            if !erf && negative {
                tail
            } else {
                Bounds::int(1).sub(tail, d)?
            }
        }
    };
    if erf && negative { value.neg() } else { Ok(value) }
}

#[inline(never)]
pub(super) fn evaluate<const N: usize, const A: usize, const B: usize>(
    input: BigDecimal<N>,
    function: Function,
    context: &MathContext,
) -> Result<BigDecimal<N>, DecimalError> {
    BigDecimal::<N>::context_mode(context)?;
    if input == BigDecimal::ZERO {
        return Ok(match function {
            Function::Sigmoid | Function::NormCdf => BigDecimal::from_parts(BigInteger::from(5), 1),
            _ => BigDecimal::ZERO,
        });
    }
    let x = input.widen::<A>();
    let p = BigDecimal::<N>::max_precision();
    certified(context, |precision| {
        let d = Directed::new(precision)?;
        let gate = match function {
            Function::NormCdf | Function::Gelu(GeluVariant::Full) => gaussian::<A, B>(x, false, p, &d)?,
            Function::Erf => return gaussian::<A, B>(x, true, p, &d),
            _ => {
                let arg = match function {
                    Function::Gelu(GeluVariant::Quick) => {
                        Bounds::point(x.exact_mul(BigDecimal::<N>::gelu_quick().widen())?)
                    }
                    Function::Gelu(GeluVariant::Tanh) => {
                        // (1+tanh(z))/2 = sigmoid(2z), 2*sqrt(2/pi) = 4*phi(0).
                        let c = density::<A, B>(false, &d)?.mul(Bounds::int(4), &d)?;
                        let cubic = Bounds::point(BigDecimal::<N>::gelu_cubic().widen())
                            .mul(Bounds::point(x.exact_mul(x)?), &d)?;
                        c.mul(Bounds::point(x), &d)?.mul(Bounds::int(1).add(cubic, &d)?, &d)?
                    }
                    _ => Bounds::point(x),
                };
                if arg.lo >= integer(3 * i64::from(p + 3)) {
                    near_one(p)?
                } else {
                    Bounds::int(1).div(Bounds::int(1).add(arg.neg()?.exp(&d)?, &d)?, &d)?
                }
            }
        };
        if matches!(function, Function::Silu | Function::Gelu(_)) {
            gate.mul(Bounds::point(x), &d)
        } else {
            Ok(gate)
        }
    })
}

pub(super) fn elu<const N: usize, const A: usize>(
    input: BigDecimal<N>,
    alpha: BigDecimal<N>,
    context: &MathContext,
) -> Result<BigDecimal<N>, DecimalError> {
    BigDecimal::<N>::context_mode(context)?;
    if input >= BigDecimal::ZERO {
        return input.round(context);
    }
    if alpha == BigDecimal::ZERO {
        return Ok(BigDecimal::ZERO);
    }
    certified(context, |precision| {
        let negative = enclosure(
            input.widen::<A>(),
            super::Function::Expm1,
            precision,
            BigDecimal::<N>::max_precision() + 2,
        )?;
        negative.mul(Bounds::point(alpha.widen()), &Directed::new(precision)?)
    })
}
