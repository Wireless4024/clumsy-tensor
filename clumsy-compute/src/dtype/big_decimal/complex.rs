//! The elementary guard widths (9/33 limbs) hold every product of two
//! stored coefficients, including raw signed minima. I64 scales let large
//! or tiny products cancel before any check against the stored scale range.
use super::{
    BigDecimal,
    DecimalError,
    MathContext,
    RoundingMode,
    elementary::{
        Work,
        square_root,
    },
};
use crate::Complex;
use core::ops::{
    Div,
    Mul,
};

fn widen<const N: usize, const A: usize>(z: Complex<BigDecimal<N>>) -> (Work<A>, Work<A>) {
    (z.re.widen(), z.im.widen())
}

// The products are exact. Round their sum directly at component precision,
// so even a distant term can break a half-even tie.
fn sum<const N: usize, const A: usize>(lhs: Work<A>, rhs: Work<A>) -> BigDecimal<N> {
    let context = BigDecimal::<N>::default_context();
    lhs.add_with_context(rhs, &context)
        .and_then(|x| x.narrow_then_round(&context))
        .expect("decimal sum of products failed")
}

fn magnitude<const N: usize, const A: usize>(x: Work<A>, y: Work<A>) -> Result<BigDecimal<N>, DecimalError> {
    let (xx, yy) = (x * x, y * y);
    let (norm, tail) = match xx.exact_add(yy) {
        Ok(norm) => (norm, false),
        // Only a scale gap can make this sum too wide. Retain at least
        // 2*p+2 digits; anything below them is sticky for the square root.
        Err(DecimalError::CoefficientOverflow) => {
            let truncate = MathContext::new(Work::<A>::max_precision(), RoundingMode::TowardZero)?;
            (xx.add_with_context(yy, &truncate)?, true)
        }
        Err(error) => return Err(error),
    };
    square_root(norm, tail, &BigDecimal::<N>::default_context())
}

macro_rules! component {
    ($n:literal, $a:literal, $($_rest:tt)*) => {
        impl Mul for Complex<BigDecimal<$n>> {
            fn mul(self, rhs: Self) -> Self {
                let (a, b) = widen::<$n, $a>(self);
                let (c, d) = widen::<$n, $a>(rhs);
                Self::new(sum(a * c, -(b * d)), sum(a * d, b * c))
            }
        }

        impl Div for Complex<BigDecimal<$n>> {
            type Output = Self;
            fn div(self, rhs: Self) -> Self {
                let (a, b) = widen::<$n, $a>(self);
                let (c, d) = widen::<$n, $a>(rhs);
                // Form both dot products and the norm in guard precision.
                // Divide before narrowing, including when |rhs|² cannot be stored.
                let norm = c * c + d * d;
                let context = BigDecimal::<$n>::default_context();
                let quotient = |num: Work<$a>| {
                    num.div_with_context(norm, &context)
                        .and_then(|q| q.narrow_then_round(&context))
                        .expect("decimal complex division failed")
                };
                Self::new(quotient(a * c + b * d), quotient(b * c - a * d))
            }
        }

        impl Complex<BigDecimal<$n>> {
            /// Magnitude without rounding or narrowing the sum of squares first.
            pub fn abs(self) -> BigDecimal<$n> {
                let (x, y) = widen::<$n, $a>(self);
                magnitude(x, y).expect("decimal complex magnitude failed")
            }

            /// Sum of squares rounded once at component precision.
            pub fn abs_squared(self) -> BigDecimal<$n> {
                let (x, y) = widen::<$n, $a>(self);
                sum(x * x, y * y)
            }
        }
    };
}
crate::registered_decimal_widths!(component);
