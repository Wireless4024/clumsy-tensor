//! Shared scalar and recorded Decimal activation derivatives.
use super::{
    AsyncUnaryVjpAlgebra,
    AsyncUnaryVjpRecipe,
    UnaryVjpAlgebra,
    UnaryVjpRecipe,
};
use crate::{
    BigDecimal,
    BigInteger,
    ops::{
        Elu,
        Erf,
        Gelu,
        GeluVariant,
        NormCdf,
        Sigmoid,
        Silu,
        TanhSlope,
    },
};

// SiLU and all three GELUs are x times a gate. Differentiate the named
// probability using its own recipe, with x times the inner slope as seed.
macro_rules! gated {
    ($ty:ty, $op:ty, |$this:ident| $variant:expr) => {
        recipe!($ty, $op, |$this, a, x, _y, g| {
            type D = $ty;
            let logistic = async |z: &A::Value, x_dz: &A::Value| {
                let sigmoid = Sigmoid::default();
                let gate = a.unary(z, sigmoid).await?;
                let correction = AsyncUnaryVjpRecipe::<D>::evaluate(&sigmoid, a, z, &gate, x_dz).await?;
                Ok::<_, A::Error>((gate, correction))
            };
            let (gate, correction) = match $variant {
                Some(GeluVariant::Full) => {
                    let cdf = a.normcdf(x).await?;
                    let correction = AsyncUnaryVjpRecipe::<D>::evaluate(&NormCdf, a, x, &cdf, x).await?;
                    (cdf, correction)
                }
                None => logistic(x, x).await?,
                Some(GeluVariant::Quick) => {
                    let z = a.mul(x, &a.constant(D::gelu_quick()).await?).await?;
                    logistic(&z, &z).await?
                }
                Some(GeluVariant::Tanh) => {
                    let cx = a
                        .mul(x, &a.constant(D::gaussian_coefficient(false, 4)).await?)
                        .await?;
                    let square = a.mul(x, x).await?;
                    let b = D::gelu_cubic();
                    let three_b = b * D::from(BigInteger::from(3));
                    let one = a.constant(D::ONE).await?;
                    let f = a.mul_add(&a.constant(b).await?, &square, &one).await?;
                    let df = a.mul_add(&a.constant(three_b).await?, &square, &one).await?;
                    logistic(&a.mul(&cx, &f).await?, &a.mul(&cx, &df).await?).await?
                }
            };
            a.mul(g, &a.add(&gate, &correction).await?).await
        });
    };
}

macro_rules! registered {
    ($n:literal, $($_rest:tt)*) => {
        recipe!(BigDecimal<$n>, Sigmoid, |_op, a, x, _y, g| {
            // sech²(x/2)/4 retains the saturated tails. Its derivative uses
            // tanh(x/2), not a difference of nearly equal probabilities at zero.
            let half = a.constant(BigDecimal::from_parts(BigInteger::from(5), 1)).await?;
            let quarter = a
                .constant(BigDecimal::from_parts(BigInteger::from(25), 2))
                .await?;
            let slope = a.unary(&a.mul(x, &half).await?, TanhSlope).await?;
            a.mul(g, &a.mul(&quarter, &slope).await?).await
        });
        recipe!(BigDecimal<$n>, NormCdf, |_op, a, x, _y, g| {
            let half = a
                .constant(BigDecimal::from_parts(BigInteger::from(-5), 1))
                .await?;
            let z = a.mul(&a.mul(&half, x).await?, x).await?;
            let c = a
                .constant(BigDecimal::<$n>::gaussian_coefficient(false, 1))
                .await?;
            a.mul(g, &a.mul(&c, &a.exp(&z).await?).await?).await
        });
        recipe!(BigDecimal<$n>, Erf, |_op, a, x, _y, g| {
            let z = a.neg(&a.mul(x, x).await?).await?;
            let c = a
                .constant(BigDecimal::<$n>::gaussian_coefficient(true, 1))
                .await?;
            a.mul(g, &a.mul(&c, &a.exp(&z).await?).await?).await
        });
        recipe!(BigDecimal<$n>, Elu<BigDecimal<$n>>, |op, a, x, _y, g| {
            let zero = a.constant(BigDecimal::ZERO).await?;
            let positive = a.greater_equal(&a.freeze(x).await?, &zero).await?;
            a.select(&positive, g, async || {
                if op.0 == BigDecimal::ZERO {
                    return Ok(zero.clone());
                }
                // Graph selection evaluates both branches. Never exponentiate
                // a large positive input on an inactive lane.
                let safe = a.select(&positive, &zero, async || Ok(x.clone())).await?;
                let alpha = a
                    .select(&positive, &zero, async || a.constant(op.0).await)
                    .await?;
                a.mul(g, &a.mul(&alpha, &a.exp(&safe).await?).await?).await
            })
            .await
        });
        gated!(BigDecimal<$n>, Silu, |_op| None);
        gated!(BigDecimal<$n>, Gelu, |op| Some(op.variant));
    };
}
crate::registered_decimal_widths!(registered);
