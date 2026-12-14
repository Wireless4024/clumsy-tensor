//! Smooth real and fixed-power recipes; preserve the established scalar rules.
use super::{
    AsyncUnaryVjpAlgebra,
    AsyncUnaryVjpRecipe,
    DerivativeExp,
    UnaryVjpAlgebra,
    UnaryVjpRecipe,
};
use crate::ops::{
    Elu,
    Erf,
    UPowf,
    UPowi,
};

macro_rules! recipes {
    ($ty:ty,$module:ident) => {
        #[clumsy_compute_macros::scalar_recipe]
        impl AsyncUnaryVjpRecipe<$ty> for Erf {
            #[inline(always)]
            async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                &self,
                a: &A,
                x: &A::Value,
                _y: &A::Value,
                g: &A::Value,
            ) -> Result<A::Value, A::Error> {
                // Both working formats have already underflowed beyond this bound.
                // Sanitize the inactive quadratic before recording later derivatives.
                let outside = a
                    .less(&a.constant(40.).await?, &a.abs_continuation(x).await?)
                    .await?;
                let factor = a
                    .select(&outside, &a.constant(0.).await?, async || {
                        let safe = a
                            .select(&outside, &a.constant(0.).await?, async || Ok(x.clone()))
                            .await?;
                        let exp = a
                            .derivative_exp(&a.mul(&a.neg(&safe).await?, &safe).await?, DerivativeExp::Libm)
                            .await?;
                        a.mul(&a.constant(core::$module::consts::FRAC_2_SQRT_PI).await?, &exp)
                            .await
                    })
                    .await?;
                a.mul(g, &factor).await
            }
        }
        #[clumsy_compute_macros::scalar_recipe]
        impl AsyncUnaryVjpRecipe<$ty> for Elu<$ty> {
            #[inline(always)]
            async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                &self,
                a: &A,
                x: &A::Value,
                _y: &A::Value,
                g: &A::Value,
            ) -> Result<A::Value, A::Error> {
                let positive = a.greater_equal(x, &a.constant(0.).await?).await?;
                // Keep the identity branch as a seed copy: native multiplication
                // by one can flush a subnormal seed even when selection preserves it.
                a.select(&positive, g, async || {
                    let safe = a
                        .select(&positive, &a.constant(0.).await?, async || Ok(x.clone()))
                        .await?;
                    // Inactive nonfinite coefficients must not poison seed history.
                    let alpha = a
                        .select(&positive, &a.constant(0.).await?, async || {
                            a.constant(self.0).await
                        })
                        .await?;
                    a.mul(
                        g,
                        &a.mul(&alpha, &a.derivative_exp(&safe, DerivativeExp::Libm).await?)
                            .await?,
                    )
                    .await
                })
                .await
            }
        }
        #[clumsy_compute_macros::scalar_recipe]
        impl AsyncUnaryVjpRecipe<$ty> for UPowf<$ty> {
            #[inline(always)]
            async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                &self,
                a: &A,
                x: &A::Value,
                _y: &A::Value,
                g: &A::Value,
            ) -> Result<A::Value, A::Error> {
                let p = self.0;
                if p == 0. {
                    return a.constant_like(0., x).await;
                }
                if p == 1. {
                    return Ok(g.clone());
                }
                if p.is_finite() && p == core::$module::math::trunc(p) {
                    // Original exponent parity survives rounding of p-1. The sign
                    // predicate includes -0; only that predicate is detached.
                    let negative = a.is_sign_negative(x).await?;
                    let base = a
                        .select(&negative, &a.neg(x).await?, async || Ok(x.clone()))
                        .await?;
                    let magnitude = a.powf(&base, p - 1.).await?;
                    let factor = if p % 2. == 0. {
                        a.select(&negative, &a.neg(&magnitude).await?, async || {
                            Ok(magnitude.clone())
                        })
                        .await?
                    } else {
                        magnitude
                    };
                    a.mul(g, &a.mul(&a.constant(p).await?, &factor).await?).await
                } else {
                    let negative = a.less(x, &a.constant(0.).await?).await?;
                    a.select(&negative, &a.constant(<$ty>::NAN).await?, async || {
                        // The domain is decided by p, not the rounded p-1. Keep
                        // selected-away negative lanes out of the power expression.
                        let base = a
                            .select(&negative, &a.constant(1.).await?, async || Ok(x.clone()))
                            .await?;
                        a.mul(
                            g,
                            &a.mul(&a.constant(p).await?, &a.powf(&base, p - 1.).await?)
                                .await?,
                        )
                        .await
                    })
                    .await
                }
            }
        }
        #[clumsy_compute_macros::scalar_recipe]
        impl AsyncUnaryVjpRecipe<$ty> for UPowi {
            #[inline(always)]
            async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                &self,
                a: &A,
                x: &A::Value,
                _y: &A::Value,
                g: &A::Value,
            ) -> Result<A::Value, A::Error> {
                if self.0 == 0 {
                    return a.constant_like(0., x).await;
                }
                if self.0 == 1 {
                    return Ok(g.clone());
                }
                // Decrement the exact integer, never its rounded float coefficient.
                a.mul(
                    g,
                    &a.mul(&a.constant(self.0 as $ty).await?, &a.powi(x, self.0 - 1).await?)
                        .await?,
                )
                .await
            }
        }
    };
}
recipes!(f32, f32);
recipes!(f64, f64);
