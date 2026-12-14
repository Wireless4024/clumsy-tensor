//! Configuration-aware analytic VJPs, shared with the direct scalar kernels.
//! Native sigmoid/SiLU follow the reference products; Accurate keeps derivative
//! tails unless `clumsy.math.algebraic_on_accurate` permits reassociation.
use super::{
    AsyncUnaryVjpAlgebra,
    AsyncUnaryVjpRecipe,
    DerivativeExp,
    UnaryVjpAlgebra,
    UnaryVjpRecipe,
};
use crate::math::constants;
use crate::ops::{
    Gelu,
    GeluVariant,
    NormCdf,
    Sigmoid,
    SigmoidVariant,
    Silu,
    SiluVariant,
    Tanh,
    TanhVariant,
};

macro_rules! recipes {
    ($ty:ty,$module:ident,$async_module:ident) => {
        #[clumsy_compute_macros::scalar_recipe]
        mod $async_module {
            use super::*;
            // Reuse full FMA for ordered add/multiply in both scalar and graph
            // interpreters. The negative-zero addend preserves a product's zero sign.
            struct Arithmetic<'a, A>(&'a A, bool);
            impl<A> core::ops::Deref for Arithmetic<'_, A> {
                type Target = A;
                fn deref(&self) -> &A {
                    self.0
                }
            }
            impl<'a, A: AsyncUnaryVjpAlgebra<$ty>> Arithmetic<'a, A> {
                #[inline(always)]
                fn new(a: &'a A, accurate: bool) -> Self {
                    Self(a, accurate && !crate::math::ALGEBRAIC_ON_ACCURATE)
                }
                #[inline(always)]
                async fn add(&self, lhs: &A::Value, rhs: &A::Value) -> Result<A::Value, A::Error> {
                    if self.1 {
                        self.0.mul_add(lhs, &self.0.constant(1.).await?, rhs).await
                    } else {
                        self.0.add(lhs, rhs).await
                    }
                }
                #[inline(always)]
                async fn mul(&self, lhs: &A::Value, rhs: &A::Value) -> Result<A::Value, A::Error> {
                    if self.1 {
                        self.0.mul_add(lhs, rhs, &self.0.constant(-0.).await?).await
                    } else {
                        self.0.mul(lhs, rhs).await
                    }
                }
                #[inline(always)]
                async fn div(&self, lhs: &A::Value, rhs: &A::Value) -> Result<A::Value, A::Error> {
                    if self.1 {
                        self.0.div_full(lhs, rhs).await
                    } else {
                        self.0.div(lhs, rhs).await
                    }
                }
            }
            #[inline(always)]
            fn exponential(accurate: bool) -> DerivativeExp {
                if !accurate {
                    DerivativeExp::NativeNegative
                } else {
                    DerivativeExp::Accurate
                }
            }
            // Graph interpreters evaluate both branches. Sanitize the inactive input
            // before polynomial products; a final selection cannot undo 0*infinity
            // in a later derivative. Scalar interpreters keep short-circuiting.
            #[inline(always)]
            async fn guarded<A: AsyncUnaryVjpAlgebra<$ty>, F: AsyncFnOnce(&A::Value) -> Result<A::Value, A::Error>>(
                a: &Arithmetic<'_, A>,
                x: &A::Value,
                condition: &A::Predicate,
                limit: &A::Value,
                core: F,
            ) -> Result<A::Value, A::Error> {
                a.select(condition, limit, async || {
                    let safe = a
                        .select(condition, &a.constant(0.).await?, async || Ok(x.clone()))
                        .await?;
                    core(&safe).await
                })
                .await
            }
            #[inline(always)]
            async fn limit<A: AsyncUnaryVjpAlgebra<$ty>>(
                a: &Arithmetic<'_, A>,
                x: &A::Value,
            ) -> Result<A::Value, A::Error> {
                a.select(
                    &a.less(&a.constant(0.).await?, x).await?,
                    &a.constant(1.).await?,
                    async || a.constant(-0.).await,
                )
                .await
            }
            #[inline(always)]
            async fn sigmoid<A: AsyncUnaryVjpAlgebra<$ty>>(
                a: &Arithmetic<'_, A>,
                h: &A::Value,
            ) -> Result<A::Value, A::Error> {
                let t = a
                    .div(h, &a.add(&a.constant(1.).await?, &a.mul(h, h).await?).await?)
                    .await?;
                a.mul(&t, &t).await
            }
            #[inline(always)]
            async fn gate<A: AsyncUnaryVjpAlgebra<$ty>>(
                a: &Arithmetic<'_, A>,
                x: &A::Value,
                k: &A::Value,
                h: &A::Value,
            ) -> Result<A::Value, A::Error> {
                let e = a.mul(h, h).await?;
                let one_e = a.add(&a.constant(1.).await?, &e).await?;
                let r = a.div(&a.constant(1.).await?, &one_e).await?;
                let xhk = a.mul(&a.mul(x, h).await?, k).await?;
                let positive = a
                    .add(&r, &a.mul(&a.mul(&a.mul(&xhk, h).await?, &r).await?, &r).await?)
                    .await?;
                a.select(
                    &a.greater_equal(x, &a.constant(0.).await?).await?,
                    &positive,
                    async || {
                        a.mul(
                            &a.mul(
                                &a.mul(&a.add(&a.mul(&one_e, h).await?, &xhk).await?, h).await?,
                                &r,
                            )
                            .await?,
                            &r,
                        )
                        .await
                    },
                )
                .await
            }
            #[inline(always)]
            async fn gelu_tanh<A: AsyncUnaryVjpAlgebra<$ty>>(
                a: &Arithmetic<'_, A>,
                x: &A::Value,
            ) -> Result<A::Value, A::Error> {
                let c = a.constant(constants::GELU_NATIVE_F64 as $ty).await?;
                let b = a.constant(constants::GELU_CUBIC_F64 as $ty).await?;
                let xx = a.mul(x, x).await?;
                let z = a.mul(&c, &a.mul_add(&b, &a.mul(&xx, x).await?, x).await?).await?;
                let k = a
                    .mul(
                        &c,
                        &a.mul_add(
                            &a.constant(3. * (constants::GELU_CUBIC_F64 as $ty)).await?,
                            &xx,
                            &a.constant(1.).await?,
                        )
                        .await?,
                    )
                    .await?;
                let h = a
                    .derivative_exp(
                        &a.mul(&a.constant(-0.5).await?, &a.abs_continuation(&z).await?)
                            .await?,
                        DerivativeExp::NativeNegative,
                    )
                    .await?;
                gate(a, x, &k, &h).await
            }
            impl AsyncUnaryVjpRecipe<$ty> for Sigmoid {
                #[inline(always)]
                async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                    &self,
                    a: &A,
                    x: &A::Value,
                    y: &A::Value,
                    g: &A::Value,
                ) -> Result<A::Value, A::Error> {
                    let a = &Arithmetic::new(a, self.variant == SigmoidVariant::Accurate);
                    if self.variant == SigmoidVariant::Native {
                        let complement = a.add(&a.constant(1.).await?, &a.neg(y).await?).await?;
                        return a.mul(&a.mul(g, &complement).await?, y).await;
                    }
                    let z = a
                        .mul(&a.constant(-0.5).await?, &a.abs_continuation(x).await?)
                        .await?;
                    let h = a
                        .derivative_exp(&z, exponential(self.variant == SigmoidVariant::Accurate))
                        .await?;
                    a.mul(g, &sigmoid(a, &h).await?).await
                }
            }
            impl AsyncUnaryVjpRecipe<$ty> for Silu {
                #[inline(always)]
                async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                    &self,
                    a: &A,
                    x: &A::Value,
                    _y: &A::Value,
                    g: &A::Value,
                ) -> Result<A::Value, A::Error> {
                    let a = &Arithmetic::new(a, self.variant == SiluVariant::Accurate);
                    if self.variant == SiluVariant::Native {
                        let one = a.constant(1.).await?;
                        let exp = a.derivative_exp(&a.neg(x).await?, DerivativeExp::Native).await?;
                        let sigmoid = a.div_full(&one, &a.add(&one, &exp).await?).await?;
                        let complement = a.add(&one, &a.neg(&sigmoid).await?).await?;
                        let factor = a.add(&one, &a.mul(x, &complement).await?).await?;
                        return a.mul(&a.mul(g, &sigmoid).await?, &factor).await;
                    }
                    let core = async |x: &A::Value| {
                        let z = a
                            .mul(&a.constant(-0.5).await?, &a.abs_continuation(x).await?)
                            .await?;
                        let h = a
                            .derivative_exp(&z, exponential(self.variant == SiluVariant::Accurate))
                            .await?;
                        gate(a, x, &a.constant(1.).await?, &h).await
                    };
                    let condition = a
                        .greater_equal(&a.abs_continuation(x).await?, &a.constant(<$ty>::INFINITY).await?)
                        .await?;
                    let factor = guarded(a, x, &condition, &limit(a, x).await?, core).await?;
                    a.mul(g, &factor).await
                }
            }
            impl AsyncUnaryVjpRecipe<$ty> for Tanh {
                #[inline(always)]
                async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                    &self,
                    a: &A,
                    x: &A::Value,
                    _y: &A::Value,
                    g: &A::Value,
                ) -> Result<A::Value, A::Error> {
                    let a = &Arithmetic::new(a, self.variant == TanhVariant::Accurate);
                    let h = a
                        .derivative_exp(
                            &a.neg(&a.abs_continuation(x).await?).await?,
                            exponential(self.variant == TanhVariant::Accurate),
                        )
                        .await?;
                    let t = a
                        .div(
                            &a.mul(&a.constant(2.).await?, &h).await?,
                            &a.add(&a.constant(1.).await?, &a.mul(&h, &h).await?).await?,
                        )
                        .await?;
                    a.mul(g, &a.mul(&t, &t).await?).await
                }
            }
            impl AsyncUnaryVjpRecipe<$ty> for Gelu {
                #[inline(always)]
                async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                    &self,
                    a: &A,
                    x: &A::Value,
                    _y: &A::Value,
                    g: &A::Value,
                ) -> Result<A::Value, A::Error> {
                    let a = &Arithmetic::new(a, self.variant == GeluVariant::Full);
                    let factor = match self.variant {
                        GeluVariant::Full => {
                            let condition = a
                                .less(&a.constant(40.).await?, &a.abs_continuation(x).await?)
                                .await?;
                            guarded(a, x, &condition, &limit(a, x).await?, async |x| {
                                let cdf = a.normcdf(x).await?;
                                let h = a
                                    .derivative_exp(
                                        &a.mul(&a.mul(&a.constant(-0.25).await?, x).await?, x).await?,
                                        DerivativeExp::Accurate,
                                    )
                                    .await?;
                                a.add(
                                    &cdf,
                                    &a.mul(
                                        &a.mul(
                                            &a.mul(x, &a.constant(constants::INV_SQRT_2_PI_F64 as $ty).await?)
                                                .await?,
                                            &h,
                                        )
                                        .await?,
                                        &h,
                                    )
                                    .await?,
                                )
                                .await
                            })
                            .await?
                        }
                        GeluVariant::Quick => {
                            let condition = a
                                .greater_equal(&a.abs_continuation(x).await?, &a.constant(<$ty>::INFINITY).await?)
                                .await?;
                            guarded(a, x, &condition, &limit(a, x).await?, async |x| {
                                let z = a
                                    .mul(
                                        &a.constant(-(0.5 * (constants::QUICK_GELU_F64 as $ty))).await?,
                                        &a.abs_continuation(x).await?,
                                    )
                                    .await?;
                                let h = a.derivative_exp(&z, DerivativeExp::NativeNegative).await?;
                                gate(a, x, &a.constant(constants::QUICK_GELU_F64 as $ty).await?, &h).await
                            })
                            .await?
                        }
                        GeluVariant::Tanh => {
                            let condition = a
                                .less(&a.constant(32.).await?, &a.abs_continuation(x).await?)
                                .await?;
                            guarded(a, x, &condition, &limit(a, x).await?, async |x| {
                                gelu_tanh(a, x).await
                            })
                            .await?
                        }
                    };
                    a.mul(g, &factor).await
                }
            }
            impl AsyncUnaryVjpRecipe<$ty> for NormCdf {
                #[inline(always)]
                async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                    &self,
                    a: &A,
                    x: &A::Value,
                    _y: &A::Value,
                    g: &A::Value,
                ) -> Result<A::Value, A::Error> {
                    let a = &Arithmetic::new(a, false);
                    // The established Libm density is already zero beyond this
                    // bound in either dtype. Keep its inactive quadratic finite.
                    let condition = a
                        .less(&a.constant(40.).await?, &a.abs_continuation(x).await?)
                        .await?;
                    let factor = guarded(a, x, &condition, &a.constant(0.).await?, async |x| {
                        let exp = a
                            .derivative_exp(
                                &a.mul(&a.mul(&a.constant(-0.5).await?, x).await?, x).await?,
                                DerivativeExp::Libm,
                            )
                            .await?;
                        a.mul(
                            &a.constant(
                                0.5 * core::$module::consts::FRAC_2_SQRT_PI * core::$module::consts::FRAC_1_SQRT_2,
                            )
                            .await?,
                            &exp,
                        )
                        .await
                    })
                    .await?;
                    a.mul(g, &factor).await
                }
            }
        }
    };
}
recipes!(f32, f32, async_f32);
recipes!(f64, f64, async_f64);
