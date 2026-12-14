//! Real special functions. Decimal derivative order is a uniform kernel parameter.
use super::{
    UnaryBackward,
    UnaryOp,
    backward::recipe::{
        AsyncUnaryVjpAlgebra,
        AsyncUnaryVjpRecipe,
        UnaryVjpAlgebra,
        UnaryVjpRecipe,
    },
};

/// Positive-real Gamma. Registered decimals use their correctly rounded context;
/// CPU F32/F64 use the portable libm leaf and return NaN outside x>0.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gamma;
super::configuration::unit_op!(Gamma, "clumsy.math.gamma", ["input"]);
/// Ordinary coefficient d^order log(Gamma(x))/order!, x>0.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LogGammaCoefficient(pub u32);
/// Order-th derivative of digamma(x), x>0. Order zero is digamma.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Polygamma(pub u32);
/// Ordinary coefficient zeta^(order)(x)/order!, x>=0. With deflated=true,
/// evaluate zeta(x)-1/(x-1) directly, including its regular value at x=1.
/// The fixed scalar workspace supports orders through 128.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ZetaCoefficient {
    pub order: u32,
    pub deflated: bool,
}

macro_rules! configured {
    ($ty:ty,$key:literal) => {
        impl super::Operation for $ty {
            const KEY: &'static str = $key;
            const INPUTS: &'static [&'static str] = &["input"];
        }
        #[cfg(feature = "serde")]
        impl super::OperationConfig for $ty {
            type Config = Self;
            type Error = core::convert::Infallible;
            fn config(&self) -> Self {
                *self
            }
            fn from_config(config: Self) -> Result<Self, Self::Error> {
                Ok(config)
            }
        }
    };
}
configured!(LogGammaCoefficient, "clumsy.math.log_gamma_coefficient");
configured!(Polygamma, "clumsy.math.polygamma");
configured!(ZetaCoefficient, "clumsy.math.zeta_coefficient");

macro_rules! registered {
    ($n:literal, $($_rest:tt)*) => {
        impl UnaryOp<crate::BigDecimal<$n>> for Gamma {
            type Output = crate::BigDecimal<$n>;
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.gamma_with_context(&Self::Output::default_context())
                    .expect("decimal gamma failed")
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for LogGammaCoefficient {
            type Output = crate::BigDecimal<$n>;
            fn validate_config(&self) -> Result<(), &'static str> {
                if self.0 <= 128 {
                    Ok(())
                } else {
                    Err("log-gamma coefficient order exceeds 128")
                }
            }
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.log_gamma_coefficient_with_context(self.0, &Self::Output::default_context())
                    .expect("decimal log-gamma coefficient failed")
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for Polygamma {
            type Output = crate::BigDecimal<$n>;
            fn validate_config(&self) -> Result<(), &'static str> {
                if self.0 < 128 {
                    Ok(())
                } else {
                    Err("polygamma order exceeds 127")
                }
            }
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.polygamma_with_context(self.0, &Self::Output::default_context())
                    .expect("decimal polygamma failed")
            }
        }
        impl UnaryOp<crate::BigDecimal<$n>> for ZetaCoefficient {
            type Output = crate::BigDecimal<$n>;
            fn validate_config(&self) -> Result<(), &'static str> {
                if self.order <= 128 {
                    Ok(())
                } else {
                    Err("zeta coefficient order exceeds 128")
                }
            }
            #[inline(always)]
            fn scalar(&self, x: Self::Output) -> Self::Output {
                x.zeta_coefficient_with_context(self.order, self.deflated, &Self::Output::default_context())
                    .expect("decimal zeta coefficient failed")
            }
        }
        impl UnaryBackward<crate::BigDecimal<$n>> for Gamma {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                (g * y) * Polygamma(0).scalar(x)
            }
        }
        impl UnaryBackward<crate::BigDecimal<$n>> for LogGammaCoefficient {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            fn validate_backward(&self) -> Result<(), &'static str> {
                if self.0 < 128 {
                    Ok(())
                } else {
                    Err("log-gamma derivative order exceeds 128")
                }
            }
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, _y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                let order = self.0.checked_add(1).expect("decimal coefficient order overflow");
                (g * LogGammaCoefficient(order).scalar(x)) * crate::BigDecimal::from(crate::BigInteger::from(order))
            }
        }
        impl UnaryBackward<crate::BigDecimal<$n>> for Polygamma {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            fn validate_backward(&self) -> Result<(), &'static str> {
                if self.0 < 127 {
                    Ok(())
                } else {
                    Err("polygamma derivative order exceeds 127")
                }
            }
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, _y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                g * Polygamma(self.0.checked_add(1).expect("decimal polygamma order overflow")).scalar(x)
            }
        }
        impl UnaryBackward<crate::BigDecimal<$n>> for ZetaCoefficient {
            type InputGrad = crate::BigDecimal<$n>;
            type OutputGrad = Self::InputGrad;
            fn validate_backward(&self) -> Result<(), &'static str> {
                if self.order < 128 {
                    Ok(())
                } else {
                    Err("zeta derivative order exceeds 128")
                }
            }
            #[inline(always)]
            fn backward(&self, x: Self::InputGrad, _y: Self::InputGrad, g: Self::InputGrad) -> Self::InputGrad {
                let order = self
                    .order
                    .checked_add(1)
                    .expect("decimal coefficient order overflow");
                (g * ZetaCoefficient {
                    order,
                    deflated: self.deflated,
                }
                .scalar(x))
                    * crate::BigDecimal::from(crate::BigInteger::from(order))
            }
        }
        #[clumsy_compute_macros::scalar_recipe]
        impl AsyncUnaryVjpRecipe<crate::BigDecimal<$n>> for Gamma {
            #[inline(always)]
            async fn evaluate<A: AsyncUnaryVjpAlgebra<crate::BigDecimal<$n>>>(
                &self,
                a: &A,
                x: &A::Value,
                y: &A::Value,
                g: &A::Value,
            ) -> Result<A::Value, A::Error> {
                a.mul(&a.mul(g, y).await?, &a.unary(x, Polygamma(0)).await?).await
            }
        }
        #[clumsy_compute_macros::scalar_recipe]
        impl AsyncUnaryVjpRecipe<crate::BigDecimal<$n>> for LogGammaCoefficient {
            #[inline(always)]
            async fn evaluate<A: AsyncUnaryVjpAlgebra<crate::BigDecimal<$n>>>(
                &self,
                a: &A,
                x: &A::Value,
                _y: &A::Value,
                g: &A::Value,
            ) -> Result<A::Value, A::Error> {
                let order = self.0.checked_add(1).expect("decimal coefficient order overflow");
                let derivative = a.unary(x, LogGammaCoefficient(order)).await?;
                a.mul(
                    &a.mul(g, &derivative).await?,
                    &a.constant(crate::BigDecimal::from(crate::BigInteger::from(order)))
                        .await?,
                )
                .await
            }
        }
        #[clumsy_compute_macros::scalar_recipe]
        impl AsyncUnaryVjpRecipe<crate::BigDecimal<$n>> for Polygamma {
            #[inline(always)]
            async fn evaluate<A: AsyncUnaryVjpAlgebra<crate::BigDecimal<$n>>>(
                &self,
                a: &A,
                x: &A::Value,
                _y: &A::Value,
                g: &A::Value,
            ) -> Result<A::Value, A::Error> {
                a.mul(
                    g,
                    &a.unary(
                        x,
                        Polygamma(self.0.checked_add(1).expect("decimal polygamma order overflow")),
                    )
                    .await?,
                )
                .await
            }
        }
        #[clumsy_compute_macros::scalar_recipe]
        impl AsyncUnaryVjpRecipe<crate::BigDecimal<$n>> for ZetaCoefficient {
            #[inline(always)]
            async fn evaluate<A: AsyncUnaryVjpAlgebra<crate::BigDecimal<$n>>>(
                &self,
                a: &A,
                x: &A::Value,
                _y: &A::Value,
                g: &A::Value,
            ) -> Result<A::Value, A::Error> {
                let order = self
                    .order
                    .checked_add(1)
                    .expect("decimal coefficient order overflow");
                let derivative = a
                    .unary(
                        x,
                        ZetaCoefficient {
                            order,
                            deflated: self.deflated,
                        },
                    )
                    .await?;
                a.mul(
                    &a.mul(g, &derivative).await?,
                    &a.constant(crate::BigDecimal::from(crate::BigInteger::from(order)))
                        .await?,
                )
                .await
            }
        }
    };
}
crate::registered_decimal_widths!(registered);

// CPU-only float registration does not enlarge native unary export catalogues.
#[cfg(clumsy_wide_packets)]
mod floating {
    use super::*;
    use crate::math::MAX_FLOAT_GAMMA_ORDER;
    macro_rules! real {
        ($ty:ty,$gamma:ident,$coefficient:ident,$polygamma:ident) => {
            impl UnaryOp<$ty> for Gamma {
                type Output = $ty;
                #[inline]
                fn scalar(&self, x: $ty) -> $ty {
                    crate::math::$gamma(x)
                }
            }
            impl UnaryOp<$ty> for LogGammaCoefficient {
                type Output = $ty;
                fn validate_config(&self) -> Result<(), &'static str> {
                    if self.0 <= MAX_FLOAT_GAMMA_ORDER {
                        Ok(())
                    } else {
                        Err("floating log-gamma coefficient order exceeds 16")
                    }
                }
                #[inline]
                fn scalar(&self, x: $ty) -> $ty {
                    crate::math::$coefficient(x, self.0)
                }
            }
            impl UnaryOp<$ty> for Polygamma {
                type Output = $ty;
                fn validate_config(&self) -> Result<(), &'static str> {
                    if self.0 < MAX_FLOAT_GAMMA_ORDER {
                        Ok(())
                    } else {
                        Err("floating polygamma order exceeds 15")
                    }
                }
                #[inline]
                fn scalar(&self, x: $ty) -> $ty {
                    crate::math::$polygamma(x, self.0)
                }
            }
            impl UnaryBackward<$ty> for Gamma {
                type InputGrad = $ty;
                type OutputGrad = $ty;
                #[inline]
                fn backward(&self, x: $ty, y: $ty, g: $ty) -> $ty {
                    crate::ops::backward::recipe::scalar(self, x, y, g)
                }
            }
            impl UnaryBackward<$ty> for LogGammaCoefficient {
                type InputGrad = $ty;
                type OutputGrad = $ty;
                fn validate_backward(&self) -> Result<(), &'static str> {
                    if self.0 < MAX_FLOAT_GAMMA_ORDER {
                        Ok(())
                    } else {
                        Err("floating log-gamma derivative order exceeds 16")
                    }
                }
                #[inline]
                fn backward(&self, x: $ty, y: $ty, g: $ty) -> $ty {
                    crate::ops::backward::recipe::scalar(self, x, y, g)
                }
            }
            impl UnaryBackward<$ty> for Polygamma {
                type InputGrad = $ty;
                type OutputGrad = $ty;
                fn validate_backward(&self) -> Result<(), &'static str> {
                    if self.0 < MAX_FLOAT_GAMMA_ORDER - 1 {
                        Ok(())
                    } else {
                        Err("floating polygamma derivative order exceeds 15")
                    }
                }
                #[inline]
                fn backward(&self, x: $ty, y: $ty, g: $ty) -> $ty {
                    crate::ops::backward::recipe::scalar(self, x, y, g)
                }
            }
            #[clumsy_compute_macros::scalar_recipe]
            impl AsyncUnaryVjpRecipe<$ty> for Gamma {
                #[inline]
                async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                    &self,
                    a: &A,
                    x: &A::Value,
                    y: &A::Value,
                    g: &A::Value,
                ) -> Result<A::Value, A::Error> {
                    a.mul(&a.mul(g, y).await?, &a.unary(x, Polygamma(0)).await?).await
                }
            }
            #[clumsy_compute_macros::scalar_recipe]
            impl AsyncUnaryVjpRecipe<$ty> for LogGammaCoefficient {
                #[inline]
                async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                    &self,
                    a: &A,
                    x: &A::Value,
                    _y: &A::Value,
                    g: &A::Value,
                ) -> Result<A::Value, A::Error> {
                    let order = self
                        .0
                        .checked_add(1)
                        .expect("floating coefficient order overflow");
                    let derivative = a.unary(x, LogGammaCoefficient(order)).await?;
                    a.mul(&a.mul(g, &derivative).await?, &a.constant(order as $ty).await?)
                        .await
                }
            }
            #[clumsy_compute_macros::scalar_recipe]
            impl AsyncUnaryVjpRecipe<$ty> for Polygamma {
                #[inline]
                async fn evaluate<A: AsyncUnaryVjpAlgebra<$ty>>(
                    &self,
                    a: &A,
                    x: &A::Value,
                    _y: &A::Value,
                    g: &A::Value,
                ) -> Result<A::Value, A::Error> {
                    a.mul(
                        g,
                        &a.unary(
                            x,
                            Polygamma(self.0.checked_add(1).expect("floating polygamma order overflow")),
                        )
                        .await?,
                    )
                    .await
                }
            }
        };
    }
    real!(f32, gamma_f32, log_gamma_coefficient_f32, polygamma_f32);
    real!(f64, gamma_f64, log_gamma_coefficient_f64, polygamma_f64);
}
