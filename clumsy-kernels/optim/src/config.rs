//! Shared optimizer scalar capabilities. Algorithms do not enumerate decimal widths.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
use crate::AdamWCoefficients;
use crate::AdamWConfig;
use clumsy_compute::ArithmeticIdentity;
#[cfg(feature = "bigdecimal")]
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalElementary,
};
use core::{
    fmt::Debug,
    ops::{
        Add,
        Div,
        Mul,
        Sub,
    },
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("{0}")]
pub struct InvalidOptimizer(pub &'static str);
mod sealed {
    pub trait Scalar {}
    impl Scalar for f32 {}
    impl Scalar for f64 {}
    #[cfg(feature = "bigdecimal")]
    impl<const N: usize> Scalar for clumsy_compute::BigDecimal<N> {}
}
/// Working precision for configuration, moments and updates. Registering Tensor
/// arithmetic for another decimal width requires no optimizer algorithm changes.
pub trait OptimizerScalar:
    sealed::Scalar
    + ArithmeticIdentity
    + Debug
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    fn finite(self) -> bool;
    fn try_add(self, rhs: Self) -> Result<Self, InvalidOptimizer>;
    fn try_sub(self, rhs: Self) -> Result<Self, InvalidOptimizer>;
    fn try_mul(self, rhs: Self) -> Result<Self, InvalidOptimizer>;
    fn try_div(self, rhs: Self) -> Result<Self, InvalidOptimizer>;
    fn try_sqrt(self) -> Result<Self, InvalidOptimizer>;
    /// Convert an exact integer clock/dimension into working arithmetic without
    /// narrowing the integer first. Boundary comparisons remain integer-valued.
    fn from_u64(value: u64) -> Result<Self, InvalidOptimizer> {
        let mut result = Self::ZERO;
        for bit in (0..64).rev() {
            result = result.try_add(result)?;
            if value & (1u64 << bit) != 0 {
                result = result.try_add(Self::ONE)?;
            }
        }
        Ok(result)
    }
    fn pi() -> Result<Self, InvalidOptimizer>;
    fn adamw_default() -> AdamWConfig<Self>;
    fn sgd_default() -> SgdConfig<Self>;
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    fn fused_adamw(_config: &AdamWConfig<Self>, _step: u64) -> Option<Result<AdamWCoefficients, InvalidOptimizer>> {
        None
    }
}
macro_rules! binary_float {
    ($ty:ty, $sqrt:path, $pi:path, $fused:expr) => {
        impl OptimizerScalar for $ty {
            fn finite(self) -> bool {
                self.is_finite()
            }
            fn try_add(self, rhs: Self) -> Result<Self, InvalidOptimizer> {
                finite(self + rhs)
            }
            fn try_sub(self, rhs: Self) -> Result<Self, InvalidOptimizer> {
                finite(self - rhs)
            }
            fn try_mul(self, rhs: Self) -> Result<Self, InvalidOptimizer> {
                finite(self * rhs)
            }
            fn try_div(self, rhs: Self) -> Result<Self, InvalidOptimizer> {
                finite(self / rhs)
            }
            fn try_sqrt(self) -> Result<Self, InvalidOptimizer> {
                finite($sqrt(self))
            }
            fn from_u64(value: u64) -> Result<Self, InvalidOptimizer> {
                Ok(value as Self)
            }
            fn pi() -> Result<Self, InvalidOptimizer> {
                Ok($pi)
            }
            fn adamw_default() -> AdamWConfig<Self> {
                AdamWConfig {
                    nesterov: false,
                    learning_rate: 0.001,
                    beta1: 0.9,
                    beta2: 0.999,
                    epsilon: 1e-8,
                    weight_decay: 0.01,
                }
            }
            fn sgd_default() -> SgdConfig<Self> {
                SgdConfig {
                    learning_rate: 0.001,
                    momentum: 0.,
                    weight_decay: 0.,
                }
            }
            #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
            fn fused_adamw(
                config: &AdamWConfig<Self>,
                step: u64,
            ) -> Option<Result<AdamWCoefficients, InvalidOptimizer>> {
                ($fused)(config, step)
            }
        }
    };
}
pub(crate) fn finite<T: OptimizerScalar>(value: T) -> Result<T, InvalidOptimizer> {
    if value.finite() {
        Ok(value)
    } else {
        Err(InvalidOptimizer("optimizer coefficient is not finite"))
    }
}
binary_float!(
    f32,
    libm::sqrtf,
    core::f32::consts::PI,
    |config: &AdamWConfig<f32>, step| Some(config.prepare(step))
);
binary_float!(f64, libm::sqrt, core::f64::consts::PI, |_: &AdamWConfig<f64>, _| None);
#[cfg(feature = "bigdecimal")]
impl<const N: usize> OptimizerScalar for BigDecimal<N>
where
    BigDecimal<N>: DecimalElementary,
{
    fn finite(self) -> bool {
        true
    }
    fn try_add(self, rhs: Self) -> Result<Self, InvalidOptimizer> {
        BigDecimal::try_add(self, rhs).map_err(|_| InvalidOptimizer("decimal optimizer addition failed"))
    }
    fn try_sub(self, rhs: Self) -> Result<Self, InvalidOptimizer> {
        BigDecimal::try_sub(self, rhs).map_err(|_| InvalidOptimizer("decimal optimizer subtraction failed"))
    }
    fn try_mul(self, rhs: Self) -> Result<Self, InvalidOptimizer> {
        BigDecimal::try_mul(self, rhs).map_err(|_| InvalidOptimizer("decimal optimizer multiplication failed"))
    }
    fn try_div(self, rhs: Self) -> Result<Self, InvalidOptimizer> {
        BigDecimal::try_div(self, rhs).map_err(|_| InvalidOptimizer("decimal optimizer division failed"))
    }
    fn try_sqrt(self) -> Result<Self, InvalidOptimizer> {
        self.sqrt_with_context(&Self::default_context())
            .map_err(|_| InvalidOptimizer("decimal optimizer square root failed"))
    }
    fn pi() -> Result<Self, InvalidOptimizer> {
        Self::pi(&Self::default_context()).map_err(|_| InvalidOptimizer("decimal pi generation failed"))
    }
    fn adamw_default() -> AdamWConfig<Self> {
        let d = |coefficient, scale| Self::from_parts(BigInteger::from(coefficient), scale);
        AdamWConfig {
            nesterov: false,
            learning_rate: d(1i32, 3),
            beta1: d(9, 1),
            beta2: d(999, 3),
            epsilon: d(1, 8),
            weight_decay: d(1, 2),
        }
    }
    fn sgd_default() -> SgdConfig<Self> {
        SgdConfig {
            learning_rate: Self::from_parts(BigInteger::ONE, 3),
            momentum: Self::ZERO,
            weight_decay: Self::ZERO,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct SgdConfig<T = f32> {
    pub learning_rate: T,
    pub momentum: T,
    pub weight_decay: T,
}
impl<T: OptimizerScalar> Default for SgdConfig<T> {
    fn default() -> Self {
        T::sgd_default()
    }
}
impl<T: OptimizerScalar> SgdConfig<T> {
    pub fn validate(&self) -> Result<(), InvalidOptimizer> {
        if !self.learning_rate.finite() || self.learning_rate < T::ZERO {
            return Err(InvalidOptimizer("learning rate must be finite and nonnegative"));
        }
        if !self.momentum.finite() || self.momentum < T::ZERO {
            return Err(InvalidOptimizer("momentum must be finite and nonnegative"));
        }
        if !self.weight_decay.finite() || self.weight_decay < T::ZERO {
            return Err(InvalidOptimizer("weight decay must be finite and nonnegative"));
        }
        self.learning_rate.try_mul(self.weight_decay)?;
        Ok(())
    }
}
#[derive(Clone, Copy, Debug)]
pub struct TypedAdamWCoefficients<T> {
    pub beta1: T,
    pub beta2: T,
    pub weight1: T,
    pub weight2: T,
    pub epsilon: T,
    pub decay: T,
    pub step_size: T,
    pub correction2_sqrt: T,
    pub nesterov: bool,
    pub momentum_scale: T,
}
// d(a+b)=d(a)+(1-d(a))*d(b), with d(n)=1-beta^n. Positive additions
// avoid final cancellation and an unrepresentably tiny beta^n at large counts.
// Doubling uses the same join; d*(2-d) can stall one ulp below one.
fn correction<T: OptimizerScalar>(beta: T, mut count: u64) -> Result<T, InvalidOptimizer> {
    let join = |a: T, b: T| a.try_add(T::ONE.try_sub(a)?.try_mul(b)?);
    let mut result = T::ZERO;
    let mut power = T::ONE.try_sub(beta)?;
    while count != 0 {
        if count & 1 != 0 {
            result = join(result, power)?;
        }
        count >>= 1;
        if count != 0 {
            power = join(power, power)?;
        }
    }
    if result <= T::ZERO || result > T::ONE {
        return Err(InvalidOptimizer("AdamW bias correction is outside (0, 1]"));
    }
    Ok(result)
}
impl<T: OptimizerScalar> AdamWConfig<T> {
    /// Composed updates round each operation in T. F32's established fused
    /// implementation continues to use `prepare` instead of this method.
    pub fn prepare_typed(&self, step: u64) -> Result<TypedAdamWCoefficients<T>, InvalidOptimizer> {
        self.validate()?;
        if step == 0 {
            return Err(InvalidOptimizer("AdamW update count must be positive"));
        }
        let correction1 = correction(self.beta1, step)?;
        let weight1 = T::ONE.try_sub(self.beta1)?;
        let momentum_scale = if self.nesterov {
            let next = correction1.try_add(T::ONE.try_sub(correction1)?.try_mul(weight1)?)?;
            self.beta1.try_mul(correction1)?.try_div(next)?
        } else {
            T::ONE
        };
        Ok(TypedAdamWCoefficients {
            beta1: self.beta1,
            beta2: self.beta2,
            weight1,
            weight2: T::ONE.try_sub(self.beta2)?,
            epsilon: self.epsilon,
            decay: T::ONE.try_sub(self.learning_rate.try_mul(self.weight_decay)?)?,
            step_size: self.learning_rate.try_div(correction1)?,
            correction2_sqrt: correction(self.beta2, step)?.try_sqrt()?,
            nesterov: self.nesterov,
            momentum_scale,
        })
    }
}
