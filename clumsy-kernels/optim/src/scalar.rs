//! Shared F32 AdamW recurrence for CPU, CUDA and HIP.
//! Prepare bias correction once; scale gradients before squaring to avoid
//! intermediate overflow when the weighted second moment is representable.
use crate::config::OptimizerScalar;
use clumsy_compute::{
    Division,
    FusedMulAdd,
    ops::{
        Policy,
        Sqrt,
        UnaryOp,
    },
};

/// AdamW coefficients with optional fixed-momentum NAdamW direction.
///
/// For a parameter's present-gradient update `t >= 1`:
///
/// ```text
/// m_t = beta1*m_(t-1) + (1-beta1)*g_t
/// v_t = beta2*v_(t-1) + (1-beta2)*g_t^2
/// AdamW direction = m_t/(1-beta1^t)
/// NAdamW direction = beta1*m_t/(1-beta1^(t+1)) + (1-beta1)*g_t/(1-beta1^t)
/// theta_t = (1-lr*wd)*theta_(t-1) - lr*direction/(sqrt(v_t/(1-beta2^t))+epsilon)
/// ```
///
/// The stored first moment remains `m_t`. This is the constant-momentum
/// specialization of [Dozat's method](https://openreview.net/pdf?id=OM0jvwB8jIp57ZJjtNEZ),
/// with [decoupled decay](https://arxiv.org/abs/1711.05101), not a time-varying
/// momentum implementation. The scalar update below owns operation ordering;
/// composed typed updates round each operation in their working precision.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct AdamWConfig<T = f32> {
    /// Fixed-momentum specialization of Dozat's Nadam, with decoupled decay.
    pub nesterov: bool,
    pub learning_rate: T,
    pub beta1: T,
    pub beta2: T,
    pub epsilon: T,
    pub weight_decay: T,
}
impl<T: OptimizerScalar> Default for AdamWConfig<T> {
    fn default() -> Self {
        T::adamw_default()
    }
}
pub use crate::config::InvalidOptimizer as InvalidAdamW;
impl<T: OptimizerScalar> AdamWConfig<T> {
    pub fn validate(&self) -> Result<(), InvalidAdamW> {
        if !self.learning_rate.finite() || self.learning_rate < T::ZERO {
            return Err(InvalidAdamW("learning rate must be finite and nonnegative"));
        }
        if !self.beta1.finite() || !(T::ZERO..T::ONE).contains(&self.beta1) {
            return Err(InvalidAdamW("beta1 must be finite and in [0, 1)"));
        }
        if !self.beta2.finite() || !(T::ZERO..T::ONE).contains(&self.beta2) {
            return Err(InvalidAdamW("beta2 must be finite and in [0, 1)"));
        }
        if !self.epsilon.finite() || self.epsilon <= T::ZERO {
            return Err(InvalidAdamW("epsilon must be finite and positive"));
        }
        if !self.weight_decay.finite()
            || self.weight_decay < T::ZERO
            || self.learning_rate.try_mul(self.weight_decay).is_err()
        {
            return Err(InvalidAdamW(
                "weight decay and learning-rate product must be finite and nonnegative",
            ));
        }
        Ok(())
    }
}
impl AdamWConfig<f32> {
    /// Prepare once per present-gradient update. The exact counter remains u64;
    /// no narrowing to i32 is used. For all representable F32 betas, exponents
    /// large enough to lose integer precision here already yield correction 1.
    /// Fails, as [`Self::prepare_typed`] does, when the bias-corrected step
    /// size leaves F32; the other coefficients stay in range for every
    /// configuration that validates. The two form the bias correction
    /// differently, an F64 power here and F32 joins there, so a learning rate
    /// close to that limit can pass one and fail the other.
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    pub fn prepare(&self, step: u64) -> Result<AdamWCoefficients, InvalidAdamW> {
        self.validate()?;
        if step == 0 {
            return Err(InvalidAdamW("AdamW update count must be positive"));
        }
        let correction1 = 1. - libm::pow(self.beta1 as f64, step as f64);
        let correction2_sqrt = libm::sqrt(1. - libm::pow(self.beta2 as f64, step as f64));
        // Compute 1-beta1^(t+1) from the current correction without overflowing
        // the exact u64 update count at t = u64::MAX.
        let next_correction1 = correction1 + (1. - correction1) * (1. - self.beta1 as f64);
        Ok(AdamWCoefficients {
            beta1: self.beta1,
            beta2: self.beta2,
            epsilon: self.epsilon,
            decay: (1. - self.learning_rate as f64 * self.weight_decay as f64) as f32,
            step_size: crate::config::finite((self.learning_rate as f64 / correction1) as f32)?,
            correction2_recip_sqrt: (1. / correction2_sqrt) as f32,
            nesterov: self.nesterov as u32,
            momentum_scale: if self.nesterov {
                (self.beta1 as f64 * correction1 / next_correction1) as f32
            } else {
                1.
            },
        })
    }
}

/// By-value kernel coefficients. Safe host bindings use AdamWConfig::prepare.
#[repr(C)]
#[derive(Clone, Copy, Debug, clumsy_compute::ShaderArg)]
pub struct AdamWCoefficients {
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub decay: f32,
    pub step_size: f32,
    pub correction2_recip_sqrt: f32,
    pub nesterov: u32,
    pub momentum_scale: f32,
}

/// Return [parameter, first moment, second moment] for one element. Nonfinite
/// tensor values propagate through ordinary IEEE arithmetic; no zero shortcut,
/// gradient clipping, loss scaling, approximate division or rsqrt is applied.
#[inline(always)]
pub fn adamw_f32<const NESTEROV: bool>(
    parameter: f32,
    first: f32,
    second: f32,
    gradient: f32,
    c: &AdamWCoefficients,
) -> [f32; 3] {
    let weight1 = 1. - c.beta1;
    let first = if weight1 < 0.5 {
        weight1.mul_add_full(gradient - first, first)
    } else {
        (weight1 - 1.).mul_add_full(gradient - first, gradient)
    };
    // With d_t=1-beta1^t, momentum_scale=beta1*d_t/d_(t+1).
    // step_size*(momentum_scale*m_t+(1-beta1)*g_t) is the paper's
    // fixed-momentum Nesterov numerator times lr. Store m_t unchanged.
    let direction = if NESTEROV {
        c.momentum_scale * first + weight1 * gradient
    } else {
        first
    };
    let weight2 = 1. - c.beta2;
    let second = c.beta2 * second;
    let parameter = parameter * c.decay;
    let second = (weight2 * gradient).mul_add_full(gradient, second);
    let denominator = Sqrt(Policy::Full).scalar(second) * c.correction2_recip_sqrt + c.epsilon;
    let parameter = (-c.step_size).mul_add_full(direction.div_full(denominator), parameter);
    [parameter, first, second]
}
