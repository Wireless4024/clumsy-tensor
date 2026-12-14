//! Native activation formulas, with separate formula-based accuracy evaluators.
//! Native outer arithmetic is algebraic unless `strict-math` is enabled.
//! Full GELU follows `clumsy.math.algebraic_on_accurate` instead.
//! Native sigmoid/SiLU use software exp, or linked GPU exp with `vendor-math`.
//! The GELU formula is the ordinary tanh approximation, as in NVIDIA/Candle's
//! activation reference. The separate Accurate path evaluates its logistic identity.
//! <https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-tanh>
//! <https://docs.pytorch.org/docs/2.14/generated/torch.nn.GELU.html>
use super::constants;

#[crate::algebraic]
#[inline(always)]
pub(crate) fn negative_exp(x: f32) -> f32 {
    #[cfg(any(clumsy_spirv, clumsy_vendor_math))]
    {
        super::exp_f32(-x.abs())
    }
    #[cfg(not(any(clumsy_spirv, clumsy_vendor_math)))]
    {
        #[cfg(clumsy_cuda)]
        {
            unsafe { clumsy_gpu_intrinsics::nvvm::ex2_approx_f(-x.abs() * constants::LOG2_E_F32) }
        }
        #[cfg(not(clumsy_cuda))]
        {
            super::full::exp_f32(-x.abs())
        }
    }
}

/// Native exponential used by sigmoid/SiLU and their derivative recipes.
#[inline(always)]
pub(crate) fn exp_f32_native(x: f32) -> f32 {
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_spirv, clumsy_vendor_math))] {
            super::exp_f32(x)
        } else {
            super::full::exp_f32(x)
        }
    }
}

// The denominator is in [1,2] or NaN, so the reciprocal never has a subnormal
// input or finite overflow. This is not a general-purpose approximate divide.
#[crate::algebraic]
#[inline(always)]
fn reciprocal(x: f32) -> f32 {
    #[cfg(clumsy_cuda)]
    {
        unsafe { clumsy_gpu_intrinsics::nvvm::rcp_approx_ftz_f(x) }
    }
    #[cfg(not(clumsy_cuda))]
    {
        1.0 / x
    }
}

/// Native logistic sigmoid, evaluated as `1 / (1 + exp(-x))`.
/// NaN stays NaN and infinities give 0/1. An overflowing exponential gives zero.
#[crate::algebraic]
#[inline(always)]
pub fn sigmoid_f32_approx(x: f32) -> f32 {
    1.0 / (1.0 + exp_f32_native(-x))
}

/// Native SiLU, evaluated as `x / (1 + exp(-x))`.
/// Negative infinity gives NaN, positive infinity is retained. Algebraic
/// arithmetic may change signed zeros; `strict-math` preserves them.
/// No compensated products, split-exponential tail, or range fallback is used.
#[inline(always)]
pub fn silu_f32_approx(x: f32) -> f32 {
    silu_f32_native_bounded(x)
}

/// Native SiLU for finite abs(x)<=87. No input check or fallback. Invalid
/// inputs have unspecified numerical results, never a memory-safety violation.
#[crate::algebraic]
#[inline(always)]
pub fn silu_f32_native_bounded(x: f32) -> f32 {
    x / (1.0 + exp_f32_native(-x))
}

/// Native tanh. SPIR-V uses the native shader leaf. GPU vendor-math selects the ordinary vendor leaf; otherwise
/// CUDA sm_75+ uses tanh.approx.f32 (documented relative error at
/// most 2^-11); CPU/older CUDA retain their existing scalar math. Signed zeros,
/// subnormals and nonfinite classes follow the instruction's documented rules.
/// This is an accuracy permission, not a single-digit output-ULP guarantee.
#[inline(always)]
pub fn tanh_f32_approx(x: f32) -> f32 {
    #[cfg(clumsy_vendor_math)]
    {
        super::tanh_f32(x)
    }
    #[cfg(not(clumsy_vendor_math))]
    {
        #[cfg(clumsy_cuda_cap = "tanh_approx")]
        {
            unsafe extern "C" {
                fn clumsy_nvptx_tanh_approx(x: f32) -> f32;
            }
            unsafe { clumsy_nvptx_tanh_approx(x) }
        }
        #[cfg(not(clumsy_cuda_cap = "tanh_approx"))]
        {
            super::tanh_f32(x)
        }
    }
}

/// Native tanh-GELU, retaining ATen's ordinary tanh expression and F32 arithmetic.
/// Rewriting it through sigmoid changes negative-tail rounding.
/// F32 coefficients and approximate leaves; |error| target <=2^-10*max(1,|x|).
/// NaNs stay NaN; infinities give +infinity/-0. No single-digit ULP target.
#[inline(always)]
pub fn gelu_tanh_f32(x: f32) -> f32 {
    let result = gelu_tanh_f32_bounded(x);
    if x == f32::NEG_INFINITY { -0.0 } else { result }
}

/// Native tanh-GELU for finite abs(x)<=8, without domain checks or tail
/// dispatch. Outside the domain numerical results are unspecified.
#[crate::algebraic]
#[inline(always)]
pub fn gelu_tanh_f32_bounded(x: f32) -> f32 {
    let cube = (x * x) * x;
    let z = (2.0 * constants::INV_SQRT_2_PI_F32) * core::f32::math::mul_add(constants::GELU_CUBIC_F32, cube, x);
    (0.5 * x) * (1.0 + tanh_f32_approx(z))
}

/// Erf-based GELU x*Phi(x). erfc avoids forming 1+erf(x) in the negative
/// tail. This is ordinary libm evaluation, not a correctly-rounded guarantee.
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
pub fn gelu_full_f32(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        -0.0
    } else {
        (0.5 * x) * super::erfc_f32(-x * constants::FRAC_1_SQRT_2_F32)
    }
}
/// QuickGELU x*sigmoid(1.702*x), a different formula from cubic tanh-GELU.
/// <https://github.com/openai/CLIP/blob/main/clip/model.py>
#[crate::algebraic]
#[inline(always)]
pub fn gelu_quick_f32(x: f32) -> f32 {
    let t = negative_exp(constants::QUICK_GELU_F32 * x);
    let y = x * ((if x >= 0. { 1.0 } else { t }) * reciprocal(1.0 + t));
    if x == f32::NEG_INFINITY { -0.0 } else { y }
}
/// Native F64 sigmoid. F64 is not narrowed through the CUDA F32 approximation.
#[crate::algebraic]
#[inline(always)]
pub fn sigmoid_f64_native(x: f64) -> f64 {
    1.0 / (1.0 + super::exp_f64_native(-x))
}
/// Native F64 SiLU, without compensated tail recovery.
#[crate::algebraic]
#[inline(always)]
pub fn silu_f64_native(x: f64) -> f64 {
    x / (1.0 + super::exp_f64_native(-x))
}
/// Native F64 cubic/tanh GELU, evaluated using its equivalent logistic form.
#[crate::algebraic]
#[inline(always)]
pub fn gelu_tanh_f64(x: f64) -> f64 {
    let z = constants::GELU_NATIVE_F64 * core::f64::math::mul_add(constants::GELU_CUBIC_F64, (x * x) * x, x);
    let t = super::exp_f64_native(-z.abs());
    let y = (if x >= 0. { x } else { x * t }) / (1.0 + t);
    if x == f64::NEG_INFINITY { -0.0 } else { y }
}
/// F64 erf-based GELU at F64 working precision.
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
pub fn gelu_full_f64(x: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        -0.0
    } else {
        (0.5 * x) * super::erfc_f64(-x * constants::FRAC_1_SQRT_2_F64)
    }
}
/// F64 QuickGELU, using the coefficient 1.702 at F64 precision.
#[crate::algebraic]
#[inline(always)]
pub fn gelu_quick_f64(x: f64) -> f64 {
    let t = super::exp_f64_native(-(constants::QUICK_GELU_F64 * x).abs());
    let y = x * ((if x >= 0. { 1.0 } else { t }) / (1.0 + t));
    if x == f64::NEG_INFINITY { -0.0 } else { y }
}
