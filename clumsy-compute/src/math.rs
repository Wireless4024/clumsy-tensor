//! Target-selected scalar math. The bounded helpers expose their input domains
//! explicitly; they are not general-purpose replacements for log or sincospi.
//! Explicit CUDA F32 SFU helpers are approximate.
//! SLEEF-derived polynomials and their
//! retained license are under math/. Native activation and explicit approximate
//! arithmetic is algebraic unless `strict-math` is enabled; Full/Accurate formulas
//! and shared accuracy-sensitive bounded helpers require `algebraic_on_accurate`.
//! Library calls and the full-domain libm adapters are not rewritten.
//! Opt-in `vendor-math` selects CUDA libdevice / HIP OCML for general F32/F64
//! transcendental leaves and native activation leaves, with the installed vendor
//! library's accuracy contract. Explicit bounded/approximate helpers retain their policies.
//! It does not select compiler fast-math.
//! Under `clumsy_spirv`, the supported F32 transcendental leaves instead use
//! native LLVM/SPIR-V shader operations, independent of Full/Approx selection,
//! `vendor-math` and `strict-math`. Their domains, accuracy, denormals and special
//! values follow the shader environment. Other software functions remain subject
//! to the artifact's live capability checks; their Rust presence is not a shader
//! support guarantee.

/// Largest normalized local log-Gamma derivative admitted by the CPU F32/F64
/// evaluator. Polygamma order m consumes local log-Gamma order m+1.
pub const MAX_FLOAT_GAMMA_ORDER: u32 = 16;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
mod gamma;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub use gamma::{
    gamma_f32,
    gamma_f64,
    log_gamma_coefficient_f32,
    log_gamma_coefficient_f64,
    polygamma_f32,
    polygamma_f64,
};

/// Build-wide strict default. Operations with an explicit strict argument may override it.
pub const STRICT_MATH: bool = cfg!(feature = "strict-math");
/// Common permission for documented approximate math leaves, not compiler fast-math.
/// Operation overrides and explicit policies can differ from this default.
#[allow(dead_code)]
pub const FAST_MATH: bool = clumsy_compute_macros::clumsy_config_select! {
    "clumsy.math.policy";
    #[default]
    Full=>{false},
    Approx=>{true},
};
/// Common permission to flush subnormals in supported approximate leaves.
/// This does not enable a hardware FTZ mode or weaken explicit Full operations.
#[allow(dead_code)]
pub const FTZ: bool = clumsy_compute_macros::clumsy_config_select! {
    /// Common FTZ permission for supported approximate math leaves; missing/null defaults to Off.
    "clumsy.math.ftz";
    On=>{true},
    #[default]
    Off=>{false},
};
/// Permit algebraic arithmetic in full/accurate math formulas and `Division::div_full`.
/// Off preserves their ordered/full arithmetic; On can weaken stability and
/// rounding guarantees. `strict-math` always disables this permission.
pub const ALGEBRAIC_ON_ACCURATE: bool = !cfg!(feature = "strict-math")
    && clumsy_compute_macros::clumsy_config_select! {
        /// Algebraic Full/Accurate math, activation VJPs and full division; missing/null defaults to Off.
        "clumsy.math.algebraic_on_accurate";
        On=>{true},
        #[default]
        Off=>{false},
    };

// Formula-derived values are regenerated explicitly by cargo xtask math-constants.
// Generated families keep extra decimal digits and may be unused on some targets.
#[allow(dead_code, clippy::excessive_precision, clippy::approx_constant)]
pub(crate) mod constants;

// Full-domain Candle adapters stay separate from the measured bounded RNG paths.
// Retain the attributed source's coefficient spellings and statement layout.
#[allow(
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::manual_range_contains,
    unexpected_cfgs
)]
#[cfg_attr(any(clumsy_spirv, clumsy_vendor_math), allow(dead_code, unused_imports))]
pub(crate) mod full;
cfg_if::cfg_if! {
    if #[cfg(clumsy_spirv)] {
        pub(crate) mod spirv;
        pub use spirv::{sin_f32, cos_f32, exp_f32, tanh_f32};
        pub(crate) use spirv::{log_f32, log10_f32, pow_f32, asin_f32};
        // No native shader leaf is claimed for these functions. Live use must
        // still pass the artifact profile's type/instruction validation.
        pub use full::{expm1_f32, sin_f64, cos_f64, exp_f64, expm1_f64, tanh_f64};
        pub use full::exp_f64 as reference_exp_f64;
        pub use libm::hypotf as hypot_f32;
        pub use full::erf_f32;
        pub(crate) use full::erfc_f32;
        pub(crate) use full::{log1p_f32, expm1_f32 as expm1_f32_native, erf_f64, erfc_f64,
            exp_f64 as exp_f64_native, expm1_f64 as expm1_f64_native, tanh_f64 as tanh_f64_native};
        pub(crate) use libm::{log as log_f64, pow as pow_f64, asin as asin_f64};
    } else if #[cfg(clumsy_vendor_math)] {
        mod vendor;
        pub use vendor::{sin_f32,cos_f32,exp_f32,expm1_f32,tanh_f32,erf_f32,sin_f64,cos_f64,exp_f64,expm1_f64,tanh_f64,hypot_f32};
        /// Ordinary reference exponential, without exp_f64's gradual-underflow repair.
        pub use vendor::exp as reference_exp_f64;
        pub(crate) use vendor::{log_f32,log1p_f32,log10_f32,pow_f32,erfc_f32,expm1_f32 as expm1_f32_native,log_f64,erf_f64,erfc_f64,pow_f64,
            asin_f32,asin_f64,sqrt_f64,rsqrt_f32,rsqrt_f64,
            exp_f64 as exp_f64_native,expm1_f64 as expm1_f64_native,tanh_f64 as tanh_f64_native};
    } else {
        pub use full::{expm1_f32,sin_f64,cos_f64,exp_f64,expm1_f64,tanh_f64};
        /// Portable counterpart of the ordinary device reference exponential.
        pub use full::exp_f64 as reference_exp_f64;
        pub use full::erf_f32;
        pub use libm::hypotf as hypot_f32;
        pub(crate) use full::{log1p_f32,erfc_f32,erf_f64,erfc_f64,expm1_f32 as expm1_f32_native,
            exp_f64 as exp_f64_native,expm1_f64 as expm1_f64_native,tanh_f64 as tanh_f64_native};
        pub(crate) use libm::{logf as log_f32,log10f as log10_f32,powf as pow_f32};
        pub(crate) use libm::{log as log_f64,pow as pow_f64};
        pub(crate) use libm::{asinf as asin_f32,asin as asin_f64};
        #[cfg(not(clumsy_cuda))]
        pub use full::{sin_f32, cos_f32, exp_f32};
        #[cfg(not(clumsy_cuda))]
        pub use full::tanh_f32;
        #[cfg(clumsy_cuda)]
        pub use cuda_f32::{sin_f32, cos_f32, exp_f32, tanh_f32};
    }
}
// Accurate activations share general exponential selection, including vendor-math.
pub(crate) use self::exp_f32 as activation_exp_f32_accurate;
#[cfg(all(clumsy_cuda, not(clumsy_vendor_math)))]
mod cuda_f32;

// Explicit numerical-domain entry points; callable without target cfg at the
// use site. Existing full-domain CPU dispatch is not changed by these helpers.
/// Explicit F32 device exp2 instruction, with a host libm oracle. Device
/// underflow/denormal behavior is instruction-defined; this does not enable fast-math.
#[inline(always)]
pub fn exp2_f32_approx(x: f32) -> f32 {
    #[cfg(clumsy_cuda)]
    {
        unsafe { clumsy_gpu_intrinsics::nvvm::ex2_approx_ftz_f(x) }
    }
    #[cfg(clumsy_hip)]
    {
        unsafe { clumsy_gpu_intrinsics::amdgpu::exp2_f32(x) }
    }
    #[cfg(clumsy_spirv)]
    {
        spirv::exp2_f32(x)
    }
    #[cfg(clumsy_host)]
    {
        full::exp2_f32(x)
    }
}
/// Explicit device log2 instruction scaled to natural log, as in CUDA __logf.
/// Inputs are positive normal F32 values; the host uses the same operation sequence.
#[inline(always)]
pub fn log_f32_approx(x: f32) -> f32 {
    #[cfg(clumsy_cuda)]
    let log2 = unsafe { clumsy_gpu_intrinsics::nvvm::lg2_approx_f(x) };
    #[cfg(clumsy_hip)]
    let log2 = unsafe { clumsy_gpu_intrinsics::amdgpu::log_f32(x) };
    #[cfg(clumsy_spirv)]
    let log2 = spirv::log2_f32(x);
    #[cfg(clumsy_host)]
    let log2 = libm::log2f(x);
    log2 * core::f32::consts::LN_2
}
mod bounded_f32;
pub use bounded_f32::{
    cos_f32_bounded,
    exp_f32_bounded,
    sigmoid_f32_bounded,
    silu_f32_bounded,
    sin_cos_f32_bounded,
    sin_f32_bounded,
};

mod activation_fast;
pub(crate) use activation_fast::exp_f32_native;
pub(crate) use activation_fast::negative_exp as activation_negative_exp;
pub use activation_fast::{
    gelu_full_f32,
    gelu_full_f64,
    gelu_quick_f32,
    gelu_quick_f64,
    gelu_tanh_f32,
    gelu_tanh_f32_bounded,
    gelu_tanh_f64,
    sigmoid_f32_approx,
    sigmoid_f64_native,
    silu_f32_approx,
    silu_f32_native_bounded,
    silu_f64_native,
    tanh_f32_approx,
};
mod activation_accurate;
pub use activation_accurate::{
    sigmoid_f32_accurate,
    sigmoid_f64_accurate,
    silu_f32_accurate,
    silu_f64_accurate,
};

mod sincospi_f64;
pub use sincospi_f64::sin_cos_pi_f64_bounded;
#[cfg(any(clumsy_cuda, clumsy_hip))]
mod log_f32;
#[cfg(clumsy_cuda)]
mod log_f64;

/// Natural logarithm for finite input in [2^-33, 1]. CPU uses libm; CUDA/HIP use
/// the SLEEF-derived bounded F32 polynomial without F64 intermediates.
#[inline(always)]
pub fn log_f32_unit(value: f32) -> f32 {
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip))] { log_f32::log_f32_unit(value) }
        else if #[cfg(clumsy_spirv)] { spirv::log_f32(value) }
        else { libm::logf(value) }
    }
}
/// Natural logarithm for finite input in [2^-65, 1]. CPU uses libm; CUDA uses
/// the SLEEF-derived bounded F64 polynomial with fused evaluation.
#[inline(always)]
pub fn log_f64_unit(value: f64) -> f64 {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_cuda)] { log_f64::log_f64_unit(value) }
        else { libm::log(value) }
    }
}

/// Approximate sine/cosine in radians. CUDA uses SFU instructions, with absolute
/// component error <= 2^-20.5 for finite input in [-2pi, 2pi]. CPU uses libm.
/// This error bound describes the CUDA SFU path.
/// <https://docs.nvidia.com/cuda/archive/13.3.1/parallel-thread-execution/index.html#floating-point-instructions-sin>
#[inline(always)]
pub fn sin_cos_f32_approx(x: f32) -> (f32, f32) {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_cuda)] {
            unsafe { (clumsy_gpu_intrinsics::nvvm::sin_approx_f(x), clumsy_gpu_intrinsics::nvvm::cos_approx_f(x)) }
        } else if #[cfg(clumsy_spirv)] {
            (spirv::sin_f32(x), spirv::cos_f32(x))
        } else { full::sincos_f32(x) }
    }
}

/// Sine and cosine of pi times a finite input in [-1, 1]. CUDA uses approximate
/// SFU trig; CPU uses the bounded F32 polynomial. No F64 intermediates.
#[inline(always)]
#[cfg(clumsy_cuda)]
#[crate::algebraic]
pub fn sin_cos_pi_f32_bounded(a: f32) -> (f32, f32) {
    sin_cos_f32_approx(a * constants::PI_F32)
}

/// Sine and cosine of pi times a finite input in [-1, 1]. Reduction in turns
/// occurs before multiplication by pi; all intermediates remain F32.
// Reduction in turns is exact near quadrant boundaries. On |x| <= pi/4 the omitted Taylor
// terms are below 7e-12 (sine) and 4e-13 (cosine); F32 rounding dominates.
// Unlike general-purpose libm::sincosf, this path has no F64 intermediates.
#[inline(always)]
#[cfg(not(clumsy_cuda))]
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
pub fn sin_cos_pi_f32_bounded(a: f32) -> (f32, f32) {
    let quadrant = if a > 0.75 {
        2
    } else if a > 0.25 {
        1
    } else if a < -0.75 {
        -2
    } else if a < -0.25 {
        -1
    } else {
        0
    };
    let x = (a - quadrant as f32 * 0.5) * constants::PI_F32;
    let z = x * x;
    let s = constants::SIN_TAYLOR_F32;
    let c = constants::COS_TAYLOR_F32;
    let sin = x + x * z * (s[0] + z * (s[1] + z * (s[2] + z * (s[3] + z * s[4]))));
    let cos = 1.0 + z * (c[0] + z * (c[1] + z * (c[2] + z * (c[3] + z * (c[4] + z * c[5])))));
    match quadrant {
        1 => (cos, -sin),
        -1 => (-cos, sin),
        2 | -2 => (-sin, -cos),
        _ => (sin, cos),
    }
}
