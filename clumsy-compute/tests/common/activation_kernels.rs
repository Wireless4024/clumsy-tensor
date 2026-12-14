//! Standalone compute-only CUDA qualification. Build instructions: VARIANTS.md.
//! No clumsy-kernels, Tensor, NN, or operation registry dependency.
#![no_std]
#![feature(abi_ptx)]
use clumsy_compute::{
    BF16,
    Contiguous,
    F8E4M3FN,
    F8E5M2,
    F16,
    RawTensor,
    ops::*,
};

macro_rules! entry {
    ($name:ident,$ty:ty,$op:expr) => {
        /// # Safety
        /// Input/output have n initialized/readable or writable values, are
        /// disjoint, and live through the one-dimensional CUDA launch.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(input: *const $ty, output: *mut $ty, n: usize) {
            let input = RawTensor::from_raw_parts(input, Contiguous::new(n));
            let output = RawTensor::from_raw_parts_mut(output, Contiguous::new(n));
            unsafe {
                input.map(&output, &$op);
            }
        }
    };
}
macro_rules! dtype {
    ($ty:ty; $full:ident,$tanh:ident,$quick:ident,$sigmoid:ident,$sigmoid_a:ident,
        $silu:ident,$silu_a:ident,$hyper:ident,$hyper_a:ident) => {
        entry!($full, $ty, Gelu::new(GeluVariant::Full));
        entry!($tanh, $ty, Gelu::new(GeluVariant::Tanh));
        entry!($quick, $ty, Gelu::new(GeluVariant::Quick));
        entry!($sigmoid, $ty, Sigmoid::new(SigmoidVariant::Native));
        entry!($sigmoid_a, $ty, Sigmoid::new(SigmoidVariant::Accurate));
        entry!($silu, $ty, Silu::new(SiluVariant::Native));
        entry!($silu_a, $ty, Silu::new(SiluVariant::Accurate));
        entry!($hyper, $ty, Tanh::new(TanhVariant::Native));
        entry!($hyper_a, $ty, Tanh::new(TanhVariant::Accurate));
    };
}
dtype!(f32;gelu_full_f32,gelu_tanh_f32,gelu_quick_f32,
    sigmoid_f32,sigmoid_accurate_f32,silu_f32,silu_accurate_f32,tanh_f32,tanh_accurate_f32);
dtype!(f64;gelu_full_f64,gelu_tanh_f64,gelu_quick_f64,
    sigmoid_f64,sigmoid_accurate_f64,silu_f64,silu_accurate_f64,tanh_f64,tanh_accurate_f64);
dtype!(BF16;gelu_full_bf16,gelu_tanh_bf16,gelu_quick_bf16,
    sigmoid_bf16,sigmoid_accurate_bf16,silu_bf16,silu_accurate_bf16,tanh_bf16,tanh_accurate_bf16);
dtype!(F16;gelu_full_f16,gelu_tanh_f16,gelu_quick_f16,
    sigmoid_f16,sigmoid_accurate_f16,silu_f16,silu_accurate_f16,tanh_f16,tanh_accurate_f16);
// Test-only probes for the retained compute math helpers, not kernel-family exports.
entry!(gelu_bounded_f32, f32, clumsy_compute::math::gelu_tanh_f32_bounded);
entry!(silu_bounded_f32, f32, clumsy_compute::math::silu_f32_native_bounded);
entry!(silu_bounded_accurate_f32, f32, clumsy_compute::math::silu_f32_bounded);
entry!(sigmoid_bounded_f32, f32, clumsy_compute::math::sigmoid_f32_approx);
entry!(
    sigmoid_bounded_accurate_f32,
    f32,
    clumsy_compute::math::sigmoid_f32_bounded
);
entry!(gelu_tanh_e4m3, F8E4M3FN, Gelu::new(GeluVariant::Tanh));
entry!(gelu_tanh_e5m2, F8E5M2, Gelu::new(GeluVariant::Tanh));
entry!(sqrt_approx_f32, f32, Sqrt(Policy::Approx));
entry!(rsqrt_approx_f32, f32, Rsqrt(Policy::Approx));
entry!(neg_bits_f32, f32, Neg);
entry!(abs_bits_f32, f32, Abs);
entry!(neg_bits_f64, f64, Neg);
entry!(abs_bits_f64, f64, Abs);
// Constant-choice probes: no runtime enum argument crosses the device ABI.
#[unsafe(no_mangle)]
pub extern "C" fn value_gelu_tanh(x: f32) -> f32 {
    Gelu::new(GeluVariant::Tanh).scalar(x)
}
#[unsafe(no_mangle)]
pub extern "C" fn value_gelu_bounded(x: f32) -> f32 {
    clumsy_compute::math::gelu_tanh_f32_bounded(x)
}
#[unsafe(no_mangle)]
pub extern "C" fn value_tanh_native(x: f32) -> f32 {
    Tanh::new(TanhVariant::Native).scalar(x)
}
// Pre-link LLVM probes exercise the same operation owners as built-in kernels.
macro_rules! value {
    ($name:ident,$ty:ty,$op:expr) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(x: $ty) -> $ty {
            $op.scalar(x)
        }
    };
}
value!(value_exp_f32, f32, Exp);
value!(value_sin_f32, f32, Sin);
value!(value_cos_f32, f32, Cos);
value!(value_erf_f32, f32, Erf);
value!(value_normcdf_f32, f32, NormCdf);
value!(value_log_f32, f32, Log);
value!(value_elu_f32, f32, Elu(1.25f32));
value!(value_pow_f32, f32, UPowf(1.25f32));
value!(value_sqrt_f64, f64, Sqrt(Policy::Full));
value!(value_rsqrt_f32, f32, Rsqrt(Policy::Full));
value!(value_rsqrt_f64, f64, Rsqrt(Policy::Full));
value!(value_rsqrt_approx_f32, f32, Rsqrt(Policy::Approx));
value!(value_rsqrt_approx_f64, f64, Rsqrt(Policy::Approx));
#[unsafe(no_mangle)]
pub extern "C" fn value_expm1_f32(x: f32) -> f32 {
    clumsy_compute::math::expm1_f32(x)
}
