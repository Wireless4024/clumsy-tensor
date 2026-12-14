//! Ordinary vendor functions, not CUDA's fast F32 intrinsics or OCML unsafe math.
//! Rust's device linker consumes the installed bitcode and optimizes it with the
//! caller. No runtime library loading or per-element dispatch is involved.
macro_rules! unary {
    ($name:ident,$ty:ty,$cuda:literal,$hip:literal) => {
        #[inline(always)]
        pub fn $name(x: $ty) -> $ty {
            unsafe extern "C" {
                #[cfg_attr(clumsy_cuda,link_name=$cuda)]
                #[cfg_attr(clumsy_hip,link_name=$hip)]
                fn evaluate(x: $ty) -> $ty;
            }
            unsafe { evaluate(x) }
        }
    };
}
unary!(exp_f32, f32, "__nv_expf", "__ocml_exp_f32");
unary!(expm1_f32, f32, "__nv_expm1f", "__ocml_expm1_f32");
unary!(sin_f32, f32, "__nv_sinf", "__ocml_sin_f32");
unary!(cos_f32, f32, "__nv_cosf", "__ocml_cos_f32");
unary!(asin_f32, f32, "__nv_asinf", "__ocml_asin_f32");
unary!(tanh_f32, f32, "__nv_tanhf", "__ocml_tanh_f32");
unary!(erf_f32, f32, "__nv_erff", "__ocml_erf_f32");
unary!(erfc_f32, f32, "__nv_erfcf", "__ocml_erfc_f32");
unary!(log_f32, f32, "__nv_logf", "__ocml_log_f32");
unary!(log1p_f32, f32, "__nv_log1pf", "__ocml_log1p_f32");
unary!(log10_f32, f32, "__nv_log10f", "__ocml_log10_f32");
unary!(rsqrt_f32, f32, "__nv_rsqrtf", "__ocml_rsqrt_f32");
unary!(sqrt_f64, f64, "__nv_sqrt", "__ocml_sqrt_f64");
unary!(rsqrt_f64, f64, "__nv_rsqrt", "__ocml_rsqrt_f64");
unary!(exp, f64, "__nv_exp", "__ocml_exp_f64");
#[inline(always)]
pub fn exp_f64(x: f64) -> f64 {
    let value = exp(x);
    // Preserve gradual underflow: a vendor result within one ULP of a tiny
    // subnormal may be zero even when the default path returns a nonzero value.
    if value < f64::MIN_POSITIVE {
        super::full::exp_f64(x)
    } else {
        value
    }
}
unary!(expm1_f64, f64, "__nv_expm1", "__ocml_expm1_f64");
unary!(log_f64, f64, "__nv_log", "__ocml_log_f64");
unary!(sin_f64, f64, "__nv_sin", "__ocml_sin_f64");
unary!(cos_f64, f64, "__nv_cos", "__ocml_cos_f64");
unary!(asin_f64, f64, "__nv_asin", "__ocml_asin_f64");
unary!(tanh_f64, f64, "__nv_tanh", "__ocml_tanh_f64");
unary!(erf_f64, f64, "__nv_erf", "__ocml_erf_f64");
unary!(erfc_f64, f64, "__nv_erfc", "__ocml_erfc_f64");
#[inline(always)]
pub fn hypot_f32(x: f32, y: f32) -> f32 {
    unsafe extern "C" {
        #[cfg_attr(clumsy_cuda, link_name = "__nv_hypotf")]
        #[cfg_attr(clumsy_hip, link_name = "__ocml_hypot_f32")]
        fn evaluate(x: f32, y: f32) -> f32;
    }
    unsafe { evaluate(x, y) }
}
#[inline(always)]
pub fn pow_f32(x: f32, n: f32) -> f32 {
    unsafe extern "C" {
        #[cfg_attr(clumsy_cuda, link_name = "__nv_powf")]
        #[cfg_attr(clumsy_hip, link_name = "__ocml_pow_f32")]
        fn evaluate(x: f32, n: f32) -> f32;
    }
    unsafe { evaluate(x, n) }
}
#[inline(always)]
pub fn pow_f64(x: f64, n: f64) -> f64 {
    unsafe extern "C" {
        #[cfg_attr(clumsy_cuda, link_name = "__nv_pow")]
        #[cfg_attr(clumsy_hip, link_name = "__ocml_pow_f64")]
        fn evaluate(x: f64, n: f64) -> f64;
    }
    unsafe { evaluate(x, n) }
}
