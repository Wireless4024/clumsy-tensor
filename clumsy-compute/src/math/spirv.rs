//! Native F32 shader math, linked to Compute's LLVM helper module.
//!
//! These leaves intentionally use the shader environment's numerical contract.
//! Full/Approx and strict-math do not substitute Clumsy's software approximations.

macro_rules! unary {
    ($name:ident, $symbol:ident) => {
        #[inline(always)]
        pub fn $name(x: f32) -> f32 {
            unsafe extern "C" {
                fn $symbol(x: f32) -> f32;
            }
            unsafe { $symbol(x) }
        }
    };
}

unary!(sin_f32, __clumsy_spv_sin_f32);
unary!(cos_f32, __clumsy_spv_cos_f32);
unary!(exp_f32, __clumsy_spv_exp_f32);
unary!(exp2_f32, __clumsy_spv_exp2_f32);
unary!(tanh_f32, __clumsy_spv_tanh_f32);
unary!(log_f32, __clumsy_spv_log_f32);
unary!(log2_f32, __clumsy_spv_log2_f32);
unary!(log10_f32, __clumsy_spv_log10_f32);
unary!(asin_f32, __clumsy_spv_asin_f32);
unary!(sqrt_f32, __clumsy_spv_sqrt_f32);

#[inline(always)]
pub fn pow_f32(x: f32, exponent: f32) -> f32 {
    unsafe extern "C" {
        fn __clumsy_spv_pow_f32(x: f32, exponent: f32) -> f32;
    }
    unsafe { __clumsy_spv_pow_f32(x, exponent) }
}
