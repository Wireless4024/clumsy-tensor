//! Formula-based sigmoid and SiLU.
//! Sigmoid is 1/(1+exp(-x)); SiLU is x*sigmoid(x).
//! References: <https://arxiv.org/abs/1606.08415>,
//! <https://arxiv.org/abs/1702.03118>. These are mathematical definitions,
//! implemented here using the existing attributed exponential primitives.
//!
//! CPU/CUDA/HIP F32 results use F64 working arithmetic and one final narrowing.
//! Shaders evaluate F32 formulas with the selected native F32 exponential.
//! F64 formulas retain F64 arithmetic and its available exponential, requiring
//! a Float64-capable record. Shader accuracy and underflow follow the device;
//! neither width repairs a flushed result with a synthetic subnormal.
//! Accuracy targets assume `clumsy.math.algebraic_on_accurate` is Off.

macro_rules! formulas {
    ($ty:ty,$sigmoid:ident,$weighted:ident,$silu:ident,$exp:path) => {
        /// Logistic sigmoid, evaluated without a positive exponential argument.
        #[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
        #[inline(always)]
        pub fn $sigmoid(x: $ty) -> $ty {
            let e = $exp(-x.abs());
            if x >= 0. { 1.0 / (1.0 + e) } else { e / (1.0 + e) }
        }

        // x*sigmoid(z), where z has x's sign. With h=exp(-abs(z)/2),
        // exp(-abs(z))=h*h. Multiplying x*h before the second h retains
        // weighted negative tails after exp(-abs(z)) would underflow.
        #[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
        #[inline(always)]
        fn $weighted(x: $ty, z: $ty) -> $ty {
            if x == <$ty>::NEG_INFINITY {
                return -0.0;
            }
            let h = $exp(-z.abs() * 0.5);
            let denominator = 1.0 + h * h;
            let result = if x >= 0. {
                x / denominator
            } else {
                ((x * h) * h) / denominator
            };
            // Non-shader activation contracts retain a positive minimum
            // subnormal. Shaders keep their device's underflow behavior.
            #[cfg(not(clumsy_spirv))]
            if x > 0. && result == 0. {
                return <$ty>::from_bits(1);
            }
            result
        }

        /// SiLU from its sigmoid-weighted definition, including the -infinity limit.
        #[inline(always)]
        pub fn $silu(x: $ty) -> $ty {
            $weighted(x, x)
        }
    };
}
formulas!(
    f64,
    sigmoid_f64_accurate,
    weighted_f64,
    silu_f64_accurate,
    super::exp_f64
);

/// Logistic sigmoid in F32 with the selected native shader exponential.
#[cfg(clumsy_spirv)]
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
pub fn sigmoid_f32_accurate(x: f32) -> f32 {
    let e = super::activation_exp_f32_accurate(-x.abs());
    if x >= 0. { 1.0 / (1.0 + e) } else { e / (1.0 + e) }
}

/// SiLU in F32 with one native exponential. Its negative tail follows the
/// device's exponential and subnormal behavior.
#[cfg(clumsy_spirv)]
#[crate::clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On", crate::algebraic)]
#[inline(always)]
pub fn silu_f32_accurate(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return -0.0;
    }
    let e = super::activation_exp_f32_accurate(-x.abs());
    if x >= 0. { x / (1.0 + e) } else { (x * e) / (1.0 + e) }
}

#[cfg(not(clumsy_spirv))]
macro_rules! f32_formula {
    ($name:ident,$wide:ident,$positive:literal) => {
        /// F64 evaluation of the mathematical formula followed by F32 narrowing.
        #[inline(always)]
        pub fn $name(x: f32) -> f32 {
            let result = $wide(f64::from(x)) as f32;
            if $positive && x > 0. && result == 0. {
                f32::from_bits(1)
            } else {
                result
            }
        }
    };
}
#[cfg(not(clumsy_spirv))]
f32_formula!(sigmoid_f32_accurate, sigmoid_f64_accurate, false);
#[cfg(not(clumsy_spirv))]
f32_formula!(silu_f32_accurate, silu_f64_accurate, true);
