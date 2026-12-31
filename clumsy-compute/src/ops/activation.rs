//! Configured value operations on the general input domain. Build configuration
//! affects defaults, not an operation's stored variant; there is no ambient
//! numerical tier. Bounded evaluators remain directly callable through math.
//! Tensor/kernel launch selection belongs downstream, not to these value types.
use super::{
    Operation,
    UnaryOp,
};
use crate::{
    BF16,
    Cast,
    F8E4M3FN,
    F8E5M2,
    F16,
    math,
};
mod backward;

/// GELU's mathematical/evaluation choice. The source default is the ordinary
/// tanh approximation; build setting `clumsy.math.gelu.variant` may select another default.
/// <https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html>
#[clumsy_compute_macros::clumsy_config("clumsy.math.gelu.variant")]
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum GeluVariant {
    /// x * Phi(x). Binary floats use erfc without a correct-rounding guarantee.
    Full = 0,
    /// Conventional cubic/tanh formula with coefficient 0.044715.
    #[default]
    Tanh = 1,
    /// x * sigmoid(1.702*x), the CLIP QuickGELU formula, not the cubic formula.
    Quick = 2,
}

use crate::shader_arg::variant_shader_arg;
variant_shader_arg!(GeluVariant: Full, Tanh, Quick);

macro_rules! native_variant {
    ($name:ident,$path:literal) => {
        /// Native selects an efficient dtype/backend implementation; Accurate
        /// explicitly requests the operation's accuracy/tail contract.
        /// Neither is a global setting.
        #[doc=concat!("Build setting `",$path,"` selects the default (Native in source).")]
        #[clumsy_compute_macros::clumsy_config($path)]
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
        #[cfg_attr(
            feature = "serde",
            derive(serde::Serialize, serde::Deserialize),
            serde(rename_all = "snake_case")
        )]
        pub enum $name {
            /// ML-oriented evaluation, with the operation's dtype-specific budget.
            #[default]
            Native = 0,
            /// Stronger evaluator; no cross-device bit-identity promise.
            Accurate = 1,
        }
        variant_shader_arg!($name: Native, Accurate);
    };
}
native_variant!(SigmoidVariant, "clumsy.math.sigmoid.variant");
native_variant!(SiluVariant, "clumsy.math.silu.variant");
native_variant!(TanhVariant, "clumsy.math.tanh.variant");

macro_rules! operation {
    ($(#[$doc:meta])* $op:ident,$variant:ident,$key:literal,$version:literal) => {
        $(#[$doc])*
        // Byte-aligned enum fields in declaration order; no packed/unaligned fields.
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Eq, PartialEq, crate::ShaderArg)]
        #[cfg_attr(feature="serde", derive(serde::Serialize, serde::Deserialize), serde(deny_unknown_fields))]
        pub struct $op {
            pub variant:$variant,
        }
        impl $op {
            pub const fn new(variant:$variant)->Self {Self{variant}}
        }
        impl Default for $op {fn default()->Self {Self::new($variant::default())}}
        impl From<$variant> for $op {fn from(variant:$variant)->Self {Self::new(variant)}}
        impl Operation for $op {
            const KEY:&'static str=$key;
            // Reject older configurations instead of silently changing saved
            // model behavior when an evaluator choice is removed.
            const VERSION:u32=$version;
            const INPUTS:&'static [&'static str]=&["input"];
        }
        #[cfg(feature="serde")]
        impl super::OperationConfig for $op {
            type Config=Self;
            type Error=core::convert::Infallible;
            fn config(&self)->Self { *self }
            fn from_config(config:Self)->Result<Self,Self::Error> {Ok(config)}
        }
    };
}
operation!(
    /// GELU, defaulting to GeluVariant::default() on the general domain. Full is erf-based.
    /// DECIMAL128/512 round the complete selected formula once, half-even.
    /// For a tighter tanh-GELU, evaluate Tanh on F64 and narrow the result.
    /// F16/BF16 native calls compute in F32 and round once to storage.
    /// Native F32 evaluation target: |error| <= 2^-10 * max(1,abs(x)).
    /// F16/BF16 target: <=2 output steps where |reference|>=2^-20; smaller
    /// tails have an absolute 2^-20 allowance. Tanh's reference is the ordinary
    /// F32 tanh expression; other variants use F64 formulas. These are per-operation budgets,
    /// not a promise of identical training or a correctly-rounded result.
    /// FP8 calls round once from F32. See the crate's VARIANTS.md for validation coverage and special values.
    ///
    /// ```
    /// use clumsy_compute::ops::{Gelu, GeluVariant, UnaryOp};
    /// let op=Gelu::new(GeluVariant::Tanh);
    /// assert_eq!(op.scalar(0.0f32),0.0);
    /// assert_eq!(Gelu::default().variant,GeluVariant::default());
    /// ```
    Gelu,
    GeluVariant,
    "clumsy.math.gelu",
    4
);
operation!(
    /// Logistic sigmoid. Native has an absolute F32 error target 2^-10;
    /// Accurate has a two-F32-ULP target on CPU/CUDA/HIP. Narrow native calls have the
    /// output-step/tail budget documented on Gelu. Output lies in `[0,1]`, NaNs
    /// stay NaN, and infinities map to 0/1. No NaN-payload guarantee.
    /// DECIMAL128/512 use certified half-even rounding for both variants.
    Sigmoid,
    SigmoidVariant,
    "clumsy.math.sigmoid",
    3
);
operation!(
    /// SiLU x*sigmoid(x), with native and accurate evaluators. Native uses
    /// Gelu's dtype-specific budgets; Accurate has a three-F32-ULP target
    /// and tiny tails on CPU/CUDA/HIP. Shaders follow native math and underflow.
    /// Signed zeros are preserved. Native maps -inf to NaN;
    /// Accurate retains its -0 limit. Both retain +inf.
    /// DECIMAL128/512 round the whole product once, half-even, for both variants.
    Silu,
    SiluVariant,
    "clumsy.math.silu",
    3
);
operation!(
    /// Hyperbolic tangent. Native uses the supported CUDA approximation
    /// (relative error <=2^-11 on SM75+) or the retained portable implementation
    /// on other paths.
    /// F32 absolute error target 2^-10; narrow native outputs use Gelu's budget.
    /// Accurate retains the two-output-ULP F32/F64 evaluator. Range `[-1,1]`;
    /// signed zeros and infinity limits are preserved; NaNs remain NaN.
    /// DECIMAL128/512 use certified half-even rounding for either variant, with
    /// stable representable derivative tails; no approximate decimal path exists.
    Tanh,
    TanhVariant,
    "clumsy.math.tanh",
    2
);

// Keep configuration specialization in compute. The callback receives the
// original evaluation variant.
macro_rules! activation_unswitch {
    (Gelu) => {
        super::configuration::selector_unswitch!(variant, Self::new;
            GeluVariant::Full, GeluVariant::Quick, GeluVariant::Tanh);
    };
    (Sigmoid) => {activation_unswitch!(@variant SigmoidVariant);};
    (Silu) => {activation_unswitch!(@variant SiluVariant);};
    (Tanh) => {activation_unswitch!(@variant TanhVariant);};
    (@variant $variant:ident) => {
        super::configuration::selector_unswitch!(variant, Self::new; $variant::Native, $variant::Accurate);
    };
}

// The type-level hint covers every configured variant, including Accurate's
// wider working state; it does not classify native leaves by name.
impl UnaryOp<f32> for Gelu {
    type Output = f32;
    const COMPLEX: bool = true;
    activation_unswitch!(Gelu);
    #[inline(always)]
    fn scalar(&self, x: f32) -> f32 {
        match self.variant {
            GeluVariant::Full => math::gelu_full_f32(x),
            GeluVariant::Quick => math::gelu_quick_f32(x),
            GeluVariant::Tanh => math::gelu_tanh_f32(x),
        }
    }
}
impl UnaryOp<f64> for Gelu {
    type Output = f64;
    const COMPLEX: bool = true;
    activation_unswitch!(Gelu);
    #[inline(always)]
    fn scalar(&self, x: f64) -> f64 {
        match self.variant {
            GeluVariant::Full => math::gelu_full_f64(x),
            GeluVariant::Tanh => math::gelu_tanh_f64(x),
            GeluVariant::Quick => math::gelu_quick_f64(x),
        }
    }
}
impl UnaryOp<f32> for Sigmoid {
    type Output = f32;
    const COMPLEX: bool = true;
    activation_unswitch!(Sigmoid);
    #[inline(always)]
    fn scalar(&self, x: f32) -> f32 {
        match self.variant {
            SigmoidVariant::Native => math::sigmoid_f32_approx(x),
            SigmoidVariant::Accurate => math::sigmoid_f32_accurate(x),
        }
    }
}
impl UnaryOp<f32> for Silu {
    type Output = f32;
    const COMPLEX: bool = true;
    activation_unswitch!(Silu);
    #[inline(always)]
    fn scalar(&self, x: f32) -> f32 {
        match self.variant {
            SiluVariant::Native => math::silu_f32_approx(x),
            SiluVariant::Accurate => math::silu_f32_accurate(x),
        }
    }
}
impl UnaryOp<f32> for Tanh {
    type Output = f32;
    const COMPLEX: bool = true;
    activation_unswitch!(Tanh);
    #[inline(always)]
    fn scalar(&self, x: f32) -> f32 {
        match self.variant {
            TanhVariant::Native => math::tanh_f32_approx(x),
            TanhVariant::Accurate => math::tanh_f32(x),
        }
    }
}
macro_rules! f64_value {
    ($op:ident,$variant:ident,$native:path,$accurate:path) => {
        impl UnaryOp<f64> for $op {
            type Output = f64;
            const COMPLEX: bool = true;
            activation_unswitch!($op);
            #[inline(always)]
            fn scalar(&self, x: f64) -> f64 {
                match self.variant {
                    $variant::Native => $native(x),
                    $variant::Accurate => $accurate(x),
                }
            }
        }
    };
}
f64_value!(
    Sigmoid,
    SigmoidVariant,
    math::sigmoid_f64_native,
    math::sigmoid_f64_accurate
);
f64_value!(Silu, SiluVariant, math::silu_f64_native, math::silu_f64_accurate);
f64_value!(Tanh, TanhVariant, math::tanh_f64_native, math::tanh_f64);

// Narrow storage retains the selected F32 evaluator's working precision.
macro_rules! narrow {
    ($op:ident) => {
        narrow!(@impl $op, false, |_| false);
    };
    ($op:ident,$accurate:pat,$positive:literal) => {
        narrow!(@impl $op, $positive, |variant| matches!(variant, $accurate));
    };
    (@impl $op:ident,$positive:literal,$accurate:expr) => {
        impl UnaryOp<F16> for $op {
            type Output = F16;
            const COMPLEX: bool = true;
            activation_unswitch!($op);
            #[inline(always)]
            fn scalar(&self, x: F16) -> F16 {
                let result: F16 = self.scalar(x.to_f32()).conv();
                if !cfg!(clumsy_spirv) && $positive && ($accurate)(self.variant) && result.to_bits() == 0 && x.to_f32() > 0. {
                    F16::from_bits(1)
                } else {
                    result
                }
            }
        }
        impl UnaryOp<BF16> for $op {
            type Output = BF16;
            const COMPLEX: bool = true;
            activation_unswitch!($op);
            #[inline(always)]
            fn scalar(&self, x: BF16) -> BF16 {
                let result: BF16 = self.scalar(x.to_f32()).conv();
                if !cfg!(clumsy_spirv) && $positive && ($accurate)(self.variant) && result.to_bits() == 0 && x.to_f32() > 0. {
                    BF16::from_bits(1)
                } else {
                    result
                }
            }
        }
        impl UnaryOp<F8E4M3FN> for $op {
            type Output = F8E4M3FN;
            const COMPLEX: bool = true;
            activation_unswitch!($op);
            #[inline(always)]
            fn scalar(&self, x: F8E4M3FN) -> F8E4M3FN {
                let y = self.scalar(x.to_f32());
                let accurate = ($accurate)(self.variant);
                let result: F8E4M3FN = if accurate && crate::FP16_NATIVE {
                    y.conv::<F16>().conv()
                } else {
                    y.conv()
                };
                if !cfg!(clumsy_spirv) && $positive && accurate && result.to_bits() == 0 && x.to_f32() > 0. {
                    F8E4M3FN::from_bits(1)
                } else {
                    result
                }
            }
        }
        impl UnaryOp<F8E5M2> for $op {
            type Output = F8E5M2;
            const COMPLEX: bool = true;
            activation_unswitch!($op);
            #[inline(always)]
            fn scalar(&self, x: F8E5M2) -> F8E5M2 {
                let y = self.scalar(x.to_f32());
                if x.to_bits() == 0x7c && y == f32::INFINITY {
                    return x;
                }
                let accurate = ($accurate)(self.variant);
                let result: F8E5M2 = if accurate && crate::FP16_NATIVE {
                    y.conv::<F16>().conv()
                } else {
                    y.conv()
                };
                if !cfg!(clumsy_spirv) && $positive && accurate && result.to_bits() == 0 && x.to_f32() > 0. {
                    F8E5M2::from_bits(1)
                } else {
                    result
                }
            }
        }
    };
}
narrow!(Gelu);
narrow!(Sigmoid, SigmoidVariant::Accurate, false);
narrow!(Silu, SiluVariant::Accurate, true);
narrow!(Tanh, TanhVariant::Accurate, false);
