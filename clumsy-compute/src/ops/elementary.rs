//! Elementary operation identities. Expansion-only adapters do not imply Tensor
//! kernels; Exp2/Expm1/Log1p/Log2/Log10/Cbrt also have decimal kernels and derivatives.
macro_rules! marker {
    ($name:ident, $key:literal, [$($port:literal),*], $doc:literal) => {
        #[doc=$doc]
        ///
        /// [`FloatExpansion`](crate::FloatExpansion) inputs follow the type's
        /// finite-input, domain, exponent-range and prototype accuracy limits.
        /// These expansion adapters provide scalar evaluation only, without
        /// Tensor, SIMD, graph derivative or GPU kernel registration.
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name;
        super::configuration::unit_op!($name, $key, [$($port),*]);
    };
}
marker!(Exp2, "clumsy.math.exp2", ["input"], "Base-two exponential.");
/// Natural exponential minus one, stable near zero. FloatExpansion uses its
/// prototype scalar contract. DECIMAL128/512 use certified half-even rounding
/// and support Tensor kernels, graph derivatives and Taylor coefficients.
#[derive(Clone, Copy, Debug, Default)]
pub struct Expm1;
super::configuration::unit_op!(Expm1, "clumsy.math.expm1", ["input"]);
/// Natural log of one plus input, stable near zero; input > -1. FloatExpansion
/// uses its prototype scalar contract. DECIMAL128/512 use certified half-even
/// rounding and support Tensor kernels, graph derivatives and Taylor coefficients.
/// F32 forward uses the built-in libm adapter or ordinary libdevice/OCML leaf;
/// its VJP is `g / (1 + x)`, with the same domain handling as Log.
#[derive(Clone, Copy, Debug, Default)]
pub struct Log1p;
super::configuration::unit_op!(Log1p, "clumsy.math.log1p", ["input"]);
impl super::UnaryOp<f32> for Log1p {
    type Output = f32;
    #[inline(always)]
    fn scalar(&self, x: f32) -> f32 {
        crate::math::log1p_f32(x)
    }
}
/// Base-two logarithm; input > 0. FloatExpansion uses its prototype scalar
/// contract. DECIMAL128/512 use certified half-even rounding and support Tensor
/// kernels, graph derivatives and Taylor coefficients.
#[derive(Clone, Copy, Debug, Default)]
pub struct Log2;
super::configuration::unit_op!(Log2, "clumsy.math.log2", ["input"]);
/// Base-ten logarithm; input > 0. FloatExpansion uses its prototype scalar
/// contract. DECIMAL128/512 use certified half-even rounding and support Tensor
/// kernels, graph derivatives and Taylor coefficients.
/// F32 forward uses the ordinary target-selected libm/libdevice/OCML leaf,
/// without a derivative implementation or a change-of-base approximation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Log10;
super::configuration::unit_op!(Log10, "clumsy.math.log10", ["input"]);
impl super::UnaryOp<f32> for Log10 {
    type Output = f32;
    #[inline(always)]
    fn scalar(&self, x: f32) -> f32 {
        crate::math::log10_f32(x)
    }
}
marker!(
    Cbrt,
    "clumsy.math.cbrt",
    ["input"],
    "Real cube root, including negative inputs."
);
marker!(
    Nroot,
    "clumsy.math.nroot",
    ["input", "degree"],
    "Real integer root with a positive `u32` degree operand. Negative inputs require odd degree."
);
marker!(
    Pown,
    "clumsy.math.pown",
    ["base", "exponent"],
    "Signed integer power with an `i32` exponent operand. Does not change the unsigned `Powi` contract."
);
marker!(
    Hypot,
    "clumsy.math.hypot",
    ["x", "y"],
    "Scaled two-component Euclidean norm."
);
marker!(
    Ldexp,
    "clumsy.math.ldexp",
    ["input", "exponent"],
    "Power-of-two scaling with an `i32` exponent operand."
);
marker!(
    Tan,
    "clumsy.math.tan",
    ["input"],
    "Tangent in radians; result must remain finite."
);
/// Arcsine in radians for F32/F64, with no dtype promotion. Preserves signed
/// zero; values outside [-1,1], including infinities, produce NaN. Portable
/// execution uses libm; GPU vendor-math selects ordinary libdevice/OCML asin.
/// FloatExpansion retains its prototype scalar contract. This operation does
/// not imply a backward implementation. Registered decimals use certified
/// half-even rounding and panic outside [-1,1]; use `asin_with_context` for
/// a checked result.
/// SPIR-V F32 uses native shader asin and its numerical contract.
#[derive(Clone, Copy, Debug, Default)]
pub struct Asin;
super::configuration::unit_op!(Asin, "clumsy.math.asin", ["input"]);
impl super::UnaryOp<f32> for Asin {
    type Output = f32;
    #[inline(always)]
    fn scalar(&self, x: f32) -> f32 {
        crate::math::asin_f32(x)
    }
}
impl super::UnaryOp<f64> for Asin {
    type Output = f64;
    #[inline(always)]
    fn scalar(&self, x: f64) -> f64 {
        crate::math::asin_f64(x)
    }
}
marker!(
    Acos,
    "clumsy.math.acos",
    ["input"],
    "Arccosine in [0, pi]; |input| <= 1."
);
marker!(Atan, "clumsy.math.atan", ["input"], "Arctangent in [-pi/2, pi/2].");
marker!(
    Atan2,
    "clumsy.math.atan2",
    ["y", "x"],
    "Four-quadrant arctangent `atan2(y, x)` in [-pi, pi]; the origin is excluded."
);
marker!(Sinh, "clumsy.math.sinh", ["input"], "Hyperbolic sine.");
marker!(Cosh, "clumsy.math.cosh", ["input"], "Hyperbolic cosine.");
marker!(Asinh, "clumsy.math.asinh", ["input"], "Inverse hyperbolic sine.");
marker!(
    Acosh,
    "clumsy.math.acosh",
    ["input"],
    "Inverse hyperbolic cosine; input >= 1."
);
marker!(
    Atanh,
    "clumsy.math.atanh",
    ["input"],
    "Inverse hyperbolic tangent; |input| < 1."
);
marker!(
    Trunc,
    "clumsy.math.trunc",
    ["input"],
    "Integer part rounded toward zero, sharing `Round(TowardZero)`."
);
