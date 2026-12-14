//! Square root with target selection owned by the unary operation.
use super::{
    Operation,
    Policy,
    UnaryOp,
};
#[cfg(feature = "serde")]
use super::{
    OperationConfig,
    PolicyConfig,
};
use crate::{
    BF16,
    Cast,
    F8E4M3FN,
    F8E5M2,
    F16,
};

/// Same-dtype square root. F32/F64 use their own format; F16/BF16 compute in
/// F32 and round once to storage. Explicit [Policy::Full] is independent of build
/// policy and FTZ permission. Only `Sqrt::default()` inherits
/// `clumsy.math.sqrt.policy`, then `clumsy.math.policy`, then Full.
/// Approx uses CUDA F32 sqrt.approx (relative error <= 2^-23 for positive normals)
/// or AMD F32 native sqrt (1 ULP). CUDA F64 uses x * rsqrt.approx.ftz.f64,
/// a coarse seed with only 20 fraction bits; AMD F64 native sqrt is also coarse
/// (2^29 ULP). Other targets retain Full. Narrow types carry the policy through F32.
/// Approx falls back to Full for subnormals unless the effective FTZ setting
/// permits flushing. F32 inherits `clumsy.math.sqrt.ftz`, then `clumsy.math.ftz`;
/// F64 first checks `clumsy.f64.sqrt.ftz`. Missing/null inherits, source default Off.
/// Packets use the ordinary UnaryOp lane mapping.
/// Signed zero and positive infinity are preserved; negative inputs yield NaN.
/// NaN payload/sign are not promised. Full F32 uses the core intrinsic. F64 defaults
/// to the ordinary vendor leaf with GPU vendor-math, otherwise the core intrinsic
/// except on CUDA, where libm's correctly rounded
/// algorithm was faster in the measured RNG path. `clumsy.f64.sqrt.execution`
/// selects `Software` (libm) or `Native` (core intrinsic); missing/null retains
/// that target default for Full and allows the target approximation for Approx.
/// Explicit execution overrides policy/FTZ selection. Native lowering is
/// target-dependent, not a promise of one hardware instruction.
/// Rsqrt, RNG and normalization callers explicitly retain Full.
/// FP8 also computes and narrows directly through F32; every FP8 encoding
/// with Full matches the donor's half-intermediate result (apart from unspecified NaN bits).
/// UBigInteger uses its exact floor square root for both policies; Interval
/// uses its outward-rounded enclosure. Neither converts through a floating value
/// or introduces an approximate integer root.
/// SPIR-V F32 instead selects the native shader sqrt for either policy; the
/// shader environment defines its numerical behavior.
///
/// ```
/// use clumsy_compute::{BF16, Simd128, ops::{Policy, Sqrt, UnaryOp}};
/// let sqrt=Sqrt(Policy::Full);
/// assert_eq!(sqrt.scalar(4.0f64), 2.0);
/// assert_eq!(sqrt.scalar(BF16::from_f32(4.0)).to_f32(), 2.0);
/// assert_eq!(sqrt.vector128(Simd128::splat(4.0f32)), [2.0; 4]);
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, crate::ShaderArg)]
pub struct Sqrt(pub Policy);
impl Default for Sqrt {
    #[inline(always)]
    fn default() -> Self {
        Self(clumsy_compute_macros::clumsy_config_select! {
            /// Default sqrt policy; explicit Sqrt(Policy) is independent of this setting.
            /// Missing/null inherits clumsy.math.policy, then Full.
            ["clumsy.math.sqrt.policy","clumsy.math.policy"];
            #[default]
            Full=>{Policy::Full},
            Approx=>{Policy::Approx},
        })
    }
}
super::policy_config!(Sqrt, "clumsy.math.sqrt", ["input"]);
impl<const N: usize> UnaryOp<crate::UBigInteger<N>> for Sqrt {
    type Output = crate::UBigInteger<N>;
    #[inline(always)]
    fn scalar(&self, value: Self::Output) -> Self::Output {
        value.isqrt()
    }
}
impl<const N: usize> UnaryOp<crate::Interval<N>> for Sqrt {
    type Output = crate::Interval<N>;
    #[inline(always)]
    fn scalar(&self, value: Self::Output) -> Self::Output {
        value.sqrt()
    }
}
impl UnaryOp<f32> for Sqrt {
    type Output = f32;
    super::configuration::selector_unswitch!(0, Self; Policy::Full, Policy::Approx);
    #[inline(always)]
    fn scalar(&self, x: f32) -> f32 {
        cfg_if::cfg_if! {
            if #[cfg(clumsy_spirv)] { crate::math::spirv::sqrt_f32(x) }
            else {
                match self.0 {
                    Policy::Full => core::f32::math::sqrt(x),
                    Policy::Approx => self.approx(x),
                }
            }
        }
    }
}
#[inline(always)]
fn full_f64(x: f64) -> f64 {
    #[cfg(clumsy_vendor_math)]
    {
        crate::math::sqrt_f64(x)
    }
    #[cfg(all(clumsy_cuda, not(clumsy_vendor_math)))]
    {
        libm::sqrt(x)
    }
    #[cfg(not(any(clumsy_cuda, clumsy_vendor_math)))]
    {
        core::f64::math::sqrt(x)
    }
}
impl Sqrt {
    /// Explicit F32 approximation, independently of this operation's policy.
    /// Uses the effective sqrt FTZ permission; other targets retain Full.
    #[inline(always)]
    pub fn approx(&self, x: f32) -> f32 {
        const SQRT_FTZ: bool = clumsy_compute_macros::clumsy_config_select! {
            /// F32/narrow sqrt FTZ permission; missing/null inherits the common setting, then Off.
            ["clumsy.math.sqrt.ftz","clumsy.math.ftz"];
            On=>{true},
            #[default]
            Off=>{false},
        };
        if x < 0.0 || !SQRT_FTZ && x.abs() < f32::MIN_POSITIVE {
            return core::f32::math::sqrt(x);
        }
        #[cfg(clumsy_cuda)]
        {
            unsafe {
                if SQRT_FTZ {
                    clumsy_gpu_intrinsics::nvvm::sqrt_approx_ftz_f(x)
                } else {
                    clumsy_gpu_intrinsics::nvvm::sqrt_approx_f(x)
                }
            }
        }
        #[cfg(clumsy_hip)]
        {
            unsafe { clumsy_gpu_intrinsics::amdgpu::sqrt_f32(x) }
        }
        #[cfg(clumsy_wide_packets)]
        {
            core::f32::math::sqrt(x)
        }
    }
    #[inline(always)]
    fn approx_f64(&self, x: f64) -> f64 {
        const SQRT_FTZ: bool = clumsy_compute_macros::clumsy_config_select! {
            /// F64 sqrt FTZ permission; missing/null inherits the sqrt setting, then common, then Off.
            ["clumsy.f64.sqrt.ftz","clumsy.math.sqrt.ftz","clumsy.math.ftz"];
            On=>{true},
            #[default]
            Off=>{false},
        };
        if x < 0.0 || !SQRT_FTZ && x.abs() < f64::MIN_POSITIVE {
            return full_f64(x);
        }
        #[cfg(clumsy_cuda)]
        {
            // Multiplication alone would turn zero/infinity into NaN, and an
            // FTZ rsqrt seed would turn a positive subnormal into infinity.
            if x == 0.0 || x == f64::INFINITY {
                return x;
            }
            if x < f64::MIN_POSITIVE {
                return 0.0;
            }
            x * unsafe { clumsy_gpu_intrinsics::nvvm::rsqrt_approx_ftz_d(x) }
        }
        #[cfg(clumsy_hip)]
        {
            unsafe { clumsy_gpu_intrinsics::amdgpu::sqrt_f64(x) }
        }
        #[cfg(clumsy_wide_packets)]
        {
            full_f64(x)
        }
    }
}
impl UnaryOp<f64> for Sqrt {
    type Output = f64;
    super::configuration::selector_unswitch!(0, Self; Policy::Full, Policy::Approx);
    #[inline(always)]
    fn scalar(&self, x: f64) -> f64 {
        clumsy_compute_macros::clumsy_config_select! {
            /// F64 square-root implementation: Software uses libm; Native uses the core intrinsic.
            /// Missing/null selects vendor math when enabled, otherwise Software on CUDA and Native elsewhere for Full; Approx permits a target approximation.
            "clumsy.f64.sqrt.execution";
            Software=>{libm::sqrt(x)},
            Native=>{core::f64::math::sqrt(x)},
            #[default]
            Default=>{match self.0 {Policy::Full=>full_f64(x),Policy::Approx=>self.approx_f64(x)}},
        }
    }
}
macro_rules! narrow_sqrt {
    ($($ty:ty),+) => {$(
        impl UnaryOp<$ty> for Sqrt {
            type Output=$ty;
            super::configuration::selector_unswitch!(0, Self; Policy::Full, Policy::Approx);
            #[inline(always)] fn scalar(&self,x:$ty)->$ty {<$ty>::from_f32(self.scalar(x.to_f32()))}
        }
    )+};
}
narrow_sqrt!(F16, BF16);
impl UnaryOp<F8E4M3FN> for Sqrt {
    type Output = F8E4M3FN;
    super::configuration::selector_unswitch!(0, Self; Policy::Full, Policy::Approx);
    #[inline(always)]
    fn scalar(&self, x: F8E4M3FN) -> F8E4M3FN {
        self.scalar(x.to_f32()).conv()
    }
}
impl UnaryOp<F8E5M2> for Sqrt {
    type Output = F8E5M2;
    super::configuration::selector_unswitch!(0, Self; Policy::Full, Policy::Approx);
    #[inline(always)]
    fn scalar(&self, x: F8E5M2) -> F8E5M2 {
        if x.to_bits() == 0x7c {
            x
        } else {
            self.scalar(x.to_f32()).conv()
        }
    }
}
