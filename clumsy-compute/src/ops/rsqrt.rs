//! Reciprocal square root with explicit policy and working-precision leaves.
#[cfg(not(clumsy_vendor_math))]
use super::Sqrt;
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

/// Reciprocal square root. Full selects ordinary GPU vendor rsqrt when enabled;
/// without vendor math CUDA F32 uses non-FTZ rsqrt.approx.f32, while CPU/F64
/// retain full sqrt then reciprocal. Full is not a correctly-rounded promise.
/// Approx uses CUDA rsqrt.approx.f32 or the coarser rsqrt.approx.ftz.f64 seed
/// (20 fraction bits). F64 subnormal inputs and special values retain Full;
/// other backends currently have no distinct approximate leaf. CUDA F32 Full
/// and Approx may lower to the same instruction.
/// Signed zeros give signed infinity, +infinity gives +0, negative nonzero
/// inputs and NaNs give NaN. Neither policy permits flushing subnormal inputs.
/// Narrow values work in F32 and retain their existing conversion rules.
/// `clumsy.math.rsqrt.policy` selects the default; missing/null inherits
/// [Policy::default]. Explicit policies are independent of these defaults.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, crate::ShaderArg)]
pub struct Rsqrt(pub Policy);
impl Default for Rsqrt {
    #[inline(always)]
    fn default() -> Self {
        Self(clumsy_compute_macros::clumsy_config_select! {
            /// Default reciprocal-square-root policy; missing/null inherits Policy::default().
            "clumsy.math.rsqrt.policy";
            Full=>{Policy::Full},
            Approx=>{Policy::Approx},
            #[default]
            Default=>{Default::default()},
        })
    }
}
super::policy_config!(Rsqrt, "clumsy.math.rsqrt", ["input"], 2);
#[inline(always)]
fn full_f32(x: f32) -> f32 {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_vendor_math)] {
            crate::math::rsqrt_f32(x)
        } else if #[cfg(clumsy_cuda)] {
            unsafe {clumsy_gpu_intrinsics::nvvm::rsqrt_approx_f(x)}
        } else {1.0/Sqrt(Policy::Full).scalar(x)}
    }
}
#[inline(always)]
fn full_f64(x: f64) -> f64 {
    #[cfg(clumsy_vendor_math)]
    {
        crate::math::rsqrt_f64(x)
    }
    #[cfg(not(clumsy_vendor_math))]
    {
        1.0 / Sqrt(Policy::Full).scalar(x)
    }
}
impl Rsqrt {
    /// Explicit F32 hardware approximation; independent of the stored policy.
    #[inline(always)]
    pub fn approx(&self, x: f32) -> f32 {
        #[cfg(clumsy_cuda)]
        {
            unsafe { clumsy_gpu_intrinsics::nvvm::rsqrt_approx_f(x) }
        }
        #[cfg(not(clumsy_cuda))]
        {
            full_f32(x)
        }
    }
    /// Explicit F64 CUDA seed on positive normal inputs; Full elsewhere.
    #[inline(always)]
    pub fn approx_f64(&self, x: f64) -> f64 {
        #[cfg(clumsy_cuda)]
        if (f64::MIN_POSITIVE..f64::INFINITY).contains(&x) {
            return unsafe { clumsy_gpu_intrinsics::nvvm::rsqrt_approx_ftz_d(x) };
        }
        full_f64(x)
    }
}
impl UnaryOp<f32> for Rsqrt {
    type Output = f32;
    super::configuration::selector_unswitch!(0, Self; Policy::Full, Policy::Approx);
    #[inline(always)]
    fn scalar(&self, x: f32) -> f32 {
        match self.0 {
            Policy::Full => full_f32(x),
            Policy::Approx => self.approx(x),
        }
    }
}
impl UnaryOp<f64> for Rsqrt {
    type Output = f64;
    super::configuration::selector_unswitch!(0, Self; Policy::Full, Policy::Approx);
    #[inline(always)]
    fn scalar(&self, x: f64) -> f64 {
        match self.0 {
            Policy::Full => full_f64(x),
            Policy::Approx => self.approx_f64(x),
        }
    }
}
macro_rules! narrow {($($ty:ty),+)=>{$(
    impl UnaryOp<$ty> for Rsqrt {
        type Output=$ty;
        super::configuration::selector_unswitch!(0, Self; Policy::Full, Policy::Approx);
        #[inline(always)] fn scalar(&self,x:$ty)->$ty {self.scalar(x.to_f32()).conv()}
    }
)+};}
narrow!(F16, BF16);
macro_rules! fp8 {
    ($ty:ty,$infinity:expr) => {
        impl UnaryOp<$ty> for Rsqrt {
            type Output = $ty;
            super::configuration::selector_unswitch!(0, Self; Policy::Full, Policy::Approx);
            #[inline(always)]
            fn scalar(&self, x: $ty) -> $ty {
                if $infinity && x.to_bits() & 0x7f == 0 {
                    return <$ty>::from_bits(0x7c | (x.to_bits() & 0x80));
                }
                let y = self.scalar(x.to_f32());
                if crate::FP16_NATIVE {
                    y.conv::<F16>().conv()
                } else {
                    y.conv()
                }
            }
        }
    };
}
fp8!(F8E4M3FN, false);
fp8!(F8E5M2, true);
