//! Explicit reciprocal leaves. The default inherits the common policy unless
//! clumsy.math.recip.policy overrides it; Policy::Approx enables the native approximate leaf.
//! <https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-rcp>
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

/// Reciprocal in the input dtype. Full is CUDA rcp.rn.f32 or native target
/// division elsewhere. Approx uses CUDA/AMD native F32 reciprocal for normal
/// |x| in [2^-126,2^126], falling back to Full outside that range. This avoids
/// introducing flush-to-zero behavior for subnormal inputs/results. AMD accuracy
/// is the target instruction's contract, not a cross-target bit-identity promise.
/// CPU and F64 currently have no distinct approximate leaf.
/// F16/BF16 work in F32. FP8 uses half working precision only with native half
/// support; otherwise it rounds directly from F32. Saturation rules are unchanged.
/// `clumsy.math.recip.policy` selects the default; missing/null inherits [Policy::default].
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, crate::ShaderArg)]
pub struct Recip(pub Policy);
impl Default for Recip {
    #[inline(always)]
    fn default() -> Self {
        Self(clumsy_compute_macros::clumsy_config_select! {
            /// Default reciprocal policy; missing/null inherits Policy::default().
            "clumsy.math.recip.policy";
            Full=>{Policy::Full},
            Approx=>{Policy::Approx},
            #[default]
            Default=>{Default::default()},
        })
    }
}
super::policy_config!(Recip, "clumsy.math.recip", ["input"]);
#[inline(always)]
fn full(x: f32) -> f32 {
    #[cfg(clumsy_cuda)]
    {
        unsafe { clumsy_gpu_intrinsics::nvvm::rcp_rn_f(x) }
    }
    #[cfg(not(clumsy_cuda))]
    {
        1.0 / x
    }
}
impl UnaryOp<f32> for Recip {
    type Output = f32;
    super::configuration::selector_unswitch!(0, Self; Policy::Full, Policy::Approx);
    #[inline(always)]
    fn scalar(&self, x: f32) -> f32 {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        if self.0 == Policy::Approx {
            let magnitude = x.to_bits() & 0x7fff_ffff;
            if (0x0080_0000..=0x7e80_0000).contains(&magnitude) {
                #[cfg(clumsy_cuda)]
                {
                    return unsafe { clumsy_gpu_intrinsics::nvvm::rcp_approx_ftz_f(x) };
                }
                #[cfg(clumsy_hip)]
                {
                    return unsafe { clumsy_gpu_intrinsics::amdgpu::rcp_f32(x) };
                }
            }
        }
        full(x)
    }
}
impl UnaryOp<f64> for Recip {
    type Output = f64;
    #[inline(always)]
    fn scalar(&self, x: f64) -> f64 {
        1.0 / x
    }
}
macro_rules! narrow {($($ty:ty),+)=>{$(
    impl UnaryOp<$ty> for Recip {
        type Output=$ty;
        super::configuration::selector_unswitch!(0, Self; Policy::Full, Policy::Approx);
        #[inline(always)] fn scalar(&self,x:$ty)->$ty {self.scalar(x.to_f32()).conv()}
    }
)+};}
narrow!(F16, BF16);
macro_rules! fp8 {
    ($ty:ty,$infinity:expr) => {
        impl UnaryOp<$ty> for Recip {
            type Output = $ty;
            super::configuration::selector_unswitch!(0, Self; Policy::Full, Policy::Approx);
            #[inline(always)]
            fn scalar(&self, x: $ty) -> $ty {
                if $infinity && x.to_bits() & 0x7f == 0 {
                    return <$ty>::from_bits(0x7c | (x.to_bits() & 0x80));
                }
                if crate::FP16_NATIVE {
                    self.scalar(x.conv::<F16>()).conv()
                } else {
                    self.scalar(x.to_f32()).conv()
                }
            }
        }
    };
}
fp8!(F8E4M3FN, false);
fp8!(F8E5M2, true);
