//! Explicit division leaves; `ops::Div` selects one by its policy.
//!
//! CUDA F32 approximate division uses PTX `div.approx.f32`, without `.ftz`.
//! Its documented two-ULP bound applies for |rhs| in [2^-126, 2^126]; larger
//! finite divisors can produce signed zero, or NaN for an infinite numerator.
//! `div_full` defaults to round-to-nearest-even division. Despite its name it
//! does NOT use PTX `div.full.f32`, which is also approximate. Opting into
//! `clumsy.math.algebraic_on_accurate = "On"` replaces the F32/F64 full leaf
//! with algebraic division, including on CUDA; rounding and stability may change.
//! `strict-math` overrides that setting and preserves the full leaf.
//! CPU and F64 have no approximate leaf here and retain ordinary division.
//! F16/BF16 retain their working precision. FP8 uses native half when available,
//! otherwise it computes and rounds directly from F32. Conversions retain saturation.
//! <https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-div>
use crate::{
    BF16,
    BF16x2,
    Cast,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E4M3FNx4,
    F8E5M2,
    F8E5M2x2,
    F8E5M2x4,
    F16,
    F16x2,
    Packed,
    VectorElement,
};
use core::ops::Div;

/// Explicit full/approximate target division.
///
/// `div_full` is the full leaf unless [`crate::math::ALGEBRAIC_ON_ACCURATE`]
/// permits algebraic division. `div_approx` permits a target-specific
/// approximation; where none exists it uses `div_full`.
/// This trait describes floating division; integer and downstream Div operators
/// define their own output and overflow contracts.
///
/// Native Rust `f32 / f32` cannot be overridden by a library. Use `ops::Div`
/// with a [Policy](crate::ops::Policy), or library-owned narrow/SIMD/Tensor operators.
///
/// ```
/// use clumsy_compute::{Division, F16, Simd128};
/// let a = F16::from_f32(3.0); let b = F16::from_f32(2.0);
/// assert_eq!(a.div_full(b).to_f32(), 1.5);
/// let packet = Simd128::splat(a).div_full(Simd128::splat(b));
/// assert!(packet.into_buffer().iter().all(|v| v.to_f32() == 1.5));
/// assert_eq!(3.0f32.div_full(2.0), 1.5);
/// ```
pub trait Division: Copy {
    /// Full target division; see the trait contract.
    fn div_full(self, rhs: Self) -> Self;
    /// Explicit approximate CUDA F32 working division; see the module contract.
    fn div_approx(self, rhs: Self) -> Self;
}
impl Division for f32 {
    #[inline(always)]
    fn div_full(self, rhs: Self) -> Self {
        if crate::math::ALGEBRAIC_ON_ACCURATE {
            return self.algebraic_div(rhs);
        }
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda)] {
                unsafe { clumsy_gpu_intrinsics::nvvm::div_rn_f(self, rhs) }
            } else { self / rhs }
        }
    }
    #[inline(always)]
    fn div_approx(self, rhs: Self) -> Self {
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda)] {
                unsafe { clumsy_gpu_intrinsics::nvvm::div_approx_f(self, rhs) }
            } else { self.div_full(rhs) }
        }
    }
}
impl Division for f64 {
    #[inline(always)]
    fn div_full(self, rhs: Self) -> Self {
        if crate::math::ALGEBRAIC_ON_ACCURATE {
            self.algebraic_div(rhs)
        } else {
            self / rhs
        }
    }
    #[inline(always)]
    fn div_approx(self, rhs: Self) -> Self {
        self.div_full(rhs)
    }
}

// Explicit division leaves avoid nested '/' operators that could select the
// other feature mode.
macro_rules! working_division {
    ($ty:ty, $working:ty) => {
        impl Division for $ty {
            #[inline(always)]
            fn div_full(self, rhs: Self) -> Self {
                self.conv::<$working>().div_full(rhs.conv()).conv()
            }
            #[inline(always)]
            fn div_approx(self, rhs: Self) -> Self {
                self.conv::<$working>().div_approx(rhs.conv()).conv()
            }
        }
    };
}
working_division!(F16, f32);
working_division!(BF16, f32);
macro_rules! fp8_division {
    ($ty:ty,$working:ty,$full:expr,$approx:expr) => {
        impl Division for $ty {
            #[inline(always)]
            fn div_full(self, rhs: Self) -> Self {
                if crate::FP16_NATIVE {
                    self.conv::<$working>().div_full(rhs.conv()).conv()
                } else {
                    $full(self, rhs)
                }
            }
            #[inline(always)]
            fn div_approx(self, rhs: Self) -> Self {
                if crate::FP16_NATIVE {
                    self.conv::<$working>().div_approx(rhs.conv()).conv()
                } else {
                    $approx(self, rhs)
                }
            }
        }
    };
}
fp8_division!(
    F8E4M3FN,
    F16,
    |a: Self, b: Self| a.to_f32().div_full(b.to_f32()).conv(),
    |a: Self, b: Self| a.to_f32().div_approx(b.to_f32()).conv()
);
fp8_division!(
    F8E5M2,
    F16,
    |a: Self, b: Self| a.to_f32().div_full(b.to_f32()).conv(),
    |a: Self, b: Self| a.to_f32().div_approx(b.to_f32()).conv()
);
fp8_division!(
    F8E4M3FNx2,
    F16x2,
    |a: Self, b: Self| a.map_lanes2(b, Division::div_full),
    |a: Self, b: Self| a.map_lanes2(b, Division::div_approx)
);
fp8_division!(
    F8E5M2x2,
    F16x2,
    |a: Self, b: Self| a.map_lanes2(b, Division::div_full),
    |a: Self, b: Self| a.map_lanes2(b, Division::div_approx)
);
macro_rules! lane_division {
    ($($ty:ty),+) => {$(
        impl Division for $ty {
            #[inline(always)]
            fn div_full(self, rhs: Self) -> Self { self.map_lanes2(rhs, Division::div_full) }
            #[inline(always)]
            fn div_approx(self, rhs: Self) -> Self { self.map_lanes2(rhs, Division::div_approx) }
        }
    )+};
}
lane_division!(F16x2, BF16x2, F8E4M3FNx4, F8E5M2x4);
macro_rules! default_division {
    ($($ty:ty),+) => {$(
        impl Div for $ty {
            type Output = Self;
            #[inline(always)]
            fn div(self, rhs: Self) -> Self { self.div_full(rhs) }
        }
    )+};
}
default_division!(
    F16, BF16, F16x2, BF16x2, F8E4M3FN, F8E5M2, F8E4M3FNx2, F8E5M2x2, F8E4M3FNx4, F8E5M2x4
);

macro_rules! packet_division {
    ($packet:ident, $raw:ident, $bytes:literal, $words:literal) => {
        impl<T: VectorElement<$bytes> + Division> Division for crate::$packet<T> {
            #[inline(always)]
            fn div_full(self, rhs: Self) -> Self {
                self.map2(rhs, Division::div_full)
            }
            #[inline(always)]
            fn div_approx(self, rhs: Self) -> Self {
                self.map2(rhs, Division::div_approx)
            }
        }
    };
}
crate::simd::for_packet_widths!(packet_division);
