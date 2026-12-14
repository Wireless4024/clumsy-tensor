//! One-byte FP4 E2M1 scalar values.
//!
//! The finite magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Conversion follows
//! CUDA's round-nearest-even, saturate-finite policy: NaN converts to +6.
//! <https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP4__MISC.html>

/// One FP4 E2M1 finite-only value. The four-bit code occupies the low nibble of
/// this one-byte Rust scalar. Three scalar elements occupy three bytes.
/// The upper nibble is always zero; it is not uninitialized Rust padding.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct F4E2M1FN(u8);

macro_rules! encode_fp4 {
    ($value:ident) => {{
        if $value.is_nan() {
            return Self::MAX;
        }
        let sign = if $value.is_sign_negative() { 8 } else { 0 };
        let x = $value.abs();
        let magnitude = if x <= 0.25 {
            0
        } else if x < 0.75 {
            1
        } else if x <= 1.25 {
            2
        } else if x < 1.75 {
            3
        } else if x <= 2.5 {
            4
        } else if x < 3.5 {
            5
        } else if x <= 5.0 {
            6
        } else {
            7
        };
        Self(sign | magnitude)
    }};
}
impl F4E2M1FN {
    pub const ZERO: Self = Self(0);
    pub const NEG_ZERO: Self = Self(8);
    pub const ONE: Self = Self(2);
    pub const MAX: Self = Self(7);
    pub const MIN: Self = Self(15);
    /// Retain the low four encoding bits; the upper nibble is ignored.
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & 15)
    }
    #[inline]
    pub const fn to_bits(self) -> u8 {
        self.0
    }
    #[inline]
    pub fn to_f32(self) -> f32 {
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda_cap = "fp4_conversion")] {
                crate::F16::from_bits(self.to_f16().to_bits()).to_f32()
            } else {
                const MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                f32::from_bits(MAGNITUDES[(self.0 & 7) as usize].to_bits() | ((self.0 as u32 & 8) << 28))
            }
        }
    }
    #[inline]
    pub fn to_f64(self) -> f64 {
        self.to_f32() as f64
    }
    /// Round nearest, ties to even. Overflow/infinity saturate to +/-6;
    /// NaN becomes +6 because this encoding has no NaN. Signed zero is retained.
    #[inline]
    pub fn from_f32(value: f32) -> Self {
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda_cap = "fp4_conversion")] {
                let bits = unsafe { clumsy_gpu_intrinsics::nvvm::ff_to_e2m1x2_rn_satfinite(0.0, value) };
                Self::from_bits(bits as u8)
            } else {
                encode_fp4!(value)
            }
        }
    }
    /// Direct F64 rounding with the same saturation/NaN rule; no F32 intermediate.
    #[inline]
    pub fn from_f64(value: f64) -> Self {
        encode_fp4!(value)
    }

    /// All finite FP4 values widen exactly to binary16. No working operation.
    #[inline]
    pub fn to_f16(self) -> crate::F16 {
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda_cap = "fp4_conversion")] {
                let bits = unsafe { clumsy_gpu_intrinsics::nvvm::e2m1x2_to_f16x2_rn(u16::from(self.0)) };
                crate::F16::from_bits(bits as u16)
            } else {
                let magnitude = self.0 & 7;
                let bits = match magnitude { 0 => 0, 1 => 0x3800, _ => 0x3c00 + (u16::from(magnitude) - 2) * 0x200 };
                crate::F16::from_bits(bits | (u16::from(self.0 & 8) << 12))
            }
        }
    }

    #[inline]
    pub fn from_f16(value: crate::F16) -> Self {
        Self::from_f32(value.to_f32())
    }
}
impl PartialEq for F4E2M1FN {
    fn eq(&self, rhs: &Self) -> bool {
        self.to_f32() == rhs.to_f32()
    }
}
impl PartialOrd for F4E2M1FN {
    fn partial_cmp(&self, rhs: &Self) -> Option<core::cmp::Ordering> {
        self.to_f32().partial_cmp(&rhs.to_f32())
    }
}
impl core::fmt::Debug for F4E2M1FN {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("F4E2M1FN").field(&self.to_f32()).finish()
    }
}
impl From<F4E2M1FN> for f32 {
    fn from(value: F4E2M1FN) -> Self {
        value.to_f32()
    }
}
impl From<F4E2M1FN> for f64 {
    fn from(value: F4E2M1FN) -> Self {
        value.to_f64()
    }
}
