//! Explicit equal-lane conversion pairs. No blanket promotion graph.
//!
//! Scalar fallback conversions reuse CastImpl. Native paths consume both lanes
//! of the existing integer-only intrinsics; x4 composes two x2 conversions.
//! F64 inputs always use the direct scalar rule, never an intermediate F32.
//! <https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP8__MISC.html>
//! <https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP4__MISC.html>

use super::*;
use crate::Cast;

macro_rules! scalar_arrays {
    ($packed:ty, $lanes:literal, $float:ty) => {
        impl CastImpl<$packed> for [$float; $lanes] {
            #[inline(always)]
            fn cast_into(self) -> $packed {
                <$packed>::from_lanes(self.map(
                    #[inline(always)]
                    |x| x.conv(),
                ))
            }
        }
        impl CastImpl<[$float; $lanes]> for $packed {
            #[inline(always)]
            fn cast_into(self) -> [$float; $lanes] {
                self.lanes().map(
                    #[inline(always)]
                    |x| x.conv(),
                )
            }
        }
    };
}
scalar_arrays!(F16x2, 2, f32);
scalar_arrays!(BF16x2, 2, f32);
scalar_arrays!(F16x2, 2, f64);
scalar_arrays!(BF16x2, 2, f64);
scalar_arrays!(F8E4M3FNx2, 2, f64);
scalar_arrays!(F8E5M2x2, 2, f64);
scalar_arrays!(F4E2M1FNx2, 2, f64);
scalar_arrays!(F8E4M3FNx4, 4, f64);
scalar_arrays!(F8E5M2x4, 4, f64);
scalar_arrays!(F4E2M1FNx4, 4, f64);

// The packed NVPTX conversions need `sm_89` and PTX 8.1, as
// `FP8_NATIVE_CONVERSION` says; anything less converts lane by lane. The FP8
// packet paths in `ops/packed.rs` and `ops/division.rs` are chosen by processor
// and get the same values either way.
macro_rules! fp8_pair {
    ($packed:ty, $encode:ident, $from_half:ident, $to_half:ident, $module:ident) => {
        impl CastImpl<$packed> for [f32; 2] {
            #[inline(always)]
            fn cast_into(self) -> $packed {
                #[cfg(clumsy_hip)]
                if crate::FP8_NATIVE_CONVERSION {
                    return <$packed>::from_bits(crate::conversion_native::$module::from_pair(self));
                }
                cfg_if::cfg_if! {
                    if #[cfg(clumsy_cuda_cap = "ocp_fp8_conversion")] {
                        // The intrinsic takes high lane first; our arrays are low first.
                        <$packed>::from_bits(unsafe { clumsy_gpu_intrinsics::nvvm::$encode(self[1], self[0]) })
                    } else {
                        <$packed>::from_lanes(self.map(#[inline(always)] |x| x.conv()))
                    }
                }
            }
        }
        impl CastImpl<$packed> for F16x2 {
            #[inline(always)]
            fn cast_into(self) -> $packed {
                #[cfg(clumsy_hip)]
                if crate::FP8_NATIVE_CONVERSION {
                    return self.conv::<[f32; 2]>().conv();
                }
                cfg_if::cfg_if! {
                    if #[cfg(clumsy_cuda_cap = "ocp_fp8_conversion")] {
                        <$packed>::from_bits(unsafe { clumsy_gpu_intrinsics::nvvm::$from_half(self.to_bits()) })
                    } else {
                        <$packed>::from_lanes(self.lanes().map(#[inline(always)] |x| x.conv()))
                    }
                }
            }
        }
        impl CastImpl<F16x2> for $packed {
            #[inline(always)]
            fn cast_into(self) -> F16x2 {
                cfg_if::cfg_if! {
                    if #[cfg(clumsy_cuda_cap = "ocp_fp8_conversion")] {
                        F16x2::from_bits(unsafe { clumsy_gpu_intrinsics::nvvm::$to_half(self.to_bits()) })
                    } else {
                        F16x2::from_lanes(self.lanes().map(#[inline(always)] |x| x.conv()))
                    }
                }
            }
        }
        impl CastImpl<[f32; 2]> for $packed {
            #[inline(always)]
            fn cast_into(self) -> [f32; 2] {
                cfg_if::cfg_if! {
                    if #[cfg(clumsy_cuda_cap = "ocp_fp8_conversion")] {self.conv::<F16x2>().conv()}
                    else {self.lanes().map(#[inline(always)] |x|x.to_f32())}
                }
            }
        }
    };
}
fp8_pair!(
    F8E4M3FNx2,
    ff_to_e4m3x2_rn,
    f16x2_to_e4m3x2_rn,
    e4m3x2_to_f16x2_rn,
    e4m3
);
fp8_pair!(F8E5M2x2, ff_to_e5m2x2_rn, f16x2_to_e5m2x2_rn, e5m2x2_to_f16x2_rn, e5m2);

impl CastImpl<F4E2M1FNx2> for [f32; 2] {
    #[inline(always)]
    fn cast_into(self) -> F4E2M1FNx2 {
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda_cap = "fp4_conversion")] {
                F4E2M1FNx2::from_bits(unsafe { clumsy_gpu_intrinsics::nvvm::ff_to_e2m1x2_rn_satfinite(self[1], self[0]) } as u8)
            } else {
                F4E2M1FNx2::from_lanes(self.map(#[inline(always)] |x| x.conv()))
            }
        }
    }
}
impl CastImpl<F16x2> for F4E2M1FNx2 {
    #[inline(always)]
    fn cast_into(self) -> F16x2 {
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda_cap = "fp4_conversion")] {
                F16x2::from_bits(unsafe { clumsy_gpu_intrinsics::nvvm::e2m1x2_to_f16x2_rn(u16::from(self.to_bits())) })
            } else {
                F16x2::from_lanes(self.lanes().map(#[inline(always)] |x| x.conv()))
            }
        }
    }
}
impl CastImpl<[f32; 2]> for F4E2M1FNx2 {
    #[inline(always)]
    fn cast_into(self) -> [f32; 2] {
        self.conv::<F16x2>().conv()
    }
}
impl CastImpl<F4E2M1FNx2> for F16x2 {
    #[inline(always)]
    fn cast_into(self) -> F4E2M1FNx2 {
        self.conv::<[f32; 2]>().conv()
    }
}

macro_rules! quad {
    ($packed:ty, $pair:ty, $word:ty, $pair_bits:literal) => {
        impl CastImpl<$packed> for [f32; 4] {
            #[inline(always)]
            fn cast_into(self) -> $packed {
                let low = [self[0], self[1]].conv::<$pair>().to_bits() as $word;
                let high = [self[2], self[3]].conv::<$pair>().to_bits() as $word;
                <$packed>::from_bits(low | (high << $pair_bits))
            }
        }
        impl CastImpl<[f32; 4]> for $packed {
            #[inline(always)]
            fn cast_into(self) -> [f32; 4] {
                let low = <$pair>::from_bits(self.to_bits() as _).conv::<[f32; 2]>();
                let high = <$pair>::from_bits((self.to_bits() >> $pair_bits) as _).conv::<[f32; 2]>();
                [low[0], low[1], high[0], high[1]]
            }
        }
        impl CastImpl<$packed> for [F16; 4] {
            #[inline(always)]
            fn cast_into(self) -> $packed {
                let low = F16x2::from_lanes([self[0], self[1]]).conv::<$pair>().to_bits() as $word;
                let high = F16x2::from_lanes([self[2], self[3]]).conv::<$pair>().to_bits() as $word;
                <$packed>::from_bits(low | (high << $pair_bits))
            }
        }
        impl CastImpl<[F16; 4]> for $packed {
            #[inline(always)]
            fn cast_into(self) -> [F16; 4] {
                let low = <$pair>::from_bits(self.to_bits() as _).conv::<F16x2>().lanes();
                let high = <$pair>::from_bits((self.to_bits() >> $pair_bits) as _)
                    .conv::<F16x2>()
                    .lanes();
                [low[0], low[1], high[0], high[1]]
            }
        }
    };
}
quad!(F8E4M3FNx4, F8E4M3FNx2, u32, 16);
quad!(F8E5M2x4, F8E5M2x2, u32, 16);
quad!(F4E2M1FNx4, F4E2M1FNx2, u16, 8);

// Explicit pairs not covered by a native whole-word conversion above. Every
// lane calls its existing scalar rule; no wider/narrower lane count is inferred.
macro_rules! lane_casts {
    ($source:ty => $($target:ty),+ $(,)?) => { $(
        impl CastImpl<$target> for $source {
            #[inline(always)]
            fn cast_into(self) -> $target { <$target>::from_lanes(self.lanes().map(#[inline(always)] |x| x.conv())) }
        }
    )+ };
}
lane_casts!(F16x2 => BF16x2);
lane_casts!(BF16x2 => F16x2, F8E4M3FNx2, F8E5M2x2, F4E2M1FNx2);
lane_casts!(F8E4M3FNx2 => BF16x2, F8E5M2x2, F4E2M1FNx2);
lane_casts!(F8E5M2x2 => BF16x2, F8E4M3FNx2, F4E2M1FNx2);
lane_casts!(F4E2M1FNx2 => BF16x2, F8E4M3FNx2, F8E5M2x2);
lane_casts!(F8E4M3FNx4 => F8E5M2x4, F4E2M1FNx4);
lane_casts!(F8E5M2x4 => F8E4M3FNx4, F4E2M1FNx4);
lane_casts!(F4E2M1FNx4 => F8E4M3FNx4, F8E5M2x4);
