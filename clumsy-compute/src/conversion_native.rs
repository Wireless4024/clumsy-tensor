//! Conversion leaves for narrow storage formats. Ordinary F16 and BF16 casts
//! expose Rust `f16` and LLVM `bfloat` to the backend, respectively, except on
//! a shader build, which converts in software (`SOFTWARE`) unless the record
//! being built has native `half` values.
//!
//! Native instruction gates are specific; E2M1 requires Blackwell a targets,
//! not SM90. Scalar outputs retain only the low lane of packed conversion results.
//! Native NVPTX FP8 conversions use the NVVM declarations in clumsy-gpu-intrinsics.
//! Portable FP8 paths use the Binary format codec.
//! <https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt>
use crate::narrow::Binary;

/// Compile-target capability for basic FP16 arithmetic, NOT a runtime query.
/// Conversion-only F16C and Zfhmin are intentionally not included. Arithmetic
/// uses this policy for F16 FMA/add/sub/mul; it does not promise native div/sqrt.
pub const FP16_NATIVE: bool = cfg!(clumsy_half_arithmetic);

/// Whether F16 and BF16 convert through the `Binary` codec rather than the
/// target's `half` and `bfloat` values. Shader integer representations are
/// legalized by the compiler; F64 inputs separately require a Float64 record.
/// The shared codec rounds to nearest, ties to even, on every device.
///
/// F16 alone has a native shader form: a record built for
/// `spirv::Native::Float16` converts unsaturated values to and from F32 with
/// the device's `half`.
const SOFTWARE: bool = cfg!(clumsy_spirv);

/// FP8 E4M3/E5M2 conversion instructions enabled in this device compilation.
/// On NVPTX they need `sm_89` and PTX 8.1; a compilation without either
/// converts the same values in software.
pub const FP8_NATIVE_CONVERSION: bool = cfg!(clumsy_ocp_fp8_conversion);

pub(crate) mod f16 {
    use super::{
        Binary,
        SOFTWARE,
    };
    type Format = Binary<5, 10, 15, 0>;

    /// Whether F32 conversions take the shared codec: on a shader, in
    /// every record but one built for native `half` values.
    #[inline(always)]
    fn software_f32() -> bool {
        #[cfg(clumsy_spirv)]
        return !crate::spirv::native(crate::spirv::Native::Float16);
        #[cfg(not(clumsy_spirv))]
        false
    }

    #[inline(always)]
    pub(crate) fn from_f32(value: f32, saturate: bool) -> u16 {
        if software_f32() || saturate {
            return Format::encode32(value, saturate);
        }
        #[cfg(all(clumsy_hip, feature = "strict-math"))]
        let value = {
            // Strict math keeps F32 rounding before the cast. A mixed FMA can
            // round directly to F16 and its +0 addend can lose -0. Ordinary
            // builds permit this producer/conversion combination.
            // An opaque tied VGPR also avoids arithmetic.fence's illegal scalar
            // result class when a uniform input has a vector-only producer.
            let mut value = value;
            // SAFETY: The comment emits no instruction and the tied register
            // retains every input bit. No memory or stack is accessed.
            unsafe {
                core::arch::asm!(
                    "; F32-to-F16 boundary: {value}",
                    value = inout(vgpr32) value,
                    options(pure, nomem, nostack),
                );
            }
            value
        };
        (value as f16).to_bits()
    }

    #[inline(always)]
    pub(crate) fn to_f32(bits: u16) -> f32 {
        if software_f32() {
            return Format::decode(bits);
        }
        f16::from_bits(bits) as f32
    }

    #[inline(always)]
    pub(crate) fn from_f64(value: f64, saturate: bool) -> u16 {
        if saturate || SOFTWARE {
            return Format::encode64(value, saturate);
        }
        (value as f16).to_bits()
    }
}

pub(crate) mod bf16 {
    use super::{
        Binary,
        SOFTWARE,
    };
    type Format = Binary<8, 7, 127, 0>;
    unsafe extern "C" {
        fn clumsy_bf16_to_f32(bits: u64) -> f32;
        fn clumsy_f32_to_bf16(value: f32) -> u64;
        fn clumsy_f64_to_bf16(value: f64) -> u64;
    }

    #[inline(always)]
    pub(crate) fn from_f32(value: f32, saturate: bool) -> u16 {
        if SOFTWARE || saturate {
            return Format::encode32(value, saturate);
        }
        unsafe { clumsy_f32_to_bf16(value) as u16 }
    }
    #[inline(always)]
    pub(crate) fn to_f32(bits: u16) -> f32 {
        if SOFTWARE {
            return Format::decode(bits);
        }
        unsafe { clumsy_bf16_to_f32(u64::from(bits)) }
    }
    #[inline(always)]
    pub(crate) fn from_f64(value: f64, saturate: bool) -> u16 {
        if saturate || SOFTWARE {
            return Format::encode64(value, saturate);
        }
        unsafe { clumsy_f64_to_bf16(value) as u16 }
    }
}

macro_rules! fp8 {
    ($module:ident, $e:literal, $m:literal, $bias:literal, $kind:literal,
        $encode:ident, $from_half:ident, $to_half:ident, $amd_encode:ident, $amd_decode:ident, $max:literal) => {
        pub(crate) mod $module {
            use super::Binary;
            type Format = Binary<$e, $m, $bias, $kind>;
            #[inline(always)]
            pub(crate) fn from_f32(value: f32, saturate: bool) -> u16 {
                #[cfg(clumsy_hip)]
                if super::FP8_NATIVE_CONVERSION && saturate {return from_pair([value,0.0]) & 255;}
                cfg_if::cfg_if! {
                    if #[cfg(clumsy_cuda_cap = "ocp_fp8_conversion")] {
                        if saturate {
                            let bits = unsafe { clumsy_gpu_intrinsics::nvvm::$encode(0.0, value) };
                            return bits & 255;
                        }
                    }
                }
                Format::encode32(value, saturate)
            }
            #[inline(always)]
            pub(crate) fn from_f64(value: f64, saturate: bool) -> u16 { Format::encode64(value, saturate) }
            #[cfg(clumsy_hip)]
            #[inline(always)]
            pub(crate) fn from_pair(values: [f32; 2]) -> u16 {
                // Clamp infinities as well as finite overflow, independently of
                // MODE.FP16_OVFL. Comparisons leave NaNs and signed zero intact.
                let [low,high]=values.map(#[inline(always)] |value|
                    if value > $max {$max} else if value < -$max {-$max} else {value});
                unsafe {clumsy_gpu_intrinsics::amdgpu::$amd_encode::<0>(low,high,0) as u16}
            }
            #[inline(always)]
            pub(crate) fn to_f16(bits: u8) -> u16 {
                #[cfg(clumsy_hip)]
                if super::FP8_NATIVE_CONVERSION {
                    // FP8 widens exactly to F16; no F32 product needs the arithmetic fence.
                    return (to_f32(u16::from(bits)) as f16).to_bits();
                }
                cfg_if::cfg_if! {
                    if #[cfg(clumsy_cuda_cap = "ocp_fp8_conversion")] {
                        unsafe { clumsy_gpu_intrinsics::nvvm::$to_half(u16::from(bits)) as u16 }
                    } else {
                        super::f16::from_f32(Format::decode(u16::from(bits)), false)
                    }
                }
            }
            #[inline(always)]
            pub(crate) fn from_f16(bits: u16) -> u8 {
                cfg_if::cfg_if! {
                    if #[cfg(clumsy_cuda_cap = "ocp_fp8_conversion")] {
                        unsafe { clumsy_gpu_intrinsics::nvvm::$from_half(u32::from(bits)) as u8 }
                    } else {
                        from_f32(super::f16::to_f32(bits), true) as u8
                    }
                }
            }
            #[inline(always)]
            pub(crate) fn to_f32(bits: u16) -> f32 {
                #[cfg(clumsy_hip)]
                if super::FP8_NATIVE_CONVERSION {return unsafe {clumsy_gpu_intrinsics::amdgpu::$amd_decode::<0>(u32::from(bits))};}
                cfg_if::cfg_if! {
                    if #[cfg(clumsy_cuda_cap = "ocp_fp8_conversion")] {
                        super::f16::to_f32(to_f16(bits as u8))
                    } else {
                        Format::decode(bits)
                    }
                }
            }
        }
    };
}
fp8!(
    e4m3,
    4,
    3,
    7,
    1,
    ff_to_e4m3x2_rn,
    f16x2_to_e4m3x2_rn,
    e4m3x2_to_f16x2_rn,
    cvt_pk_fp8_f32,
    cvt_f32_fp8,
    448.0
);
fp8!(
    e5m2,
    5,
    2,
    15,
    0,
    ff_to_e5m2x2_rn,
    f16x2_to_e5m2x2_rn,
    e5m2x2_to_f16x2_rn,
    cvt_pk_bf8_f32,
    cvt_f32_bf8,
    57344.0
);
