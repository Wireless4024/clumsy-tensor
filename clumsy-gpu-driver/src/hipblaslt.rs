//! Optional hipBLASLt GEMM. Each handle and workspace belongs to one HIP stream.
pub use crate::blaslt::supports_layout;
use crate::blaslt::{
    Key,
    Scale,
    Types,
};
use crate::{
    Error,
    Result,
    sys::hipblaslt as sys,
};
use clumsy_compute::{
    DType,
    nn::GemmMode,
};
use core::mem::size_of_val;
type RawHandle = sys::hipblasLtHandle_t;
type RawDescriptor = sys::hipblasLtMatmulDesc_t;
type RawLayout = sys::hipblasLtMatrixLayout_t;
type RawPreference = sys::hipblasLtMatmulPreference_t;
type Algorithm = sys::hipblasLtMatmulAlgo_t;
type Heuristic = sys::hipblasLtMatmulHeuristicResult_t;
const SUCCESS: sys::hipblasStatus_t = sys::hipblasStatus_t_HIPBLAS_STATUS_SUCCESS;
// Normalize native enums from either checked-in or SDK-generated bindings.
#[allow(clippy::unnecessary_cast)]
fn check(code: sys::hipblasStatus_t) -> Result<()> {
    if code == SUCCESS {
        Ok(())
    } else {
        Err(Error::Native {
            api: crate::NativeApi::BlasLt(clumsy_compute::launch::Backend::Hip),
            code: code as u32,
        })
    }
}
fn unsupported(code: sys::hipblasStatus_t) -> bool {
    code == sys::hipblasStatus_t_HIPBLAS_STATUS_NOT_SUPPORTED
        || code == sys::hipblasStatus_t_HIPBLAS_STATUS_ARCH_MISMATCH
}
fn supports_scaled_fp8(context: &crate::hip::Context) -> Result<bool> {
    let gfx = context.gfx_arch()?;
    // gfx942 accepts FNUZ encodings; its values cannot consume standard FP8 bits.
    Ok(gfx == "gfx950" || gfx.starts_with("gfx12"))
}
// Shared BLAS descriptors use u32 independently of the SDK's native enum types.
#[allow(clippy::unnecessary_cast)]
fn types(key: &Key) -> Option<Types> {
    use sys::*;
    // Biased BF16 uses the shared compute kernel until this epilogue is qualified.
    if key.bias_alignment.is_some() {
        return None;
    }
    // This API has no pointer-alignment preference. Keep unaligned views on
    // the custom path instead of passing an unqualified vector-load alignment.
    if key.alignment.into_iter().any(|x| x < 16) {
        return None;
    }
    let input = match key.mode {
        GemmMode::F32 | GemmMode::Tf32 => hipDataType_HIP_R_32F,
        GemmMode::F16F32 => hipDataType_HIP_R_16F,
        GemmMode::BF16F32 => hipDataType_HIP_R_16BF,
        GemmMode::FP8F32 => match key.dtype {
            DType::F8E4M3FN => hipDataType_HIP_R_8F_E4M3,
            DType::F8E5M2 => hipDataType_HIP_R_8F_E5M2,
            _ => return None,
        },
        // Exact half accumulation and gfx1201 FP64 Lt are not qualified.
        _ => return None,
    };
    // TF32 is permission, not a requirement. Full FP32 remains valid on AMD.
    // Standard gfx12 FP8 encodings are distinct from gfx942 FNUZ storage.
    let output = if key.scaled {
        match key.output_dtype {
            DType::F32 => hipDataType_HIP_R_32F,
            DType::F16 => hipDataType_HIP_R_16F,
            DType::BF16 => hipDataType_HIP_R_16BF,
            _ => return None,
        }
    } else {
        input
    };
    Some(Types {
        input: input as u32,
        output: output as u32,
        c: output as u32,
        compute: hipblasComputeType_t_HIPBLAS_COMPUTE_32F as u32,
        scale: hipDataType_HIP_R_32F as u32,
        scalar: Scale::Single,
    })
}
unsafe fn configure_bias(_: &sys::Api, _: RawDescriptor, _: *const core::ffi::c_void) -> Result<bool> {
    Ok(false)
}
unsafe fn configure(
    library: &sys::Api,
    descriptor: RawDescriptor,
    preference: RawPreference,
    key: &Key,
    scale: *const f32,
    input_scales: Option<[*const f32; 2]>,
) -> Result<()> {
    use sys::*;
    for (attribute, transposed) in [
        (
            hipblasLtMatmulDescAttributes_t_HIPBLASLT_MATMUL_DESC_TRANSA,
            key.a.transposed,
        ),
        (
            hipblasLtMatmulDescAttributes_t_HIPBLASLT_MATMUL_DESC_TRANSB,
            key.b.transposed,
        ),
    ] {
        let value = if transposed {
            hipblasOperation_t_HIPBLAS_OP_T
        } else {
            hipblasOperation_t_HIPBLAS_OP_N
        };
        unsafe {
            check(library.hipblasLtMatmulDescSetAttribute(
                descriptor,
                attribute,
                (&value as *const hipblasOperation_t).cast(),
                size_of_val(&value),
            ))?;
        }
    }
    if key.dtype.size_in_bytes() == 1 {
        let [lhs, rhs] = input_scales.unwrap_or([scale; 2]);
        unsafe { configure_input_scales(library, descriptor, lhs, rhs)? };
        if !key.scaled {
            unsafe {
                check(library.hipblasLtMatmulDescSetAttribute(
                    descriptor,
                    hipblasLtMatmulDescAttributes_t_HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                    (&scale as *const *const f32).cast(),
                    size_of_val(&scale),
                ))?;
            }
        }
    }
    let budget = crate::blaslt::WORKSPACE_LIMIT as u64;
    unsafe {
        check(library.hipblasLtMatmulPreferenceSetAttribute(
            preference,
            hipblasLtMatmulPreferenceAttributes_t_HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            (&budget as *const u64).cast(),
            size_of_val(&budget),
        ))?;
    }
    Ok(())
}
unsafe fn configure_input_scales(
    library: &sys::Api,
    descriptor: RawDescriptor,
    lhs: *const f32,
    rhs: *const f32,
) -> Result<()> {
    use sys::*;
    for (attribute, scale) in [
        (
            hipblasLtMatmulDescAttributes_t_HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            rhs,
        ),
        (
            hipblasLtMatmulDescAttributes_t_HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            lhs,
        ),
    ] {
        unsafe {
            check(library.hipblasLtMatmulDescSetAttribute(
                descriptor,
                attribute,
                (&scale as *const *const f32).cast(),
                size_of_val(&scale),
            ))?;
        }
    }
    Ok(())
}
unsafe fn accept(_: &sys::Api, _: &Algorithm, _: &Key) -> Result<bool> {
    Ok(true)
}
crate::blaslt::implementation!(
    crate::hip::Hip,
    hipblasLtCreate,
    hipblasLtDestroy,
    hipblasLtMatmulDescCreate,
    hipblasLtMatmulDescDestroy,
    hipblasLtMatrixLayoutCreate,
    hipblasLtMatrixLayoutDestroy,
    hipblasLtMatrixLayoutSetAttribute,
    hipblasLtMatrixLayoutAttribute_t_HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
    hipblasLtMatrixLayoutAttribute_t_HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
    hipblasLtMatmulPreferenceCreate,
    hipblasLtMatmulPreferenceDestroy,
    hipblasLtMatmulAlgoGetHeuristic,
    hipblasLtMatmul
);
