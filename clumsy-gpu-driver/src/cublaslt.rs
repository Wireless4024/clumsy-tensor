//! Optional cuBLASLt GEMM over the caller's existing CUDA stream.
//! Precision policy is explicit; unavailable exact variants return to custom GEMM.
pub use crate::blaslt::supports_layout;
use crate::blaslt::{
    Key,
    Scale,
    Types,
};
use crate::{
    Error,
    Result,
    sys::cublaslt as sys,
};
use clumsy_compute::{
    DType,
    nn::GemmMode,
};
use core::{
    ffi::c_void,
    mem::size_of_val,
};
type RawHandle = sys::cublasLtHandle_t;
type RawDescriptor = sys::cublasLtMatmulDesc_t;
type RawLayout = sys::cublasLtMatrixLayout_t;
type RawPreference = sys::cublasLtMatmulPreference_t;
type Algorithm = sys::cublasLtMatmulAlgo_t;
type Heuristic = sys::cublasLtMatmulHeuristicResult_t;
const SUCCESS: sys::cublasStatus_t = sys::cublasStatus_t_CUBLAS_STATUS_SUCCESS;
// Normalize the generated enum aliases, which are unsigned on Linux and signed on MSVC.
#[allow(clippy::unnecessary_cast)]
fn check(code: sys::cublasStatus_t) -> Result<()> {
    if code == SUCCESS {
        Ok(())
    } else {
        Err(Error::Native {
            api: crate::NativeApi::BlasLt(clumsy_compute::launch::Backend::Cuda),
            code: code as u32,
        })
    }
}
fn unsupported(code: sys::cublasStatus_t) -> bool {
    code == sys::cublasStatus_t_CUBLAS_STATUS_NOT_SUPPORTED || code == sys::cublasStatus_t_CUBLAS_STATUS_ARCH_MISMATCH
}
fn supports_scaled_fp8(context: &crate::cuda::Context) -> Result<bool> {
    Ok(context.gpu().compute_capability >= (8, 9))
}
// Shared BLAS descriptors use u32 independently of the SDK's native enum types.
#[allow(clippy::unnecessary_cast)]
fn types(key: &Key) -> Option<Types> {
    use sys::*;
    let (input, compute, scale, scalar) = match key.mode {
        GemmMode::F32 => (
            cudaDataType_t_CUDA_R_32F,
            cublasComputeType_t_CUBLAS_COMPUTE_32F_PEDANTIC,
            cudaDataType_t_CUDA_R_32F,
            Scale::Single,
        ),
        GemmMode::Tf32 => (
            cudaDataType_t_CUDA_R_32F,
            cublasComputeType_t_CUBLAS_COMPUTE_32F_FAST_TF32,
            cudaDataType_t_CUDA_R_32F,
            Scale::Single,
        ),
        GemmMode::F64 => (
            cudaDataType_t_CUDA_R_64F,
            cublasComputeType_t_CUBLAS_COMPUTE_64F_PEDANTIC,
            cudaDataType_t_CUDA_R_64F,
            Scale::Double,
        ),
        GemmMode::F16F32 => (
            cudaDataType_t_CUDA_R_16F,
            cublasComputeType_t_CUBLAS_COMPUTE_32F,
            cudaDataType_t_CUDA_R_32F,
            Scale::Single,
        ),
        GemmMode::F16F16 => (
            cudaDataType_t_CUDA_R_16F,
            cublasComputeType_t_CUBLAS_COMPUTE_16F,
            cudaDataType_t_CUDA_R_16F,
            Scale::Half,
        ),
        GemmMode::BF16F32 => (
            cudaDataType_t_CUDA_R_16BF,
            cublasComputeType_t_CUBLAS_COMPUTE_32F,
            cudaDataType_t_CUDA_R_32F,
            Scale::Single,
        ),
        GemmMode::FP8F32
            if key.dtype == DType::F8E4M3FN
                && key.a.transposed
                && !key.b.transposed
                && key.alignment.into_iter().all(|x| x >= 16)
                && key.shape.into_iter().all(|x| x % 16 == 0)
                && key.a.ld % 16 == 0
                && key.b.ld % 16 == 0 =>
        {
            (
                cudaDataType_t_CUDA_R_8F_E4M3,
                cublasComputeType_t_CUBLAS_COMPUTE_32F,
                cudaDataType_t_CUDA_R_32F,
                Scale::Single,
            )
        }
        _ => return None,
    };
    let output = if key.scaled {
        match key.output_dtype {
            DType::F32 => cudaDataType_t_CUDA_R_32F,
            DType::F16 => cudaDataType_t_CUDA_R_16F,
            DType::BF16 => cudaDataType_t_CUDA_R_16BF,
            _ => return None,
        }
    } else {
        input
    };
    let c = if key.dtype == DType::F8E4M3FN && !key.scaled {
        cudaDataType_t_CUDA_R_16F
    } else {
        output
    };
    Some(Types {
        input: input as u32,
        output: output as u32,
        c: c as u32,
        compute: compute as u32,
        scale: scale as u32,
        scalar,
    })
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
            cublasLtMatmulDescAttributes_t_CUBLASLT_MATMUL_DESC_TRANSA,
            key.a.transposed,
        ),
        (
            cublasLtMatmulDescAttributes_t_CUBLASLT_MATMUL_DESC_TRANSB,
            key.b.transposed,
        ),
    ] {
        let value = if transposed {
            cublasOperation_t_CUBLAS_OP_T
        } else {
            cublasOperation_t_CUBLAS_OP_N
        };
        unsafe {
            check(library.cublasLtMatmulDescSetAttribute(
                descriptor,
                attribute,
                (&value as *const cublasOperation_t).cast(),
                size_of_val(&value),
            ))?;
        }
    }
    if key.dtype == DType::F8E4M3FN {
        let [lhs, rhs] = input_scales.unwrap_or([scale; 2]);
        unsafe { configure_input_scales(library, descriptor, lhs, rhs)? };
        // A D scale is valid only when D itself has FP8 storage.
        if !key.scaled {
            unsafe {
                check(library.cublasLtMatmulDescSetAttribute(
                    descriptor,
                    cublasLtMatmulDescAttributes_t_CUBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                    (&scale as *const *const f32).cast(),
                    size_of_val(&scale),
                ))?;
            }
        }
        // Keep FAST_ACCUM disabled: it is a promotion policy, not an FP16 accumulator.
    }
    let budget = crate::blaslt::WORKSPACE_LIMIT as u64;
    unsafe {
        check(library.cublasLtMatmulPreferenceSetAttribute(
            preference,
            cublasLtMatmulPreferenceAttributes_t_CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            (&budget as *const u64).cast(),
            size_of_val(&budget),
        ))?;
    }
    for (attribute, value) in [
        (
            cublasLtMatmulPreferenceAttributes_t_CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
            key.alignment[0],
        ),
        (
            cublasLtMatmulPreferenceAttributes_t_CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
            key.alignment[1],
        ),
        (
            cublasLtMatmulPreferenceAttributes_t_CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
            if key.dtype == DType::F8E4M3FN && !key.scaled {
                256
            } else {
                key.alignment[2]
            },
        ),
        (
            cublasLtMatmulPreferenceAttributes_t_CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
            key.alignment[2],
        ),
    ] {
        unsafe {
            check(library.cublasLtMatmulPreferenceSetAttribute(
                preference,
                attribute,
                (&value as *const u32).cast(),
                size_of_val(&value),
            ))?;
        }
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
    // The row-major product is represented as D^T = rhs^T * lhs^T.
    for (attribute, scale) in [
        (cublasLtMatmulDescAttributes_t_CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, rhs),
        (cublasLtMatmulDescAttributes_t_CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, lhs),
    ] {
        unsafe {
            check(library.cublasLtMatmulDescSetAttribute(
                descriptor,
                attribute,
                (&scale as *const *const f32).cast(),
                size_of_val(&scale),
            ))?;
        }
    }
    Ok(())
}
unsafe fn configure_bias(library: &sys::Api, descriptor: RawDescriptor, bias: *const c_void) -> Result<bool> {
    use sys::*;
    let epilogue = cublasLtEpilogue_t_CUBLASLT_EPILOGUE_BIAS;
    let dtype = cudaDataType_t_CUDA_R_16BF;
    for (attribute, value, size) in [
        (
            cublasLtMatmulDescAttributes_t_CUBLASLT_MATMUL_DESC_EPILOGUE,
            (&epilogue as *const cublasLtEpilogue_t).cast::<c_void>(),
            size_of_val(&epilogue),
        ),
        (
            cublasLtMatmulDescAttributes_t_CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
            (&dtype as *const cudaDataType_t).cast::<c_void>(),
            size_of_val(&dtype),
        ),
        (
            cublasLtMatmulDescAttributes_t_CUBLASLT_MATMUL_DESC_BIAS_POINTER,
            (&bias as *const *const c_void).cast::<c_void>(),
            size_of_val(&bias),
        ),
    ] {
        let status = unsafe { library.cublasLtMatmulDescSetAttribute(descriptor, attribute, value, size) };
        if unsupported(status) {
            return Ok(false);
        }
        check(status)?;
    }
    Ok(true)
}
unsafe fn accept(library: &sys::Api, algorithm: &Algorithm, key: &Key) -> Result<bool> {
    use sys::*;
    let mut flags = 0u64;
    let mut written = 0;
    unsafe {
        check(library.cublasLtMatmulAlgoCapGetAttribute(
            algorithm,
            cublasLtMatmulAlgoCapAttributes_t_CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
            (&mut flags as *mut u64).cast(),
            size_of_val(&flags),
            &mut written,
        ))?;
    }
    if written != size_of_val(&flags) {
        return Err(Error::Invalid("cuBLASLt numerical flags size mismatch"));
    }
    let accumulator = match key.mode {
        GemmMode::F16F16 => CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_16F,
        GemmMode::F64 => CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_64F,
        _ => CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F,
    } as u64;
    if flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK as u64 != accumulator {
        return Ok(false);
    }
    let mut split = 0u32;
    unsafe {
        check(library.cublasLtMatmulAlgoConfigGetAttribute(
            algorithm,
            cublasLtMatmulAlgoConfigAttributes_t_CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
            (&mut split as *mut u32).cast(),
            size_of_val(&split),
            &mut written,
        ))?;
    }
    if written != size_of_val(&split) {
        return Err(Error::Invalid("cuBLASLt split-K attribute size mismatch"));
    }
    // BF16 follows ATen's default permission for output-precision split-K:
    // partial matrix products accumulate in F32, then may round through BF16.
    // F32 also keeps the vendor's preferred reduction rather than forcing an unsplit fold.
    Ok(split <= 1 || matches!(key.mode, GemmMode::F32 | GemmMode::BF16F32))
}
crate::blaslt::implementation!(
    crate::cuda::Cuda,
    cublasLtCreate,
    cublasLtDestroy,
    cublasLtMatmulDescCreate,
    cublasLtMatmulDescDestroy,
    cublasLtMatrixLayoutCreate,
    cublasLtMatrixLayoutDestroy,
    cublasLtMatrixLayoutSetAttribute,
    cublasLtMatrixLayoutAttribute_t_CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
    cublasLtMatrixLayoutAttribute_t_CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
    cublasLtMatmulPreferenceCreate,
    cublasLtMatmulPreferenceDestroy,
    cublasLtMatmulAlgoGetHeuristic,
    cublasLtMatmul
);

/// Compatibility adapter for the earlier strict full-F32 driver entry point.
#[derive(Clone, Copy, Debug)]
pub struct F32Matmul {
    pub lhs: *const f32,
    pub rhs: *const f32,
    pub output: *mut f32,
    pub shape: [u64; 3],
    pub lhs_strides: [u64; 2],
    pub rhs_strides: [u64; 2],
}
impl Handle {
    /// # Safety
    /// The same matrix and stream lifetime contract as Handle::matmul.
    pub unsafe fn matmul_f32(&mut self, args: &F32Matmul) -> Result<()> {
        let [m, n, k] = args.shape;
        if m == 0 || n == 0 {
            return Ok(());
        }
        if k == 0 {
            let len = m
                .checked_mul(n)
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&x| x <= isize::MAX as usize / 4)
                .ok_or(Error::Invalid("cuBLASLt output extent overflow"))?;
            self.stream.context().bind_to_thread()?;
            unsafe {
                crate::cuda::check(self.stream.context().api().cuMemsetD32Async(
                    args.output as u64,
                    0,
                    len,
                    self.stream.raw(),
                ))?;
            }
            return Ok(());
        }
        let args = crate::blaslt::Matmul {
            lhs: args.lhs.cast::<c_void>(),
            rhs: args.rhs.cast(),
            output: args.output.cast(),
            dtype: DType::F32,
            operation: clumsy_compute::nn::Gemm::default(),
            shape: args.shape,
            lhs_strides: args.lhs_strides,
            rhs_strides: args.rhs_strides,
            batch_count: 1,
            batch_strides: [0; 2],
        };
        if unsafe { self.matmul(&args)? } {
            Ok(())
        } else {
            Err(Error::Unsupported("cuBLASLt has no matching full-F32 algorithm"))
        }
    }
}
