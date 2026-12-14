// Selected x86-64 host ABI for Linux and Windows. SDK provenance and verification: ../../../README.md; notices:
// ../../../THIRD_PARTY_NOTICES.md. Keep implementation code out of this file; vendor-header selects fresh SDK bindings.

pub type hipblasStatus_t = core::ffi::c_uint;
pub type hipblasOperation_t = core::ffi::c_uint;
pub type hipblasComputeType_t = core::ffi::c_uint;
pub type hipStream_t = *mut ihipStream_t;
pub type hipDataType = core::ffi::c_uint;
pub type hipblasLtMatrixLayoutAttribute_t = core::ffi::c_uint;
pub type hipblasLtMatmulDescAttributes_t = core::ffi::c_uint;
pub type hipblasLtMatmulPreferenceAttributes_t = core::ffi::c_uint;
pub type hipblasLtHandle_t = *mut core::ffi::c_void;
pub type hipblasLtMatmulDesc_t = *mut hipblasLtMatmulDescOpaque_t;
pub type hipblasLtMatrixLayout_t = *mut hipblasLtMatrixLayoutOpaque_t;
pub type hipblasLtMatmulPreference_t = *mut hipblasLtMatmulPreferenceOpaque_t;
pub type hipblasLtMatmulAlgo_t = _hipblasLtMatmulAlgo_t;
pub type hipblasLtMatmulHeuristicResult_t = _hipblasLtMatmulHeuristicResult_t;

#[repr(C)]
#[derive(Debug)]
pub struct ihipStream_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct hipblasLtMatmulDescOpaque_t {
    pub data: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct hipblasLtMatrixLayoutOpaque_t {
    pub data: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct hipblasLtMatmulPreferenceOpaque_t {
    pub data: [u64; 5],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct _hipblasLtMatmulAlgo_t {
    pub data: [u8; 16],
    pub max_workspace_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct _hipblasLtMatmulHeuristicResult_t {
    pub algo: hipblasLtMatmulAlgo_t,
    pub workspaceSize: usize,
    pub state: hipblasStatus_t,
    pub wavesCount: f32,
    pub reserved: [core::ffi::c_int; 4],
}

pub const hipblasStatus_t_HIPBLAS_STATUS_SUCCESS: hipblasStatus_t = 0;
pub const hipblasStatus_t_HIPBLAS_STATUS_NOT_SUPPORTED: hipblasStatus_t = 7;
pub const hipblasStatus_t_HIPBLAS_STATUS_ARCH_MISMATCH: hipblasStatus_t = 8;
pub const hipblasOperation_t_HIPBLAS_OP_N: hipblasOperation_t = 111;
pub const hipblasOperation_t_HIPBLAS_OP_T: hipblasOperation_t = 112;
pub const hipblasComputeType_t_HIPBLAS_COMPUTE_32F: hipblasComputeType_t = 2;
pub const hipDataType_HIP_R_32F: hipDataType = 0;
pub const hipDataType_HIP_R_16F: hipDataType = 2;
pub const hipDataType_HIP_R_16BF: hipDataType = 14;
pub const hipDataType_HIP_R_8F_E4M3: hipDataType = 28;
pub const hipDataType_HIP_R_8F_E5M2: hipDataType = 29;
pub const hipblasLtMatrixLayoutAttribute_t_HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT: hipblasLtMatrixLayoutAttribute_t = 0;
pub const hipblasLtMatrixLayoutAttribute_t_HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET:
    hipblasLtMatrixLayoutAttribute_t = 1;
pub const hipblasLtMatmulDescAttributes_t_HIPBLASLT_MATMUL_DESC_TRANSA: hipblasLtMatmulDescAttributes_t = 0;
pub const hipblasLtMatmulDescAttributes_t_HIPBLASLT_MATMUL_DESC_TRANSB: hipblasLtMatmulDescAttributes_t = 1;
pub const hipblasLtMatmulDescAttributes_t_HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER: hipblasLtMatmulDescAttributes_t = 5;
pub const hipblasLtMatmulDescAttributes_t_HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER: hipblasLtMatmulDescAttributes_t = 6;
pub const hipblasLtMatmulDescAttributes_t_HIPBLASLT_MATMUL_DESC_D_SCALE_POINTER: hipblasLtMatmulDescAttributes_t = 8;
pub const hipblasLtMatmulPreferenceAttributes_t_HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES:
    hipblasLtMatmulPreferenceAttributes_t = 1;

pub const hipblasStatus_t_HIPBLAS_STATUS_NOT_INITIALIZED: hipblasStatus_t = 1;
pub const hipblasStatus_t_HIPBLAS_STATUS_ALLOC_FAILED: hipblasStatus_t = 2;
pub const hipblasStatus_t_HIPBLAS_STATUS_INVALID_VALUE: hipblasStatus_t = 3;
pub const hipblasStatus_t_HIPBLAS_STATUS_MAPPING_ERROR: hipblasStatus_t = 4;
pub const hipblasStatus_t_HIPBLAS_STATUS_EXECUTION_FAILED: hipblasStatus_t = 5;
pub const hipblasStatus_t_HIPBLAS_STATUS_INTERNAL_ERROR: hipblasStatus_t = 6;
pub const hipblasStatus_t_HIPBLAS_STATUS_HANDLE_IS_NULLPTR: hipblasStatus_t = 9;
pub const hipblasStatus_t_HIPBLAS_STATUS_INVALID_ENUM: hipblasStatus_t = 10;
pub const hipblasStatus_t_HIPBLAS_STATUS_UNKNOWN: hipblasStatus_t = 11;

include!("hipblaslt_functions.rs");
