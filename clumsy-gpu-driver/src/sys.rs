//! Selected ABI subsets, or installed SDK bindings with `vendor-header`.
//! cuBLASLt is the exception: its bindings always come from the installed SDK header.
//! Core HIP loads libamdhip64; optional math libraries load lazily. No compiler library is required.
//! Both symbol-table implementations resolve every selected function before use. The
//! selected CUDA table marks the two an older driver may lack; `sys/abi.rs` gives the rules.

#[cfg(all(any(feature = "cuda", feature = "hip"), not(feature = "vendor-header")))]
#[macro_use]
#[path = "sys/abi.rs"]
mod selected_abi;

#[cfg(all(feature = "hip", target_os = "linux"))]
pub(crate) mod rocr;

/// Origin of the CUDA, HIP and hipBLASLt bindings; this is not the loaded runtime version.
/// cuBLASLt bindings are generated from the SDK header in every build.
pub const BINDING_SOURCE: &str = if cfg!(feature = "vendor-header") {
    "vendor-header"
} else {
    "preselected"
};

use alloc::string::String;
#[cfg(any(feature = "hip", feature = "cuda"))]
use alloc::{
    format,
    vec::Vec,
};
#[cfg(any(feature = "hip", feature = "cuda"))]
use std::{
    ffi::OsString,
    path::PathBuf,
    sync::OnceLock,
};
#[derive(Clone, Debug, thiserror::Error)]
#[error("{0}")]
pub struct LoadError(String);

// Formatting must not load a new library or initialize a device. Native failures
// normally already have a cached API; manually constructed errors keep the code.
pub(crate) fn native_error_detail(api: crate::NativeApi, code: u32) -> String {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    use crate::NativeApi;
    #[cfg(any(feature = "cuda", feature = "hip"))]
    use clumsy_compute::launch::Backend;
    let _ = (api, code);
    #[cfg(feature = "cuda")]
    if api == NativeApi::Driver(Backend::Cuda)
        && let Some(api) = cuda::cached_api()
    {
        let mut name = core::ptr::null();
        let mut description = core::ptr::null();
        unsafe {
            let _ = api.cuGetErrorName(code as _, &mut name);
            let _ = api.cuGetErrorString(code as _, &mut description);
        }
        let name = if name.is_null() {
            None
        } else {
            Some(unsafe { core::ffi::CStr::from_ptr(name) }.to_string_lossy())
        };
        let description = if description.is_null() {
            None
        } else {
            Some(unsafe { core::ffi::CStr::from_ptr(description) }.to_string_lossy())
        };
        return match (name, description) {
            (Some(name), Some(description)) => format!(": {name}: {description}"),
            (Some(text), None) | (None, Some(text)) => format!(": {text}"),
            _ => String::new(),
        };
    }
    #[cfg(feature = "hip")]
    if api == NativeApi::Driver(Backend::Hip)
        && let Some(api) = hip::cached_api()
    {
        let text = unsafe { api.hipGetErrorString(code as _) };
        if !text.is_null() {
            return format!(": {}", unsafe { core::ffi::CStr::from_ptr(text) }.to_string_lossy());
        }
    }
    #[cfg(feature = "cublaslt")]
    if api == NativeApi::BlasLt(Backend::Cuda) {
        let name = match code as cublaslt::cublasStatus_t {
            cublaslt::cublasStatus_t_CUBLAS_STATUS_SUCCESS => "CUBLAS_STATUS_SUCCESS",
            cublaslt::cublasStatus_t_CUBLAS_STATUS_NOT_INITIALIZED => "CUBLAS_STATUS_NOT_INITIALIZED",
            cublaslt::cublasStatus_t_CUBLAS_STATUS_ALLOC_FAILED => "CUBLAS_STATUS_ALLOC_FAILED",
            cublaslt::cublasStatus_t_CUBLAS_STATUS_INVALID_VALUE => "CUBLAS_STATUS_INVALID_VALUE",
            cublaslt::cublasStatus_t_CUBLAS_STATUS_ARCH_MISMATCH => "CUBLAS_STATUS_ARCH_MISMATCH",
            cublaslt::cublasStatus_t_CUBLAS_STATUS_MAPPING_ERROR => "CUBLAS_STATUS_MAPPING_ERROR",
            cublaslt::cublasStatus_t_CUBLAS_STATUS_EXECUTION_FAILED => "CUBLAS_STATUS_EXECUTION_FAILED",
            cublaslt::cublasStatus_t_CUBLAS_STATUS_INTERNAL_ERROR => "CUBLAS_STATUS_INTERNAL_ERROR",
            cublaslt::cublasStatus_t_CUBLAS_STATUS_NOT_SUPPORTED => "CUBLAS_STATUS_NOT_SUPPORTED",
            cublaslt::cublasStatus_t_CUBLAS_STATUS_LICENSE_ERROR => "CUBLAS_STATUS_LICENSE_ERROR",
            _ => "unknown status",
        };
        return format!(": {name}");
    }
    #[cfg(feature = "hipblaslt")]
    if api == NativeApi::BlasLt(Backend::Hip) {
        let name = match code as hipblaslt::hipblasStatus_t {
            hipblaslt::hipblasStatus_t_HIPBLAS_STATUS_SUCCESS => "HIPBLAS_STATUS_SUCCESS",
            hipblaslt::hipblasStatus_t_HIPBLAS_STATUS_NOT_INITIALIZED => "HIPBLAS_STATUS_NOT_INITIALIZED",
            hipblaslt::hipblasStatus_t_HIPBLAS_STATUS_ALLOC_FAILED => "HIPBLAS_STATUS_ALLOC_FAILED",
            hipblaslt::hipblasStatus_t_HIPBLAS_STATUS_INVALID_VALUE => "HIPBLAS_STATUS_INVALID_VALUE",
            hipblaslt::hipblasStatus_t_HIPBLAS_STATUS_MAPPING_ERROR => "HIPBLAS_STATUS_MAPPING_ERROR",
            hipblaslt::hipblasStatus_t_HIPBLAS_STATUS_EXECUTION_FAILED => "HIPBLAS_STATUS_EXECUTION_FAILED",
            hipblaslt::hipblasStatus_t_HIPBLAS_STATUS_INTERNAL_ERROR => "HIPBLAS_STATUS_INTERNAL_ERROR",
            hipblaslt::hipblasStatus_t_HIPBLAS_STATUS_NOT_SUPPORTED => "HIPBLAS_STATUS_NOT_SUPPORTED",
            hipblaslt::hipblasStatus_t_HIPBLAS_STATUS_ARCH_MISMATCH => "HIPBLAS_STATUS_ARCH_MISMATCH",
            hipblaslt::hipblasStatus_t_HIPBLAS_STATUS_HANDLE_IS_NULLPTR => "HIPBLAS_STATUS_HANDLE_IS_NULLPTR",
            hipblaslt::hipblasStatus_t_HIPBLAS_STATUS_INVALID_ENUM => "HIPBLAS_STATUS_INVALID_ENUM",
            hipblaslt::hipblasStatus_t_HIPBLAS_STATUS_UNKNOWN => "HIPBLAS_STATUS_UNKNOWN",
            _ => "unknown status",
        };
        return format!(": {name}");
    }
    String::new()
}

#[cfg(any(feature = "hip", feature = "cuda"))]
fn is_missing_symbol(error: &libloading::Error) -> bool {
    matches!(
        error,
        libloading::Error::DlSym { .. }
            | libloading::Error::DlSymUnknown
            | libloading::Error::GetProcAddress { .. }
            | libloading::Error::GetProcAddressUnknown
    )
}

#[cfg(any(feature = "hip", feature = "cuda"))]
pub(crate) fn loader_detail(error: &libloading::Error) -> String {
    if let Some(source) = std::error::Error::source(error) {
        return format!("{error}: {source}");
    }
    format!("{error}")
}

#[cfg(any(feature = "hip", feature = "cuda"))]
fn load<T>(
    override_name: &str,
    roots: &[&str],
    fallback: Option<&str>,
    names: &[&str],
    open: impl Fn(&OsString) -> Result<T, libloading::Error>,
) -> Result<T, LoadError> {
    if let Some(path) = std::env::var_os(override_name) {
        return open(&path).map_err(|e| {
            setup_error(
                override_name,
                names,
                is_missing_symbol(&e),
                format!(
                    "Explicit {override_name}={path:?}: {}\nDefault paths were not searched.",
                    loader_detail(&e)
                ),
            )
        });
    }
    #[cfg(feature = "vendor-library")]
    if let Some(selected) = crate::vendor::library(override_name) {
        let path = selected.map_err(LoadError)?;
        return open(&path.as_os_str().to_os_string()).map_err(|e|setup_error(override_name,names,
            is_missing_symbol(&e),
            format!("Selected vendor-library runtime {}: {}\nOther SDKs and system paths were not searched. Relocate the complete bundle with CLUMSY_VENDOR_ROOT.",path.display(),loader_detail(&e))));
    }
    let paths = roots
        .iter()
        .filter_map(std::env::var_os)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .chain(fallback.filter(|_| !cfg!(windows)).map(PathBuf::from))
        .flat_map(|p| {
            if cfg!(windows) {
                [p.join("bin"), p.join("bin/x64"), p]
            } else {
                [p.join("lib"), p.join("lib64"), p]
            }
        })
        .flat_map(|p| names.iter().map(move |n| p.join(n).into_os_string()))
        .chain(names.iter().map(OsString::from));
    let mut failures = Vec::new();
    let mut missing_symbol = false;
    for path in paths {
        match open(&path) {
            Ok(api) => return Ok(api),
            Err(e) => {
                missing_symbol |= is_missing_symbol(&e);
                failures.push(format!("{path:?}: {}", loader_detail(&e)));
            }
        }
    }
    Err(setup_error(override_name, names, missing_symbol, failures.join("\n")))
}

#[cfg(any(feature = "hip", feature = "cuda"))]
fn setup_error(variable: &str, names: &[&str], missing_symbol: bool, details: String) -> LoadError {
    let (component, install) = match variable {
        "CLUMSY_CUDA_LIBRARY" => (
            "NVIDIA CUDA driver",
            "https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/latest/index.html",
        ),
        "CLUMSY_HIP_LIBRARY" => (
            "AMD HIP runtime",
            "https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.4/install/install-methods/package-manager-index.html",
        ),
        "CLUMSY_CUBLASLT_LIBRARY" => (
            "NVIDIA cuBLASLt runtime",
            "https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#tarball-and-zip-archive-deliverables",
        ),
        "CLUMSY_HIPBLASLT_LIBRARY" => (
            "AMD hipBLASLt runtime",
            "https://rocm.docs.amd.com/projects/hipBLASLt/en/docs-7.2.4/install/building-installing-hipblaslt.html",
        ),
        _ => ("GPU runtime", "clumsy-gpu-driver/README.md#native-setup"),
    };
    #[cfg(windows)]
    let install = match variable {
        "CLUMSY_CUDA_LIBRARY" | "CLUMSY_CUBLASLT_LIBRARY" => {
            "https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/"
        }
        "CLUMSY_HIP_LIBRARY" | "CLUMSY_HIPBLASLT_LIBRARY" => {
            "https://rocm.docs.amd.com/en/docs-10.1.0/install/rocm.html"
        }
        _ => install,
    };
    let cause = if missing_symbol {
        "A library was found but a required symbol is missing. Select a compatible runtime; see the loader details below."
    } else {
        "The library could not be opened. Install the runtime, or check the selected file and its dependent libraries."
    };
    let (mode, rebuild) = if variable == "CLUMSY_CUBLASLT_LIBRARY" {
        (
            "SDK header",
            "rebuild against the cuBLAS headers that match the runtime",
        )
    } else {
        (BINDING_SOURCE, "rebuild with vendor-header and matching SDK headers")
    };
    LoadError(format!(
        "Could not load {component} ({}).\n{cause}\nSet {variable} to the absolute path of the runtime library; do not select an SDK stub.\nBinding source: {mode}. For a declaration/SDK mismatch, {rebuild}. This does not install a runtime or add missing symbols.\nInstallation: {install}\nSetup and ABI options: clumsy-gpu-driver/README.md#native-setup\nLoader details:\n{details}",
        names.join(", ")
    ))
}

#[cfg(feature = "hip")]
pub mod hip {
    // Native names are preserved in both ABI implementations.
    #[allow(
        non_camel_case_types,
        non_snake_case,
        non_upper_case_globals,
        improper_ctypes,
        unsafe_op_in_unsafe_fn,
        clippy::missing_safety_doc,
        clippy::too_many_arguments,
        clippy::useless_transmute,
        clippy::manual_div_ceil,
        clippy::possible_missing_else,
        clippy::ptr_offset_with_cast
    )]
    mod bindings {
        #[cfg(feature = "vendor-header")]
        include!(concat!(env!("OUT_DIR"), "/hip.rs"));
        #[cfg(not(feature = "vendor-header"))]
        include!("sys/abi/hip.rs");
    }
    pub use bindings::*;
    static API: super::OnceLock<Result<Api, super::LoadError>> = super::OnceLock::new();
    pub(super) fn cached_api() -> Option<&'static Api> {
        API.get()?.as_ref().ok()
    }
    /// The API and its library remain alive until process exit. Configuration
    /// is read once, at first use; a failed load is returned rather than panicked.
    pub fn api() -> Result<&'static Api, super::LoadError> {
        API.get_or_init(|| {
            super::load(
                "CLUMSY_HIP_LIBRARY",
                crate::environment::HIP_ROOTS,
                Some("/opt/rocm"),
                if cfg!(windows) {
                    &["amdhip64_7.dll", "amdhip64.dll"]
                } else {
                    &["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"]
                },
                |p| unsafe { Api::new(p) },
            )
        })
        .as_ref()
        .map_err(Clone::clone)
    }
}

#[cfg(feature = "cuda")]
pub mod cuda {
    #[allow(
        non_camel_case_types,
        non_snake_case,
        non_upper_case_globals,
        improper_ctypes,
        unsafe_op_in_unsafe_fn,
        clippy::missing_safety_doc,
        clippy::too_many_arguments,
        clippy::useless_transmute,
        clippy::manual_div_ceil,
        clippy::possible_missing_else,
        clippy::ptr_offset_with_cast
    )]
    mod bindings {
        #[cfg(feature = "vendor-header")]
        include!(concat!(env!("OUT_DIR"), "/cuda.rs"));
        #[cfg(not(feature = "vendor-header"))]
        include!("sys/abi/cuda.rs");
    }
    pub use bindings::*;
    /// The prototype of `cuFuncGetParamInfo`.
    pub type ParamInfo = unsafe extern "C" fn(CUfunction, usize, *mut usize, *mut usize) -> CUresult;
    impl Api {
        /// The driver's query for the offset and size of one kernel parameter, or `None`
        /// on a driver that does not export it. The selected table resolves it
        /// optionally; a `vendor-header` table requires it like every generated symbol.
        pub fn param_info(&self) -> Option<ParamInfo> {
            #[cfg(feature = "vendor-header")]
            return Some(self.cuFuncGetParamInfo);
            #[cfg(not(feature = "vendor-header"))]
            self.cuFuncGetParamInfo
        }
    }
    static API: super::OnceLock<Result<Api, super::LoadError>> = super::OnceLock::new();
    pub(super) fn cached_api() -> Option<&'static Api> {
        API.get()?.as_ref().ok()
    }
    /// Resolve the driver table, not libcudart, NVRTC, cuBLAS, or cuDNN.
    pub fn api() -> Result<&'static Api, super::LoadError> {
        API.get_or_init(|| {
            super::load(
                "CLUMSY_CUDA_LIBRARY",
                &[],
                None,
                if cfg!(windows) {
                    &["nvcuda.dll"]
                } else {
                    &["libcuda.so.1", "libcuda.so"]
                },
                |p| unsafe { Api::new(p) },
            )
        })
        .as_ref()
        .map_err(Clone::clone)
    }
}

#[cfg(feature = "cublaslt")]
pub mod cublaslt {
    #[allow(
        non_camel_case_types,
        non_snake_case,
        non_upper_case_globals,
        improper_ctypes,
        unsafe_op_in_unsafe_fn,
        clippy::missing_safety_doc,
        clippy::too_many_arguments,
        clippy::useless_transmute,
        clippy::manual_div_ceil,
        clippy::possible_missing_else,
        clippy::ptr_offset_with_cast
    )]
    mod bindings {
        // Generated in every build: no cuBLASLt declarations are checked in.
        include!(concat!(env!("OUT_DIR"), "/cublaslt.rs"));
    }
    pub use bindings::*;
    /// Load the optional math library only when a cuBLASLt handle is requested.
    pub fn api() -> Result<&'static Api, super::LoadError> {
        static API: super::OnceLock<Result<Api, super::LoadError>> = super::OnceLock::new();
        API.get_or_init(|| {
            super::load(
                "CLUMSY_CUBLASLT_LIBRARY",
                crate::environment::CUDA_ROOTS,
                Some("/usr/local/cuda"),
                if cfg!(windows) {
                    &["cublasLt64_13.dll", "cublasLt64_12.dll"]
                } else {
                    &["libcublasLt.so", "libcublasLt.so.13", "libcublasLt.so.12"]
                },
                |p| unsafe { Api::new(p) },
            )
        })
        .as_ref()
        .map_err(Clone::clone)
    }
}

#[cfg(feature = "hipblaslt")]
pub mod hipblaslt {
    #[allow(
        non_camel_case_types,
        non_snake_case,
        non_upper_case_globals,
        improper_ctypes,
        unsafe_op_in_unsafe_fn,
        clippy::missing_safety_doc,
        clippy::too_many_arguments,
        clippy::useless_transmute,
        clippy::manual_div_ceil,
        clippy::possible_missing_else,
        clippy::ptr_offset_with_cast
    )]
    mod bindings {
        #[cfg(feature = "vendor-header")]
        include!(concat!(env!("OUT_DIR"), "/hipblaslt.rs"));
        #[cfg(not(feature = "vendor-header"))]
        include!("sys/abi/hipblaslt.rs");
    }
    pub use bindings::*;
    pub fn api() -> Result<&'static Api, super::LoadError> {
        static API: super::OnceLock<Result<Api, super::LoadError>> = super::OnceLock::new();
        API.get_or_init(|| {
            super::load(
                "CLUMSY_HIPBLASLT_LIBRARY",
                crate::environment::HIP_ROOTS,
                Some("/opt/rocm"),
                if cfg!(windows) {
                    &["libhipblaslt.dll"]
                } else {
                    &["libhipblaslt.so.1", "libhipblaslt.so"]
                },
                |p| unsafe { Api::new(p) },
            )
        })
        .as_ref()
        .map_err(Clone::clone)
    }
}
