// vendor-header regenerates the selected ABI; ordinary builds use checked-in declarations.
// cuBLASLt has no checked-in declarations and is generated from its SDK header in every build.
// https://docs.rs/bindgen/latest/bindgen/struct.Builder.html#method.dynamic_library_name
#[cfg(any(feature = "hip", feature = "cuda"))]
use std::env;
#[cfg(any(
    all(feature = "cuda", feature = "profiling"),
    all(any(feature = "cuda", feature = "hip"), feature = "vendor-header"),
    feature = "cublaslt"
))]
use std::path::PathBuf;
#[cfg(any(feature = "hip", feature = "cuda"))]
#[allow(dead_code)] // The runtime also uses this module's tool and library helpers.
#[path = "src/environment.rs"]
mod environment;
#[cfg(all(feature = "vendor-library", any(feature = "cuda", feature = "hip")))]
mod vendor_build;

#[cfg(any(
    all(feature = "cuda", feature = "profiling"),
    all(any(feature = "cuda", feature = "hip"), feature = "vendor-header"),
    feature = "cublaslt"
))]
fn paths(paths: &[PathBuf]) -> String {
    paths
        .iter()
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}
/// The include directory that holds an SDK header. A root that lookup picked
/// on its own is reported, because a different installation than the one the
/// user had in mind may have been found.
#[cfg(any(
    all(feature = "cuda", feature = "profiling"),
    all(any(feature = "cuda", feature = "hip"), feature = "vendor-header"),
    feature = "cublaslt"
))]
fn sdk_include(sdk: &environment::Sdk, header: &str) -> Result<PathBuf, environment::MissingHeader> {
    let found = environment::find_header(sdk, header)?;
    if found.detected {
        println!(
            "cargo:warning={header} was found in the auto-detected SDK root {}; set {} to choose another",
            found.root.display(),
            sdk.variables[0]
        );
    }
    Ok(found.include)
}

#[cfg(any(
    all(any(feature = "hip", feature = "cuda"), feature = "vendor-header"),
    feature = "cublaslt"
))]
fn generate(name: &str, header: &str, sdk: &environment::Sdk, functions: &[&str], macros: &str, clang: &[&str]) {
    for variable in sdk.variables {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    let windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let install = if windows && name.starts_with("hip") {
        "https://rocm.docs.amd.com/en/docs-10.1.0/install/rocm.html"
    } else if windows {
        "https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/"
    } else if name.starts_with("hip") {
        "https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.4/install/install-methods/package-manager-index.html"
    } else {
        "https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html"
    };
    let (reason, alternative, downloads) = if name == "cublaslt" {
        (
            "The cublaslt feature generates its bindings from this header in every build.",
            "cuBLASLt declarations are never checked in; omit the cublaslt feature to build without its header. The built-in GEMM needs no SDK.",
            "",
        )
    } else {
        (
            "The vendor-header feature generates bindings from this header.",
            "On Linux or Windows x86-64, omit vendor-header to use preselected bindings without SDK headers.",
            " vendor-header alone performs no downloads.",
        )
    };
    let acquisition = if windows {
        "Install Windows SDKs directly; vendor-library acquisition is currently Linux-only."
    } else {
        "Enable vendor-library for managed acquisition."
    };
    let local = || {
        let include = sdk_include(sdk, header).unwrap_or_else(|missing| {
            let scope = if missing.explicit {
                "A root variable is set, so only that SDK root was searched."
            } else {
                "No root variable is set, so the conventional locations were searched."
            };
            panic!(
                "{name} SDK header {header} was not found. {scope} Tried: {}. {reason} Set {} to an SDK root that holds include/{header}, and install the matching development headers. Install: {install}. {alternative} {acquisition}{downloads}",
                paths(&missing.tried),
                sdk.variables[0]
            )
        });
        (include.join(header), vec![include])
    };
    // A managed bundle that holds the header wins over the host's installations.
    #[cfg(feature = "vendor-library")]
    let (header, includes) = vendor_build::header(name)
        .filter(|(path, _)| path.is_file())
        .unwrap_or_else(local);
    #[cfg(not(feature = "vendor-library"))]
    let (header, includes) = local();
    let mut functions = functions.to_vec();
    if name == "cuda" {
        functions.extend(["cuMemHostRegister", "cuMemHostRegister_v2", "cuMemHostUnregister"]);
    }
    if name == "hip" {
        functions.extend(["hipHostRegister", "hipHostUnregister"]);
    }
    // What lends device memory to another process is built on Linux alone, and these are its calls.
    if name == "cuda" && !windows {
        functions.extend([
            "cuDeviceGetUuid_v2",
            "cuMemcpyDtoDAsync_v2",
            "cuMemGetAllocationGranularity",
            "cuMemCreate",
            "cuMemRelease",
            "cuMemAddressReserve",
            "cuMemAddressFree",
            "cuMemMap",
            "cuMemUnmap",
            "cuMemSetAccess",
            "cuMemExportToShareableHandle",
            "cuMemImportFromShareableHandle",
        ]);
    }
    if name == "hip" && !windows {
        functions.extend([
            "hipMemcpyDtoDAsync",
            "hipImportExternalMemory",
            "hipExternalMemoryGetMappedBuffer",
            "hipDestroyExternalMemory",
        ]);
    }
    let bindings=std::panic::catch_unwind(||bindgen::Builder::default().header(header.to_string_lossy())
        .clang_args(includes.iter().map(|p|format!("-I{}",p.display()))).clang_args(clang)
        .allowlist_function(format!("^({})$",functions.join("|"))).allowlist_var(macros)
        .allowlist_type("^CU(stream|event)_flags_enum$")
        .allowlist_type("^cublasLt(Order|Epilogue)_t$")
        .allowlist_type("^(cublasOperation_t|hipblasOperation_t)$")
        .generate_comments(false).formatter(bindgen::Formatter::None)
        .dynamic_library_name("Api").dynamic_link_require_all(true)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate())
        .unwrap_or_else(|_|panic!("{name} header generation failed; install libclang and set LIBCLANG_PATH if needed, with an SDK matching the runtime. SDK setup: {install}. See clumsy-gpu-driver/README.md#native-setup. {alternative}"))
        .unwrap_or_else(|error|panic!("{name} header generation failed: {error}. Check the SDK include dependencies and target; setup: {install}. See clumsy-gpu-driver/README.md#native-setup"));
    bindings
        .write_to_file(PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(format!("{name}.rs")))
        .expect("write generated GPU ABI");
}
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CLUMSY_CUDA_PORTABLE");
    if cfg!(feature = "cuda") && std::env::var_os("CLUMSY_CUDA_PORTABLE").as_deref() == Some("1".as_ref()) {
        for (enabled, feature) in [
            (cfg!(feature = "cublaslt"), "cublaslt"),
            (cfg!(feature = "vendor-library"), "vendor-library"),
            (cfg!(feature = "vendor-header"), "vendor-header"),
            (cfg!(feature = "profiling"), "profiling (NVTX headers)"),
        ] {
            assert!(
                !enabled,
                "CLUMSY_CUDA_PORTABLE=1 forbids the NVIDIA SDK feature {feature}"
            );
        }
    }
    #[cfg(any(feature = "hip", feature = "cuda"))]
    assert!(
        matches!(env::var("CARGO_CFG_TARGET_OS").as_deref(), Ok("linux" | "windows")),
        "GPU runtime bindings support Linux and Windows hosts"
    );
    #[cfg(all(any(feature = "hip", feature = "cuda"), not(feature = "vendor-header")))]
    assert!(
        matches!(env::var("CARGO_CFG_TARGET_OS").as_deref(), Ok("linux" | "windows"))
            && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64"),
        "preselected GPU ABI covers Linux and Windows x86-64; other targets require vendor-header with a matching SDK. See clumsy-gpu-driver/README.md"
    );
    #[cfg(all(feature = "vendor-library", any(feature = "cuda", feature = "hip")))]
    vendor_build::prepare();
    #[cfg(all(feature = "profiling", feature = "cuda"))]
    build_profiling();
    #[cfg(feature = "cublaslt")]
    generate(
        "cublaslt",
        "cublasLt.h",
        &environment::CUDA,
        &[
            "cublasLtCreate",
            "cublasLtDestroy",
            "cublasLtMatmul",
            "cublasLtMatmulDescCreate",
            "cublasLtMatmulDescDestroy",
            "cublasLtMatmulDescSetAttribute",
            "cublasLtMatrixLayoutCreate",
            "cublasLtMatrixLayoutDestroy",
            "cublasLtMatrixLayoutSetAttribute",
            "cublasLtMatmulPreferenceCreate",
            "cublasLtMatmulPreferenceDestroy",
            "cublasLtMatmulPreferenceSetAttribute",
            "cublasLtMatmulAlgoGetHeuristic",
            "cublasLtMatmulAlgoCapGetAttribute",
            "cublasLtMatmulAlgoConfigGetAttribute",
        ],
        "^CUBLASLT_.*$",
        &["-x", "c"],
    );
    #[cfg(all(feature = "hipblaslt", feature = "vendor-header"))]
    generate(
        "hipblaslt",
        "hipblaslt/hipblaslt.h",
        &environment::ROCM,
        &[
            "hipblasLtCreate",
            "hipblasLtDestroy",
            "hipblasLtMatmul",
            "hipblasLtMatmulDescCreate",
            "hipblasLtMatmulDescDestroy",
            "hipblasLtMatmulDescSetAttribute",
            "hipblasLtMatrixLayoutCreate",
            "hipblasLtMatrixLayoutDestroy",
            "hipblasLtMatrixLayoutSetAttribute",
            "hipblasLtMatmulPreferenceCreate",
            "hipblasLtMatmulPreferenceDestroy",
            "hipblasLtMatmulPreferenceSetAttribute",
            "hipblasLtMatmulAlgoGetHeuristic",
        ],
        "^HIPBLASLT_.*$",
        &["-x", "c++", "-std=c++17", "-D__HIP_PLATFORM_AMD__"],
    );
    #[cfg(all(feature = "hip", feature = "vendor-header"))]
    generate(
        "hip",
        "hip/hip_runtime_api.h",
        &environment::ROCM,
        &[
            "hipInit",
            "hipRuntimeGetVersion",
            "hipGetDeviceCount",
            "hipDeviceGetName",
            "hipDeviceGetPCIBusId",
            "hipSetDevice",
            "hipDeviceGetAttribute",
            "hipGetDevicePropertiesR0600",
            "hipGetErrorString",
            "hipDeviceSynchronize",
            "hipStreamCreateWithFlags",
            "hipStreamDestroy",
            "hipStreamSynchronize",
            "hipEventCreateWithFlags",
            "hipEventRecord",
            "hipEventQuery",
            "hipEventSynchronize",
            "hipEventElapsedTime",
            "hipEventDestroy",
            "hipStreamWaitEvent",
            "hipStreamIsCapturing",
            "hipStreamBeginCapture",
            "hipStreamEndCapture",
            "hipGraphDestroy",
            "hipGraphInstantiateWithFlags",
            "hipGraphExecDestroy",
            "hipGraphLaunch",
            "hipGraphUpload",
            "hipMalloc",
            "hipFree",
            "hipMemGetInfo",
            "hipMallocAsync",
            "hipFreeAsync",
            "hipMemcpyHtoDAsync",
            "hipMemcpyDtoHAsync",
            "hipMemsetD32Async",
            "hipMemsetAsync",
            "hipDeviceGetDefaultMemPool",
            "hipDeviceGetMemPool",
            "hipMemPoolSetAttribute",
            "hipMemPoolGetAttribute",
            "hipModuleLoadData",
            "hipModuleUnload",
            "hipModuleGetFunction",
            "hipFuncGetAttribute",
            "hipModuleLaunchKernel",
            "hipModuleLaunchCooperativeKernel",
            "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",
        ],
        "^(HIP_VERSION.*|hipStreamNonBlocking|hipEventDisableTiming|hipEventBlockingSync)$",
        &["-x", "c", "-D__HIP_PLATFORM_AMD__"],
    );
    #[cfg(all(feature = "cuda", feature = "vendor-header"))]
    generate(
        "cuda",
        "cuda.h",
        &environment::CUDA,
        &[
            "cuInit",
            "cuDriverGetVersion",
            "cuDeviceGetCount",
            "cuDeviceGet",
            "cuDeviceGetName",
            "cuDeviceGetPCIBusId",
            "cuDeviceTotalMem_v2",
            "cuDeviceGetAttribute",
            "cuDevicePrimaryCtxRetain",
            "cuDevicePrimaryCtxRelease_v2",
            "cuCtxSetCurrent",
            "cuCtxGetCurrent",
            "cuCtxSynchronize",
            "cuGetErrorName",
            "cuGetErrorString",
            "cuStreamCreate",
            "cuStreamDestroy_v2",
            "cuStreamSynchronize",
            "cuMemAlloc_v2",
            "cuMemFree_v2",
            "cuMemGetInfo_v2",
            "cuMemAllocAsync",
            "cuMemFreeAsync",
            "cuDeviceGetDefaultMemPool",
            "cuDeviceGetMemPool",
            "cuMemPoolSetAttribute",
            "cuMemPoolGetAttribute",
            "cuMemcpyHtoDAsync_v2",
            "cuMemcpyDtoHAsync_v2",
            "cuMemsetD32Async",
            "cuMemsetD8Async",
            "cuMemcpyHtoD_v2",
            "cuMemcpyDtoH_v2",
            "cuModuleLoad",
            "cuModuleLoadData",
            "cuModuleUnload",
            "cuModuleGetFunction",
            "cuFuncGetParamInfo",
            "cuFuncGetAttribute",
            "cuFuncSetAttribute",
            "cuLaunchKernel",
            "cuLaunchCooperativeKernel",
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
            "cuEventCreate",
            "cuEventRecord",
            "cuEventQuery",
            "cuEventSynchronize",
            "cuEventDestroy_v2",
            "cuStreamWaitEvent",
            "cuStreamIsCapturing",
            "cuStreamBeginCapture_v2",
            "cuStreamBeginCapture",
            "cuStreamEndCapture",
            "cuGraphDestroy",
            "cuGraphInstantiateWithFlags",
            "cuGraphExecDestroy",
            "cuGraphLaunch",
            "cuGraphUpload",
            "cuEventElapsedTime_v2",
        ],
        "^(CUDA_VERSION|CU_STREAM_NON_BLOCKING|CU_EVENT_DISABLE_TIMING|CU_EVENT_BLOCKING_SYNC)$",
        &["-x", "c"],
    );
}

#[cfg(all(feature = "profiling", feature = "cuda"))]
fn build_profiling() {
    for name in ["NVTX_INCLUDE_DIR"]
        .into_iter()
        .chain(environment::CUDA_ROOTS.iter().copied())
    {
        println!("cargo::rerun-if-env-changed={name}");
    }
    let include = env::var_os("NVTX_INCLUDE_DIR").map(PathBuf::from);
    #[cfg(feature = "vendor-library")]
    let include = include.or_else(|| {
        let (header, _) = vendor_build::header("nvtx")?;
        header.parent()?.parent().map(PathBuf::from)
    });
    let include = include.unwrap_or_else(|| {
        sdk_include(&environment::CUDA, "nvtx3/nvToolsExt.h").unwrap_or_else(|missing| {
            panic!(
                "profiling with cuda requires NVTX3 headers even without vendor-header. Tried: {}. Set NVTX_INCLUDE_DIR to the directory containing nvtx3/. Install: https://github.com/NVIDIA/NVTX#how-do-i-use-nvtx-in-my-code . See clumsy-gpu-driver/README.md#native-setup",
                paths(&missing.tried)
            )
        })
    });
    assert!(
        include.join("nvtx3/nvToolsExt.h").is_file(),
        "profiling with cuda requires NVTX3 headers even without vendor-header; {} holds no nvtx3/nvToolsExt.h. Set NVTX_INCLUDE_DIR to the directory containing nvtx3/. Install: https://github.com/NVIDIA/NVTX#how-do-i-use-nvtx-in-my-code . See clumsy-gpu-driver/README.md#native-setup",
        include.display()
    );
    println!("cargo::rerun-if-changed={}", include.join("nvtx3").display());
    println!("cargo::rerun-if-changed=src/profiling/nvtx.c");
    cc::Build::new()
        .file("src/profiling/nvtx.c")
        .include(include)
        .opt_level(3)
        .debug(false)
        .compile("clumsy_nvtx3");
    if env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "linux" || os == "android") {
        println!("cargo::rustc-link-lib=dl");
    }
}
