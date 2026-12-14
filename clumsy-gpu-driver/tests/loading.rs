// The loader resolves every allowlisted function before exposing the table.
#[cfg(any(feature = "cuda", feature = "hip"))]
const WRONG_LIBRARY: &str = if cfg!(windows) { "kernel32.dll" } else { "libc.so.6" };
#[cfg(any(feature = "cuda", feature = "hip"))]
const MISSING_LIBRARY: &str = if cfg!(windows) {
    "C:/clumsy/nonexistent/native-library.dll"
} else {
    "/clumsy/nonexistent/native-library.so"
};
#[cfg(any(feature = "cuda", feature = "hip"))]
fn assert_missing_symbol(error: libloading::Error, symbol: &str) {
    #[cfg(windows)]
    {
        let _ = symbol;
        assert!(
            matches!(
                error,
                libloading::Error::GetProcAddress { .. } | libloading::Error::GetProcAddressUnknown
            ),
            "{error}"
        );
    }
    #[cfg(not(windows))]
    {
        let detail = std::error::Error::source(&error).expect("loader error must retain its native cause");
        assert!(detail.to_string().contains(symbol), "{error}: {detail}");
    }
}
#[cfg(feature = "hip")]
#[test]
fn hip_missing_library_and_symbols_return_errors() {
    assert!(unsafe { clumsy_gpu_driver::sys::hip::Api::new(MISSING_LIBRARY) }.is_err());
    let error = unsafe { clumsy_gpu_driver::sys::hip::Api::new(WRONG_LIBRARY) }
        .err()
        .expect("system library is not HIP");
    assert_missing_symbol(error, "hipInit");
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP GPU; run explicitly"]
fn hip_runtime_only_copy() {
    use clumsy_gpu_driver::sys::hip::*;
    let api = api().unwrap();
    unsafe {
        assert_eq!(api.hipInit(0), hipError_t_hipSuccess);
        assert_eq!(api.hipSetDevice(0), hipError_t_hipSuccess);
        let mut runtime = 0;
        assert_eq!(api.hipRuntimeGetVersion(&mut runtime), hipError_t_hipSuccess);
        let mut stream = core::ptr::null_mut();
        assert_eq!(
            api.hipStreamCreateWithFlags(&mut stream, hipStreamNonBlocking),
            hipError_t_hipSuccess
        );
        let mut device = core::ptr::null_mut();
        assert_eq!(api.hipMalloc(&mut device, 12), hipError_t_hipSuccess);
        let input = [7u8; 12];
        let mut output = [0u8; 12];
        assert_eq!(
            api.hipMemcpyHtoDAsync(device, input.as_ptr().cast(), 12, stream),
            hipError_t_hipSuccess
        );
        assert_eq!(api.hipStreamSynchronize(stream), hipError_t_hipSuccess);
        assert_eq!(
            api.hipMemcpyDtoHAsync(output.as_mut_ptr().cast(), device, 12, stream),
            hipError_t_hipSuccess
        );
        assert_eq!(api.hipStreamSynchronize(stream), hipError_t_hipSuccess);
        assert_eq!(input, output);
        assert_eq!(api.hipFree(device), hipError_t_hipSuccess);
        assert_eq!(api.hipStreamDestroy(stream), hipError_t_hipSuccess);
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        assert!(
            !maps.contains("libhiprtc"),
            "precompiled execution must not load HIPRTC"
        );
        println!(
            "HIP_SYS_PASS: 12 bytes, runtime={runtime}, abi_reference={HIP_VERSION}, bindings={}, hiprtc=false",
            clumsy_gpu_driver::sys::BINDING_SOURCE
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_missing_library_and_symbols_return_errors() {
    use clumsy_gpu_driver::sys::cuda::Api;
    assert!(unsafe { Api::new(MISSING_LIBRARY) }.is_err());
    let error = unsafe { Api::new(WRONG_LIBRARY) }
        .err()
        .expect("system library is not CUDA");
    // Bindgen preserves header declaration order, not allowlist order.
    assert_missing_symbol(error, "undefined symbol: cu");
}

#[cfg(feature = "cublaslt")]
#[test]
fn cublaslt_missing_library_and_symbols_return_errors() {
    use clumsy_gpu_driver::sys::cublaslt::Api;
    assert!(unsafe { Api::new(MISSING_LIBRARY) }.is_err());
    let error = unsafe { Api::new(WRONG_LIBRARY) }
        .err()
        .expect("system library is not cuBLASLt");
    assert_missing_symbol(error, "cublasLt");
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[test]
fn public_loader_errors_explain_recovery() {
    // Each load is cached for the process lifetime. Child processes keep the
    // exact-path failure cases independent without mutating this test's env.
    const CHILD: &str = "CLUMSY_TEST_NATIVE_ABI_DIAGNOSTIC";
    if let Ok(component) = std::env::var(CHILD) {
        let error = match component.as_str() {
            #[cfg(feature = "cuda")]
            "cuda" => clumsy_gpu_driver::sys::cuda::api().err(),
            #[cfg(feature = "hip")]
            "hip" => clumsy_gpu_driver::sys::hip::api().err(),
            #[cfg(feature = "cublaslt")]
            "cublaslt" => clumsy_gpu_driver::sys::cublaslt::api().err(),
            #[cfg(feature = "hipblaslt")]
            "hipblaslt" => clumsy_gpu_driver::sys::hipblaslt::api().err(),
            _ => panic!("unknown diagnostic component"),
        }
        .expect("invalid library must fail before exposing the API");
        eprintln!("{error}");
        return;
    }
    for (component, variable, domain) in [
        #[cfg(feature = "cuda")]
        ("cuda", "CLUMSY_CUDA_LIBRARY", "docs.nvidia.com"),
        #[cfg(feature = "hip")]
        ("hip", "CLUMSY_HIP_LIBRARY", "rocm.docs.amd.com"),
        #[cfg(feature = "cublaslt")]
        ("cublaslt", "CLUMSY_CUBLASLT_LIBRARY", "docs.nvidia.com"),
        #[cfg(feature = "hipblaslt")]
        ("hipblaslt", "CLUMSY_HIPBLASLT_LIBRARY", "rocm.docs.amd.com"),
    ] {
        for (path, cause) in [
            (MISSING_LIBRARY, "The library could not be opened"),
            (WRONG_LIBRARY, "a required symbol is missing"),
        ] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "public_loader_errors_explain_recovery", "--nocapture"])
                .env(CHILD, component)
                .env(variable, path)
                .output()
                .unwrap();
            let text = clumsy_simd::utf8::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{component}: {text}");
            #[cfg(windows)]
            if path == WRONG_LIBRARY {
                assert!(
                    text.contains("os error 127"),
                    "Windows symbol error detail lost: {text}"
                );
            }
            // cuBLASLt bindings always come from the SDK header, so its recovery
            // advice names that header instead of the vendor-header switch.
            let bindings = if component == "cublaslt" {
                "SDK header"
            } else {
                "vendor-header"
            };
            for required in [
                cause,
                variable,
                path,
                domain,
                "Default paths were not searched",
                bindings,
                "does not install a runtime or add missing symbols",
                "Loader details:",
            ] {
                assert!(text.contains(required), "{component} missing {required:?}: {text}");
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires the installed CUDA driver library"]
fn cuda_native_error_includes_name_and_description() {
    clumsy_gpu_driver::sys::cuda::api().unwrap();
    let error = clumsy_gpu_driver::Error::Native {
        api: clumsy_gpu_driver::NativeApi::Driver(clumsy_compute::launch::Backend::Cuda),
        code: 1,
    };
    let text = error.to_string();
    assert_eq!(error.code(), Some(1));
    assert!(text.contains("CUDA_ERROR_INVALID_VALUE"), "{text}");
    println!("{text}");
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires the installed HIP runtime library"]
fn hip_native_error_includes_description() {
    clumsy_gpu_driver::sys::hip::api().unwrap();
    let error = clumsy_gpu_driver::Error::Native {
        api: clumsy_gpu_driver::NativeApi::Driver(clumsy_compute::launch::Backend::Hip),
        code: 1,
    };
    let text = error.to_string();
    assert_eq!(error.code(), Some(1));
    assert!(text.starts_with("HIP driver error 1: "), "{text}");
    assert!(text.to_ascii_lowercase().contains("invalid"), "{text}");
    println!("{text}");
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[test]
fn native_status_codes_preserve_bits() {
    // Windows SDK enums are signed. Unknown status bits must remain reportable.
    for code in [1, u32::MAX] {
        #[cfg(feature = "cuda")]
        assert_eq!(
            clumsy_gpu_driver::cuda::check(code as _).unwrap_err().code(),
            Some(code)
        );
        #[cfg(feature = "hip")]
        assert_eq!(clumsy_gpu_driver::hip::check(code as _).unwrap_err().code(), Some(code));
    }
}
