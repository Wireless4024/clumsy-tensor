use clumsy_compute::launch::Backend;
use clumsy_gpu_driver::{
    Error,
    ErrorKind,
    NativeApi,
};

#[test]
fn no_device_is_specific_to_driver_status_namespaces() {
    for (api, expected) in [
        (NativeApi::Driver(Backend::Cuda), ErrorKind::NoDevice),
        (NativeApi::Driver(Backend::Hip), ErrorKind::NoDevice),
        (NativeApi::BlasLt(Backend::Cuda), ErrorKind::Other),
        (NativeApi::BlasLt(Backend::Hip), ErrorKind::Other),
        (NativeApi::RocR, ErrorKind::Other),
    ] {
        assert_eq!(Error::Native { api, code: 100 }.kind(), expected, "{api}");
    }
}

#[test]
fn status_collisions_and_unknown_bits_keep_their_namespace() {
    for api in [
        NativeApi::BlasLt(Backend::Cuda),
        NativeApi::BlasLt(Backend::Hip),
        NativeApi::RocR,
    ] {
        for code in [2, 3, 100, 209, 500, u32::MAX] {
            let error = Error::Native { api, code };
            assert_eq!(error.kind(), ErrorKind::Other, "{api} {code}");
            assert_eq!(error.code(), Some(code));
        }
    }
    for backend in [Backend::Cuda, Backend::Hip] {
        let api = NativeApi::Driver(backend);
        for (code, kind) in [
            (2, ErrorKind::OutOfMemory),
            (500, ErrorKind::NotFound),
            (u32::MAX, ErrorKind::Other),
        ] {
            let error = Error::Native { api, code };
            assert_eq!(error.kind(), kind);
            assert_eq!(error.code(), Some(code));
            assert!(error.to_string().starts_with(&format!("{api} driver error {code}")));
        }
    }
    assert_eq!(
        Error::Native {
            api: NativeApi::Driver(Backend::Cuda),
            code: 209
        }
        .kind(),
        ErrorKind::NoBinaryForGpu
    );
    assert_eq!(
        Error::Native {
            api: NativeApi::Driver(Backend::Hip),
            code: 209
        }
        .kind(),
        ErrorKind::Other
    );
    assert_eq!(Error::Invalid("invalid native request").kind(), ErrorKind::Other);
    assert_eq!(Error::Invalid("invalid native request").code(), None);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_driver_kinds_match_native_declarations() {
    use clumsy_gpu_driver::sys::cuda::*;
    for (code, kind) in [
        (cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY, ErrorKind::OutOfMemory),
        (cudaError_enum_CUDA_ERROR_NO_DEVICE, ErrorKind::NoDevice),
        (cudaError_enum_CUDA_ERROR_NO_BINARY_FOR_GPU, ErrorKind::NoBinaryForGpu),
        (cudaError_enum_CUDA_ERROR_NOT_FOUND, ErrorKind::NotFound),
        (cudaError_enum_CUDA_ERROR_INVALID_VALUE, ErrorKind::Other),
    ] {
        assert_eq!(clumsy_gpu_driver::cuda::check(code).unwrap_err().kind(), kind);
    }
}

#[cfg(feature = "hip")]
#[test]
fn hip_driver_kinds_match_native_declarations() {
    use clumsy_gpu_driver::sys::hip::*;
    for (code, kind) in [
        (hipError_t_hipErrorOutOfMemory, ErrorKind::OutOfMemory),
        (hipError_t_hipErrorNoDevice, ErrorKind::NoDevice),
        (hipError_t_hipErrorNotFound, ErrorKind::NotFound),
        (hipError_t_hipErrorInvalidValue, ErrorKind::Other),
    ] {
        assert_eq!(clumsy_gpu_driver::hip::check(code).unwrap_err().kind(), kind);
    }
}
