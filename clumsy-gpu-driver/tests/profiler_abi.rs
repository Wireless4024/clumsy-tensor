//! Explicit runtime probes. Ordinary tests and device creation never open a profiler.
#![cfg(all(feature = "profiling", target_os = "linux", target_arch = "x86_64"))]

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires the CUPTI 13 runtime on the library search path"]
fn cupti_queries() {
    let _lock = clumsy_gpu_driver::DeviceReservation::from_env("cuda", 0).unwrap();
    let (mut version, mut timestamp) = (0, 0);
    // SAFETY: the maintainer supplies CUPTI 13; outputs are writable and live through each call.
    unsafe {
        let api = clumsy_gpu_driver::sys::profiler::cupti::Api::new("libcupti.so.13").unwrap();
        assert_eq!(api.cuptiGetVersion(&mut version), 0);
        assert_ne!(version, 0);
        assert_eq!(api.cuptiGetTimestamp(&mut timestamp), 0);
    }
    println!("CUPTI API {version}, timestamp {timestamp} ns");
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires the ROCprofiler-SDK 1 runtime on the library search path"]
fn rocprofiler_queries() {
    let _lock = clumsy_gpu_driver::DeviceReservation::from_env("hip", 0).unwrap();
    let (mut major, mut minor, mut patch, mut timestamp) = (0, 0, 0, 0);
    // SAFETY: the maintainer supplies ROCprofiler-SDK 1; all four outputs are distinct and writable.
    unsafe {
        let api = clumsy_gpu_driver::sys::profiler::rocprofiler::Api::new("librocprofiler-sdk.so.1").unwrap();
        assert_eq!(api.rocprofiler_get_version(&mut major, &mut minor, &mut patch), 0);
        assert_eq!(major, 1);
        assert_eq!(api.rocprofiler_get_timestamp(&mut timestamp), 0);
    }
    println!("ROCprofiler-SDK {major}.{minor}.{patch}, timestamp {timestamp} ns");
}
