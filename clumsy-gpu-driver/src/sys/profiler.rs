//! Explicit Linux x86-64 profiler queries, independent of the driver tables.
//! Loading one of these tables neither subscribes to activity nor establishes
//! record-layout compatibility. Do not assume a Unix epoch for provider timestamps.
//! See THIRD_PARTY_NOTICES.md for the public API references.

/// CUPTI 13.3.1. `cuptiGetVersion` reports the CUPTI API version, not the CUDA driver version.
#[cfg(feature = "cuda")]
#[allow(non_snake_case)] // Preserve the exported C names for symbol lookup.
pub mod cupti {
    native_api! {
        fn cuptiGetVersion(version: *mut u32) -> u32;
        fn cuptiGetTimestamp(timestamp: *mut u64) -> u32;
    }
}

/// ROCprofiler-SDK 1.3.2. The three version components describe the SDK, not ROCm.
#[cfg(feature = "hip")]
pub mod rocprofiler {
    native_api! {
        fn rocprofiler_get_version(major: *mut u32, minor: *mut u32, patch: *mut u32) -> u32;
        fn rocprofiler_get_timestamp(timestamp: *mut u64) -> u32;
    }
}
