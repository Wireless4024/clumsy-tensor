//! Selected profiler ABI on Linux x86-64. Ordinary tests check the layout
//! facts from the maintainer SDKs without opening either library.
#![cfg(clumsy_gpu_activity)]

use std::mem::{
    offset_of,
    size_of,
};

#[cfg(feature = "cuda")]
#[test]
fn cupti_130301_prefixes() {
    use clumsy_gpu_driver::sys::profiler::cupti::{
        External,
        Kernel11,
        Memcpy6,
    };
    assert_eq!(size_of::<External>(), 24);
    assert_eq!(offset_of!(External, external), 8);
    assert_eq!(offset_of!(External, correlation), 16);
    assert_eq!(offset_of!(Kernel11, start), 16);
    assert_eq!(offset_of!(Kernel11, device), 40);
    assert_eq!(offset_of!(Kernel11, grid), 52);
    assert_eq!(offset_of!(Kernel11, block), 64);
    assert_eq!(offset_of!(Kernel11, correlation), 92);
    assert_eq!(offset_of!(Memcpy6, direction), 4);
    assert_eq!(offset_of!(Memcpy6, bytes), 8);
    assert_eq!(offset_of!(Memcpy6, start), 16);
    assert_eq!(offset_of!(Memcpy6, device), 32);
    assert_eq!(offset_of!(Memcpy6, correlation), 44);
}

#[cfg(feature = "cuda")]
#[test]
fn cupti_130301_pm_sampling() {
    use clumsy_gpu_driver::sys::profiler::pm::{
        DataSize,
        Decode,
        Host,
    };
    assert_eq!(offset_of!(Host, chip), 24);
    assert_eq!(offset_of!(Host, host), 40);
    assert_eq!(offset_of!(Host, set), 48);
    assert_eq!(offset_of!(DataSize, samples), 40);
    assert_eq!(offset_of!(DataSize, len), 48);
    assert_eq!(size_of::<Decode>(), 48);
    assert_eq!(offset_of!(Decode, data), 24);
    assert_eq!(offset_of!(Decode, len), 32);
    assert_eq!(offset_of!(Decode, reason), 40);
    assert_eq!(offset_of!(Decode, overflow), 44);
}

#[cfg(feature = "hip")]
#[test]
fn rocprofiler_1_1_0_callbacks() {
    use clumsy_gpu_driver::sys::profiler::rocprofiler::{
        CallbackRecord,
        Client,
        Configuration,
        CopyRecord,
        Dispatch,
        Interval,
    };
    assert_eq!(size_of::<Client>(), 24);
    assert_eq!(size_of::<Configuration>(), 32);
    assert_eq!(offset_of!(Configuration, data), 24);
    assert_eq!(size_of::<CallbackRecord>(), 64);
    assert_eq!(offset_of!(CallbackRecord, external), 24);
    assert_eq!(offset_of!(CallbackRecord, kind), 40);
    assert_eq!(offset_of!(CallbackRecord, phase), 48);
    assert_eq!(offset_of!(CallbackRecord, payload), 56);
    assert_eq!(offset_of!(Interval, start), 8);
    assert_eq!(offset_of!(Interval, end), 16);
    assert_eq!(offset_of!(Dispatch, agent), 32);
    assert_eq!(offset_of!(Dispatch, workgroup), 72);
    assert_eq!(offset_of!(Dispatch, grid), 84);
    assert_eq!(offset_of!(CopyRecord, destination), 24);
    assert_eq!(offset_of!(CopyRecord, source), 32);
    assert_eq!(offset_of!(CopyRecord, bytes), 40);
}

#[cfg(feature = "hip")]
#[test]
fn rocprofiler_1_1_0_device_counting() {
    use clumsy_gpu_driver::sys::profiler::device_count::{
        Agent,
        CounterInfo,
        Record,
    };
    assert_eq!(size_of::<Agent>(), 312);
    assert_eq!(offset_of!(Agent, id), 8);
    assert_eq!(offset_of!(Agent, kind), 16);
    assert_eq!(offset_of!(Agent, location), 108);
    assert_eq!(offset_of!(Agent, domain), 112);
    assert_eq!(size_of::<CounterInfo>(), 88);
    assert_eq!(offset_of!(CounterInfo, name), 16);
    assert_eq!(offset_of!(CounterInfo, instances), 72);
    assert_eq!(size_of::<Record>(), 40);
    assert_eq!(offset_of!(Record, value), 8);
    assert_eq!(offset_of!(Record, dispatch), 16);
    assert_eq!(offset_of!(Record, agent), 32);
}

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
        assert_eq!(version, clumsy_gpu_driver::sys::profiler::cupti::VERSION);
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
        assert_eq!(
            (major, minor, patch),
            clumsy_gpu_driver::sys::profiler::rocprofiler::VERSION
        );
        assert_eq!(api.rocprofiler_get_timestamp(&mut timestamp), 0);
    }
    println!("ROCprofiler-SDK {major}.{minor}.{patch}, timestamp {timestamp} ns");
}
