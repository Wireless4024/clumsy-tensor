//! CUPTI 130301 profiler host and device PM sampling parameters, Linux x86-64.
#![allow(non_snake_case)] // Native entry points are looked up by C name.
use std::ffi::{
    c_char,
    c_void,
};

// CUPTI wants the offset past the final member, excluding tail padding.
// The C parameter blocks contain only integers and nullable C pointers.
macro_rules! params {
    ($name:ident, $size:literal $(, $field:ident: $ty:ty)*) => {
        #[repr(C)]
        pub struct $name {
            pub(crate) size: usize,
            pub(crate) private: *mut c_void,
            $(pub $field: $ty,)*
        }
        const _: () = assert!(size_of::<$name>() == (($size + 7) & !7));
        impl Default for $name {
            fn default() -> Self {
                Self {
                    size: $size,
                    private: std::ptr::null_mut(),
                    $($field: Default::default(),)*
                }
            }
        }
    };
}

pub type Object = *mut c_void;
type Bytes = *mut u8;
type Names = *mut *const c_char;

params!(Init, 16);
params!(Chip, 32, device: usize, name: *const c_char);
params!(Availability, 40, device: usize, len: usize, data: Bytes);
params!(Host, 56, kind: u32, chip: *const c_char, available: *const u8, host: Object, set: *const c_char);
params!(Handle, 24, object: Object);
params!(Metrics, 40, host: Object, names: Names, count: usize);
params!(ConfigSize, 32, host: Object, len: usize);
params!(Image, 40, object: Object, len: usize, data: Bytes);
params!(Passes, 40, len: usize, data: Bytes, count: usize);
params!(Enable, 32, device: usize, object: Object);
params!(Config, 64, object: Object, len: usize, data: *const u8, buffer: usize, interval: u64, trigger: u32, append: u32);
params!(DataSize, 56, object: Object, names: Names, count: usize, samples: u32, len: usize);
params!(Decode, 45, object: Object, data: Bytes, len: usize, reason: u32, overflow: u8);
params!(Info, 56, data: *const u8, len: usize, total: usize, populated: usize, completed: usize);
params!(Sample, 64, object: Object, data: *const u8, len: usize, index: usize, start: u64, end: u64);
params!(Evaluate, 72, host: Object, data: *const u8, len: usize, index: usize, names: Names, count: usize, values: *mut f64);

native_api! {
    fn cuptiProfilerInitialize(p: *mut Init) -> u32;
    fn cuptiDeviceGetChipName(p: *mut Chip) -> u32;
    fn cuptiPmSamplingGetCounterAvailability(p: *mut Availability) -> u32;
    fn cuptiProfilerHostInitialize(p: *mut Host) -> u32;
    fn cuptiProfilerHostDeinitialize(p: *mut Handle) -> u32;
    fn cuptiProfilerHostConfigAddMetrics(p: *mut Metrics) -> u32;
    fn cuptiProfilerHostGetConfigImageSize(p: *mut ConfigSize) -> u32;
    fn cuptiProfilerHostGetConfigImage(p: *mut Image) -> u32;
    fn cuptiProfilerHostGetNumOfPasses(p: *mut Passes) -> u32;
    fn cuptiPmSamplingEnable(p: *mut Enable) -> u32;
    fn cuptiPmSamplingDisable(p: *mut Handle) -> u32;
    fn cuptiPmSamplingSetConfig(p: *mut Config) -> u32;
    fn cuptiPmSamplingGetCounterDataSize(p: *mut DataSize) -> u32;
    fn cuptiPmSamplingCounterDataImageInitialize(p: *mut Image) -> u32;
    fn cuptiPmSamplingStart(p: *mut Handle) -> u32;
    fn cuptiPmSamplingStop(p: *mut Handle) -> u32;
    fn cuptiPmSamplingDecodeData(p: *mut Decode) -> u32;
    fn cuptiPmSamplingGetCounterDataInfo(p: *mut Info) -> u32;
    fn cuptiPmSamplingCounterDataGetSampleInfo(p: *mut Sample) -> u32;
    fn cuptiProfilerHostEvaluateToGpuValues(p: *mut Evaluate) -> u32;
}
