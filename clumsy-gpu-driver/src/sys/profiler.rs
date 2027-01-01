//! Selected Linux x86-64 profiler ABI. Resolve symbols separately from the
//! driver and check the provider version before registering callbacks. Only
//! record prefixes used by the collectors are described here. Opaque regions
//! may include padding or fields the provider hasn't initialized.
//! See THIRD_PARTY_NOTICES.md for the public API references.

// A missing counter symbol must not cost the job its activity records.
#[cfg(feature = "hip")]
pub mod device_count;
#[cfg(feature = "cuda")]
pub mod pm;

/// CUPTI 13.3.1. `cuptiGetVersion` reports the CUPTI API version, not the CUDA driver version.
#[cfg(feature = "cuda")]
#[allow(non_snake_case)] // Preserve the exported C names for symbol lookup.
pub mod cupti {
    use core::{
        ffi::c_void,
        mem::MaybeUninit,
    };

    pub const VERSION: u32 = 130301;
    pub const MEMCPY: u32 = 1;
    pub const DRIVER: u32 = 4;
    pub const RUNTIME: u32 = 5;
    pub const CONCURRENT_KERNEL: u32 = 10;
    pub const EXTERNAL: u32 = 39;
    pub const CUSTOM0: u32 = 3;
    pub const END_OF_BUFFER: u32 = 12;

    #[repr(C)]
    pub struct External {
        pub kind: u32,
        pub domain: u32,
        pub external: u64,
        pub correlation: u32,
    }

    #[repr(C)]
    pub struct Kernel11 {
        pub kind: u32,
        _config: MaybeUninit<[u8; 12]>,
        pub start: u64,
        pub end: u64,
        _completed: MaybeUninit<u64>,
        pub device: u32,
        pub context: u32,
        pub stream: u32,
        pub grid: [u32; 3],
        pub block: [u32; 3],
        _memory: MaybeUninit<[u8; 16]>,
        pub correlation: u32,
    }

    #[repr(C)]
    pub struct Memcpy6 {
        pub kind: u32,
        pub direction: u8,
        _memory: MaybeUninit<[u8; 3]>,
        pub bytes: u64,
        pub start: u64,
        pub end: u64,
        pub device: u32,
        pub context: u32,
        pub stream: u32,
        pub correlation: u32,
    }

    pub type Callback = unsafe extern "C" fn(*mut c_void, u32, u32, *const c_void);
    pub type Request = unsafe extern "C" fn(*mut *mut u8, *mut usize, *mut usize);
    pub type Complete = unsafe extern "C" fn(*mut c_void, u32, *mut u8, usize, usize);

    native_api! {
        fn cuptiGetVersion(version: *mut u32) -> u32;
        fn cuptiGetTimestamp(timestamp: *mut u64) -> u32;
        fn cuptiSubscribe(subscriber: *mut *mut c_void, callback: Callback, data: *mut c_void) -> u32;
        fn cuptiUnsubscribe(subscriber: *mut c_void) -> u32;
        fn cuptiActivityRegisterCallbacks(request: Request, complete: Complete) -> u32;
        fn cuptiActivityEnable(kind: u32) -> u32;
        fn cuptiActivityDisable(kind: u32) -> u32;
        fn cuptiActivityEnableDriverApi(cbid: u32, enable: u8) -> u32;
        fn cuptiActivityGetNextRecord(buffer: *mut u8, valid: usize, record: *mut *mut u32) -> u32;
        fn cuptiActivityGetNumDroppedRecords(context: *mut c_void, stream: u32, count: *mut usize) -> u32;
        fn cuptiActivityFlushAll(flags: u32) -> u32;
        fn cuptiActivityPushExternalCorrelationId(domain: u32, id: u64) -> u32;
        fn cuptiActivityPopExternalCorrelationId(domain: u32, id: *mut u64) -> u32;
    }
}

/// ROCprofiler-SDK 1.1.0. The three version components describe the SDK, not ROCm.
#[cfg(feature = "hip")]
pub mod rocprofiler {
    use core::{
        ffi::{
            c_char,
            c_void,
        },
        mem::MaybeUninit,
    };

    pub const VERSION: (u32, u32, u32) = (1, 1, 0);
    pub const MEMORY_COPY: u32 = 13;
    pub const KERNEL_DISPATCH: u32 = 12;
    pub const DISPATCH_COMPLETE: u32 = 2;
    pub const EXIT: u32 = 2;

    #[repr(C)]
    pub struct Client {
        pub size: usize,
        pub name: *const c_char,
        pub handle: u32,
    }

    pub type Finalize = unsafe extern "C" fn(Client);
    #[repr(C)]
    pub struct Configuration {
        pub size: usize,
        pub initialize: unsafe extern "C" fn(Finalize, *mut c_void) -> i32,
        pub finalize: unsafe extern "C" fn(*mut c_void),
        pub data: *mut c_void,
    }

    #[repr(C)]
    pub struct CallbackRecord {
        pub context: u64,
        pub thread: u64,
        pub internal: u64,
        pub external: u64,
        _ancestor: MaybeUninit<u64>,
        pub kind: u32,
        pub operation: u32,
        pub phase: u32,
        pub payload: *const c_void,
    }

    #[repr(C)]
    pub struct Interval {
        pub size: usize,
        pub start: u64,
        pub end: u64,
    }

    #[repr(C)]
    pub struct Dispatch {
        pub interval: Interval,
        pub info_size: usize,
        pub agent: u64,
        pub queue: u64,
        pub kernel: u64,
        pub dispatch: u64,
        _memory: MaybeUninit<u64>,
        pub workgroup: [u32; 3],
        pub grid: [u32; 3],
    }

    #[repr(C)]
    pub struct CopyRecord {
        pub interval: Interval,
        pub destination: u64,
        pub source: u64,
        pub bytes: u64,
    }

    // Context IDs and user data are each one INTEGER-class 64-bit
    // value on this target (a single-field C struct or an untagged union).
    pub type Configure = unsafe extern "C" fn(u32, *const c_char, u32, *mut Client) -> *mut Configuration;
    pub type Receive = unsafe extern "C" fn(CallbackRecord, *mut u64, *mut c_void);

    native_api! {
        fn rocprofiler_get_version(major: *mut u32, minor: *mut u32, patch: *mut u32) -> u32;
        fn rocprofiler_get_timestamp(timestamp: *mut u64) -> u32;
        fn rocprofiler_force_configure(configure: Configure) -> u32;
        fn rocprofiler_create_context(context: *mut u64) -> u32;
        fn rocprofiler_start_context(context: u64) -> u32;
        fn rocprofiler_stop_context(context: u64) -> u32;
        fn rocprofiler_configure_callback_tracing_service(context: u64, kind: u32, ops: *const i32, count: usize, callback: Receive, data: *mut c_void) -> u32;
        fn rocprofiler_get_thread_id(thread: *mut u64) -> u32;
        fn rocprofiler_push_external_correlation_id(context: u64, thread: u64, id: u64) -> u32;
        fn rocprofiler_pop_external_correlation_id(context: u64, thread: u64, id: *mut u64) -> u32;
    }
}
