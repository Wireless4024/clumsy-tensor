use clumsy_compute::launch::Backend;
use core::{
    ffi::{
        CStr,
        c_void,
    },
    fmt,
};

/// Status-code namespace. Libraries on the same backend do not share codes.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum NativeApi {
    Driver(Backend),
    BlasLt(Backend),
    RocR,
}
impl NativeApi {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Driver(backend) => backend.name(),
            Self::BlasLt(Backend::Cuda) => "cuBLASLt",
            Self::BlasLt(Backend::Hip) => "hipBLASLt",
            Self::RocR => "ROCr",
        }
    }
}
impl fmt::Display for NativeApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Driver failures with a shared recovery meaning. Unclassified native codes
/// and non-native errors remain `Other`; the original error and code are kept.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ErrorKind {
    OutOfMemory,
    NotFound,
    NoBinaryForGpu,
    NoDevice,
    Other,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AllocationKind {
    Synchronous,
    StreamOrdered,
}
/// Non-atomic statistics for the current pool used by ordinary stream-ordered
/// allocations. Pending frees may still be in use; no synchronization is implied.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AllocationPoolMemory {
    pub reserved_bytes: u64,
    pub used_bytes: u64,
}
impl AllocationPoolMemory {
    /// Sampled idle backing, not a reservation or a promise of contiguous space.
    pub fn reusable_bytes(self) -> u64 {
        self.reserved_bytes.saturating_sub(self.used_bytes)
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Capabilities {
    /// The device's report, not a statement that the allocator is qualified.
    pub memory_pools: bool,
    /// Immutable ordinary-allocation policy for this execution owner.
    pub allocation: AllocationKind,
}
#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Access(#[from] clumsy_runtime::buf::AccessError),
    #[error("{api} driver error {code}{detail}",detail=crate::sys::native_error_detail(*api,*code))]
    Native { api: NativeApi, code: u32 },
    #[error("{0}")]
    Invalid(&'static str),
    #[error("GPU admission: {0}")]
    DeviceLock(String),
    #[error("{0}")]
    Unsupported(&'static str),
    #[error(transparent)]
    Load(#[from] crate::sys::LoadError),
}
impl Error {
    pub fn code(&self) -> Option<u32> {
        match self {
            Self::Native { code, .. } => Some(*code),
            _ => None,
        }
    }
    /// Classify only the native driver statuses whose recovery is shared.
    /// BLAS and ROCr numbers are independent namespaces and remain `Other`.
    /// This does not load a library or initialize a device, including when the
    /// named backend is not enabled in this build.
    pub fn kind(&self) -> ErrorKind {
        match self {
            // Stable CUDA Driver/HIP runtime ABI values; SDK-backed tests keep
            // these classifications tied to the selected native declarations.
            Self::Native {
                api: NativeApi::Driver(_),
                code: 2,
            } => ErrorKind::OutOfMemory,
            Self::Native {
                api: NativeApi::Driver(_),
                code: 100,
            } => ErrorKind::NoDevice,
            Self::Native {
                api: NativeApi::Driver(_),
                code: 500,
            } => ErrorKind::NotFound,
            Self::Native {
                api: NativeApi::Driver(Backend::Cuda),
                code: 209,
            } => ErrorKind::NoBinaryForGpu,
            _ => ErrorKind::Other,
        }
    }
}
pub type Result<T> = core::result::Result<T, Error>;
pub(crate) mod sealed {
    pub trait Sealed {}
}

// The only implementations are this crate's native leaves. No raw ABI signatures
// are reproduced here: these are our resource operations over the selected ABI.
macro_rules! operations {
    ($($(#[$meta:meta])* $name:ident($($arg:ident:$ty:ty),*) -> $out:ty;)+) => {$(
        $(#[$meta])*
        #[doc(hidden)]
        /// # Safety
        /// Handles and memory must belong to this backend's retained device;
        /// extents, initialization, stream ordering and lifetimes must be valid.
        unsafe fn $name($($arg:$ty),*) -> $out;
    )+};
}
/// Native implementations behind the shared local resource owners. Sealed so
/// callers cannot supply an implementation that invalidates safe buffer methods.
pub trait GpuBackend: sealed::Sealed + fmt::Debug + 'static {
    type Native;
    type Api: 'static;
    type RawStream: Copy + fmt::Debug;
    type RawEvent: Copy + fmt::Debug;
    type RawModule: Copy + fmt::Debug;
    type RawFunction: Copy + fmt::Debug;
    type RawGraph: Copy;
    type RawGraphExec: Copy;
    type CaptureMode: Copy;
    type Attribute: Copy;
    const BACKEND: Backend;
    const CAPTURE_THREAD_LOCAL: Self::CaptureMode;
    /// Memory interface for local registration of this device's native allocations.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn fabric_memory(device: &Self::Native) -> clumsy_runtime::tagged::DeviceMemory;
    /// Export a synchronized, exclusively leased destination when supported.
    #[cfg(target_os = "linux")]
    fn export_destination(_buffer: &crate::Buffer<Self, u8>) -> std::io::Result<clumsy_runtime::buf::DmaBuf>
    where
        Self: Sized,
    {
        Err(std::io::ErrorKind::Unsupported.into())
    }
    /// Enumerate native ordinals/names without constructing resource owners.
    fn list() -> Result<alloc::vec::Vec<crate::DeviceInfo<usize>>>;
    fn open(ordinal: i32) -> Result<Self::Native>;
    fn api(device: &Self::Native) -> &'static Self::Api;
    fn device_properties(device: &Self::Native) -> Result<(Capabilities, clumsy_compute::launch::Gpu)>;
    fn default_stream() -> Self::RawStream;
    /// A portable registration is usable by every context of this backend.
    /// # Safety
    /// The device is current; pointer owns a valid host range through unregistration and all GPU use.
    unsafe fn host_register(device: &Self::Native, pointer: *mut c_void, bytes: usize, portable: bool) -> Result<()>;
    /// # Safety
    /// pointer is the registered base; all GPU access has completed. Unregister does not free host bytes.
    unsafe fn host_unregister(device: &Self::Native, pointer: *mut c_void) -> Result<()>;
    operations! {
        bind(device:&Self::Native)->Result<()>;
        close(device:&Self::Native)->Result<()>;
        device_sync(device:&Self::Native)->Result<()>;
        attribute(device:&Self::Native,attribute:Self::Attribute)->Result<i32>;
        retain_mempool_memory(device:&Self::Native)->Result<()>;
        stream_create(device:&Self::Native)->Result<Self::RawStream>;
        stream_destroy(device:&Self::Native,stream:Self::RawStream)->Result<()>;
        stream_sync(device:&Self::Native,stream:Self::RawStream)->Result<()>;
        capturing(device:&Self::Native,stream:Self::RawStream)->Result<bool>;
        begin_capture(device:&Self::Native,stream:Self::RawStream,mode:Self::CaptureMode)->Result<()>;
        end_capture(device:&Self::Native,stream:Self::RawStream)->Result<Self::RawGraph>;
        graph_destroy(device:&Self::Native,graph:Self::RawGraph)->Result<()>;
        graph_instantiate(device:&Self::Native,graph:Self::RawGraph)->Result<Self::RawGraphExec>;
        graph_exec_destroy(device:&Self::Native,graph:Self::RawGraphExec)->Result<()>;
        graph_upload(device:&Self::Native,graph:Self::RawGraphExec,stream:Self::RawStream)->Result<()>;
        graph_launch(device:&Self::Native,graph:Self::RawGraphExec,stream:Self::RawStream)->Result<()>;
        malloc(device:&Self::Native,stream:Self::RawStream,bytes:usize,kind:AllocationKind)->Result<u64>;
        free(device:&Self::Native,stream:Self::RawStream,address:u64,kind:AllocationKind)->Result<()>;
        htod(device:&Self::Native,stream:Self::RawStream,dst:u64,src:*const c_void,bytes:usize)->Result<()>;
        dtoh(device:&Self::Native,stream:Self::RawStream,dst:*mut c_void,src:u64,bytes:usize)->Result<()>;
        event_create(device:&Self::Native,timing:bool)->Result<Self::RawEvent>;
        event_record(device:&Self::Native,event:Self::RawEvent,stream:Self::RawStream)->Result<()>;
        event_query(device:&Self::Native,event:Self::RawEvent)->Result<bool>;
        event_sync(device:&Self::Native,event:Self::RawEvent)->Result<()>;
        event_elapsed(device:&Self::Native,start:Self::RawEvent,end:Self::RawEvent)->Result<f32>;
        event_destroy(device:&Self::Native,event:Self::RawEvent)->Result<()>;
        stream_wait(device:&Self::Native,stream:Self::RawStream,event:Self::RawEvent)->Result<()>;
        module_load(device:&Self::Native,image:*const c_void)->Result<Self::RawModule>;
        module_unload(device:&Self::Native,module:Self::RawModule)->Result<()>;
        function(device:&Self::Native,module:Self::RawModule,name:&CStr)->Result<Self::RawFunction>;
        #[cfg(target_os = "linux")]
        dtod(device:&Self::Native,stream:Self::RawStream,dst:u64,src:u64,bytes:usize)->Result<()>;
        #[cfg(target_os = "linux")]
        lend(device:&Self::Native,bytes:usize)->Result<Loan>;
        #[cfg(target_os = "linux")]
        borrow(device:&Self::Native,descriptor:std::os::fd::BorrowedFd<'_>,bytes:usize)->Result<(u64,u64)>;
        #[cfg(target_os = "linux")]
        unshare(device:&Self::Native,base:u64,bytes:usize,owner:u64)->Result<()>;
        #[cfg(target_os = "linux")]
        keeps_borrowed(device:&Self::Native)->Result<bool>;
        #[cfg(target_os = "linux")]
        card(device:&Self::Native)->Result<[u8;16]>;
    }
}
/// Device memory a backend made for another process on this host to map, as `lend` returns it.
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub struct Loan {
    pub base: u64,
    /// The whole extent, which a backend may have rounded up from the request.
    pub bytes: usize,
    /// The word `unshare` takes when the backend releases this memory by unmapping it. `None`
    /// is memory that `free` releases as a synchronous allocation.
    pub mapping: Option<u64>,
    /// Names the extent, from its first byte, to another process.
    pub descriptor: std::os::fd::OwnedFd,
}
