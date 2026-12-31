//! Local CUDA/HIP resources. Generated native APIs are explicitly unsafe under sys.
//! Resource reference counts are Rc; handles cannot move between host threads.
//! HIP defaults to hipMalloc/hipFree. CUDA retains stream-ordered allocation when supported.
#![cfg_attr(any(feature = "cuda", feature = "hip", test), feature(local_waker))]

extern crate alloc;
mod activity;
mod backend;
mod discovery;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub mod environment;
pub mod file_io;
mod options;
pub mod profiling;
pub mod sys;
#[cfg(all(feature = "vendor-library", any(feature = "cuda", feature = "hip")))]
mod vendor;
pub use activity::{
    GpuActivity,
    GpuSensor,
};
pub use discovery::{
    DeviceInfo,
    DeviceListing,
};
mod graph;
mod reservation;
pub use reservation::DeviceReservation;
mod resource;
pub use graph::{
    ExecutableGraph,
    Graph,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
mod transfer;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub use transfer::{
    DeviceDestination,
    HostSlot,
    OwnedTransfer,
    PinnedHost,
    TransferPool,
    TransferStats,
};
#[cfg(any(feature = "cuda", feature = "hip", test))]
mod completion;
pub use backend::{
    AllocationKind,
    AllocationPoolMemory,
    Capabilities,
    Error,
    ErrorKind,
    GpuBackend,
    NativeApi,
    Result,
};
pub use clumsy_runtime::CompletionWake;
#[cfg(any(feature = "cuda", feature = "hip", test))]
pub use completion::Completion;
pub use options::{
    CompletionMode,
    DeviceOptions,
};
#[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
pub use resource::Lent;
pub use resource::{
    Allocation,
    Buffer,
    BufferView,
    CaptureFrame,
    CapturedGraph,
    Device,
    Event,
    Module,
    ReadLease,
    Stream,
    UseGuard,
    WriteLease,
};
#[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
pub mod blaslt;
#[cfg(feature = "cublaslt")]
pub mod cublaslt;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "hip")]
pub mod hip;
#[cfg(feature = "hipblaslt")]
pub mod hipblaslt;
#[cfg(feature = "cuda")]
pub use cuda::Cuda;
#[cfg(feature = "hip")]
pub use hip::Hip;
