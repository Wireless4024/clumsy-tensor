//! Start with [`Tensor`] for values and views, [`TensorMut`] for shared mutation,
//! and [`operation`] for standalone operations such as [`operation::shape::cat`].
//!
//! CPU, CUDA and HIP share kernel bodies and launch arguments.
//! [`autograd`] records operation-owned
//! derivatives with explicit cotangent contracts and per-operation backend coverage.
//! GPU features remain optional.

// Private, method-only capability dispatch from runtime storage to BinaryOp<T>.
// No specialized associated types, pointer casts, or GPU implementation here.
#![feature(specialization)]
#![feature(cfg_overflow_checks)]
#![feature(allocator_ext)]
#![feature(stmt_expr_attributes)]
// Every `unsafe` block states its invariant; `unsafe fn` bodies rely on their `# Safety` contract.
#![warn(clippy::undocumented_unsafe_blocks)]
#![allow(incomplete_features)]
#![allow(async_fn_in_trait)]

// Retain the optional provider's distributed registrations in the final binary.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
extern crate clumsy_wgpu_backend as _;

pub mod bytes;
mod capabilities;
mod data;
// Temporary per-axis metadata only. Keep buffers spanning suspension points
// out of the future when the configured inline rank can be large.
type ShapeVec = smallvec::SmallVec<[usize; DynLayout::INLINE_RANK]>;
mod device;
#[cfg(feature = "dynamic")]
pub use device::DynamicDevice;
pub mod memory;
mod rng;
mod runtime;
pub use runtime::block_on;
pub mod transfer;
pub use capabilities::{
    DTypeCapabilities,
    OptimizerStateFormat,
};
pub use transfer::{
    FileBacking,
    FileChecksum,
    StoredBytes,
    StoredTensor,
    TransferCapacity,
    TransferJob,
    TransferLimits,
    TransferPermit,
    TransferQueue,
    TransferResult,
    TransferStats,
};
mod execution;
#[cfg(any(feature = "cuda", feature = "hip"))]
mod native_graph;
mod nn;
pub use nn::ProjectionInput;
pub mod paged;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub use native_graph::{
    NativeGraph,
    NativeGraphCapture,
};
mod cast;
mod columns;
mod conv;
mod indexing;
mod pooling;
mod reduce;
mod resize;
mod selection;
pub use clumsy_kernels::conv::Pool2dConfig;
pub use clumsy_kernels::conv::{
    Patch1dConfig,
    Patch2dConfig,
};
pub mod spectral;
pub use clumsy_kernels::data::row_sort::{
    Sort,
    SortOrder,
    SortStability,
};
mod dims;
pub mod dynamics;
mod layout;
#[cfg(not(target_arch = "wasm32"))]
pub mod mesh;
pub mod optim;
pub use dims::{
    D,
    Dim,
    Dims,
};
pub mod quantized;
mod storage;
pub use quantized::{
    Direct,
    EncodedBlock,
    Fp8Scale,
    QuantizationStrategy,
    QuantizeBuffers,
    QuantizePlan,
    QuantizedFormat,
    QuantizedType,
    StorageFormat,
};
pub mod cache;
mod pool;
pub mod tuning;
pub use clumsy_gpu_driver::file_io;
mod tensor;
mod vmap;
pub use vmap::{
    BatchedTensor,
    Vmap,
    vmap,
};
mod outputs;
mod tensor_mut;
mod upload;
pub use outputs::TensorOutputs;
pub use upload::{
    Upload,
    upload_many,
};
pub mod operation;
mod spec;
pub use spec::{
    GradientSpec,
    OutputSpec,
    ValueSpec,
};
pub mod amp;
pub mod capture;
mod display;
mod recording;

/// Tensor operations return context-preserving errors with opt-in backtraces.
/// Set `RUST_LIB_BACKTRACE=1` before starting the process and print errors with
/// `{:?}`. Structured causes remain accessible with `Error::downcast_ref`.
/// <https://docs.rs/anyhow/1.0.104/anyhow/struct.Error.html>
pub use anyhow::{
    Error,
    Result,
};
pub use clumsy_compute::nn::{
    Gemm,
    GemmKernelMode,
    GemmMode,
};
pub use clumsy_compute::ops::{
    Clamp,
    Gelu,
    GeluVariant,
    Sigmoid,
    SigmoidVariant,
    Silu,
    SiluVariant,
    Tanh,
    TanhVariant,
};
pub use clumsy_compute::{
    ArithmeticIdentity,
    Axes,
    DType,
    Scalar,
};
pub use clumsy_compute::{
    BF16,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
    InvalidScale,
    U24,
};
pub use clumsy_compute::{
    Cast,
    CastImpl,
    ExpansionCastError,
    FP16_NATIVE,
    FiniteFloat,
    Float,
    FloatBits,
    FloatConstants,
    IeeeFloat,
    ScalarBits,
    TryCastImpl,
};
pub use clumsy_gpu_driver::{
    CompletionMode,
    DeviceOptions,
};
pub use clumsy_kernels::Module;
pub use clumsy_kernels::conv::ConvTranspose2dConfig;
pub use clumsy_kernels::conv::{
    Conv1dConfig,
    Conv1dPadding,
    Conv2dConfig,
    ConvTranspose1dConfig,
};
pub use clumsy_kernels::profiling;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub use clumsy_kernels::{
    Image,
    Target,
};
pub use clumsy_kernels::{
    TuningLevel,
    TuningPolicy,
};
pub use device::{
    Device,
    DeviceInfo,
    DeviceListing,
    DeviceMemory,
    DeviceRef,
    DeviceSelector,
};
pub use layout::{
    DynLayout,
    LayoutError,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
pub use pool::PinnedTensor;
pub use pool::{
    AllocationPlan,
    PoolCache,
    PoolStats,
    PooledAllocation,
    TensorPool,
};
pub use pool::{
    FileImport,
    FileLoadBuffers,
    FileLoadCapacity,
    FileRange,
    Fp8FileRegion,
    UploadStream,
};
pub use pool::{
    HostBuffer,
    HostBufferCapacity,
    HostBufferRead,
    HostBufferWriter,
    HostBuffers,
};
pub use storage::{
    CpuAllocation,
    ReadRange,
    Storage,
    TensorElement,
    TensorRead,
    WriteRange,
};
pub use tuning::{
    do_tuning,
    without_tuning,
};
cfg_if::cfg_if! {
    if #[cfg(feature = "cuda")] {
        pub use device::CudaDevice;
        pub use storage::CudaAllocation;
    }
}
/// Entry-point and test attributes that run an `async fn` through
/// [`block_on`]. Only this crate is needed as a dependency; synchronous bodies
/// pass through unchanged, and `#[clumsy_tensor::test]` keeps Rust's ordinary
/// test semantics (`Result` returns, `ignore`, `should_panic`). A module that
/// glob-imports `clumsy_tensor::*` and also uses the bare `#[test]` attribute hits
/// a name ambiguity; import the attribute explicitly or write `#[core::prelude::v1::test]`.
///
/// ```
/// use clumsy_tensor::{Result, Tensor};
///
/// #[clumsy_tensor::main]
/// async fn main() -> Result<()> {
///     let x = Tensor::from_slice(&[1.0f32, 2.0], &[2])?;
///     let y = (&x * 2.0f32 + 1.0f32).await?;
///     assert_eq!(y.as_slice::<f32>()?, &[3.0, 5.0]);
///     Ok(())
/// }
/// ```
pub use clumsy_compute_macros::{
    tensor_main as main,
    tensor_test as test,
};
#[cfg(feature = "hip")]
pub use device::HipDevice;
pub use rng::{
    DropoutReplay,
    Rng,
};
#[cfg(feature = "hip")]
pub use storage::HipAllocation;
pub use tensor::{
    Pending,
    Tensor,
    TensorError,
};
pub use tensor_mut::TensorMut;

pub mod autograd;
pub use autograd::{
    GradStore,
    TensorId,
};

/// Suppress derivative recording.
///
/// Nested scopes restore the enclosing mode after polling, cancellation or unwind. This does not
/// copy/detach existing values or make mutations differentiable.
/// The future may borrow local state. Creating it does not activate the scope;
/// directly awaited work runs in the scope, independently scheduled tasks do not.
#[inline]
pub fn no_grad<F: core::future::Future>(work: F) -> impl core::future::Future<Output = F::Output> {
    recording::in_mode(false, work)
}

/// Reject an unsupported effect when this Tensor dependency is capturing. A
/// caught rejection still invalidates the active capture.
#[inline]
pub fn reject_capture(action: &'static str) -> Result<()> {
    capture::reject(action)
}

/// Name a forward scope. The name expression is evaluated only while capturing;
/// work is polled when awaited.
#[macro_export]
macro_rules! capture_scope {
    ($name:expr, $work:expr) => {
        async {
            if $crate::capture::is_active() {
                $crate::capture::scope($name, $work).await
            } else {
                ($work).await
            }
        }
    };
}
