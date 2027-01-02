//! Typed backend implementations with local erased resources and deferred discovery.
//!
//! The provider registry contains descriptors, not open devices. Backend authors
//! implement [`Backend`]; [`Adapter`] owns erasure, initialized-owner checks and
//! dependency retention. Semantic operations do not require shader modules.
//! Tensor's storage guards remain responsible for access and publication.
//! On `wasm32`, use [`Adapter::new`] after asynchronous device setup. The
//! linker registry and its synchronous initializer are native-only.
mod adapter;
mod operation;
#[cfg(not(target_arch = "wasm32"))]
mod registry;
mod resource;

pub use adapter::Adapter;
pub use operation::{
    BinaryOperation,
    KernelOperation,
    KernelPacket,
    KernelView,
    MatmulOperation,
    Operation,
    TensorSpec,
    Value,
};
#[cfg(not(target_arch = "wasm32"))]
pub use registry::{
    DYNAMIC_DEVICES,
    DynamicDevice,
    initialize,
    with_providers,
};
pub use resource::{
    Access,
    AllocationId,
    BufferSpec,
    Format,
    Initialization,
    Owner,
    ResourceView,
    TypedResource,
};

use crate::{
    BackendId,
    BackendKey,
    Module,
    Variant,
    profiling::DeviceTiming,
};
use anyhow::Result;
use core::{
    future::Future,
    ops::Range,
    pin::Pin,
};
use std::{
    any::Any,
    boxed::Box,
    rc::Rc,
    vec::Vec,
};

/// Local asynchronous backend work. No executor or `Send` bound is imposed.
/// Owned transfers use `'static`; preparation may borrow operation metadata.
/// Dropping a future must remain memory-safe even after work has been submitted.
pub type LocalFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + 'a>>;

/// Invocation policy independent of backend measurement capability. A backend
/// may ignore tuning if it has no alternatives; bypass must not enroll a tuner.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrepareOptions {
    pub tuning: crate::TuningPolicy,
}
impl Default for PrepareOptions {
    fn default() -> Self {
        Self {
            tuning: crate::TuningPolicy::Enabled(crate::TuningLevel::Heuristic),
        }
    }
}

/// A declined capability, distinct from a loader, allocation or execution error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnsupportedOperation {
    pub backend: BackendKey,
    pub operation: &'static str,
}
impl core::fmt::Display for UnsupportedOperation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "backend {} does not support {}", self.backend, self.operation)
    }
}
impl std::error::Error for UnsupportedOperation {}

/// Current availability across the entire memory domain, net of live allocations.
/// A per-buffer limit or the size of the provider's own allocations is not this.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MemoryInfo {
    pub free_bytes: u64,
    pub total_bytes: u64,
}

/// A provider could not allocate memory but the device remains usable. Attach
/// as typed error context only for a recoverable shortage, never for invalid
/// descriptors, unsupported operations, query failures or a lost device.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AllocationPressure {
    pub backend: BackendKey,
}
impl core::fmt::Display for AllocationPressure {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} allocation ran out of memory", self.backend)
    }
}
impl std::error::Error for AllocationPressure {}

/// Concrete resources for one backend implementation. An initialized device is
/// a local execution/ordering owner, not just a hardware ordinal. Implementations
/// may support only transfers and selected semantic operations, using `()` for
/// Module when no shader loader exists. Timing is independent: after concrete
/// resource recovery, a backend may use `autotune` and its own measurement adapter.
///
/// # Safety
/// Report valid logical buffer extents. Allocations must not overlap other live
/// logical allocations. Preserve input bytes until their copy completes, and
/// return readback bytes only after completion. Transfer futures must be safe to
/// cancel. Allocation, module loading and preparation futures must also be safe
/// to cancel, retaining any resources used by submitted work. Submitted work must
/// retain resources or order their destruction until completion, including after
/// a failed enqueue or dispatch drop. Device/resource
/// destruction must not rediscover providers. Respect every declared access,
/// format and operation contract, or reject it before execution.
pub unsafe trait Backend: Sized + 'static {
    const KEY: BackendKey;
    type Device: 'static;
    type Buffer: 'static;
    type Module: 'static;
    type Dispatch: 'static;

    #[cfg(not(target_arch = "wasm32"))]
    fn init(arguments: &str) -> Result<Self::Device>;
    /// Stable provider-local ID shared by owners spending the same capacity.
    /// Return None if sharing is unknown. Never use this for resource access.
    fn memory_domain(_device: &Self::Device) -> Option<u64> {
        None
    }
    /// Non-synchronizing snapshot, or None when unavailable. Query errors
    /// must not be reported as unknown capacity or allocation pressure.
    fn memory_info(_device: &Self::Device) -> Result<Option<MemoryInfo>> {
        Ok(None)
    }
    fn allocate(device: Rc<Self::Device>, spec: BufferSpec) -> impl Future<Output = Result<Self::Buffer>> + 'static;
    fn buffer_spec(buffer: &Self::Buffer) -> BufferSpec;

    /// Initialize a fresh buffer before publication. The provider may order this
    /// copy with its first consumer; cancellation and staging obey [`Self::write`].
    /// # Safety
    /// The allocation has never been exposed or used. `bytes` covers it exactly.
    unsafe fn write_fresh(
        device: Rc<Self::Device>,
        buffer: Rc<Self::Buffer>,
        bytes: Vec<u8>,
    ) -> impl Future<Output = Result<()>> + 'static {
        // SAFETY: the entire unpublished allocation is exclusively writable.
        unsafe { Self::write(device, buffer, 0, bytes) }
    }
    /// Copies owned bytes into an already checked byte range. Completion may be
    /// asynchronous. No borrowed host staging is left with the device.
    /// # Safety
    /// The range is writable, in bounds and exclusively accessible through
    /// submission/completion as required by the backend's ordering contract.
    unsafe fn write(
        device: Rc<Self::Device>,
        buffer: Rc<Self::Buffer>,
        offset: usize,
        bytes: Vec<u8>,
    ) -> impl Future<Output = Result<()>> + 'static;
    /// # Safety
    /// The range is initialized, in bounds and readable without conflicting
    /// mutation until the read completes or cancellation safely releases it.
    unsafe fn read(
        device: Rc<Self::Device>,
        buffer: Rc<Self::Buffer>,
        range: Range<usize>,
    ) -> impl Future<Output = Result<Vec<u8>>> + 'static;
    fn synchronize(device: Rc<Self::Device>) -> impl Future<Output = Result<()>> + 'static;

    /// Admission from descriptors only, before transfers or resource binding.
    /// Return false for unsupported work; real initialization/runtime errors
    /// remain errors and must not trigger another backend's implementation.
    fn supports(_device: &Self::Device, _operation: &Operation<'_>) -> Result<bool> {
        Ok(false)
    }

    /// The error for a module that has no variant for this backend. A provider
    /// that knows where its variants come from names that source here.
    fn missing_variant(module: &Module) -> anyhow::Error {
        anyhow::anyhow!("module {} has no variant for {}", module.name(), Self::KEY)
    }

    /// Resolve descriptor data before returning the future. The future owns
    /// everything needed to load; catalogue borrows must not cross an await.
    fn load_module(
        _device: Rc<Self::Device>,
        _module: &Module,
        _variant: &Variant,
    ) -> impl Future<Output = Result<Self::Module>> + 'static {
        async {
            Err(UnsupportedOperation {
                backend: Self::KEY,
                operation: "shader module loading",
            }
            .into())
        }
    }
    /// Prepare once after checked recovery of every concrete resource. A backend
    /// may clone the supplied Rc handles, but the adapter also retains all of
    /// them until its prepared dispatch is dropped. Descriptor borrows may live
    /// through this future; copy any values needed by repeated execution.
    /// # Safety
    /// The operation metadata describes these buffers, and the caller holds the
    /// required initialization/access grants. Preparation may execute complete
    /// tuning trials under those grants, which remain valid until completion or
    /// cancellation of preparation. The same grants are required again for
    /// every `run`; an error does not promise untouched output.
    unsafe fn prepare(
        _device: &Rc<Self::Device>,
        operation: &Operation<'_>,
        _resources: &[TypedResource<Self::Buffer>],
        _module: Option<&Rc<Self::Module>>,
        _options: PrepareOptions,
    ) -> impl Future<Output = Result<Self::Dispatch>> {
        async move {
            Err(UnsupportedOperation {
                backend: Self::KEY,
                operation: operation.name(),
            }
            .into())
        }
    }
    /// Enqueue the complete prepared operation, including resets/reductions.
    /// # Safety
    /// The original operation/access contract holds for this repetition. The
    /// caller's grants outlive enqueue; backend retention/order covers completion.
    unsafe fn run(device: &Rc<Self::Device>, dispatch: &mut Self::Dispatch) -> Result<()>;

    /// Synchronously time a batch of complete repetitions on this device. Exclude
    /// preparation and host time. `None` declines timing without running anything.
    /// # Safety
    /// The grants and invocation contract of [`Self::run`] hold for every repetition.
    unsafe fn time(
        _device: &Rc<Self::Device>,
        _dispatch: &mut Self::Dispatch,
        _repetitions: usize,
    ) -> Result<Option<DeviceTiming>> {
        Ok(None)
    }
}

/// Opaque allocation owner. A view retains this root identity and expresses
/// its byte origin separately. Keeping a handle alive does not grant write access.
pub trait ErasedBuffer: Any {
    fn as_any(&self) -> &dyn Any;
    fn owner(&self) -> &Owner;
    fn allocation(&self) -> &AllocationId;
    fn spec(&self) -> BufferSpec;
}
/// Loaded executable for one initialized owner, separate from immutable artifacts.
pub trait ErasedModule: Any {
    fn as_any(&self) -> &dyn Any;
    fn owner(&self) -> &Owner;
}
/// Retained concrete invocation. Repetition performs no provider, artifact or
/// resource-type discovery; backend command encoding may still be necessary.
pub trait ErasedDispatch {
    fn owner(&self) -> &Owner;
    /// # Safety
    /// Every repetition obeys the access/initialization and alias contract used
    /// for preparation. Retained handles alone are not an access grant.
    unsafe fn run(&mut self) -> Result<()>;
    /// See [`Backend::time`].
    /// # Safety
    /// Uphold [`Self::run`]'s access contract throughout the batch.
    unsafe fn time(&mut self, repetitions: usize) -> Result<Option<DeviceTiming>>;
}
pub trait ErasedDevice: Any {
    fn as_any(&self) -> &dyn Any;
    fn owner(&self) -> &Owner;
    fn backend(&self) -> BackendKey;
    /// See [`Backend::memory_domain`]. Scope the ID to this backend.
    fn memory_domain(&self) -> Option<u64>;
    fn memory_info(&self) -> Result<Option<MemoryInfo>>;
    /// None is valid for a semantic-only provider without registered shaders.
    fn catalogue_backend(&self) -> Option<BackendId>;
    fn supports(&self, operation: &Operation<'_>) -> Result<bool>;
    fn allocate(&self, spec: BufferSpec) -> LocalFuture<'static, Box<dyn ErasedBuffer>>;
    /// Upload a complete lowered byte representation into a fresh allocation.
    /// Bytes are owned; a cancelled upload cannot leave a borrowed host pointer.
    fn upload(&self, spec: BufferSpec, bytes: Vec<u8>) -> LocalFuture<'static, Box<dyn ErasedBuffer>>;
    /// # Safety
    /// Hold exclusive access to the destination through this transfer's required
    /// ordering/completion boundary. On success only the supplied range is written.
    unsafe fn write(&self, view: ResourceView<'_>, bytes: Vec<u8>) -> LocalFuture<'static, ()>;
    /// # Safety
    /// Hold initialized readable access through completion; no overlapping writer
    /// may race the readback, including when its future is cancelled.
    unsafe fn readback(&self, view: ResourceView<'_>) -> LocalFuture<'static, Vec<u8>>;
    fn synchronize(&self) -> LocalFuture<'static, ()>;
    fn load_module(&self, module: &Module) -> LocalFuture<'static, Box<dyn ErasedModule>>;
    /// # Safety
    /// Layouts, logical origins, formats and a kernel packet's views describe the
    /// supplied ranges. Every actual read is initialized and every write has an
    /// exclusive grant. A kernel invocation must obey its entry's contract.
    /// Hold grants until this future completes or is cancelled; keep or reacquire
    /// them for every prepared run. The adapter retains resource lifetime but
    /// does not acquire Tensor storage borrows.
    unsafe fn prepare<'a>(
        &self,
        operation: Operation<'a>,
        resources: &[ResourceView<'_>],
        module: Option<&dyn ErasedModule>,
        options: PrepareOptions,
    ) -> LocalFuture<'a, Box<dyn ErasedDispatch>>;
}
