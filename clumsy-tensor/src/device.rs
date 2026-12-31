//! Execution ownership, not just a physical GPU ordinal. Clones share one stream/cache.
use crate::Result;
use clumsy_compute::{
    TypedKernel,
    launch::LaunchDecision,
};
use clumsy_gpu_driver::{
    CompletionMode,
    DeviceOptions,
};
use clumsy_kernels::Module;
#[cfg(any(feature = "cuda", feature = "hip"))]
mod binary;
mod discovery;
#[cfg(feature = "dynamic")]
mod dynamic;
#[cfg(feature = "dynamic")]
pub use dynamic::DynamicDevice;
#[cfg(any(feature = "cuda", feature = "hip"))]
mod staging;
#[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
mod vendor;
pub use discovery::{
    DeviceInfo,
    DeviceListing,
    DeviceSelector,
};

/// Device-visible availability, not an accounting of this process's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceMemory {
    pub free_bytes: u64,
    pub total_bytes: u64,
}

/// An execution owner. Ordinary GPU constructors read `CLUMSY_GPU_COMPLETION`
/// once; explicit options bypass it. CPU has no GPU completion state.
/// New backend variants may be added; matches outside this crate need a fallback.
///
/// ```compile_fail,E0004
/// use clumsy_tensor::Device;
/// fn backend(owner: &Device) -> &str {
///     match owner {
///         Device::Cpu => "cpu",
///         #[cfg(feature = "cuda")]
///         Device::Cuda(_) => "cuda",
///         #[cfg(feature = "hip")]
///         Device::Hip(_) => "hip",
///     }
/// }
/// ```
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Device {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda(CudaDevice),
    #[cfg(feature = "hip")]
    Hip(HipDevice),
    #[cfg(feature = "dynamic")]
    Dynamic(DynamicDevice),
}
/// Formats the device as the selector `CLUMSY_DEVICE` and `Device::from_str`
/// accept: `cpu`, `cuda(N)`, `hip(N)` or a provider name with opaque arguments.
impl core::fmt::Display for Device {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => write!(f, "cuda({})", device.ordinal()),
            #[cfg(feature = "hip")]
            Self::Hip(device) => write!(f, "hip({})", device.ordinal()),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(device) => write!(f, "{device}"),
        }
    }
}

cfg_if::cfg_if! {
    if #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))] {
        /// Borrowed execution identity. Querying a Tensor/Storage does not clone
        /// its GPU owner; call [`DeviceRef::to_owned`] explicitly when ownership is needed.
        /// As with [`Device`], downstream matches need a fallback.
        ///
        /// ```compile_fail
        /// use clumsy_tensor::{DeviceRef, Tensor};
        /// fn escape(tensor: &Tensor) -> DeviceRef<'static> { tensor.device() }
        /// ```
        #[non_exhaustive]
        #[derive(Clone, Copy, Debug)]
        pub enum DeviceRef<'a> { Cpu, #[cfg(feature = "cuda")] Cuda(&'a CudaDevice), #[cfg(feature = "hip")] Hip(&'a HipDevice), #[cfg(feature = "dynamic")] Dynamic(&'a DynamicDevice), }
    } else {
        // An alias keeps the same lifetime-bearing API without a fake GPU
        // variant or an unused lifetime on the CPU-only zero-sized enum.
        mod cpu_ref {
            #[non_exhaustive]
            #[derive(Clone, Copy, Debug)]
            pub enum DeviceRef { Cpu }
        }
        /// Borrowed execution identity; CPU needs no state or ownership.
        /// As with [`Device`], downstream matches need a fallback.
        pub type DeviceRef<'a> = cpu_ref::DeviceRef;
    }
}
impl Device {
    /// Initialize a registered provider with opaque arguments. Clones share this
    /// owner; calling this constructor again creates a distinct execution owner.
    #[cfg(all(feature = "dynamic", not(target_arch = "wasm32")))]
    pub fn dynamic(name: &str, arguments: &str) -> Result<Self> {
        Ok(Self::Dynamic(DynamicDevice::open(name, arguments)?))
    }
    /// Borrow one GPU module on the device's stream. CPU has no native GPU module.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub fn with_module<R>(
        &self,
        module: &clumsy_kernels::Module,
        f: impl FnOnce(&mut clumsy_kernels::ModuleRuntime<'_>) -> Result<R>,
    ) -> Result<R> {
        match self {
            Self::Cpu => anyhow::bail!("GPU module execution requires a CUDA or HIP device"),
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => device.with_module(module, f),
            #[cfg(feature = "hip")]
            Self::Hip(device) => device.with_module(module, f),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => anyhow::bail!("native GPU module runtime requires CUDA or HIP"),
        }
    }
    /// Query device memory without synchronizing. CPU and providers without
    /// telemetry return None; a failed query remains an error.
    pub fn memory_info(&self) -> Result<Option<DeviceMemory>> {
        let values = match self {
            Self::Cpu => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => Some(device.context().memory_info()?),
            #[cfg(feature = "hip")]
            Self::Hip(device) => Some(device.context().memory_info()?),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(owner) => {
                return Ok(owner.erased().memory_info()?.map(|info| DeviceMemory {
                    free_bytes: info.free_bytes,
                    total_bytes: info.total_bytes,
                }));
            }
        };
        Ok(values.map(|(free, total): (usize, usize)| DeviceMemory {
            free_bytes: free as u64,
            total_bytes: total as u64,
        }))
    }
    #[cfg(feature = "hip")]
    pub fn hip(ordinal: usize) -> Result<Self> {
        Ok(Self::Hip(HipDevice::new(ordinal)?))
    }
    /// Open HIP with immutable options, bypassing `CLUMSY_GPU_COMPLETION`.
    #[cfg(feature = "hip")]
    pub fn hip_with_options(ordinal: usize, options: DeviceOptions) -> Result<Self> {
        Ok(Self::Hip(HipDevice::with_options(ordinal, options)?))
    }
    #[cfg(feature = "cuda")]
    pub fn cuda(ordinal: usize) -> Result<Self> {
        Ok(Self::Cuda(CudaDevice::new(ordinal)?))
    }
    /// Open CUDA with immutable options, bypassing `CLUMSY_GPU_COMPLETION`.
    #[cfg(feature = "cuda")]
    pub fn cuda_with_options(ordinal: usize, options: DeviceOptions) -> Result<Self> {
        Ok(Self::Cuda(CudaDevice::with_options(ordinal, options)?))
    }
    /// Lazy CUDA owner using prebuilt images (`Image::from_directory`) for their exact SM.
    #[cfg(feature = "cuda")]
    pub fn cuda_with_images(ordinal: usize, images: Vec<clumsy_kernels::Image>) -> Result<Self> {
        Ok(Self::Cuda(CudaDevice::with_images(ordinal, images)?))
    }
    /// Use prebuilt CUDA images and immutable options, bypassing `CLUMSY_GPU_COMPLETION`.
    #[cfg(feature = "cuda")]
    pub fn cuda_with_images_and_options(
        ordinal: usize,
        images: Vec<clumsy_kernels::Image>,
        options: DeviceOptions,
    ) -> Result<Self> {
        Ok(Self::Cuda(CudaDevice::with_images_and_options(
            ordinal, images, options,
        )?))
    }
    /// Lazy HIP owner using prebuilt code objects (`Image::from_directory`) for their exact processor.
    #[cfg(feature = "hip")]
    pub fn hip_with_images(ordinal: usize, images: Vec<clumsy_kernels::Image>) -> Result<Self> {
        Ok(Self::Hip(HipDevice::with_images(ordinal, images)?))
    }
    /// Use prebuilt HIP code objects and immutable options, bypassing `CLUMSY_GPU_COMPLETION`.
    #[cfg(feature = "hip")]
    pub fn hip_with_images_and_options(
        ordinal: usize,
        images: Vec<clumsy_kernels::Image>,
        options: DeviceOptions,
    ) -> Result<Self> {
        Ok(Self::Hip(HipDevice::with_images_and_options(ordinal, images, options)?))
    }
    /// Load a built-in or extension module into a native owner's ordinary cache.
    /// Dynamic kernel preparation retains its loaded module directly and does
    /// not expose an independent preload cache.
    pub fn preload(&self, module: &Module) -> Result<()> {
        match self {
            Self::Cpu => anyhow::bail!("the CPU owner cannot load device module {}", module.name()),
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => device.preload(module),
            #[cfg(feature = "hip")]
            Self::Hip(device) => device.preload(module),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => Err(crate::TensorError::UnsupportedBackend {
                operation: "dynamic module preload; retain a prepared kernel invocation",
            }
            .into()),
        }
    }
    /// Submit one typed entry of a module on this owner's stream, ordered with
    /// its tensor operations. The CPU owner runs no device modules.
    /// # Safety
    /// The contract of the backend's `launch`: A matches the entry's device ABI,
    /// every pointee and work fact satisfies it, addresses belong to this owner
    /// and their allocation guards stay alive through this call.
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(unused_variables))]
    pub unsafe fn launch<A, W>(
        &self,
        module: &Module,
        kernel: &TypedKernel<A, W>,
        args: &A,
        work: &W,
    ) -> Result<LaunchDecision> {
        match self {
            Self::Cpu => anyhow::bail!(
                "the CPU owner cannot launch device module {}::{}",
                module.name(),
                kernel.name()
            ),
            #[cfg(feature = "cuda")]
            // SAFETY: forwarded unchanged; this fn's caller upholds its `# Safety` contract, which is
            // CudaDevice::launch's: A matches the entry ABI, addresses belong to this owner, guards live.
            Self::Cuda(device) => unsafe { device.launch(module, kernel, args, work) },
            #[cfg(feature = "hip")]
            // SAFETY: forwarded unchanged; this fn's caller upholds its `# Safety` contract, which is
            // HipDevice::launch's: A matches the entry ABI, addresses belong to this owner, guards live.
            Self::Hip(device) => unsafe { device.launch(module, kernel, args, work) },
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => {
                anyhow::bail!("dynamic kernels require resource/value binding before native packet serialization")
            }
        }
    }
    /// Inspect the exact entry's launch on this owner without submitting it.
    #[cfg_attr(not(any(feature = "cuda", feature = "hip")), allow(unused_variables))]
    pub fn plan<A, W>(
        &self,
        module: &Module,
        kernel: &TypedKernel<A, W>,
        args: &A,
        work: &W,
    ) -> Result<LaunchDecision> {
        match self {
            Self::Cpu => anyhow::bail!(
                "the CPU owner cannot plan device module {}::{}",
                module.name(),
                kernel.name()
            ),
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => device.plan(module, kernel, args, work),
            #[cfg(feature = "hip")]
            Self::Hip(device) => device.plan(module, kernel, args, work),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => anyhow::bail!("dynamic kernels do not expose native launch decisions"),
        }
    }
    /// Borrow this execution owner without changing its reference count.
    ///
    /// A downstream match cannot assume it knows every [`DeviceRef`] variant:
    ///
    /// ```compile_fail,E0004
    /// use clumsy_tensor::{Device, DeviceRef};
    /// fn backend(owner: &Device) -> &'static str {
    ///     match owner.as_ref() {
    ///         DeviceRef::Cpu => "cpu",
    ///         #[cfg(feature = "cuda")]
    ///         DeviceRef::Cuda(_) => "cuda",
    ///         #[cfg(feature = "hip")]
    ///         DeviceRef::Hip(_) => "hip",
    ///     }
    /// }
    /// ```
    pub fn as_ref(&self) -> DeviceRef<'_> {
        match self {
            Self::Cpu => DeviceRef::Cpu,
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => DeviceRef::Cuda(device),
            #[cfg(feature = "hip")]
            Self::Hip(device) => DeviceRef::Hip(device),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(device) => DeviceRef::Dynamic(device),
        }
    }
    pub fn same_device(&self, other: &Self) -> bool {
        self.as_ref().same_device(&other.as_ref())
    }
    /// Immutable native GPU options shared by clones; CPU and dynamic owners
    /// have no native GPU completion state.
    pub fn options(&self) -> Option<DeviceOptions> {
        self.as_ref().options()
    }
    pub fn completion_mode(&self) -> Option<CompletionMode> {
        self.as_ref().completion_mode()
    }
    /// Planned pinned-host capacity of this owner's lazy transfer cache.
    /// Count it once per execution owner when admitting work. Temporary staging
    /// for larger or overlapping transfers is separate; CPU returns zero.
    pub fn transfer_staging_bytes(&self) -> u64 {
        self.as_ref().transfer_staging_bytes()
    }
    /// Cooperate with the caller's executor before CPU work.
    ///
    /// Uses `DeviceRef::cooperate` without cloning the execution owner. GPU
    /// owners complete immediately without submitting or waiting for work.
    pub async fn cooperate(&self) {
        self.as_ref().cooperate().await
    }
    /// Await submitted work; CPU execution is already complete. A GPU owner with
    /// blocking completion intentionally waits in poll. Native cancellation
    /// drains its completion before releasing resources and may block.
    pub async fn synchronize(&self) -> Result<()> {
        self.as_ref().synchronize().await
    }

    /// Whether this owner can complete work without progress from an outer
    /// executor. Check before admitting work whose cancellation must block.
    pub fn supports_blocking_drain(&self) -> bool {
        match self {
            Self::Cpu => true,
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => true,
            #[cfg(feature = "hip")]
            Self::Hip(_) => true,
            #[cfg(feature = "dynamic")]
            Self::Dynamic(owner) => {
                cfg!(all(feature = "wgpu", not(target_arch = "wasm32")))
                    && owner.erased().backend() == clumsy_kernels::BackendKey::WGPU
            }
        }
    }

    /// Drain submitted work without suspending, for cleanup and atomic reuse.
    /// Prefer [`Self::synchronize`] at an ordinary asynchronous boundary.
    pub fn drain(&self) -> Result<()> {
        match self {
            Self::Cpu => Ok(()),
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => Ok(device.stream().synchronize()?),
            #[cfg(feature = "hip")]
            Self::Hip(device) => Ok(device.stream().synchronize()?),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => {
                // WGPU polls its own queue and wakes the calling waker. An
                // arbitrary provider may depend on the suspended executor.
                anyhow::ensure!(self.supports_blocking_drain(), "cannot drain unsupported device {self}");
                clumsy_runtime::block_on_bare(self.synchronize())
            }
        }
    }

    /// Can this owner retain a submitted result independently of its waiter?
    pub fn supports_retained_completion(&self) -> bool {
        self.provider_owner().is_none()
    }

    /// Keep `value` alive through the recorded stream point, even if the
    /// waiting future is dropped after submission. CPU work is already done.
    pub async fn retain_until_complete<T: 'static>(&self, value: T) -> Result<T> {
        match self {
            Self::Cpu => Ok(value),
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => Ok(device.stream().completion()?.retain(value).await?),
            #[cfg(feature = "hip")]
            Self::Hip(device) => Ok(device.stream().completion()?.retain(value).await?),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => anyhow::bail!("cannot retain a result through completion on {self}"),
        }
    }
}
impl DeviceRef<'_> {
    /// Borrow native launch facts for matching a custom kernel's plan to
    /// ordinary operations. CPU and dynamic providers have no native GPU plan.
    pub fn native_gpu(&self) -> Option<&clumsy_compute::launch::Gpu> {
        match self {
            Self::Cpu => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => Some(device.gpu()),
            #[cfg(feature = "hip")]
            Self::Hip(device) => Some(device.gpu()),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => None,
        }
    }
    /// Immutable native GPU options retained by this owner; CPU and dynamic
    /// providers return None. A provider owns its own completion policy.
    pub fn options(&self) -> Option<DeviceOptions> {
        match self {
            Self::Cpu => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => Some(device.options()),
            #[cfg(feature = "hip")]
            Self::Hip(device) => Some(device.options()),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => None,
        }
    }
    pub fn completion_mode(&self) -> Option<CompletionMode> {
        self.options().map(|options| options.completion)
    }
    /// Planned pinned-host capacity, including before the cache is first used.
    pub fn transfer_staging_bytes(&self) -> u64 {
        match self {
            Self::Cpu => 0,
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => staging::CAPACITY,
            #[cfg(feature = "hip")]
            Self::Hip(_) => staging::CAPACITY,
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => 0,
        }
    }
    /// Whether a caller that can also run weight-only matmul should take
    /// scaled-FP8 operand GEMM on this execution owner; `clumsy_nn::Linear`
    /// asks for its tensorwide default. `crate::operation::linalg::scaled_mm` does not ask, so
    /// explicit calls and the DynamicRows and DynamicGroups policies run on a
    /// CUDA processor below SM89 too, widening FP8 inputs to F16. Tensor dtypes, shapes
    /// and loaded kernel resources are checked separately.
    pub fn selects_fp8_matmul(&self) -> bool {
        match self {
            Self::Cpu => true,
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => device.gpu().compute_capability >= (8, 9) && device.gpu().subgroup_size == 32,
            #[cfg(feature = "hip")]
            Self::Hip(device) => device.gpu().lanes().is_ok(),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => false,
        }
    }
    /// Acquire an owned handle explicitly; GPUs share, rather than recreate,
    /// the execution stream and loaded modules.
    pub fn to_owned(self) -> Device {
        match self {
            Self::Cpu => Device::Cpu,
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => Device::Cuda((*device).clone()),
            #[cfg(feature = "hip")]
            Self::Hip(device) => Device::Hip((*device).clone()),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(device) => Device::Dynamic((*device).clone()),
        }
    }
    pub fn same_device(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Cpu, Self::Cpu) => true,
            #[cfg(feature = "cuda")]
            (Self::Cuda(a), Self::Cuda(b)) => a.same_device(b),
            #[cfg(feature = "hip")]
            (Self::Hip(a), Self::Hip(b)) => a.same_device(b),
            #[cfg(feature = "dynamic")]
            (Self::Dynamic(a), Self::Dynamic(b)) => a.same_device(b),
            #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
            _ => false,
        }
    }
    /// Cooperate with the caller's executor before CPU work.
    ///
    /// CPU delegates to [`clumsy_runtime::cooperate`], which uses the local
    /// runtime's scheduling budget or yields once on another executor. GPU
    /// owners complete immediately without submitting or waiting for work.
    /// Call between synchronous CPU chunks, after releasing storage guards and
    /// before binding raw pointers; an individual kernel remains synchronous.
    pub async fn cooperate(&self) {
        match self {
            Self::Cpu => clumsy_runtime::cooperate().await,
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => {}
            #[cfg(feature = "hip")]
            Self::Hip(_) => {}
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => {}
        }
    }
    /// Wait for submitted work; CPU execution is already complete.
    pub async fn synchronize(&self) -> Result<()> {
        match self {
            Self::Cpu => Ok(()),
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => device.synchronize().await,
            #[cfg(feature = "hip")]
            Self::Hip(device) => device.synchronize().await,
            #[cfg(feature = "dynamic")]
            Self::Dynamic(device) => device.erased().synchronize().await,
        }
    }
}
impl PartialEq for Device {
    fn eq(&self, other: &Self) -> bool {
        self.same_device(other)
    }
}
impl Eq for Device {}
impl PartialEq for DeviceRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.same_device(other)
    }
}
impl Eq for DeviceRef<'_> {}

cfg_if::cfg_if! {
    if #[cfg(feature = "cuda")] {
        mod cuda;
        pub use cuda::CudaDevice;
    }
}

#[cfg(feature = "hip")]
mod hip;
#[cfg(feature = "hip")]
pub use hip::HipDevice;
