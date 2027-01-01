//! A WGPU provider for native devices and browser WebGPU using Clumsy's linked-LLVM shaders.
//!
//! This crate owns concrete device resources and runs the shader archives
//! that `clumsy-kernels` embeds as each module's WGPU variant. Consumers use
//! `clumsy-kernels/backend`; Tensor needs no WGPU-specific dispatch.
mod artifact;
mod device;
mod dispatch;
mod subgroup_order;
mod transfer;

#[cfg(all(feature = "verify-pipelines", not(target_arch = "wasm32")))]
pub use artifact::verify_pipelines;

use anyhow::Result;
use clumsy_kernels::{
    BackendKey,
    Module,
    Variant,
    backend::{
        Adapter,
        Backend,
        BufferSpec,
        ErasedDevice,
        Operation,
        PrepareOptions,
        TypedResource,
        UnsupportedOperation,
    },
};
use std::{
    ops::Range,
    rc::Rc,
};

pub const KEY: BackendKey = BackendKey::WGPU;

/// The binary family entries: arithmetic and comparisons.
pub fn binary_module() -> Module {
    Module::registered("binary")
}
/// The data family entries: copies, fills, casts, random fills, dropout,
/// FP8 block codecs, the U32 and I64 row sorts and the U8, U16, F16 and BF16
/// argsorts.
pub fn data_module() -> Module {
    Module::registered("data")
}
/// The ggml family, including GGML weight decoders for F32, F16 and BF16.
pub fn ggml_module() -> Module {
    Module::registered("ggml")
}
/// The nn family, including dense F32, BF16, F16 and FP8 products accumulated in F32.
pub fn nn_module() -> Module {
    Module::registered("nn")
}
/// The reduce family entries: sums, extrema, softmax, cumulative sums, cross
/// entropy, RMSNorm and LayerNorm, with backward entries for softmax, extrema,
/// cross entropy and the normalizations.
pub fn reduce_module() -> Module {
    Module::registered("reduce")
}
/// The ternary family entries: selection and fused multiply-add.
pub fn ternary_module() -> Module {
    Module::registered("ternary")
}
/// The unary family entries: activations and elementwise math over integer,
/// F16, BF16, F32, F64 and FP8 values.
pub fn unary_module() -> Module {
    Module::registered("unary")
}

/// Open a WebGPU device on the calling browser worker. Adapter and device
/// requests yield to its event loop. No native registration or CPU fallback.
#[cfg(target_arch = "wasm32")]
pub async fn open_browser() -> Result<Rc<dyn ErasedDevice>> {
    Ok(Rc::new(Adapter::<Wgpu>::new(device::Device::open_browser().await?)))
}

fn raw_device(device: &dyn ErasedDevice) -> Option<&wgpu::Device> {
    device
        .as_any()
        .downcast_ref::<Adapter<Wgpu>>()
        .map(|owner| &owner.device().raw)
}

/// Borrow the browser's actual `GPUDevice` for independent JavaScript work
/// on the same adapter. This grants no access to Tensor buffers. Don't destroy
/// the device or leave an error scope open across calls into Clumsy.
#[cfg(target_arch = "wasm32")]
pub fn webgpu_device(device: &dyn ErasedDevice) -> Option<&wgpu::webgpu::GpuDevice> {
    raw_device(device)?.as_webgpu()
}

/// Inspect the actual adapter without opening another execution owner.
pub fn adapter_info(device: &dyn ErasedDevice) -> Option<wgpu::AdapterInfo> {
    Some(raw_device(device)?.adapter_info())
}
/// Limits granted to this opened device, not the adapter's advertised maxima.
pub fn device_limits(device: &dyn ErasedDevice) -> Option<wgpu::Limits> {
    device
        .as_any()
        .downcast_ref::<Adapter<Wgpu>>()
        .map(|owner| owner.device().raw.limits())
}
/// Loading SPIR-V without WGPU's translation, which the provider requests on
/// a Vulkan 1.2 or newer adapter.
pub const SHADER_PASSTHROUGH: wgpu::Features = wgpu::Features::PASSTHROUGH_SHADERS;
/// Optional shader features enabled on Vulkan passthrough devices unless
/// `features=none`. Cooperative matrices additionally require Vulkan BF16
/// and a matching subgroup BF16 × BF16 → F32 tile. A record must fit the
/// enabled features, extensions, float controls and workgroup limits. Logical
/// subgroup operations also require ordered groups of 32 lanes; whole hardware
/// subgroup matrices do not depend on lane order.
pub const OPTIONAL_SHADER_FEATURES: wgpu::Features =
    artifact::SCALAR_FEATURES.union(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);

/// Optional pass timestamps for explicit timing, sampled fastrace durations
/// and measured BF16 RMSNorm grid selection on SPIR-V. Not a shader requirement.
pub const TIMESTAMP_QUERY: wgpu::Features = wgpu::Features::TIMESTAMP_QUERY;

/// Features enabled by this owner: at most [`SHADER_PASSTHROUGH`],
/// [`OPTIONAL_SHADER_FEATURES`] and [`TIMESTAMP_QUERY`].
pub fn device_features(device: &dyn ErasedDevice) -> Option<wgpu::Features> {
    Some(raw_device(device)?.features())
}

struct Wgpu;

// SAFETY: concrete handles preserve their exact declared logical extents. Queue
// submission retains resources; owned completion and staging survive cancellation.
// Preparation checks each view's access and root aliasing, and that all of
// its resource from the view on stays below the extent limit. A kernel
// launch's packet layout and its accesses inside those resources stay its
// caller's contract under `prepare`.
unsafe impl Backend for Wgpu {
    const KEY: BackendKey = KEY;
    type Device = device::Device;
    type Buffer = device::Buffer;
    type Module = artifact::Loaded;
    type Dispatch = dispatch::Dispatch;

    #[cfg(not(target_arch = "wasm32"))]
    fn init(arguments: &str) -> Result<Self::Device> {
        device::Device::open(arguments)
    }
    fn memory_domain(device: &Self::Device) -> Option<u64> {
        // Adapter indices can change with selection options. Use a reported
        // PCI address, not vendor/model or the string passed to open().
        let info = device.raw.adapter_info();
        let (domain, rest) = info.device_pci_bus_id.split_once(':')?;
        let (bus, rest) = rest.split_once(':')?;
        let (slot, function) = rest.split_once('.')?;
        let domain = u32::from_str_radix(domain, 16).ok()?;
        let bus = u8::from_str_radix(bus, 16).ok()?;
        let slot = u8::from_str_radix(slot, 16).ok()?;
        let function = function.parse::<u8>().ok()?;
        Some((u64::from(domain) << 24) | (u64::from(bus) << 16) | (u64::from(slot) << 8) | u64::from(function))
    }
    fn memory_info(device: &Self::Device) -> Result<Option<clumsy_kernels::backend::MemoryInfo>> {
        device.check_error()?;
        Ok(None)
    }
    async fn allocate(device: Rc<Self::Device>, spec: BufferSpec) -> Result<Self::Buffer> {
        #[cfg(feature = "fastrace")]
        let _span = clumsy_kernels::profiling::fastrace::Span::enter_with_local_parent("wgpu.allocate");
        device.allocate_uninitialized(spec).await
    }
    fn buffer_spec(buffer: &Self::Buffer) -> BufferSpec {
        buffer.spec
    }
    async unsafe fn write_fresh(device: Rc<Self::Device>, buffer: Rc<Self::Buffer>, bytes: Vec<u8>) -> Result<()> {
        if device.stage_fresh(&buffer, &bytes)? {
            return Ok(());
        }
        // SAFETY: the adapter has exclusive access to the entire fresh buffer.
        unsafe { Self::write(device, buffer, 0, bytes).await }
    }
    async unsafe fn write(
        device: Rc<Self::Device>,
        buffer: Rc<Self::Buffer>,
        offset: usize,
        bytes: Vec<u8>,
    ) -> Result<()> {
        #[cfg(feature = "fastrace")]
        let _span = clumsy_kernels::profiling::fastrace::Span::enter_with_local_parent("wgpu.write");
        // SAFETY: Adapter checked this range and caller holds its write grant.
        unsafe { transfer::write(device, buffer, offset, bytes).await }
    }
    async unsafe fn read(device: Rc<Self::Device>, buffer: Rc<Self::Buffer>, range: Range<usize>) -> Result<Vec<u8>> {
        #[cfg(feature = "fastrace")]
        let _span = clumsy_kernels::profiling::fastrace::Span::enter_with_local_parent("wgpu.read");
        // SAFETY: Adapter checked this range and caller holds its initialized read grant.
        unsafe { transfer::read(device, buffer, range).await }
    }
    async fn synchronize(device: Rc<Self::Device>) -> Result<()> {
        #[cfg(feature = "fastrace")]
        let _span = clumsy_kernels::profiling::fastrace::Span::enter_with_local_parent("wgpu.synchronize");
        device.check_error()?;
        device.submit([]);
        device.complete().await
    }
    fn supports(device: &Self::Device, operation: &Operation<'_>) -> Result<bool> {
        dispatch::supports(device, operation)
    }
    fn missing_variant(module: &Module) -> anyhow::Error {
        artifact::missing(module.name())
    }
    fn load_module(
        device: Rc<Self::Device>,
        module: &Module,
        variant: &Variant,
    ) -> impl std::future::Future<Output = Result<Self::Module>> + 'static {
        artifact::Loaded::load(device, module.name(), variant)
    }
    async unsafe fn prepare(
        device: &Rc<Self::Device>,
        operation: &Operation<'_>,
        resources: &[TypedResource<Self::Buffer>],
        module: Option<&Rc<Self::Module>>,
        options: PrepareOptions,
    ) -> Result<Self::Dispatch> {
        // SAFETY: the caller retains grants through preparation and each replay.
        let prepare = unsafe { dispatch::prepare(device, operation, resources, module, options) };
        #[cfg(feature = "fastrace")]
        let prepare = {
            use clumsy_kernels::profiling::fastrace::{
                Span,
                future::FutureExt,
            };
            let span = Span::enter_with_local_parent("wgpu.prepare").with_property(|| ("wgpu.entry", operation.name()));
            prepare.in_span(span)
        };
        prepare.await
    }
    unsafe fn run(device: &Rc<Self::Device>, dispatch: &mut Self::Dispatch) -> Result<()> {
        dispatch.run(device)
    }
    #[cfg(not(target_arch = "wasm32"))]
    unsafe fn time(
        device: &Rc<Self::Device>,
        dispatch: &mut Self::Dispatch,
        repetitions: usize,
    ) -> Result<Option<clumsy_kernels::profiling::DeviceTiming>> {
        // Explicit timing is synchronous. The readback drives its own device polling.
        clumsy_runtime::block_on_bare(dispatch.time(device, repetitions))
    }
}

fn unsupported(operation: &'static str) -> anyhow::Error {
    UnsupportedOperation {
        backend: KEY,
        operation,
    }
    .into()
}

#[cfg(not(target_arch = "wasm32"))]
#[clumsy_kernels::register_backend]
fn provider() -> clumsy_kernels::backend::DynamicDevice {
    clumsy_kernels::backend::DynamicDevice::of::<Wgpu>()
}
