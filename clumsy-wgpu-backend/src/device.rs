//! Owner-local native completion and runtime-owned retirement.
use crate::artifact::{
    FloatControls,
    Grants,
    Independence,
    Loaded,
    Pipeline,
    Source,
    Subgroups,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_gpu_driver::DeviceReservation;
use clumsy_kernels::{
    Shaders,
    backend::BufferSpec,
};
use clumsy_runtime::{
    CompletionWake,
    Teardown,
    register_teardown,
};
use std::{
    cell::{
        Cell,
        OnceCell,
        RefCell,
    },
    future::{
        Future,
        poll_fn,
    },
    io,
    rc::Rc,
    sync::{
        Arc,
        Mutex,
        atomic::{
            AtomicBool,
            Ordering,
        },
    },
    task::{
        Context as TaskContext,
        Poll,
    },
};

/// WGSL of the built-in byte copy; its header states the packet and bindings.
pub(crate) const COPY_BYTES: &str = include_str!("copy_bytes.wgsl");
/// The built-in byte copy's `@workgroup_size`.
const COPY_WORKGROUP: u32 = 64;

/// `VK_MAKE_API_VERSION(0, 1, 2, 0)`. The builder emits SPIR-V 1.4, which a
/// device accepts without an extension from Vulkan 1.2 on.
const VULKAN_1_2: u32 = (1 << 22) | (2 << 12);
/// `VK_MAKE_API_VERSION(0, 1, 1, 0)`, the first instance version with
/// `vkGetPhysicalDeviceProperties2`.
const VULKAN_1_1: u32 = (1 << 22) | (1 << 12);
/// `VK_MAKE_API_VERSION(0, 1, 3, 0)`, the first device version that reports
/// the smallest subgroup it forms.
const VULKAN_1_3: u32 = (1 << 22) | (3 << 12);

/// The API version of the physical device behind a Vulkan adapter.
fn vulkan_version(adapter: &wgpu::Adapter) -> Option<u32> {
    // SAFETY: the guard only reads the properties WGPU recorded for this
    // adapter; nothing is destroyed or used through it.
    let adapter = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }?;
    Some(adapter.physical_device_capabilities().properties().api_version)
}

/// Read `properties` from the physical device behind a Vulkan adapter, whose
/// properties WGPU does not keep. `core` is the device version that made the
/// structure core. False, with the structure as it was, for an adapter that
/// is not Vulkan's or cannot report it.
fn properties(
    adapter: &wgpu::Adapter,
    core: u32,
    properties: &mut impl ash::vk::ExtendsPhysicalDeviceProperties2,
) -> bool {
    // SAFETY: the guard only reads what WGPU recorded for this adapter and
    // lends its instance and physical device to the query below; nothing is
    // destroyed or used through it afterwards.
    let Some(adapter) = (unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }) else {
        return false;
    };
    let instance = adapter.shared_instance();
    // The query is core in instance 1.1.
    if instance.instance_api_version() < VULKAN_1_1
        || adapter.physical_device_capabilities().properties().api_version < core
    {
        return false;
    }
    let mut chain = ash::vk::PhysicalDeviceProperties2::default().push_next(properties);
    // SAFETY: the guard keeps the instance and its physical device alive, the
    // instance version checked above has this command, and the chain is one
    // structure that outlives the call.
    unsafe {
        instance
            .raw_instance()
            .get_physical_device_properties2(adapter.raw_physical_device(), &mut chain);
    }
    true
}

/// What the subgroups of the driver behind a Vulkan adapter offer a compute
/// shader; nothing where the adapter cannot report them or the compute stage
/// has none. The provider never lets a pipeline's subgroup size vary, so a
/// shader sees the driver's default size, but its subgroups need not be
/// full: a driver may run fewer lanes together than that size. Where the
/// device reports the smallest subgroup it forms, that one counts.
fn subgroups(adapter: &wgpu::Adapter) -> Subgroups {
    use ash::vk;
    let mut subgroups = vk::PhysicalDeviceSubgroupProperties::default();
    if !properties(adapter, VULKAN_1_1, &mut subgroups)
        || !subgroups.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
    {
        return Subgroups::default();
    }
    let mut sizes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    Subgroups {
        operations: subgroups.supported_operations.as_raw(),
        smallest: if properties(adapter, VULKAN_1_3, &mut sizes) {
            sizes.min_subgroup_size
        } else {
            subgroups.subgroup_size
        },
    }
}

/// The float-controls execution modes the driver behind a Vulkan adapter
/// honors, core in Vulkan 1.2; an adapter that cannot report them honors none.
fn float_controls(adapter: &wgpu::Adapter) -> FloatControls {
    use ash::vk;
    let mut controls = vk::PhysicalDeviceFloatControlsProperties::default();
    if !properties(adapter, VULKAN_1_2, &mut controls) {
        return FloatControls::default();
    }
    let independence = |independence| match independence {
        vk::ShaderFloatControlsIndependence::ALL => Independence::All,
        vk::ShaderFloatControlsIndependence::TYPE_32_ONLY => Independence::Only32,
        _ => Independence::None,
    };
    FloatControls {
        // One row per mode in enumerant order, one column per width.
        honors: [
            [
                controls.shader_denorm_preserve_float16,
                controls.shader_denorm_preserve_float32,
                controls.shader_denorm_preserve_float64,
            ],
            [
                controls.shader_denorm_flush_to_zero_float16,
                controls.shader_denorm_flush_to_zero_float32,
                controls.shader_denorm_flush_to_zero_float64,
            ],
            [
                controls.shader_signed_zero_inf_nan_preserve_float16,
                controls.shader_signed_zero_inf_nan_preserve_float32,
                controls.shader_signed_zero_inf_nan_preserve_float64,
            ],
            [
                controls.shader_rounding_mode_rte_float16,
                controls.shader_rounding_mode_rte_float32,
                controls.shader_rounding_mode_rte_float64,
            ],
            [
                controls.shader_rounding_mode_rtz_float16,
                controls.shader_rounding_mode_rtz_float32,
                controls.shader_rounding_mode_rtz_float64,
            ],
        ]
        .map(|widths| widths.map(|honored| honored != vk::FALSE)),
        denormals: independence(controls.denorm_behavior_independence),
        rounding: independence(controls.rounding_mode_independence),
    }
}

/// The provider's device arguments: `adapter=<ordinal>` and
/// `features=<all|none>`, separated by commas, each at most once.
#[derive(Debug, PartialEq, Eq)]
struct Arguments {
    adapter: usize,
    /// Enable the optional shader features and pass timestamps the adapter offers.
    optional: bool,
}
impl Arguments {
    fn parse(text: &str) -> Result<Self> {
        let (mut adapter, mut optional) = (None, None);
        for argument in text.split(',').filter(|_| !text.is_empty()) {
            match argument.split_once('=') {
                Some(("adapter", ordinal)) if adapter.is_none() => {
                    adapter = Some(ordinal.parse().context("invalid WGPU adapter ordinal")?);
                }
                Some(("features", "all")) if optional.is_none() => optional = Some(true),
                Some(("features", "none")) if optional.is_none() => optional = Some(false),
                _ => anyhow::bail!(
                    "WGPU arguments are adapter=<ordinal> and features=<all|none>, each at most once, not {argument:?}"
                ),
            }
        }
        Ok(Self {
            adapter: adapter.unwrap_or(0),
            optional: optional.unwrap_or(true),
        })
    }
}

/// Whether the adapter loads the entries' SPIR-V directly. Only Vulkan takes
/// SPIR-V as passthrough code; Metal's passthrough wants MSL. WGPU offers the
/// feature on every Vulkan adapter, so the device's own version decides
/// whether it accepts the modules.
fn takes_spirv(adapter: &wgpu::Adapter) -> bool {
    adapter.features().contains(wgpu::Features::PASSTHROUGH_SHADERS)
        && vulkan_version(adapter).is_some_and(|version| version >= VULKAN_1_2)
}

// A fault stays visible to later device operations. Only an unobserved fault
// should turn a successful runtime drain into an execution error.
struct Fault {
    message: Box<str>,
    reported: bool,
}
impl Fault {
    fn new(message: String) -> Self {
        Self {
            message: message.into_boxed_str(),
            reported: false,
        }
    }

    fn report(&mut self) -> io::Error {
        self.reported = true;
        io::Error::other(self.message.to_string())
    }
}

/// The native APIs the provider opens. An Apple platform has Metal, and
/// Vulkan too when the Vulkan loader finds MoltenVK there.
const BACKENDS: wgpu::Backends = if cfg!(target_vendor = "apple") {
    wgpu::Backends::VULKAN.union(wgpu::Backends::METAL)
} else {
    wgpu::Backends::VULKAN
};

pub(crate) mod matrix;
#[cfg(feature = "fastrace")]
mod trace;

pub(crate) struct Device {
    pub raw: wgpu::Device,
    pub queue: wgpu::Queue,
    /// The driver takes SPIR-V modules as they are, without WGPU's translation.
    pub passthrough: bool,
    /// What a passthrough module may declare on this device.
    pub grants: Grants,
    passes_per_submission: usize,
    /// One extracted archive and lazy pipeline table per shader table.
    modules: RefCell<Vec<(&'static Shaders, Loaded)>>,
    /// Whether this device runs whole logical subgroups in invocation order, for each
    /// workgroup size [`crate::subgroup_order::ordered`] has checked.
    subgroup_order: RefCell<Vec<(u32, bool)>>,
    copy: OnceCell<Rc<Pipeline>>,
    // Release local handles/caches before the final native owner. The runtime
    // may retain that owner until submitted work is terminal on this thread.
    completion: Rc<Completion>,
}

struct Native {
    // Queue::drop waits for idle. Keep it until the cooperative drain proves
    // completion; Device::poll also needs a live queue to report QueueEmpty.
    queue: wgpu::Queue,
    raw: wgpu::Device,
    // Release admission only after native device destruction.
    _reservation: Option<DeviceReservation>,
}

// Amortize queue submission over short chains without holding an unbounded
// number of resources or waiting for the end of a long chain to start work.
fn passes_per_submission(adapter: &wgpu::Adapter) -> usize {
    use ash::vk;
    // On RADV even short batches increased device time for compute-heavy
    // passes enough to outweigh the host savings. Keep its immediate cadence.
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    if properties(adapter, VULKAN_1_2, &mut driver) && driver.driver_id == vk::DriverId::MESA_RADV {
        1
    } else {
        4
    }
}

struct Pending {
    encoder: wgpu::CommandEncoder,
    passes: usize,
}

struct Completion {
    pending: RefCell<Option<Pending>>,
    #[cfg(feature = "fastrace")]
    trace: trace::Trace,
    native: Option<Native>,
    fault: Arc<Mutex<Option<Fault>>>,
    clean: Cell<bool>,
}
impl Completion {
    /// Any direct commands (notably readback and explicit timing) follow all
    /// previously encoded passes in the same native submission.
    fn submit(&self, commands: impl IntoIterator<Item = wgpu::CommandBuffer>) {
        #[cfg(feature = "fastrace")]
        let _span = clumsy_kernels::profiling::fastrace::local::LocalSpan::enter_with_local_parent("wgpu.submit");
        let pending = self.pending.take().map(|batch| batch.encoder.finish());
        self.clean.set(false);
        self.native
            .as_ref()
            .unwrap()
            .queue
            .submit(pending.into_iter().chain(commands));
    }

    fn flush(&self) {
        if self.pending.borrow().is_some() {
            self.submit([]);
        }
        #[cfg(feature = "fastrace")]
        self.resolve_trace();
    }

    fn poll(&self) -> io::Result<bool> {
        let result = self.native.as_ref().unwrap().raw.poll(wgpu::PollType::Poll);
        match result {
            Ok(status) => {
                // A waiter for an older submission may poll while newer passes
                // have been encoded but haven't reached the native queue yet.
                let clean = status.is_queue_empty() && self.pending.borrow().is_none();
                self.clean.set(clean);
                Ok(clean)
            }
            Err(error) => {
                let mut fault = Fault::new(error.to_string());
                let error = fault.report();
                *self.fault.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(fault);
                Err(error)
            }
        }
    }
}
impl Teardown for Completion {
    fn poll_finish(&self, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        self.flush();
        if self.clean.get() || self.poll()? {
            return Poll::Ready(Ok(()));
        }
        CompletionWake.arm(cx);
        Poll::Pending
    }

    fn finish_blocking(&self) -> io::Result<()> {
        self.flush();
        if !self.clean.get() {
            self.native
                .as_ref()
                .unwrap()
                .raw
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(io::Error::other)?;
            self.clean.set(true);
        }
        Ok(())
    }

    fn take_work_error(&self) -> Option<io::Error> {
        self.fault
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_mut()
            .filter(|fault| !fault.reported)
            .map(Fault::report)
    }
}
impl Drop for Completion {
    fn drop(&mut self) {
        // Outside a runtime, or after an escaped owner submits new work, final
        // destruction still provides the same synchronous safety barrier.
        if let Err(error) = self.finish_blocking() {
            eprintln!("clumsy-wgpu: retaining native owner after drain failure: {error}");
            std::mem::forget(self.native.take());
            return;
        }
        if let Some(error) = self.take_work_error() {
            eprintln!("clumsy-wgpu: deferred work failed at final release: {error}");
        }
        if let Some(native) = self.native.take() {
            native.raw.destroy();
            drop(native);
        }
    }
}

/// The process's one instance. Creating an instance after the previous one
/// was destroyed loads each installed driver again, and after enough reloads
/// a driver library no longer fits glibc's static thread-local block: the
/// loader then skips that driver and its adapter is missing from the
/// enumeration. Opening devices one after another therefore shares the
/// instance instead of making one per device.
fn instance() -> &'static wgpu::Instance {
    static INSTANCE: std::sync::OnceLock<wgpu::Instance> = std::sync::OnceLock::new();
    INSTANCE.get_or_init(|| {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = BACKENDS;
        wgpu::Instance::new(descriptor)
    })
}

/// Whole weight tensors can exceed the portable buffer limits. A shader's
/// byte range ends below 2^31; the last word can include private padding.
fn requested_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    let buffer_size = adapter.max_buffer_size.min(1 << 31);
    let width = adapter
        .max_compute_workgroup_size_x
        .min(adapter.max_compute_invocations_per_workgroup)
        .min(1024);
    wgpu::Limits {
        max_buffer_size: buffer_size,
        max_storage_buffer_binding_size: adapter.max_storage_buffer_binding_size.min(buffer_size),
        // The packet itself takes a binding in addition to the tensor views.
        max_storage_buffers_per_shader_stage: adapter.max_storage_buffers_per_shader_stage,
        max_compute_workgroup_size_x: width,
        max_compute_invocations_per_workgroup: width,
        max_compute_workgroup_storage_size: adapter.max_compute_workgroup_storage_size,
        ..Default::default()
    }
}

pub(crate) struct Buffer {
    pub raw: wgpu::Buffer,
    pub spec: BufferSpec,
    pub padded: u64,
}

/// Every storage buffer is bound as a whole, including its private word padding.
pub(crate) fn storage_size(bytes: usize, limits: &wgpu::Limits) -> Result<u64> {
    let padded = u64::try_from(bytes)?
        .checked_add(3)
        .context("WGPU allocation size overflows")?
        & !3;
    let padded = padded.max(4);
    ensure!(
        padded <= limits.max_buffer_size && padded <= limits.max_storage_buffer_binding_size,
        "WGPU allocation exceeds storage-buffer limits"
    );
    Ok(padded)
}

impl Device {
    pub(crate) fn open(arguments: &str) -> Result<Self> {
        Self::try_open(arguments, false)?.context("WGPU hardware adapter is unavailable")
    }

    /// Device absence is not a driver failure during release qualification.
    pub(crate) fn try_open(arguments: &str, require_spirv: bool) -> Result<Option<Self>> {
        let Arguments {
            adapter: ordinal,
            optional,
        } = Arguments::parse(arguments)?;
        let reservation = DeviceReservation::from_env(
            "wgpu",
            i32::try_from(ordinal).context("WGPU adapter ordinal exceeds i32")?,
        )?;
        let mut adapters: Vec<_> = clumsy_runtime::block_on_bare(instance().enumerate_adapters(BACKENDS))
            .into_iter()
            .filter(|adapter| {
                matches!(
                    adapter.get_info().device_type,
                    wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
                )
            })
            .collect();
        // One GPU can appear once per API. Where a Vulkan adapter takes the
        // entries' SPIR-V as built, the Vulkan adapters replace the others.
        // Where none does, another API's adapters replace Vulkan ones that
        // would only run the WGSL translation.
        let vulkan = |adapter: &wgpu::Adapter| adapter.get_info().backend == wgpu::Backend::Vulkan;
        if require_spirv {
            adapters.retain(takes_spirv);
        } else if adapters.iter().any(takes_spirv) {
            adapters.retain(vulkan);
        } else if !adapters.iter().all(vulkan) {
            adapters.retain(|adapter| !vulkan(adapter));
        }
        let Some(adapter) = adapters.into_iter().nth(ordinal) else {
            return Ok(None);
        };
        let passthrough = takes_spirv(&adapter);
        // A passthrough module reaches the driver unchecked, so every optional
        // shader feature the adapter offers is enabled here, unless the
        // arguments decline them, and each record's requirements are compared
        // with the grant.
        let (mut features, float_controls, subgroups) = if passthrough && optional {
            (
                adapter.features() & crate::artifact::SCALAR_FEATURES,
                float_controls(&adapter),
                subgroups(&adapter),
            )
        } else {
            (wgpu::Features::empty(), FloatControls::default(), Subgroups::default())
        };
        if passthrough {
            features |= wgpu::Features::PASSTHROUGH_SHADERS;
        }
        // Pass timestamps are independent of the shader form and its record requirements.
        if optional {
            features |= adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        }
        let desc = wgpu::DeviceDescriptor {
            label: Some("clumsy-wgpu"),
            required_limits: requested_limits(&adapter.limits()),
            required_features: features,
            ..Default::default()
        };
        let (raw, queue, bf16_mma) = if passthrough
            && optional
            && let Some((raw, queue, grant)) = matrix::try_open(&adapter, desc.clone())?
        {
            (raw, queue, Some(grant))
        } else {
            let (raw, queue) =
                clumsy_runtime::block_on_bare(adapter.request_device(&desc)).context("open WGPU device")?;
            (raw, queue, None)
        };
        let grants = Grants {
            bf16_mma,
            features: raw.features(),
            workgroup_bytes: raw.limits().max_compute_workgroup_storage_size,
            float_controls,
            subgroups,
        };
        let fault = Arc::new(Mutex::new(None));
        raw.on_uncaptured_error(Arc::new({
            let fault = fault.clone();
            move |error| {
                *fault.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Fault::new(error.to_string()));
            }
        }));
        raw.set_device_lost_callback({
            let fault = fault.clone();
            move |reason, message| {
                *fault.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                    Some(Fault::new(format!("WGPU device lost ({reason:?}): {message}")));
            }
        });
        let completion = Rc::new(Completion {
            pending: RefCell::new(None),
            #[cfg(feature = "fastrace")]
            trace: trace::Trace::new(ordinal),
            native: Some(Native {
                queue: queue.clone(),
                raw: raw.clone(),
                _reservation: reservation,
            }),
            fault,
            clean: Cell::new(true),
        });
        register_teardown(completion.clone());
        Ok(Some(Self {
            raw,
            queue,
            completion,
            passthrough,
            grants,
            passes_per_submission: passes_per_submission(&adapter),
            modules: RefCell::new(Vec::new()),
            subgroup_order: RefCell::new(Vec::new()),
            copy: OnceCell::new(),
        }))
    }

    pub(crate) fn check_error(&self) -> Result<()> {
        let mut fault = self
            .completion
            .fault
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(fault) = fault.as_mut() {
            return Err(fault.report().into());
        }
        Ok(())
    }

    /// A finished pass retains its bindings in the encoder. Keep that encoder
    /// with the teardown owner, not the dispatch or a cancellable future.
    pub(crate) fn encode(
        &self,
        entry: &'static str,
        encode: impl FnOnce(&mut wgpu::CommandEncoder, Option<wgpu::ComputePassTimestampWrites<'_>>),
    ) {
        // A resource returned by an earlier invocation enrolls in the current
        // one on reuse. Repeated replay coalesces the same local registry entry.
        register_teardown(self.completion.clone());
        self.completion.clean.set(false);
        let full = {
            #[cfg(feature = "fastrace")]
            let _span = clumsy_kernels::profiling::fastrace::local::LocalSpan::enter_with_local_parent("wgpu.encode");
            let mut pending = self.completion.pending.borrow_mut();
            let batch = pending.get_or_insert_with(|| Pending {
                encoder: self
                    .raw
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(entry) }),
                passes: 0,
            });
            #[cfg(feature = "fastrace")]
            self.trace_pass(entry, |writes| encode(&mut batch.encoder, writes));
            #[cfg(not(feature = "fastrace"))]
            encode(&mut batch.encoder, None);
            batch.passes += 1;
            batch.passes == self.passes_per_submission
        };
        if full {
            self.completion.submit([]);
        }
    }

    pub(crate) fn submit(&self, commands: impl IntoIterator<Item = wgpu::CommandBuffer>) {
        register_teardown(self.completion.clone());
        self.completion.submit(commands);
    }

    pub(crate) fn write_buffer(&self, buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]) -> Result<()> {
        // WGPU places queue writes *before* the next submission's commands.
        // Submit older readers and writers before staging a newer upload.
        self.completion.flush();
        self.check_error()?;
        self.queue.write_buffer(buffer, offset, bytes);
        Ok(())
    }

    /// Capture the current queue boundary now, even if the returned future is
    /// polled later. Subsequent submissions cannot extend this wait. WGPU calls
    /// the marker after this boundary's mapping callbacks; polling stays local.
    pub(crate) fn complete(&self) -> impl Future<Output = Result<()>> + '_ {
        self.completion.flush();
        let done = Arc::new(AtomicBool::new(false));
        self.queue.on_submitted_work_done({
            let done = done.clone();
            move || done.store(true, Ordering::Release)
        });
        poll_fn(move |cx| {
            if !done.load(Ordering::Acquire) {
                self.completion.poll()?;
            }
            self.check_error()?;
            if done.load(Ordering::Acquire) {
                Poll::Ready(Ok(()))
            } else {
                CompletionWake.arm(cx);
                Poll::Pending
            }
        })
    }

    /// Scope stacks are thread-local, so create and pop every scope before any
    /// await. Another local task must never inherit this operation's scopes.
    pub(crate) async fn checked<T>(&self, create: impl FnOnce() -> T) -> Result<T> {
        self.check_error()?;
        let allocation = self.raw.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal = self.raw.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = self.raw.push_error_scope(wgpu::ErrorFilter::Validation);
        let value = create();
        let validation = validation.pop();
        let internal = internal.pop();
        let allocation = allocation.pop();
        let errors = [validation.await, internal.await, allocation.await];
        check_scopes(self.check_error(), errors)?;
        Ok(value)
    }

    pub(crate) async fn allocate(&self, spec: BufferSpec) -> Result<Buffer> {
        let limits = self.raw.limits();
        ensure!(
            spec.alignment() <= limits.min_storage_buffer_offset_alignment as usize,
            "WGPU allocation alignment exceeds the portable storage-buffer guarantee"
        );
        let padded = storage_size(spec.bytes(), &limits)?;
        let raw = self
            .checked(|| {
                self.raw.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("clumsy storage"),
                    size: padded,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .await?;
        // WebGPU zero-initializes the physical allocation, including the private
        // padded tail required by packed masked stores. Logical extent stays exact.
        Ok(Buffer { raw, spec, padded })
    }

    pub(crate) fn module(&self, name: &'static str, shaders: &'static Shaders) -> Result<Loaded> {
        let mut modules = self.modules.borrow_mut();
        if let Some((_, loaded)) = modules.iter().find(|(known, _)| core::ptr::eq(*known, shaders)) {
            return Ok(loaded.clone());
        }
        let loaded = Loaded::extract(self.passthrough, name, shaders)?;
        modules.push((shaders, loaded.clone()));
        Ok(loaded)
    }

    /// What the subgroup order check found for a workgroup of this size, if it ran.
    pub(crate) fn subgroup_order(&self, workgroup: u32) -> Option<bool> {
        let subgroup_order = self.subgroup_order.borrow();
        subgroup_order
            .iter()
            .find(|(known, _)| *known == workgroup)
            .map(|known| known.1)
    }

    /// Keep the subgroup order check's answer for a workgroup of this size.
    pub(crate) fn note_subgroup_order(&self, workgroup: u32, ordered: bool) {
        if self.subgroup_order(workgroup).is_none() {
            self.subgroup_order.borrow_mut().push((workgroup, ordered));
        }
    }

    /// The provider's built-in byte copy, independent of the image store.
    pub(crate) async fn byte_copy(&self) -> Result<Rc<Pipeline>> {
        if let Some(pipeline) = self.copy.get() {
            return Ok(pipeline.clone());
        }
        let pipeline = Pipeline::create(
            self,
            "clumsy_wgpu_copy_bytes",
            Source::Wgsl(COPY_BYTES),
            COPY_WORKGROUP,
            &[false, true],
        )
        .await?;
        Ok(self.copy.get_or_init(|| Rc::new(pipeline)).clone())
    }
}

/// An unhealthy device or a bad descriptor wins over a simultaneous OOM.
/// Only the scoped WGPU shortage preserves a usable execution owner.
fn check_scopes(health: Result<()>, errors: [Option<wgpu::Error>; 3]) -> Result<()> {
    health?;
    match errors.into_iter().flatten().next() {
        Some(error @ wgpu::Error::OutOfMemory { .. }) => {
            Err(error).context(clumsy_kernels::backend::AllocationPressure { backend: crate::KEY })
        }
        Some(error) => Err(error.into()),
        None => Ok(()),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        KEY,
        transfer,
    };
    use clumsy_compute::DType;
    use clumsy_kernels::{
        Module,
        backend::Format,
        catalogue,
    };
    use clumsy_runtime::{
        Backend,
        Runtime,
    };
    use std::{
        cell::RefCell,
        future::pending,
        task::Waker,
        thread::{
            self,
            ThreadId,
        },
    };

    // `OpCapability` enumerants.
    const FLOAT16: u32 = 9;
    const INT64: u32 = 11;
    const GROUP_NON_UNIFORM: u32 = 61;
    /// Subgroup basics, ballot and shuffle as `VkSubgroupFeatureFlags`: what
    /// the subgroup order check itself uses.
    const ORDER_CHECK_OPERATIONS: u32 = 0b1_1001;
    /// The `SignedZeroInfNanPreserve` execution mode for 32-bit floats.
    const NAN_PRESERVED_F32: [u32; 2] = [4461, 32];

    #[test]
    fn only_isolated_scoped_oom_is_recoverable() {
        use clumsy_kernels::backend::AllocationPressure;
        let oom = || {
            Some(wgpu::Error::OutOfMemory {
                source: "allocation".into(),
            })
        };
        let error = check_scopes(Ok(()), [None, None, oom()]).unwrap_err();
        assert_eq!(error.downcast_ref::<AllocationPressure>().unwrap().backend, KEY);
        assert!(error.is::<wgpu::Error>());
        let invalid = wgpu::Error::Validation {
            source: "validation".into(),
            description: "out of memory".into(),
        };
        let internal = wgpu::Error::Internal {
            source: "internal".into(),
            description: "out of memory".into(),
        };
        for result in [
            check_scopes(Ok(()), [Some(invalid), None, oom()]),
            check_scopes(Ok(()), [None, Some(internal), oom()]),
            check_scopes(Err(anyhow::anyhow!("device lost")), [None, None, oom()]),
        ] {
            assert!(!result.unwrap_err().is::<AllocationPressure>());
        }
    }

    #[test]
    fn storage_buffers_negotiate_whole_weight_bindings() {
        let adapter = wgpu::Limits {
            max_buffer_size: 1 << 30,
            max_storage_buffer_binding_size: 512 << 20,
            max_storage_buffers_per_shader_stage: 9,
            ..Default::default()
        };
        let limits = requested_limits(&adapter);
        assert!(limits.check_limits(&adapter));
        assert_eq!(limits.max_storage_buffers_per_shader_stage, 9);
        assert_eq!(storage_size(485 << 20, &limits).unwrap(), 485 << 20);
        assert!(storage_size((512 << 20) + 1, &limits).is_err());
    }

    #[test]
    fn workgroup_storage_follows_the_adapter() {
        for kib in [16, 24, 32, 48, 96] {
            let adapter = wgpu::Limits {
                max_compute_workgroup_storage_size: kib * 1024,
                ..Default::default()
            };
            let limits = requested_limits(&adapter);
            assert!(limits.check_limits(&adapter));
            assert_eq!(limits.max_compute_workgroup_storage_size, kib * 1024);
        }
    }

    #[test]
    fn workgroup_limits_negotiate_supported_shader_widths() {
        for (x, invocations, expected) in [
            (128, 256, 128),
            (256, 1024, 256),
            (1024, 512, 512),
            (512, 1024, 512),
            (1024, 768, 768),
            (1024, 1024, 1024),
            (2048, 4096, 1024),
        ] {
            let adapter = wgpu::Limits {
                max_compute_workgroup_size_x: x,
                max_compute_invocations_per_workgroup: invocations,
                // This adapter capability requires a feature the provider does
                // not request. Copying all adapter limits would be invalid.
                max_immediate_size: 128,
                ..Default::default()
            };
            let mut requested = requested_limits(&adapter);
            assert!(requested.check_limits(&adapter));
            assert_eq!(requested.max_compute_workgroup_size_x, expected);
            assert_eq!(requested.max_compute_invocations_per_workgroup, expected);
            requested.max_compute_workgroup_size_x = wgpu::Limits::default().max_compute_workgroup_size_x;
            requested.max_compute_invocations_per_workgroup =
                wgpu::Limits::default().max_compute_invocations_per_workgroup;
            assert_eq!(
                requested,
                wgpu::Limits::default(),
                "unrelated limits keep their defaults"
            );
        }
    }

    /// This device's loaded form of a registered module.
    pub(crate) async fn load(device: &Rc<Device>, descriptor: &Module) -> Result<Loaded> {
        catalogue::with_variant(descriptor, KEY, |_, variant| {
            let variant = variant.ok_or_else(|| crate::artifact::missing(descriptor.name()))?;
            Ok::<_, anyhow::Error>(Loaded::load(device.clone(), descriptor.name(), variant))
        })?
        .await
    }

    fn marker(device: &Device, threads: &Arc<Mutex<Vec<ThreadId>>>) {
        let threads = threads.clone();
        device.queue.on_submitted_work_done(move || {
            threads
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(thread::current().id());
        });
    }

    fn assert_local_callbacks(threads: &Arc<Mutex<Vec<ThreadId>>>, expected: usize) {
        let threads = threads.lock().unwrap().clone();
        assert_eq!(threads.len(), expected);
        assert!(threads.iter().all(|id| *id == thread::current().id()));
        eprintln!(
            "WGPU_LOCAL_CALLBACKS count={} thread={:?}",
            threads.len(),
            thread::current().id()
        );
    }

    #[test]
    fn the_byte_copy_declares_the_workgroup_the_host_launches() {
        assert!(COPY_BYTES.contains(&format!("@compute @workgroup_size({COPY_WORKGROUP})\n")));
        assert!(COPY_BYTES.contains(&format!("groups.x * {COPY_WORKGROUP}u;")));
    }

    #[test]
    fn arguments_name_the_adapter_and_whether_optional_features_are_enabled() {
        let parsed = |adapter, optional| Arguments { adapter, optional };
        assert_eq!(Arguments::parse("").unwrap(), parsed(0, true));
        assert_eq!(Arguments::parse("adapter=2").unwrap(), parsed(2, true));
        assert_eq!(Arguments::parse("features=none").unwrap(), parsed(0, false));
        assert_eq!(Arguments::parse("features=all,adapter=1").unwrap(), parsed(1, true));
        for malformed in [
            "adapter",
            "adapter=-1",
            "adapter=0,adapter=1",
            "features=some",
            "features=none,features=none",
            "adapter=0,",
            "device=0",
        ] {
            assert!(Arguments::parse(malformed).is_err(), "{malformed}");
        }
    }

    /// The F16 binary entries, which compute in `half` values, every strided
    /// unary one in a native-Int64 build, and an entry that
    /// computes in 32-bit floats, whose NaNs its native record keeps, are
    /// published with that native record ahead of the portable one. So is the
    /// full sum, whose native record also folds logical groups with hardware shuffles. A
    /// build that lost one fails without a device.
    #[cfg(any(feature = "spirv", all(feature = "default", not(target_arch = "wasm32"))))]
    #[test]
    fn the_entries_with_a_native_form_have_a_native_and_a_portable_record() {
        const SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
        const GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
        let shaders = |module: clumsy_kernels::Module| {
            catalogue::with_catalogue(|catalogue| {
                let module = catalogue.module_id(module.name())?;
                catalogue.variant(catalogue.backend(KEY)?, module)?.shaders()
            })
            .expect("the module has shaders")
        };
        let binary = shaders(crate::binary_module());
        for name in [
            "clumsy_add_f16_contiguous",
            "clumsy_mul_f16_contiguous",
            "clumsy_sub_f16_contiguous",
        ] {
            let entry = binary.entries.iter().find(|entry| entry.name == name);
            let half: Option<Vec<bool>> = entry.map(|entry| {
                entry
                    .records
                    .iter()
                    .map(|record| record.capabilities.contains(&FLOAT16))
                    .collect()
            });
            assert_eq!(half.as_deref(), Some(&[true, false][..]), "{name}");
        }
        // What each record of an entry asks: its capabilities and its modes.
        let asks = |entry: &clumsy_kernels::ShaderEntry| -> Vec<(&[u32], &[[u32; 2]])> {
            entry
                .records
                .iter()
                .map(|record| (record.capabilities, record.modes))
                .collect()
        };
        let nothing: (&[u32], &[[u32; 2]]) = (&[], &[]);
        let unary = shaders(crate::unary_module());
        let named = |name: &str| {
            let entry = unary.entries.iter().find(|entry| entry.name == name);
            asks(entry.unwrap_or_else(|| panic!("{name} is published")))
        };
        // A preferred record that computes in 32-bit floats keeps their NaNs.
        // Strided indexing keeps I64 only in a native-Int64 build. The embedded
        // catalogue can come from either supported build policy.
        let keeps_nan: &[[u32; 2]] = &[NAN_PRESERVED_F32];
        assert_eq!(
            named("clumsy_tanh_f32_contiguous"),
            [(&[SIGNED_ZERO_INF_NAN_PRESERVE][..], keeps_nan), nothing]
        );
        let identity = named("clumsy_identity_f32_strided");
        let native_int64 = identity == [(&[INT64][..], nothing.1), nothing];
        if !native_int64 {
            assert_eq!(identity, [nothing]);
        }
        let strided_capabilities = if native_int64 {
            &[INT64, SIGNED_ZERO_INF_NAN_PRESERVE][..]
        } else {
            &[SIGNED_ZERO_INF_NAN_PRESERVE][..]
        };
        assert_eq!(
            named("clumsy_tanh_f32_strided"),
            [(strided_capabilities, keeps_nan), nothing]
        );
        // A BF16 entry computes in 32-bit floats, so it asks what an F32 entry does.
        assert_eq!(
            named("clumsy_silu_bf16_contiguous"),
            named("clumsy_tanh_f32_contiguous")
        );
        assert_eq!(named("clumsy_identity_f32_contiguous"), [nothing]);
        // The full sum and the RMSNorm workgroup entry fold a logical subgroup through
        // subgroup shuffles in their native record and through workgroup
        // memory in their portable one.
        let reduce = shaders(crate::reduce_module());
        for name in [
            "clumsy_sum_all_f32_inline",
            "clumsy_rmsnorm_bf16_workgroup",
            "clumsy_rmsnorm_f32_workgroup",
        ] {
            let entry = reduce
                .entries
                .iter()
                .find(|entry| entry.name == name)
                .unwrap_or_else(|| panic!("{name} is published"));
            assert_eq!(
                asks(entry),
                [
                    (
                        &[
                            GROUP_NON_UNIFORM,
                            GROUP_NON_UNIFORM_SHUFFLE,
                            SIGNED_ZERO_INF_NAN_PRESERVE
                        ][..],
                        keeps_nan
                    ),
                    nothing
                ],
                "{name}"
            );
        }
        // The matrix product accumulates in 32-bit floats. Its packed BF16
        // transfers retain I64 only under the native-Int64 policy.
        let nn = shaders(crate::nn_module());
        let product = nn
            .entries
            .iter()
            .find(|entry| entry.name == "clumsy_matmul_bf16_f32_inline")
            .expect("the BF16 product is published");
        assert_eq!(asks(product), [(strided_capabilities, keeps_nan), nothing]);
        // These named entries promise portable fallbacks. Source discovery can
        // also publish native-only entries, such as F64 arithmetic.
    }

    /// The arguments a native test opens its device with: the adapter
    /// `CLUMSY_DEVICE` names as `wgpu(adapter=<ordinal>)`, the first one when
    /// it is unset, then `features` when the test asks for a feature set. A
    /// test chooses its own features, so the selector's are checked and not
    /// used.
    pub(crate) fn selected(features: &str) -> Result<String> {
        let adapter = match std::env::var("CLUMSY_DEVICE") {
            Ok(selector) => {
                let arguments = selector
                    .trim()
                    .strip_prefix("wgpu")
                    .and_then(|rest| match rest {
                        "" => Some(""),
                        rest => rest.strip_prefix('(')?.strip_suffix(')'),
                    })
                    .with_context(|| format!("CLUMSY_DEVICE is {selector:?}, not wgpu or wgpu(<arguments>)"))?;
                Arguments::parse(arguments)?.adapter
            }
            Err(std::env::VarError::NotPresent) => 0,
            Err(error) => return Err(error).context("read CLUMSY_DEVICE"),
        };
        Ok(if features.is_empty() {
            format!("adapter={adapter}")
        } else {
            format!("adapter={adapter},{features}")
        })
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a shared GPU lock path, a Vulkan adapter and flock"]
    fn native_shared_device_lock() -> Result<()> {
        ensure!(
            std::env::var("CLUMSY_DEVICE_LOCK").as_deref() == Ok("wait"),
            "set CLUMSY_DEVICE_LOCK=wait"
        );
        let path = std::env::var_os("CLUMSY_DEVICE_LOCK_PATH").context("set CLUMSY_DEVICE_LOCK_PATH")?;
        let owner = clumsy_kernels::backend::initialize(KEY.name(), &selected("")?)?.context("WGPU not registered")?;
        let info = crate::adapter_info(owner.as_ref()).context("not WGPU")?;
        eprintln!("WGPU_DEVICE_LOCK path={path:?} {info:?}");

        // A second owner here would share the process's reservation, not contend with it.
        let status = std::process::Command::new("flock")
            .args(["-n", "-E", "42"])
            .arg(&path)
            .arg("true")
            .status()?;
        ensure!(
            status.code() == Some(42),
            "expected contention on {path:?}, got {status}"
        );
        Ok(())
    }

    /// Open a device with `arguments`, compile the named entries and return the
    /// record each named witness runs, with what the device grants. Other
    /// source-discovered entries may require unsupported geometry or features.
    fn compiled(
        module: clumsy_kernels::Module,
        arguments: &str,
        names: &[&str],
    ) -> Result<(Grants, Vec<(&'static str, usize, usize)>)> {
        let mut runtime = Runtime::builder().backend(Backend::Poll).build()?;
        runtime.block_on(async {
            let device = Rc::new(Device::open(arguments)?);
            anyhow::ensure!(device.passthrough, "this adapter does not take SPIR-V directly");
            let loaded = load(&device, &module).await?;
            assert_eq!(loaded.format, crate::artifact::ShaderFormat::Spirv);
            let shaders = catalogue::with_catalogue(|catalogue| {
                let variant = catalogue.variant(catalogue.backend(KEY)?, catalogue.module_id(module.name())?)?;
                variant.shaders()
            })
            .context("the module has no shaders")?;
            let mut records = Vec::new();
            for name in names {
                let entry = shaders
                    .entries
                    .iter()
                    .find(|entry| entry.name == *name)
                    .with_context(|| format!("record witness {name} is not published"))?;
                loaded.entry(&device, entry.name).await?;
                let record = loaded
                    .format
                    .selected(&device, entry)
                    .await?
                    .map_err(anyhow::Error::msg)?;
                eprintln!(
                    "WGPU_RECORD {arguments:?} {} runs record {record} of {}",
                    entry.name,
                    entry.records.len()
                );
                records.push((entry.name, record, entry.records.len()));
            }
            device.check_error()?;
            Ok((device.grants, records))
        })
    }

    #[test]
    #[ignore = "requires a reserved hardware adapter"]
    fn native_a_device_without_optional_features_runs_portable_witness_records() -> Result<()> {
        let cases: [(clumsy_kernels::Module, &[&str]); 7] = [
            (crate::binary_module(), &["clumsy_add_f16_contiguous"]),
            (crate::data_module(), &["clumsy_fill_u32", "clumsy_uniform_f32"]),
            (crate::ggml_module(), &["clumsy_dequantize_q8_0_bf16"]),
            (crate::nn_module(), &["clumsy_matmul_bf16_f32_inline"]),
            (crate::reduce_module(), &["clumsy_rmsnorm_f32_workgroup"]),
            (crate::ternary_module(), &["clumsy_fma_f32_contiguous"]),
            (
                crate::unary_module(),
                &[
                    "clumsy_identity_f32_contiguous",
                    "clumsy_tanh_f32_contiguous",
                    "clumsy_tanh_f32_strided",
                ],
            ),
        ];
        for (module, names) in cases {
            let (grants, records) = compiled(module, &selected("features=none")?, names)?;
            assert_eq!(
                grants,
                Grants {
                    features: wgpu::Features::PASSTHROUGH_SHADERS,
                    workgroup_bytes: grants.workgroup_bytes,
                    float_controls: FloatControls::default(),
                    subgroups: Subgroups::default(),
                    bf16_mma: None,
                }
            );
            assert!(records.iter().any(|(_, _, count)| *count > 1), "{records:?}");
            assert!(
                records.iter().all(|(_, record, count)| record + 1 == *count),
                "{records:?}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a reserved Vulkan adapter with subgroup BF16/F32 16×16×16 support"]
    fn bf16_matrix_device_compiles_the_khr_record() -> Result<()> {
        let name = "clumsy_matmul_bf16_f32_coop_inline";
        let (grants, records) = compiled(crate::nn_module(), &selected("features=all")?, &[name])?;
        let grant = grants.bf16_mma.context("no logical BF16 matrix grant")?;
        eprintln!("WGPU_BF16_MATRIX {grant:?}");
        assert_eq!(grant.shape, [16, 16, 16]);
        assert_eq!(records, [(name, 0, 1)]);
        Ok(())
    }

    #[test]
    #[ignore = "requires a reserved hardware adapter"]
    fn native_a_device_runs_the_first_record_it_grants() -> Result<()> {
        let cases: [(clumsy_kernels::Module, &[&str]); 4] = [
            (crate::binary_module(), &["clumsy_add_f16_contiguous"]),
            (crate::nn_module(), &["clumsy_matmul_bf16_f32_inline"]),
            (crate::reduce_module(), &["clumsy_rmsnorm_f32_workgroup"]),
            (
                crate::unary_module(),
                &[
                    "clumsy_identity_f32_contiguous",
                    "clumsy_tanh_f32_contiguous",
                    "clumsy_tanh_f32_strided",
                ],
            ),
        ];
        for (module, names) in cases {
            let shaders = catalogue::with_catalogue(|catalogue| {
                catalogue
                    .variant(catalogue.backend(KEY)?, catalogue.module_id(module.name())?)?
                    .shaders()
            })
            .context("the module has no shaders")?;
            let (grants, records) = compiled(module, &selected("")?, names)?;
            eprintln!("WGPU_GRANTS {grants:?}");
            // A first record computes in `half` values on a device that
            // takes them and defines them,
            let half = grants
                .features
                .contains(wgpu::Features::SHADER_F16 | wgpu::Features::SHADER_I16)
                && [0, 2, 3]
                    .iter()
                    .all(|&control: &usize| grants.float_controls.honors[control][0])
                && grants.float_controls.denormals != Independence::None
                && grants.float_controls.rounding != Independence::None;
            // divides through a 64-bit product on one with 64-bit integers,
            let wide = grants.features.contains(wgpu::Features::SHADER_INT64);
            // keeps the NaNs of its 32-bit floats on one that honors that,
            let keeps_nan = grants.float_controls.honors[2][1];
            // and can use hardware operations for complete logical subgroups.
            let supports_subgroups =
                ORDER_CHECK_OPERATIONS & !grants.subgroups.operations == 0 && grants.subgroups.hold_logical_subgroups();
            assert!(records.iter().any(|(_, _, count)| *count > 1), "{records:?}");
            // These witnesses have only the requirements modeled above. A
            // device granting the first record runs it; otherwise the fallback.
            for (entry, record, count) in records {
                let published = shaders
                    .entries
                    .iter()
                    .find(|published| published.name == entry)
                    .unwrap();
                let first = &published.records[0];
                let granted = (half || !first.capabilities.contains(&FLOAT16))
                    && (wide || !first.capabilities.contains(&INT64))
                    && (keeps_nan || !first.modes.contains(&NAN_PRESERVED_F32))
                    && (supports_subgroups || !first.capabilities.contains(&GROUP_NON_UNIFORM));
                let expected = if granted { 0 } else { count - 1 };
                assert_eq!(record, expected, "{entry}");
            }
        }
        Ok(())
    }

    /// Verify invocation order on devices that can fit whole logical subgroups.
    #[test]
    #[ignore = "requires a reserved hardware adapter"]
    fn native_subgroup_order_is_checked_once_per_workgroup_size() -> Result<()> {
        let mut runtime = Runtime::builder().backend(Backend::Poll).build()?;
        runtime.block_on(async {
            let device = Rc::new(Device::open(&selected("")?)?);
            let subgroups = device.grants.subgroups;
            let expected = ORDER_CHECK_OPERATIONS & !subgroups.operations == 0 && subgroups.hold_logical_subgroups();
            eprintln!(
                "WGPU_SUBGROUPS {} {subgroups:?} ordered logical subgroups expected={expected}",
                device.raw.adapter_info().name
            );
            let limits = device.raw.limits();
            eprintln!(
                "WGPU_WORKGROUP_LIMITS x={} invocations={}",
                limits.max_compute_workgroup_size_x, limits.max_compute_invocations_per_workgroup
            );
            for workgroup in [32, 64, 256, 512, 1024].into_iter().filter(|&width| {
                width <= limits.max_compute_workgroup_size_x && width <= limits.max_compute_invocations_per_workgroup
            }) {
                anyhow::ensure!(device.subgroup_order(workgroup).is_none(), "nothing was checked yet");
                let ordered = crate::subgroup_order::ordered(&device, workgroup).await?;
                eprintln!("WGPU_SUBGROUP_ORDER workgroup={workgroup} ordered={ordered}");
                anyhow::ensure!(
                    ordered == expected && device.subgroup_order(workgroup) == Some(ordered),
                    "a workgroup of {workgroup} invocations: ordered={ordered}, expected {expected}"
                );
            }
            // A workgroup that ends inside a logical subgroup leaves that logical subgroup short.
            anyhow::ensure!(
                !crate::subgroup_order::ordered(&device, 48).await?,
                "a workgroup of 48 invocations holds no two whole logical subgroups"
            );
            device.check_error()
        })?;
        // Without the optional features a device has no subgroups to check.
        runtime.block_on(async {
            let device = Rc::new(Device::open(&selected("features=none")?)?);
            anyhow::ensure!(
                device.grants.subgroups == Subgroups::default() && !crate::subgroup_order::ordered(&device, 64).await?,
                "without optional features the device cannot use hardware subgroup operations"
            );
            device.check_error()
        })
    }

    #[test]
    #[ignore = "requires a reserved Vulkan adapter and the optim shader store"]
    fn native_pipeline_verification_includes_admitted_fallbacks() -> Result<()> {
        clumsy_runtime::block_on_bare(async {
            let device = Rc::new(Device::open(&selected("")?)?);
            let module = &clumsy_kernels::OPTIM;
            let compiled = crate::artifact::verify_modules(&device, &[module]).await?;
            let shaders = catalogue::with_variant(module, KEY, |_, variant| variant.and_then(|v| v.shaders()))
                .context("missing optim shaders")?;
            // Each optim entry has a portable last record. If the preferred
            // record is admitted too, the probe must compile both of them.
            let mut expected = 0;
            for entry in shaders.entries {
                if let Ok(first) = crate::artifact::ShaderFormat::Spirv.selected(&device, entry).await? {
                    expected += entry.records.len() - first;
                }
            }
            assert_eq!(compiled, expected);
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires a reserved hardware adapter and the data shader store"]
    fn native_selected_archive_fills_only_the_requested_words() -> Result<()> {
        use clumsy_kernels::{
            backend::KernelPacket,
            data::{
                arguments::FillArgs,
                exports::clumsy_fill_u32::TYPED,
            },
        };
        clumsy_runtime::block_on_bare(async {
            let device = Rc::new(Device::open(&selected("")?)?);
            let module = crate::data_module();
            let (format, _) = crate::artifact::published(&device, &module, TYPED.name())?.context("missing fill")?;
            let loaded = load(&device, &module).await?;
            assert_eq!(format, loaded.format);
            eprintln!(
                "WGPU_FILL {format:?} passthrough={} {:?}",
                device.passthrough,
                device.raw.adapter_info()
            );
            let pipeline = loaded.entry(&device, TYPED.name()).await?;
            // The encoded handle is a byte offset. Leave a guard word at each end.
            let value = 0x1234_5678u32;
            let args = FillArgs::new(std::ptr::without_provenance_mut(4), 65, value);
            let packet = KernelPacket::new(&args, &[0])?;
            let work = TYPED.admission().unwrap()(&args)?;
            let output = Rc::new(
                device
                    .allocate(BufferSpec::new(Format::Dense(DType::U32), 67 * 4, 4)?)
                    .await?,
            );
            let dispatch =
                crate::dispatch::Dispatch::new(&device, pipeline, &[&output.raw], packet.bytes(), work).await?;
            // SAFETY: private buffer, initialized guards and ordered access on one queue.
            let bytes = unsafe {
                transfer::write(device.clone(), output.clone(), 0, vec![0; 67 * 4]).await?;
                dispatch.run(&device)?;
                transfer::read(device.clone(), output, 0..67 * 4).await?
            };
            let mut expected = [value; 67];
            expected[0] = 0;
            expected[66] = 0;
            assert_eq!(
                bytes,
                expected.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>()
            );
            device.check_error()
        })
    }

    #[test]
    #[ignore = "requires a reserved hardware adapter"]
    fn native_registered_modules_keep_admitted_entries_and_cache_them() -> Result<()> {
        let mut runtime = Runtime::builder().backend(Backend::Poll).build()?;
        runtime.block_on(async {
            let device = Rc::new(Device::open(&selected("")?)?);
            for (module, entry) in [
                (crate::binary_module(), "clumsy_add_f32_contiguous"),
                (crate::data_module(), "clumsy_fill_u32"),
                (crate::ggml_module(), "clumsy_dequantize_q8_0_bf16"),
                (crate::nn_module(), "clumsy_matmul_bf16_f32_inline"),
                (crate::reduce_module(), "clumsy_rmsnorm_f32_workgroup"),
                (crate::ternary_module(), "clumsy_where_u8_f32_contiguous"),
                (crate::unary_module(), "clumsy_erf_f32_contiguous"),
            ] {
                // The entry table answers before the module loads, as loading then does.
                anyhow::ensure!(
                    crate::artifact::published(&device, &module, entry)?.is_some()
                        && crate::artifact::published(&device, &module, "clumsy_no_such_entry")?.is_none(),
                    "the entry table of {} disagrees with its loaded entries",
                    module.name()
                );
                let pipeline = load(&device, &module).await?.entry(&device, entry).await?;
                // A second load shares what the first compiled.
                let loaded = load(&device, &module).await?;
                anyhow::ensure!(
                    Rc::ptr_eq(&pipeline, &loaded.entry(&device, entry).await?),
                    "entry {entry} of {} compiled twice on one device",
                    module.name()
                );
                // A name the module lacks declines the launch.
                let missing = loaded.entry(&device, "clumsy_no_such_entry").await.err();
                anyhow::ensure!(
                    missing.is_some_and(|error| error.is::<clumsy_kernels::backend::UnsupportedOperation>()),
                    "a missing entry of {} is not a capability refusal",
                    module.name()
                );
                eprintln!(
                    "WGPU_ENTRY_COMPILED {}::{entry} format={:?} passthrough={}",
                    module.name(),
                    loaded.format,
                    device.passthrough
                );
            }
            device.check_error()
        })
    }

    #[test]
    #[ignore = "requires a reserved hardware adapter"]
    fn native_pass_timing_counts_repetitions_and_declines_without_queries() -> Result<()> {
        // An overwrite-only workload cannot distinguish n dispatches from one.
        const COUNT: &str = "
            @group(0) @binding(0) var<storage, read_write> counts: array<u32>;
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
                counts[id.x] += 1u;
            }";
        for features in ["features=none", "features=all"] {
            clumsy_runtime::block_on_bare(async {
                let device = Rc::new(Device::open(&selected(features)?)?);
                let pipeline = Pipeline::create(&device, "count", Source::Wgsl(COUNT), 64, &[true]).await?;
                let spec = BufferSpec::new(Format::Dense(DType::U32), 4096, 4)?;
                let buffer = Rc::new(device.allocate(spec).await?);
                // SAFETY: this test exclusively owns the counters and orders all accesses on one queue.
                unsafe { transfer::write(device.clone(), buffer.clone(), 0, vec![0; 4096]).await? };
                let dispatch =
                    crate::dispatch::Dispatch::new(&device, Rc::new(pipeline), &[&buffer.raw], &[0; 4], 1024).await?;
                let limit = device.passes_per_submission;
                for _ in 0..limit {
                    dispatch.run(&device)?;
                }
                assert!(device.completion.pending.borrow().is_none());
                dispatch.run(&device)?;
                dispatch.run(&device)?;
                assert_eq!(
                    device.completion.pending.borrow().as_ref().map_or(0, |b| b.passes),
                    2 % limit
                );
                // An aligned upload must overwrite both pending increments, not
                // jump the queue and leave the first counter two ticks ahead.
                // SAFETY: the counters are still private to this queue.
                unsafe { transfer::write(device.clone(), buffer.clone(), 0, vec![0; 4]).await? };
                assert!(device.completion.pending.borrow().is_none());
                dispatch.run(&device)?;
                let enabled = device.raw.features().contains(crate::TIMESTAMP_QUERY);
                if features == "features=none" {
                    assert!(!enabled);
                }
                assert!(dispatch.time(&device, 0).await.is_err());
                for n in [1, 7] {
                    let measurement = dispatch.time(&device, n).await?;
                    assert_eq!(measurement.is_some(), enabled);
                    if let Some(sample) = measurement {
                        assert_eq!(sample.repetitions, n);
                        assert!(sample.mean_us().is_finite() && sample.mean_us() > 0.);
                    }
                }
                dispatch.run(&device)?;
                // SAFETY: the read follows all writes to this private allocation.
                let bytes = unsafe { transfer::read(device, buffer, 0..4096).await? };
                let after_write: u32 = if enabled { 10 } else { 2 };
                let total = after_write + limit as u32 + 2;
                assert_eq!(&bytes[..4], &after_write.to_le_bytes());
                assert_eq!(&bytes[4..], total.to_le_bytes().repeat(1023));
                Ok::<_, anyhow::Error>(())
            })?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a reserved hardware adapter"]
    fn native_deferred_submission_fault_is_reported_once_after_drain() -> Result<()> {
        let mut device = Device::open(&selected("")?)?;
        // Exercise a partial batch even on a driver that normally submits immediately.
        device.passes_per_submission = 2;
        clumsy_runtime::block_on_bare(async {
            let spec = BufferSpec::new(Format::Dense(DType::U8), 4, 1)?;
            let input = device.allocate(spec).await?;
            let output = device.allocate(spec).await?;
            let dispatch = transfer::byte_copy(&device, &input.raw, &output.raw, 4, 0, 0).await?;
            dispatch.run(&device)?;
            // Valid at encode time, invalid only when WGPU tries to submit it.
            input.raw.destroy();
            device.check_error()
        })?;
        assert!(device.completion.pending.borrow().is_some());
        device.completion.finish_blocking()?;
        let error = device.completion.take_work_error().expect("submission must fail");
        assert!(device.completion.take_work_error().is_none());
        assert_eq!(device.check_error().unwrap_err().to_string(), error.to_string());
        Ok(())
    }

    #[test]
    #[ignore = "requires a reserved hardware adapter"]
    fn native_local_completion_live_output_and_retained_dispatch_teardown() -> Result<()> {
        let mut runtime = Runtime::builder().backend(Backend::Poll).build()?;
        let threads = Arc::default();
        let (device, input) = runtime.block_on(async {
            let device = Rc::new(Device::open(&selected("")?)?);
            eprintln!("WGPU_LOCAL_ADAPTER {:?}", device.raw.adapter_info());
            let input = Rc::new(
                device
                    .allocate(BufferSpec::new(Format::Dense(DType::U8), 4096, 1)?)
                    .await?,
            );
            // SAFETY: private initialized input, with serialized writes and reads.
            unsafe {
                transfer::write(device.clone(), input.clone(), 0, vec![0xa5; 4096]).await?;
            }
            let mut read = Box::pin(unsafe { transfer::read(device.clone(), input.clone(), 1..4095) });
            if let Poll::Ready(result) = read.as_mut().poll(&mut TaskContext::from_waker(Waker::noop())) {
                assert_eq!(result?, vec![0xa5; 4094]);
            }
            drop(read);
            // A cancelled mapping must not interfere with subsequent readback.
            assert_eq!(
                unsafe { transfer::read(device.clone(), input.clone(), 0..4096).await? },
                vec![0xa5; 4096]
            );
            // Give the observer its own accepted boundary: the preceding
            // readback may already have left the device completely clean.
            device.submit([]);
            marker(&device, &threads);
            Ok::<_, anyhow::Error>((device, input))
        })?;
        assert!(device.completion.clean.get(), "root exit drained accepted native work");
        assert_local_callbacks(&threads, 1);
        let retired = Rc::downgrade(&device.completion);
        let tokio = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        tokio.block_on(runtime.nested(async {
            let output = device.allocate(input.spec).await?;
            let dispatch = transfer::byte_copy(&device, &input.raw, &output.raw, 4096, 0, 0).await?;
            for _ in 0..3 {
                dispatch.run(&device)?;
            }
            marker(&device, &threads);
            drop((dispatch, output, input, device));
            assert!(retired.upgrade().is_some(), "registry owns the submitted replay");
            // No completion/readback/synchronize future is created for replay.
            Ok::<_, anyhow::Error>(())
        }))?;
        assert!(
            retired.upgrade().is_none(),
            "normal nested exit finished native teardown"
        );
        assert_local_callbacks(&threads, 2);
        Ok(())
    }

    #[test]
    #[ignore = "requires a reserved hardware adapter"]
    fn native_nested_drop_and_external_executor_finish_on_the_caller() -> Result<()> {
        let mut runtime = Runtime::builder().backend(Backend::Poll).build()?;
        let retired = RefCell::new(None);
        let threads = Arc::default();
        let mut nested = Box::pin(runtime.nested(async {
            let device = Rc::new(Device::open(&selected("")?)?);
            *retired.borrow_mut() = Some(Rc::downgrade(&device.completion));
            let buffer = device
                .allocate(BufferSpec::new(Format::Dense(DType::U8), 4 * 1024 * 1024, 1)?)
                .await?;
            device
                .queue
                .write_buffer(&buffer.raw, 0, &vec![0x5a; buffer.spec.bytes()]);
            device.submit([]);
            marker(&device, &threads);
            pending::<()>().await;
            drop((buffer, device));
            Ok::<_, anyhow::Error>(())
        }));
        assert!(
            nested
                .as_mut()
                .poll(&mut TaskContext::from_waker(Waker::noop()))
                .is_pending()
        );
        assert!(retired.borrow().as_ref().unwrap().upgrade().is_some());
        drop(nested);
        assert!(retired.borrow().as_ref().unwrap().upgrade().is_none());
        assert_local_callbacks(&threads, 1);
        assert_eq!(runtime.block_on(async { 23 }), 23);

        let device = clumsy_runtime::block_on_bare(async {
            let device = Rc::new(Device::open(&selected("")?)?);
            let buffer = Rc::new(
                device
                    .allocate(BufferSpec::new(Format::Dense(DType::U8), 4096, 1)?)
                    .await?,
            );
            // SAFETY: private buffer, with no concurrent access.
            unsafe {
                transfer::write(device.clone(), buffer, 0, vec![7; 4096]).await?;
            }
            device.submit([]);
            marker(&device, &threads);
            Ok::<_, anyhow::Error>(device)
        })?;
        let outside = Rc::downgrade(&device.completion);
        assert_eq!(
            Rc::strong_count(&device.completion),
            1,
            "no runtime retained this owner"
        );
        drop(device);
        assert!(outside.upgrade().is_none());
        assert_local_callbacks(&threads, 2);
        Ok(())
    }
}
