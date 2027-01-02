//! Native selection, Vulkan feature queries and local device polling.
use super::{
    Completion,
    Device,
    Fault,
    Native,
    requested_limits,
};
use crate::artifact::{
    FloatControls,
    Grants,
    Independence,
    Subgroups,
};
use anyhow::{
    Context,
    Result,
};
use clumsy_gpu_driver::DeviceReservation;
use clumsy_runtime::CompletionWake;
use std::{
    future::{
        Future,
        poll_fn,
    },
    io,
    sync::{
        Arc,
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

mod matrix;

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

/// wgpu-hal enables shaderIntegerDotProduct whenever supported, for both
/// ordinary and cooperative devices. Before 1.3 it also needs the extension
/// on the opened device. Packed operands need no shaderInt8 feature.
fn packed_dot4(adapter: &wgpu::Adapter, device: &wgpu::Device) -> bool {
    use ash::vk;
    let core = vulkan_version(adapter).is_some_and(|version| version >= VULKAN_1_3);
    // SAFETY: only borrow the Vulkan handles for the feature query.
    let Some(hal) = (unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }) else {
        return false;
    };
    let instance = hal.shared_instance();
    if instance.instance_api_version() < VULKAN_1_1
        || !(core
            || hal
                .enabled_device_extensions()
                .contains(&ash::khr::shader_integer_dot_product::NAME))
    {
        return false;
    }
    let mut dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
    // SAFETY: the instance supports this query, and the extension or core
    // version permits the live feature structure on the chain.
    unsafe {
        instance.raw_instance().get_physical_device_features2(
            hal.raw_physical_device(),
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut dot),
        );
    }
    dot.shader_integer_dot_product == vk::TRUE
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
pub(super) struct Arguments {
    pub(super) adapter: usize,
    /// Enable the optional shader features and pass timestamps the adapter offers.
    pub(super) optional: bool,
}
impl Arguments {
    pub(super) fn parse(text: &str) -> Result<Self> {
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

/// The native APIs the provider opens. An Apple platform has Metal, and
/// Vulkan too when the Vulkan loader finds MoltenVK there.
const BACKENDS: wgpu::Backends = if cfg!(target_vendor = "apple") {
    wgpu::Backends::VULKAN.union(wgpu::Backends::METAL)
} else {
    wgpu::Backends::VULKAN
};

// Bound both the bindings retained by the encoder and the delay to first work.
fn dispatches_per_submission(adapter: &wgpu::Adapter) -> usize {
    use ash::vk;
    // Zero keeps driver selection; it must never reach the encoder as a limit.
    const VULKAN_BATCH: usize =
        clumsy_compute::clumsy_config_literal!("clumsy.vulkan.dispatches_per_submission", [0..=65535], 0);
    if VULKAN_BATCH != 0 && vulkan_version(adapter).is_some() {
        return VULKAN_BATCH;
    }
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    properties(adapter, VULKAN_1_2, &mut driver);
    match driver.driver_id {
        // Amortize pass and submission overhead on long chains of small kernels.
        vk::DriverId::NVIDIA_PROPRIETARY | vk::DriverId::MESA_RADV => 32,
        // Includes non-Vulkan adapters, for which the driver ID stays unset.
        _ => 4,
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
            packed_dot4: passthrough && optional && packed_dot4(&adapter, &raw),
            features: raw.features(),
            workgroup_bytes: raw.limits().max_compute_workgroup_storage_size,
            float_controls,
            subgroups,
        };
        let native = Native {
            raw,
            queue,
            _reservation: reservation,
        };
        Ok(Some(Self::new(
            native,
            grants,
            dispatches_per_submission(&adapter),
            ordinal,
        )))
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
}

impl Completion {
    fn poll(&self) -> io::Result<bool> {
        let result = self.native.as_ref().unwrap().raw.poll(wgpu::PollType::Poll);
        match result {
            Ok(status) => {
                // A waiter for an older submission can poll before newer
                // passes or fresh uploads have reached the native queue.
                let clean = status.is_queue_empty() && !self.has_pending();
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

    pub(super) fn poll_queue(&self, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        if self.poll()? {
            return Poll::Ready(Ok(()));
        }
        CompletionWake.arm(cx);
        Poll::Pending
    }
}
