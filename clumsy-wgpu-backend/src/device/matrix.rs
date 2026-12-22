//! The WGPU cooperative-matrix feature enables KHR matrices and Vulkan's
//! memory model, but WGPU's scalar catalogue has no BF16. Query that tuple
//! on the same Vulkan adapter and extend its device creation chain.
use anyhow::{
    Context,
    Result,
};
use ash::vk;
use std::ffi::{
    CStr,
    c_void,
};
use wgpu::hal::api::Vulkan;

const MATRIX: wgpu::Features = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
const BF16_EXTENSION: &CStr = c"VK_KHR_shader_bfloat16";
const BF16: vk::ComponentTypeKHR = vk::ComponentTypeKHR::from_raw(1_000_141_000);

// ash 0.38 predates VkPhysicalDeviceShaderBfloat16FeaturesKHR. Keep the
// Vulkan ABI here, including the dot-product bit which we never request.
#[repr(C)]
struct Bfloat16Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    scalar: vk::Bool32,
    dot: vk::Bool32,
    matrix: vk::Bool32,
}
// SAFETY: VK_KHR_shader_bfloat16 permits this structure on both chains.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Bfloat16Features {}
unsafe impl vk::ExtendsDeviceCreateInfo for Bfloat16Features {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Grant {
    pub shape: [u32; 3],
    pub subgroup_size: u32,
    pub int8: bool,
}

fn matches_tile(p: &vk::CooperativeMatrixPropertiesKHR<'_>) -> bool {
    [p.m_size, p.n_size, p.k_size] == [16, 16, 16]
        && p.scope == vk::ScopeKHR::SUBGROUP
        && p.a_type == BF16
        && p.b_type == BF16
        && p.c_type == vk::ComponentTypeKHR::FLOAT32
        && p.result_type == vk::ComponentTypeKHR::FLOAT32
        && p.saturating_accumulation == vk::FALSE
}

pub(super) fn try_open(
    adapter: &wgpu::Adapter,
    mut desc: wgpu::DeviceDescriptor<'_>,
) -> Result<Option<(wgpu::Device, wgpu::Queue, Grant)>> {
    if !adapter.features().contains(MATRIX) {
        return Ok(None);
    }
    // SAFETY: all handles used below belong to the guarded adapter.
    let Some(hal) = (unsafe { adapter.as_hal::<Vulkan>() }) else {
        return Ok(None);
    };
    let caps = hal.physical_device_capabilities();
    let instance = hal.shared_instance();
    if instance.instance_api_version() < super::VULKAN_1_1
        || caps.properties().api_version < super::VULKAN_1_2
        || !caps.supports_extension(ash::khr::cooperative_matrix::NAME)
        || !caps.supports_extension(BF16_EXTENSION)
    {
        return Ok(None);
    }
    let physical = hal.raw_physical_device();
    let raw = instance.raw_instance();
    let mut bf16 = Bfloat16Features {
        s_type: vk::StructureType::from_raw(1_000_141_000),
        p_next: std::ptr::null_mut(),
        scalar: vk::FALSE,
        dot: vk::FALSE,
        matrix: vk::FALSE,
    };
    let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut narrow = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut stages = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    let mut groups = vk::PhysicalDeviceSubgroupProperties::default();
    // SAFETY: the instance supports the queries, both extensions are present,
    // and each chain consists of live, uniquely borrowed output structures.
    unsafe {
        raw.get_physical_device_features2(
            physical,
            &mut vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut bf16)
                .push_next(&mut coop)
                .push_next(&mut narrow),
        );
        raw.get_physical_device_properties2(
            physical,
            &mut vk::PhysicalDeviceProperties2::default()
                .push_next(&mut stages)
                .push_next(&mut groups),
        );
    }
    if bf16.scalar != vk::TRUE
        || bf16.matrix != vk::TRUE
        || coop.cooperative_matrix != vk::TRUE
        || !stages
            .cooperative_matrix_supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
        || !groups.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
    {
        return Ok(None);
    }
    let matrix = ash::khr::cooperative_matrix::Instance::new(instance.entry(), raw);
    // SAFETY: the physical device advertises this extension on this instance.
    let properties = unsafe { matrix.get_physical_device_cooperative_matrix_properties(physical) }
        .context("query Vulkan cooperative matrix shapes")?;
    let Some(tile) = properties.iter().find(|p| matches_tile(p)) else {
        return Ok(None);
    };
    let grant = Grant {
        shape: [tile.m_size, tile.n_size, tile.k_size],
        subgroup_size: groups.subgroup_size,
        // wgpu-hal's Vulkan PhysicalDeviceFeatures::create enables shaderInt8
        // whenever supported. LLVM's unused binding names can keep this type
        // live when spirv-opt declines aggressive DCE for SPV_KHR_bfloat16.
        int8: narrow.shader_int8 == vk::TRUE,
    };
    desc.required_features |= MATRIX;
    // SAFETY: the only experimental feature requested is MATRIX. We submit
    // validated passthrough shaders with checked bounds and matching tuples.
    desc.experimental_features = unsafe { wgpu::ExperimentalFeatures::enabled() };
    bf16.dot = vk::FALSE;
    let enabled = &mut bf16;
    // SAFETY: keep all WGPU requirements, adding only the two supported BF16
    // bits. `bf16` is the tail of the query chain and lives through vkCreateDevice.
    let opened = unsafe {
        hal.open_with_callback(
            desc.required_features,
            &desc.required_limits,
            &desc.memory_hints,
            Some(Box::new(move |args| {
                args.extensions.push(BF16_EXTENSION);
                *args.create_info = args.create_info.push_next(enabled);
            })),
        )
    }
    .context("open Vulkan device with BF16 cooperative matrices")?;
    drop(hal);
    // SAFETY: opened by this adapter with exactly the features in `desc`.
    let (device, queue) = unsafe { adapter.create_device_from_hal::<Vulkan>(opened, &desc) }?;
    Ok(Some((device, queue, grant)))
}
