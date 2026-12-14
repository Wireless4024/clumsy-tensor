//! Immutable planning facts of the selected HIP device.
use super::{
    Hip,
    Native,
    sys,
};
use crate::{
    Error,
    GpuBackend,
    Result,
};
use clumsy_compute::launch::{
    Backend,
    Gpu,
};

pub(super) fn probe(device: &Native) -> Result<Gpu> {
    let get = |attribute| {
        u32::try_from(unsafe { Hip::attribute(device, attribute)? })
            .map_err(|_| Error::Invalid("HIP returned a negative device limit"))
    };
    let shared = get(sys::hipDeviceAttribute_t_hipDeviceAttributeMaxSharedMemoryPerBlock)? as usize;
    let gpu = Gpu {
        backend: Backend::Hip,
        compute_capability: (
            get(sys::hipDeviceAttribute_t_hipDeviceAttributeComputeCapabilityMajor)?,
            get(sys::hipDeviceAttribute_t_hipDeviceAttributeComputeCapabilityMinor)?,
        ),
        #[cfg(target_os = "linux")]
        compute_unit_count: compute_unit_count(device)?,
        #[cfg(not(target_os = "linux"))]
        compute_unit_count: get(sys::hipDeviceAttribute_t_hipDeviceAttributePhysicalMultiProcessorCount)?,
        multiprocessor_count: get(sys::hipDeviceAttribute_t_hipDeviceAttributeMultiprocessorCount)?,
        subgroup_size: get(sys::hipDeviceAttribute_t_hipDeviceAttributeWarpSize)?,
        max_work_items_per_workgroup: get(sys::hipDeviceAttribute_t_hipDeviceAttributeMaxThreadsPerBlock)?,
        max_workgroup_size: [
            get(sys::hipDeviceAttribute_t_hipDeviceAttributeMaxBlockDimX)?,
            get(sys::hipDeviceAttribute_t_hipDeviceAttributeMaxBlockDimY)?,
            get(sys::hipDeviceAttribute_t_hipDeviceAttributeMaxBlockDimZ)?,
        ],
        max_grid_dim: [
            get(sys::hipDeviceAttribute_t_hipDeviceAttributeMaxGridDimX)?,
            get(sys::hipDeviceAttribute_t_hipDeviceAttributeMaxGridDimY)?,
            get(sys::hipDeviceAttribute_t_hipDeviceAttributeMaxGridDimZ)?,
        ],
        max_work_items_per_multiprocessor: get(
            sys::hipDeviceAttribute_t_hipDeviceAttributeMaxThreadsPerMultiProcessor,
        )?,
        max_workgroups_per_multiprocessor: get(sys::hipDeviceAttribute_t_hipDeviceAttributeMaxBlocksPerMultiProcessor)?,
        registers_per_workgroup: get(sys::hipDeviceAttribute_t_hipDeviceAttributeMaxRegistersPerBlock)?,
        registers_per_multiprocessor: get(sys::hipDeviceAttribute_t_hipDeviceAttributeMaxRegistersPerMultiprocessor)?,
        shared_bytes_per_multiprocessor: get(
            sys::hipDeviceAttribute_t_hipDeviceAttributeMaxSharedMemoryPerMultiprocessor,
        )? as usize,
        shared_bytes_per_workgroup: shared,
        shared_bytes_per_workgroup_optin: (get(sys::hipDeviceAttribute_t_hipDeviceAttributeSharedMemPerBlockOptin)?
            as usize)
            .max(shared),
        l2_bytes: get(sys::hipDeviceAttribute_t_hipDeviceAttributeL2CacheSize)? as usize,
    };
    if gpu.compute_unit_count == 0
        || gpu.multiprocessor_count == 0
        || gpu.subgroup_size == 0
        || gpu.max_work_items_per_workgroup == 0
    {
        return Err(Error::Invalid(
            "AMD reported a zero CU/multiprocessor/warp/thread limit",
        ));
    }
    Ok(gpu)
}

#[cfg(target_os = "linux")]
fn compute_unit_count(device: &Native) -> Result<u32> {
    let mut address = [0u8; 32];
    unsafe {
        super::check(device.api.hipDeviceGetPCIBusId(
            address.as_mut_ptr().cast(),
            address.len() as i32,
            device.ordinal,
        ))?;
    }
    let address = core::ffi::CStr::from_bytes_until_nul(&address)
        .ok()
        .and_then(|c| c.to_str().ok())
        .ok_or(Error::Invalid("HIP returned an invalid PCI bus ID"))?;
    crate::sys::rocr::compute_units(address)
}
