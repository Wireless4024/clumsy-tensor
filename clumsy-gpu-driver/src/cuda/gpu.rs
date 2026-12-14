//! Immutable planning facts of the selected CUDA device.
use super::{
    Cuda,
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
        u32::try_from(unsafe { Cuda::attribute(device, attribute)? })
            .map_err(|_| Error::Invalid("CUDA returned a negative device limit"))
    };
    let shared = get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)? as usize;
    let compute_unit_count = get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
    let gpu = Gpu {
        backend: Backend::Cuda,
        compute_capability: (
            get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        ),
        compute_unit_count,
        multiprocessor_count: compute_unit_count,
        subgroup_size: get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_WARP_SIZE)?,
        max_work_items_per_workgroup: get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
        max_workgroup_size: [
            get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X)?,
            get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y)?,
            get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z)?,
        ],
        max_grid_dim: [
            get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)?,
            get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y)?,
            get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z)?,
        ],
        max_work_items_per_multiprocessor: get(
            sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
        )?,
        max_workgroups_per_multiprocessor: get(
            sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR,
        )?,
        registers_per_workgroup: get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK)?,
        registers_per_multiprocessor: get(
            sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
        )?,
        shared_bytes_per_multiprocessor: get(
            sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
        )? as usize,
        shared_bytes_per_workgroup: shared,
        shared_bytes_per_workgroup_optin: (get(
            sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )? as usize)
            .max(shared),
        l2_bytes: get(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)? as usize,
    };
    if gpu.compute_unit_count == 0 || gpu.subgroup_size == 0 || gpu.max_work_items_per_workgroup == 0 {
        return Err(Error::Invalid("CUDA reported a zero SM/warp/thread limit"));
    }
    Ok(gpu)
}
