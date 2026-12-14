//! Resources of one resolved HIP function, cached with its module.
use super::{
    check,
    sys,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::launch::KernelResources;
pub(super) fn resources(function: sys::hipFunction_t, api: &sys::Api) -> Result<KernelResources> {
    let get = |attribute| -> Result<u32> {
        let mut value = 0;
        // SAFETY: the loader retains the function's module and bound context;
        // value is a writable driver-sized integer for the selected attribute.
        unsafe {
            check(api.hipFuncGetAttribute(&mut value, attribute, function))?;
        }
        u32::try_from(value).context("HIP returned a negative function resource")
    };
    let resources = KernelResources {
        max_work_items_per_workgroup: get(sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
        registers_per_work_item: get(sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_NUM_REGS)?,
        static_shared_bytes: get(sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as usize,
        local_bytes: get(sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)? as usize,
        max_dynamic_shared_bytes: get(sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)?
            as usize,
    };
    ensure!(
        resources.max_work_items_per_workgroup != 0,
        "HIP function permits no threads"
    );
    Ok(resources)
}
