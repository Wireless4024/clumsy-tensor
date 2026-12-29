//! Request-local allocation selection for ordinary Tensor execution.
use super::{
    PooledAllocation,
    TensorPool,
};
use crate::{
    DeviceRef,
    Result,
    storage::Allocation,
};
use futures_util::future::Either;

clumsy_runtime::task_local! { static CURRENT: TensorPool; }

pub(crate) fn current() -> Option<TensorPool> {
    CURRENT.try_with(Clone::clone)
}

pub(crate) fn in_scope<F: core::future::Future>(
    pool: Option<TensorPool>,
    work: F,
) -> impl core::future::Future<Output = F::Output> {
    match pool {
        Some(pool) => Either::Left(CURRENT.scope(pool, work)),
        None => Either::Right(work),
    }
}

pub(crate) fn current_for(device: DeviceRef<'_>) -> Option<TensorPool> {
    let pool = current()?;
    // Resource recording precedes native capture. Both phases must observe
    // the driver's same allocation sequence, including a warm pool's hits.
    match device {
        DeviceRef::Cpu => Some(pool),
        #[cfg(feature = "cuda")]
        DeviceRef::Cuda(device) => (!device.stream().has_capture_frame()).then_some(pool),
        #[cfg(feature = "hip")]
        DeviceRef::Hip(device) => (!device.stream().has_capture_frame()).then_some(pool),
        #[cfg(feature = "dynamic")]
        DeviceRef::Dynamic(_) => None,
    }
}

/// Scalar backing, including scalar intermediates such as wide-row sort runs.
/// Raw kernel scratch with stronger alignment requirements must allocate directly.
pub(crate) fn allocate(bytes: usize, device: DeviceRef<'_>) -> Result<PooledAllocation> {
    match current_for(device) {
        Some(pool) => pool.acquire(bytes, device),
        None => Ok(PooledAllocation::unpooled(Allocation::new(bytes, device)?)),
    }
}

/// Initialize temporary metadata with the owner's completed borrowed upload.
/// The return link changes backing reuse, not host-source completion or capture order.
#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) fn upload_metadata(values: &[u64], device: DeviceRef<'_>) -> Result<PooledAllocation> {
    // SAFETY: u64 has no padding and every byte is initialized. The upload uses
    // the same native representation as the typed driver copy and completes
    // before the borrowed values can disappear.
    let bytes = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) };
    let mut output = allocate(bytes.len(), device)?;
    anyhow::ensure!(
        output.alignment() >= align_of::<u64>(),
        "reduction metadata requires u64-aligned backing"
    );
    let initialized: Result<()> = match output.allocation_mut() {
        Allocation::Cpu(allocation) => {
            // SAFETY: the unpublished allocation owns exactly bytes.len() bytes
            // and cannot alias the borrowed metadata.
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), allocation.as_mut_ptr(), bytes.len());
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Allocation::Cuda(allocation) => match &mut allocation.data {
            Some(data) => allocation.device.stream().memcpy_htod(data, bytes).map_err(Into::into),
            None => Ok(()),
        },
        #[cfg(feature = "hip")]
        Allocation::Hip(allocation) => match &mut allocation.data {
            Some(data) => allocation.device.stream().memcpy_htod(data, bytes).map_err(Into::into),
            None => Ok(()),
        },
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(_) => unreachable!("metadata uploads use CPU or native allocation"),
    };
    if let Err(error) = initialized {
        // Uncertain completion must use ordinary driver cleanup, never reuse.
        output.recycler = std::rc::Weak::new();
        return Err(error);
    }
    Ok(output)
}
