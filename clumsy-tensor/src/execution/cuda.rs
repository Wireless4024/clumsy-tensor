//! Allocation binding and submission only; arity owns the operation and traversal.
use super::{
    BinaryOutput,
    Either,
    Tensor,
};
use crate::{
    CudaDevice,
    Result,
    TensorElement,
    TensorError,
    storage::CudaAllocation,
};
use anyhow::Context;
use clumsy_compute::ops::BinaryOp;
use clumsy_kernels::binary::Prepared;
use clumsy_kernels::binary::arguments::BinaryKernel;
use clumsy_kernels::cuda::{
    CudaSlice,
    UseGuard,
};
use futures_util::FutureExt;

// Only a frozen upload to the allocation's own stream hands off its write
// permission at enqueue. The completion keeps both buffers alive until DMA
// finishes; the kernel can read the table immediately in stream order.
fn enqueue_metadata(device: &CudaDevice, bytes: &[u8]) -> Result<Option<CudaSlice<u8>>> {
    let stream = device.stream();
    if stream.has_capture_frame()
        || device.completion_mode() == crate::CompletionMode::Blocking
        || !clumsy_runtime::can_spawn()
    {
        return Ok(None);
    }
    let Some(pool) = device.staging_pool(bytes.len())? else {
        return Ok(None);
    };
    let mut slot = pool.acquire(bytes.len())?;
    slot.as_bytes_mut().copy_from_slice(bytes);
    // SAFETY: the same-stream upload initializes the full allocation before
    // any consumer is submitted. No uninitialized buffer escapes on error.
    let data = unsafe { stream.alloc::<u8>(bytes.len())? };
    slot.freeze().upload(data.clone())?.queue();
    Ok(Some(data))
}

pub(super) trait Export<T: TensorElement, R: TensorElement>: BinaryOp<T, R> {
    fn preflight(&self, operation: &'static str, device: &CudaDevice, prepared: &Prepared) -> Result<()>;
    fn apply<'a>(
        &'a self,
        operation: &'static str,
        a: &'a CudaAllocation,
        b: &'a CudaAllocation,
        offsets: [usize; 2],
        prepared: Prepared,
        finish: impl FnOnce(crate::PooledAllocation, Prepared) -> Result<Tensor> + 'a,
    ) -> Result<BinaryOutput<'a>>;
}
impl<T: TensorElement, R: TensorElement, Op: BinaryOp<T, R> + 'static> Export<T, R> for Op {
    default fn preflight(&self, operation: &'static str, _: &CudaDevice, _: &Prepared) -> Result<()> {
        Err(TensorError::UnsupportedOperation {
            operation,
            dtype: T::DTYPE,
        }
        .into())
    }
    default fn apply<'a>(
        &'a self,
        operation: &'static str,
        _: &'a CudaAllocation,
        _: &'a CudaAllocation,
        _: [usize; 2],
        _: Prepared,
        _: impl FnOnce(crate::PooledAllocation, Prepared) -> Result<Tensor> + 'a,
    ) -> Result<BinaryOutput<'a>> {
        Err(TensorError::UnsupportedOperation {
            operation,
            dtype: T::DTYPE,
        }
        .into())
    }
}
impl<T, R, Op> Export<T, R> for Op
where
    T: TensorElement,
    R: TensorElement,
    Op: 'static + BinaryKernel<T, R> + clumsy_compute::ops::OperationConfig,
    Op::Output: TensorElement,
{
    fn preflight(&self, _: &'static str, device: &CudaDevice, prepared: &Prepared) -> Result<()> {
        if prepared.output_layout().numel() == 0 {
            return Ok(());
        }
        let args: clumsy_kernels::binary::arguments::BinaryArgs<T, Op::Output, Op, R> = prepared
            .bind(core::ptr::null(), core::ptr::null(), core::ptr::null_mut())
            .with_parameter(*self);
        let work = prepared.work_for::<T, R, Op::Output>()?;
        device.plan(&clumsy_kernels::BINARY, &args.kernel_with_work(&work)?, &args, &work)?;
        Ok(())
    }
    fn apply<'a>(
        &'a self,
        _: &'static str,
        a: &'a CudaAllocation,
        b: &'a CudaAllocation,
        [a_offset, b_offset]: [usize; 2],
        prepared: Prepared,
        finish: impl FnOnce(crate::PooledAllocation, Prepared) -> Result<Tensor> + 'a,
    ) -> Result<BinaryOutput<'a>> {
        let device = &a.device;
        let stream = device.stream();
        let len = prepared.output_layout().numel();
        let mut output = crate::pool::allocate(len * size_of::<Op::Output>(), crate::DeviceRef::Cuda(device))?;
        if len == 0 {
            return Ok(Either::Left(finish(output, prepared)?));
        }
        let work = prepared.work_for::<T, R, Op::Output>()?;
        let submit = move |prepared: Prepared, metadata: Option<CudaSlice<u8>>| {
            device.context().bind_to_thread()?;
            {
                let (lhs, _lhs_guard) = a.read();
                let (rhs, _rhs_guard) = b.read();
                let (axes, _axes_guard) = match &metadata {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let (destination, _output_guard) = output.cuda_mut()?.write();
                let args = prepared
                    .bind(
                        (lhs + (a_offset * size_of::<T>()) as u64) as *const T,
                        (rhs + (b_offset * size_of::<R>()) as u64) as *const R,
                        destination as *mut Op::Output,
                    )
                    .with_metadata(axes as *const u8)
                    .with_parameter(*self);
                // All four guards live through enqueue. Metadata and input owners
                // may drop afterward: the retained allocation orders its free after use.
                // SAFETY: args and work come from the same `prepared`, which the sole caller (execution.rs
                // Binary::apply) built from these tensors' layouts; inputs are same-device reads at
                // Tensor-validated offsets, the output holds len fresh values, and all guards are live.
                unsafe {
                    device.binary_map(&args, &work, prepared.traversal())?;
                }
            }
            device.context().check_err()?;
            finish(output, prepared)
        };
        let bytes = prepared.metadata();
        if bytes.is_empty() {
            return Ok(Either::Left(submit(prepared, None)?));
        }
        if let Some(data) = enqueue_metadata(device, bytes).context("upload binary layout metadata")? {
            return Ok(Either::Left(submit(prepared, Some(data))?));
        }
        // Capture needs the driver's exact static-upload record/replay check.
        // Also await rather than detach without a scheduler or a free cache slot.
        Ok(Either::Right(
            async move {
                let metadata = CudaAllocation::copy_async(prepared.metadata(), device)
                    .await
                    .context("upload binary layout metadata")?;
                submit(prepared, metadata.data)
            }
            .boxed_local(),
        ))
    }
}
