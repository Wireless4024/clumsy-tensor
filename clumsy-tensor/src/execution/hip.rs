//! Allocation binding and submission only; arity owns the operation and traversal.
use crate::{
    Result,
    TensorElement,
    TensorError,
    storage::HipAllocation,
};
use anyhow::Context;
use clumsy_compute::ops::BinaryOp;
use clumsy_kernels::binary::Prepared;
use clumsy_kernels::binary::arguments::BinaryKernel;
use clumsy_kernels::hip::UseGuard;

trait Export<T: TensorElement, R: TensorElement>: BinaryOp<T, R> {
    fn preflight(&self, operation: &'static str, device: &crate::HipDevice, prepared: &Prepared) -> Result<()>;
    fn apply(
        &self,
        operation: &'static str,
        a: &HipAllocation,
        b: &HipAllocation,
        a_offset: usize,
        b_offset: usize,
        prepared: &Prepared,
    ) -> Result<crate::PooledAllocation>;
}
impl<T: TensorElement, R: TensorElement, Op: BinaryOp<T, R> + 'static> Export<T, R> for Op {
    default fn preflight(&self, operation: &'static str, _: &crate::HipDevice, _: &Prepared) -> Result<()> {
        Err(TensorError::UnsupportedOperation {
            operation,
            dtype: T::DTYPE,
        }
        .into())
    }
    default fn apply(
        &self,
        operation: &'static str,
        _: &HipAllocation,
        _: &HipAllocation,
        _: usize,
        _: usize,
        _: &Prepared,
    ) -> Result<crate::PooledAllocation> {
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
    fn preflight(&self, _: &'static str, device: &crate::HipDevice, prepared: &Prepared) -> Result<()> {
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
    fn apply(
        &self,
        _: &'static str,
        a: &HipAllocation,
        b: &HipAllocation,
        a_offset: usize,
        b_offset: usize,
        prepared: &Prepared,
    ) -> Result<crate::PooledAllocation> {
        let device = &a.device;
        let stream = device.stream();
        let len = prepared.output_layout().numel();
        let mut output = crate::pool::allocate(len * size_of::<Op::Output>(), crate::DeviceRef::Hip(device))?;
        if len == 0 {
            return Ok(output);
        }
        let work = prepared.work_for::<T, R, Op::Output>()?;
        let metadata = if prepared.metadata().is_empty() {
            None
        } else {
            Some(
                device
                    .upload(prepared.metadata())
                    .context("upload binary layout metadata")?,
            )
        };
        {
            device.context().bind_to_thread()?;
            let (lhs, _lhs_guard) = a.read();
            let (rhs, _rhs_guard) = b.read();
            let (axes, _axes_guard) = match &metadata {
                Some(data) => data.device_ptr(stream)?,
                None => (0, UseGuard::empty()),
            };
            let (destination, _output_guard) = output.hip_mut()?.write();
            let args = prepared
                .bind(
                    (lhs + (a_offset * size_of::<T>()) as u64) as *const T,
                    (rhs + (b_offset * size_of::<R>()) as u64) as *const R,
                    destination as *mut Op::Output,
                )
                .with_metadata(axes as *const u8)
                .with_parameter(*self);
            // All four guards live through enqueue. Metadata and input owners
            // may drop afterward: the HIP buffer waits for its owning stream.
            // SAFETY: args and work come from the same `prepared`, which the sole caller
            // (execution.rs Binary::apply) built from these tensors' layouts; inputs are same-device
            // reads at Tensor-validated offsets, the output holds len fresh values, guards are live.
            unsafe {
                device.binary_map(&args, &work, prepared.traversal())?;
            }
        }
        device.context().check_err()?;
        Ok(output)
    }
}
pub(super) fn preflight<T: TensorElement, R: TensorElement, Op: BinaryOp<T, R> + 'static>(
    op: &Op,
    operation: &'static str,
    device: &crate::HipDevice,
    prepared: &Prepared,
) -> Result<()> {
    <Op as Export<T, R>>::preflight(op, operation, device, prepared)
}
pub(super) fn map<T: TensorElement, R: TensorElement, Op: BinaryOp<T, R> + 'static>(
    op: &Op,
    operation: &'static str,
    a: &HipAllocation,
    b: &HipAllocation,
    a_offset: usize,
    b_offset: usize,
    prepared: &Prepared,
) -> Result<crate::PooledAllocation> {
    <Op as Export<T, R>>::apply(op, operation, a, b, a_offset, b_offset, prepared)
}

use clumsy_compute::ops::UnaryOp;
use clumsy_kernels::unary;
pub(super) trait Unary<T: TensorElement>: UnaryOp<T> {
    fn execute(
        &self,
        input: &crate::HipAllocation,
        offset: usize,
        prepared: &unary::Prepared,
    ) -> Result<crate::PooledAllocation>;
}
impl<T: TensorElement, Op: UnaryOp<T> + 'static> Unary<T> for Op {
    default fn execute(
        &self,
        _: &crate::HipAllocation,
        _: usize,
        _: &unary::Prepared,
    ) -> Result<crate::PooledAllocation> {
        Err(TensorError::UnsupportedOperation {
            operation: core::any::type_name::<Op>(),
            dtype: T::DTYPE,
        }
        .into())
    }
}
impl<T, U, Op> Unary<T> for Op
where
    T: TensorElement,
    U: TensorElement,
    Op: UnaryOp<T, Output = U> + unary::UnaryKernel<T, U> + 'static,
{
    fn execute(
        &self,
        input: &crate::HipAllocation,
        offset: usize,
        prepared: &unary::Prepared,
    ) -> Result<crate::PooledAllocation> {
        use clumsy_kernels::hip::UseGuard;
        let device = &input.device;
        let stream = device.stream();
        let len = prepared.output_layout().numel();
        let mut output = crate::pool::allocate(len * size_of::<U>(), crate::DeviceRef::Hip(device))?;
        if len == 0 {
            return Ok(output);
        }
        let work = prepared.work_for::<T, U>()?;
        let metadata = if prepared.metadata().is_empty() {
            None
        } else {
            Some(
                device
                    .upload(prepared.metadata())
                    .context("upload unary layout metadata")?,
            )
        };
        {
            device.context().bind_to_thread()?;
            let (source, _input_guard) = input.read();
            let (axes, _axes_guard) = match &metadata {
                Some(data) => data.device_ptr(stream)?,
                None => (0, UseGuard::empty()),
            };
            let (destination, _output_guard) = output.hip_mut()?.write();
            let args = prepared
                .bind(
                    (source as *const T).wrapping_add(offset),
                    destination as *mut U,
                    self.parameter(),
                )
                .with_metadata(axes as *const u8);
            let kernel = args.kernel_for(clumsy_compute::launch::Backend::Hip, self, &work)?;
            // The captured parameter is copied only into args. No operand buffer,
            // upload/fill kernel, or device scalar readback is created here.
            // SAFETY: args, work and kernel come from the `prepared` that the sole caller
            // (execution/unary.rs Unary::apply) built from input.layout(); the source is read at its
            // Tensor-validated offset, the output holds len fresh values, and all guards are live.
            unsafe {
                device
                    .modules()
                    .borrow_mut()
                    .launch(&clumsy_kernels::UNARY, stream, &kernel, &args, &work)?;
            }
        }
        device.context().check_err()?;
        Ok(output)
    }
}
