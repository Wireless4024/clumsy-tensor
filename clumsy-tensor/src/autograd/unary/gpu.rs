//! Bind saved Tensor values to the shared arity VJP; no derivative math here.
use super::{
    Rule,
    TaylorCapability,
    TaylorSeries,
    WriteMode,
    validate,
};
use crate::{
    DeviceRef,
    Result,
    Tensor,
    TensorElement,
    TensorError,
    TensorMut,
    storage::Allocation,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use anyhow::Context;
use clumsy_kernels::UNARY;
use clumsy_kernels::unary::backward::BackwardKernel;
use clumsy_kernels::unary::backward::PrepareError;
use clumsy_kernels::unary::backward::Prepared;
use core::{
    fmt,
    marker::PhantomData,
};

pub(super) fn check<T: TensorElement, Op: BackwardKernel<T>>(input: &Tensor) -> Result<()> {
    match input.device() {
        #[cfg(feature = "cuda")]
        DeviceRef::Cuda(device) => {
            if input.numel() != 0 {
                device.modules().borrow_mut().resources(&UNARY, &Op::BACKWARD)?;
            }
        }
        #[cfg(feature = "hip")]
        DeviceRef::Hip(device) => {
            if input.numel() != 0 {
                device.modules().borrow_mut().resources(&UNARY, &Op::BACKWARD)?;
            }
        }
        DeviceRef::Cpu => return Err(TensorError::BackendMismatch.into()),
        #[cfg(feature = "dynamic")]
        DeviceRef::Dynamic(device) => {
            return Err(clumsy_kernels::backend::UnsupportedOperation {
                backend: device.erased().backend(),
                operation: "native unary backward",
            }
            .into());
        }
    }
    Ok(())
}
pub(super) fn record<
    T: TensorElement + crate::ArithmeticIdentity,
    Op: BackwardKernel<T> + clumsy_compute::ops::UnaryBackward<T> + 'static,
>(
    op: Op,
    input: &Tensor,
    output: Tensor,
) -> Result<Tensor> {
    crate::autograd::builtin::unary(
        output,
        input,
        Gpu::<T, Op> { op, input: PhantomData },
        crate::spec::services::<T>(),
    )
}
struct Gpu<T, Op> {
    op: Op,
    input: PhantomData<fn(T) -> T>,
}
impl<T, Op> fmt::Debug for Gpu<T, Op> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(core::any::type_name::<Op>())
    }
}
impl<T: TensorElement, Op: BackwardKernel<T> + clumsy_compute::ops::UnaryBackward<T> + 'static> Rule for Gpu<T, Op> {
    fn name(&self) -> &'static str {
        core::any::type_name::<Op>()
    }
    fn graph(&self) -> bool {
        <Op as super::graph::Capability<T>>::supported()
    }
    fn taylor_supported(&self) -> bool {
        self.graph() && self.op.supported(T::DTYPE)
    }
    async fn taylor(&self, input: &TaylorSeries, output: &Tensor, order: usize) -> Result<TaylorSeries> {
        self.op.propagate(input, output, order).await
    }
    async fn gradients(&self, input: &Tensor, output: &Tensor, grad: &Tensor) -> Result<Tensor> {
        <Op as super::graph::Capability<T>>::gradient(&self.op, input, output, grad).await
    }
    fn backward(
        &self,
        input: &Tensor,
        output: &Tensor,
        grad: &Tensor,
        target: &mut TensorMut,
        mode: WriteMode,
    ) -> Result<()> {
        <Op as clumsy_compute::ops::UnaryBackward<T>>::validate_backward(&self.op).map_err(anyhow::Error::msg)?;
        validate(input, output, grad, target, [T::DTYPE; 4])?;
        if input.numel() == 0 {
            return Ok(());
        }
        let prepared = Prepared::new(input.layout(), output.layout(), grad.layout()).map_err(|error| match error {
            PrepareError::Layout(error) => TensorError::Layout(error),
            PrepareError::Shape => TensorError::ShapeMismatch,
        })?;
        let x = input.storage().read()?;
        let y = output.storage().read()?;
        let g = grad.storage().read()?;
        let mut destination = target.storage().write()?;
        match (&*x, &*y, &*g, &mut *destination) {
            #[cfg(feature = "cuda")]
            (Allocation::Cuda(x), Allocation::Cuda(y), Allocation::Cuda(g), Allocation::Cuda(destination)) => {
                use clumsy_kernels::cuda::UseGuard;
                let device = &x.device;
                let stream = device.stream();
                device.context().bind_to_thread()?;
                let metadata = if prepared.metadata().is_empty() {
                    None
                } else {
                    Some(
                        stream
                            .clone_htod(prepared.metadata())
                            .context("upload unary backward metadata")?,
                    )
                };
                {
                    let (x, _x_guard) = x.read();
                    let (y, _y_guard) = y.read();
                    let (g, _g_guard) = g.read();
                    let (destination, _destination_guard) = destination.write();
                    let (axes, _axes_guard) = match &metadata {
                        Some(data) => data.device_ptr(stream)?,
                        None => (0, UseGuard::empty()),
                    };
                    let args = prepared
                        .bind(
                            (x as *const T).wrapping_add(input.start_offset()),
                            (y as *const T).wrapping_add(output.start_offset()),
                            (g as *const T).wrapping_add(grad.start_offset()),
                            (destination as *mut T).wrapping_add(target.start_offset()),
                            self.op.parameter(),
                            mode,
                        )
                        .with_metadata(axes as *const u64);
                    // SAFETY: validate() checked T dtypes, equal dims, one device, a contiguous target and no
                    // shared storage; Prepared's uploaded metadata addresses offsets inside each source view, the
                    // destination covers the target's len initialized values, and every guard lives through enqueue.
                    unsafe {
                        device.launch(&UNARY, &Op::BACKWARD, &args, &())?;
                    }
                }
                device.context().check_err()?;
            }
            #[cfg(feature = "hip")]
            (Allocation::Hip(x), Allocation::Hip(y), Allocation::Hip(g), Allocation::Hip(destination)) => {
                use clumsy_kernels::hip::UseGuard;
                let device = &x.device;
                let stream = device.stream();
                device.context().bind_to_thread()?;
                let metadata = if prepared.metadata().is_empty() {
                    None
                } else {
                    Some(
                        device
                            .upload(prepared.metadata())
                            .context("upload unary backward metadata")?,
                    )
                };
                {
                    let (x, _x_guard) = x.read();
                    let (y, _y_guard) = y.read();
                    let (g, _g_guard) = g.read();
                    let (destination, _destination_guard) = destination.write();
                    let (axes, _axes_guard) = match &metadata {
                        Some(data) => data.device_ptr(stream)?,
                        None => (0, UseGuard::empty()),
                    };
                    let args = prepared
                        .bind(
                            (x as *const T).wrapping_add(input.start_offset()),
                            (y as *const T).wrapping_add(output.start_offset()),
                            (g as *const T).wrapping_add(grad.start_offset()),
                            (destination as *mut T).wrapping_add(target.start_offset()),
                            self.op.parameter(),
                            mode,
                        )
                        .with_metadata(axes as *const u64);
                    // SAFETY: validate() checked T dtypes, equal dims, one device, a contiguous target and no
                    // shared storage; Prepared's uploaded metadata addresses offsets inside each source view, the
                    // destination covers the target's len initialized values, and every guard lives through enqueue.
                    unsafe {
                        device.launch(&UNARY, &Op::BACKWARD, &args, &())?;
                    }
                }
                device.context().check_err()?;
            }
            _ => return Err(TensorError::BackendMismatch.into()),
        }
        Ok(())
    }
}
