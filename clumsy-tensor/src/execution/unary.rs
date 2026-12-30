//! One-input dispatch. Bound values travel in the operation, not scalar tensors.
use crate::storage::Allocation;
use crate::{
    Result,
    Tensor,
    TensorElement,
    TensorError,
};
use anyhow::Context;
use clumsy_compute::{
    Contiguous,
    RawTensor,
    Scalar,
    ops::UnaryOp,
};
use clumsy_kernels::unary;
use futures_util::FutureExt;
use futures_util::future::{
    Either,
    LocalBoxFuture,
};
use std::time::Duration;

// Only forked CPU work and dynamic launches need an erased future.
type UnaryOutput<'a> = Either<Tensor, LocalBoxFuture<'a, Result<Tensor>>>;

pub(crate) async fn map_unary<Op: 'static>(op: Op, input: &Tensor) -> Result<Tensor> {
    let capture = crate::capture::Attempt::new();
    let result = apply_unary(op, input).await.context(core::any::type_name::<Op>());
    if result.is_ok() {
        crate::tuning::unenrolled(crate::tuning::ProfileFamily::Unary);
    }
    capture.finish(result)
}

// One dispatch without `map_unary`'s capture attempt, tuning count and error
// context, which belong to the call that started it: the CPU's run of an
// operation a dynamic device declined comes back through here.
//
// The input grant excludes aliased writes through the CPU fork's barrier or
// while a dynamic device allocates, prepares and submits.
#[allow(clippy::await_holding_refcell_ref)]
async fn apply_unary<Op: 'static>(op: Op, input: &Tensor) -> Result<Tensor> {
    let allocation = input.storage().read()?;
    let overhead = if matches!(&*allocation, Allocation::Cpu(_)) {
        super::calibration::overhead::<Op>(input, None).await
    } else {
        None
    };
    macro_rules! dispatch {
        ($($dtype:pat=>$ty:ty),+ $(,)?) => {
            match input.dtype() {$($dtype=><Op as Unary<$ty>>::apply(op,input,&allocation,overhead),)+
                dtype=>Err(TensorError::UnsupportedOperation {operation:core::any::type_name::<Op>(),dtype}.into()),
            }
        };
    }
    let output = crate::profiling::range(c"clumsy.tensor.apply", input.numel() as u64, || {
        crate::capabilities::runtime_scalars!(dispatch)
    })?;
    match output {
        Either::Left(output) => Ok(output),
        Either::Right(pending) => pending.await,
    }
}
trait Unary<T: TensorElement>: Sized {
    fn apply<'a>(
        self,
        input: &'a Tensor,
        allocation: &'a Allocation,
        overhead: Option<Duration>,
    ) -> Result<UnaryOutput<'a>>;
}
impl<T: TensorElement, Op: 'static> Unary<T> for Op {
    default fn apply<'a>(self, _: &'a Tensor, _: &'a Allocation, _: Option<Duration>) -> Result<UnaryOutput<'a>> {
        Err(TensorError::UnsupportedOperation {
            operation: core::any::type_name::<Op>(),
            dtype: T::DTYPE,
        }
        .into())
    }
}
impl<T, Op> Unary<T> for Op
where
    T: TensorElement,
    Op: UnaryOp<T> + 'static,
    Op::Output: TensorElement,
{
    fn apply<'a>(
        self,
        input: &'a Tensor,
        allocation: &'a Allocation,
        overhead: Option<Duration>,
    ) -> Result<UnaryOutput<'a>> {
        <Self as UnaryOp<T>>::validate_config(&self).map_err(anyhow::Error::msg)?;
        let backward = crate::autograd::unary_rule::<T, Op>(input, &self)?;
        let prepared = unary::prepare(input.layout()).map_err(TensorError::from)?;
        if let Some(rule) = &backward {
            crate::spec::extent(prepared.output_layout(), rule.output.dtype)?;
        }
        let len = prepared.output_layout().numel();
        let bytes = super::family::output_bytes(len, size_of::<Op::Output>())?;
        let finish =
            move |op: Self, allocation: crate::PooledAllocation, prepared: unary::Prepared| -> Result<Tensor> {
                // SAFETY: each arm ran (CPU), enqueued on the owner stream (GPU) or submitted to its device
                // (dynamic) the entry writing all len values of its fresh len-value allocation; empty outputs
                // are zero bytes and errors return early.
                let output = Tensor::from_storage(
                    unsafe { allocation.assume_init(Op::Output::DTYPE) },
                    prepared.into_output_layout(),
                    0,
                )?;
                crate::capture::operation(&op, &[input], &output, || crate::capture::ShapeRule::Preserve {
                    input: 0,
                })?;
                if let Some(make_rule) = backward {
                    (make_rule.record)(op, input, output)
                } else {
                    Ok(output)
                }
            };
        let allocation = match allocation {
            Allocation::Cpu(source) => {
                let mut output = crate::pool::allocate(bytes, crate::DeviceRef::Cpu)?;
                let source = source
                    .pointer
                    .as_ptr()
                    .cast::<T>()
                    .wrapping_add(input.start_offset())
                    .cast_const();
                let destination = output.cpu_mut()?.as_mut_ptr().cast::<Op::Output>();
                if (overhead.is_some() || len >= super::parallel::MIN_ELEMENTS) && input.layout().is_contiguous() {
                    // SAFETY: the inline spans below are flat here. apply_unary holds
                    // the read grant until the fork joins, including on cancellation.
                    match unsafe { super::parallel::fork_unary(&self, input, source, destination, output, overhead) } {
                        Ok(forked) => {
                            return Ok(Either::Right(
                                async move { finish(self, forked.join().await?, prepared) }.boxed_local(),
                            ));
                        }
                        Err(inline) => output = inline,
                    }
                }
                let a = RawTensor::from_raw_parts(source, input.layout());
                let out = RawTensor::from_raw_parts_mut(destination, Contiguous::new(len));
                // Storage guards span execution. Every address/count is validated;
                // output is disjoint and freed without publishing if the op panics.
                // SAFETY: `a` spans input.layout() from its Tensor-validated start offset in storage held
                // by map_unary's read guard; `out` is the fresh, disjoint, scalar-aligned allocation of
                // len = input numel values (RawTensor::map asserts the counts only under debug assertions).
                unsafe {
                    a.map(&out, &self);
                }
                output
            }
            #[cfg(feature = "cuda")]
            Allocation::Cuda(source) => CudaUnary::<T>::execute(&self, source, input.start_offset(), &prepared)?,
            #[cfg(feature = "hip")]
            Allocation::Hip(source) => super::hip::Unary::<T>::execute(&self, source, input.start_offset(), &prepared)?,
            #[cfg(feature = "dynamic")]
            Allocation::Dynamic(_) => {
                return Ok(Either::Right(
                    async move {
                        let launch =
                            match <Self as super::dynamic::Unary<T>>::execute(&self, input, allocation, &prepared) {
                                Ok(launch) => launch.await,
                                Err(refusal) => Err(refusal),
                            };
                        match (launch, input.device()) {
                            (Ok(output), _) => finish(self, crate::PooledAllocation::unpooled(output), prepared),
                            // The operation is still owned here, so the CPU can apply it.
                            (Err(refusal), crate::DeviceRef::Dynamic(device)) => {
                                super::dynamic::last_resort(device, refusal, [input], async |[input]| {
                                    apply_unary(self, &input).await
                                })
                                .await
                            }
                            (Err(refusal), _) => Err(refusal),
                        }
                    }
                    .boxed_local(),
                ));
            }
        };
        Ok(Either::Left(finish(self, allocation, prepared)?))
    }
}

#[cfg(feature = "cuda")]
trait CudaUnary<T: TensorElement>: UnaryOp<T> {
    fn execute(
        &self,
        input: &crate::CudaAllocation,
        offset: usize,
        prepared: &unary::Prepared,
    ) -> Result<crate::PooledAllocation>;
}
#[cfg(feature = "cuda")]
impl<T: TensorElement, Op: UnaryOp<T> + 'static> CudaUnary<T> for Op {
    default fn execute(
        &self,
        _: &crate::CudaAllocation,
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
#[cfg(feature = "cuda")]
impl<T, U, Op> CudaUnary<T> for Op
where
    T: TensorElement,
    U: TensorElement,
    Op: UnaryOp<T, Output = U> + unary::UnaryKernel<T, U> + 'static,
{
    fn execute(
        &self,
        input: &crate::CudaAllocation,
        offset: usize,
        prepared: &unary::Prepared,
    ) -> Result<crate::PooledAllocation> {
        use clumsy_kernels::cuda::UseGuard;
        let device = &input.device;
        let stream = device.stream();
        let len = prepared.output_layout().numel();
        let mut output = crate::pool::allocate(len * size_of::<U>(), crate::DeviceRef::Cuda(device))?;
        if len == 0 {
            return Ok(output);
        }
        let work = prepared.work_for::<T, U>()?;
        let metadata = if prepared.metadata().is_empty() {
            None
        } else {
            Some(
                stream
                    .clone_htod(prepared.metadata())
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
            let (destination, _output_guard) = output.cuda_mut()?.write();
            let args = prepared
                .bind(
                    (source as *const T).wrapping_add(offset),
                    destination as *mut U,
                    self.parameter(),
                )
                .with_metadata(axes as *const u8);
            let kernel = args.kernel_for(clumsy_compute::launch::Backend::Cuda, self, &work)?;
            // The captured parameter is copied only into args. No operand buffer,
            // upload/fill kernel, or device scalar readback is created here.
            // SAFETY: args, work and kernel come from the `prepared` that the sole caller (Unary::apply
            // above) built from input.layout(); the source is read at its Tensor-validated offset, the
            // output holds len fresh values, and all guards are live through this enqueue.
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
