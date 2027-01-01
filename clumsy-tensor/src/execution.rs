//! One backend-pair check, one dtype switch, and the shared arity preparation.
use crate::storage::{
    Allocation,
    CpuAllocation,
};
use crate::{
    Result,
    Tensor,
    TensorElement,
    TensorError,
};
use anyhow::Context;
use clumsy_compute::{
    Scalar,
    ops::BinaryOp,
};
use clumsy_kernels::binary;
use futures_util::FutureExt;
use futures_util::future::{
    Either,
    LocalBoxFuture,
};

// Inline work returns directly. Only suspended preparation or forked CPU
// work needs an erased future.
type BinaryOutput<'a> = Either<Tensor, LocalBoxFuture<'a, Result<Tensor>>>;
mod calibration;
mod parallel;
mod unary;
pub(crate) use unary::map_unary;
pub(crate) mod conv;
#[cfg(feature = "dynamic")]
pub(crate) mod dynamic;
pub(crate) mod family;

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "hip")]
mod hip;

enum Inputs<'a> {
    #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
    Transfer,
    Cpu(&'a CpuAllocation, &'a CpuAllocation, Option<std::time::Duration>),
    #[cfg(feature = "cuda")]
    Cuda(&'a crate::storage::CudaAllocation, &'a crate::storage::CudaAllocation),
    #[cfg(feature = "hip")]
    Hip(&'a crate::storage::HipAllocation, &'a crate::storage::HipAllocation),
    #[cfg(feature = "dynamic")]
    Dynamic(&'a Allocation, &'a Allocation),
}

#[cfg(feature = "dynamic")]
clumsy_runtime::task_local! { static NO_CPU_FALLBACK: (); }

/// Keep a composition on its execution owner even when its individual
/// operations are untracked. Scope the refusal to this future, not to other
/// work sharing the thread's transfer permission.
pub(crate) async fn without_cpu_fallback<F: Future>(owner: &Tensor, work: F) -> F::Output {
    #[cfg(feature = "dynamic")]
    if matches!(owner.device(), crate::DeviceRef::Dynamic(_)) {
        return NO_CPU_FALLBACK.scope((), work).await;
    }
    #[cfg(not(feature = "dynamic"))]
    let _ = owner;
    work.await
}

/// `attempt`, unless a dynamic `owner` declined the operation: then what the
/// CPU computes through `run` from copies of `inputs`, on the terms of the
/// dynamic module's `last_resort`. Other owners keep their result or error as
/// it is.
pub(crate) async fn or_last_resort<const N: usize>(
    owner: &Tensor,
    attempt: Result<Tensor>,
    inputs: [&Tensor; N],
    run: impl core::ops::AsyncFnOnce([Tensor; N]) -> Result<Tensor>,
) -> Result<Tensor> {
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = owner.device() {
        return match attempt {
            Err(refusal) => dynamic::last_resort(device, refusal, inputs, run).await,
            output => output,
        };
    }
    #[cfg(not(feature = "dynamic"))]
    let _ = (owner, inputs, run);
    attempt
}

/// Execute on the first input's owner. Only a dynamic backend can decline
/// and need a second invocation; a native-only build uses the owner's future
/// directly. Both invocations take ownership of their handles.
pub(crate) fn on_owner<const N: usize>(
    inputs: [&Tensor; N],
    run: impl AsyncFnOnce([Tensor; N]) -> Result<Tensor> + Copy,
) -> impl Future<Output = Result<Tensor>> {
    let attempt = run(inputs.map(Tensor::clone));
    #[cfg(feature = "dynamic")]
    return async move { or_last_resort(inputs[0], attempt.await, inputs, run).await };
    #[cfg(not(feature = "dynamic"))]
    attempt
}

pub(crate) fn map_binary<'a, Op: 'static>(
    op: &'a Op,
    operation: &'static str,
    lhs: &'a Tensor,
    rhs: &'a Tensor,
) -> impl Future<Output = Result<Tensor>> + 'a {
    #[cfg(feature = "fastrace")]
    fastrace::local::LocalSpan::add_property(|| ("elements", lhs.numel().to_string()));
    on_owner([lhs, rhs], move |inputs| binary_on_owner(op, operation, inputs))
}

// Input grants exclude aliased writes across native metadata uploads, dynamic
// preparation and forked CPU work. None reborrow these storage cells.
#[allow(clippy::await_holding_refcell_ref)]
async fn binary_on_owner<Op: 'static>(op: &Op, operation: &'static str, values: [Tensor; 2]) -> Result<Tensor> {
    let [lhs, rhs] = &values;
    lhs.device().cooperate().await;
    let capture = crate::capture::Attempt::new();
    let result = crate::tuning::observe(crate::tuning::ProfileFamily::Binary, || async {
        let mut moved = None;
        loop {
            let rhs = moved.as_ref().unwrap_or(rhs);
            let lhs_storage = lhs.storage().read()?;
            let rhs_storage = rhs.storage().read()?;
            let inputs = match (&*lhs_storage, &*rhs_storage) {
                (Allocation::Cpu(a), Allocation::Cpu(b)) => Inputs::Cpu(a, b, calibration::overhead::<Op>(lhs, Some(rhs)).await),
                #[cfg(feature = "cuda")]
                (Allocation::Cuda(a), Allocation::Cuda(b)) if a.device.same_device(&b.device) => Inputs::Cuda(a, b),
                #[cfg(feature = "hip")]
                (Allocation::Hip(a), Allocation::Hip(b)) if a.device.same_device(&b.device) => Inputs::Hip(a, b),
                #[cfg(feature = "dynamic")]
                (lhs @ Allocation::Dynamic(a), rhs @ Allocation::Dynamic(b))
                    if a.device().same_device(b.device()) =>
                {
                    Inputs::Dynamic(lhs, rhs)
                }
                #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
                _ => {
                    crate::transfer::check_implicit(operation, lhs, rhs)?;
                    Inputs::Transfer
                }
            };
            macro_rules! dispatch {
                ($($dtype:pat => $ty:ty),+ $(,)?) => {
                    dispatch!(@pairs [f32, f64, clumsy_compute::BigDecimal<3>, clumsy_compute::BigDecimal<15>]; $($dtype => $ty),+)
                };
                (@pairs [$($real:ty),+]; $($dtype:pat => $ty:ty),+) => {
                    match (lhs.dtype(), rhs.dtype()) {
                        $(($dtype, $dtype) => <Op as Binary<$ty, $ty>>::apply(op, operation, lhs, rhs, inputs),)+
                        (crate::DType::BF16, crate::DType::F32) => <Op as Binary<crate::BF16, f32>>::apply(op, operation, lhs, rhs, inputs),
                        $((<crate::Complex<$real> as crate::Scalar>::DTYPE, <$real as crate::Scalar>::DTYPE) =>
                            <Op as Binary<crate::Complex<$real>, $real>>::apply(op, operation, lhs, rhs, inputs),
                        (<$real as crate::Scalar>::DTYPE, <crate::Complex<$real> as crate::Scalar>::DTYPE) =>
                            <Op as Binary<$real, crate::Complex<$real>>>::apply(op, operation, lhs, rhs, inputs),)+
                        (expected, actual) if expected != actual => Err(TensorError::DType {expected,actual}.into()),
                        (dtype, _) => Err(TensorError::UnsupportedOperation { operation, dtype }.into()),
                    }
                };
            }
            match crate::capabilities::runtime_scalars!(dispatch)? {
                Some(Either::Left(output)) => return Ok(output),
                Some(Either::Right(future)) => return future.await,
                None if moved.is_some() => return Err(TensorError::BackendMismatch.into()),
                None => {}
            }
            // Preflight succeeded. Release both read grants before moving the
            // right operand, then dispatch with the transferred graph value.
            drop((lhs_storage, rhs_storage));
            moved = Some(crate::transfer::prepare_input(rhs, lhs.device()).await?.into_owned());
        }
    })
    .await
    .context(operation);
    capture.finish(result)
}

/// Whether the registered Tensor addition can combine two terms and keep
/// the result in the same dtype. This says nothing about device images.
pub(crate) fn supports_add(dtype: crate::DType) -> bool {
    use clumsy_compute::ops::Add;
    macro_rules! dispatch {
        ($($dtype:pat => $ty:ty),+ $(,)?) => {
            match dtype {
                $($dtype => <Add as Binary<$ty, $ty>>::output_dtype() == Some(dtype),)+
                _ => false,
            }
        };
    }
    crate::capabilities::runtime_scalars!(dispatch)
}

// Method-only specialization bridges ordered runtime dtype pairs to BinaryOp<T, R>.
// There is no per-operation table or specialized associated type. Operator
// TYPES remain 'static; no specialization on erased borrowed lifetimes.
// https://rust-lang.github.io/rfcs/1210-impl-specialization.html
trait Binary<T: TensorElement, R: TensorElement> {
    fn output_dtype() -> Option<crate::DType>;

    // None requests input preparation after all typed checks, before execution.
    fn apply<'a>(
        &'a self,
        operation: &'static str,
        lhs: &'a Tensor,
        rhs: &'a Tensor,
        inputs: Inputs<'a>,
    ) -> Result<Option<BinaryOutput<'a>>>;
}
impl<T: TensorElement, R: TensorElement, Op: 'static> Binary<T, R> for Op {
    default fn output_dtype() -> Option<crate::DType> {
        None
    }

    default fn apply<'a>(
        &'a self,
        operation: &'static str,
        _: &'a Tensor,
        _: &'a Tensor,
        _: Inputs<'a>,
    ) -> Result<Option<BinaryOutput<'a>>> {
        Err(TensorError::UnsupportedOperation {
            operation,
            dtype: T::DTYPE,
        }
        .into())
    }
}
impl<T, R, Op> Binary<T, R> for Op
where
    T: TensorElement,
    R: TensorElement,
    Op: BinaryOp<T, R> + 'static,
    Op::Output: TensorElement,
{
    fn output_dtype() -> Option<crate::DType> {
        Some(Op::Output::DTYPE)
    }

    fn apply<'a>(
        &'a self,
        _operation: &'static str,
        lhs: &'a Tensor,
        rhs: &'a Tensor,
        inputs: Inputs<'a>,
    ) -> Result<Option<BinaryOutput<'a>>> {
        let backward = crate::autograd::binary::<T, R, Op>(lhs, rhs)?;
        let prepared = binary::prepare(lhs.layout(), rhs.layout()).map_err(|e| match e {
            binary::PrepareError::Layout(e) => TensorError::Layout(e),
            binary::PrepareError::Broadcast { axis, lhs, rhs } => TensorError::Broadcast { axis, lhs, rhs },
        })?;
        let len = prepared.output_layout().numel();
        family::output_bytes(len, size_of::<Op::Output>())?;
        let finish = move |allocation: crate::PooledAllocation, prepared: binary::Prepared| -> Result<Tensor> {
            // SAFETY: each arm ran (CPU) or enqueued on the owner stream (GPU) the entry writing all len
            // values of its fresh len-value allocation; empty outputs are zero bytes and errors return early.
            let storage = unsafe { allocation.assume_init(Op::Output::DTYPE) };
            let output = Tensor::from_storage(storage, prepared.into_output_layout(), 0)?;
            crate::capture::operation(self, &[lhs, rhs], &output, || crate::capture::ShapeRule::Elementwise)?;
            let output = if let Some(kind) = backward {
                crate::autograd::builtin::arithmetic(output, lhs, rhs, kind)?
            } else {
                output
            };
            Ok(output)
        };
        let allocation = match inputs {
            #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
            Inputs::Transfer => {
                match lhs.device() {
                    crate::DeviceRef::Cpu => {}
                    #[cfg(feature = "cuda")]
                    crate::DeviceRef::Cuda(device) => {
                        <Op as cuda::Export<T, R>>::preflight(self, _operation, device, &prepared)?;
                    }
                    #[cfg(feature = "hip")]
                    crate::DeviceRef::Hip(device) => hip::preflight::<T, R, Op>(self, _operation, device, &prepared)?,
                    #[cfg(feature = "dynamic")]
                    crate::DeviceRef::Dynamic(device) => {
                        dynamic::BinaryEntry::<T, R>::preflight(self, _operation, device, lhs, rhs, &prepared)?;
                    }
                }
                return Ok(None);
            }
            Inputs::Cpu(a, b, overhead) => {
                let mut output = crate::pool::allocate(len * size_of::<Op::Output>(), crate::DeviceRef::Cpu)?;
                let args = prepared.bind(
                    a.pointer
                        .as_ptr()
                        .cast::<T>()
                        .wrapping_add(lhs.start_offset())
                        .cast_const(),
                    b.pointer
                        .as_ptr()
                        .cast::<R>()
                        .wrapping_add(rhs.start_offset())
                        .cast_const(),
                    output.cpu_mut()?.as_mut_ptr().cast::<Op::Output>(),
                );
                // Dtype was matched once. Tensor spans are validated and output
                // is fresh. A panic frees the unpublished raw owner, not values.
                let output = if overhead.is_some() || len >= parallel::MIN_ELEMENTS {
                    // SAFETY: the contract of the inline mapping below; map_binary's read guards stay
                    // held across the await of the returned future, so no writer reaches either input.
                    match unsafe { parallel::fork_binary(self, &args, output, [lhs, rhs], overhead) } {
                        Ok(forked) => {
                            return Ok(Some(Either::Right(
                                async move { finish(forked.join().await?, prepared) }.boxed_local(),
                            )));
                        }
                        Err(output) => output,
                    }
                } else {
                    output
                };
                // SAFETY: args come from prepare(lhs.layout(), rhs.layout()) and both start offsets, whose
                // spans Tensor::validate keeps inside storage held by map_binary's read guards; the output
                // is a fresh, disjoint, scalar-aligned allocation of exactly len values.
                self.unswitch(
                    #[inline(always)]
                    |op| unsafe { binary::map_selected(op, &args) },
                );
                output
            }
            #[cfg(feature = "cuda")]
            Inputs::Cuda(a, b) => {
                return <Op as cuda::Export<T, R>>::apply(
                    self,
                    _operation,
                    a,
                    b,
                    [lhs.start_offset(), rhs.start_offset()],
                    prepared,
                    finish,
                )
                .map(Some);
            }
            #[cfg(feature = "hip")]
            Inputs::Hip(a, b) => hip::map::<T, R, Op>(
                self,
                _operation,
                a,
                b,
                lhs.start_offset(),
                rhs.start_offset(),
                &prepared,
            )?,
            #[cfg(feature = "dynamic")]
            Inputs::Dynamic(a, b) => {
                return Ok(Some(Either::Right(
                    async move {
                        let allocation =
                            dynamic::BinaryEntry::<T, R>::execute(self, _operation, lhs, rhs, a, b, &prepared)?.await?;
                        finish(crate::PooledAllocation::unpooled(allocation), prepared)
                    }
                    .boxed_local(),
                )));
            }
        };
        Ok(Some(Either::Left(finish(allocation, prepared)?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_compute::ops::{
        Add,
        Mul,
        Sub,
    };

    #[test]
    fn one_storage_boundary_accepts_different_borrowed_operations() {
        clumsy_runtime::block_on(async {
            let a = Tensor::from_vec(vec![2.0f32, 3.0, 4.0, 5.0], &[2, 2]).unwrap();
            let b = Tensor::from_vec(vec![10.0f32, 20.0], &[2]).unwrap();
            assert_eq!(
                map_binary(&Add, "add", &a, &b)
                    .await
                    .unwrap()
                    .as_slice::<f32>()
                    .unwrap(),
                [12., 23., 14., 25.]
            );
            assert_eq!(
                map_binary(&Sub, "sub", &a, &b)
                    .await
                    .unwrap()
                    .as_slice::<f32>()
                    .unwrap(),
                [-8., -17., -6., -15.]
            );
            assert_eq!(
                map_binary(&Mul, "mul", &a, &b)
                    .await
                    .unwrap()
                    .as_slice::<f32>()
                    .unwrap(),
                [20., 60., 40., 100.]
            );
        });
    }
}
