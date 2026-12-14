//! Native updates keep the existing writable owner and its storage grants.
use super::*;
use crate::operation::kernel::Kernel;
use clumsy_compute::{
    ops::Add,
    raw_tensor::MapWork,
};
use clumsy_kernels::binary::{
    accumulate::{
        AccumulateKernel,
        transpose::{
            self,
            TransposeKernel,
        },
    },
    prepare,
};

pub(super) async fn add(target: &mut TensorMut, source: &Tensor, shared: bool) -> Result<()> {
    match target.dtype() {
        DType::BF16 => typed::<crate::BF16>(target, source, shared).await,
        DType::F32 => typed::<f32>(target, source, shared).await,
        DType::F64 => typed::<f64>(target, source, shared).await,
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "add_assign",
            dtype,
        }
        .into()),
    }
}

async fn typed<T: TensorElement + AccumulateKernel + TransposeKernel>(
    target: &mut TensorMut,
    source: &Tensor,
    shared: bool,
) -> Result<()> {
    if !shared
        && source.layout().rank() == 2
        && source.layout().stride(0) == 1
        && transpose::admitted(
            source.layout().dim(0),
            source.layout().dim(1),
            source.layout().stride(1),
        )
    {
        return transposed::<T>(target, source).await;
    }
    let owner = target.device().to_owned();
    let prepared = prepare(target.layout(), source.layout())?;
    let axes = Tensor::from_slice_on(prepared.metadata(), &[prepared.metadata().len()], &owner).await?;
    let descriptor = prepared.bind::<T, T, T>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    let entry = T::KERNELS[descriptor.entry() as usize];
    let kernel = Kernel::new(&owner, &clumsy_kernels::BINARY, &entry);
    let work = MapWork::scalar(target.numel() as u64);
    // Explicit mutation already owns this writable role. Detaching this local
    // alias preserves the caller's leaf identity without recording the update.
    let mut writable = TensorMut(target.0.detach());
    let inputs = [&axes, source];
    let inputs = if shared { &inputs[..1] } else { &inputs[..] };
    // SAFETY: add_assign validated dtype/shape and rejected every nonidentity
    // overlap. The worker reads and updates only its own initialized destination.
    // Exact self-add omits an independent input grant and binds its source from
    // that same exclusive output grant; ordinary Global handles permit aliasing.
    // A distinct source and metadata stay guarded by write_into through submit.
    unsafe {
        kernel
            .write_into(inputs, &mut [&mut writable], &[], &work, |inputs, outputs, _| {
                let output = outputs[0].dense::<T>()?;
                let input = if shared {
                    output.cast_const()
                } else {
                    inputs[1].dense::<T>()?
                };
                Ok(prepared
                    .bind::<T, T, T>(core::ptr::null(), input, output)
                    .with_parameter(Add)
                    .with_metadata(inputs[0].dense::<u8>()?))
            })
            .await
    }
}

async fn transposed<T: TensorElement + TransposeKernel>(target: &mut TensorMut, source: &Tensor) -> Result<()> {
    let owner = target.device().to_owned();
    let mut writable = TensorMut(target.0.detach());
    let kernel = Kernel::new(&owner, &clumsy_kernels::BINARY, &T::TRANSPOSE);
    // SAFETY: the caller validated the distinct source and initialized writable
    // target, matched their dtype/shape, and admitted the source's [1,pitch]
    // layout. The checked binding applies the source origin. The tile worker
    // reads each source cell once and updates only the matching destination;
    // write_into holds disjoint storage grants through the native submission.
    unsafe {
        kernel
            .write_into(&[source], &mut [&mut writable], &[], &(), |inputs, outputs, _| {
                Ok(transpose::Args {
                    source: clumsy_compute::memory::Global::new(inputs[0].dense::<T>()?),
                    output: clumsy_compute::memory::Global::new_mut(outputs[0].dense::<T>()?),
                    rows: source.layout().dim(0) as u64,
                    cols: source.layout().dim(1) as u64,
                    source_pitch: source.layout().stride(1) as u64,
                })
            })
            .await
    }
}
