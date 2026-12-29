//! Gated DeltaNet operations on nonempty, dense BF16 or F32 tensors on one
//! execution owner. The caller owns the sequence and publishes returned state.
//! Each operation selects its own specialization, using ordinary tensor operations
//! for other layouts, capture or missing transformer entries. Those operations
//! retain their own differentiation and capture limits. Invalid inputs, corrupt
//! images and execution failures are errors, not a reason to retry.
use anyhow::ensure;
use clumsy_compute::ops::NumericalPolicy;
use clumsy_tensor::{
    DType,
    DeviceRef,
    DynLayout,
    Result,
    StorageFormat,
    Tensor,
    operation::kernel::Kernel,
};

mod conv;
mod gates;
mod norm;
mod qkv;
pub(crate) mod slots;
mod step;

pub(crate) use conv::{
    History,
    conv,
};
pub(crate) use gates::gates;
pub(crate) use norm::{
    gated_norm,
    normalize,
};
pub(crate) use qkv::split_qkv;
pub(crate) use step::step;

// Fixed geometry of the fused entries, including their paired-slot variants.
const TAPS: usize = 4;
const HEAD_WIDTH: usize = 128;

// The shader's fused trees can round differently from the composed reductions.
// Only Fast opts into that change. Tracked GPU fusions still need a native plan.
fn gpu_fusion(device: DeviceRef<'_>) -> bool {
    device.native_gpu().is_some()
        || (!matches!(device, DeviceRef::Cpu) && NumericalPolicy::default() == NumericalPolicy::Fast)
}

// These stages have no fused derivative. Keep tracked inputs and capture
// on the ordinary operations, even when the forward entry is present.
fn untracked_fusion(inputs: &[&Tensor]) -> Result<bool> {
    let device = inputs[0].device();
    Ok((matches!(device, DeviceRef::Cpu) || gpu_fusion(device))
        && inputs.iter().all(|t| !t.requires_grad())
        && fusible_layout(inputs)?)
}

fn fusible_layout(inputs: &[&Tensor]) -> Result<bool> {
    Ok(inputs.iter().all(|t| t.layout().is_contiguous()) && clumsy_tensor::capture::if_capture(|| Ok(()))?.is_none())
}

// Tracked reductions must match the eager tree on the freshly packed F32
// products, not the physical origin of the inputs. Dynamic sums are indexed.
fn reduction_fusion(inputs: &[&Tensor], products: &[usize], reduced: &[usize]) -> Result<bool> {
    let device = inputs[0].device();
    if !gpu_fusion(device) || !fusible_layout(inputs)? {
        return Ok(false);
    }
    if !inputs.iter().any(|t| t.requires_grad()) {
        return Ok(true);
    }
    let Some(gpu) = device.native_gpu() else {
        return Ok(false);
    };
    if inputs
        .iter()
        .any(|t| t.gradient_spec().is_some_and(|g| g.dtype() != DType::F32))
    {
        return Ok(false);
    }
    let layout = DynLayout::contiguous(products)?;
    Ok(clumsy_kernels::reduce::PreparedReduce::new(&layout, reduced)?
        .column_sum_plan::<f32>(gpu)
        .is_some())
}

fn optional<A, T>(kernel: &Kernel<'_, A>, result: Result<T>) -> Result<Option<T>> {
    match result {
        Err(e) if kernel.unavailable(&e) => Ok(None),
        result => result.map(Some),
    }
}

fn dimensions<const N: usize>(input: &Tensor) -> Result<[usize; N]> {
    ensure!(
        input.rank() == N
            && input.numel() != 0
            && matches!(input.format(), StorageFormat::Dense(DType::BF16 | DType::F32)),
        "expected a nonempty dense BF16 or F32 DeltaNet tensor of rank {N}"
    );
    Ok(core::array::from_fn(|i| input.layout().dim(i)))
}

fn operand<const N: usize>(input: &Tensor, other: &Tensor, shape: [usize; N], dtype: DType) -> Result<()> {
    ensure!(
        other.layout().dims().eq(shape)
            && other.format() == StorageFormat::Dense(dtype)
            && input.device().same_device(&other.device()),
        "expected a dense {dtype:?} DeltaNet operand of shape {shape:?} on the input device"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
