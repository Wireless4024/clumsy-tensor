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
    Result,
    StorageFormat,
    Tensor,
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
        && inputs.iter().all(|t| t.layout().is_contiguous() && !t.requires_grad())
        && clumsy_tensor::capture::if_capture(|| Ok(()))?.is_none())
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
