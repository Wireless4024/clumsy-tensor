//! First-order equal-shape arithmetic writes through the gradient destination.
use crate::operation::{
    WriteMode,
    kernel::Kernel,
};
use crate::{
    BF16,
    DType,
    DeviceRef,
    Result,
    Tensor,
    TensorElement,
    TensorMut,
};
use clumsy_compute::{
    memory::Global,
    ops::Mul,
    raw_tensor::MapWork,
};
use clumsy_kernels::binary::{
    BinaryKernel,
    backward::{
        MulBackwardKernel,
        division::{
            self,
            DivBackwardKernel,
        },
        transpose::{
            self,
            TransposeMulKernel,
        },
    },
    prepare,
};

pub(super) fn admitted(lhs: &Tensor, rhs: &Tensor, grad: &Tensor) -> bool {
    // Semantic providers can supply arithmetic without a kernel family. Keep
    // their composition; shader launches still check the exact packet below.
    #[cfg(feature = "dynamic")]
    if let DeviceRef::Dynamic(device) = lhs.device()
        && !clumsy_kernels::catalogue::with_variant(&clumsy_kernels::BINARY, device.erased().backend(), |_, variant| {
            variant.and_then(clumsy_kernels::Variant::shaders).is_some()
        })
    {
        return false;
    }
    matches!(lhs.dtype(), DType::BF16 | DType::F32 | DType::F64)
        && lhs.layout().dims().eq(grad.layout().dims())
        && rhs.layout().dims().eq(grad.layout().dims())
        && [(lhs, rhs), (rhs, lhs)].into_iter().all(|(input, other)| {
            input.gradient_spec().is_none_or(|spec| {
                matches!(
                    (other.dtype(), grad.dtype(), spec.dtype()),
                    (DType::F32, DType::F32, DType::F32)
                        | (DType::F64, DType::F64, DType::F64)
                        | (DType::BF16, DType::BF16, DType::BF16)
                        | (DType::BF16, DType::F32, DType::F32 | DType::BF16)
                )
            })
        })
}

pub(super) fn division_admitted(lhs: &Tensor, rhs: &Tensor, grad: &Tensor) -> bool {
    !clumsy_compute::math::ALGEBRAIC_ON_ACCURATE && lhs.dtype() == rhs.dtype() && admitted(lhs, rhs, grad)
}

pub(super) async fn divide_rhs(
    lhs: &Tensor,
    rhs: &Tensor,
    grad: &Tensor,
    target: &mut TensorMut,
    mode: WriteMode,
) -> Result<()> {
    match (lhs.dtype(), grad.dtype(), target.dtype()) {
        (DType::F32, DType::F32, DType::F32) => division_write::<f32, f32, f32>(lhs, rhs, grad, target, mode).await,
        (DType::F64, DType::F64, DType::F64) => division_write::<f64, f64, f64>(lhs, rhs, grad, target, mode).await,
        (DType::BF16, DType::BF16, DType::BF16) => {
            division_write::<BF16, BF16, BF16>(lhs, rhs, grad, target, mode).await
        }
        (DType::BF16, DType::F32, DType::F32) => division_write::<BF16, f32, f32>(lhs, rhs, grad, target, mode).await,
        (DType::BF16, DType::F32, DType::BF16) => division_write::<BF16, f32, BF16>(lhs, rhs, grad, target, mode).await,
        _ => unreachable!("equal-shape division gradient signature"),
    }
}

async fn division_write<S: TensorElement, G: TensorElement, D: TensorElement + DivBackwardKernel<S, G>>(
    lhs: &Tensor,
    rhs: &Tensor,
    grad: &Tensor,
    target: &mut TensorMut,
    mode: WriteMode,
) -> Result<()> {
    let owner = grad.device().to_owned();
    let len = grad.numel();
    let mut values = [grad.clone(), lhs.clone(), rhs.clone()];
    let (axes, metadata) = crate::execution::family::gradient_axes(&mut values).await?;
    let [grad, lhs, rhs] = values.each_ref();
    let sources: &[&Tensor] = match &metadata {
        Some(table) => &[grad, lhs, rhs, table],
        None => &[grad, lhs, rhs],
    };
    let descriptor = division::Args {
        seed: Global::new(core::ptr::null::<G>()),
        lhs: Global::new(core::ptr::null::<S>()),
        rhs: Global::new(core::ptr::null::<S>()),
        output: Global::new_mut(core::ptr::null_mut::<D>()),
        len: len as u64,
        axes,
        mode: u32::from(mode == WriteMode::Add),
    };
    let entry = D::KERNELS[descriptor.entry() as usize];
    let kernel = Kernel::new(&owner, &clumsy_kernels::BINARY, &entry);
    // SAFETY: admission proves matching logical shapes and the declared storage
    // signature. The sink provides a dense destination disjoint from saved
    // inputs and the seed. Guarded bindings apply independent source origins
    // and retain external metadata. The worker rounds the full contribution to
    // D before Add, or initializes every cell without reading old contents.
    let result = unsafe {
        kernel
            .write_into(
                sources,
                &mut [target],
                &[],
                &MapWork::scalar(len as u64),
                |inputs, outputs, _| {
                    Ok(division::Args {
                        seed: Global::new(inputs[0].dense::<G>()?),
                        lhs: Global::new(inputs[1].dense::<S>()?),
                        rhs: Global::new(inputs[2].dense::<S>()?),
                        output: Global::new_mut(outputs[0].dense::<D>()?),
                        axes: match inputs.get(3) {
                            Some(table) => axes.with_metadata(Global::new(table.dense::<u64>()?)),
                            None => axes,
                        },
                        ..descriptor
                    })
                },
            )
            .await
    };
    #[cfg(feature = "dynamic")]
    if matches!(owner, crate::Device::Dynamic(_)) && result.as_ref().is_err_and(|e| kernel.unavailable(e)) {
        let work = if lhs.dtype() == DType::BF16 {
            DType::F32
        } else {
            lhs.dtype()
        };
        let partial = super::divisor_partial(&lhs.to_dtype(work).await?, &rhs.to_dtype(work).await?).await?;
        let value = super::negate(&grad.to_dtype(work).await?.mul(&partial).await?).await?;
        return publish(target, mode, value).await;
    }
    result
}

/// A filtered shader bundle can provide the composition without the direct
/// writer. Keep the sink's rounding boundary and its single destination grant.
#[cfg(feature = "dynamic")]
async fn publish(target: &mut TensorMut, mode: WriteMode, value: Tensor) -> Result<()> {
    let value = value.to_dtype(target.dtype()).await?;
    match mode {
        WriteMode::Overwrite => target.set(&value).await,
        WriteMode::Add => target.add_assign(&value).await,
    }
}

pub(super) async fn multiply(grad: &Tensor, other: &Tensor, target: &mut TensorMut, mode: WriteMode) -> Result<()> {
    // Native homogeneous overwrites can use the forward planner. Shader writes
    // use the backward packet for both modes, with no external axes binding.
    #[cfg(feature = "dynamic")]
    let native = !matches!(grad.device(), DeviceRef::Dynamic(_));
    #[cfg(not(feature = "dynamic"))]
    let native = true;
    if mode == WriteMode::Overwrite
        && native
        && other.dtype() == grad.dtype()
        && target.dtype() == grad.dtype()
        && !transposed_layout(grad, other)
    {
        return match grad.dtype() {
            DType::BF16 => overwrite::<BF16>(grad, other, target).await,
            DType::F32 => overwrite::<f32>(grad, other, target).await,
            DType::F64 => overwrite::<f64>(grad, other, target).await,
            _ => unreachable!("homogeneous multiplication gradient signature"),
        };
    }
    match (other.dtype(), grad.dtype(), target.dtype()) {
        (DType::F32, DType::F32, DType::F32) => write::<f32, f32, f32>(grad, other, target, mode).await,
        (DType::F64, DType::F64, DType::F64) => write::<f64, f64, f64>(grad, other, target, mode).await,
        (DType::BF16, DType::BF16, DType::BF16) => write::<BF16, BF16, BF16>(grad, other, target, mode).await,
        (DType::BF16, DType::F32, DType::F32) => write::<BF16, f32, f32>(grad, other, target, mode).await,
        (DType::BF16, DType::F32, DType::BF16) => write::<BF16, f32, BF16>(grad, other, target, mode).await,
        _ => unreachable!("equal-shape multiplication gradient signature"),
    }
}

fn transposed_layout(grad: &Tensor, other: &Tensor) -> bool {
    grad.layout().rank() == 2
        && other.layout().rank() == 2
        && grad.layout().stride(0) == 1
        && other.layout().stride(0) == 1
        && transpose::admitted(
            grad.layout().dim(0),
            grad.layout().dim(1),
            grad.layout().stride(1),
            other.layout().stride(1),
        )
        && match grad.device() {
            DeviceRef::Cpu => true,
            #[cfg(feature = "cuda")]
            DeviceRef::Cuda(device) => transpose::parallel_work(
                grad.layout().dim(0),
                grad.layout().dim(1),
                device.gpu().compute_unit_count as usize,
            ),
            #[cfg(feature = "hip")]
            DeviceRef::Hip(device) => transpose::parallel_work(
                grad.layout().dim(0),
                grad.layout().dim(1),
                device.gpu().compute_unit_count as usize,
            ),
            #[cfg(feature = "dynamic")]
            DeviceRef::Dynamic(_) => false,
        }
}

async fn write<
    S: TensorElement,
    G: TensorElement,
    D: TensorElement + MulBackwardKernel<S, G> + TransposeMulKernel<S, G>,
>(
    grad: &Tensor,
    other: &Tensor,
    target: &mut TensorMut,
    mode: WriteMode,
) -> Result<()> {
    if transposed_layout(grad, other) {
        return transposed::<S, G, D>(grad, other, target, mode).await;
    }
    let owner = grad.device().to_owned();
    let prepared = prepare(grad.layout(), other.layout())?;
    // Retain binary's normalized axes, including coalescing adjacent dimensions.
    #[cfg(feature = "dynamic")]
    let packed;
    #[cfg(feature = "dynamic")]
    let (grad, other, prepared) = if matches!(grad.device(), DeviceRef::Dynamic(_)) && !prepared.metadata().is_empty() {
        packed = [crate::data::packed(grad).await?, crate::data::packed(other).await?];
        (&packed[0], &packed[1], prepare(packed[0].layout(), packed[1].layout())?)
    } else {
        (grad, other, prepared)
    };
    let axes;
    let sources: &[&Tensor] = if prepared.metadata().is_empty() {
        &[grad, other]
    } else {
        axes = Tensor::from_slice_on(prepared.metadata(), &[prepared.metadata().len()], &owner).await?;
        &[grad, other, &axes]
    };
    let parameter = u32::from(mode == WriteMode::Add);
    let descriptor = prepared
        .bind::<G, S, D>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut())
        .with_parameter(parameter);
    let entry = D::KERNELS[descriptor.entry() as usize];
    let kernel = Kernel::new(&owner, &clumsy_kernels::BINARY, &entry);
    let work = MapWork::scalar(grad.numel() as u64);
    // SAFETY: admission matches logical shapes and declared dtypes. The sink
    // supplies a dense destination disjoint from saved values and the seed.
    // Guarded bindings apply source origins and retain storage and metadata.
    // Overwrite initializes every element; Add reads only its own initialized
    // destination after the worker rounds the contribution to D.
    let result = unsafe {
        kernel
            .write_into(sources, &mut [target], &[], &work, |inputs, outputs, _| {
                let args = prepared
                    .bind(
                        inputs[0].dense::<G>()?,
                        inputs[1].dense::<S>()?,
                        outputs[0].dense::<D>()?,
                    )
                    .with_parameter(parameter);
                Ok(match inputs.get(2) {
                    Some(table) => args.with_metadata(table.dense::<u8>()?),
                    None => args,
                })
            })
            .await
    };
    #[cfg(feature = "dynamic")]
    if matches!(owner, crate::Device::Dynamic(_)) && result.as_ref().is_err_and(|e| kernel.unavailable(e)) {
        let value = grad.mul(&other.to_dtype(grad.dtype()).await?).await?;
        return publish(target, mode, value).await;
    }
    result
}

async fn transposed<S: TensorElement, G: TensorElement, D: TensorElement + TransposeMulKernel<S, G>>(
    grad: &Tensor,
    other: &Tensor,
    target: &mut TensorMut,
    mode: WriteMode,
) -> Result<()> {
    let owner = grad.device().to_owned();
    let kernel = Kernel::new(&owner, &clumsy_kernels::BINARY, &D::TRANSPOSE);
    // SAFETY: admission matches equal logical shapes and both [1, pitch] source
    // layouts. The sink grants a dense disjoint destination. Guarded inputs apply
    // their independent origins; the tile stores an already rounded D product,
    // then overwrites or adds each valid output cell exactly once.
    unsafe {
        kernel
            .write_into(&[grad, other], &mut [target], &[], &(), |inputs, outputs, _| {
                Ok(transpose::Args {
                    seed: clumsy_compute::memory::Global::new(inputs[0].dense::<G>()?),
                    saved: clumsy_compute::memory::Global::new(inputs[1].dense::<S>()?),
                    output: clumsy_compute::memory::Global::new_mut(outputs[0].dense::<D>()?),
                    rows: grad.layout().dim(0) as u64,
                    cols: grad.layout().dim(1) as u64,
                    seed_pitch: grad.layout().stride(1) as u64,
                    saved_pitch: other.layout().stride(1) as u64,
                    mode: u32::from(mode == WriteMode::Add),
                })
            })
            .await
    }
}

async fn overwrite<T: TensorElement>(grad: &Tensor, other: &Tensor, target: &mut TensorMut) -> Result<()>
where
    Mul: BinaryKernel<T, Output = T>,
{
    let owner = grad.device().to_owned();
    let prepared = prepare(grad.layout(), other.layout())?;
    let axes = Tensor::from_slice_on(prepared.metadata(), &[prepared.metadata().len()], &owner).await?;
    let descriptor = prepared
        .bind::<T, T, T>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut())
        .with_parameter(Mul);
    let entry = descriptor.kernel();
    let kernel = Kernel::new(&owner, &clumsy_kernels::BINARY, &entry);
    let work = MapWork::scalar(grad.numel() as u64);
    // SAFETY: admission matches logical shapes and declared dtypes. The sink
    // supplies a dense destination disjoint from all saved values and the seed.
    // Prepared metadata addresses both source views; guarded bindings apply
    // origins and retain all storage through submission. Ordinary Mul initializes
    // every destination element without reading its previous value.
    unsafe {
        kernel
            .write_into(
                &[grad, other, &axes],
                &mut [target],
                &[],
                &work,
                |inputs, outputs, _| {
                    Ok(prepared
                        .bind(
                            inputs[0].dense::<T>()?,
                            inputs[1].dense::<T>()?,
                            outputs[0].dense::<T>()?,
                        )
                        .with_parameter(Mul)
                        .with_metadata(inputs[2].dense::<u8>()?))
                },
            )
            .await
    }
}
