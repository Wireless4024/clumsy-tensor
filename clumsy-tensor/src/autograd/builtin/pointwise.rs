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
    element::packet::Axes,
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
    let owner = match lhs.device() {
        DeviceRef::Cpu => true,
        #[cfg(feature = "cuda")]
        DeviceRef::Cuda(_) => true,
        #[cfg(feature = "hip")]
        DeviceRef::Hip(_) => true,
        #[cfg(feature = "dynamic")]
        DeviceRef::Dynamic(_) => false,
    };
    owner
        && matches!(lhs.dtype(), DType::BF16 | DType::F32 | DType::F64)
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
    let rank = grad.layout().rank();
    let len = grad.numel();
    let mut words = Vec::new();
    let axes = if [grad, lhs, rhs].iter().all(|x| x.layout().is_contiguous()) {
        Axes::<6>::flat()
    } else {
        words.extend(grad.layout().dims().map(|d| d as u64));
        for input in [grad, lhs, rhs] {
            words.extend((0..rank).map(|axis| input.layout().stride(axis) as u64));
        }
        Axes::<6>::try_prepared::<3>(&words, rank, len)
            .unwrap_or_else(|| Axes::external(Global::new(core::ptr::null()), rank))
    };
    let words = if axes.is_indirect() {
        words.into_boxed_slice()
    } else {
        Box::default()
    };
    let metadata = Tensor::from_slice_on(&words, &[words.len()], &owner).await?;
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
    unsafe {
        kernel
            .write_into(
                &[grad, lhs, rhs, &metadata],
                &mut [target],
                &[],
                &MapWork::scalar(len as u64),
                |inputs, outputs, _| {
                    Ok(division::Args {
                        seed: Global::new(inputs[0].dense::<G>()?),
                        lhs: Global::new(inputs[1].dense::<S>()?),
                        rhs: Global::new(inputs[2].dense::<S>()?),
                        output: Global::new_mut(outputs[0].dense::<D>()?),
                        axes: axes.with_metadata(Global::new(inputs[3].dense::<u64>()?)),
                        ..descriptor
                    })
                },
            )
            .await
    }
}

pub(super) async fn multiply(grad: &Tensor, other: &Tensor, target: &mut TensorMut, mode: WriteMode) -> Result<()> {
    if mode == WriteMode::Overwrite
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
    let axes = Tensor::from_slice_on(prepared.metadata(), &[prepared.metadata().len()], &owner).await?;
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
                            inputs[0].dense::<G>()?,
                            inputs[1].dense::<S>()?,
                            outputs[0].dense::<D>()?,
                        )
                        .with_parameter(parameter)
                        .with_metadata(inputs[2].dense::<u8>()?))
                },
            )
            .await
    }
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
