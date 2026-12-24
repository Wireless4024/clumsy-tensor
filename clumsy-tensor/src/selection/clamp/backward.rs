//! Bind one prepared four-source layout to sequential clamp gradient slots.
use crate::operation::{
    Contribution,
    GradientSink,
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
    raw_tensor::MapWork,
};
use clumsy_kernels::ternary::clamp::backward::{
    Args,
    transpose::{
        self,
        TransposeClampKernel,
    },
};

pub(super) fn admitted(inputs: &[Tensor; 3], grad: &Tensor) -> bool {
    !crate::autograd::recording()
        && !crate::capture::is_recording_session()
        && inputs.iter().all(|input| {
            input.device().same_device(&grad.device())
                && input.layout().dims().eq(grad.layout().dims())
                && input.dtype() == inputs[0].dtype()
                && input.gradient_spec().is_none_or(|spec| {
                    matches!(
                        (input.dtype(), grad.dtype(), spec.dtype()),
                        (DType::F32, DType::F32, DType::F32)
                            | (DType::F64, DType::F64, DType::F64)
                            | (DType::BF16, DType::BF16, DType::BF16)
                            | (DType::BF16, DType::F32, DType::F32 | DType::BF16)
                    )
                })
        })
}

pub(super) async fn run(inputs: &[Tensor; 3], grad: &Tensor, sink: &mut GradientSink<'_>) -> Result<()> {
    let mut values = [grad.clone(), inputs[0].clone(), inputs[1].clone(), inputs[2].clone()];
    let (axes, metadata) = crate::execution::family::gradient_axes(&mut values).await?;
    let [seed, x, lo, hi] = values.each_ref();
    let sources: &[&Tensor] = match &metadata {
        Some(table) => &[seed, x, lo, hi, table],
        None => &[seed, x, lo, hi],
    };
    for (parent, needed) in sink.needed::<3>()?.into_iter().enumerate() {
        if !needed {
            sink.contribute(parent, Contribution::Unrequested).await?;
            continue;
        }
        sink.write(parent, async |target, mode| {
            match (inputs[0].dtype(), grad.dtype(), target.dtype()) {
                (DType::F32, DType::F32, DType::F32) => {
                    write::<f32, f32, f32>(sources, axes, parent, target, mode).await
                }
                (DType::F64, DType::F64, DType::F64) => {
                    write::<f64, f64, f64>(sources, axes, parent, target, mode).await
                }
                (DType::BF16, DType::BF16, DType::BF16) => {
                    write::<BF16, BF16, BF16>(sources, axes, parent, target, mode).await
                }
                (DType::BF16, DType::F32, DType::F32) => {
                    write::<BF16, f32, f32>(sources, axes, parent, target, mode).await
                }
                (DType::BF16, DType::F32, DType::BF16) => {
                    write::<BF16, f32, BF16>(sources, axes, parent, target, mode).await
                }
                _ => unreachable!("admitted clamp gradient signature"),
            }
        })
        .await?;
    }
    Ok(())
}

fn transposed_layout(sources: &[&Tensor]) -> bool {
    let seed = sources[0];
    seed.layout().rank() == 2
        && sources[..4]
            .iter()
            .all(|source| source.layout().rank() == 2 && source.layout().stride(0) == 1)
        && transpose::admitted(
            seed.layout().dim(0),
            seed.layout().dim(1),
            core::array::from_fn(|i| sources[i].layout().stride(1)),
        )
        && match seed.device() {
            DeviceRef::Cpu => true,
            #[cfg(feature = "cuda")]
            DeviceRef::Cuda(device) => transpose::parallel_work(
                seed.layout().dim(0),
                seed.layout().dim(1),
                device.gpu().compute_unit_count as usize,
            ),
            #[cfg(feature = "hip")]
            DeviceRef::Hip(device) => transpose::parallel_work(
                seed.layout().dim(0),
                seed.layout().dim(1),
                device.gpu().compute_unit_count as usize,
            ),
            #[cfg(feature = "dynamic")]
            DeviceRef::Dynamic(_) => false,
        }
}

async fn write<S: TensorElement, G: TensorElement, D: TensorElement + TransposeClampKernel<S, G>>(
    sources: &[&Tensor],
    axes: Axes<7>,
    parent: usize,
    target: &mut TensorMut,
    mode: WriteMode,
) -> Result<()> {
    let owner = sources[0].device().to_owned();
    if transposed_layout(sources) {
        let kernel = Kernel::new(&owner, &clumsy_kernels::TERNARY, &D::TRANSPOSE);
        // SAFETY: admission proves equal rank-two shapes and independent [1,pitch]
        // layouts. Input guards apply each origin, and the sink owns a dense
        // disjoint destination. The worker publishes one rounded D contribution
        // per cell, including rejected branches, under the requested write mode.
        return unsafe {
            kernel
                .write_into(&sources[..4], &mut [target], &[], &(), |inputs, outputs, _| {
                    Ok(transpose::Args {
                        seed: Global::new(inputs[0].dense::<G>()?),
                        input: Global::new(inputs[1].dense::<S>()?),
                        min: Global::new(inputs[2].dense::<S>()?),
                        max: Global::new(inputs[3].dense::<S>()?),
                        output: Global::new_mut(outputs[0].dense::<D>()?),
                        rows: sources[0].layout().dim(0) as u64,
                        cols: sources[0].layout().dim(1) as u64,
                        pitches: core::array::from_fn(|i| sources[i].layout().stride(1) as u64),
                        mode: u32::from(mode == WriteMode::Add),
                        parent: parent as u32,
                    })
                })
                .await
        };
    }
    let descriptor = Args {
        seed: Global::new(core::ptr::null::<G>()),
        input: Global::new(core::ptr::null::<S>()),
        min: Global::new(core::ptr::null::<S>()),
        max: Global::new(core::ptr::null::<S>()),
        output: Global::new_mut(core::ptr::null_mut::<D>()),
        len: sources[0].numel() as u64,
        axes,
        mode: u32::from(mode == WriteMode::Add),
        parent: parent as u32,
    };
    let entry = D::KERNELS[descriptor.entry()];
    let kernel = Kernel::new(&owner, &clumsy_kernels::TERNARY, &entry);
    // SAFETY: admission proves equal logical shapes and the declared signature.
    // Prepared axes prove every source span, or external metadata retains wide
    // offsets. Guarded inputs apply independent origins and retain metadata.
    // The sink owns dense disjoint initialized storage. The worker stores one
    // destination-typed contribution per cell, even for rejected predicates.
    unsafe {
        kernel
            .write_into(
                sources,
                &mut [target],
                &[],
                &MapWork::scalar(descriptor.len),
                |inputs, outputs, _| {
                    Ok(Args {
                        seed: Global::new(inputs[0].dense::<G>()?),
                        input: Global::new(inputs[1].dense::<S>()?),
                        min: Global::new(inputs[2].dense::<S>()?),
                        max: Global::new(inputs[3].dense::<S>()?),
                        output: Global::new_mut(outputs[0].dense::<D>()?),
                        axes: match inputs.get(4) {
                            Some(table) => axes.with_metadata(Global::new(table.dense::<u64>()?)),
                            None => axes,
                        },
                        ..descriptor
                    })
                },
            )
            .await
    }
}
