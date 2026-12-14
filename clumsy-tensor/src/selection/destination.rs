//! First-order selected values written through a gradient destination.
use crate::operation::{
    WriteMode,
    kernel::Kernel,
};
use crate::{
    DType,
    DeviceRef,
    Result,
    Tensor,
    TensorElement,
    TensorMut,
};
use clumsy_compute::element::packet::Axes;
use clumsy_kernels::ternary::{
    WhereArgs,
    WhereKernel,
};

pub(crate) fn admitted(grad: &Tensor, inputs: &[&Tensor]) -> bool {
    let owner = match grad.device() {
        DeviceRef::Cpu => true,
        #[cfg(feature = "cuda")]
        DeviceRef::Cuda(_) => true,
        #[cfg(feature = "hip")]
        DeviceRef::Hip(_) => true,
        #[cfg(feature = "dynamic")]
        DeviceRef::Dynamic(_) => false,
    };
    owner
        && !crate::autograd::recording()
        && !crate::capture::is_recording_session()
        && matches!(grad.dtype(), DType::F32 | DType::F64)
        && inputs
            .iter()
            .all(|input| input.device().same_device(&grad.device()) && input.layout().dims().eq(grad.layout().dims()))
}

pub(crate) async fn write(
    mask: &Tensor,
    on_true: &Tensor,
    on_false: &Tensor,
    target: &mut TensorMut,
    mode: WriteMode,
) -> Result<()> {
    if mode == WriteMode::Add {
        let value = mask.where_cond(on_true, on_false).await?;
        return target.add_assign(&value).await;
    }
    macro_rules! value {
        ($mask:ty) => {
            match on_true.dtype() {
                DType::F32 => overwrite::<$mask, f32>(mask, on_true, on_false, target).await,
                DType::F64 => overwrite::<$mask, f64>(mask, on_true, on_false, target).await,
                _ => unreachable!("selected gradient working dtype"),
            }
        };
    }
    match mask.dtype() {
        DType::U8 => value!(u8),
        DType::U16 => value!(u16),
        DType::U32 => value!(u32),
        DType::I64 => value!(i64),
        _ => unreachable!("validated selection mask dtype"),
    }
}

async fn overwrite<I: TensorElement + WhereKernel<T>, T: TensorElement>(
    mask: &Tensor,
    on_true: &Tensor,
    on_false: &Tensor,
    target: &mut TensorMut,
) -> Result<()> {
    let inputs = [mask, on_true, on_false];
    let owner = on_true.device().to_owned();
    let (layout, axes) = super::broadcast(&inputs)?;
    let inline = Axes::<6>::try_prepared::<3>(&axes, layout.rank(), layout.numel());
    let axes = if inline.is_some() {
        Box::default()
    } else {
        axes.into_boxed_slice()
    };
    let metadata = Tensor::from_slice_on(&axes, &[axes.len()], &owner).await?;
    let kernel = Kernel::new(&owner, &clumsy_kernels::TERNARY, &I::KERNEL);
    // SAFETY: the caller admits equal branch/seed shapes and a matching
    // destination dtype. Broadcast preparation projects the mask, selected seed
    // and scalar zero over that destination. The sink owns dense disjoint
    // writable storage. Guarded bindings apply independent origins and retain
    // metadata. The existing Where entry writes every cell without reading old
    // destination contents and keeps its normal packet/scalar policy.
    unsafe {
        kernel
            .write_into(
                &[mask, on_true, on_false, &metadata],
                &mut [target],
                &[],
                &(),
                |inputs, outputs, _| {
                    let args = WhereArgs::new(
                        inputs[0].dense::<I>()?,
                        inputs[1].dense::<T>()?,
                        inputs[2].dense::<T>()?,
                        outputs[0].dense::<T>()?,
                        layout.numel(),
                    );
                    Ok(match inline {
                        Some(inline) => args.with_inline(inline),
                        None => args.with_strides(
                            inputs[3].dense::<u64>()?,
                            if axes.is_empty() { 0 } else { layout.rank() },
                        ),
                    })
                },
            )
            .await
    }
}
