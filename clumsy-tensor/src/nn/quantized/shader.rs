//! WGPU's packed GGML product. Projection preparation and direct matmul
//! must agree before a frozen weight can give up logical BF16 reconstruction.
use super::{
    Allocation,
    PackedProduct,
    PreparedMatmul,
    QuantizedMatmulArgs,
};
use crate::execution::{
    dynamic::planned_kernel,
    family::{
        Family,
        launch_dynamic,
    },
};
use crate::operation::kernel::{
    Input,
    Output,
    Scratch,
    binding_limit,
};
use crate::{
    BF16,
    DType,
    DynamicDevice,
    Result,
    Tensor,
    TensorElement,
};
use clumsy_compute::{
    Passes,
    TypedKernel,
    memory::Global,
    ops::NumericalPolicy,
};
use clumsy_kernels::{
    BackendKey,
    GGML,
    backend::UnsupportedOperation,
    catalogue,
    ggml::ProductArgs,
};
use core::ptr::{
    null,
    null_mut,
};

pub(super) fn prepare(
    device: &DynamicDevice,
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
) -> Result<Option<PackedProduct>> {
    let format = rhs.quantization().expect("encoded RHS");
    if !matches!(NumericalPolicy::default(), NumericalPolicy::Fast)
        || rhs.dtype() != DType::F32
        || !format.is_ggml()
        || crate::capture::is_recording_session()
        || (crate::autograd::recording() && (lhs.requires_grad() || rhs.requires_grad()))
        || device.erased().backend() != BackendKey::WGPU
        || !catalogue::with_variant(&GGML, BackendKey::WGPU, |_, variant| {
            variant.and_then(|v| v.shaders()).is_some()
        })
    {
        return Ok(None);
    }
    // Shader pointers and the logical indices used to find encoded blocks
    // must both fit, even when many values share one byte of storage.
    let weight_bytes = rhs.storage().try_num_bytes()?;
    if lhs.storage().try_num_bytes()? > i32::MAX as usize
        || weight_bytes > i32::MAX as usize
        || format.values_for_bytes(weight_bytes)? > u32::MAX as usize
        || lhs
            .layout()
            .strides()
            .chain(rhs.layout().strides())
            .any(|s| s > u32::MAX as usize)
        || prepared.metadata().iter().any(|&v| v > u64::from(u32::MAX))
    {
        return Ok(None);
    }
    let result = match lhs.dtype() {
        DType::BF16 => plan::<BF16>(device, lhs, rhs, prepared),
        DType::F32 => plan::<f32>(device, lhs, rhs, prepared),
        _ => return Ok(None),
    };
    match result {
        Err(error) if error.is::<UnsupportedOperation>() => Ok(None),
        other => other,
    }
}

fn plan<T: TensorElement>(
    device: &DynamicDevice,
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
) -> Result<Option<PackedProduct>> {
    // Provider queries take byte offsets relative to each resource. In
    // particular the weight starts at byte zero, not its logical view origin.
    let left = null::<T>().wrapping_add(lhs.start_offset());
    let args = QuantizedMatmulArgs::new(prepared.bind(left, null(), null_mut()), null(), rhs.start_offset())
        .with_metadata(null());
    let axes = prepared.metadata();
    let format = rhs.quantization().expect("encoded RHS");
    let (table, out) = if axes.is_empty() { (0, 2) } else { (2, 3) };
    // The optional axis table, output and pack are fresh. Both passes bind
    // all resources, including the destination the pack does not yet use.
    let fresh = 2 + usize::from(!axes.is_empty());
    let Some(limit) = binding_limit(&[lhs, rhs], fresh)? else {
        return Ok(None);
    };
    let limit = limit.min(i32::MAX as usize);
    if size_of_val(axes) > limit || prepared.output_layout().numel() > limit / size_of::<T>() {
        return Ok(None);
    }
    let Some(product) = PackedProduct::prepare_shader(format, rhs.dtype(), &args, axes, limit)? else {
        return Ok(None);
    };
    // Only the provider knows which archive it will load and how much
    // workgroup storage the device granted for the selected records.
    for (stage, (entry, packet)) in product.stages(&args, null_mut()).enumerate() {
        if stage == 0 {
            planned_kernel::<u8, _>(
                device,
                &GGML,
                entry,
                packet,
                &[0, 1, 0, table, out + 1],
                product.scratch_bytes,
            )?;
        } else {
            planned_kernel::<T, _>(
                device,
                &GGML,
                entry,
                packet,
                &[0, 1, out, table, out + 1],
                prepared.output_layout().numel(),
            )?;
        }
    }
    Ok(Some(product))
}

fn bind<T: TensorElement>(
    product: &PackedProduct,
    prepared: &PreparedMatmul,
    rhs: &Tensor,
    i: &[Input<'_>],
    o: &[Output<'_>],
    scratch: &[Scratch],
) -> Result<Passes<(TypedKernel<ProductArgs>, ProductArgs)>> {
    let left = i[0].dense::<T>()?;
    let base = left.wrapping_sub(i[0].logical_offset());
    let axes = match i.get(2) {
        Some(table) => table.dense()?,
        None => base.cast(),
    };
    let args = QuantizedMatmulArgs::new(
        prepared.bind(left, null(), o[0].dense()?),
        i[1].encoded_storage(rhs.quantization().expect("encoded RHS"))?,
        rhs.start_offset(),
    )
    .with_metadata(axes);
    let mut stages = product.stages(&args, scratch[0].pointer()?);
    let (entry, mut pack) = stages.next().unwrap();
    // The pack shader's unused output binding is read-only. Bind
    // initialized input, never the fresh destination, in that slot.
    pack.output = Global::new_mut(base.cast_mut().cast());
    let multiply = stages.next().expect("whole-K product");
    Ok(Passes::new((entry, pack), Some(multiply)))
}

pub(in crate::nn) async fn matmul(
    device: &DynamicDevice,
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
) -> Result<Option<Allocation>> {
    let Some(product) = prepare(device, lhs, rhs, prepared)? else {
        return Ok(None);
    };
    lhs.device().cooperate().await;
    let table;
    let inputs: &[&Tensor] = if prepared.metadata().is_empty() {
        &[lhs, rhs]
    } else {
        let axes = prepared.metadata();
        table = Tensor::from_slice_on(axes, &[axes.len()], &lhs.device().to_owned()).await?;
        &[lhs, rhs, &table]
    };
    // SAFETY: the prepared layout checks whole weight blocks and dense K.
    // Pack initializes the padded activation in disjoint scratch, then the
    // whole-K product writes every output from that scratch on the same queue.
    let ([output], _) = unsafe {
        launch_dynamic(
            Family::Ggml,
            device,
            inputs,
            [(lhs.dtype(), prepared.output_layout())],
            (DType::U8, &[product.scratch_bytes]),
            |i, o, scratch| match lhs.dtype() {
                DType::BF16 => bind::<BF16>(&product, prepared, rhs, i, o, scratch),
                DType::F32 => bind::<f32>(&product, prepared, rhs, i, o, scratch),
                _ => unreachable!(),
            },
        )
        .await?
    };
    Ok(Some(output))
}
