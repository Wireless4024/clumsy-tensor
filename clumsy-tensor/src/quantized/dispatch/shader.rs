//! FP8 encoders write separate buffers: a writable WGPU binding may not
//! share an allocation with another binding, even at a disjoint offset.
use super::{
    Allocation,
    Data,
    EncodeArgs,
    EncodeKernel,
    Global,
    check_status,
};
use crate::operation::kernel::{
    Input,
    Kernel,
    Output,
    Scratch,
};
use crate::{
    BF16,
    DType,
    Device,
    DeviceRef,
    F16,
    QuantizedFormat,
    Result,
    Tensor,
    TensorElement,
    TensorError,
    TensorMut,
    ValueSpec,
};
use anyhow::ensure;
use clumsy_compute::{
    TypedKernel,
    encoding::{
        Fp8BlockLayout,
        ScaledF8E4M3FN,
        ScaledF8E5M2,
        ScaledFp8,
    },
};
use clumsy_kernels::data::block_codec::{
    E5M2TranscodeArgs,
    Fp8BlockEncodeArgs,
    Fp8BlockEncodeKernel,
    clumsy_fp8_e5m2_to_e4,
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;

type Pending<'a> = LocalBoxFuture<'a, Result<(TensorMut, Option<TensorMut>)>>;

/// Check the actual packet before fitting a scale or allocating an output.
/// The encoder reads header bytes on device, not during admission.
pub(in crate::quantized) fn offered(source: &Tensor, format: QuantizedFormat) -> Result<()> {
    let DeviceRef::Dynamic(device) = source.device() else {
        return Ok(());
    };
    let _read = source.storage().read()?;
    let dims = source.shape();
    let bytes = format.bytes_for_shape(&dims)?;
    let input = crate::execution::family::output_bytes(source.numel(), source.dtype().size_in_bytes())?;
    if bytes > i32::MAX as usize
        || input > i32::MAX as usize
        || (source.layout().is_contiguous() && source.byte_span()?.end > i32::MAX as usize)
    {
        return Err(crate::execution::dynamic::unsupported(
            device,
            "FP8 encoding outside shader index limits",
        ));
    }
    if source.is_empty() {
        return Ok(());
    }
    let header = Tensor::from_slice(&vec![0u8; format.header_bytes()], &[format.header_bytes()])?;
    prepare(source, &header, format).map(drop)
}

pub(in crate::quantized) async fn encode(
    source: &Tensor,
    header: &Tensor,
    format: QuantizedFormat,
    output: &mut Allocation,
) -> Result<()> {
    ensure!(
        source.layout().is_contiguous() && output.num_bytes() == format.bytes_for_shape(&source.shape())?,
        "invalid FP8 encoder extent"
    );
    if source.is_empty() {
        return Ok(());
    }
    let (payload, scales) = prepare(source, header, format)?.await?;
    crate::data::copy_into(&payload, output, format.header_bytes()).await?;
    if let (QuantizedFormat::BlockScaledF8E4M3FN(layout), Some(scales)) = (format, scales) {
        crate::data::copy_into(&scales, output, layout.scale_offset()? / 4).await?;
    }
    Ok(())
}

fn prepare<'a>(source: &'a Tensor, header: &'a Tensor, format: QuantizedFormat) -> Result<Pending<'a>> {
    ensure!(header.numel() == format.header_bytes(), "invalid FP8 encoder header");
    macro_rules! select {
        ($ty:ty) => {
            match format {
                QuantizedFormat::ScaledF8E4M3FN => scaled::<$ty, ScaledF8E4M3FN>(source, header),
                QuantizedFormat::ScaledF8E5M2 => scaled::<$ty, ScaledF8E5M2>(source, header),
                QuantizedFormat::BlockScaledF8E4M3FN(layout) => grid::<$ty>(source, header, layout),
                _ => Err(TensorError::UnsupportedBackend {
                    operation: "non-FP8 shader encoding",
                }
                .into()),
            }
        };
    }
    match source.dtype() {
        DType::F32 => select!(f32),
        DType::BF16 => select!(BF16),
        DType::F16 => select!(F16),
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "quantize",
            dtype,
        }
        .into()),
    }
}

fn scaled<'a, X: TensorElement + EncodeKernel<B, Data>, B: ScaledFp8>(
    source: &'a Tensor,
    header: &'a Tensor,
) -> Result<Pending<'a>> {
    let blocks = source.numel() as u64;
    // SAFETY: each scaled FP8 block is one byte per source value. The
    // contiguous source and prepared header are checked by the strategy.
    unsafe {
        launch(X::ENCODE, [source, header], None, move |inputs, outputs, _| {
            Ok(EncodeArgs {
                source: Global::new(inputs[0].after_packing::<X>(true)?),
                parameters: Global::new(inputs[1].dense::<u8>()?.cast()),
                output: Global::new_mut(outputs[0].dense::<u8>()?.cast()),
                status: Global::new_mut(outputs[1].dense::<u32>()?),
                blocks,
            })
        })
    }
}

fn grid<'a, X: TensorElement + Fp8BlockEncodeKernel>(
    source: &'a Tensor,
    header: &'a Tensor,
    layout: Fp8BlockLayout,
) -> Result<Pending<'a>> {
    let groups = layout.scale_count()?;
    // SAFETY: the header is generated from this layout. Each cell owns
    // one scale and the in-bounds subset of its row or rectangle.
    unsafe {
        launch(
            X::FP8_BLOCK_ENCODE,
            [source, header],
            Some(groups),
            move |inputs, outputs, _| {
                Ok(Fp8BlockEncodeArgs {
                    source: Global::new(inputs[0].after_packing::<X>(true)?),
                    parameters: Global::new(inputs[1].dense::<u8>()?.cast()),
                    output: Global::new_mut(outputs[0].dense::<u8>()?.cast()),
                    status: Global::new_mut(outputs[1].dense::<u32>()?),
                    scales: Global::new_mut(outputs[2].dense::<f32>()?),
                    groups: groups as u64,
                })
            },
        )
    }
}

pub(in crate::quantized) async fn transcode(
    source: &Tensor,
    axes: &Tensor,
    header: &Tensor,
    output: &mut Allocation,
) -> Result<()> {
    if source.is_empty() {
        return Ok(());
    }
    // SAFETY: the peak and conversion entries use the same validated
    // E5M2 view and axes. The fitted header supplies the E4 decode scale.
    let conversion = unsafe {
        launch(
            clumsy_fp8_e5m2_to_e4::TYPED,
            [source, axes, header],
            None,
            |inputs, outputs, _| {
                Ok(E5M2TranscodeArgs {
                    source: super::super::fp8::e5m2_source(inputs)?,
                    parameters: Global::new(inputs[2].dense::<u8>()?.cast()),
                    output: Global::new_mut(outputs[0].dense::<u8>()?.cast()),
                    status: Global::new_mut(outputs[1].dense::<u32>()?),
                })
            },
        )?
    };
    let (payload, _) = conversion.await?;
    crate::data::copy_into(&payload, output, QuantizedFormat::ScaledF8E4M3FN.header_bytes()).await
}

/// # Safety
/// `entry` and `bind` describe an encoder reading the given inputs and
/// writing at most one code per input value, one status word and (for a
/// grid) exactly `groups` scales. On success all codes and scales are valid.
unsafe fn launch<'a, A: 'static, const N: usize>(
    entry: TypedKernel<A>,
    inputs: [&'a Tensor; N],
    groups: Option<usize>,
    bind: impl Fn(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A> + 'a,
) -> Result<Pending<'a>> {
    let DeviceRef::Dynamic(device) = inputs[0].device() else {
        return Err(TensorError::BackendMismatch.into());
    };
    let owner = Device::Dynamic(device.clone());
    let len = inputs[0].numel();
    let mut specs = vec![
        ValueSpec::dense::<u8>(&[len], owner.clone())?,
        ValueSpec::dense::<u32>(&[1], owner.clone())?,
    ];
    if let Some(n) = groups {
        specs.push(ValueSpec::dense::<f32>(&[n], owner.clone())?);
    }
    let _read = inputs[0].storage().read_encoded()?;
    Kernel::new(&owner, &clumsy_kernels::DATA, &entry).offered_fresh(device, &inputs, &specs, &bind)?;
    Ok(async move {
        // Invalid input can leave codes unwritten, and the status is an
        // atomic OR. Use initialized outputs even on a failed invocation.
        let mut payload = TensorMut::full(0u8, &[len], &owner).await?;
        let mut status = TensorMut::full(0u32, &[1], &owner).await?;
        let mut scales = match groups {
            Some(n) => Some(TensorMut::full(0f32, &[n], &owner).await?),
            None => None,
        };
        let mut outputs = vec![&mut payload, &mut status];
        outputs.extend(scales.iter_mut());
        // SAFETY: the caller fixes the packet and extents, and all writable
        // bindings are independent initialized roots on this device.
        unsafe {
            Kernel::new(&owner, &clumsy_kernels::DATA, &entry)
                .write_into(&inputs, &mut outputs, &[], &(), bind)
                .await?;
        }
        let host = status.to_device(&Device::Cpu).await?;
        check_status(host.as_slice::<u32>()?[0])?;
        Ok((payload, scales))
    }
    .boxed_local())
}
