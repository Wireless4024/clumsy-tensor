//! Fixed-header scaled FP8 preparation and bit-preserving dense FP8 import.
use super::{
    QuantizationStrategy,
    QuantizeBuffers,
    QuantizePlan,
};
use crate::storage::Allocation;
use crate::{
    DType,
    DynLayout,
    QuantizedFormat,
    Result,
    Storage,
    Tensor,
};
use anyhow::ensure;
use clumsy_compute::encoding::{
    E5M2Source,
    FP8_GRID_HEADER_BYTES,
    FP8_TRANSCODE_CHUNK,
    Fp8Header,
    ScaledF8E4M3FN,
    ScaledF8E5M2,
    ScaledFp8,
};
use clumsy_kernels::DATA;

mod block;
pub use block::{
    fp8_block_parts,
    quantize_fp8_blockwise,
    quantize_fp8_groupwise,
    quantize_fp8_rowwise,
    with_fp8_block_scales,
};
#[cfg(test)]
mod tests;

/// Initialize the final allocation before encoding or importing any codes.
/// Only a shader needs a second, read-only binding for the same header.
pub(super) async fn write_header(
    output: &mut Allocation,
    format: QuantizedFormat,
    bytes: &[u8],
) -> Result<Option<Tensor>> {
    use clumsy_compute::memory::Global;
    use clumsy_kernels::data::block_codec::init::{
        Fp8InitArgs,
        clumsy_fp8_init,
    };

    let (header, grid_tail, padding) = match (format, bytes.as_chunks::<16>()) {
        (QuantizedFormat::BlockScaledF8E4M3FN(layout), ([head, tail], [])) => (
            *head,
            *tail,
            (FP8_GRID_HEADER_BYTES + layout.values()?)..layout.scale_offset()?,
        ),
        (QuantizedFormat::ScaledF8E4M3FN | QuantizedFormat::ScaledF8E5M2, ([head], [])) => (*head, [0; 16], 0..0),
        _ => anyhow::bail!("invalid FP8 header"),
    };
    ensure!(
        output.num_bytes() >= bytes.len().max(padding.end),
        "invalid FP8 header extent"
    );
    let args = |dst| Fp8InitArgs {
        output: Global::new_mut(dst),
        header,
        grid_tail,
        grid_payload_end: padding.start as u64,
    };
    #[cfg(any(feature = "cuda", feature = "hip"))]
    macro_rules! native {
        ($allocation:ident) => {{
            let device = $allocation.device.clone();
            device.context().bind_to_thread()?;
            let (ptr, _guard) = $allocation.write();
            // SAFETY: the checked aligned header and gap are exclusive until
            // enqueue, ordered before payload writes on this same stream.
            unsafe { device.launch(&DATA, &clumsy_fp8_init::TYPED, &args(ptr as *mut u8), &())? };
            device.context().check_err()?;
        }};
    }
    match output {
        // SAFETY: exclusive aligned allocation; the extent check covers both writes.
        Allocation::Cpu(a) => unsafe { clumsy_fp8_init::TYPED.dispatch(args(a.as_mut_ptr())) },
        #[cfg(feature = "cuda")]
        Allocation::Cuda(a) => native!(a),
        #[cfg(feature = "hip")]
        Allocation::Hip(a) => native!(a),
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(allocation) => {
            if !padding.is_empty() {
                let mut pad = allocation.region(padding.clone(), crate::StorageFormat::Encoded(format))?;
                // SAFETY: the gap ends at the aligned scale table, outside both payloads.
                unsafe { pad.write(&[0u8; 15][..padding.len()]).await? };
            }
            let header = Tensor::from_slice_on(bytes, &[bytes.len()], &output.device().to_owned()).await?;
            crate::data::copy_into(&header, output, 0).await?;
            return Ok(Some(header));
        }
    }
    Ok(None)
}

pub(super) fn e5m2_source(input: &[crate::operation::kernel::Input<'_>]) -> Result<E5M2Source> {
    use clumsy_compute::memory::Global;
    let layout = input[0].layout();
    Ok(E5M2Source {
        payload: Global::new(input[0].encoded::<ScaledF8E5M2>()?.cast()),
        scale: Global::new(input[0].encoded_parameters::<ScaledF8E5M2>()?.cast()),
        axes: Global::new(input[1].dense::<u64>()?),
        len: layout.numel() as u64,
        origin: input[0].logical_offset() as u64,
        rank: if layout.is_contiguous() {
            0
        } else {
            layout.rank() as u64
        },
    })
}

async fn absmax_header(peak: &Tensor, maximum: f32) -> Result<Tensor> {
    use crate::operation::kernel::Kernel;
    use clumsy_compute::memory::Global;
    use clumsy_kernels::data::block_codec::{
        Fp8HeaderArgs,
        clumsy_fp8_header,
    };
    let owner = peak.device().to_owned();
    // SAFETY: the header entry reads one F32 (callers pass a global maximum or a one-element F32 tensor;
    // `dense::<f32>` checks the dtype) and writes all four u32 words of the fresh 16-byte output; `maximum` is the
    // block's finite FP8 limit.
    let [header] = unsafe {
        Kernel::new(&owner, &DATA, &clumsy_fp8_header::TYPED)
            .allocate(
                &[peak],
                [crate::ValueSpec::dense::<u8>(&[size_of::<Fp8Header>()], owner.clone())?],
                &[],
                &(),
                |input, output, _| {
                    Ok(Fp8HeaderArgs {
                        peak: Global::new(input[0].dense::<f32>()?),
                        output: Global::new_mut(output[0].dense::<u8>()?),
                        maximum,
                    })
                },
            )
            .await?
    };
    Ok(header)
}

/// Select FP8 scaling. AbsMax and Value are tensorwide policies; DynamicGroups
/// fits independent activation row groups of 128 for block-scaled E4M3FN weights.
/// DynamicRows fits each complete activation row for tensor-scaled E4M3FN weights.
#[derive(Clone, Copy, Debug, Default)]
pub enum Fp8Scale {
    #[default]
    AbsMax,
    Value(f32),
    /// Per-row groups of 128, paired only with block-scaled E4M3FN weights.
    DynamicGroups,
    /// One scale per full activation row, paired only with tensor-scaled E4M3FN weights.
    DynamicRows,
}
impl<B: ScaledFp8> QuantizationStrategy<B> for Fp8Scale {
    type Prepared = ();
    fn plan(&self, source: &Tensor) -> Result<QuantizePlan> {
        ensure!(
            !matches!(self, Self::DynamicGroups | Self::DynamicRows),
            "dynamic FP8 activation scaling requires shape-aware E4M3FN encoding"
        );
        QuantizePlan::new::<B>(source, 0)
    }
    async fn prepare(&self, source: &Tensor, buffers: &mut QuantizeBuffers<B>) -> Result<()> {
        let scale = match *self {
            Self::DynamicGroups | Self::DynamicRows => {
                anyhow::bail!("dynamic FP8 activation scaling requires shape-aware E4M3FN encoding")
            }
            Self::Value(scale) => scale,
            Self::AbsMax if source.numel() == 0 => 1.,
            Self::AbsMax => {
                let peak = source.to_dtype(DType::F32).await?.abs().await?.max(.., false).await?;
                let header = absmax_header(&peak, B::MAX).await?;
                return buffers.write_prepared_header(&header).await;
            }
        };
        let mut header = [0u8; size_of::<Fp8Header>()];
        header[..4].copy_from_slice(&scale.to_le_bytes());
        buffers.write_header_bytes(&header).await
    }
    async fn encode(&self, source: &Tensor, _: &(), buffers: &mut QuantizeBuffers<B>) -> Result<()> {
        buffers.encode_direct(source).await
    }
}

/// Canonical attention input. E4 views retain their storage and scale; dense
/// values use the normal quantizer. E5 views are converted from F32 logical
/// values directly into E4 storage, without a dense reconstruction allocation.
pub(crate) async fn fp8_to_e4(value: &Tensor) -> Result<Tensor> {
    match value.quantization() {
        None => return crate::quantized::quantize_with::<ScaledF8E4M3FN>(value, Fp8Scale::AbsMax).await,
        Some(QuantizedFormat::ScaledF8E4M3FN) => return Ok(value.clone()),
        Some(QuantizedFormat::ScaledF8E5M2) => {}
        _ => anyhow::bail!("FP8 conversion requires dense or tensor-scaled FP8 storage"),
    }
    crate::capture::reject("FP8 conversion inside capture")?;
    let result = crate::no_grad(async {
        use crate::operation::kernel::Kernel;
        use clumsy_compute::memory::Global;
        use clumsy_kernels::data::block_codec::{
            E5M2PeakArgs,
            clumsy_fp8_e5m2_peak,
        };
        let source = value.detach();
        let owner = source.device().to_owned();
        let dims: Vec<_> = source.layout().dims().collect();
        let metadata = if source.layout().is_contiguous() {
            Vec::new()
        } else {
            source
                .layout()
                .dims()
                .chain(source.layout().strides())
                .map(|v| v as u64)
                .collect::<Vec<_>>()
        };
        let format = QuantizedFormat::ScaledF8E4M3FN;
        let bytes = format.bytes_for_shape(&dims)?;
        #[cfg(feature = "dynamic")]
        if let crate::Device::Dynamic(device) = &owner {
            let read = source.storage().read_encoded()?;
            if bytes > i32::MAX as usize
                || read.num_bytes() > i32::MAX as usize
                || metadata.iter().any(|&word| word > u32::MAX as u64)
            {
                return Err(crate::execution::dynamic::unsupported(
                    device,
                    "FP8 transcode outside shader index limits",
                ));
            }
        }
        let axes = Tensor::from_slice_on(&metadata, &[metadata.len()], &owner).await?;
        let chunks = source.numel().div_ceil(FP8_TRANSCODE_CHUNK);
        let peak = if chunks == 0 {
            Tensor::from_slice_on(&[0f32], &[1], &owner).await?
        } else {
            // SAFETY: `source` is ScaledF8E5M2 (matched above) and its view lies in storage; `encoded` checks
            // extent and alignment, `axes` holds rank dims then strides (empty when contiguous), and the kernel
            // writes the one F32 per FP8_TRANSCODE_CHUNK chunk that `partials` holds.
            let [partials] = unsafe {
                Kernel::new(&owner, &DATA, &clumsy_fp8_e5m2_peak::TYPED)
                    .allocate(
                        &[&source, &axes],
                        [crate::ValueSpec::dense::<f32>(&[chunks], owner.clone())?],
                        &[],
                        &(),
                        |input, output, _| {
                            Ok(E5M2PeakArgs {
                                source: e5m2_source(input)?,
                                output: Global::new_mut(output[0].dense::<f32>()?),
                            })
                        },
                    )
                    .await?
            };
            partials.max(.., false).await?
        };
        let header = absmax_header(&peak, ScaledF8E4M3FN::MAX).await?;
        let mut output = Allocation::new_format(bytes, crate::StorageFormat::Encoded(format), source.device()).await?;
        crate::data::copy_into(&header, &mut output, 0).await?;
        match source.device() {
            #[cfg(feature = "dynamic")]
            crate::DeviceRef::Dynamic(_) => {
                super::dispatch::shader::transcode(&source, &axes, &header, &mut output).await?;
            }
            _ => super::dispatch::transcode_e5m2(&source, &axes, &mut output)?,
        }
        // SAFETY: `output` is exactly 16 + numel bytes: the copied header carries `from_abs_max`'s positive finite
        // scale, and `transcode_e5m2` (capture rejected, so status is checked) wrote every payload byte on the
        // owner's stream.
        Tensor::from_storage(
            unsafe { Storage::encoded(format, output) },
            DynLayout::contiguous(&dims)?,
            0,
        )?
        .with_dequant_dtype(value.dtype())
    })
    .await?;
    let result = if crate::autograd::recording() && value.requires_grad() {
        super::straight_through(value, result, "quantize_scaled_fp8")?
    } else {
        result
    };
    Ok(result)
}

/// Copy plain dense FP8 bits into one encoded allocation with a fixed,
/// 16-byte-aligned F32 scale header. No conversion or payload readback; offsets
/// and strides use the existing copy path. Scale 1 preserves plain FP8 values.
/// The result defaults to F32 reconstruction; with_dequant_dtype selects F16
/// or BF16. Checkpoint adapters must supply a decode multiplier, not its inverse.
pub async fn with_fp8_scale(input: &Tensor, scale: f32) -> Result<Tensor> {
    input.storage().require_dense("with_fp8_scale")?;
    ensure!(!input.requires_grad(), "detach before importing scaled FP8");
    let format = match input.dtype() {
        DType::F8E4M3FN => QuantizedFormat::ScaledF8E4M3FN,
        DType::F8E5M2 => QuantizedFormat::ScaledF8E5M2,
        _ => anyhow::bail!("with_fp8_scale requires plain E4M3FN or E5M2 storage"),
    };
    crate::capture::reject("scaled FP8 import inside capture")?;
    let mut header = [0u8; size_of::<Fp8Header>()];
    header[..4].copy_from_slice(&scale.to_le_bytes());
    format.validate_header_bytes(&header)?;
    let dims: Vec<_> = input.layout().dims().collect();
    let mut output = Allocation::new_format(
        format.bytes_for_shape(&dims)?,
        crate::StorageFormat::Encoded(format),
        input.device(),
    )
    .await?;
    write_header(&mut output, format, &header).await?;
    // Both FP8 dtypes occupy one byte, so the copy's element offset is bytes.
    crate::data::copy_into(input, &mut output, format.header_bytes()).await?;
    // SAFETY: `write_header` initializes the 16-byte header (validated scale then zeros) and `copy_into` writes
    // all numel one-byte codes after it, exactly `bytes_for_shape`; every FP8 bit pattern is a valid scaled-FP8
    // payload.
    Tensor::from_storage(
        unsafe { Storage::encoded(format, output) },
        DynLayout::contiguous(&dims)?,
        0,
    )
}
