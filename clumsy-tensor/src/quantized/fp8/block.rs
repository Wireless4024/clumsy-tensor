//! Native block codec ownership and exact two-tensor FP8 import/export.
use crate::storage::Allocation;
use crate::{
    DType,
    Device,
    DynLayout,
    QuantizedFormat,
    Result,
    Storage,
    Tensor,
};
use anyhow::ensure;
use clumsy_compute::encoding::{
    FP8_GRID_HEADER_BYTES,
    Fp8BlockLayout,
    Fp8Grid,
};

async fn allocate(layout: Fp8BlockLayout, device: &Device) -> Result<(Allocation, Tensor)> {
    let format = crate::StorageFormat::Encoded(QuantizedFormat::BlockScaledF8E4M3FN(layout));
    let mut output = Allocation::new_format(layout.byte_len()?, format, device.as_ref()).await?;
    let header = Tensor::from_slice_on(&layout.header()?, &[FP8_GRID_HEADER_BYTES], device).await?;
    crate::data::copy_into(&header, &mut output, 0).await?;
    let payload_end = FP8_GRID_HEADER_BYTES + layout.values()?;
    let padding = payload_end..layout.scale_offset()?;
    match &mut output {
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(allocation) if !padding.is_empty() => {
            let zeros = [0u8; 15];
            let mut pad = allocation.region(padding.clone(), format)?;
            // SAFETY: this unpublished allocation owns the entire gap up to
            // the next 16-byte boundary; no codes or scales are overwritten.
            unsafe { pad.write(&zeros[..padding.len()]).await? };
        }
        _ if padding.is_empty() => {}
        _ => crate::data::fill_allocation(&mut output, payload_end, padding.len(), 0u8)?,
    }
    Ok((output, header))
}

impl Tensor {
    /// Encode a dense `[N,K]` matrix into E4M3FN with one F32 decode scale per
    /// 128x128 cell. Tail cells contain only valid matrix elements. The encoder
    /// multiplies by `(1 / amax) * 448` and stores its reciprocal; a cell whose
    /// multiplier is not finite divides by `amax / 448` and stores that. Zero
    /// cells use scale one.
    /// All source values must be finite. First-order training uses identity STE
    /// to this dense canonical tensor; scales are not differentiable parameters.
    pub async fn quantize_fp8_blockwise(&self) -> Result<Self> {
        ensure!(
            self.layout().rank() == 2,
            "block FP8 weight encoding requires a rank-two matrix"
        );
        self.quantize_fp8_grid(Fp8Grid::Cell128).await
    }

    /// Encode each logical activation row in independent groups of 128 columns.
    /// This is the dynamic activation policy paired with block-scaled weights.
    pub async fn quantize_fp8_groupwise(&self) -> Result<Self> {
        ensure!(
            self.layout().rank() >= 2,
            "group FP8 activation encoding requires matrix rows"
        );
        self.quantize_fp8_grid(Fp8Grid::Row128).await
    }

    /// Encode each complete logical activation row using the HF tensorwide-weight
    /// policy. The F32 decode scale is `amax / 448`, including zero.
    /// Quantization divides by `max(scale, 1e-12)`, truncates to F16, then
    /// rounds to E4M3FN.
    /// Input values must be finite. First-order training uses identity STE.
    pub async fn quantize_fp8_rowwise(&self) -> Result<Self> {
        ensure!(
            self.layout().rank() >= 2,
            "row FP8 activation encoding requires matrix rows"
        );
        self.quantize_fp8_grid(Fp8Grid::FullRow).await
    }

    #[cfg_attr(
        feature = "fastrace",
        fastrace::trace(name = "clumsy_tensor::quantized::quantize_fp8_grid")
    )]
    async fn quantize_fp8_grid(&self, grid: Fp8Grid) -> Result<Self> {
        self.storage().require_dense("block FP8 quantization")?;
        ensure!(
            matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16),
            "block FP8 encoding requires F32, F16 or BF16 values"
        );
        crate::capture::reject("block FP8 forward-recipe capture")?;
        let dims: Vec<_> = self.layout().dims().collect();
        let columns = *dims.last().expect("validated matrix rank");
        let rows = dims[..dims.len() - 1]
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or(crate::TensorError::StorageBounds)?;
        let layout = Fp8BlockLayout::new(rows, columns, grid)?;
        let format = QuantizedFormat::BlockScaledF8E4M3FN(layout);
        #[cfg(feature = "dynamic")]
        super::super::dispatch::shader::offered(self, format)?;
        let result = crate::no_grad(async {
            let source = super::super::packed_source(self).await?;
            let (mut output, _header) = allocate(layout, &self.device().to_owned()).await?;
            match self.device() {
                #[cfg(feature = "dynamic")]
                crate::DeviceRef::Dynamic(_) => {
                    super::super::dispatch::shader::encode(&source, &_header, format, &mut output).await?;
                }
                _ => super::super::dispatch::encode_fp8_grid(&source, layout, &mut output)?,
            }
            // SAFETY: `allocate` wrote the layout header and zero padding. The
            // checked encoder wrote every code and all `scale_count` scales.
            Tensor::from_storage(
                unsafe { Storage::encoded(format, output) },
                DynLayout::contiguous(&dims)?,
                0,
            )?
            .with_dequant_dtype(self.dtype())
        })
        .await?;
        let result = if crate::autograd::recording() && self.requires_grad() {
            super::super::straight_through(self, result, "quantize_scaled_fp8")?
        } else {
            result
        };
        Ok(result)
    }

    /// Attach an exact F32 decode-scale grid to plain E4M3FN `[N,K]` codes.
    /// No requantization or dense weight reconstruction occurs. Only the small
    /// scale grid is read back for validation; payload copies stay on their owner.
    #[allow(
        clippy::await_holding_refcell_ref,
        reason = "exclude aliased writes between scale validation and the device copy"
    )]
    pub async fn with_fp8_block_scales(&self, scales: &Tensor) -> Result<Self> {
        self.storage().require_dense("block FP8 payload import")?;
        scales.storage().require_dense("block FP8 scale import")?;
        ensure!(
            self.dtype() == DType::F8E4M3FN && self.layout().rank() == 2,
            "block FP8 import requires a rank-two E4M3FN payload"
        );
        ensure!(
            !self.requires_grad() && !scales.requires_grad(),
            "block FP8 import requires detached values"
        );
        ensure!(
            self.device().same_device(&scales.device()),
            "block FP8 payload and scales require the same owner"
        );
        let dims: Vec<_> = self.layout().dims().collect();
        let layout = Fp8BlockLayout::new(dims[0], dims[1], Fp8Grid::Cell128)?;
        ensure!(
            scales.dtype() == DType::F32
                && scales
                    .layout()
                    .dims()
                    .eq([dims[0].div_ceil(128), dims[1].div_ceil(128)]),
            "block FP8 scale dtype or grid shape mismatch"
        );
        crate::capture::reject("block FP8 import inside capture")?;
        let scales = super::super::packed_source(scales).await?;
        let _read = scales.storage().read()?;
        let scale_host = scales.to_device(&Device::Cpu).await?;
        ensure!(
            scale_host.as_slice::<f32>()?.iter().all(|s| s.is_finite() && *s > 0.),
            "block FP8 scales must be finite positive decode multipliers"
        );
        let (mut output, _) = allocate(layout, &self.device().to_owned()).await?;
        crate::data::copy_into(self, &mut output, FP8_GRID_HEADER_BYTES).await?;
        crate::data::copy_into(&scales, &mut output, layout.scale_offset()? / 4).await?;
        // SAFETY: `allocate` wrote the header and zero padding; the copies fill the N*K payload and the ceil(N/128) x
        // ceil(K/128) scales, which a host copy showed finite and positive, ending exactly at `byte_len`.
        Tensor::from_storage(
            unsafe { Storage::encoded(QuantizedFormat::BlockScaledF8E4M3FN(layout), output) },
            DynLayout::contiguous(&dims)?,
            0,
        )
    }

    /// Extract the original codes and F32 grid without requantization. A complete
    /// original matrix is required; arbitrary logical views retain decode support.
    pub async fn fp8_block_parts(&self) -> Result<(Vec<u8>, Vec<f32>)> {
        let Some(QuantizedFormat::BlockScaledF8E4M3FN(layout)) = self.quantization() else {
            anyhow::bail!("FP8 block parts require block-scaled E4M3FN storage");
        };
        ensure!(
            self.layout().dims().eq([layout.rows as usize, layout.columns as usize]),
            "FP8 block export requires the original matrix shape"
        );
        let bytes = self.encoded_bytes().await?;
        layout.validate_bytes(&bytes)?;
        let payload = bytes[FP8_GRID_HEADER_BYTES..FP8_GRID_HEADER_BYTES + layout.values()?].to_vec();
        let scales = bytes[layout.scale_offset()?..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect();
        Ok((payload, scales))
    }
}
