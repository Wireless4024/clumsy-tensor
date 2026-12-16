//! Optional tensor-wide preparation above the existing per-block Encode/Decode.
//! Direct codecs allocate and run one payload kernel without preparation.
//! Prepared codecs can build a header and device-local packed payload first;
//! neither scratch nor the fitting workspace is persisted in encoded storage.
use super::dispatch;
use crate::storage::Allocation;
use crate::{
    DType,
    DynLayout,
    EncodedBlock,
    QuantizedFormat,
    Result,
    Storage,
    Tensor,
    TensorMut,
};
use anyhow::ensure;
use core::{
    marker::PhantomData,
    mem::size_of,
};

/// Immutable validated allocation geometry for a concrete physical block.
/// The strategy chooses workspace size, but header/payload are determined
/// ONLY by the registered Block format and the input tensor's logical shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantizePlan {
    format: QuantizedFormat,
    header_bytes: usize,
    payload_bytes: usize,
    workspace_bytes: usize,
    alignment: usize,
    values: usize,
}
impl QuantizePlan {
    pub fn new<B: EncodedBlock>(source: &Tensor, workspace_bytes: usize) -> Result<Self> {
        let format = B::FORMAT;
        ensure!(
            format.supports_encode(),
            "{} is read-only; no source encoder is registered",
            format.name()
        );
        ensure!(
            size_of::<B>() == format.block_bytes()
                && B::HEADER_BYTES == format.header_bytes()
                && <B as clumsy_compute::encoding::Decode<f32>>::ITEMS == format.block_values(),
            "block format and physical registry geometry differ"
        );
        ensure!(
            workspace_bytes <= isize::MAX as usize,
            "quantize workspace extent overflow"
        );
        let dims: Vec<_> = source.layout().dims().collect();
        let total = format.bytes_for_shape(&dims)?;
        let header = format.header_bytes();
        Ok(Self {
            format,
            header_bytes: header,
            payload_bytes: total - header,
            workspace_bytes,
            alignment: format.storage_alignment(),
            values: source.numel(),
        })
    }
    pub fn format(&self) -> QuantizedFormat {
        self.format
    }
    pub fn header_bytes(&self) -> usize {
        self.header_bytes
    }
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }
    pub fn output_bytes(&self) -> usize {
        self.header_bytes + self.payload_bytes
    }
    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }
    pub fn alignment(&self) -> usize {
        self.alignment
    }
    pub fn values(&self) -> usize {
        self.values
    }
}

/// Non-published encoded output plus independent, initialized temporary
/// workspace on the same owner. Prepared strategies can write a complete
/// typed header from U8 source bytes and a complete packed payload, using
/// the existing device-local copy path (no host payload readback).
/// Publication fails if either required region is never initialized.
pub struct QuantizeBuffers<B: EncodedBlock> {
    plan: QuantizePlan,
    output: Allocation,
    // The shader reads a private, initialized header, never an alias of
    // the writable payload or a view still owned by a strategy.
    #[cfg(feature = "dynamic")]
    header: Option<Tensor>,
    workspace: Option<TensorMut>,
    header_ready: bool,
    payload_ready: bool,
    block: PhantomData<B>,
}
impl<B: EncodedBlock> QuantizeBuffers<B> {
    async fn allocate(plan: QuantizePlan, source: &Tensor) -> Result<Self> {
        ensure!(
            plan.format() == B::FORMAT && plan.values() == source.numel(),
            "quantization plan differs from chosen block or source shape"
        );
        let original = QuantizePlan::new::<B>(source, plan.workspace_bytes())?;
        ensure!(
            plan == original,
            "quantization plan changed registered physical geometry"
        );
        let output = Allocation::new_format(
            plan.output_bytes(),
            crate::StorageFormat::Encoded(plan.format()),
            source.device(),
        )
        .await?;
        ensure!(
            plan.alignment() <= output.alignment(),
            "shared quantization header requires stronger allocation alignment"
        );
        let workspace = if plan.workspace_bytes() == 0 {
            None
        } else {
            Some(TensorMut::full(0u8, &[plan.workspace_bytes()], &source.device().to_owned()).await?)
        };
        Ok(Self {
            plan,
            output,
            #[cfg(feature = "dynamic")]
            header: None,
            workspace,
            header_ready: plan.header_bytes() == 0,
            payload_ready: plan.payload_bytes() == 0,
            block: PhantomData,
        })
    }
    pub fn plan(&self) -> QuantizePlan {
        self.plan
    }
    pub fn workspace(&self) -> Option<&TensorMut> {
        self.workspace.as_ref()
    }
    pub fn workspace_mut(&mut self) -> Option<&mut TensorMut> {
        self.workspace.as_mut()
    }
    fn verify_bytes(&self, source: &Tensor, extent: usize) -> Result<()> {
        ensure!(
            source.dtype() == DType::U8
                && source.layout().is_contiguous()
                && source.layout().rank() == 1
                && source.numel() == extent,
            "quantize staged region requires contiguous one-dimensional U8 bytes"
        );
        ensure!(
            !source.requires_grad(),
            "quantization stages cannot read tracked values"
        );
        ensure!(
            source.device().same_device(&self.output.device()),
            "quantize staged region and output must share the owner"
        );
        Ok(())
    }
    /// Initialize the entire shared persistent header, including any padding.
    /// Empty-header codecs require no explicit write and return immediately.
    /// The caller provides an initialized U8 Tensor on the same execution owner.
    pub async fn write_header(&mut self, source: &Tensor) -> Result<()> {
        self.verify_bytes(source, self.plan.header_bytes())?;
        if self.plan.header_bytes() != 0 {
            let host = source.to_device(&crate::Device::Cpu).await?;
            #[cfg(feature = "dynamic")]
            if matches!(source.device(), crate::DeviceRef::Dynamic(_)) {
                let bytes = host.as_slice::<u8>()?.to_vec();
                return self.write_header_bytes(&bytes).await;
            }
            self.plan.format().validate_header_bytes(&host.as_slice::<u8>()?)?;
        }
        self.write_prepared_header(source).await
    }
    /// The built-in strategy has already established header validity, on CPU or
    /// in its device preparation kernel. Public arbitrary bytes use write_header.
    pub(super) async fn write_prepared_header(&mut self, source: &Tensor) -> Result<()> {
        self.verify_bytes(source, self.plan.header_bytes())?;
        ensure!(
            !self.payload_ready || self.plan.payload_bytes() == 0,
            "quantize header cannot be rewritten after payload encoding"
        );
        if self.plan.header_bytes() != 0 {
            crate::data::copy_into(source, &mut self.output, 0).await?;
            #[cfg(feature = "dynamic")]
            if matches!(source.device(), crate::DeviceRef::Dynamic(_)) {
                self.header = Some(source.clone());
            }
        }
        self.header_ready = true;
        Ok(())
    }
    /// Convenience for small CPU-built headers; copied once to the source owner.
    pub async fn write_header_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        ensure!(
            bytes.len() == self.plan.header_bytes(),
            "quantize header byte extent mismatch"
        );
        self.plan.format().validate_header_bytes(bytes)?;
        if bytes.is_empty() {
            self.header_ready = true;
            return Ok(());
        }
        let source = Tensor::from_slice_on(bytes, &[bytes.len()], &self.output.device().to_owned()).await?;
        self.write_prepared_header(&source).await
    }
    /// Copy a packed U8 payload directly into the unpublished destination.
    /// This is device-to-device for CUDA/HIP owners, without a host roundtrip.
    /// # Safety
    /// `source` must contain a complete, initialized and *valid* physical
    /// encoding according to B::FORMAT's payload schema, with all indexed IDs,
    /// scale ranges and representation invariants already checked by the
    /// preparing encoder. Never use this for unvalidated arbitrary bytes.
    pub async unsafe fn write_payload(&mut self, source: &Tensor) -> Result<()> {
        ensure!(self.header_ready, "quantize payload requires initialized shared header");
        self.verify_bytes(source, self.plan.payload_bytes())?;
        if self.plan.payload_bytes() != 0 {
            crate::data::copy_into(source, &mut self.output, self.plan.header_bytes()).await?;
        }
        self.payload_ready = true;
        Ok(())
    }
    /// Safe fallback for externally packed bytes. Validates the entire
    /// payload on CPU before device-local copying; fitted GPU kernels should
    /// instead use `unsafe write_payload` with their own device-side validation.
    pub async fn write_payload_validated(&mut self, source: &Tensor) -> Result<()> {
        self.verify_bytes(source, self.plan.payload_bytes())?;
        let host = source.to_device(&crate::Device::Cpu).await?;
        self.plan
            .format()
            .validate_fragment(self.plan.header_bytes(), &host.as_slice::<u8>()?)?;
        // SAFETY: `verify_bytes` checked the complete payload extent, and the format
        // validated a host copy at the same offset where `write_payload` places it.
        unsafe { self.write_payload(source).await }
    }
    /// Reuse the registered direct per-block encoder, passing header parameters
    /// only after the complete header is initialized. Uninitialized outputs are
    /// never published on a failed kernel or nonzero status word.
    pub async fn encode_direct(&mut self, source: &Tensor) -> Result<()> {
        ensure!(self.header_ready, "encode requires a prepared header");
        source.storage().require_dense("quantize encode")?;
        ensure!(
            source.numel() == self.plan.values() && source.layout().is_contiguous(),
            "quantize encoder requires a complete contiguous source matching the plan"
        );
        ensure!(!source.requires_grad(), "detach before encoding tracked values");
        ensure!(
            source.device().same_device(&self.output.device()),
            "codec source and destination must share an owner"
        );
        match source.device() {
            #[cfg(feature = "dynamic")]
            crate::DeviceRef::Dynamic(_) => {
                let header = self.header.as_ref().ok_or(crate::TensorError::StorageBounds)?;
                dispatch::shader::encode(source, header, self.plan.format(), &mut self.output).await?;
            }
            _ => dispatch::encode_into(source, self.plan.format(), &mut self.output)?,
        }
        self.payload_ready = true;
        Ok(())
    }
    fn publish(self, dims: &[usize], dtype: DType) -> Result<Tensor> {
        ensure!(
            self.header_ready && self.payload_ready,
            "quantization strategy did not initialize complete header and payload"
        );
        // SAFETY: `header_ready && payload_ready` means the header was validated and written and every payload byte
        // came from `encode_direct` (status-checked) or `write_payload`, ordered on the owner's stream; `output` has
        // exactly the planned `bytes_for_shape` extent for the source's numel values.
        let output = Tensor::from_storage(
            unsafe { Storage::encoded(self.plan.format(), self.output) },
            DynLayout::contiguous(dims)?,
            0,
        )?;
        output.with_dequant_dtype(dtype)
    }
}

/// Strategy-level quantization preparation: plan, allocate output/workspace,
/// initialize header and optionally fit tensor-wide metadata, then encode
/// the final blocks. `Prepared` stays alive until encode finishes. The output
/// buffer is never exposed as readable Tensor before successful completion.
/// The packed source is read-borrowed from planning through encoding so the
/// fitted parameters and the payload describe the same values.
pub trait QuantizationStrategy<B: EncodedBlock> {
    type Prepared;
    fn plan(&self, source: &Tensor) -> Result<QuantizePlan>;
    async fn prepare(&self, source: &Tensor, buffers: &mut QuantizeBuffers<B>) -> Result<Self::Prepared>;
    async fn encode(&self, source: &Tensor, prepared: &Self::Prepared, buffers: &mut QuantizeBuffers<B>) -> Result<()>;
}

/// Source encoders without a shared header or tensor-wide workspace:
/// one direct encode launch using the registered Block codec.
#[derive(Clone, Copy, Debug, Default)]
pub struct Direct;
impl Direct {
    /// Resolve an encoder name for tools that do not supply a scaling strategy.
    pub fn from_name(name: &str) -> Result<QuantizedFormat> {
        let format =
            QuantizedFormat::from_block_name(name).ok_or_else(|| anyhow::anyhow!("unknown block format {name}"))?;
        Self::validate(format)?;
        Ok(format)
    }
    /// Can this build encode independent blocks without an external scale policy?
    pub fn validate(format: QuantizedFormat) -> Result<()> {
        ensure!(
            !format.is_ggml() || cfg!(feature = "ggml"),
            "{} requires the ggml feature",
            format.name()
        );
        ensure!(
            format.supports_encode(),
            "{} can be decoded but has no encoder",
            format.name()
        );
        ensure!(
            format.header_bytes() == 0,
            "{} is encoded against a shared header; supply an explicit scale or grid policy",
            format.name()
        );
        Ok(())
    }
}
impl<B: EncodedBlock> QuantizationStrategy<B> for Direct {
    type Prepared = ();
    fn plan(&self, source: &Tensor) -> Result<QuantizePlan> {
        QuantizePlan::new::<B>(source, 0)
    }
    async fn prepare(&self, _: &Tensor, buffers: &mut QuantizeBuffers<B>) -> Result<()> {
        ensure!(
            buffers.plan().header_bytes() == 0,
            "this codec requires a prepared shared header; select quantize_with strategy"
        );
        Ok(())
    }
    async fn encode(&self, source: &Tensor, _: &(), buffers: &mut QuantizeBuffers<B>) -> Result<()> {
        buffers.encode_direct(source).await
    }
}

impl Tensor {
    /// Tensor-wide strategy path. Plan geometry and workspace first, allocate
    /// unpublished output/scratch, invoke preparation, then final encoding.
    /// Direct is the legacy zero-header one-stage fast path; a prepared codec
    /// can fill the header and output using device-local Tensor intermediates.
    /// Scaled FP8 uses an identity straight-through derivative in logical value
    /// space. Its fitted or fixed scale is metadata, not a trainable parameter.
    /// Other formats require detached inputs.
    #[allow(
        clippy::await_holding_refcell_ref,
        reason = "exclude aliased writes across asynchronous parameter fitting and encoding"
    )]
    pub async fn quantize_with<B: EncodedBlock>(&self, strategy: impl QuantizationStrategy<B>) -> Result<Self> {
        ensure!(
            B::FORMAT.supports_encode(),
            "{} is read-only; no source encoder is registered",
            B::FORMAT.name()
        );
        self.storage().require_dense("quantize_with")?;
        ensure!(
            !self.requires_grad()
                || matches!(
                    B::FORMAT,
                    QuantizedFormat::ScaledF8E4M3FN | QuantizedFormat::ScaledF8E5M2
                ),
            "detach before quantizing tracked values to a format without a derivative policy"
        );
        ensure!(
            B::FORMAT.supports_decode(self.dtype()),
            "quantization result cannot retain source decode dtype {:?}",
            self.dtype()
        );
        crate::capture::reject("device quantization inside capture")?;
        let dims: Vec<_> = self.layout().dims().collect();
        #[cfg(feature = "dynamic")]
        if matches!(self.device(), crate::DeviceRef::Dynamic(_)) {
            if !matches!(
                B::FORMAT,
                QuantizedFormat::ScaledF8E4M3FN | QuantizedFormat::ScaledF8E5M2
            ) {
                return Err(crate::TensorError::UnsupportedBackend {
                    operation: "non-FP8 shader encoding",
                }
                .into());
            }
            dispatch::shader::offered(self, B::FORMAT)?;
        }
        let result = crate::no_grad(async {
            let source = super::packed_source(self).await?;
            let _read = source.storage().read()?;
            let plan = strategy.plan(&source)?;
            let mut output = QuantizeBuffers::<B>::allocate(plan, &source).await?;
            let prepared = strategy.prepare(&source, &mut output).await?;
            strategy.encode(&source, &prepared, &mut output).await?;
            output.publish(&dims, self.dtype())
        })
        .await?;
        let result = if crate::autograd::recording() && self.requires_grad() {
            super::straight_through(self, result, "quantize_scaled_fp8")?
        } else {
            result
        };
        Ok(result)
    }
}
