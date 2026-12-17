//! Encoded numerical storage, independent of its byte-allocation owner.
//! Scalar dtype describes values; format describes their physical representation.
use crate::storage::{
    Allocation,
    CpuAllocation,
};
use crate::{
    DType,
    Device,
    DynLayout,
    Result,
    Storage,
    Tensor,
    TensorError,
};
pub use clumsy_compute::encoding::{
    QuantizedBlock as EncodedBlock,
    QuantizedFormat,
};
mod dispatch;
mod strategy;
pub use strategy::{
    Direct,
    QuantizationStrategy,
    QuantizeBuffers,
    QuantizePlan,
};
mod fp8;
use anyhow::ensure;
pub use fp8::Fp8Scale;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StorageFormat {
    Dense(DType),
    Encoded(QuantizedFormat),
}
impl StorageFormat {
    pub const fn value_dtype(self) -> DType {
        match self {
            Self::Dense(dtype) => dtype,
            Self::Encoded(format) => format.value_dtype(),
        }
    }
    /// Native component alignment, independent of the decoded scalar width.
    pub fn storage_alignment(self) -> usize {
        match self {
            // Three packed bytes, aligned as one.
            Self::Dense(DType::U24) => 1,
            Self::Dense(dtype) => crate::bytes::component_width(dtype),
            Self::Encoded(format) => format.storage_alignment(),
        }
    }
    /// Exact physical extent, including an encoding's shared header.
    pub fn bytes_for_shape(self, dims: &[usize]) -> Result<usize> {
        match self {
            Self::Dense(dtype) => {
                ensure!(
                    !matches!(dtype, DType::BigInteger { .. } | DType::UBigInteger { .. }),
                    "integer-limb byte storage is unsupported"
                );
                dtype
                    .storage_bytes(DynLayout::contiguous(dims)?.numel())
                    .filter(|&n| n <= isize::MAX as usize)
                    .ok_or_else(|| TensorError::StorageBounds.into())
            }
            Self::Encoded(format) => Ok(format.bytes_for_shape(dims)?),
        }
    }
    /// Validate a complete little-endian representation without allocating payload.
    pub fn validate_bytes(self, bytes: &[u8], dims: &[usize]) -> Result<()> {
        ensure!(
            bytes.len() == self.bytes_for_shape(dims)?,
            "storage byte extent does not match shape"
        );
        match self {
            Self::Dense(dtype) => {
                crate::bytes::validate_dense(bytes, dtype, dims)?;
            }
            Self::Encoded(format) => {
                format.validate_bytes(bytes)?;
            }
        }
        Ok(())
    }
    pub(crate) fn validate_chunk(self, bytes: &[u8], done: usize) -> Result<()> {
        match self {
            Self::Encoded(encoding) => encoding.validate_fragment(done, bytes)?,
            Self::Dense(DType::F4E2M1FN) => ensure!(bytes.iter().all(|&b| b < 16), "noncanonical padded FP4 encoding"),
            Self::Dense(_) => {}
        }
        Ok(())
    }
}
/// Physical format and per-view reconstruction precision. Neither selects the
/// matmul accumulator or permits interpreting encoded bytes as a dense slice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantizedType {
    pub format: QuantizedFormat,
    pub dequant_dtype: DType,
}
impl QuantizedType {
    /// Whether this build can materialize the encoded values in the requested dtype.
    pub const fn has_decoder(format: QuantizedFormat, dtype: DType) -> bool {
        Self::has_descriptor_decoder(&format.descriptor(), dtype)
    }
    /// Query a catalog entry without inventing dimensions for an FP8 grid policy.
    /// This reports compiled codec availability, not shape validity, model
    /// compatibility or support for a particular device or packed matmul.
    pub const fn has_descriptor_decoder(descriptor: &clumsy_compute::encoding::FormatDescriptor, dtype: DType) -> bool {
        (!descriptor.is_ggml() || cfg!(feature = "ggml")) && descriptor.supports_decode(dtype)
    }
    pub fn new(format: QuantizedFormat, dequant_dtype: DType) -> Result<Self> {
        ensure!(
            format.supports_decode(dequant_dtype),
            "{} does not decode to {dequant_dtype:?}",
            format.name()
        );
        Ok(Self { format, dequant_dtype })
    }
}
impl Tensor {
    /// This view's representation: its dense dtype or unchanged encoded blocks.
    /// Storage::format retains the original backing interpretation. Dense scalar
    /// borrowing cannot read packed bytes as decoded values.
    pub fn format(&self) -> StorageFormat {
        match self.storage().format() {
            StorageFormat::Dense(_) => StorageFormat::Dense(self.dtype()),
            format => format,
        }
    }
    pub fn quantization(&self) -> Option<QuantizedFormat> {
        match self.format() {
            StorageFormat::Dense(_) => None,
            StorageFormat::Encoded(format) => Some(format),
        }
    }
    pub fn is_quantized(&self) -> bool {
        self.quantization().is_some()
    }
    pub fn quantized_type(&self) -> Option<QuantizedType> {
        self.quantization().map(|format| QuantizedType {
            format,
            dequant_dtype: self.dtype(),
        })
    }
    /// Copy initialized blocks through the same checked encoded-byte importer.
    pub async fn from_blocks<B: EncodedBlock>(blocks: &[B], device: &Device) -> Result<Self> {
        // SAFETY: `blocks` is a live `&[B]`, so its `size_of_val(blocks)` bytes stay readable for this borrow; u8 has
        // alignment 1, and `B: EncodedBlock` requires `MemoryValue`, which excludes padding and uninitialized bytes.
        let bytes = unsafe { core::slice::from_raw_parts(blocks.as_ptr().cast(), size_of_val(blocks)) };
        Self::from_encoded::<B>(bytes, device).await
    }
    /// Import complete encoded blocks directly into the selected owner's storage.
    /// Validation precedes allocation/upload; no typed reference is formed into
    /// possibly unaligned input bytes and no dense shadow tensor is created.
    /// Raw blocks contain no shape: the result is one-dimensional in logical
    /// values. Use reshape for a matrix or batch; it does not copy the blocks.
    ///
    /// ```
    /// use clumsy_tensor::{Device,Tensor};
    /// use clumsy_compute::encoding::Q8_0;
    /// # clumsy_runtime::block_on(async {
    /// let bytes=[0u8;34]; // One zero-valued GGML Q8_0 block: 32 logical values.
    /// let flat=Tensor::from_encoded::<Q8_0>(&bytes,&Device::Cpu).await?;
    /// let weight=flat.reshape(&[1,32])?;
    /// assert_eq!(weight.numel(),32);
    /// assert_eq!(weight.storage().num_bytes(),34);
    /// assert!(flat.shares_storage(&weight));
    /// # Ok::<(),clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(),clumsy_tensor::Error>(())
    /// ```
    /// ```compile_fail
    /// use clumsy_tensor::{Device,Tensor};
    /// // Ordinary scalar bytes do not name a registered encoding.
    /// let _=Tensor::from_encoded::<u8>(&[0;34],&Device::Cpu);
    /// ```
    pub async fn from_encoded<B: EncodedBlock>(bytes: &[u8], device: &Device) -> Result<Self> {
        Self::from_encoded_format(B::FORMAT, bytes, device).await
    }
    /// Import an encoded byte stream with a checked runtime format identity.
    /// All physical geometry and numerical validation belong to clumsy-compute.
    pub async fn from_encoded_format(format: QuantizedFormat, bytes: &[u8], device: &Device) -> Result<Self> {
        let values = format.validate_bytes(bytes)?;
        let layout = DynLayout::contiguous(&[values]).map_err(TensorError::from)?;
        crate::capture::reject("encoded import inside capture")?;
        let alignment = format.storage_alignment();
        let allocation = match device {
            Device::Cpu => Allocation::Cpu(CpuAllocation::copy(bytes, 64usize.max(alignment))?),
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => Allocation::Cuda(crate::CudaAllocation::copy(bytes, device)?),
            #[cfg(feature = "hip")]
            Device::Hip(device) => Allocation::Hip(crate::HipAllocation::copy(bytes, device)?),
            #[cfg(feature = "dynamic")]
            Device::Dynamic(device) => Allocation::Dynamic(
                Box::pin(crate::storage::DynamicAllocation::copy(
                    StorageFormat::Encoded(format),
                    bytes,
                    device,
                ))
                .await?,
            ),
        };
        // SAFETY: `validate_bytes` accepted complete valid blocks with at most isize::MAX values, and `allocation`
        // holds an exact copy of those bytes (a CPU memcpy, or an upload ordered on the owner's stream).
        Self::from_storage(unsafe { Storage::encoded(format, allocation) }, layout, 0)
    }
    /// Exact encoded bytes of a contiguous, block-aligned logical view. Transposed
    /// or partial-block views need explicit decoding/re-encoding for export.
    /// Unlike to_le_bytes, this returns the physical format, not dense values.
    pub async fn encoded_bytes(&self) -> Result<Vec<u8>> {
        let format = self.quantization().ok_or(TensorError::EncodedOperation {
            operation: "encoded_bytes on dense storage",
        })?;
        ensure!(
            format.is_whole_block_view(self.layout(), self.start_offset()),
            "encoded export requires a contiguous whole-block view"
        );
        crate::capture::host_read()?;
        let header = format.header_bytes();
        if header != 0 {
            ensure!(
                self.start_offset() == 0 && self.numel() == self.storage().len(),
                "header-bearing encoded export requires the complete logical tensor"
            );
        }
        let host = self.to_device(&Device::Cpu).await?;
        let data = host.storage().read_encoded()?;
        // SAFETY: `data` keeps a shared borrow of this CPU allocation, so no writer can borrow it while `bytes` lives;
        // u8 has size and alignment 1, and encoded CPU storage is fully initialized (`Storage::encoded`).
        let bytes = unsafe { data.cpu("encoded_bytes")?.slice::<u8>() };
        if header != 0 {
            return Ok(bytes.to_vec());
        }
        let block = format.block_values();
        let start = host.start_offset() / block * format.block_bytes();
        let len = host.numel() / block * format.block_bytes();
        Ok(bytes[start..start + len].to_vec())
    }
    /// Encode on this Tensor's device using the compute Block codec. Only the
    /// small encoder-status word returns to the host; no source payload readback.
    /// Noncontiguous inputs use the existing device-local contiguous copy first.
    /// The source stays unchanged; the result does not retain its dense storage.
    pub async fn quantize<B: EncodedBlock>(&self) -> Result<Self> {
        let format = B::FORMAT;
        ensure!(
            format.supports_encode(),
            "{} is read-only; no source encoder is registered",
            format.name()
        );
        if self.quantization() == Some(format) {
            return Ok(self.clone());
        }
        self.quantize_with::<B>(Direct).await
    }
    /// Encode using the format's registered block encoder. Formats with a
    /// shared scale or grid require an explicit strategy instead.
    pub async fn quantize_direct(&self, format: QuantizedFormat) -> Result<Self> {
        Direct::validate(format)?;
        macro_rules! encode {
            ($family:ident, $block:ty) => {
                self.quantize::<$block>().await
            };
        }
        clumsy_compute::with_quantized_block!(
            format,
            direct_encode,
            encode,
            Err(anyhow::anyhow!("{} has no direct encoder", format.name()))
        )
    }
    /// Run a direct weight encoder on a dense projection. In backward its
    /// logical weight gradient passes unchanged to the dense master; the fitted
    /// block scales and code choices are not optimizer parameters. Pointwise
    /// Conv1d/Conv2d kernels use one whole-block row per output channel.
    pub async fn quantize_weight_training(&self, format: QuantizedFormat) -> Result<Self> {
        self.storage()
            .require_dense("weight-only quantization-aware training")?;
        ensure!(
            matches!(self.dtype(), DType::BF16 | DType::F32)
                && (self.layout().rank() == 2 || format.pointwise_channel_row(&self.shape()).is_some()),
            "weight-only QAT needs a dense BF16/F32 matrix or a pointwise Conv1d/Conv2d kernel"
        );
        let packed = self.detach().quantize_direct(format).await?;
        if crate::autograd::recording() && self.requires_grad() {
            straight_through(self, packed, "quantize_weight_training")
        } else {
            Ok(packed)
        }
    }
    /// BF16 pointwise convolution operand. A dense master is encoded exactly as for
    /// export and receives the convolution weight gradient unchanged. A deployed
    /// packed operand must be a contiguous, block-aligned view and needs only the
    /// decode; both paths feed the same dense convolution.
    pub async fn pointwise_weight(&self, format: QuantizedFormat) -> Result<Self> {
        let shape = self.shape();
        ensure!(
            self.dtype() == DType::BF16 && format.pointwise_channel_row(&shape).is_some(),
            "pointwise encoding requires a BF16 [out,in,1] or [out,in,1,1] weight"
        );
        if let Some(stored) = self.quantization() {
            ensure!(
                format == stored,
                "requested {} but weight contains {}",
                format.name(),
                stored.name()
            );
            ensure!(
                format.is_whole_block_view(self.layout(), self.start_offset()),
                "packed pointwise weight requires a contiguous whole-block view"
            );
            format.validate_pointwise_rows(&shape, self.start_offset())?;
            return self.dequantize::<crate::BF16>().await;
        }
        let dense = self
            .detach()
            .quantize_direct(format)
            .await?
            .dequantize::<crate::BF16>()
            .await?;
        if crate::autograd::recording() && self.requires_grad() {
            straight_through(self, dense, "pointwise_weight")
        } else {
            Ok(dense)
        }
    }
    /// Whether `device` has the entry [`Self::dequantize`] launches there for
    /// this encoded view and `dtype`, and admits the view's packet, asked
    /// before the view moves to it. The size of the decoded values is the
    /// allocation's to refuse.
    #[cfg(feature = "dynamic")]
    pub(crate) fn dequantize_offered(&self, device: &crate::DynamicDevice, dtype: crate::DType) -> Result<()> {
        let Some(format) = self.quantization() else {
            return Ok(());
        };
        ensure!(format.supports_decode(dtype), "unsupported decoded dtype {:?}", dtype);
        dispatch::dequantize_dynamic_offered(device, self, format, dtype)
    }
    /// Materialize dense `T` on the same owner, independently of the view's default
    /// decode type and without staging through CPU. Encoded matmul uses it for a
    /// product no entry multiplies as stored; its GGML input adjoint can decode
    /// row slabs for dense GEMM. Supported output types are F32, F16 and BF16.
    /// A dynamic device without the entry refuses, unless
    /// transfer::set_auto_transfer(true) permits the CPU to decode in its
    /// place, with a logged warning; the values then return to the device.
    /// A format the build has no decoder for, such as a GGML one without the
    /// `ggml` feature, is refused either way.
    pub async fn dequantize<T: crate::TensorElement>(&self) -> Result<Self> {
        let Some(format) = self.quantization() else {
            ensure!(self.dtype() == T::DTYPE, "dense dequantize is not a dtype cast");
            return Ok(self.clone());
        };
        ensure!(
            QuantizedType::has_decoder(format, T::DTYPE),
            "no {} decoder for {:?} in this build",
            format.name(),
            T::DTYPE
        );
        if crate::autograd::recording() && self.requires_grad() {
            return Err(crate::TensorError::BackwardNotSupported {
                operation: "dequantize tracked encoded weights; detach for materialization",
            }
            .into());
        }
        crate::capture::reject("device dequantization inside capture")?;
        let dims: Vec<_> = self.layout().dims().collect();
        let allocation = match self.device() {
            #[cfg(feature = "dynamic")]
            crate::DeviceRef::Dynamic(device) => match dispatch::dequantize_dynamic(self, format, T::DTYPE).await {
                Ok(allocation) => allocation,
                // What the device declines, the CPU decodes when implicit
                // transfers are permitted.
                Err(refusal) => {
                    return crate::execution::dynamic::last_resort(device, refusal, [self], async |[encoded]| {
                        Box::pin(encoded.dequantize::<T>()).await
                    })
                    .await;
                }
            },
            _ => dispatch::dequantize(self, format, T::DTYPE)?,
        };
        // SAFETY: either dispatch returns a fresh allocation of `numel * size_of::<T>()` bytes in which its
        // decode kernel writes every value, synchronously on CPU or enqueued on the owner's stream.
        Self::from_storage(
            unsafe { Storage::initialized(T::DTYPE, allocation) },
            DynLayout::contiguous(&dims)?,
            0,
        )
    }
}

/// Encoding does not opt into implicit CPU execution, even for packing.
async fn packed_source(input: &Tensor) -> Result<Tensor> {
    let source = input.detach();
    #[cfg(feature = "dynamic")]
    if matches!(source.device(), crate::DeviceRef::Dynamic(_)) {
        return crate::data::packed(&source).await;
    }
    source.contiguous().await
}

fn straight_through(input: &Tensor, output: Tensor, operation: &'static str) -> Result<Tensor> {
    use crate::operation::{
        Contribution,
        GradientSink,
        record::{
            SingleRule,
            record_single,
        },
    };
    #[derive(Debug)]
    struct Quantize(&'static str);
    impl SingleRule<1> for Quantize {
        fn key(&self) -> &'static str {
            self.0
        }
        fn names(&self) -> &'static [&'static str] {
            &["input"]
        }
        async fn backward(
            &self,
            _: &[Tensor; 1],
            _: &Tensor,
            grad: &Tensor,
            sink: &mut GradientSink<'_>,
        ) -> Result<()> {
            sink.contribute(0, Contribution::Value(grad.clone())).await
        }
    }
    let gradient = input.backprop().expect("tracked quantizer input").gradient;
    record_single(output, [input.clone()], Quantize(operation), gradient)
}
