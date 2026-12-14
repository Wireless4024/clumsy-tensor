//! Owned, checked byte IO; file containers remain outside the tensor runtime.
//! Little-endian, logical row-major values, with no typed references into file bytes.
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
use anyhow::ensure;

impl Tensor {
    /// Decode exact row-major little-endian scalar bytes into owned storage.
    /// No conversion, padding, graph, or borrowed file owner is implied. FP4 uses
    /// this runtime's one-byte scalar representation, NOT packed checkpoint FP4.
    /// Expansions encode their raw F32/F64 limbs in order, without normalization.
    /// Decimals encode signed coefficient U32 words followed by the I32 scale.
    pub async fn from_le_bytes(bytes: &[u8], dtype: DType, dims: &[usize], device: &Device) -> Result<Self> {
        let layout = validate_dense(bytes, dtype, dims)?;
        let native = native_bytes(bytes, component_width(dtype));
        let allocation = match device {
            Device::Cpu => Allocation::Cpu(CpuAllocation::copy(&native, 8)?),
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => Allocation::Cuda(crate::CudaAllocation::copy(&native, device)?),
            #[cfg(feature = "hip")]
            Device::Hip(device) => Allocation::Hip(crate::HipAllocation::copy(&native, device)?),
            #[cfg(feature = "dynamic")]
            Device::Dynamic(device) => Allocation::Dynamic(
                Box::pin(crate::storage::DynamicAllocation::copy(
                    crate::StorageFormat::Dense(dtype),
                    &native,
                    device,
                ))
                .await?,
            ),
        };
        // All scalar representations are padding-free bytes; FP4's upper bits
        // were checked. CPU copy / CUDA upload initialized the complete extent.
        // SAFETY: validate_dense matched the byte count to the dense layout and rejected BigInteger and
        // noncanonical FP4 input; every remaining dtype accepts any bit pattern, and each Allocation::copy
        // writes or enqueues the complete extent on the target owner.
        Self::from_storage(unsafe { Storage::initialized(dtype, allocation) }, layout, 0)
    }

    /// Copy logical values into row-major little-endian bytes, excluding unrelated
    /// view storage. Device readback synchronizes; byte IO does not record derivatives.
    /// Expansions encode their raw F32/F64 limbs in order, without normalization.
    pub async fn to_le_bytes(&self) -> Result<Vec<u8>> {
        if matches!(self.dtype(), DType::BigInteger { .. } | DType::UBigInteger { .. }) {
            return Err(TensorError::UnsupportedOperation {
                operation: "byte export",
                dtype: self.dtype(),
            }
            .into());
        }
        crate::capture::host_read()?;
        let host = self.detach().to_device(&Device::Cpu).await?;
        let data = host.storage().read()?;
        let source = data.cpu("to_le_bytes")?;
        let width = self.dtype().size_in_bytes();
        let count = self
            .numel()
            .checked_mul(width)
            .ok_or(TensorError::Layout(crate::LayoutError::ArithmeticOverflow))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(count)
            .map_err(|_| TensorError::Layout(crate::LayoutError::AllocationFailed))?;
        // Published Storage guarantees every byte is initialized. Never extend a
        // typed slice beyond the view's checked logical indices.
        // SAFETY: u8 has size and alignment one, published Storage is fully initialized under the
        // Storage::initialized contract, and the held `data` read guard excludes writers while `source` lives.
        let source = unsafe { source.slice::<u8>() };
        if host.layout().is_contiguous() {
            let start = host.start_offset() * width;
            bytes.extend_from_slice(&source[start..start + count]);
        } else {
            for i in 0..host.numel() {
                let start = (host.start_offset() + crate::tensor_mut::logical_offset(host.layout(), i)) * width;
                bytes.extend_from_slice(&source[start..start + width]);
            }
        }
        if cfg!(target_endian = "big") {
            for value in bytes.chunks_exact_mut(component_width(self.dtype())) {
                value.reverse();
            }
        }
        Ok(bytes)
    }
}

pub(crate) fn validate_dense(bytes: &[u8], dtype: DType, dims: &[usize]) -> Result<DynLayout> {
    if matches!(dtype, DType::BigInteger { .. } | DType::UBigInteger { .. }) {
        return Err(TensorError::UnsupportedOperation {
            operation: "byte import",
            dtype,
        }
        .into());
    }
    let layout = DynLayout::contiguous(dims).map_err(TensorError::from)?;
    let count = dtype
        .storage_bytes(layout.numel())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(TensorError::Layout(crate::LayoutError::ArithmeticOverflow))?;
    ensure!(
        bytes.len() == count,
        "byte extent mismatch: expected {count}, got {}",
        bytes.len()
    );
    if dtype == DType::F4E2M1FN {
        ensure!(bytes.iter().all(|&b| b < 16), "noncanonical padded FP4 encoding");
    }
    Ok(layout)
}
pub(crate) fn component_width(dtype: DType) -> usize {
    match dtype {
        DType::FloatExpansion32 { .. } | DType::BigDecimal { .. } => 4,
        DType::FloatExpansion64 { .. } => 8,
        _ => dtype.size_in_bytes(),
    }
}
pub(crate) fn native_bytes(bytes: &[u8], width: usize) -> std::borrow::Cow<'_, [u8]> {
    if cfg!(target_endian = "little") || width == 1 {
        return std::borrow::Cow::Borrowed(bytes);
    }
    let mut native = bytes.to_vec();
    for value in native.chunks_exact_mut(width) {
        value.reverse();
    }
    std::borrow::Cow::Owned(native)
}
