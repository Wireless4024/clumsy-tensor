//! Owned, checked byte IO; file containers remain outside the tensor runtime.
//! Little-endian, logical row-major values, with no typed references into file bytes.
//! Use [`crate::quantized::encoded_bytes`] for physical encoded blocks and
//! [`Tensor::reinterpret`] to change a view without serializing it.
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
#[cfg(feature = "dynamic")]
use futures_util::FutureExt;

/// Expand UE8M0 codes from the first quarter of `bytes` into little-endian F32
/// scales filling the entire slice. Reverse traversal preserves unread codes
/// without a second buffer. Discard partial output on error.
pub fn expand_ue8m0_scales(bytes: &mut [u8]) -> Result<()> {
    ensure!(bytes.len().is_multiple_of(4), "UE8M0 scale destination extent mismatch");
    for index in (0..bytes.len() / 4).rev() {
        let scale = clumsy_compute::F8E8M0FNU::from_bits(bytes[index]);
        ensure!(scale.is_finite(), "FP8 UE8M0 scale must be finite");
        bytes[4 * index..4 * index + 4].copy_from_slice(&scale.to_f32().to_le_bytes());
    }
    Ok(())
}

/// Decode exact row-major little-endian scalar bytes into owned storage.
/// No conversion, padding, graph, or borrowed file owner is implied. FP4 uses
/// this runtime's one-byte scalar representation, NOT packed checkpoint FP4.
/// Complex values encode each component separately, real first, then imaginary.
/// Expansions encode their raw F32/F64 limbs in order, without normalization.
/// Decimals encode signed coefficient U32 words followed by the I32 scale.
pub async fn from_le_bytes(bytes: &[u8], dtype: DType, dims: &[usize], device: &Device) -> Result<Tensor> {
    let layout = validate_dense(bytes, dtype, dims)?;
    let native = native_bytes(bytes, component_width(dtype));
    let allocation = match device {
        Device::Cpu => Allocation::Cpu(CpuAllocation::copy(&native, 8)?),
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => Allocation::Cuda(crate::CudaAllocation::copy_async(&native, device).await?),
        #[cfg(feature = "hip")]
        Device::Hip(device) => Allocation::Hip(crate::HipAllocation::copy_async(&native, device).await?),
        #[cfg(feature = "dynamic")]
        Device::Dynamic(device) => Allocation::Dynamic(
            crate::storage::DynamicAllocation::copy(crate::StorageFormat::Dense(dtype), &native, device)
                .boxed_local()
                .await?,
        ),
    };
    // SAFETY: validate_dense matched the byte count to the dense layout and rejected BigInteger and
    // noncanonical FP4 input; every remaining dtype accepts any bit pattern. The CPU copy wrote the
    // complete extent, and a device's upload of it had completed when its copy returned.
    Tensor::from_storage(unsafe { Storage::initialized(dtype, allocation) }, layout, 0)
}

/// Copy dense logical values into row-major little-endian bytes, excluding unrelated
/// view storage. Device readback synchronizes; byte IO does not record derivatives.
/// Component order and encoding match [`from_le_bytes`].
pub async fn to_le_bytes(input: &Tensor) -> Result<Vec<u8>> {
    read_le_bytes(input, Vec::new()).await
}

/// [`to_le_bytes`] in the room of `room`: what it held is discarded, and its
/// allocation is the one returned when it holds the bytes of `input`.
///
/// A contiguous value a card holds, longer than a staging slot, is read
/// straight into that room. New memory gets its frames during the read, which
/// is most of what such a read then costs, so a caller that reads values of one
/// size again and again gives the buffer of the read before back to the next.
/// The room is not given back when the read fails.
pub async fn read_le_bytes(input: &Tensor, room: Vec<u8>) -> Result<Vec<u8>> {
    if matches!(input.dtype(), DType::BigInteger { .. } | DType::UBigInteger { .. }) {
        return Err(TensorError::UnsupportedOperation {
            operation: "byte export",
            dtype: input.dtype(),
        }
        .into());
    }
    crate::capture::host_read()?;
    let width = input.dtype().size_in_bytes();
    let count = input
        .numel()
        .checked_mul(width)
        .ok_or(TensorError::Layout(crate::LayoutError::ArithmeticOverflow))?;
    let mut bytes = room;
    bytes.clear();
    bytes
        .try_reserve_exact(count)
        .map_err(|_| TensorError::Layout(crate::LayoutError::AllocationFailed))?;
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let (mut bytes, read) = read_card(input, width, count, bytes).await?;
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    let read = false;
    if !read {
        let host = input.detach().to_device(&Device::Cpu).await?;
        let data = host.storage().read()?;
        let source = data.cpu("to_le_bytes")?;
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
    }
    if cfg!(target_endian = "big") {
        for value in bytes.chunks_exact_mut(component_width(input.dtype())) {
            value.reverse();
        }
    }
    Ok(bytes)
}

/// Read the `count` logical bytes of a contiguous view that a card holds into
/// `room`, which holds that many, and say whether it did: the buffer returned
/// holds exactly those bytes when it says so, and is `room` untouched when not.
/// No host tensor is built on the way: the bytes land once, where the caller
/// keeps them.
// The read guard excludes aliased writes through the read. Completion owns its
// buffers and does not borrow this storage cell again.
#[cfg(any(feature = "cuda", feature = "hip"))]
#[allow(clippy::await_holding_refcell_ref)]
async fn read_card(input: &Tensor, width: usize, count: usize, room: Vec<u8>) -> Result<(Vec<u8>, bool)> {
    if count == 0 || !input.layout().is_contiguous() {
        return Ok((room, false));
    }
    let start = input
        .start_offset()
        .checked_mul(width)
        .ok_or(TensorError::Layout(crate::LayoutError::ArithmeticOverflow))?;
    let data = input.storage().read()?;
    if matches!(&*data, Allocation::Cpu(_)) {
        return Ok((room, false));
    }
    // A captured forward refuses this read as it refuses the transfer to the host
    // that a view which is not contiguous takes.
    crate::capture::reject("cross-device transfer inside captured forward")?;
    // SAFETY: published Storage is fully initialized on its owner stream, and
    // the held read guard excludes writers.
    let bytes = unsafe {
        match &*data {
            #[cfg(feature = "cuda")]
            Allocation::Cuda(value) => value.read_into(start, count, room).await?,
            #[cfg(feature = "hip")]
            Allocation::Hip(value) => value.read_into(start, count, room).await?,
            _ => return Ok((room, false)),
        }
    };
    Ok((bytes, true))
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
        DType::C64 | DType::FloatExpansion32 { .. } | DType::BigDecimal { .. } | DType::ComplexDecimal { .. } => 4,
        DType::C128 | DType::FloatExpansion64 { .. } => 8,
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
