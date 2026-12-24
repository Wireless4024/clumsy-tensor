//! A tensor as the source of one transfer over a gang's route, and as the landing of one.
//!
//! A route moves a transfer in chunks, each in a slot of memory it keeps for as long as it
//! stands. A payload whose bytes are its storage read in order is read chunk by chunk from
//! where the tensor is into those slots, and its landing writes each chunk from the slot it
//! crossed in to where the tensor will be: the payload passes through no host buffer of its
//! own. A card registers the slots of a lane once, with the first chunk it moves there.
//!
//! Every other payload crosses as [`crate::bytes::to_le_bytes`] gives it and lands through
//! [`crate::bytes::from_le_bytes`], which is the same bytes in the same order: the two ends
//! of a transfer choose for themselves.

use std::{
    io,
    rc::Rc,
};

use clumsy_runtime::{
    buf::ReadBuffer,
    gang::{
        Chunk,
        Landing,
        Lane,
        Source,
    },
};

use crate::{
    DType,
    Device,
    DeviceRef,
    HostBuffers,
    ReadRange,
    Result,
    StorageFormat,
    Tensor,
    TensorError,
    TensorMut,
    UploadStream,
    bytes::component_width,
    tensor::reinterpret::alignment,
};

/// The host side of the transfers between `device` and the slots of `lane`, set up once
/// for the two.
fn staging(lane: &Lane, device: DeviceRef<'_>) -> Result<Rc<HostBuffers>> {
    lane.kept(
        |kept: &HostBuffers| kept.device().same_device(&device),
        || HostBuffers::over(&UploadStream::new(device.to_owned(), true)?, lane.slots().clone()),
    )
}

/// Whether the dense little-endian bytes of a value of `dtype` are its storage as it is, and
/// any bytes of that extent are such a value: what a source may read as it lies and a
/// landing may write as it comes.
fn plain(dtype: DType) -> bool {
    alignment(dtype).is_some() && (cfg!(target_endian = "little") || component_width(dtype) == 1)
}

/// The bytes of a tensor as [`crate::bytes::to_le_bytes`] gives them, read where the tensor
/// is. The value cannot change while this stands.
pub(super) struct Outgoing {
    bytes: ReadRange,
}

impl Outgoing {
    /// The source of `payload`, or `None` when its bytes are not its storage read in order:
    /// a view that is not contiguous, storage that is not dense, a value whose bytes are
    /// checked or reordered on the way, a value of no bytes, and a backend that leases no
    /// range.
    pub(super) fn of(payload: &Tensor) -> Result<Option<Self>> {
        let dtype = payload.dtype();
        let held = match payload.device() {
            DeviceRef::Cpu => true,
            #[cfg(feature = "cuda")]
            DeviceRef::Cuda(_) => true,
            #[cfg(feature = "hip")]
            DeviceRef::Hip(_) => true,
            #[cfg(feature = "dynamic")]
            DeviceRef::Dynamic(_) => false,
        };
        let dense = matches!(payload.storage().format(), StorageFormat::Dense(_));
        if !held || !dense || !plain(dtype) || !payload.layout().is_contiguous() {
            return Ok(None);
        }
        crate::capture::host_read()?;
        let count = payload
            .numel()
            .checked_mul(dtype.size_in_bytes())
            .ok_or(TensorError::Layout(crate::LayoutError::ArithmeticOverflow))?;
        if count == 0 {
            return Ok(None);
        }
        let bytes = payload.detach().lease_read_bytes(core::slice::from_ref(&(0..count)))?;
        Ok(Some(Self { bytes }))
    }
}

impl Source for Outgoing {
    fn bytes(&self) -> usize {
        self.bytes.len()
    }

    async fn fill(&self, lane: &Lane, offset: usize, slot: ReadBuffer) -> io::Result<ReadBuffer> {
        let filled = async {
            let chunk = self.bytes.slice(offset..offset + slot.len())?;
            let staging = staging(lane, self.bytes.device())?;
            let slot = staging.download_into(staging.lend(slot)?, &chunk).await?;
            Ok::<_, anyhow::Error>(slot.into_buffer())
        };
        filled.await.map_err(io::Error::other)
    }
}

/// A tensor that a transfer lands in where it will be, chunk by chunk from the slots they
/// cross in.
pub(super) struct Incoming {
    target: TensorMut,
}

impl Incoming {
    /// Room on `device` for a payload of `bytes` bytes that is a value of `dtype` and
    /// `dims`, or `None` where a payload lands through host memory of its own: a value
    /// whose bytes are checked or reordered on the way or that has none, and a backend that
    /// leases no range.
    pub(super) fn room(bytes: usize, dtype: DType, dims: &[usize], device: &Device) -> Result<Option<Self>> {
        if !plain(dtype) || bytes == 0 {
            return Ok(None);
        }
        #[cfg(feature = "dynamic")]
        if matches!(device, Device::Dynamic(_)) {
            return Ok(None);
        }
        // SAFETY: any bytes of its extent are a value of a plain element type, zero ones too.
        let storage = unsafe { crate::pool::zeroed(dtype, bytes, device.as_ref())? };
        let target = TensorMut::from_storage(storage, dims)?;
        Ok(Some(Self { target }))
    }

    /// The tensor that landed, once every chunk has.
    pub(super) fn landed(self) -> Tensor {
        self.target.into_tensor()
    }
}

impl Landing for Incoming {
    async fn land(&mut self, lane: &Lane, offset: usize, chunk: Chunk<'_>) -> io::Result<()> {
        let landed = async {
            // SAFETY: the chunks of a transfer are disjoint ranges of this private dense
            // allocation, whose element type takes any bytes as a value, and the tensor is
            // published only once all of them have landed.
            let range = unsafe { self.target.lease_write_bytes(offset..offset + chunk.len())? };
            let staging = staging(lane, self.target.as_tensor().device())?;
            let slot = staging.lend(chunk.slot().await?)?;
            staging.upload_slot(slot, range).await
        };
        landed.await.map_err(io::Error::other)
    }
}
