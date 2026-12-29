//! A tensor as the source of one transfer over a gang's route, and as the landing of one.
//!
//! A route moves a transfer in chunks, each in a slot of memory it keeps for as long as it
//! stands. A payload whose bytes are its storage read in order is read chunk by chunk from
//! where the tensor is into those slots, and its landing writes each chunk from the slot it
//! crossed in to where the tensor will be: the payload passes through no host buffer of its
//! own. Each GPU backend registers the lane's mappings once, on first use by any of its owners.
//!
//! Where the two ends of a route lend each other memory of their cards, a chunk whose source
//! and landing both lie on those cards crosses in that memory, and through no host memory at
//! all: the sender's card copies it into what the receiver lent, and the receiver's card
//! copies it out. Every other chunk of such a route crosses in a slot as before, and so
//! does a chunk shorter than the build sends through the memory of a card
//! (`clumsy.mesh.card.min_chunk_bytes`, 1 MiB unless it is set).
//!
//! A tensor of a slot or more that lands on such a card is not copied out: its card lends
//! the memory the tensor will be in, a [block](crate::pool::card::Blocks), and the sender's
//! card writes the chunks there, each at its offset.
//!
//! Every other payload crosses as [`crate::bytes::to_le_bytes`] gives it and lands through
//! [`crate::bytes::from_le_bytes`], which is the same bytes in the same order: the two ends
//! of a transfer choose for themselves.

use std::{
    io,
    rc::Rc,
};

use anyhow::Context as _;

use clumsy_runtime::{
    buf::ReadBuffer,
    gang::{
        Chunk,
        Crossed,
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

/// The memory of the card `device` that the chunks of `lane` may cross in: what the two ends
/// of its route lent each other, when this end named `device` as the card it runs on.
#[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
fn twins(lane: &Lane, device: DeviceRef<'_>) -> Option<Rc<crate::pool::card::CardSlots>> {
    let card = lane.card::<crate::pool::card::CardSlots>()?;
    card.device().as_ref().same_device(&device).then_some(card)
}

/// The blocks of the card `device` that `lane` lends for the tensors that land from it.
#[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
fn blocks(lane: &Lane, device: &Device) -> Result<Rc<crate::pool::card::Blocks>> {
    lane.kept(
        |kept: &crate::pool::card::Blocks| kept.device().same_device(device),
        || crate::pool::card::Blocks::over(lane.gone(), device),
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

    #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
    async fn fill_card(&self, lane: &Lane, offset: usize, number: usize, length: usize) -> io::Result<bool> {
        if crate::pool::card::short(length) {
            return Ok(false);
        }
        let Some(card) = twins(lane, self.bytes.device()) else {
            return Ok(false);
        };
        let filled = async { card.fill(number, &self.bytes.slice(offset..offset + length)?).await };
        filled.await.map(|()| true).map_err(io::Error::other)
    }

    #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
    async fn fill_block(&self, lane: &Lane, offset: usize, number: u32, length: usize) -> io::Result<bool> {
        if crate::pool::card::short(length) {
            return Ok(false);
        }
        let block = lane.block::<crate::pool::card::CardSlots>(number);
        let Some(block) = block.filter(|block| block.device().as_ref().same_device(&self.bytes.device())) else {
            return Ok(false);
        };
        let filled = async { block.fill_at(offset, &self.bytes.slice(offset..offset + length)?).await };
        filled.await.map(|()| true).map_err(io::Error::other)
    }
}

/// A tensor that a transfer lands in where it will be, chunk by chunk from where they
/// crossed. Nothing writes its memory before the chunks do, so nothing reads it until all of
/// them have landed: [`landed`](Self::landed) hands out no tensor before.
///
/// Its memory is taken when the route says where the chunks may cross: a block that the
/// lane lends, which the peer's card writes, or memory of its device's own.
pub(super) struct Incoming {
    dtype: DType,
    dims: Box<[usize]>,
    device: Device,
    target: Option<TensorMut>,
    /// The block the tensor is in, when its lane lent one, and whose it is.
    #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
    lent: Option<(Rc<crate::pool::card::Blocks>, u32)>,
    bytes: usize,
    /// The bytes that have not landed yet.
    missing: usize,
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
        Ok(Some(Self {
            dtype,
            dims: dims.into(),
            device: device.clone(),
            target: None,
            #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
            lent: None,
            bytes,
            missing: bytes,
        }))
    }

    /// The tensor the chunks land in, in memory of its device's own unless a block was lent
    /// for it.
    fn target(&mut self) -> Result<&TensorMut> {
        if self.target.is_none() {
            // SAFETY: this landing reads none of the storage, writes each chunk through a
            // range of its own and hands the tensor out only once no byte is missing. Any
            // bytes of its extent are a value of a plain element type.
            let storage = unsafe { crate::pool::unwritten(self.dtype, self.bytes, self.device.as_ref())? };
            self.target = Some(TensorMut::from_storage(storage, &self.dims)?);
        }
        Ok(self.target.as_ref().expect("a target that was just made"))
    }

    /// The block of `lane` that this tensor lands in, taken as its memory, or `None` where
    /// the lane lends none for it. An error is what earlier work on the card left to report.
    #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
    fn lend(&mut self, lane: &Lane) -> Result<Option<clumsy_runtime::gang::Block>> {
        let blocks = blocks(lane, &self.device)?;
        // SAFETY: as in `target`. What the peer's card writes into the block are chunks of
        // this transfer, and every byte the route does not say crossed there is written
        // through a range.
        let Some((block, storage)) = (unsafe { blocks.take(self.dtype, self.bytes)? }) else {
            return Ok(None);
        };
        // Dropping the storage on an error gives the block back as one nothing landed in.
        self.target = Some(TensorMut::from_storage(storage, &self.dims)?);
        self.lent = Some((blocks, block.number));
        Ok(Some(block))
    }

    /// The tensor that landed. An error while a byte of it has not.
    pub(super) fn landed(self) -> Result<Tensor> {
        anyhow::ensure!(self.missing == 0, "{} bytes of a landing have not landed", self.missing);
        let target = self.target.context("a landing of some bytes was handed no chunk")?;
        // Only now does the block hold a value, which its lane may lend for another.
        #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
        if let Some((blocks, number)) = &self.lent {
            blocks.finished(*number);
        }
        Ok(target.into_tensor())
    }
}

impl Landing for Incoming {
    #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
    fn on_card(&self, lane: &Lane) -> bool {
        twins(lane, self.device.as_ref()).is_some()
    }

    /// A tensor of a slot or more lands in a block of its card. A card that cannot lend one
    /// is no end of the transfer, which then lands as a shorter tensor does. What earlier
    /// work on the card left to report ends the transfer, as it does at the first chunk of
    /// one that lands in memory of its own.
    #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
    fn block(&mut self, lane: &Lane) -> io::Result<Option<clumsy_runtime::gang::Block>> {
        if self.target.is_some() || self.bytes < lane.slots().slot_bytes() {
            return Ok(None);
        }
        self.lend(lane).map_err(io::Error::other)
    }

    async fn land(&mut self, lane: &Lane, offset: usize, chunk: Chunk<'_>) -> io::Result<()> {
        let length = chunk.len();
        #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
        let lent = self.lent.is_some();
        #[cfg(not(all(target_os = "linux", any(feature = "cuda", feature = "hip"))))]
        let lent = false;
        let landed = async {
            let target = self.target()?;
            let device = target.as_tensor().device();
            // SAFETY: the chunks of a transfer are disjoint ranges of this private dense
            // allocation, whose element type takes any bytes as a value, and the tensor is
            // published only once all of them have landed.
            let range = || unsafe { target.lease_write_bytes(offset..offset + length) };
            match chunk.crossed().await? {
                Crossed::Slot(slot) => {
                    let staging = staging(lane, device)?;
                    staging.upload_slot(staging.lend(slot)?, range()?).await
                }
                // The slot is kept until this card has copied the chunk out of its twin: the
                // peer writes neither before.
                #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
                Crossed::Card(slot) => {
                    let twin = lane.number(&slot).zip(twins(lane, device));
                    let (number, card) =
                        twin.context("a chunk crossed in memory of a card that this landing is not on")?;
                    card.land(number, range()?).await
                }
                #[cfg(not(all(target_os = "linux", any(feature = "cuda", feature = "hip"))))]
                Crossed::Card(_) => anyhow::bail!("a chunk crossed in memory of a card, and this build reaches none"),
                // The peer's card wrote the chunk where it stays.
                Crossed::Block => {
                    anyhow::ensure!(lent, "a chunk crossed in a block, and this landing lent none");
                    Ok(())
                }
            }
        };
        landed.await.map_err(io::Error::other)?;
        let missing = self.missing.checked_sub(length);
        self.missing = missing.ok_or_else(|| io::Error::other("a landing was handed more bytes than it holds"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_landing_hands_out_no_tensor_while_bytes_are_missing() {
        let room = Incoming::room(16, DType::F32, &[4], &Device::Cpu);
        let Ok(Some(room)) = room else {
            panic!("a plain value lands in room of its own on the CPU");
        };
        assert!(room.landed().is_err());
    }
}
