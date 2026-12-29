//! Checked host writes into existing Tensor allocations.
use crate::storage::{
    Allocation,
    CpuAllocation,
};
use crate::{
    Device,
    Result,
    Tensor,
    TensorElement,
    TensorError,
    TensorMut,
};
use anyhow::ensure;
use clumsy_compute::memory::Global;
use clumsy_kernels::data::upload_many::{
    ALIGNMENT,
    HEADER_BYTES,
    REGION_BYTES,
    UploadManyArgs,
    clumsy_upload_many,
};
use core::mem::MaybeUninit;

#[cfg(any(feature = "cuda", feature = "hip"))]
mod native;
#[cfg(all(test, any(feature = "cuda", feature = "hip")))]
pub(crate) use native::tests::delay;

/// One typed host slice and its existing, whole-allocation destination.
/// Different descriptors may have different scalar types. Construction checks
/// dtype and element count; submission checks all owners, aliases and write
/// grants before changing any values. The source and mutable handle are borrowed
/// until the batch future completes or is dropped.
pub struct Upload<'a> {
    destination: &'a mut TensorMut,
    bytes: &'a [u8],
}

impl<'a> Upload<'a> {
    pub fn new<T: TensorElement>(destination: &'a mut TensorMut, values: &'a [T]) -> Result<Self> {
        if destination.dtype() != T::DTYPE {
            return Err(TensorError::DType {
                expected: destination.dtype(),
                actual: T::DTYPE,
            }
            .into());
        }
        if destination.numel() != values.len() {
            return Err(TensorError::ElementCount {
                expected: destination.numel(),
                actual: values.len(),
            }
            .into());
        }
        // SAFETY: TensorElement is initialized and padding-free, and this byte
        // view covers exactly the borrowed scalar slice without changing it.
        let bytes = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) };
        Ok(Self { destination, bytes })
    }

    // The exclusive storage grant covers completion and cancellation. Neither
    // the native transfer nor the provider completion reborrows this cell.
    #[allow(clippy::await_holding_refcell_ref)]
    pub(crate) async fn write(self) -> Result<()> {
        crate::capture::reject("TensorMut::set_slice mutation")?;
        let owner = self.destination.to_tensor();
        let mut allocation = self.destination.storage().write()?;
        write_bytes(&mut allocation, owner, self.bytes).await
    }
}

/// Complete several host writes into disjoint existing allocations on one
/// execution owner. Destination identities, shapes and tracked-leaf roles stay
/// unchanged. The borrowed sources may be reused after successful completion.
///
/// CPU and native backends share the compact scatter body. CUDA/HIP batches use
/// one staged packet upload plus one scatter launch; its header and descriptors
/// carry U32 byte offsets/lengths and each payload starts at a 16-byte boundary.
/// Empty batches do no transfer. A single nonempty destination, a packet beyond
/// the U32 domain, or a dynamic provider uses ordinary joined asynchronous writes.
///
/// Cooperative GPU completion lets other futures run while the copies execute.
/// A configured blocking owner retains that policy. Dropping a submitted native
/// future drains work before releasing its staging and destination permissions;
/// forgetting it retains those owners. Runtime errors or cancellation can leave
/// changed values; this API does not roll back a batch. Structural validation
/// errors occur before the first write. Mutation is outside graph capture.
///
/// ```
/// use clumsy_tensor::{TensorMut, Upload, upload_many};
/// # clumsy_tensor::block_on(async {
/// let mut indices = TensorMut::from_slice(&[0u32; 3], &[3])?;
/// let mut weights = TensorMut::from_slice(&[0f32; 2], &[2])?;
/// upload_many(&mut [
///     Upload::new(&mut indices, &[2u32, 0, 1])?,
///     Upload::new(&mut weights, &[0.25f32, 0.75])?,
/// ]).await?;
/// # Ok::<(), clumsy_tensor::Error>(())
/// # })?;
/// # Ok::<(), clumsy_tensor::Error>(())
/// ```
pub async fn upload_many(uploads: &mut [Upload<'_>]) -> Result<()> {
    crate::capture::reject("upload_many mutation")?;
    let Some(first) = uploads.first() else { return Ok(()) };
    let device = first.destination.device().to_owned();
    for (i, upload) in uploads.iter().enumerate() {
        ensure!(
            upload.destination.device().same_device(&device.as_ref()),
            "upload destinations belong to different execution owners"
        );
        if uploads[..i]
            .iter()
            .any(|other| upload.destination.shares_storage(other.destination))
        {
            return Err(TensorError::AliasedMutation.into());
        }
    }
    // Acquire every storage grant before a CPU copy or native submission. A
    // failure in a later destination cannot leave earlier destinations changed.
    let mut allocations = uploads
        .iter()
        .map(|u| u.destination.storage().write())
        .collect::<Result<Box<[_]>>>()?;
    let sources = uploads
        .iter()
        .filter(|u| !u.bytes.is_empty())
        .map(|u| u.bytes)
        .collect::<Box<[_]>>();
    if sources.is_empty() {
        return Ok(());
    }
    let layout = PacketLayout::new(sources.iter().map(|bytes| bytes.len()));
    #[cfg(feature = "dynamic")]
    let provider = matches!(device, Device::Dynamic(_));
    #[cfg(not(feature = "dynamic"))]
    let provider = false;
    if sources.len() == 1 || layout.is_none() || provider {
        futures_util::future::try_join_all(
            uploads
                .iter()
                .zip(allocations.iter_mut())
                .map(|(upload, allocation)| write_bytes(allocation, upload.destination.to_tensor(), upload.bytes)),
        )
        .await?;
        return Ok(());
    }
    let layout = layout.expect("compact layout checked");
    match &device {
        Device::Cpu => {
            let destinations = uploads
                .iter()
                .zip(allocations.iter_mut())
                .filter(|(u, _)| !u.bytes.is_empty())
                .map(|(_, allocation)| Ok(allocation.cpu_mut("upload_many")?.as_mut_ptr() as u64))
                .collect::<Result<Box<[_]>>>()?;
            let mut packet = CpuAllocation::new(layout.bytes, ALIGNMENT as usize)?;
            // SAFETY: this fresh allocation has exactly layout.bytes writable
            // bytes. encode initializes all of them before the shared entry reads.
            let bytes = unsafe { core::slice::from_raw_parts_mut(packet.as_mut_ptr().cast(), layout.bytes) };
            layout.encode(bytes, &sources, &destinations);
            // SAFETY: the checked packet is aligned and fully initialized;
            // exclusive guards cover disjoint destinations through this one CPU
            // invocation, and source/destination extents match their descriptors.
            unsafe {
                clumsy_upload_many::TYPED.dispatch(UploadManyArgs {
                    packet: Global::new(packet.as_ptr()),
                })
            };
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => {
            let leases = uploads
                .iter()
                .zip(allocations.iter())
                .filter(|(u, _)| !u.bytes.is_empty())
                .map(|(upload, allocation)| {
                    let Allocation::Cuda(data) = &**allocation else {
                        unreachable!("validated common owner")
                    };
                    let buffer = data.data.as_ref().expect("nonempty allocation");
                    Ok(buffer
                        .lease_write(0..upload.bytes.len())?
                        .keep_alive(upload.destination.to_tensor()))
                })
                .collect::<Result<Box<[_]>>>()?;
            native::scatter(
                device.stream(),
                device.modules(),
                device.staging_pool(layout.bytes)?,
                layout,
                &sources,
                leases,
            )
            .await
        }
        #[cfg(feature = "hip")]
        Device::Hip(device) => {
            let leases = uploads
                .iter()
                .zip(allocations.iter())
                .filter(|(u, _)| !u.bytes.is_empty())
                .map(|(upload, allocation)| {
                    let Allocation::Hip(data) = &**allocation else {
                        unreachable!("validated common owner")
                    };
                    let buffer = data.data.as_ref().expect("nonempty allocation");
                    Ok(buffer
                        .lease_write(0..upload.bytes.len())?
                        .keep_alive(upload.destination.to_tensor()))
                })
                .collect::<Result<Box<[_]>>>()?;
            native::scatter(
                device.stream(),
                device.modules(),
                device.staging_pool(layout.bytes)?,
                layout,
                &sources,
                leases,
            )
            .await
        }
        #[cfg(feature = "dynamic")]
        Device::Dynamic(_) => unreachable!("provider uses joined writes"),
    }
}

async fn write_bytes(allocation: &mut Allocation, owner: Tensor, bytes: &[u8]) -> Result<()> {
    ensure!(allocation.num_bytes() == bytes.len(), "host upload extent mismatch");
    if bytes.is_empty() {
        return Ok(());
    }
    match allocation {
        Allocation::Cpu(data) => {
            // SAFETY: the caller's exclusive storage guard covers exactly these
            // initialized byte values. A source borrow of this storage would
            // have prevented that guard, so the extents do not overlap.
            unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), data.as_mut_ptr(), bytes.len()) };
            drop(owner);
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Allocation::Cuda(data) => {
            let buffer = data.data.as_ref().expect("nonempty allocation");
            drop(native::write(buffer, owner, bytes, data.device.staging_pool(bytes.len())?)?.await?);
            Ok(())
        }
        #[cfg(feature = "hip")]
        Allocation::Hip(data) => {
            let buffer = data.data.as_ref().expect("nonempty allocation");
            drop(native::write(buffer, owner, bytes, data.device.staging_pool(bytes.len())?)?.await?);
            Ok(())
        }
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(data) => {
            // SAFETY: the storage grant is exclusive through completion/cancel.
            // The provider owns staging and its cancellation proof; retain the
            // logical owner too so forgetting this future cannot recycle it.
            let result = unsafe { data.write(bytes).await };
            drop(owner);
            result
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PacketLayout {
    regions: u32,
    bytes: usize,
}
impl PacketLayout {
    // One DATA workgroup per descriptor. Bound long copies to 16 rounds of
    // 256 aligned 16-byte transfers without growing any packet that fits
    // a 64 KiB staging slot. A split adds a descriptor, not another upload.
    const REGION_LIMIT: u32 = 64 * 1024;

    fn new(lengths: impl Iterator<Item = usize>) -> Option<Self> {
        let mut regions = 0u32;
        let mut bytes = HEADER_BYTES;
        let mut splits = 0;
        for len in lengths {
            let len = u32::try_from(len).ok()?;
            let padded = len.checked_add(ALIGNMENT - 1)? & !(ALIGNMENT - 1);
            bytes = bytes.checked_add(REGION_BYTES)?.checked_add(padded)?;
            regions += 1;
            splits += len.saturating_sub(1) / Self::REGION_LIMIT;
        }
        // A valid compact packet near the address limit must still fit.
        // If the extra descriptors don't fit, keep one per destination.
        let room = (u32::MAX as usize)
            .min(isize::MAX as usize)
            .checked_sub(bytes as usize)?;
        if splits as usize <= room / REGION_BYTES as usize {
            regions += splits;
            bytes += splits * REGION_BYTES;
        }
        Some(Self {
            regions,
            bytes: bytes as usize,
        })
    }

    fn encode(self, packet: &mut [MaybeUninit<u8>], sources: &[&[u8]], destinations: &[u64]) {
        assert_eq!(packet.len(), self.bytes);
        assert_eq!(sources.len(), destinations.len());
        packet[..8].write_copy_of_slice(&u64::from(self.regions).to_le_bytes());
        packet[8..HEADER_BYTES as usize].fill(MaybeUninit::new(0));
        let limit = if self.regions as usize > sources.len() {
            Self::REGION_LIMIT as usize
        } else {
            self.bytes
        };
        let mut at = HEADER_BYTES as usize;
        let payload = at + self.regions as usize * REGION_BYTES as usize;
        let mut offset = payload;
        for (&source, &destination) in sources.iter().zip(destinations) {
            for start in (0..source.len()).step_by(limit) {
                let len = (source.len() - start).min(limit);
                packet[at..at + 4].write_copy_of_slice(&((offset + start) as u32).to_le_bytes());
                packet[at + 4..at + 8].write_copy_of_slice(&(len as u32).to_le_bytes());
                packet[at + 8..at + 16].write_copy_of_slice(&(destination + start as u64).to_le_bytes());
                at += REGION_BYTES as usize;
            }
            let end = offset + source.len();
            packet[offset..end].write_copy_of_slice(source);
            let next = offset + ((source.len() + ALIGNMENT as usize - 1) & !(ALIGNMENT as usize - 1));
            // Every packet byte is initialized once: only the reserved header
            // and these alignment gaps lack a header, descriptor or payload write.
            packet[end..next].fill(MaybeUninit::new(0));
            offset = next;
        }
        assert_eq!(at, payload);
        debug_assert_eq!(offset, self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn long_uploads_share_work_without_losing_compact_packets_at_the_address_limit() {
        let chunk = PacketLayout::REGION_LIMIT as usize;
        let layout = PacketLayout::new([chunk, 2 * chunk + 3].into_iter()).unwrap();
        assert_eq!(layout.regions, 4);
        assert_eq!(layout.bytes, 16 + 4 * 16 + 3 * chunk + 16);

        // The largest aligned packet still fits with just the original descriptors.
        let bytes = (u32::MAX as usize).min(isize::MAX as usize) & !15;
        let layout = PacketLayout::new([bytes - 64, 16].into_iter()).unwrap();
        assert_eq!(layout, PacketLayout { regions: 2, bytes });
    }

    #[test]
    fn compact_layout_checks_padding_and_u32_domain() {
        assert_eq!(
            PacketLayout::new([1, 16, 17].into_iter()),
            Some(PacketLayout { regions: 3, bytes: 128 })
        );
        assert!(PacketLayout::new([u32::MAX as usize].into_iter()).is_none());
        assert!(PacketLayout::new([u32::MAX as usize - 31, 1].into_iter()).is_none());
        assert!(PacketLayout::new([usize::MAX].into_iter()).is_none());
        let sources: [&[u8]; 3] = [&[1], &[2; 16], &[3; 17]];
        let layout = PacketLayout::new(sources.iter().map(|v| v.len())).unwrap();
        let mut packet = vec![MaybeUninit::new(0xa5); layout.bytes];
        layout.encode(&mut packet, &sources, &[0x100, 0x200, 0x300]);
        // SAFETY: the sentinel buffer started initialized and encode only writes values.
        let packet = unsafe { packet.assume_init_ref() };
        assert_eq!(&packet[..8], &3u64.to_le_bytes());
        for (i, (offset, len, destination)) in [(64u32, 1u32, 0x100u64), (80, 16, 0x200), (96, 17, 0x300)]
            .into_iter()
            .enumerate()
        {
            let at = HEADER_BYTES as usize + i * REGION_BYTES as usize;
            assert_eq!(&packet[at..at + 4], &offset.to_le_bytes());
            assert_eq!(&packet[at + 4..at + 8], &len.to_le_bytes());
            assert_eq!(&packet[at + 8..at + 16], &destination.to_le_bytes());
        }
        assert_eq!(&packet[8..16], &[0; 8]);
        assert_eq!(&packet[64..80], &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&packet[80..96], &[2; 16]);
        assert_eq!(&packet[96..113], &[3; 17]);
        assert!(packet[113..].iter().all(|&v| v == 0));
    }
}
