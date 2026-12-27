//! Producer initialization and completed GPU readback; only the valid prefix is typed.
use super::loading::{
    Buffers,
    HostBufferCapacity,
    HostBuffers,
};
use crate::{
    Device,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use anyhow::ensure;
use clumsy_runtime::buf::{
    ReadBuffer,
    ReadBytes,
    ReadBytesMut,
};
use clumsy_runtime::{
    IoBuf,
    IoBufMut,
};
use core::{
    marker::PhantomData,
    ops::{
        Deref,
        DerefMut,
    },
};

pub(crate) enum Slot {
    Cpu(ReadBuffer),
    #[cfg(feature = "cuda")]
    Cuda(
        clumsy_gpu_driver::HostSlot<clumsy_gpu_driver::Cuda>,
        clumsy_gpu_driver::TransferPool<clumsy_gpu_driver::Cuda>,
    ),
    #[cfg(feature = "hip")]
    Hip(
        clumsy_gpu_driver::HostSlot<clumsy_gpu_driver::Hip>,
        clumsy_gpu_driver::TransferPool<clumsy_gpu_driver::Hip>,
    ),
}
impl Slot {
    #[cfg(not(target_arch = "wasm32"))]
    /// The lease by itself, for the owner that [lent](HostBuffers::lend) it.
    pub(crate) fn into_buffer(self) -> ReadBuffer {
        match self {
            Self::Cpu(slot) => slot,
            #[cfg(feature = "cuda")]
            Self::Cuda(slot, _) => slot.into_buffer(),
            #[cfg(feature = "hip")]
            Self::Hip(slot, _) => slot.into_buffer(),
        }
    }
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Cpu(slot) => slot.len(),
            #[cfg(feature = "cuda")]
            Self::Cuda(slot, _) => slot.len(),
            #[cfg(feature = "hip")]
            Self::Hip(slot, _) => slot.len(),
        }
    }
    pub(crate) fn bytes_mut(&mut self) -> ReadBytesMut<'_> {
        match self {
            Self::Cpu(slot) => slot.as_bytes_mut(),
            #[cfg(feature = "cuda")]
            Self::Cuda(slot, _) => slot.as_bytes_mut(),
            #[cfg(feature = "hip")]
            Self::Hip(slot, _) => slot.as_bytes_mut(),
        }
    }
    pub(crate) fn bytes(&self) -> ReadBytes<'_> {
        match self {
            Self::Cpu(slot) => slot.as_bytes(),
            #[cfg(feature = "cuda")]
            Self::Cuda(slot, _) => slot.as_bytes(),
            #[cfg(feature = "hip")]
            Self::Hip(slot, _) => slot.as_bytes(),
        }
    }
    pub(crate) fn split_at(self, at: usize) -> std::io::Result<(Self, Self)> {
        match self {
            Self::Cpu(slot) => {
                let (left, right) = slot.split_at(at)?;
                Ok((Self::Cpu(left), Self::Cpu(right)))
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(slot, pool) => {
                let (left, right) = slot.split_at(at)?;
                Ok((Self::Cuda(left, pool.clone()), Self::Cuda(right, pool)))
            }
            #[cfg(feature = "hip")]
            Self::Hip(slot, pool) => {
                let (left, right) = slot.split_at(at)?;
                Ok((Self::Hip(left, pool.clone()), Self::Hip(right, pool)))
            }
        }
    }
    pub(crate) fn join(self, other: Self) -> Result<Self> {
        Ok(match (self, other) {
            (Self::Cpu(left), Self::Cpu(right)) => Self::Cpu(left.join(right)?),
            #[cfg(feature = "cuda")]
            (Self::Cuda(left, pool), Self::Cuda(right, _)) => Self::Cuda(left.join(right)?, pool),
            #[cfg(feature = "hip")]
            (Self::Hip(left, pool), Self::Hip(right, _)) => Self::Hip(left.join(right)?, pool),
            #[allow(unreachable_patterns)]
            _ => anyhow::bail!("host regions use different backends"),
        })
    }
}
// Each variant owns an exclusive runtime region, retaining registration for
// native buffers. Splits inherit the same disjointness and stable-address rules.
// SAFETY: both pointer and length come from the variant's `ReadBuffer` region, whose bytes are initialized,
// kept at a stable address by its lease while this value moves, and disjoint from sibling splits.
unsafe impl IoBuf for Slot {
    fn read_ptr(&self) -> *const u8 {
        self.bytes().as_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.len()
    }
}
// SAFETY: `write_ptr` and `bytes_total` cover the same exclusive, fully initialized region as `read_ptr`, and
// `set_init` only asserts the bound, matching `ReadBuffer`'s implementation.
unsafe impl IoBufMut for Slot {
    fn write_ptr(&mut self) -> *mut u8 {
        self.bytes_mut().as_mut_ptr()
    }
    fn bytes_total(&mut self) -> usize {
        self.len()
    }
    unsafe fn set_init(&mut self, n: usize) {
        assert!(n <= self.len());
    }
}

impl HostBuffers {
    pub(crate) fn allocations(&self) -> Vec<clumsy_runtime::buf::BufferAllocation> {
        match &self.kind {
            Buffers::Cpu(pool) => pool.allocations().collect(),
            #[cfg(feature = "cuda")]
            Buffers::Cuda(pool) => pool.allocations().collect(),
            #[cfg(feature = "hip")]
            Buffers::Hip(pool) => pool.allocations().collect(),
        }
    }
    /// The returned slot keeps the original reusable mapping until its consumer
    /// retires. No tensor-storage borrow crosses a native completion.
    pub(crate) async fn download_slot(&self, source: &crate::ReadRange) -> Result<Slot> {
        let slot = match &self.kind {
            Buffers::Cpu(pool) => Slot::Cpu(pool.acquire(source.len())?),
            #[cfg(feature = "cuda")]
            Buffers::Cuda(pool) => Slot::Cuda(pool.acquire(source.len())?, pool.clone()),
            #[cfg(feature = "hip")]
            Buffers::Hip(pool) => Slot::Hip(pool.acquire(source.len())?, pool.clone()),
        };
        self.download_into(slot, source).await
    }
    #[cfg(not(target_arch = "wasm32"))]
    /// A slot of these buffers that its owner holds, as the host side of one
    /// transfer. [`Slot::into_buffer`] gives the lease back afterwards.
    pub(crate) fn lend(&self, buffer: ReadBuffer) -> Result<Slot> {
        Ok(match &self.kind {
            Buffers::Cpu(pool) => {
                ensure!(pool.owns(&buffer), "host slot does not share these buffers' memory");
                Slot::Cpu(buffer)
            }
            #[cfg(feature = "cuda")]
            Buffers::Cuda(pool) => Slot::Cuda(pool.lend(buffer)?, pool.clone()),
            #[cfg(feature = "hip")]
            Buffers::Hip(pool) => Slot::Hip(pool.lend(buffer)?, pool.clone()),
        })
    }
    /// Read `source` into the whole of `slot`, which comes back filled. No
    /// tensor-storage borrow crosses a native completion.
    pub(crate) async fn download_into(&self, slot: Slot, source: &crate::ReadRange) -> Result<Slot> {
        use crate::storage::{
            Allocation,
            ReadPermission,
        };
        ensure!(
            source.device().same_device(&self.device()) && slot.len() == source.len(),
            "range download owner or extent mismatch"
        );
        let source = source.slice(0..source.len())?;
        Ok(match (slot, &source.permission) {
            (Slot::Cpu(mut slot), ReadPermission::Cpu(_)) => {
                let allocation = source.owner.storage().read_unchecked_ranges()?;
                match &*allocation {
                    Allocation::Cpu(data) => {
                        // SAFETY: the source lease validates this exact initialized
                        // span; the independent pool slot is exclusively writable.
                        slot.as_bytes_mut().copy_from_slice(unsafe {
                            core::slice::from_raw_parts(data.as_ptr().add(source.range.start), source.len())
                        });
                    }
                    #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
                    _ => anyhow::bail!("CPU range has non-CPU backing"),
                }
                Slot::Cpu(slot)
            }
            #[cfg(feature = "cuda")]
            (Slot::Cuda(host, pool), ReadPermission::Cuda(lease)) => {
                let (host, _) = pool
                    .download_leased(
                        host,
                        lease
                            .slice(source.range.clone())?
                            .keep_alive((source.owner.clone(), source.retained.clone())),
                    )?
                    .await?;
                Slot::Cuda(host, pool)
            }
            #[cfg(feature = "hip")]
            (Slot::Hip(host, pool), ReadPermission::Hip(lease)) => {
                let (host, _) = pool
                    .download_leased(
                        host,
                        lease
                            .slice(source.range.clone())?
                            .keep_alive((source.owner.clone(), source.retained.clone())),
                    )?
                    .await?;
                Slot::Hip(host, pool)
            }
            #[allow(unreachable_patterns)]
            _ => anyhow::bail!("range download backend mismatch"),
        })
    }
    /// Upload the very slot filled by positional I/O, retaining both owners
    /// until DMA completion. CPU execution copies into its private destination.
    pub(crate) async fn upload_slot(&self, slot: Slot, target: crate::WriteRange) -> Result<()> {
        use crate::storage::{
            Allocation,
            WritePermission,
        };
        ensure!(
            target.device().same_device(&self.device()) && slot.len() == target.len(),
            "range upload owner or extent mismatch"
        );
        let crate::WriteRange {
            owner,
            range,
            permission,
            retained,
        } = target;
        match (slot, permission) {
            (Slot::Cpu(slot), WritePermission::Cpu(_claim)) => {
                let mut allocation = owner.storage().write_unchecked_ranges()?;
                match &mut *allocation {
                    Allocation::Cpu(data) => {
                        // SAFETY: the exclusive destination claim covers this range of the
                        // allocation, and the slot is other memory of the same length (checked
                        // above). The destination may hold no value yet, so the bytes are
                        // copied in without a slice over it; publication is later.
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                slot.as_bytes().as_ptr(),
                                data.as_mut_ptr().add(range.start),
                                range.len(),
                            );
                        }
                    }
                    #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
                    _ => anyhow::bail!("CPU range has non-CPU backing"),
                }
            }
            #[cfg(feature = "cuda")]
            (Slot::Cuda(slot, pool), WritePermission::Cuda(lease)) => {
                drop(
                    pool.upload_leased(slot, lease.keep_alive((owner.clone(), retained.clone())))?
                        .await?,
                );
            }
            #[cfg(feature = "hip")]
            (Slot::Hip(slot, pool), WritePermission::Hip(lease)) => {
                drop(
                    pool.upload_leased(slot, lease.keep_alive((owner.clone(), retained.clone())))?
                        .await?,
                );
            }
            #[allow(unreachable_patterns)]
            _ => anyhow::bail!("range upload backend mismatch"),
        }
        drop(retained);
        Ok(())
    }
    // These helpers run inside a result-bearing local transfer job. No Storage
    // RefCell borrow crosses native completion; the owned permission and Tensor
    // retain both the native allocation and its possible tensor-pool recycler.
    pub(crate) async fn with_downloaded_range<T>(
        &self,
        source: &crate::ReadRange,
        consume: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<T> {
        use crate::storage::{
            Allocation,
            ReadPermission,
        };
        ensure!(
            source.device().same_device(&self.device()),
            "range download owner mismatch"
        );
        // An umbrella lease may contain holes. Validate the exact selected span.
        let source = source.slice(0..source.len())?;
        match (&self.kind, &source.permission) {
            (Buffers::Cpu(_), ReadPermission::Cpu(_)) => {
                let allocation = source.owner.storage().read_unchecked_ranges()?;
                match &*allocation {
                    Allocation::Cpu(data) => {
                        // SAFETY: slice validated this initialized span against the live
                        // read permission; the borrow and source owner retain its bytes.
                        consume(unsafe {
                            core::slice::from_raw_parts(data.as_ptr().add(source.range.start), source.len())
                        })
                    }
                    #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
                    _ => anyhow::bail!("CPU range has non-CPU backing"),
                }
            }
            #[cfg(feature = "cuda")]
            (Buffers::Cuda(pool), ReadPermission::Cuda(lease)) => {
                let (host, _device) = pool
                    .download_leased(
                        pool.acquire(source.len())?,
                        lease
                            .slice(source.range.clone())?
                            .keep_alive((source.owner.clone(), source.retained.clone())),
                    )?
                    .await?;
                consume(host.as_bytes())
            }
            #[cfg(feature = "hip")]
            (Buffers::Hip(pool), ReadPermission::Hip(lease)) => {
                let (host, _device) = pool
                    .download_leased(
                        pool.acquire(source.len())?,
                        lease
                            .slice(source.range.clone())?
                            .keep_alive((source.owner.clone(), source.retained.clone())),
                    )?
                    .await?;
                consume(host.as_bytes())
            }
            #[allow(unreachable_patterns)]
            _ => anyhow::bail!("range download backend mismatch"),
        }
    }
    pub(crate) async fn with_upload_range(
        &self,
        target: crate::WriteRange,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        use crate::storage::{
            Allocation,
            WritePermission,
        };
        ensure!(
            target.device().same_device(&self.device()),
            "range upload owner mismatch"
        );
        let len = target.len();
        let crate::WriteRange {
            owner,
            range,
            permission,
            retained,
        } = target;
        match (&self.kind, permission) {
            (Buffers::Cpu(_), WritePermission::Cpu(_claim)) => {
                let mut allocation = owner.storage().write_unchecked_ranges()?;
                match &mut *allocation {
                    Allocation::Cpu(data) => {
                        // SAFETY: the exclusive permission covers exactly range; no
                        // readable value is published until the whole restore succeeds.
                        fill(unsafe { core::slice::from_raw_parts_mut(data.as_mut_ptr().add(range.start), len) })?;
                    }
                    #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
                    _ => anyhow::bail!("CPU range has non-CPU backing"),
                }
            }
            #[cfg(feature = "cuda")]
            (Buffers::Cuda(pool), WritePermission::Cuda(lease)) => {
                let mut host = pool.acquire(len)?;
                fill(host.as_bytes_mut())?;
                drop(
                    pool.upload_leased(host, lease.keep_alive((owner.clone(), retained.clone())))?
                        .await?,
                );
            }
            #[cfg(feature = "hip")]
            (Buffers::Hip(pool), WritePermission::Hip(lease)) => {
                let mut host = pool.acquire(len)?;
                fill(host.as_bytes_mut())?;
                drop(
                    pool.upload_leased(host, lease.keep_alive((owner.clone(), retained.clone())))?
                        .await?,
                );
            }
            #[allow(unreachable_patterns)]
            _ => anyhow::bail!("range upload backend mismatch"),
        }
        drop(retained);
        drop(owner);
        Ok(())
    }
    pub(crate) fn try_acquire_slot(&self, bytes: usize) -> Result<Option<Slot>> {
        Ok(match &self.kind {
            Buffers::Cpu(pool) => pool.try_acquire(bytes)?.map(Slot::Cpu),
            #[cfg(feature = "cuda")]
            Buffers::Cuda(pool) => pool.try_acquire(bytes)?.map(|slot| Slot::Cuda(slot, pool.clone())),
            #[cfg(feature = "hip")]
            Buffers::Hip(pool) => pool.try_acquire(bytes)?.map(|slot| Slot::Hip(slot, pool.clone())),
        })
    }
    /// Fill one final byte lease from file ranges in parallel. The same allocation
    /// owns gaps, reads and completed bytes; no full-size scratch copy is created.
    pub async fn read_ranges(
        &self,
        bytes: usize,
        ranges: &[super::loading::FileRange],
        observe: impl FnMut(crate::file_io::IoReport, bool),
    ) -> Result<HostBuffer<u8>> {
        self.read_encoded_parts(bytes, ranges, &[], observe).await
    }
    /// Fill final host backing with complete FP8 code/scale pairs and generated
    /// native headers, using the same file leases and generation checks.
    pub async fn read_encoded_parts(
        &self,
        bytes: usize,
        ranges: &[super::loading::FileRange],
        encoded: &[super::loading::Fp8FileRegion],
        observe: impl FnMut(crate::file_io::IoReport, bool),
    ) -> Result<HostBuffer<u8>> {
        super::loading::validate_encoded_parts(bytes, crate::StorageFormat::Dense(crate::DType::U8), ranges, encoded)?;
        let slot = self.try_acquire_slot(bytes)?.ok_or(HostBufferCapacity)?;
        let slot = super::loading::read_host_regions(slot, ranges, encoded, observe).await?;
        Ok(HostBuffer {
            slot,
            device: self.device.clone(),
            len: bytes,
            _type: PhantomData,
        })
    }
    /// Lease capacity for T values, initially empty. Recycled bytes are not cleared
    /// or treated as valid T values. The capacity cannot grow; exhaustion returns
    /// HostBufferCapacity. CPU slots support producers, but not native upload.
    pub fn acquire<T: TensorElement>(&self, capacity: usize) -> Result<HostBuffer<T>> {
        let bytes = capacity
            .checked_mul(size_of::<T>())
            .filter(|&n| size_of::<T>() != 0 && n <= isize::MAX as usize)
            .ok_or(TensorError::StorageBounds)?;
        let mut slot = self.try_acquire_slot(bytes)?.ok_or(HostBufferCapacity)?;
        ensure!(
            slot.bytes_mut().as_ptr().addr().is_multiple_of(align_of::<T>()),
            "host slot is not aligned for this element type"
        );
        Ok(HostBuffer {
            slot,
            device: self.device.clone(),
            len: 0,
            _type: PhantomData,
        })
    }
    /// Read a contiguous dense CUDA/HIP view into a registered slot on its
    /// compute stream. Only the logical view is copied, without conversion.
    /// This is a host observation, not an autograd edge. CPU, encoded and
    /// noncontiguous inputs are rejected. The slot has the same cancellation
    /// and in-flight lifetime as for [`HostBuffer::upload`].
    // Keep aliased writes excluded until readback completes. The transfer owns
    // its buffers and completion does not reborrow the tensor's storage cell.
    #[allow(clippy::await_holding_refcell_ref)]
    pub async fn download<T: TensorElement>(&self, tensor: &Tensor) -> Result<HostBuffer<T>> {
        crate::capture::reject("host-buffer readback inside capture")?;
        ensure!(
            tensor.device().same_device(&self.device()),
            "readback buffer device owner mismatch"
        );
        ensure!(
            !self.uses_copy_stream(),
            "readback requires buffers on the source compute stream"
        );
        if !tensor.layout().is_contiguous() {
            return Err(TensorError::NonContiguous.into());
        }
        if tensor.dtype() != T::DTYPE {
            return Err(TensorError::DType {
                expected: T::DTYPE,
                actual: tensor.dtype(),
            }
            .into());
        }
        let allocation = tensor.storage().read()?;
        let buffer = self.acquire::<T>(tensor.numel())?;
        let _start = tensor
            .start_offset()
            .checked_mul(size_of::<T>())
            .ok_or(TensorError::StorageBounds)?;
        // Matching dense dtype and a completed DMA preserve valid T bytes. Never
        // publish the typed prefix while the device may still be writing it.
        #[cfg(any(feature = "cuda", feature = "hip"))]
        let completed = |slot| -> Result<HostBuffer<T>> {
            Ok(HostBuffer {
                slot,
                device: buffer.device,
                len: tensor.numel(),
                _type: PhantomData,
            })
        };
        match (buffer.slot, &*allocation) {
            #[cfg(feature = "cuda")]
            (Slot::Cuda(host, pool), crate::storage::Allocation::Cuda(value)) => completed(Slot::Cuda(
                download(host, &pool, value.data.as_ref(), _start).await?,
                pool,
            )),
            #[cfg(feature = "hip")]
            (Slot::Hip(host, pool), crate::storage::Allocation::Hip(value)) => completed(Slot::Hip(
                download(host, &pool, value.data.as_ref(), _start).await?,
                pool,
            )),
            _ => anyhow::bail!("host-buffer readback requires CUDA/HIP; no implicit CPU copy is performed"),
        }
    }
}

/// An exclusive, fixed-capacity producer/readback lease. No allocation or registration is
/// added while writing. Dropping releases its slot; forgetting keeps it leased.
/// The pool handle may be dropped first: the lease retains its bytes/registration.
/// Fill a lease with a writer, or use `HostBuffer<u8>` directly as an owned
/// [`IoBufMut`] for a receive. Only its initialized prefix is exposed by [`IoBuf`].
/// Check the received byte count before calling [`Self::upload`].
///
/// ```no_run
/// # #[cfg(feature="cuda")]
/// # async fn example() -> clumsy_tensor::Result<()> {
/// use clumsy_tensor::{Device, HostBuffers};
/// let buffers=HostBuffers::with_copy_stream(Device::cuda(0)?,1024*1024,2)?;
/// let mut tokens=buffers.acquire::<u32>(1024*1024/4)?;
/// {
///     let mut output=tokens.writer();
///     // A tokenizer emits each final ID here instead of appending to a Vec.
///     for id in [101,2023,2003,102] {output.try_push(id)?;}
/// }
/// let count=tokens.len();
/// let tensor = tokens.upload(&[count]).await?;
/// # Ok(())
/// # }
/// ```
pub struct HostBuffer<T: TensorElement> {
    slot: Slot,
    device: Device,
    len: usize,
    _type: PhantomData<T>,
}
impl AsRef<[u8]> for HostBuffer<u8> {
    fn as_ref(&self) -> &[u8] {
        &self.slot.bytes()[..self.len]
    }
}
// SAFETY: Slot retains a stable, exclusive allocation. Only the producer's
// initialized prefix is readable; recycled bytes are not part of the message.
unsafe impl IoBuf for HostBuffer<u8> {
    fn read_ptr(&self) -> *const u8 {
        self.slot.read_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.len
    }
}
// SAFETY: all bit patterns are valid for u8. The slot cannot be recycled or
// submitted for upload until the operation returns or drops this owner.
unsafe impl IoBufMut for HostBuffer<u8> {
    fn write_ptr(&mut self) -> *mut u8 {
        self.slot.write_ptr()
    }
    fn bytes_total(&mut self) -> usize {
        self.slot.bytes_total()
    }
    unsafe fn set_init(&mut self, n: usize) {
        assert!(n <= self.capacity());
        self.len = self.len.max(n);
    }
}
impl<T: TensorElement> HostBuffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn capacity(&self) -> usize {
        self.slot.len() / size_of::<T>()
    }
    pub fn as_slice(&self) -> HostBufferRead<'_, T> {
        HostBufferRead {
            bytes: self.slot.bytes(),
            len: self.len,
            _type: PhantomData,
        }
    }
    /// Borrow the slot once for an entire producer call, not once per element.
    /// Only initialized values are exposed as a slice; unused capacity stays bytes.
    pub fn writer(&mut self) -> HostBufferWriter<'_, T> {
        HostBufferWriter {
            bytes: self.slot.bytes_mut(),
            len: &mut self.len,
            _type: PhantomData,
        }
    }
    /// Select another registration of this same allocation, preserving initialized
    /// values without a CPU copy. The target must be a shared view of the pool.
    /// A completed readback can then be uploaded via [`Self::upload`].
    /// An error consumes/releases the lease, never exposing it to two owners.
    pub fn rebind(self, buffers: &HostBuffers) -> Result<Self> {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        let rebound = |slot| -> Result<Self> {
            Ok(Self {
                slot,
                device: buffers.device.clone(),
                len: self.len,
                _type: PhantomData,
            })
        };
        match (self.slot, &buffers.kind) {
            #[cfg(feature = "cuda")]
            (Slot::Cuda(host, _), Buffers::Cuda(pool)) => rebound(Slot::Cuda(pool.adopt(host)?, pool.clone())),
            #[cfg(feature = "hip")]
            (Slot::Hip(host, _), Buffers::Hip(pool)) => rebound(Slot::Hip(pool.adopt(host)?, pool.clone())),
            #[cfg(all(feature = "cuda", feature = "hip"))]
            (Slot::Cuda(host, _), Buffers::Hip(pool)) => rebound(Slot::Hip(pool.adopt(host)?, pool.clone())),
            #[cfg(all(feature = "cuda", feature = "hip"))]
            (Slot::Hip(host, _), Buffers::Cuda(pool)) => rebound(Slot::Cuda(pool.adopt(host)?, pool.clone())),
            _ => anyhow::bail!("host-buffer rebinding requires shared CUDA/HIP registration"),
        }
    }
    /// Upload the initialized prefix to the CUDA/HIP owner selected by the pool.
    /// `dims` must match the prefix, not the slot capacity. No intermediate
    /// host copy or conversion is performed. CPU slots are rejected.
    ///
    /// The lease survives DMA. Dropping an in-flight future may block to drain
    /// it; forgetting it retains the slot. Allocation and last-owner destruction
    /// can also block.
    pub async fn upload(self, dims: &[usize]) -> Result<Tensor> {
        let layout = crate::layout::checked_contiguous(self.len(), dims)?;
        Tensor::from_storage(self.into_storage().await?, layout, 0)
    }

    async fn into_storage(self) -> Result<Storage> {
        crate::capture::reject("host-buffer upload inside capture")?;
        let _bytes = self.len * size_of::<T>();
        match (self.slot, self.device) {
            (Slot::Cpu(_), _) => {
                anyhow::bail!("host-buffer upload requires a CUDA/HIP pool; no implicit CPU copy is performed")
            }
            #[cfg(feature = "cuda")]
            (Slot::Cuda(host, pool), Device::Cuda(device)) => {
                let data = upload(host, pool, _bytes, device.stream()).await?;
                // SAFETY: `upload` copied the initialized prefix of `len` T values into an exactly sized buffer,
                // awaited the transfer, and handed the buffer to the device stream.
                Ok(unsafe {
                    Storage::initialized(
                        T::DTYPE,
                        crate::storage::Allocation::Cuda(crate::CudaAllocation { data, device }),
                    )
                })
            }
            #[cfg(feature = "hip")]
            (Slot::Hip(host, pool), Device::Hip(device)) => {
                let data = upload(host, pool, _bytes, device.stream()).await?;
                // SAFETY: `upload` copied the initialized prefix of `len` T values into an exactly sized buffer,
                // awaited the transfer, and handed the buffer to the device stream.
                Ok(unsafe {
                    Storage::initialized(
                        T::DTYPE,
                        crate::storage::Allocation::Hip(crate::HipAllocation { data, device }),
                    )
                })
            }
            #[cfg(any(feature = "cuda", feature = "hip"))]
            _ => unreachable!("host slot retains its selected device"),
        }
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn download<B: clumsy_gpu_driver::GpuBackend>(
    host: clumsy_gpu_driver::HostSlot<B>,
    pool: &clumsy_gpu_driver::TransferPool<B>,
    data: Option<&clumsy_gpu_driver::Buffer<B, u8>>,
    start: usize,
) -> Result<clumsy_gpu_driver::HostSlot<B>> {
    if host.is_empty() {
        return Ok(host);
    }
    let data = data.ok_or(TensorError::StorageBounds)?;
    let end = start.checked_add(host.len()).ok_or(TensorError::StorageBounds)?;
    let (host, _data) = pool.download(host, data.slice(start..end)?)?.await?;
    Ok(host)
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn upload<B: clumsy_gpu_driver::GpuBackend>(
    mut host: clumsy_gpu_driver::HostSlot<B>,
    pool: clumsy_gpu_driver::TransferPool<B>,
    bytes: usize,
    stream: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
) -> Result<Option<clumsy_gpu_driver::Buffer<B, u8>>> {
    if bytes == 0 {
        return Ok(None);
    }
    host.truncate(bytes);
    // SAFETY: the awaited `pool.upload` overwrites all `bytes` bytes from the truncated host slot before the
    // buffer is returned; on error it is dropped unread.
    let data = unsafe { pool.stream().alloc::<u8>(bytes) }?;
    let (_host, mut data) = pool.upload(host, data)?.await?;
    data.handoff(stream)?;
    Ok(Some(data))
}

/// A borrowed view of only the initialized producer or completed readback prefix.
pub struct HostBufferRead<'a, T: TensorElement> {
    bytes: ReadBytes<'a>,
    len: usize,
    _type: PhantomData<T>,
}
impl<T: TensorElement> Deref for HostBufferRead<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: the first `len` T values of the slot are initialized and within its capacity, the slot was
        // alignment-checked for T when leased (`acquire`; u8 needs none), and `bytes` bounds the borrow.
        unsafe { core::slice::from_raw_parts(self.bytes.as_ptr().cast(), self.len) }
    }
}

/// A scoped writer with Vec-like initialized-prefix access, but no growth or
/// zero-fill. T's MemoryValue contract permits writing its initialized bytes, not
/// interpreting arbitrary old bytes as T. Forgetting this guard can lock the slot.
pub struct HostBufferWriter<'a, T: TensorElement> {
    bytes: ReadBytesMut<'a>,
    len: &'a mut usize,
    _type: PhantomData<T>,
}
impl<T: TensorElement> HostBufferWriter<'_, T> {
    pub fn capacity(&self) -> usize {
        self.bytes.len() / size_of::<T>()
    }
    /// Append one valid value directly into the registered slot.
    pub fn try_push(&mut self, value: T) -> Result<()> {
        ensure!(
            *self.len < self.capacity(),
            "host producer exceeded fixed buffer capacity"
        );
        // Acquisition checked alignment and extent. Every T is padding-free, and
        // len advances only after a complete write, including on producer errors.
        // SAFETY: `*self.len < self.capacity()` keeps this write inside the exclusively borrowed slot bytes.
        unsafe {
            self.bytes.as_mut_ptr().cast::<T>().add(*self.len).write(value);
        }
        *self.len += 1;
        Ok(())
    }
    /// Append an iterator without a temporary Vec. On overflow its written prefix
    /// remains initialized; no growth or rollback copy is attempted.
    pub fn try_extend(&mut self, values: impl IntoIterator<Item = T>) -> Result<()> {
        for value in values {
            self.try_push(value)?;
        }
        Ok(())
    }
}
impl<T: TensorElement> Deref for HostBufferWriter<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: the first `*self.len` values are initialized T within capacity, the slot was alignment-checked for
        // T when leased, and `&self` borrows those bytes for the slice lifetime.
        unsafe { core::slice::from_raw_parts(self.bytes.as_ptr().cast(), *self.len) }
    }
}
impl<T: TensorElement> DerefMut for HostBufferWriter<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, with `&mut self` making the borrow of those initialized values exclusive.
        unsafe { core::slice::from_raw_parts_mut(self.bytes.as_mut_ptr().cast(), *self.len) }
    }
}
