//! Reusable host bytes with owner-thread GPU registration and exclusive leases.
//! <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html>
//! <https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/memory_management.html>
use crate::{
    Buffer,
    Completion,
    CompletionMode,
    Device,
    Error,
    GpuBackend,
    ReadLease,
    Result,
    Stream,
    WriteLease,
};
use alloc::{
    boxed::Box,
    collections::VecDeque,
    rc::Rc,
    vec::Vec,
};
use clumsy_compute::memory::MemoryValue;
use clumsy_runtime::buf::{
    BufferAllocation,
    ReadBuffer,
    ReadBuffers,
    ReadBytes,
    ReadBytesMut,
};
use clumsy_runtime::{
    IoBuf,
    IoBufMut,
};
use core::cell::Cell;

mod destination;
pub use destination::DeviceDestination;

pub type OwnedTransfer<B> = Completion<B, (HostSlot<B>, Buffer<B, u8>)>;
/// The longest slot of staging registered for one transfer.
const TEMPORARY_SLOT_BYTES: usize = 8 << 20;
/// How much of a caller's memory a read into it registers at a time. The first
/// extent is longer by what it takes to reach the next boundary.
/// Registering new memory takes the host longer than the card takes to fill it,
/// so a short extent lets the two overlap sooner.
const DIRECT_EXTENT_BYTES: usize = 32 << 20;
/// Where the extents of a read into a caller's memory meet: an address that
/// pages of up to 2 MiB divide, so that no two registrations of one read share
/// such a page.
const DIRECT_BOUNDARY: usize = 2 << 20;
/// How many extents of one read into a caller's memory are in flight: the one the
/// card fills and the one registered meanwhile.
const DIRECT_WINDOW: usize = 2;
struct Registration<B: GpuBackend> {
    memory: BufferAllocation,
    device: Rc<Device<B>>,
}
impl<B: GpuBackend> Drop for Registration<B> {
    fn drop(&mut self) {
        let result = self
            .device
            .bind_raw()
            .and_then(|()| unsafe { B::host_unregister(&self.device.native, self.memory.address().cast()) });
        if let Err(error) = result {
            self.device.record_err::<()>(Err(error));
            // The caller's original memory cannot be unmapped while registration
            // release is uncertain. Outstanding leases independently retain bytes.
            core::mem::forget(self.memory.clone());
            let _ = Rc::into_raw(self.device.clone());
        }
    }
}
struct Pool<B: GpuBackend> {
    stream: Rc<Stream<B>>,
    memory: ReadBuffers,
    _registrations: Box<[Rc<Registration<B>>]>,
    failure: Cell<bool>,
}
/// Requested slot bytes, not OS page rounding or native registration overhead.
/// Handles sharing memory report the same budget; their byte counts are not additive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TransferStats {
    pub pinned_bytes: usize,
    pub slots: usize,
    pub checked_out: usize,
    pub peak_checked_out: usize,
    pub failed: bool,
}
/// Host mappings registered once with CUDA/HIP: anonymous ones this pool allocates and
/// leases, or ones [another owner](Self::over) made and leases.
/// Registration and buffer owners stay local. Native io_uring reads can fill a
/// lease directly; the asynchronous file fallback copies from worker-owned
/// staging. DMA completion retains the host lease and its registration. No
/// unsafe Send/Sync, additional device allocator or per-read pin/unpin is needed.
/// Setup can block; exhaustion fails without extra allocation.
pub struct TransferPool<B: GpuBackend> {
    inner: Rc<Pool<B>>,
}
impl<B: GpuBackend> Clone for TransferPool<B> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}
impl<B: GpuBackend> TransferPool<B> {
    pub fn stream(&self) -> &Rc<Stream<B>> {
        &self.inner.stream
    }
    pub fn new(stream: Rc<Stream<B>>, slot_bytes: usize, slots: usize) -> Result<Self> {
        if stream.is_capturing()? {
            return Err(Error::Unsupported("staging setup during capture"));
        }
        let memory =
            ReadBuffers::new(slot_bytes, slots).map_err(|_| Error::Invalid("invalid or unavailable staging memory"))?;
        Self::register(stream, memory)
    }
    /// Staging for one transfer of `bytes` whose caller retains none: a slot no
    /// longer than [`TEMPORARY_SLOT_BYTES`], and a second one when the transfer
    /// takes more than the first holds and its completions are awaited, so that
    /// one extent crosses while the other is copied. A longer transfer registers
    /// no more.
    pub(crate) fn temporary(stream: Rc<Stream<B>>, bytes: usize) -> Result<Self> {
        let overlaps = stream.context().completion_mode() == CompletionMode::Cooperative;
        let slots = if bytes > TEMPORARY_SLOT_BYTES && overlaps { 2 } else { 1 };
        Self::new(stream, bytes.min(TEMPORARY_SLOT_BYTES), slots)
    }
    /// Every slot of staging that [`Self::temporary`] made, whole.
    pub(crate) fn lanes(&self) -> Result<Vec<HostSlot<B>>> {
        let memory = &self.inner.memory;
        (0..memory.slots()).map(|_| self.acquire(memory.slot_bytes())).collect()
    }
    /// Register memory that another owner made and keeps the leases of, such as
    /// the slots a route shares with its peer. The pool hands out none of them
    /// by itself while they stay checked out: a transfer takes the slot its
    /// owner [lends](Self::lend).
    pub fn over(stream: Rc<Stream<B>>, memory: ReadBuffers) -> Result<Self> {
        if stream.is_capturing()? {
            return Err(Error::Unsupported("staging setup during capture"));
        }
        Self::register(stream, memory)
    }
    /// A lease of this pool's memory that its owner holds, as the host side of
    /// one transfer. [`HostSlot::into_buffer`] gives it back after the
    /// completion.
    pub fn lend(&self, buffer: ReadBuffer) -> Result<HostSlot<B>> {
        if self.inner.failure.get() {
            return Err(Error::Invalid("transfer pool has a failed submission"));
        }
        if !self.inner.memory.owns(&buffer) {
            return Err(Error::Invalid("host slot does not share this pool's memory"));
        }
        self.inner.stream.context().bind_to_thread()?;
        Ok(HostSlot {
            buffer,
            pool: self.inner.clone(),
        })
    }
    fn register(stream: Rc<Stream<B>>, memory: ReadBuffers) -> Result<Self> {
        let device = stream.context();
        device.bind_to_thread()?;
        let allocations = memory.allocations();
        let mut registered = Vec::with_capacity(allocations.size_hint().0);
        for allocation in allocations {
            // Streams and execution owners differ, even on the same card.
            // Register once per backend and retain the registering context for cleanup.
            let guard = allocation.registration(|| -> Result<_> {
                // SAFETY: Registration retains the mapping until the last user
                // (including any pending DMA) drops it. The device is current.
                unsafe { B::host_register(&device.native, allocation.address().cast(), allocation.len(), true)? };
                Ok(Registration {
                    memory: allocation.clone(),
                    device: device.clone(),
                })
            })?;
            registered.push(guard);
        }
        Ok(Self {
            inner: Rc::new(Pool {
                stream,
                memory,
                _registrations: registered.into_boxed_slice(),
                failure: Cell::new(false),
            }),
        })
    }
    /// Share slot availability and the byte budget with another stream. Each
    /// backend has its own registration, reused across that backend's streams.
    /// Setup can block or fail if the drivers do not support dual registration;
    /// all slots must be idle. No alternate allocation or CPU-copy fallback.
    pub fn share_with<C: GpuBackend>(&self, stream: Rc<Stream<C>>) -> Result<TransferPool<C>> {
        if self.inner.failure.get() {
            return Err(Error::Invalid("transfer pool has a failed submission"));
        }
        if self.inner.memory.stats().checked_out != 0 {
            return Err(Error::Invalid("shared registration requires idle host slots"));
        }
        if self.stream().is_capturing()? || stream.is_capturing()? {
            return Err(Error::Unsupported("staging setup during capture"));
        }
        TransferPool::register(stream, self.inner.memory.clone())
    }
    pub fn shares_memory<C: GpuBackend>(&self, other: &TransferPool<C>) -> bool {
        self.inner.memory.shares_memory(&other.inner.memory)
    }
    /// Move an exclusive, completed host lease to another registration of its
    /// allocation. An in-flight completion cannot expose its slot for adoption.
    /// Dropping either pool handle does not invalidate the other's registration.
    pub fn adopt<C: GpuBackend>(&self, host: HostSlot<C>) -> Result<HostSlot<B>> {
        self.lend(host.into_buffer())
    }
    /// Original stable mappings, without byte access or another staging budget.
    /// These handles can also be registered for owned native file operations.
    pub fn allocations(&self) -> impl Iterator<Item = BufferAllocation> + '_ {
        self.inner.memory.allocations()
    }
    pub fn stats(&self) -> TransferStats {
        let stats = self.inner.memory.stats();
        TransferStats {
            pinned_bytes: stats.allocated_bytes,
            slots: stats.slots,
            checked_out: stats.checked_out,
            peak_checked_out: stats.peak_checked_out,
            failed: self.inner.failure.get(),
        }
    }
    pub fn acquire(&self, bytes: usize) -> Result<HostSlot<B>> {
        self.try_acquire(bytes)?
            .ok_or(Error::Unsupported("staging slots are still leased"))
    }
    /// Temporary slot exhaustion is separate from device/binding failures.
    pub fn try_acquire(&self, bytes: usize) -> Result<Option<HostSlot<B>>> {
        self.lease(|memory| memory.try_acquire(bytes))
    }
    /// Accept a shorter contiguous prefix for streaming, never for a packet.
    pub fn try_acquire_up_to(&self, bytes: usize) -> Result<Option<HostSlot<B>>> {
        self.lease(|memory| memory.try_acquire_up_to(bytes))
    }
    fn lease(
        &self,
        take: impl FnOnce(&ReadBuffers) -> std::io::Result<Option<ReadBuffer>>,
    ) -> Result<Option<HostSlot<B>>> {
        if self.inner.failure.get() {
            return Err(Error::Invalid("transfer pool has a failed submission"));
        }
        self.inner.stream.context().bind_to_thread()?;
        let buffer = take(&self.inner.memory).map_err(|_| Error::Invalid("staging region exceeds capacity"))?;
        Ok(buffer.map(|buffer| HostSlot {
            buffer,
            pool: self.inner.clone(),
        }))
    }
    pub fn upload(&self, host: HostSlot<B>, device: Buffer<B, u8>) -> Result<OwnedTransfer<B>> {
        drop(device.device_ptr(self.stream())?);
        self.upload_leased(host, device.lease_write(0..device.len())?)
    }
    pub fn download(&self, host: HostSlot<B>, device: Buffer<B, u8>) -> Result<OwnedTransfer<B>> {
        drop(device.device_ptr(self.stream())?);
        self.download_leased(host, device.lease_read(core::slice::from_ref(&(0..device.len())))?)
    }
    /// Export an immutable range after its captured producer point, including
    /// from a shared allocation whose home stream continues disjoint work.
    pub fn download_leased(&self, host: HostSlot<B>, source: ReadLease<B>) -> Result<OwnedTransfer<B>> {
        let (device, permission) = source.into_parts();
        self.submit(host, device, permission, false, None)
    }
    /// Restore a private range and retain its exclusive permission through DMA.
    pub fn upload_leased(&self, host: HostSlot<B>, destination: WriteLease<B>) -> Result<OwnedTransfer<B>> {
        let (device, permission) = destination.into_parts();
        self.submit(host, device, permission, true, None)
    }
    /// Upload borrowed values through one of this pool's registered slots.
    /// The slot returns after completion; retaining this pool across calls avoids
    /// per-transfer registration and unregistration. Oversized requests and slot
    /// exhaustion fail without growing the pool. Destination allocation and
    /// pending-drop cleanup retain their native blocking behavior.
    /// Captured static uploads reuse their recorded allocation and bytes without
    /// acquiring a staging slot during replay.
    pub async fn clone_htod_async<T: MemoryValue>(&self, values: &[T]) -> Result<Buffer<B, T>> {
        self.stream()
            .clone_htod_staged(values, |bytes| self.acquire(bytes).map(Some))
            .await
    }
    /// Read into uninitialized host memory through this pool's registered staging.
    /// No DMA writes to dst; it is touched only after completion. Source and slot
    /// owners survive cancellation or a forgotten future, and a completed slot
    /// returns to this retained pool without unregistering its backing.
    /// Oversized requests and slot exhaustion fail without growing the pool, and
    /// a dst that is not as long as the source is refused before anything is read.
    /// Pending-drop cleanup still drains submitted work.
    ///
    /// # Safety
    /// The source must contain initialized bytes. Whenever this future is polled,
    /// every byte of dst must be writable, and the bytes must satisfy any
    /// subsequently exposed type. No typed reference to dst is constructed here.
    pub async unsafe fn download_raw_async(&self, source: Buffer<B, u8>, dst: *mut [u8]) -> Result<()> {
        // SAFETY: the caller supplies this source's initialization and the full
        // writable destination required by the shared staged readback path.
        unsafe {
            self.stream()
                .download_raw_staged(source, dst, |bytes| self.acquire(bytes).map(Some))
                .await
        }
    }
    /// Copy exact device extents through shared host regions, chunking at the
    /// available streaming capacity. Each source DMA completes before the destination
    /// reads the same bytes; there is no CPU payload copy between the two legs.
    /// Each call processes one chunk at a time, without pipelining the DMA legs.
    /// Buffers must belong to their respective pool streams. Both are retained
    /// across cancellation/error cleanup; a partial destination is never returned.
    pub async fn copy_to<C: GpuBackend>(
        &self,
        source: Buffer<B, u8>,
        other: &TransferPool<C>,
        destination: Buffer<C, u8>,
    ) -> Result<(Buffer<B, u8>, Buffer<C, u8>)> {
        if !self.shares_memory(other) {
            return Err(Error::Invalid("transit pools must share the same host allocations"));
        }
        if source.len() != destination.len() {
            return Err(Error::Invalid("transit device extents differ"));
        }
        drop(source.device_ptr(self.stream())?);
        drop(destination.device_ptr(other.stream())?);
        if self.inner.failure.get() || other.inner.failure.get() {
            return Err(Error::Invalid("transfer pool has a failed submission"));
        }
        if self.stream().is_capturing()? || other.stream().is_capturing()? {
            return Err(Error::Unsupported("owned transfer during capture"));
        }
        let mut done = 0;
        while done < source.len() {
            let slot = self
                .try_acquire_up_to(source.len() - done)?
                .ok_or(Error::Unsupported("staging regions are still leased"))?;
            let count = slot.len();
            let (host, _source) = self.download(slot, source.slice(done..done + count)?)?.await?;
            let host = other.adopt(host)?;
            let completed = other.upload(host, destination.slice(done..done + count)?)?.await?;
            drop(completed);
            done += count;
        }
        Ok((source, destination))
    }
    fn submit(
        &self,
        host: HostSlot<B>,
        device: Buffer<B, u8>,
        permission: impl core::borrow::Borrow<crate::resource::TransferPermission<B>> + 'static,
        upload: bool,
        completed: Option<&mut usize>,
    ) -> Result<OwnedTransfer<B>> {
        let stream = &self.inner.stream;
        #[cfg(feature = "fastrace")]
        let requested_bytes = host.len();
        if self.inner.failure.get() {
            return Err(Error::Invalid("transfer pool has a failed submission"));
        }
        if !Rc::ptr_eq(&host.pool, &self.inner) || host.len() != device.len() {
            return Err(Error::Invalid("transfer slot owner or extent differs"));
        }
        if stream.is_capturing()? {
            return Err(Error::Unsupported("owned transfer during capture"));
        }
        let pointer = permission.borrow().prepare(&device, stream, upload)?;
        let mut event = match stream.context().completion_mode() {
            CompletionMode::Cooperative => Some(stream.context().acquire_completion_event()?),
            CompletionMode::Blocking => None,
        };
        let mut pending = Submitted {
            value: Some((host, device, permission)),
            stream: stream.clone(),
            pool: Some(self.inner.clone()),
            enqueued: None,
        };
        let result = (|| {
            let (host, _, _) = pending.value.as_mut().expect("submitted payload");
            if !host.is_empty() {
                // No safe byte lease exists outside this payload. The temporary
                // host borrow ends after enqueue; the payload survives completion.
                let bytes = host.as_bytes_mut();
                use crate::profiling::Direction;
                let direction = if upload { Direction::H2D } else { Direction::D2H };
                crate::profiling::copy(stream, direction, bytes.len(), || unsafe {
                    if upload {
                        B::htod(
                            &stream.context().native,
                            stream.raw(),
                            pointer,
                            bytes.as_ptr().cast(),
                            bytes.len(),
                        )
                    } else {
                        B::dtoh(
                            &stream.context().native,
                            stream.raw(),
                            bytes.as_mut_ptr().cast(),
                            pointer,
                            bytes.len(),
                        )
                    }
                })?;
            }
            // A failure to record the fence does not undo the copy. Count
            // it only if resource cleanup then proves stream completion.
            pending.enqueued = completed.map(|progress| (progress, host.len()));
            match event.as_mut() {
                Some(event) => event.record(stream),
                None => stream.synchronize(),
            }
        })();
        if let Err(error) = result {
            self.inner.failure.set(true);
            return Err(error);
        }
        let (host, device, permission) = pending.value.take().expect("submitted payload");
        let payload = (host, device);
        let completion = match event {
            Some(event) => Completion::new(event).retain(payload),
            None => Completion::completed(payload),
        }
        .keep_alive(permission);
        #[cfg(feature = "fastrace")]
        let completion = completion.trace_transfer(stream, if upload { "h2d" } else { "d2h" }, requested_bytes);
        Ok(completion)
    }
}
/// What a transfer owns while it is being submitted. If the submission fails the
/// stream is synchronized before any of it is released, and it is kept when that
/// fails too. A pool is told of a failed submission.
struct Submitted<'a, B: GpuBackend, T> {
    value: Option<T>,
    stream: Rc<Stream<B>>,
    pool: Option<Rc<Pool<B>>>,
    enqueued: Option<(&'a mut usize, usize)>,
}
impl<B: GpuBackend, T> Drop for Submitted<'_, B, T> {
    fn drop(&mut self) {
        if self.value.is_none() {
            return;
        }
        if let Err(error) = self.stream.synchronize_raw() {
            if let Some(pool) = &self.pool {
                pool.failure.set(true);
            }
            self.stream.context().record_err::<()>(Err(error));
            core::mem::forget(self.value.take());
        } else if let Some((completed, bytes)) = self.enqueued.take() {
            *completed += bytes;
        }
    }
}
#[cfg(target_os = "linux")]
impl<B: GpuBackend> Stream<B> {
    /// Copy `source` into `destination` on this stream, device memory to device memory, with
    /// no host bytes in between. Both belong to this stream's device, and either may be memory
    /// [another process lent](Self::lend). Each is ordered after its lease's producer. The
    /// completion owns both leases until the card has finished and then returns their
    /// buffers; a submission that fails drains the stream before it lets go of them.
    pub fn copy(
        self: &Rc<Self>,
        source: ReadLease<B>,
        destination: WriteLease<B>,
    ) -> Result<Completion<B, (Buffer<B, u8>, Buffer<B, u8>)>> {
        if source.len() != destination.len() {
            return Err(Error::Invalid("device copy extents differ"));
        }
        if self.is_capturing()? {
            return Err(Error::Unsupported("owned transfer during capture"));
        }
        let (source, reading) = source.into_parts();
        let (destination, writing) = destination.into_parts();
        let from = reading.prepare(&source, self, false)?;
        let to = writing.prepare(&destination, self, true)?;
        let bytes = source.len();
        let mut event = match self.context().completion_mode() {
            CompletionMode::Cooperative => Some(self.context().acquire_completion_event()?),
            CompletionMode::Blocking => None,
        };
        let mut pending = Submitted {
            value: Some((source, destination, reading, writing)),
            stream: self.clone(),
            pool: None,
            enqueued: None,
        };
        if bytes != 0 {
            // SAFETY: both extents are live on this device and held by their leases, which
            // the payload keeps until the stream has passed this copy.
            crate::profiling::copy(self, crate::profiling::Direction::D2D, bytes, || unsafe {
                B::dtod(&self.context().native, self.raw(), to, from, bytes)
            })?;
        }
        match event.as_mut() {
            Some(event) => event.record(self)?,
            None => self.synchronize()?,
        }
        let (source, destination, reading, writing) = pending.value.take().expect("submitted payload");
        let completion = match event {
            Some(event) => Completion::new(event).retain((source, destination)),
            None => Completion::completed((source, destination)),
        }
        .keep_alive((reading, writing));
        #[cfg(feature = "fastrace")]
        let completion = completion.trace_transfer(self, "d2d", bytes);
        Ok(completion)
    }
}
/// One extent of a caller's memory, registered while a read fills it. It shares
/// the owner of that memory, which is therefore released only after every
/// registration of it has ended.
struct Registered<B: GpuBackend> {
    pointer: *mut u8,
    device: Rc<Device<B>>,
    host: Option<Rc<Vec<u8>>>,
}
impl<B: GpuBackend> Drop for Registered<B> {
    fn drop(&mut self) {
        let result = self
            .device
            .bind_raw()
            .and_then(|()| unsafe { B::host_unregister(&self.device.native, self.pointer.cast()) });
        if let Err(error) = result {
            self.device.record_err::<()>(Err(error));
            // Memory whose registration may still stand is never released.
            core::mem::forget(self.host.take());
            let _ = Rc::into_raw(self.device.clone());
        }
    }
}
impl<B: GpuBackend> Stream<B> {
    /// Read `source` straight into the spare capacity of `host`, with no
    /// staging in between: that memory is registered an extent at a time, DMA
    /// writes it, and the next extent is registered while the card fills this
    /// one. `host` comes back with the bytes after what it held.
    ///
    /// The read owns `host` until it is over, and the source is leased whole
    /// before the first extent is read. A future that is dropped waits for the
    /// card before the memory is released, and one that is forgotten keeps it.
    /// So does a read whose completion could not be proved. A read that fails
    /// does not give `host` back. Spare capacity shorter than the source is
    /// refused before anything is read.
    ///
    /// Registration pins the memory and gives every page of it a frame, which
    /// blocks for as long as writing the pages would. Memory that was used
    /// before is pinned in a small part of that time. All of it stays pinned
    /// until the last extent is read.
    pub async fn read_into(self: &Rc<Self>, source: Buffer<B, u8>, host: Vec<u8>) -> Result<Vec<u8>> {
        source.check_stream(self)?;
        let bytes = source.len();
        let held = host.len();
        if host.capacity() - held < bytes {
            return Err(Error::Invalid("GPU readback destination is shorter than its source"));
        }
        if bytes == 0 {
            return Ok(host);
        }
        if self.is_capturing()? {
            return Err(Error::Unsupported(
                "host readback during native graph capture is not supported",
            ));
        }
        let mut host = Rc::new(host);
        // SAFETY: the spare capacity begins `held` bytes into the allocation.
        let pointer = unsafe { Rc::get_mut(&mut host).expect("sole owner").as_mut_ptr().add(held) };
        drop(source.device_ptr(self)?);
        let lease = source.lease_read(core::slice::from_ref(&(0..bytes)))?;
        let extent = DIRECT_EXTENT_BYTES;
        let mut reading = VecDeque::with_capacity(DIRECT_WINDOW);
        // Ending a registration can wait for every stream of the device, which
        // would hold up the extent in flight, so all of them end after the last.
        let mut read = Vec::new();
        let mut next = 0;
        loop {
            while next < bytes && reading.len() < DIRECT_WINDOW {
                let lead = if next == 0 {
                    pointer.align_offset(DIRECT_BOUNDARY)
                } else {
                    0
                };
                let range = next..bytes.min(next.saturating_add(lead).saturating_add(extent));
                // SAFETY: the range lies inside the allocation of `host`, which
                // holds at least `bytes` and stays where it is while owned.
                let target = unsafe { pointer.add(range.start) };
                reading.push_back(self.read_extent(lease.slice(range.clone())?, target, &host)?);
                next = range.end;
            }
            let Some(oldest) = reading.pop_front() else {
                break;
            };
            read.push(oldest.await?);
            self.context().check_err()?;
        }
        drop(read);
        drop(lease);
        let mut host = Rc::try_unwrap(host)
            .map_err(|_| Error::Invalid("host memory of a read is retained by a registration that did not end"))?;
        // SAFETY: the completed extents wrote the `bytes` bytes after the
        // `held` the allocation had, and it holds that many.
        unsafe { host.set_len(held + bytes) };
        Ok(host)
    }
    /// Register `source.len()` bytes at `target` and submit the read that fills
    /// them. The completion ends the registration once the card is done with it.
    fn read_extent(
        self: &Rc<Self>,
        source: ReadLease<B>,
        target: *mut u8,
        host: &Rc<Vec<u8>>,
    ) -> Result<Completion<B, Registered<B>>> {
        // A capture begun since the extent before would record this copy.
        if self.is_capturing()? {
            return Err(Error::Unsupported(
                "host readback during native graph capture is not supported",
            ));
        }
        let (device, permission) = source.into_parts();
        let bytes = device.len();
        let pointer = permission.prepare(&device, self, false)?;
        self.context().bind_to_thread()?;
        // SAFETY: the caller owns `bytes` writable bytes at `target` through
        // `host`, whose allocation neither moves nor is accessed while it is
        // owned here. The registration ends before the last owner lets go.
        unsafe { B::host_register(&self.context().native, target.cast(), bytes, false)? };
        let registered = Registered {
            pointer: target,
            device: self.context().clone(),
            host: Some(host.clone()),
        };
        let mut event = match self.context().completion_mode() {
            CompletionMode::Cooperative => Some(self.context().acquire_completion_event()?),
            CompletionMode::Blocking => None,
        };
        let mut pending = Submitted {
            value: Some((registered, device, permission)),
            stream: self.clone(),
            pool: None,
            enqueued: None,
        };
        crate::profiling::copy(self, crate::profiling::Direction::D2H, bytes, || unsafe {
            B::dtoh(&self.context().native, self.raw(), target.cast(), pointer, bytes)
        })
        .and_then(|()| match event.as_mut() {
            Some(event) => event.record(self),
            None => self.synchronize(),
        })?;
        let (registered, device, permission) = pending.value.take().expect("submitted payload");
        let completion = match event {
            Some(event) => Completion::new(event).retain(registered),
            None => Completion::completed(registered),
        }
        .keep_alive((device, permission));
        #[cfg(feature = "fastrace")]
        let completion = completion.trace_transfer(self, "d2h", bytes);
        Ok(completion)
    }
}
/// Local GPU registration plus an exclusive runtime-owned byte region. File I/O
/// and DMA retain the region and registration until their real completion.
/// Splitting consumes the original lease; siblings cannot access each other's bytes.
/// ```compile_fail
/// use clumsy_gpu_driver::{GpuBackend,HostSlot};
/// fn require_send<T:Send>() {}
/// fn invalid<B:GpuBackend>() {require_send::<HostSlot<B>>();}
/// ```
pub struct HostSlot<B: GpuBackend> {
    buffer: ReadBuffer,
    pool: Rc<Pool<B>>,
}
impl<B: GpuBackend> HostSlot<B> {
    /// The registration that owns this lease, not a new allocation.
    pub fn pool(&self) -> TransferPool<B> {
        TransferPool {
            inner: self.pool.clone(),
        }
    }
    /// Upload through this exact reservation on its own stream.
    pub async fn clone_htod_async<T: MemoryValue>(self, values: &[T]) -> Result<Buffer<B, T>> {
        self.pool()
            .stream()
            .clone_htod_staged(values, |bytes| self.exact(bytes))
            .await
    }
    /// Read back through this exact reservation on its own stream.
    ///
    /// # Safety
    /// The initialization and writable destination requirements of
    /// [`TransferPool::download_raw_async`] apply here too.
    pub async unsafe fn download_raw_async(self, source: Buffer<B, u8>, dst: *mut [u8]) -> Result<()> {
        // SAFETY: the caller provides the shared staged readback contract.
        unsafe {
            self.pool()
                .stream()
                .download_raw_staged(source, dst, |bytes| self.exact(bytes))
                .await
        }
    }
    fn exact(self, bytes: usize) -> Result<Option<Self>> {
        if self.len() != bytes {
            return Err(Error::Invalid("staging region and transfer extents differ"));
        }
        Ok(Some(self))
    }
    /// The lease by itself, for the owner that [lent](TransferPool::lend) it.
    pub fn into_buffer(self) -> ReadBuffer {
        self.buffer
    }
    pub fn allocation(&self) -> BufferAllocation {
        self.buffer.allocation()
    }
    pub fn range(&self) -> core::ops::Range<usize> {
        self.buffer.range()
    }
    pub fn len(&self) -> usize {
        self.buffer.len()
    }
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }
    /// Select a shorter transfer prefix without changing the registered allocation.
    pub fn truncate(&mut self, bytes: usize) {
        self.buffer.truncate(bytes);
    }
    pub fn as_bytes(&self) -> ReadBytes<'_> {
        self.buffer.as_bytes()
    }
    pub fn as_bytes_mut(&mut self) -> ReadBytesMut<'_> {
        self.buffer.as_bytes_mut()
    }
    /// Retain this exclusive slot as immutable shared upload backing. No mutable
    /// lease can be reacquired until the final frozen owner/transfer is released.
    pub fn freeze(self) -> PinnedHost<B> {
        let pointer = self.as_bytes().as_ptr();
        PinnedHost {
            slot: Rc::new(self),
            pointer,
        }
    }
    pub fn split_at(self, at: usize) -> std::io::Result<(Self, Self)> {
        let Self { buffer, pool } = self;
        let (left, right) = buffer.split_at(at)?;
        Ok((
            Self {
                buffer: left,
                pool: pool.clone(),
            },
            Self { buffer: right, pool },
        ))
    }
    pub fn join(self, other: Self) -> std::io::Result<Self> {
        if !Rc::ptr_eq(&self.pool, &other.pool) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "host regions use different registrations",
            ));
        }
        Ok(Self {
            buffer: self.buffer.join(other.buffer)?,
            pool: self.pool,
        })
    }
}
// All byte access is delegated to the exclusive runtime region. Keeping the
// registration in this local owner also covers cancellation of native file I/O.
unsafe impl<B: GpuBackend> IoBuf for HostSlot<B> {
    fn read_ptr(&self) -> *const u8 {
        self.buffer.read_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.buffer.bytes_init()
    }
}
unsafe impl<B: GpuBackend> IoBufMut for HostSlot<B> {
    fn write_ptr(&mut self) -> *mut u8 {
        self.buffer.write_ptr()
    }
    fn bytes_total(&mut self) -> usize {
        self.buffer.bytes_total()
    }
    unsafe fn set_init(&mut self, n: usize) {
        unsafe {
            self.buffer.set_init(n);
        }
    }
}

/// Immutable registered bytes backed by the existing transfer pool. Clones share
/// one checked-out slot and its registration, not another allocation or payload.
pub struct PinnedHost<B: GpuBackend> {
    slot: Rc<HostSlot<B>>,
    pointer: *const u8,
}
impl<B: GpuBackend> Clone for PinnedHost<B> {
    fn clone(&self) -> Self {
        Self {
            slot: self.slot.clone(),
            pointer: self.pointer,
        }
    }
}
impl<B: GpuBackend> PinnedHost<B> {
    pub fn len(&self) -> usize {
        self.slot.len()
    }
    pub fn is_empty(&self) -> bool {
        self.slot.is_empty()
    }
    pub fn is_unique(&self) -> bool {
        Rc::strong_count(&self.slot) == 1
    }
    pub fn as_bytes(&self) -> &[u8] {
        // freeze consumes the only mutable lease. The busy slot cannot be
        // reacquired and its mapping cannot move while any frozen owner exists.
        unsafe { core::slice::from_raw_parts(self.pointer, self.len()) }
    }
    /// Submit a copy on the registration's stream. The completion retains both
    /// immutable source and destination; queue it to reclaim them asynchronously.
    pub fn upload(&self, device: Buffer<B, u8>) -> Result<Completion<B, (Self, Buffer<B, u8>)>> {
        let pool = &self.slot.pool;
        let stream = &pool.stream;
        if pool.failure.get() {
            return Err(Error::Invalid("transfer pool has a failed submission"));
        }
        if self.len() != device.len() {
            return Err(Error::Invalid("pinned upload extent differs"));
        }
        if stream.is_capturing()? {
            return Err(Error::Unsupported("pinned upload during capture"));
        }
        let (device, permission) = device.lease_write(0..device.len())?.into_parts();
        let pointer = permission.prepare(&device, stream, true)?;
        let mut event = match stream.context().completion_mode() {
            CompletionMode::Cooperative => Some(stream.context().acquire_completion_event()?),
            CompletionMode::Blocking => None,
        };
        let mut pending = Submitted {
            value: Some((self.clone(), device, permission)),
            stream: stream.clone(),
            pool: Some(pool.clone()),
            enqueued: None,
        };
        let result = (|| {
            let (host, _, _) = pending.value.as_mut().expect("pinned upload");
            if !host.is_empty() {
                crate::profiling::copy(stream, crate::profiling::Direction::H2D, host.len(), || unsafe {
                    B::htod(
                        &stream.context().native,
                        stream.raw(),
                        pointer,
                        host.pointer.cast(),
                        host.len(),
                    )
                })?;
            }
            match event.as_mut() {
                Some(event) => event.record(stream),
                None => stream.synchronize(),
            }
        })();
        if let Err(error) = result {
            pool.failure.set(true);
            return Err(error);
        }
        let (host, device, permission) = pending.value.take().expect("pinned upload");
        // Existing pinned-weight consumers may enqueue immediately on the home
        // stream. The copy is already ordered there; a later cross-stream lease
        // records its producer after this upload. A different copy stream still
        // needs the exclusive permission until completion is observed.
        let permission = if Rc::ptr_eq(device.stream(), stream) {
            drop(permission);
            None
        } else {
            Some(permission)
        };
        let payload = (host, device);
        let completion = match event {
            Some(event) => Completion::new(event).retain(payload),
            None => Completion::completed(payload),
        }
        .keep_alive(permission);
        #[cfg(feature = "fastrace")]
        let completion = completion.trace_transfer(stream, "h2d", self.len());
        Ok(completion)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lane<B: GpuBackend>() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let slots = ReadBuffers::new(4 << 20, 4)?;
        let first = TransferPool::over(Device::<B>::new(0)?.new_stream()?, slots.unleased())?;
        let guard = Rc::downgrade(&first.inner._registrations[0]);
        let transfer = |pool: &TransferPool<B>, slot, byte: u8| -> Result<ReadBuffer> {
            let source = pool.stream().clone_htod(&[byte; 16])?;
            let (host, _) = clumsy_runtime::block_on(pool.download(pool.lend(slot)?, source)?)?;
            assert_eq!(host.as_bytes(), &[byte; 16]);
            Ok(host.into_buffer())
        };
        let slot = transfer(&first, slots.acquire(16)?, 7)?;
        let second = TransferPool::over(Device::<B>::new(0)?.new_stream()?, slots.unleased())?;
        assert!(Rc::ptr_eq(
            &first.inner._registrations[0],
            &second.inner._registrations[0]
        ));
        drop(first);
        let slot = transfer(&second, slot, 29)?;
        assert_eq!(slots.number(&slot), Some(0));
        drop(second);
        assert!(guard.upgrade().is_none(), "the mapping must not keep a backend alive");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA registered host memory"]
    fn cuda_lane_registration_across_owners() -> std::result::Result<(), Box<dyn std::error::Error>> {
        lane::<crate::Cuda>()
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires HIP registered host memory"]
    fn hip_lane_registration_across_owners() -> std::result::Result<(), Box<dyn std::error::Error>> {
        lane::<crate::Hip>()
    }
}
