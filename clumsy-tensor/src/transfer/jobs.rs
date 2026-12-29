//! Bounded local jobs over persistent copy streams and registered staging.
#[cfg(test)]
mod tests;

use crate::{
    Device,
    DeviceRef,
    HostBuffers,
    ReadRange,
    Result,
    WriteRange,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_runtime::sync::LocalSemaphore;
use std::{
    cell::{
        Cell,
        OnceCell,
        RefCell,
    },
    future::Future,
    pin::Pin,
    rc::{
        Rc,
        Weak,
    },
    task::{
        Context as TaskContext,
        Poll,
        Waker,
    },
};

/// Movement counters count actual copies, including staging-to-final host bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransferStats {
    pub device_to_host_bytes: u64,
    pub host_to_device_bytes: u64,
    pub host_copy_bytes: u64,
    pub device_copy_bytes: u64,
    pub operations: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct TransferLimits {
    pub jobs: usize,
    pub retained_bytes: u64,
    pub staging_bytes: usize,
    pub staging_slots: usize,
}
/// Capacity is deliberately a normal admission result, before page pins or DMA.
#[derive(Debug, thiserror::Error)]
#[error("asynchronous transfer capacity exhausted ({jobs} jobs, {bytes} retained bytes available)")]
pub struct TransferCapacity {
    pub jobs: usize,
    pub bytes: u64,
}

struct CopyOwner {
    buffers: HostBuffers,
    slots: LocalSemaphore,
    file_registration: OnceCell<clumsy_runtime::fs::RegisteredBuffers>,
}
struct State {
    identity: Rc<()>,
    limits: TransferLimits,
    copies: Vec<CopyOwner>,
    jobs: Cell<usize>,
    bytes: Cell<u64>,
    peak_jobs: Cell<usize>,
    peak_bytes: Cell<u64>,
    stats: Cell<TransferStats>,
    idle: RefCell<Vec<Weak<IdleWaiter>>>,
}
struct IdleWaiter(RefCell<Option<Waker>>);
#[derive(Clone)]
pub struct TransferQueue(Rc<State>);
pub struct TransferPermit {
    queue: TransferQueue,
    bytes: u64,
}
/// Dropping interest detaches work. There is intentionally no abort operation:
/// the worker owns every submitted completion until it resolves on this thread.
pub struct TransferJob<T>(clumsy_runtime::JoinHandle<TransferResult<T>>);
/// Completed but unconsumed results still occupy the job and byte reservation.
pub struct TransferResult<T> {
    value: Result<T>,
    _permit: TransferPermit,
}
impl TransferQueue {
    pub fn new(devices: &[Device], limits: TransferLimits) -> Result<Self> {
        ensure!(
            limits.jobs > 0 && limits.staging_bytes > 0 && limits.staging_slots > 0,
            "transfer limits must be nonzero"
        );
        let mut copies: Vec<CopyOwner> = Vec::new();
        for device in devices {
            if !copies
                .iter()
                .any(|copy| copy.buffers.device().same_device(&device.as_ref()))
            {
                copies.push(CopyOwner {
                    buffers: HostBuffers::with_copy_stream(device.clone(), limits.staging_bytes, limits.staging_slots)?,
                    slots: LocalSemaphore::new(limits.staging_slots),
                    file_registration: OnceCell::new(),
                });
            }
        }
        Ok(Self(Rc::new(State {
            identity: Rc::new(()),
            limits,
            copies,
            jobs: Cell::new(0),
            bytes: Cell::new(0),
            peak_jobs: Cell::new(0),
            peak_bytes: Cell::new(0),
            stats: Cell::new(TransferStats::default()),
            idle: RefCell::new(Vec::new()),
        })))
    }
    pub fn reserve(&self, bytes: u64) -> Result<TransferPermit> {
        let jobs = self.0.jobs.get();
        let used = self.0.bytes.get();
        if jobs >= self.0.limits.jobs || bytes > self.0.limits.retained_bytes.saturating_sub(used) {
            return Err(TransferCapacity {
                jobs: self.0.limits.jobs.saturating_sub(jobs),
                bytes: self.0.limits.retained_bytes.saturating_sub(used),
            }
            .into());
        }
        self.0.jobs.set(jobs + 1);
        self.0.bytes.set(used + bytes);
        self.0.peak_jobs.set(self.0.peak_jobs.get().max(jobs + 1));
        self.0.peak_bytes.set(self.0.peak_bytes.get().max(used + bytes));
        Ok(TransferPermit {
            queue: self.clone(),
            bytes,
        })
    }
    pub fn jobs(&self) -> usize {
        self.0.jobs.get()
    }
    /// Join every admitted worker, including one detached by cancellation
    /// during plan validation. A completed caller-owned result is still work.
    pub async fn idle(&self) {
        let waiter = Rc::new(IdleWaiter(RefCell::new(None)));
        let mut registered = false;
        std::future::poll_fn(|cx| {
            if self.jobs() == 0 {
                return Poll::Ready(());
            }
            *waiter.0.borrow_mut() = Some(cx.waker().clone());
            if !registered {
                let mut idle = self.0.idle.borrow_mut();
                idle.retain(|waiter| waiter.strong_count() != 0);
                idle.push(Rc::downgrade(&waiter));
                registered = true;
            }
            Poll::Pending
        })
        .await
    }
    pub fn retained_bytes(&self) -> u64 {
        self.0.bytes.get()
    }
    pub fn peak_jobs(&self) -> usize {
        self.0.peak_jobs.get()
    }
    pub fn peak_retained_bytes(&self) -> u64 {
        self.0.peak_bytes.get()
    }
    pub fn staging_bytes(&self) -> usize {
        self.0.copies.iter().map(|copy| copy.buffers.allocated_bytes()).sum()
    }
    pub fn peak_staging_slots(&self) -> usize {
        self.0.copies.iter().map(|copy| copy.buffers.peak_checked_out()).sum()
    }
    pub fn chunk_bytes(&self) -> usize {
        self.0.limits.staging_bytes
    }
    pub fn stats(&self) -> TransferStats {
        self.0.stats.get()
    }
    /// One snapshot per pool in stable device order. Pools without a lazy file
    /// registration report zero so a later registration cannot shift another pool.
    pub fn file_io_stats(&self) -> Box<[clumsy_runtime::fs::IoStats]> {
        self.0
            .copies
            .iter()
            .map(|copy| copy.file_registration.get().map(|r| r.io_stats()).unwrap_or_default())
            .collect()
    }
    pub fn observation_identity(&self) -> Weak<()> {
        Rc::downgrade(&self.0.identity)
    }
    pub fn file_registration_errors(&self) -> Vec<String> {
        self.0
            .copies
            .iter()
            .filter_map(|copy| {
                copy.file_registration
                    .get()
                    .and_then(|r| r.unavailable_reason())
                    .map(|error| error.to_string())
            })
            .collect()
    }
    fn registration(copy: &CopyOwner) -> &clumsy_runtime::fs::RegisteredBuffers {
        copy.file_registration
            .get_or_init(|| clumsy_runtime::fs::RegisteredBuffers::new(copy.buffers.allocations()))
    }
    /// Pipeline bounded D2H slots with exact writes. A slot remains exclusively
    /// leased through both stages, including ordinary worker-I/O fallback.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "transfer.file_write"))]
    pub async fn download_file(
        &self,
        source: &ReadRange,
        file: &clumsy_runtime::fs::File,
        offset: u64,
    ) -> Result<Vec<super::FileChecksum>> {
        self.download_file_ranges(vec![(source.slice(0..source.len())?, offset)], file)
            .await
    }
    /// Schedule across codec parts and physical runs, as well as large-range
    /// chunks. Even a record smaller than the staging arena can fill both stages.
    pub async fn download_file_ranges(
        &self,
        ranges: Vec<(ReadRange, u64)>,
        file: &clumsy_runtime::fs::File,
    ) -> Result<Vec<super::FileChecksum>> {
        use futures_util::{
            StreamExt,
            stream,
        };
        use sha2::{
            Digest,
            Sha256,
        };
        let mut chunks = Vec::new();
        for (source, offset) in ranges {
            for start in (0..source.len()).step_by(self.chunk_bytes()) {
                chunks.push((
                    source.slice(start..source.len().min(start + self.chunk_bytes()))?,
                    offset
                        .checked_add(start as u64)
                        .context("file transfer offset overflow")?,
                ));
            }
        }
        let mut work = stream::iter(chunks.into_iter().map(|(source, offset)| async move {
            let copy = self.copy_owner(source.device())?;
            let registration = Self::registration(copy);
            let _slot = copy.slots.acquire().await;
            let slot = copy.buffers.download_slot(&source).await?;
            let mut stats = self.0.stats.get();
            stats.operations += 1;
            if matches!(source.device(), DeviceRef::Cpu) {
                stats.host_copy_bytes += source.len() as u64;
            } else {
                stats.device_to_host_bytes += source.len() as u64;
            }
            self.0.stats.set(stats);
            let checksum = super::FileChecksum {
                offset,
                bytes: source.len(),
                sha256: Sha256::digest(slot.bytes()).into(),
            };
            let completion = clumsy_runtime::fs::WriteRequest::new((), file.clone(), checksum.offset, slot)
                .registered(registration, clumsy_runtime::fs::FixedIo::Prefer)
                .write()
                .await;
            completion.result?;
            drop(completion.buffer);
            Ok::<_, anyhow::Error>(checksum)
        }))
        .buffer_unordered(self.0.limits.staging_slots);
        let mut result = Vec::new();
        let mut failure = None;
        // Drain every admitted operation on failure before releasing file/page
        // ownership. Publication remains the caller's all-or-nothing decision.
        while let Some(value) = work.next().await {
            match value {
                Ok(value) => result.push(value),
                Err(error) => {
                    failure.get_or_insert(error);
                }
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        result.sort_by_key(|part| part.offset);
        Ok(result)
    }
    /// Read opaque saved ranges into one original host slot, then upload that
    /// slot. Adjacent regions are coalesced independently of KV allocation pages.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "transfer.file_read"))]
    pub async fn upload_stored(&self, source: Vec<super::StoredBytes>, target: WriteRange) -> Result<()> {
        use super::StoredBytes;
        if source.iter().all(|value| value.tensor().is_some()) {
            return self
                .upload_with(target, |output| {
                    let mut offset = 0;
                    for value in &source {
                        let bytes = value.as_tensor()?.as_slice::<u8>()?;
                        let end = offset + bytes.len();
                        ensure!(end <= output.len(), "stored gather exceeds destination");
                        output[offset..end].copy_from_slice(&bytes);
                        offset = end;
                    }
                    ensure!(offset == output.len(), "stored gather is incomplete");
                    Ok(())
                })
                .await;
        }
        let bytes = target.len();
        ensure!(bytes <= self.chunk_bytes(), "stored upload exceeds staging extent");
        let copy = self.copy_owner(target.device())?;
        let native = !matches!(target.device(), DeviceRef::Cpu);
        let _permit = copy.slots.acquire().await;
        let mut remaining = copy
            .buffers
            .try_acquire_slot(bytes)?
            .context("admitted transfer slot unavailable")?;
        let mut completed: Option<crate::pool::host::Slot> = None;
        for value in StoredBytes::coalesce(source) {
            value.validate()?;
            ensure!(value.len() <= remaining.len(), "stored gather exceeds destination");
            let (mut part, rest) = remaining.split_at(value.len())?;
            remaining = rest;
            match value {
                StoredBytes::Host(value) => {
                    part.bytes_mut().copy_from_slice(&value.as_slice::<u8>()?);
                    let mut stats = self.0.stats.get();
                    stats.host_copy_bytes += part.len() as u64;
                    self.0.stats.set(stats);
                }
                StoredBytes::File { backing, offset, .. } => {
                    let read = clumsy_runtime::fs::ReadRequest::new((), backing.file().clone(), offset, part)
                        .checked(backing.expected())
                        .registered(Self::registration(copy), clumsy_runtime::fs::FixedIo::Prefer)
                        .read()
                        .await;
                    read.result?;
                    part = read.buffer;
                }
            }
            completed = Some(match completed {
                Some(previous) => previous.join(part)?,
                None => part,
            });
        }
        ensure!(remaining.len() == 0, "stored gather is incomplete");
        let slot = match completed {
            Some(slot) => slot.join(remaining)?,
            None => remaining,
        };
        copy.buffers.upload_slot(slot, target).await?;
        let mut stats = self.0.stats.get();
        stats.operations += 1;
        if native {
            stats.host_to_device_bytes += bytes as u64;
        } else {
            stats.host_copy_bytes += bytes as u64;
        }
        self.0.stats.set(stats);
        Ok(())
    }
    pub async fn upload_stored_batch(&self, pieces: Vec<(Vec<super::StoredBytes>, WriteRange)>) -> Result<()> {
        use futures_util::{
            StreamExt,
            stream,
        };
        let mut work = stream::iter(
            pieces
                .into_iter()
                .map(|(source, target)| self.upload_stored(source, target)),
        )
        .buffer_unordered(self.0.limits.staging_slots);
        let mut failure = None;
        while let Some(result) = work.next().await {
            if let Err(error) = result {
                failure.get_or_insert(error);
            }
        }
        match failure {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
    /// Compare shared codec parameters without materializing saved file payload.
    pub async fn compare_stored(&self, source: &super::StoredBytes, expected: &crate::Tensor) -> Result<()> {
        ensure!(
            expected.dtype() == crate::DType::U8 && expected.numel() == source.len(),
            "parameter extent mismatch"
        );
        let super::StoredBytes::File { backing, offset, bytes } = source else {
            ensure!(
                source.as_tensor()?.as_slice::<u8>()? == expected.as_slice::<u8>()?,
                "encoded parameter bytes differ"
            );
            return Ok(());
        };
        let copy = self.0.copies.first().context("transfer queue has no staging owner")?;
        for start in (0..*bytes).step_by(self.chunk_bytes()) {
            let end = (*bytes).min(start + self.chunk_bytes());
            let _permit = copy.slots.acquire().await;
            let slot = copy
                .buffers
                .try_acquire_slot(end - start)?
                .context("admitted transfer slot unavailable")?;
            let read = clumsy_runtime::fs::ReadRequest::new((), backing.file().clone(), offset + start as u64, slot)
                .checked(backing.expected())
                .registered(Self::registration(copy), clumsy_runtime::fs::FixedIo::Prefer)
                .read()
                .await;
            read.result?;
            ensure!(
                read.buffer.bytes() == &expected.as_slice::<u8>()?[start..end],
                "encoded parameter bytes differ"
            );
        }
        Ok(())
    }
    /// Download the complete contiguous value that owns this lease into one
    /// correctly aligned final CPU allocation. Encoded sparse plans use
    /// download_into instead.
    pub async fn download_value(&self, source: &ReadRange) -> Result<crate::Tensor> {
        ensure!(
            source.range == source.owner.byte_span()?,
            "value download needs the complete tensor view"
        );
        let mut allocation = crate::CpuAllocation::new(source.len(), 64)?;
        // SAFETY: this unpublished exact allocation has no aliases. Initialize
        // bytes before forming a byte slice; typed publication follows full DMA.
        let bytes = unsafe {
            core::ptr::write_bytes(allocation.as_mut_ptr(), 0, source.len());
            core::slice::from_raw_parts_mut(allocation.as_mut_ptr(), source.len())
        };
        self.download_into(source, bytes).await?;
        // SAFETY: the complete original dense value was copied without changing
        // its representation into aligned backing of exactly the same extent.
        crate::Tensor::from_storage(
            unsafe { crate::Storage::initialized(source.owner.dtype(), crate::storage::Allocation::Cpu(allocation)) },
            source.owner.layout().clone(),
            0,
        )
    }
    /// Restore an immutable dense CPU value through bounded staging into private
    /// destination storage. CPU consumers can retain the original allocation.
    #[allow(clippy::await_holding_refcell_ref)] // immutable source; upload owns each staging copy
    pub async fn upload_value(&self, source: &crate::Tensor, device: &Device) -> Result<crate::Tensor> {
        ensure!(
            matches!(source.device(), DeviceRef::Cpu),
            "value upload needs CPU backing"
        );
        ensure!(source.layout().is_contiguous(), "value upload needs a contiguous view");
        if matches!(device, Device::Cpu) {
            return Ok(source.clone());
        }
        let len = source
            .numel()
            .checked_mul(source.dtype().size_in_bytes())
            .context("value upload extent overflow")?;
        let target = crate::TensorMut::full(0u8, &[len], device).await?;
        let bytes = source.reinterpret_with_shape(crate::DType::U8, &[len])?;
        let bytes = bytes.as_slice::<u8>()?;
        for start in (0..len).step_by(self.chunk_bytes()) {
            let end = len.min(start + self.chunk_bytes());
            // SAFETY: disjoint exact bytes from the validated original value;
            // no destination view is published until all uploads have completed.
            self.upload(&bytes[start..end], unsafe { target.lease_write_bytes(start..end)? })
                .await?;
        }
        target
            .to_tensor()
            .reinterpret_with_shape(source.dtype(), &source.layout().dims().collect::<Vec<_>>())
    }
    pub fn record_device_copy(&self, bytes: u64) {
        let mut stats = self.0.stats.get();
        stats.device_copy_bytes += bytes;
        self.0.stats.set(stats);
    }
    pub fn record_snapshot_copy(&self, device: DeviceRef<'_>, bytes: u64) {
        let mut stats = self.0.stats.get();
        if matches!(device, DeviceRef::Cpu) {
            stats.host_copy_bytes += bytes;
        } else {
            stats.device_copy_bytes += bytes;
        }
        self.0.stats.set(stats);
    }
    fn copy_owner(&self, device: DeviceRef<'_>) -> Result<&CopyOwner> {
        self.0
            .copies
            .iter()
            .find(|copy| copy.buffers.device().same_device(&device))
            .context("transfer device was not registered with this queue")
    }
    /// Fill admitted final CPU backing without allocating intermediate tensors.
    /// Call from an owned job; each staging lease retires before the next chunk.
    pub async fn download_into(&self, source: &ReadRange, output: &mut [u8]) -> Result<()> {
        ensure!(source.len() == output.len(), "download output extent mismatch");
        self.download_chunks(source, |offset, bytes| {
            output[offset..offset + bytes.len()].copy_from_slice(bytes);
            Ok(())
        })
        .await
    }
    /// Visit each completed staging chunk before its slot is recycled. The
    /// synchronous consumer can scatter directly into independent final owners.
    pub async fn download_chunks(
        &self,
        source: &ReadRange,
        mut consume: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let copy = self.copy_owner(source.device())?;
        for start in (0..source.len()).step_by(self.chunk_bytes()) {
            let source = source.slice(start..source.len().min(start + self.chunk_bytes()))?;
            let _slot = copy.slots.acquire().await;
            copy.buffers
                .with_downloaded_range(&source, |bytes| consume(start, bytes))
                .await?;
            let mut stats = self.0.stats.get();
            stats.operations += 1;
            stats.host_copy_bytes += source.len() as u64;
            if !matches!(source.device(), DeviceRef::Cpu) {
                stats.device_to_host_bytes += source.len() as u64;
            }
            self.0.stats.set(stats);
            drop(_slot);
            if matches!(source.device(), DeviceRef::Cpu) {
                clumsy_runtime::yield_now().await;
            }
        }
        Ok(())
    }
    /// A private destination is claimed before submission. Callers split large
    /// destinations into disjoint chunk-sized leases during preparation.
    pub async fn upload(&self, source: &[u8], target: WriteRange) -> Result<()> {
        ensure!(source.len() == target.len(), "upload destination extent mismatch");
        self.upload_with(target, |output| {
            output.copy_from_slice(source);
            Ok(())
        })
        .await
    }
    /// Gather immutable host owners directly into one admitted staging chunk.
    /// The synchronous producer completes before native submission, so source
    /// borrows never cross DMA completion and pages need not share an allocation.
    pub async fn upload_with(&self, target: WriteRange, fill: impl FnOnce(&mut [u8]) -> Result<()>) -> Result<()> {
        let bytes = target.len();
        ensure!(bytes <= self.chunk_bytes(), "upload exceeds staging extent");
        let copy = self.copy_owner(target.device())?;
        if bytes == 0 {
            return Ok(());
        }
        let native = !matches!(target.device(), DeviceRef::Cpu);
        let _slot = copy.slots.acquire().await;
        copy.buffers.with_upload_range(target, fill).await?;
        let mut stats = self.0.stats.get();
        stats.operations += 1;
        stats.host_copy_bytes += bytes as u64;
        if native {
            stats.host_to_device_bytes += bytes as u64;
        }
        self.0.stats.set(stats);
        drop(_slot);
        if !native {
            clumsy_runtime::yield_now().await;
        }
        Ok(())
    }
}
impl TransferPermit {
    pub fn spawn<T: 'static>(self, work: impl Future<Output = Result<T>> + 'static) -> TransferJob<T> {
        TransferJob(clumsy_runtime::spawn(async move {
            TransferResult {
                value: work.await,
                _permit: self,
            }
        }))
    }
}
impl Drop for TransferPermit {
    fn drop(&mut self) {
        self.queue.0.jobs.set(self.queue.0.jobs.get() - 1);
        self.queue.0.bytes.set(self.queue.0.bytes.get() - self.bytes);
        if self.queue.jobs() == 0 {
            let idle = std::mem::take(&mut *self.queue.0.idle.borrow_mut());
            for waiter in idle.into_iter().filter_map(|waiter| waiter.upgrade()) {
                if let Some(waker) = waiter.0.borrow_mut().take() {
                    waker.wake();
                }
            }
        }
    }
}
impl<T> TransferJob<T> {
    pub fn is_finished(&self) -> bool {
        self.0.is_finished()
    }
}
impl<T> Future for TransferJob<T> {
    type Output = Result<TransferResult<T>>;
    fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.get_mut().0)
            .poll(cx)
            .map(|result| result.map_err(Into::into))
    }
}
impl<T> TransferResult<T> {
    pub fn into_result(self) -> Result<T> {
        self.value
    }
}
