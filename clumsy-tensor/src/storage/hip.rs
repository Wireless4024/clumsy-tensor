//! Exact byte allocation; dtype remains in Storage. No host references to device data.
use super::CpuAllocation;
use crate::{
    HipDevice,
    Result,
};
use anyhow::Context;
use clumsy_kernels::hip::{
    HipSlice,
    UseGuard,
};

/// Exact-size HIP bytes for external kernels. Addresses are device-only and
/// must be used on the retained execution stream while access guards remain live.
pub struct HipAllocation {
    // No duplicate byte count. Empty tensors need no HIP allocation.
    pub(crate) data: Option<HipSlice<u8>>,
    pub(crate) device: HipDevice,
}
impl HipAllocation {
    /// Allocate uninitialized bytes. Initialize the entire range before publishing
    /// typed values, with writes ordered before reads on the retained stream.
    pub fn new(bytes: usize, device: &HipDevice) -> Result<Self> {
        let data = if bytes == 0 {
            None
        } else {
            // SAFETY: u8 accepts any written bits; this owner exposes no host view, `download` requires full prior
            // initialization, and device access goes through `read`/`write` guards on this retained stream.
            Some(unsafe { device.stream().alloc::<u8>(bytes) }.context("allocate HIP tensor bytes")?)
        };
        Ok(Self {
            data,
            device: device.clone(),
        })
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::storage::hip::copy"))]
    pub fn copy(bytes: &[u8], device: &HipDevice) -> Result<Self> {
        let data = if bytes.is_empty() {
            None
        } else {
            Some(device.upload(bytes).context("copy tensor bytes to HIP")?)
        };
        Ok(Self {
            data,
            device: device.clone(),
        })
    }
    pub(crate) async fn copy_async(bytes: &[u8], device: &HipDevice) -> Result<Self> {
        let data = if bytes.is_empty() {
            None
        } else {
            let copied = match device.staging_pool(bytes.len())? {
                Some(pool) => pool.clone_htod_async(bytes).await,
                None => device.stream().clone_htod_async(bytes).await,
            };
            Some(copied.context("copy tensor bytes to HIP")?)
        };
        Ok(Self {
            data,
            device: device.clone(),
        })
    }
    pub fn num_bytes(&self) -> usize {
        self.data.as_ref().map_or(0, HipSlice::len)
    }
    pub fn device(&self) -> &HipDevice {
        &self.device
    }
    /// The alignment of the device address these bytes start at. An empty allocation is
    /// aligned for everything.
    pub fn alignment(&self) -> usize {
        self.data.as_ref().map_or(1 << (usize::BITS - 1), HipSlice::alignment)
    }
    /// Export the entire allocation for exclusive writes on Linux. Close the
    /// returned owner before publishing initialized storage or using the GPU.
    #[cfg(target_os = "linux")]
    pub fn export_dma_buf(&mut self) -> Result<clumsy_runtime::buf::DmaBuf> {
        crate::capture::reject("HIP DMA-BUF export inside capture")?;
        self.data
            .as_ref()
            .context("cannot export an empty HIP allocation")?
            .export_dma_buf()
            .context("export HIP DMA-BUF")
    }
    /// Bind only the declared initialized read ranges, in allocation bytes.
    /// # Safety
    /// Every access through the returned address must stay within these ranges.
    pub unsafe fn read_ranges(&self, ranges: &[core::ops::Range<usize>]) -> Result<(u64, UseGuard<'_>)> {
        match &self.data {
            Some(data) => {
                // SAFETY: the caller confines the submitted reads to ranges;
                // the returned guard retains this allocation through enqueue.
                Ok(unsafe { data.device_ptr_ranges(self.device.stream(), clumsy_runtime::buf::Access::Read, ranges)? })
            }
            None => {
                anyhow::ensure!(
                    ranges.iter().all(|r| r.start == 0 && r.end == 0),
                    "range outside empty allocation"
                );
                Ok((0, UseGuard::empty()))
            }
        }
    }
    /// Bind only the declared writable ranges, in allocation bytes.
    /// # Safety
    /// Every read or write through the returned address must stay within these ranges.
    pub unsafe fn write_ranges(&mut self, ranges: &[core::ops::Range<usize>]) -> Result<(u64, UseGuard<'_>)> {
        match &self.data {
            Some(data) => {
                Ok(
                    // SAFETY: the caller confines the submitted writes to ranges;
                    // the returned guard retains this allocation through enqueue.
                    unsafe {
                        data.device_ptr_ranges(self.device.stream(), clumsy_runtime::buf::Access::Write, ranges)?
                    },
                )
            }
            None => {
                anyhow::ensure!(
                    ranges.iter().all(|r| r.start == 0 && r.end == 0),
                    "range outside empty allocation"
                );
                Ok((0, UseGuard::empty()))
            }
        }
    }
    /// Keep the returned guard until all reads using this address are enqueued.
    /// Empty allocations return a null address and a no-op guard; do not dereference.
    pub fn read(&self) -> (u64, UseGuard<'_>) {
        match &self.data {
            Some(data) => {
                let (ptr, guard) = data
                    .device_ptr(self.device.stream())
                    .expect("allocation retains its stream");
                (ptr, guard)
            }
            None => (0, UseGuard::empty()),
        }
    }
    /// Keep the returned guard until all writes using this address are enqueued.
    /// Keeps this allocation borrowed through submission on its own stream; no host wait.
    pub fn write(&mut self) -> (u64, UseGuard<'_>) {
        match &mut self.data {
            Some(data) => {
                let (ptr, guard) = data
                    .device_ptr_mut(self.device.stream())
                    .expect("allocation retains its stream");
                (ptr, guard)
            }
            None => (0, UseGuard::empty()),
        }
    }
    /// # Safety
    /// The full byte extent must be initialized and visible to the owning stream,
    /// or its initialization must have been successfully enqueued on that stream.
    /// All safe callers read published, immutable Storage on its owning stream.
    pub async unsafe fn download(&self) -> Result<CpuAllocation> {
        let work = async {
            super::download_native(
                self.data.as_ref(),
                self.device.stream(),
                self.device.staging_pool(self.num_bytes())?,
            )
            .await
            .context("copy tensor bytes from HIP")
        };
        // Instrument the future directly to preserve the unsafe async signature.
        #[cfg(feature = "fastrace")]
        let work = fastrace::future::FutureExt::in_span(
            work,
            fastrace::Span::enter_with_local_parent("clumsy_tensor::storage::hip::download"),
        );
        work.await
    }
    /// Read `count` bytes of this allocation from `start` on into the room of
    /// `into`, which comes back holding them and nothing else. A value that a
    /// free retained staging slot holds crosses that slot. Any other is read
    /// straight into the room, which the driver registers for the read. A range
    /// that passes the allocation, or the room, is refused before anything is
    /// read. The room is not given back when the read fails.
    /// # Safety
    /// As [`Self::download`] for the bytes read.
    pub(crate) async unsafe fn read_into(&self, start: usize, count: usize, mut into: Vec<u8>) -> Result<Vec<u8>> {
        let end = start.checked_add(count).context("range passes the address space")?;
        into.clear();
        anyhow::ensure!(into.capacity() >= count, "room is shorter than the range");
        let Some(data) = &self.data else {
            anyhow::ensure!(end == 0, "range outside empty allocation");
            return Ok(into);
        };
        let data = data.slice(start..end)?;
        let pool = self.device.staging_pool(count)?;
        let work = async {
            let read: Result<Vec<u8>> = match pool {
                Some(pool) => {
                    let bytes = core::ptr::from_mut(&mut into.spare_capacity_mut()[..count]) as *mut [u8];
                    // SAFETY: the caller answers for the source. The room is
                    // this future's own and holds `count` bytes, which the
                    // completed read initialized.
                    unsafe {
                        pool.download_raw_async(data, bytes).await?;
                        into.set_len(count);
                    }
                    Ok(into)
                }
                None => Ok(self.device.stream().read_into(data, into).await?),
            };
            read.context("copy tensor bytes from HIP")
        };
        // Instrument the future directly to preserve the unsafe async signature.
        #[cfg(feature = "fastrace")]
        let work = fastrace::future::FutureExt::in_span(
            work,
            fastrace::Span::enter_with_local_parent("clumsy_tensor::storage::hip::download"),
        );
        work.await
    }
}
impl core::fmt::Debug for HipAllocation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HipAllocation")
            .field("bytes", &self.num_bytes())
            .field("device", &self.device)
            .finish()
    }
}
