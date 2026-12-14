//! Immutable CPU snapshots in registered slots, reused across queued uploads.
use super::TensorPool;
use crate::{
    Device,
    DynLayout,
    Result,
    Storage,
    StorageFormat,
    Tensor,
};
use anyhow::ensure;
use clumsy_gpu_driver::{
    GpuBackend,
    PinnedHost,
    Stream,
    TransferPool,
};
use std::rc::Rc;

#[derive(Clone)]
enum Bytes {
    Empty,
    #[cfg(feature = "cuda")]
    Cuda(PinnedHost<clumsy_gpu_driver::Cuda>),
    #[cfg(feature = "hip")]
    Hip(PinnedHost<clumsy_gpu_driver::Hip>),
}
/// An immutable, contiguous CPU snapshot registered for one execution owner.
/// A queued upload retains the same backing, even if the cache drops its handle.
/// This is not a mutable alias of the original Tensor. Pinning copies once;
/// repeated uploads do not allocate staging or copy the host payload.
#[derive(Clone)]
pub struct PinnedTensor {
    bytes: Bytes,
    device: Device,
    format: StorageFormat,
    layout: DynLayout,
}
fn pin<B: GpuBackend>(bytes: &[u8], stream: &Rc<Stream<B>>) -> Result<PinnedHost<B>> {
    let pool = TransferPool::new(stream.clone(), bytes.len(), 1)?;
    let mut host = pool.acquire(bytes.len())?;
    host.as_bytes_mut().copy_from_slice(bytes);
    Ok(host.freeze())
}
impl PinnedTensor {
    /// Fill final registered backing directly from checked checkpoint ranges.
    /// Gaps are initialized in place. Native io_uring reads fill this backing;
    /// the asynchronous file fallback copies from bounded worker staging.
    pub async fn read_ranges(
        upload: &super::UploadStream,
        format: StorageFormat,
        dims: &[usize],
        ranges: &[super::FileRange],
        observe: impl FnMut(crate::file_io::IoReport, bool),
    ) -> Result<Self> {
        Self::read_encoded_parts(upload, format, dims, ranges, &[], observe).await
    }
    /// Assemble FP8 headers, codes and scale grids directly in final registered
    /// backing. Invalid or incomplete scale ranges cannot publish a value.
    pub async fn read_encoded_parts(
        upload: &super::UploadStream,
        format: StorageFormat,
        dims: &[usize],
        ranges: &[super::FileRange],
        encoded: &[super::Fp8FileRegion],
        observe: impl FnMut(crate::file_io::IoReport, bool),
    ) -> Result<Self> {
        ensure!(
            cfg!(target_endian = "little"),
            "pinned upload requires native little-endian storage"
        );
        let count = format.bytes_for_shape(dims)?;
        let layout = DynLayout::contiguous(dims)?;
        super::loading::validate_encoded_parts(count, format, ranges, encoded)?;
        ensure!(
            !matches!(upload.kind, super::loading::UploadKind::Cpu),
            "pinning requires a CUDA/HIP execution owner"
        );
        let bytes = if count == 0 {
            Bytes::Empty
        } else {
            let pool = super::HostBuffers::on_stream(upload, count, 1)?;
            let host = pool
                .try_acquire_slot(count)?
                .expect("new final backing has one free slot");
            match super::loading::read_host_regions(host, ranges, encoded, observe).await? {
                #[cfg(feature = "cuda")]
                super::host::Slot::Cuda(host, _) => Bytes::Cuda(host.freeze()),
                #[cfg(feature = "hip")]
                super::host::Slot::Hip(host, _) => Bytes::Hip(host.freeze()),
                _ => unreachable!("pinned backing requires a native owner"),
            }
        };
        Ok(Self {
            bytes,
            device: upload.device.clone(),
            format,
            layout,
        })
    }
    /// Copy checked little-endian bytes into registered, immutable host storage.
    /// The caller accounts for these bytes in its host budget. Native registration
    /// can block/fail; no pageable fallback or second copy is hidden on failure.
    pub fn from_le_bytes(bytes: &[u8], format: StorageFormat, dims: &[usize], device: &Device) -> Result<Self> {
        crate::capture::reject("host pinning inside capture")?;
        ensure!(
            cfg!(target_endian = "little"),
            "pinned upload requires native little-endian storage"
        );
        let (layout, native) = super::import::validate(bytes, format, dims)?;
        let bytes = match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => {
                if native.is_empty() {
                    Bytes::Empty
                } else {
                    Bytes::Cuda(pin(&native, device.stream())?)
                }
            }
            #[cfg(feature = "hip")]
            Device::Hip(device) => {
                if native.is_empty() {
                    Bytes::Empty
                } else {
                    Bytes::Hip(pin(&native, device.stream())?)
                }
            }
            _ => anyhow::bail!("pinning requires a CUDA/HIP execution owner"),
        };
        Ok(Self {
            bytes,
            device: device.clone(),
            format,
            layout,
        })
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn as_bytes(&self) -> &[u8] {
        match &self.bytes {
            Bytes::Empty => &[],
            #[cfg(feature = "cuda")]
            Bytes::Cuda(bytes) => bytes.as_bytes(),
            #[cfg(feature = "hip")]
            Bytes::Hip(bytes) => bytes.as_bytes(),
        }
    }
    /// No other snapshot or in-flight upload retains this pinned backing.
    pub fn is_unique(&self) -> bool {
        match &self.bytes {
            Bytes::Empty => true,
            #[cfg(feature = "cuda")]
            Bytes::Cuda(bytes) => bytes.is_unique(),
            #[cfg(feature = "hip")]
            Bytes::Hip(bytes) => bytes.is_unique(),
        }
    }
    /// Enqueue on the selected owner without waiting for DMA completion.
    /// Requires an active local runtime for detached completion cleanup.
    pub fn to_device(&self) -> Result<Tensor> {
        TensorPool::new(0).load_pinned(self, self.as_bytes().len())
    }
    pub(super) async fn copy_to(
        &self,
        block: &mut super::PooledAllocation,
        format: StorageFormat,
        dims: &[usize],
    ) -> Result<()> {
        ensure!(
            self.device.as_ref().same_device(&block.device())
                && self.format == format
                && self.layout == DynLayout::contiguous(dims)?,
            "pinned snapshot and destination representation differ"
        );
        match (&self.bytes, block.allocation_mut()) {
            (Bytes::Empty, _) => {}
            #[cfg(feature = "cuda")]
            (Bytes::Cuda(host), crate::storage::Allocation::Cuda(value)) => {
                drop(
                    host.upload(value.data.as_ref().expect("nonempty import").slice(0..host.len())?)?
                        .await?,
                );
            }
            #[cfg(feature = "hip")]
            (Bytes::Hip(host), crate::storage::Allocation::Hip(value)) => {
                drop(
                    host.upload(value.data.as_ref().expect("nonempty import").slice(0..host.len())?)?
                        .await?,
                );
            }
            _ => anyhow::bail!("pinned snapshot device differs from destination"),
        };
        Ok(())
    }
}
impl Tensor {
    /// Copy a CPU tensor into an immutable registered snapshot. Original aliases
    /// remain independent: mutating them cannot race a later pinned upload.
    pub async fn pin_memory(&self, device: &Device) -> Result<PinnedTensor> {
        ensure!(
            matches!(self.device(), crate::DeviceRef::Cpu),
            "pin_memory requires a CPU tensor"
        );
        let dims = self.layout().dims().collect::<Vec<_>>();
        PinnedTensor::from_le_bytes(
            &self.to_le_bytes().await?,
            StorageFormat::Dense(self.dtype()),
            &dims,
            device,
        )
    }
}
impl TensorPool {
    /// Import a pinned snapshot on its owner stream. Full initialization is
    /// enqueued before publication; dependent operations use that same stream.
    /// An active local runtime owns source retention through the upload event.
    pub fn load_pinned(&self, source: &PinnedTensor, available: usize) -> Result<Tensor> {
        self.load_pinned_capacity(source, source.as_bytes().len(), available)
    }
    /// Upload only the pinned payload; unused raw U8 capacity is zeroed on-device.
    pub fn load_pinned_capacity(&self, source: &PinnedTensor, capacity: usize, available: usize) -> Result<Tensor> {
        crate::capture::reject("pinned import inside capture")?;
        let mut block = self.acquire_payload(
            source.format,
            source.as_bytes().len(),
            capacity,
            &source.device,
            available,
        )?;
        let submitted: Result<()> = match (&source.bytes, block.allocation_mut()) {
            (Bytes::Empty, _) => Ok(()),
            #[cfg(feature = "cuda")]
            (Bytes::Cuda(host), crate::storage::Allocation::Cuda(device)) => host
                .upload(
                    device
                        .data
                        .as_ref()
                        .expect("nonempty pinned import")
                        .slice(0..source.as_bytes().len())?,
                )
                .map(|done| done.queue())
                .map_err(Into::into),
            #[cfg(feature = "hip")]
            (Bytes::Hip(host), crate::storage::Allocation::Hip(device)) => host
                .upload(
                    device
                        .data
                        .as_ref()
                        .expect("nonempty pinned import")
                        .slice(0..source.as_bytes().len())?,
                )
                .map(|done| done.queue())
                .map_err(Into::into),
            _ => unreachable!("pinned import retains its execution owner"),
        };
        if let Err(error) = submitted {
            block.recycler = std::rc::Weak::new();
            return Err(error);
        }
        // SAFETY: the snapshot was validated for `source.format` when built, its upload into `0..len` was enqueued on
        // the block's own stream (`PinnedHost::upload` checks it; failure returned above), and `acquire_payload`
        // zeroed the capacity tail.
        Tensor::from_storage(
            unsafe { Storage::pooled_format(source.format, block) },
            source.layout.clone(),
            0,
        )
    }
}
