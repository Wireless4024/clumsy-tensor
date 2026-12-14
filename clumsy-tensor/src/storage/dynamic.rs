//! Physical byte ranges over a provider-owned allocation; no native pointers.
use crate::{
    DynamicDevice,
    Result,
    StorageFormat,
};
use clumsy_kernels::backend::{
    Access,
    BufferSpec,
    ErasedBuffer,
    Initialization,
    ResourceView,
};
use std::{
    ops::Range,
    rc::Rc,
};

/// A local dynamic allocation. Its provider buffer may have a larger physical
/// allocation, but only the exact declared byte range belongs to this storage.
pub struct DynamicAllocation {
    buffer: Rc<dyn ErasedBuffer>,
    range: Range<usize>,
    device: DynamicDevice,
}
impl DynamicAllocation {
    /// Allocate uninitialized bytes with their physical representation. Only
    /// complete initialization may publish this allocation as Tensor storage.
    pub async fn new(format: StorageFormat, bytes: usize, device: &DynamicDevice) -> Result<Self> {
        let spec = BufferSpec::new(super::dynamic_format(format), bytes, format.storage_alignment())?;
        Ok(Self {
            buffer: Rc::from(device.erased().allocate(spec).await?),
            range: 0..bytes,
            device: device.clone(),
        })
    }
    pub(crate) async fn copy(format: StorageFormat, bytes: &[u8], device: &DynamicDevice) -> Result<Self> {
        Self::copy_aligned(format, bytes, 1, device).await
    }
    pub(crate) async fn copy_aligned(
        format: StorageFormat,
        bytes: &[u8],
        view_alignment: usize,
        device: &DynamicDevice,
    ) -> Result<Self> {
        let spec = BufferSpec::new(
            super::dynamic_format(format),
            bytes.len(),
            format.storage_alignment().max(view_alignment),
        )?;
        let buffer = device.erased().upload(spec, bytes.to_vec()).await?;
        Ok(Self {
            buffer: Rc::from(buffer),
            range: 0..bytes.len(),
            device: device.clone(),
        })
    }
    pub fn device(&self) -> &DynamicDevice {
        &self.device
    }
    pub fn buffer(&self) -> &dyn ErasedBuffer {
        &*self.buffer
    }
    pub fn num_bytes(&self) -> usize {
        self.range.len()
    }
    pub fn alignment(&self) -> usize {
        if self.range.start == 0 {
            self.buffer.spec().alignment()
        } else {
            self.buffer
                .spec()
                .alignment()
                .min(1usize << self.range.start.trailing_zeros())
        }
    }
    /// Describe the exact physical range; the logical Tensor origin is supplied
    /// separately. The caller must obtain storage guards before actual access.
    pub fn resource(&self, access: Access, initialization: Initialization) -> Result<ResourceView<'_>> {
        ResourceView::new(
            self.buffer(),
            self.range.start,
            self.num_bytes(),
            access,
            initialization,
        )
    }
    pub(crate) fn region(&self, range: Range<usize>, format: StorageFormat) -> Result<Self> {
        anyhow::ensure!(
            super::dynamic_format(format) == self.buffer.spec().format(),
            "dynamic storage regions must retain the physical format; form a differently typed region on CPU before uploading"
        );
        anyhow::ensure!(
            range.start <= range.end && range.end <= self.num_bytes(),
            "dynamic storage region out of bounds"
        );
        Ok(Self {
            buffer: self.buffer.clone(),
            range: self.range.start + range.start..self.range.start + range.end,
            device: self.device.clone(),
        })
    }
    /// # Safety
    /// The entire range is initialized and read-borrowed until this operation
    /// completes or its owned provider future safely cancels.
    pub async unsafe fn download(&self) -> Result<super::CpuAllocation> {
        let view = self.resource(Access::Read, Initialization::Initialized)?;
        // SAFETY: the caller holds readable initialized access through completion;
        // the provider future owns its concrete buffer and returned host bytes.
        let bytes = unsafe { self.device.erased().readback(view) }.await?;
        anyhow::ensure!(
            bytes.len() == self.num_bytes(),
            "dynamic readback returned the wrong byte extent"
        );
        super::CpuAllocation::copy(&bytes, self.buffer.spec().alignment().max(64))
    }
    /// # Safety
    /// This complete range is exclusively writable through completion/cancel.
    pub(crate) async unsafe fn write(&mut self, bytes: &[u8]) -> Result<()> {
        anyhow::ensure!(bytes.len() == self.num_bytes(), "dynamic upload extent mismatch");
        let view = self.resource(Access::Write, Initialization::Uninitialized)?;
        // SAFETY: the caller owns the destination exclusively; the provider owns
        // the staging bytes and retains all native resources through cancellation.
        unsafe { self.device.erased().write(view, bytes.to_vec()) }.await
    }
}
impl core::fmt::Debug for DynamicAllocation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynamicAllocation")
            .field("range", &self.range)
            .field("spec", &self.buffer.spec())
            .field("device", &self.device)
            .finish()
    }
}
