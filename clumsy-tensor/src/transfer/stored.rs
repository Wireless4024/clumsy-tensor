//! Opaque exact bytes with either CPU allocation or immutable file ownership.
//! This layer has no cache policy; callers own publication, retention and names.
use crate::{
    DType,
    Device,
    Result,
    Tensor,
    TensorMut,
    TransferQueue,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_runtime::fs::{
    File,
    Metadata,
};
use std::{
    any::Any,
    cell::RefCell,
    collections::HashSet,
    ops::Range,
    rc::Rc,
};

struct FileOwner {
    file: File,
    expected: Metadata,
    owner: Rc<dyn Any>,
    retained: RefCell<Vec<Rc<dyn Any>>>,
}
/// One immutable physical file allocation. Cloned regions retain this descriptor
/// and the caller's extent lease. Length/mtime checks detect generation changes;
/// callers establish integrity and exclude writes before constructing this owner.
#[derive(Clone)]
pub struct FileBacking(Rc<FileOwner>);
impl FileBacking {
    pub fn new(file: File, expected: Metadata, owner: Rc<dyn Any>) -> Result<Self> {
        ensure!(
            expected.is_file && expected.length <= i64::MAX as u64,
            "invalid immutable file extent"
        );
        Ok(Self(Rc::new(FileOwner {
            file,
            expected,
            owner,
            retained: RefCell::new(Vec::new()),
        })))
    }
    pub fn bytes(&self) -> u64 {
        self.0.expected.length
    }
    pub fn identity(&self) -> *const () {
        Rc::as_ptr(&self.0).cast()
    }
    pub fn owner(&self) -> &dyn Any {
        self.0.owner.as_ref()
    }
    pub fn owner_rc<T: Any>(&self) -> Option<Rc<T>> {
        self.0.owner.clone().downcast().ok()
    }
    pub fn retained<T: Any>(&self) -> Option<Rc<T>> {
        self.0
            .retained
            .borrow()
            .iter()
            .find_map(|owner| owner.clone().downcast().ok())
    }
    /// Retain an allocation charge once even when several logical objects share
    /// this file. The charge follows external regions after index eviction.
    pub fn retain(&self, owner: Rc<dyn Any>) {
        let mut retained = self.0.retained.borrow_mut();
        if !retained.iter().any(|existing| Rc::ptr_eq(existing, &owner)) {
            retained.push(owner);
        }
    }
    pub fn region(&self, offset: u64, bytes: usize) -> Result<StoredBytes> {
        ensure!(
            offset.checked_add(bytes as u64).is_some_and(|end| end <= self.bytes()),
            "file region outside allocation"
        );
        Ok(StoredBytes::File {
            backing: self.clone(),
            offset,
            bytes,
        })
    }
    pub(crate) fn file(&self) -> &File {
        &self.0.file
    }
    pub(crate) fn expected(&self) -> Metadata {
        self.0.expected
    }
}

/// A logical byte view; small views retain their entire physical allocation.
#[derive(Clone)]
pub enum StoredBytes {
    Host(Tensor),
    File {
        backing: FileBacking,
        offset: u64,
        bytes: usize,
    },
}
impl StoredBytes {
    pub fn host(value: Tensor) -> Result<Self> {
        let result = Self::Host(value);
        result.validate()?;
        Ok(result)
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Host(value) => value.numel(),
            Self::File { bytes, .. } => *bytes,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn tensor(&self) -> Option<&Tensor> {
        match self {
            Self::Host(value) => Some(value),
            _ => None,
        }
    }
    pub fn as_tensor(&self) -> Result<&Tensor> {
        self.tensor().context("stored bytes have file backing")
    }
    pub fn file_backing(&self) -> Option<&FileBacking> {
        match self {
            Self::File { backing, .. } => Some(backing),
            _ => None,
        }
    }
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Host(value) => ensure!(
                value.dtype() == DType::U8
                    && value.quantization().is_none()
                    && value.layout().dims().eq([value.numel()])
                    && value.layout().is_contiguous()
                    && matches!(value.device(), crate::DeviceRef::Cpu),
                "invalid stored CPU bytes"
            ),
            Self::File { backing, offset, bytes } => ensure!(
                offset
                    .checked_add(*bytes as u64)
                    .is_some_and(|end| end <= backing.bytes()),
                "invalid stored file bytes"
            ),
        }
        Ok(())
    }
    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        ensure!(
            range.start <= range.end && range.end <= self.len(),
            "stored slice outside view"
        );
        match self {
            Self::Host(value) => Self::host(value.narrow(0, range.start, range.len())?),
            Self::File { backing, offset, .. } => backing.region(offset + range.start as u64, range.len()),
        }
    }
    pub fn coalesce(values: Vec<Self>) -> Vec<Self> {
        let mut result = Vec::new();
        for value in values {
            if let Self::File { backing, offset, bytes } = &value
                && let Some(Self::File {
                    backing: previous,
                    offset: start,
                    bytes: length,
                }) = result.last_mut()
                && Rc::ptr_eq(&backing.0, &previous.0)
                && start.checked_add(*length as u64) == Some(*offset)
            {
                *length += bytes;
            } else {
                result.push(value);
            }
        }
        result
    }
    pub fn retained_bytes<'a>(values: impl IntoIterator<Item = &'a Self>) -> Result<u64> {
        let mut host = Vec::new();
        let mut files = HashSet::new();
        let mut bytes = 0u64;
        for value in values {
            match value {
                Self::Host(value) => host.push(value),
                Self::File { backing, .. } if files.insert(backing.identity()) => {
                    bytes = bytes
                        .checked_add(backing.bytes())
                        .context("stored allocation extent overflow")?;
                }
                _ => (),
            }
        }
        bytes
            .checked_add(crate::memory::retained_bytes(host)?)
            .context("stored allocation extent overflow")
    }
}

/// Dense numerical metadata is independent of its exact saved byte location.
#[derive(Clone)]
pub struct StoredTensor {
    bytes: StoredBytes,
    dtype: DType,
    dims: Vec<usize>,
}
impl StoredTensor {
    pub fn host(value: Tensor) -> Result<Self> {
        ensure!(
            value.quantization().is_none() && value.layout().is_contiguous(),
            "stored tensor must be dense"
        );
        let dtype = value.dtype();
        let dims = value.layout().dims().collect();
        let bytes = value
            .numel()
            .checked_mul(dtype.size_in_bytes())
            .context("stored tensor extent overflow")?;
        Self::new(
            StoredBytes::host(value.reinterpret_with_shape(DType::U8, &[bytes])?)?,
            dtype,
            dims,
        )
    }
    pub fn new(bytes: StoredBytes, dtype: DType, dims: Vec<usize>) -> Result<Self> {
        bytes.validate()?;
        let size = dims
            .iter()
            .try_fold(dtype.size_in_bytes(), |size, &dim| size.checked_mul(dim))
            .context("stored tensor extent overflow")?;
        ensure!(size == bytes.len(), "stored tensor shape differs from payload");
        Ok(Self { bytes, dtype, dims })
    }
    pub fn bytes(&self) -> &StoredBytes {
        &self.bytes
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }
    pub async fn restore(&self, queue: &TransferQueue, device: &Device) -> Result<Tensor> {
        if let Some(value) = self.bytes.tensor() {
            return queue
                .upload_value(&value.reinterpret_with_shape(self.dtype, &self.dims)?, device)
                .await;
        }
        let target = TensorMut::full(0u8, &[self.bytes.len()], device).await?;
        let mut pieces = Vec::new();
        for start in (0..self.bytes.len()).step_by(queue.chunk_bytes()) {
            let end = self.bytes.len().min(start + queue.chunk_bytes());
            // SAFETY: every chunk is disjoint in a private dense allocation, and
            // all bytes are initialized from the exact saved representation.
            pieces.push((vec![self.bytes.slice(start..end)?], unsafe {
                target.lease_write_bytes(start..end)?
            }));
        }
        queue.upload_stored_batch(pieces).await?;
        target.to_tensor().reinterpret_with_shape(self.dtype, &self.dims)
    }
}

/// Integrity of one completed file-write range. Stores persist these descriptors
/// and check them before accepting optional records after a process restart.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FileChecksum {
    pub offset: u64,
    pub bytes: usize,
    pub sha256: [u8; 32],
}
