//! Allocation-retaining permissions for exact initialized byte ranges.
use super::{
    Allocation,
    Backing,
    Storage,
};
use crate::{
    Result,
    Tensor,
    TensorError,
    TensorMut,
};
use anyhow::ensure;
use clumsy_runtime::buf::{
    Access,
    RangeAccess,
    RangeLease,
};
use std::ops::Range;
use std::rc::Rc;

pub struct ReadRange {
    // Retire permission before the final Tensor can return pooled backing.
    pub(crate) permission: ReadPermission,
    pub(crate) owner: Tensor,
    pub(crate) range: Range<usize>,
    pub(crate) retained: Option<Rc<dyn std::any::Any>>,
}
pub(crate) enum ReadPermission {
    Cpu(RangeLease),
    #[cfg(feature = "cuda")]
    Cuda(Rc<clumsy_gpu_driver::ReadLease<clumsy_gpu_driver::Cuda>>),
    #[cfg(feature = "hip")]
    Hip(Rc<clumsy_gpu_driver::ReadLease<clumsy_gpu_driver::Hip>>),
}
pub struct WriteRange {
    pub(crate) permission: WritePermission,
    pub(crate) owner: Tensor,
    pub(crate) range: Range<usize>,
    pub(crate) retained: Option<Rc<dyn std::any::Any>>,
}
pub(crate) enum WritePermission {
    Cpu(RangeLease),
    #[cfg(feature = "cuda")]
    Cuda(clumsy_gpu_driver::WriteLease<clumsy_gpu_driver::Cuda>),
    #[cfg(feature = "hip")]
    Hip(clumsy_gpu_driver::WriteLease<clumsy_gpu_driver::Hip>),
}
impl Storage {
    pub(crate) fn check_ranges(&self, access: Access, ranges: &[Range<usize>]) -> Result<()> {
        let backing = self.allocation.try_borrow().map_err(|_| TensorError::StorageBorrow)?;
        ensure!(
            ranges
                .iter()
                .all(|range| range.start <= range.end && range.end <= backing.allocation().num_bytes()),
            "byte access outside storage"
        );
        if let Backing::Region(region) = &*backing {
            let ranges = ranges
                .iter()
                .map(|range| region.offset + range.start..region.offset + range.end)
                .collect::<Vec<_>>();
            return region.parent.check_ranges(access, &ranges);
        }
        match backing.allocation() {
            Allocation::Cpu(_) => {
                if let Some(registry) = self.cpu_access.get() {
                    registry.check(access, ranges)?;
                }
            }
            #[cfg(feature = "dynamic")]
            Allocation::Dynamic(_) => {}
            #[cfg(feature = "cuda")]
            Allocation::Cuda(data) => {
                if let Some(data) = &data.data {
                    if !data.allocation().access().has_leases() {
                        return Ok(());
                    }
                    let base = data.byte_range().start;
                    let ranges = ranges
                        .iter()
                        .map(|range| base + range.start..base + range.end)
                        .collect::<Vec<_>>();
                    data.allocation().access().check(access, &ranges)?;
                }
            }
            #[cfg(feature = "hip")]
            Allocation::Hip(data) => {
                if let Some(data) = &data.data {
                    if !data.allocation().access().has_leases() {
                        return Ok(());
                    }
                    let base = data.byte_range().start;
                    let ranges = ranges
                        .iter()
                        .map(|range| base + range.start..base + range.end)
                        .collect::<Vec<_>>();
                    data.allocation().access().check(access, &ranges)?;
                }
            }
        }
        Ok(())
    }
    pub fn has_range_leases(&self) -> bool {
        let Ok(backing) = self.allocation.try_borrow() else {
            return true;
        };
        if let Backing::Region(region) = &*backing {
            return region.parent.has_range_leases();
        }
        match backing.allocation() {
            Allocation::Cpu(_) => self.cpu_access.get().is_some_and(|access| access.has_leases()),
            #[cfg(feature = "dynamic")]
            Allocation::Dynamic(_) => false,
            #[cfg(feature = "cuda")]
            Allocation::Cuda(data) => data
                .data
                .as_ref()
                .is_some_and(|data| data.allocation().access().has_leases()),
            #[cfg(feature = "hip")]
            Allocation::Hip(data) => data
                .data
                .as_ref()
                .is_some_and(|data| data.allocation().access().has_leases()),
        }
    }
    pub fn has_range_writers(&self) -> bool {
        let Ok(backing) = self.allocation.try_borrow() else {
            return true;
        };
        if let Backing::Region(region) = &*backing {
            return region.parent.has_range_writers();
        }
        match backing.allocation() {
            Allocation::Cpu(_) => self.cpu_access.get().is_some_and(|access| access.has_writers()),
            #[cfg(feature = "dynamic")]
            Allocation::Dynamic(_) => false,
            #[cfg(feature = "cuda")]
            Allocation::Cuda(data) => data
                .data
                .as_ref()
                .is_some_and(|data| data.allocation().access().has_writers()),
            #[cfg(feature = "hip")]
            Allocation::Hip(data) => data
                .data
                .as_ref()
                .is_some_and(|data| data.allocation().access().has_writers()),
        }
    }
    fn cpu_lease(&self, access: Access, ranges: Vec<Range<usize>>) -> Result<RangeLease> {
        let backing = self.allocation.try_borrow().map_err(|_| TensorError::StorageBorrow)?;
        if let Backing::Region(region) = &*backing {
            return region.parent.cpu_lease(
                access,
                ranges
                    .into_iter()
                    .map(|range| region.offset + range.start..region.offset + range.end)
                    .collect(),
            );
        }
        Ok(self.cpu_access.get_or_init(|| Box::new(RangeAccess::default())).lease(
            access,
            ranges,
            backing.allocation().num_bytes(),
        )?)
    }
    pub(crate) fn read_unchecked_ranges(&self) -> Result<std::cell::Ref<'_, Allocation>> {
        self.allocation
            .try_borrow()
            .map(|backing| std::cell::Ref::map(backing, Backing::allocation))
            .map_err(|_| TensorError::StorageBorrow.into())
    }
    pub(crate) fn write_unchecked_ranges(&self) -> Result<std::cell::RefMut<'_, Allocation>> {
        self.require_writable()?;
        self.allocation
            .try_borrow_mut()
            .map(|backing| std::cell::RefMut::map(backing, Backing::allocation_mut))
            .map_err(|_| TensorError::StorageBorrow.into())
    }
}
impl Tensor {
    pub(crate) fn byte_span(&self) -> Result<Range<usize>> {
        self.storage().require_dense("byte range access")?;
        let size = self.dtype().size_in_bytes();
        let start = self
            .start_offset()
            .checked_mul(size)
            .ok_or(TensorError::StorageBounds)?;
        let bytes = self
            .layout()
            .span_elements()
            .checked_mul(size)
            .ok_or(TensorError::StorageBounds)?;
        Ok(start..start.checked_add(bytes).ok_or(TensorError::StorageBounds)?)
    }
    /// Freeze selected bytes of a contiguous initialized view. Ranges are relative
    /// to this view; a sliced lease retains the allocation and producer point.
    /// This is an inference/storage operation, without an autograd edge.
    pub fn lease_read_bytes(&self, ranges: &[Range<usize>]) -> Result<ReadRange> {
        crate::capture::reject("range lease inside capture")?;
        ensure!(
            !self.requires_grad() && self.layout().is_contiguous(),
            "range lease requires untracked contiguous storage"
        );
        let span = self.byte_span()?;
        ensure!(
            ranges
                .iter()
                .all(|range| range.start <= range.end && range.end <= span.len()),
            "read lease outside tensor view"
        );
        let ranges = ranges
            .iter()
            .map(|range| span.start + range.start..span.start + range.end)
            .collect::<Vec<_>>();
        let allocation = self.storage().read_unchecked_ranges()?;
        let permission = match &*allocation {
            Allocation::Cpu(_) => ReadPermission::Cpu(self.storage().cpu_lease(Access::Read, ranges)?),
            #[cfg(feature = "dynamic")]
            Allocation::Dynamic(_) => {
                return Err(TensorError::UnsupportedBackend {
                    operation: "dynamic range read lease",
                }
                .into());
            }
            #[cfg(feature = "cuda")]
            Allocation::Cuda(data) => match &data.data {
                Some(data) => ReadPermission::Cuda(Rc::new(data.lease_read(&ranges)?)),
                None => ReadPermission::Cpu(self.storage().cpu_lease(Access::Read, ranges)?),
            },
            #[cfg(feature = "hip")]
            Allocation::Hip(data) => match &data.data {
                Some(data) => ReadPermission::Hip(Rc::new(data.lease_read(&ranges)?)),
                None => ReadPermission::Cpu(self.storage().cpu_lease(Access::Read, ranges)?),
            },
        };
        Ok(ReadRange {
            owner: self.clone(),
            range: span,
            permission,
            retained: None,
        })
    }
}
impl TensorMut {
    /// Claim bytes of this writable view for an exact external restore.
    /// # Safety
    /// Written bytes must preserve the storage's scalar/codec representation.
    /// Do not publish a partially restored logical value after an error.
    pub unsafe fn lease_write_bytes(&self, range: Range<usize>) -> Result<WriteRange> {
        crate::capture::reject("range lease inside capture")?;
        ensure!(
            !self.requires_grad() && self.layout().is_contiguous(),
            "range lease requires untracked contiguous storage"
        );
        self.storage().require_writable()?;
        let span = self.byte_span()?;
        ensure!(
            range.start <= range.end && range.end <= span.len(),
            "write lease outside tensor view"
        );
        let range = span.start + range.start..span.start + range.end;
        // Reject a live CPU read or another mutable enqueue before obtaining a
        // detached write permission. This short borrow never crosses an await.
        drop(self.storage().write_unchecked_ranges()?);
        let allocation = self.storage().read_unchecked_ranges()?;
        let permission = match &*allocation {
            Allocation::Cpu(_) => WritePermission::Cpu(self.storage().cpu_lease(Access::Write, vec![range.clone()])?),
            #[cfg(feature = "dynamic")]
            Allocation::Dynamic(_) => {
                return Err(TensorError::UnsupportedBackend {
                    operation: "dynamic range write lease",
                }
                .into());
            }
            #[cfg(feature = "cuda")]
            Allocation::Cuda(data) => match &data.data {
                Some(data) => WritePermission::Cuda(data.lease_write(range.clone())?),
                None => WritePermission::Cpu(self.storage().cpu_lease(Access::Write, vec![range.clone()])?),
            },
            #[cfg(feature = "hip")]
            Allocation::Hip(data) => match &data.data {
                Some(data) => WritePermission::Hip(data.lease_write(range.clone())?),
                None => WritePermission::Cpu(self.storage().cpu_lease(Access::Write, vec![range.clone()])?),
            },
        };
        Ok(WriteRange {
            owner: self.to_tensor(),
            range,
            permission,
            retained: None,
        })
    }
}
impl ReadRange {
    /// Attach page/allocator ownership to every submitted child transfer.
    pub fn retain(&mut self, owner: Rc<dyn std::any::Any>) {
        self.retained = Some(Rc::new((self.retained.take(), owner)));
    }

    pub fn len(&self) -> usize {
        self.range.len()
    }
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }
    pub fn device(&self) -> crate::DeviceRef<'_> {
        self.owner.device()
    }
    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        ensure!(
            range.start <= range.end && range.end <= self.len(),
            "read lease slice outside view"
        );
        let range = self.range.start + range.start..self.range.start + range.end;
        let permission = match &self.permission {
            ReadPermission::Cpu(claim) => {
                let base = self.owner.storage().allocation_offset();
                ensure!(
                    range.is_empty()
                        || claim
                            .ranges()
                            .iter()
                            .any(|held| held.start <= base + range.start && base + range.end <= held.end),
                    "read lease slice outside claimed ranges"
                );
                ReadPermission::Cpu(claim.share_read()?)
            }
            #[cfg(feature = "cuda")]
            ReadPermission::Cuda(lease) => {
                drop(lease.slice(range.clone())?);
                ReadPermission::Cuda(lease.clone())
            }
            #[cfg(feature = "hip")]
            ReadPermission::Hip(lease) => {
                drop(lease.slice(range.clone())?);
                ReadPermission::Hip(lease.clone())
            }
        };
        Ok(Self {
            owner: self.owner.clone(),
            range,
            permission,
            retained: self.retained.clone(),
        })
    }
}
impl WriteRange {
    /// Attach page/allocator ownership to every submitted child transfer.
    pub fn retain(&mut self, owner: Rc<dyn std::any::Any>) {
        self.retained = Some(Rc::new((self.retained.take(), owner)));
    }

    pub fn len(&self) -> usize {
        self.range.len()
    }
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }
    pub fn device(&self) -> crate::DeviceRef<'_> {
        self.owner.device()
    }
}
