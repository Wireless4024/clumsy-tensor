//! Immutable representation-local descriptors over one retained allocation.
//! Freeze the source before publishing aliases with independent borrow guards.
use super::{
    Allocation,
    Backing,
    CpuAllocation,
    Storage,
};
use crate::{
    Result,
    StorageFormat,
    tensor::StorageRc,
};
use anyhow::ensure;
use std::{
    alloc::Layout,
    cell::{
        Cell,
        RefCell,
    },
    mem::ManuallyDrop,
    ops::Range,
    ptr::NonNull,
    rc::Rc,
};

#[derive(Debug)]
pub(super) struct Region {
    pub allocation: ManuallyDrop<Allocation>,
    pub parent: StorageRc,
    pub offset: usize,
    pub alignment: usize,
}
impl Drop for Region {
    fn drop(&mut self) {
        // CPU is a non-owning pointer descriptor. Native GPU slices retain their
        // own driver handle; release that handle before the parent can recycle.
        if !matches!(&*self.allocation, Allocation::Cpu(_)) {
            // SAFETY: Drop runs once and nothing uses `allocation` afterwards. CPU descriptors are skipped because they
            // borrow the parent's bytes instead of owning them.
            unsafe {
                ManuallyDrop::drop(&mut self.allocation);
            }
        }
    }
}
impl Storage {
    pub(crate) fn region(parent: StorageRc, range: Range<usize>, format: StorageFormat) -> Result<Self> {
        // This borrow also rejects a previously obtained mutable payload guard.
        let source = parent.read_encoded()?;
        ensure!(
            range.start <= range.end && range.end <= source.num_bytes(),
            "storage region out of bounds"
        );
        let required = format.storage_alignment();
        ensure!(required.is_power_of_two(), "invalid representation alignment");
        let alignment = if range.start == 0 {
            parent.alignment()
        } else {
            parent.alignment().min(1usize << range.start.trailing_zeros())
        };
        let allocation = match &*source {
            Allocation::Cpu(value) => {
                let layout = Layout::from_size_align(range.len(), alignment.max(required))?;
                let pointer = if range.is_empty() {
                    layout.dangling_ptr()
                } else {
                    let pointer = value.as_ptr().wrapping_add(range.start).cast_mut();
                    ensure!(
                        pointer.addr().is_multiple_of(required),
                        "storage region is not aligned for its representation"
                    );
                    NonNull::new(pointer).expect("nonempty allocation")
                };
                Allocation::Cpu(CpuAllocation { pointer, layout })
            }
            #[cfg(feature = "cuda")]
            Allocation::Cuda(value) => {
                let data = value.data.as_ref().map(|data| data.slice(range.clone())).transpose()?;
                ensure!(
                    range.is_empty() || data.as_ref().is_none_or(|data| data.alignment() >= required),
                    "unaligned CUDA region"
                );
                Allocation::Cuda(super::CudaAllocation {
                    data,
                    device: value.device.clone(),
                })
            }
            #[cfg(feature = "hip")]
            Allocation::Hip(value) => {
                let data = value.data.as_ref().map(|data| data.slice(range.clone())).transpose()?;
                ensure!(
                    range.is_empty() || data.as_ref().is_none_or(|data| data.alignment() >= required),
                    "unaligned HIP region"
                );
                Allocation::Hip(super::HipAllocation {
                    data,
                    device: value.device.clone(),
                })
            }
            #[cfg(feature = "dynamic")]
            Allocation::Dynamic(value) => {
                ensure!(range.is_empty() || alignment >= required, "unaligned dynamic region");
                Allocation::Dynamic(value.region(range.clone(), format)?)
            }
        };
        parent.read_only.set(true);
        let device = parent.device().to_owned();
        drop(source);
        let region = Region {
            allocation: ManuallyDrop::new(allocation),
            parent,
            offset: range.start,
            alignment: alignment.max(required),
        };
        Ok(Self {
            format,
            read_only: Cell::new(true),
            allocation: RefCell::new(Backing::Region(Box::new(region))),
            device,
            cpu_access: std::cell::OnceCell::new(),
        })
    }
    pub(crate) fn allocation_identity(&self) -> *const Storage {
        if !self.is_read_only() {
            return self;
        }
        match &*self.allocation.borrow() {
            Backing::Region(value) => value.parent.allocation_identity(),
            _ => self,
        }
    }
    pub(crate) fn retained_bytes(&self) -> usize {
        match &*self.allocation.borrow() {
            Backing::Region(value) => value.parent.retained_bytes(),
            _ => self.num_bytes(),
        }
    }
    pub(crate) fn allocation_offset(&self) -> usize {
        if !self.is_read_only() {
            return 0;
        }
        match &*self.allocation.borrow() {
            Backing::Region(value) => value.offset + value.parent.allocation_offset(),
            _ => 0,
        }
    }
    pub(crate) fn parent_is_unique(&self) -> bool {
        if !self.is_read_only() {
            return true;
        }
        match &*self.allocation.borrow() {
            Backing::Region(value) => {
                Rc::strong_count(&value.parent) == 1
                    && Rc::weak_count(&value.parent) == 0
                    && value.parent.parent_is_unique()
            }
            _ => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DType,
        Device,
        TensorPool,
    };

    #[clumsy_compute_macros::test]
    async fn regions_freeze_aliases_and_retain_the_pool_owner() -> Result<()> {
        let pool = TensorPool::new(64);
        let mut bytes = [0u8; 64];
        bytes[16..24].copy_from_slice([2f32, 3.].map(f32::to_le_bytes).as_flattened());
        bytes[32..35].copy_from_slice(&[1, 2, 15]);
        let root = pool
            .load_bytes(&bytes, StorageFormat::Dense(DType::U8), &[64], &Device::Cpu, 64)
            .await?;
        let active = root.storage().write()?;
        // SAFETY: bytes 16..24 of the CPU root hold the two little-endian f32 values written above.
        assert!(unsafe { root.storage_region(16..24, StorageFormat::Dense(DType::F32), &[2]) }.is_err());
        drop(active);
        // SAFETY: every initialized 4-byte pattern is a valid f32; the misaligned range is rejected before publication.
        assert!(unsafe { root.storage_region(17..25, StorageFormat::Dense(DType::F32), &[2]) }.is_err());
        assert!(
            !root.storage().is_read_only(),
            "failed publication must not freeze the source"
        );
        // SAFETY: bytes 16..24 of the CPU root hold the two little-endian f32 values written above.
        let leaf = unsafe { root.storage_region(16..24, StorageFormat::Dense(DType::F32), &[2])? };
        // SAFETY: bytes 4..8 of `leaf` hold the initialized f32 value 3.0.
        let nested = unsafe { leaf.storage_region(4..8, StorageFormat::Dense(DType::F32), &[1])? };
        assert!(root.shares_storage(&leaf) && leaf.shares_storage(&nested));
        assert!(!root.is_storage_unique() && !leaf.is_storage_unique());
        assert_eq!(leaf.storage().num_bytes(), 8);
        assert_eq!(leaf.start_offset(), 0);
        assert!(leaf.layout().is_contiguous());
        assert_eq!(leaf.as_slice::<f32>()?, [2., 3.]);
        assert_eq!(nested.as_slice::<f32>()?, [3.]);
        let fp4 = StorageFormat::Dense(DType::F4E2M1FN);
        fp4.validate_bytes(&bytes[32..35], &[3])?;
        assert!(fp4.validate_bytes(&[16], &[1]).is_err());
        // SAFETY: bytes 32..35 hold canonical FP4 codes, as `fp4.validate_bytes` checked above.
        let packed = unsafe { root.storage_region(32..35, fp4, &[3])? };
        assert_eq!(crate::bytes::to_le_bytes(&packed).await?, [1, 2, 15]);
        drop(packed);
        assert!(root.storage().write().is_err() && leaf.storage().write().is_err());
        drop(root);
        drop(leaf);
        assert_eq!(pool.stats().cached_bytes, 0);
        assert!(nested.is_storage_unique());
        drop(nested);
        assert_eq!(pool.stats().cached_bytes, 64);
        let reused = pool
            .load_bytes(&[7u8; 64], StorageFormat::Dense(DType::U8), &[64], &Device::Cpu, 64)
            .await?;
        assert_eq!(pool.stats().hits, 1);
        assert!(!reused.storage().is_read_only());
        Ok(())
    }
}
