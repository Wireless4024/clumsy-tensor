//! Checked full initialization of reusable storage; no file or model semantics.
use super::{
    Key,
    TensorPool,
};
use crate::storage::Allocation;
use crate::{
    Device,
    DynLayout,
    Result,
    Storage,
    StorageFormat,
    Tensor,
};
use anyhow::ensure;
use std::borrow::Cow;

impl TensorPool {
    pub(super) fn acquire_import(
        &self,
        bytes: usize,
        device: &Device,
        available: usize,
    ) -> Result<crate::PooledAllocation> {
        ensure!(bytes <= available, "pooled import exceeds available byte reservation");
        self.trim_to(available);
        let hit = {
            let state = self.0.borrow();
            state
                .bucket(Key::here(bytes, device.as_ref()))
                .ok()
                .is_some_and(|i| !state.free[i].free.is_empty())
        };
        if !hit {
            self.trim_to(available - bytes);
        }
        self.acquire(bytes, device.as_ref())
    }
    /// Import complete little-endian storage bytes. Native paths reuse a pooled
    /// allocation; Dynamic uploads directly into a fresh provider allocation.
    /// `available` caps this checkout plus idle pool bytes, not unrelated live
    /// allocations. The caller must subtract its live/reserved extents first.
    /// Dense scalar and registered encoded validation match ordinary imports.
    pub async fn load_bytes(
        &self,
        bytes: &[u8],
        format: StorageFormat,
        dims: &[usize],
        device: &Device,
        available: usize,
    ) -> Result<Tensor> {
        self.load_bytes_capacity(bytes, format, dims, device, bytes.len(), available)
            .await
    }
    /// Import a compact payload into an optionally larger allocation.
    /// Extra capacity is only valid for raw U8 backing. Native paths zero the
    /// tail locally without retaining or uploading it as host payload. Dynamic
    /// imports stage and upload the full zero-extended capacity without pooling.
    pub async fn load_bytes_capacity(
        &self,
        bytes: &[u8],
        format: StorageFormat,
        dims: &[usize],
        device: &Device,
        capacity: usize,
        available: usize,
    ) -> Result<Tensor> {
        crate::capture::reject("pooled byte import inside capture")?;
        let (layout, native) = validate(bytes, format, dims)?;
        #[cfg(feature = "dynamic")]
        if let Device::Dynamic(device) = device {
            ensure!(
                capacity >= bytes.len()
                    && (capacity == bytes.len() || format == StorageFormat::Dense(crate::DType::U8)),
                "extra import capacity requires raw U8 backing"
            );
            ensure!(capacity <= available, "import exceeds available byte reservation");
            // The byte-only pool cannot reuse provider buffers with an immutable
            // physical format. Upload the validated representation directly.
            self.trim_to(available - capacity);
            let mut native = native.into_owned();
            native.resize(capacity, 0);
            let allocation =
                Allocation::Dynamic(crate::storage::DynamicAllocation::copy(format, &native, device).await?);
            // SAFETY: representation validation and any capacity-tail zeroing
            // preceded a completed upload into this fresh exact-size allocation.
            let storage = unsafe {
                match format {
                    StorageFormat::Dense(dtype) => Storage::initialized(dtype, allocation),
                    StorageFormat::Encoded(encoding) => Storage::encoded(encoding, allocation),
                }
            };
            return Tensor::from_storage(storage, layout, 0);
        }
        let mut block = self.acquire_payload(format, bytes.len(), capacity, device, available)?;
        let initialized: Result<()> = match block.allocation_mut() {
            Allocation::Cpu(allocation) => {
                // SAFETY: `native.len() == bytes.len()`, which `acquire_payload` bounded by this exclusively
                // leased block's size; the borrowed source cannot alias an unpublished pooled block.
                unsafe {
                    core::ptr::copy_nonoverlapping(native.as_ptr(), allocation.as_mut_ptr(), native.len());
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Allocation::Cuda(allocation) => match &mut allocation.data {
                Some(data) => allocation
                    .device
                    .stream()
                    .memcpy_htod(data, &native)
                    .map_err(Into::into),
                None => Ok(()),
            },
            #[cfg(feature = "hip")]
            Allocation::Hip(allocation) => match &mut allocation.data {
                Some(data) => allocation
                    .device
                    .stream()
                    .memcpy_htod(data, &native)
                    .map_err(Into::into),
                None => Ok(()),
            },
            #[cfg(feature = "dynamic")]
            Allocation::Dynamic(_) => unreachable!("dynamic imports use their format-aware upload"),
        };
        if let Err(error) = initialized {
            // An uncertain upload must never re-enter the idle pool. Ordinary
            // driver destruction proves completion or retains the failed owner.
            block.recycler = std::rc::Weak::new();
            return Err(error);
        }
        // Every byte passed representation validation and was copied completely.
        // GPU borrowed-source uploads complete before publication. Pool return
        // still waits for the final Storage owner, including escaped Tensor views.
        // SAFETY: as stated above; `acquire_payload` also zeroed any raw U8 capacity tail beyond the payload.
        Tensor::from_storage(unsafe { Storage::pooled_format(format, block) }, layout, 0)
    }
    pub(super) fn acquire_payload(
        &self,
        format: StorageFormat,
        bytes: usize,
        capacity: usize,
        device: &Device,
        available: usize,
    ) -> Result<crate::PooledAllocation> {
        ensure!(
            capacity >= bytes && (capacity == bytes || format == StorageFormat::Dense(crate::DType::U8)),
            "extra import capacity requires raw U8 backing"
        );
        let mut block = self.acquire_import(capacity, device, available)?;
        ensure!(
            format.storage_alignment() <= block.alignment(),
            "pooled import requires stronger representation alignment"
        );
        if let Err(error) = zero_range(&mut block, bytes..capacity) {
            block.recycler = std::rc::Weak::new();
            return Err(error);
        }
        Ok(block)
    }
}

/// Dense storage of `bytes` zero bytes for values of `dtype` on `device`, from the pool
/// selected there: room that range writes then fill, with no host bytes staged to
/// initialize it.
///
/// # Safety
/// Zero bytes must be values of `dtype`.
pub(crate) unsafe fn zeroed(dtype: crate::DType, bytes: usize, device: crate::DeviceRef<'_>) -> Result<Storage> {
    let mut block = super::allocate(bytes, device)?;
    ensure!(
        StorageFormat::Dense(dtype).storage_alignment() <= block.alignment(),
        "zeroed storage requires stronger representation alignment"
    );
    if let Err(error) = zero_range(&mut block, 0..bytes) {
        block.recycler = std::rc::Weak::new();
        return Err(error);
    }
    // SAFETY: every byte is zero on the CPU, and on a card its zeroing is enqueued on the
    // owner stream; the caller says zero bytes are values of `dtype`.
    Ok(unsafe { Storage::pooled(dtype, block) })
}

/// Initialize packing gaps/capacity tails without staging zero-filled host bytes.
pub(super) fn zero_range(block: &mut crate::PooledAllocation, range: core::ops::Range<usize>) -> Result<()> {
    ensure!(
        range.start <= range.end && range.end <= block.num_bytes(),
        "initialization exceeds import capacity"
    );
    if range.is_empty() {
        return Ok(());
    }
    match block.allocation_mut() {
        // SAFETY: `range` was checked against `block.num_bytes()` above and `allocation_mut` borrows it exclusively.
        Allocation::Cpu(value) => unsafe {
            core::ptr::write_bytes(value.as_mut_ptr().add(range.start), 0, range.len());
        },
        #[cfg(feature = "cuda")]
        Allocation::Cuda(value) => {
            let data = value.data.as_mut().expect("nonempty import");
            let stream = data.stream().clone();
            let (address, _guard) = data.device_ptr_mut(&stream)?;
            // SAFETY: `range` lies inside this buffer (checked above); the address and live guard come from
            // the buffer's own stream, which also orders its eventual free after this memset.
            unsafe {
                stream.memset_d8(address + range.start as u64, 0, range.len())?;
            }
        }
        #[cfg(feature = "hip")]
        Allocation::Hip(value) => {
            let data = value.data.as_mut().expect("nonempty import");
            let stream = data.stream().clone();
            let (address, _guard) = data.device_ptr_mut(&stream)?;
            // SAFETY: `range` lies inside this buffer (checked above); the address and live guard come from
            // the buffer's own stream, which also orders its eventual free after this memset.
            unsafe {
                stream.memset_d8(address + range.start as u64, 0, range.len())?;
            }
        }
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(_) => anyhow::bail!("dynamic buffers require asynchronous initialization"),
    }
    Ok(())
}

pub(super) fn validate<'a>(
    bytes: &'a [u8],
    format: StorageFormat,
    dims: &[usize],
) -> Result<(DynLayout, Cow<'a, [u8]>)> {
    Ok(match format {
        StorageFormat::Dense(dtype) => (
            crate::bytes::validate_dense(bytes, dtype, dims)?,
            crate::bytes::native_bytes(bytes, crate::bytes::component_width(dtype)),
        ),
        StorageFormat::Encoded(encoding) => {
            let values = encoding.validate_bytes(bytes)?;
            let layout = DynLayout::contiguous(dims)?;
            ensure!(layout.numel() == values, "encoded pooled import shape mismatch");
            (layout, Cow::Borrowed(bytes))
        }
    })
}
