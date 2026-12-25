//! Dtype-erased, exact-size ownership. Typed access exists only at checked boundaries.
//! CPU records pointer + allocation Layout; device buffers retain their native
//! or erased owner and an exact physical representation.
use crate::{
    Device,
    DeviceRef,
    Result,
    StorageFormat,
    TensorError,
};
use clumsy_compute::{
    DType,
    Scalar,
    memory::MemoryValue,
};
#[cfg(feature = "dynamic")]
use futures_util::FutureExt;
use std::cell::{
    Cell,
    OnceCell,
    Ref,
    RefCell,
    RefMut,
};

mod cpu;
#[cfg(feature = "dynamic")]
mod dynamic;
mod ranges;
pub(crate) use ranges::{
    ReadPermission,
    WritePermission,
};
mod region;
#[cfg(feature = "dynamic")]
pub use dynamic::DynamicAllocation;

#[cfg(feature = "dynamic")]
pub(crate) fn dynamic_format(format: StorageFormat) -> clumsy_kernels::backend::Format {
    match format {
        StorageFormat::Dense(dtype) => clumsy_kernels::backend::Format::Dense(dtype),
        StorageFormat::Encoded(encoding) => clumsy_kernels::backend::Format::Encoded(encoding),
    }
}
pub use cpu::CpuAllocation;
pub use ranges::{
    ReadRange,
    WriteRange,
};
#[cfg(feature = "hip")]
mod hip;
#[cfg(feature = "hip")]
pub use hip::HipAllocation;
cfg_if::cfg_if! {
    if #[cfg(feature = "cuda")] {
        mod cuda;
        pub use cuda::CudaAllocation;
    }
}

/// Fixed-size numerical storage, shared independently of Tensor views.
/// Scalar/encoded format is stored once. Byte extent belongs to the allocation, never a second
/// length/capacity field. Once a storage is read, its CPU payload is fully initialized and its
/// GPU initialization is ordered before all subsequent reads on its owning execution stream;
/// until then its owner may still be filling it.
#[derive(Debug)]
pub struct Storage {
    format: StorageFormat,
    read_only: Cell<bool>,
    allocation: RefCell<Backing>,
    device: Device,
    cpu_access: OnceCell<Box<clumsy_runtime::buf::RangeAccess>>,
}

#[cfg(all(not(any(feature = "cuda", feature = "hip")), target_pointer_width = "64"))]
#[test]
fn pooling_does_not_enlarge_storage() {
    // Without a pool, storage still distinguishes direct owners from regions
    // and keeps a lazy CPU range registry. Only the sidecar pays for the return link.
    #[expect(dead_code, reason = "only the layout of the unpooled variants matters")]
    enum UnpooledBacking {
        Direct(Allocation),
        Region(Box<region::Region>),
    }
    type UnpooledHeader = (
        StorageFormat,
        Cell<bool>,
        RefCell<UnpooledBacking>,
        Device,
        OnceCell<Box<clumsy_runtime::buf::RangeAccess>>,
    );
    assert_eq!(size_of::<Storage>(), size_of::<UnpooledHeader>());
}

// Keep the ordinary owner inline. Only a pooled Storage needs a return-link
// sidecar; raw checkout/return never allocates it. The CPU owner niche keeps
// this representation the same size as the non-pooling Storage.
#[derive(Debug)]
enum Backing {
    Direct(Allocation),
    Pooled(crate::pool::PooledBox),
    Region(Box<region::Region>),
}
impl Backing {
    fn allocation(&self) -> &Allocation {
        match self {
            Self::Direct(value) => value,
            Self::Pooled(value) => value.allocation(),
            Self::Region(value) => &value.allocation,
        }
    }
    fn allocation_mut(&mut self) -> &mut Allocation {
        match self {
            Self::Direct(value) => value,
            Self::Pooled(value) => value.allocation_mut(),
            Self::Region(_) => unreachable!("read-only backing is rejected before mutable access"),
        }
    }
}
#[derive(Debug)]
pub(crate) enum Allocation {
    Cpu(CpuAllocation),
    #[cfg(feature = "cuda")]
    Cuda(CudaAllocation),
    #[cfg(feature = "hip")]
    Hip(HipAllocation),
    #[cfg(feature = "dynamic")]
    Dynamic(DynamicAllocation),
}
impl Allocation {
    pub(crate) fn new(bytes: usize, device: DeviceRef<'_>) -> Result<Self> {
        Ok(match device {
            DeviceRef::Cpu => Self::Cpu(CpuAllocation::new(bytes, 64)?),
            #[cfg(feature = "cuda")]
            DeviceRef::Cuda(device) => Self::Cuda(CudaAllocation::new(bytes, device)?),
            #[cfg(feature = "hip")]
            DeviceRef::Hip(device) => Self::Hip(HipAllocation::new(bytes, device)?),
            #[cfg(feature = "dynamic")]
            DeviceRef::Dynamic(_) => {
                return Err(TensorError::UnsupportedBackend {
                    operation: "untyped dynamic allocation",
                }
                .into());
            }
        })
    }
    /// Dynamic allocations carry their physical representation from creation;
    /// native byte allocations retain their existing representation-neutral ABI.
    /// Only a dynamic device suspends, on a boxed future, so a native owner's
    /// caller does not carry the provider's allocation state.
    pub(crate) async fn new_format(bytes: usize, format: StorageFormat, device: DeviceRef<'_>) -> Result<Self> {
        match device {
            #[cfg(feature = "dynamic")]
            DeviceRef::Dynamic(device) => Ok(Self::Dynamic(
                DynamicAllocation::new(format, bytes, device).boxed_local().await?,
            )),
            _ => {
                let _ = format;
                Self::new(bytes, device)
            }
        }
    }
    pub(crate) fn num_bytes(&self) -> usize {
        match self {
            Self::Cpu(value) => value.num_bytes(),
            #[cfg(feature = "cuda")]
            Self::Cuda(value) => value.num_bytes(),
            #[cfg(feature = "hip")]
            Self::Hip(value) => value.num_bytes(),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(value) => value.num_bytes(),
        }
    }
    pub(crate) fn alignment(&self) -> usize {
        match self {
            Self::Cpu(value) => value.layout().align(),
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => 256,
            #[cfg(feature = "hip")]
            // Qualify the retained address rather than imposing a scalar-only cap.
            Self::Hip(value) => value.alignment(),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(value) => value.alignment(),
        }
    }
    pub(crate) fn device(&self) -> DeviceRef<'_> {
        match self {
            Self::Cpu(_) => DeviceRef::Cpu,
            #[cfg(feature = "cuda")]
            Self::Cuda(value) => DeviceRef::Cuda(value.device()),
            #[cfg(feature = "hip")]
            Self::Hip(value) => DeviceRef::Hip(value.device()),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(value) => DeviceRef::Dynamic(value.device()),
        }
    }
    pub(crate) fn cpu(&self, _operation: &'static str) -> Result<&CpuAllocation> {
        match self {
            Self::Cpu(value) => Ok(value),
            #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
            _ => Err(TensorError::UnsupportedBackend { operation: _operation }.into()),
        }
    }
    pub(crate) fn cpu_mut(&mut self, _operation: &'static str) -> Result<&mut CpuAllocation> {
        match self {
            Self::Cpu(value) => Ok(value),
            #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
            _ => Err(TensorError::UnsupportedBackend { operation: _operation }.into()),
        }
    }
}

/// A CPU slice whose shared storage borrow lasts as long as the returned guard.
/// Keeping a Tensor handle does not block mutation; keeping this slice does.
/// <https://doc.rust-lang.org/std/cell/struct.Ref.html>
pub struct TensorRead<'a, T>(Ref<'a, [T]>);
impl<T> core::ops::Deref for TensorRead<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}
impl<T> AsRef<[T]> for TensorRead<'_, T> {
    fn as_ref(&self) -> &[T] {
        self
    }
}
impl<T: core::fmt::Debug> core::fmt::Debug for TensorRead<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.0.fmt(f)
    }
}
impl<T: PartialEq, R: AsRef<[T]>> PartialEq<R> for TensorRead<'_, T> {
    fn eq(&self, rhs: &R) -> bool {
        self.as_ref() == rhs.as_ref()
    }
}

/// The closed scalar set with initialized, padding-free byte representations.
/// No storage enum implementation or driver-specific trait is required per dtype.
pub trait TensorElement: Scalar + MemoryValue {}
impl<T: Scalar + MemoryValue> TensorElement for T {}

impl Storage {
    fn new(dtype: DType, allocation: Allocation) -> Self {
        Self::with_format(StorageFormat::Dense(dtype), allocation)
    }
    fn with_format(format: StorageFormat, allocation: Allocation) -> Self {
        // The device identity is immutable and can be queried without borrowing
        // writable payload. GPU allocation guards still own stream ordering.
        let device = match &allocation {
            Allocation::Cpu(_) => Device::Cpu,
            #[cfg(feature = "cuda")]
            Allocation::Cuda(value) => Device::Cuda(value.device().clone()),
            #[cfg(feature = "hip")]
            Allocation::Hip(value) => Device::Hip(value.device().clone()),
            #[cfg(feature = "dynamic")]
            Allocation::Dynamic(value) => Device::Dynamic(value.device().clone()),
        };
        Self {
            format,
            read_only: Cell::new(false),
            allocation: RefCell::new(Backing::Direct(allocation)),
            device,
            cpu_access: OnceCell::new(),
        }
    }
    pub(crate) fn read(&self) -> Result<Ref<'_, Allocation>> {
        self.require_dense("dense storage read")?;
        self.read_encoded()
    }
    pub(crate) fn try_num_bytes(&self) -> Result<usize> {
        Ok(self
            .allocation
            .try_borrow()
            .map_err(|_| TensorError::StorageBorrow)?
            .allocation()
            .num_bytes())
    }
    // Representation-aware consumers and byte-preserving transfers only.
    pub(crate) fn read_encoded(&self) -> Result<Ref<'_, Allocation>> {
        let bytes = self.try_num_bytes()?;
        self.read_encoded_ranges(core::slice::from_ref(&(0..bytes)))
    }
    pub(crate) fn read_encoded_ranges(&self, ranges: &[core::ops::Range<usize>]) -> Result<Ref<'_, Allocation>> {
        self.check_ranges(clumsy_runtime::buf::Access::Read, ranges)?;
        self.allocation
            .try_borrow()
            .map(|value| Ref::map(value, Backing::allocation))
            .map_err(|_| TensorError::StorageBorrow.into())
    }
    pub(crate) fn write(&self) -> Result<RefMut<'_, Allocation>> {
        let bytes = self.try_num_bytes()?;
        self.write_ranges(core::slice::from_ref(&(0..bytes)))
    }
    pub(crate) fn write_ranges(&self, ranges: &[core::ops::Range<usize>]) -> Result<RefMut<'_, Allocation>> {
        self.require_writable()?;
        self.require_dense("dense storage write")?;
        self.check_ranges(clumsy_runtime::buf::Access::Write, ranges)?;
        self.allocation
            .try_borrow_mut()
            .map(|value| RefMut::map(value, Backing::allocation_mut))
            .map_err(|_| TensorError::StorageBorrow.into())
    }
    /// Adopt an exact boxed allocation without copying or changing its layout.
    pub fn from_boxed_slice<T: TensorElement>(values: Box<[T]>) -> Self {
        Self::new(T::DTYPE, Allocation::Cpu(CpuAllocation::from_boxed_slice(values)))
    }
    /// Copy a borrowed slice once into exact-size, 64-byte-aligned CPU storage.
    pub fn from_slice<T: TensorElement>(values: &[T]) -> Result<Self> {
        Self::from_slice_aligned(values, 64)
    }
    /// Request base alignment independently of element width; no payload padding.
    pub fn from_slice_aligned<T: TensorElement>(values: &[T], alignment: usize) -> Result<Self> {
        if !alignment.is_power_of_two() {
            return Err(TensorError::AllocationLayout {
                bytes: size_of_val(values),
                alignment,
            }
            .into());
        }
        let allocation = CpuAllocation::copy(bytes(values), alignment.max(align_of::<T>()))?;
        Ok(Self::new(T::DTYPE, Allocation::Cpu(allocation)))
    }
    pub(crate) async fn from_slice_on<T: TensorElement>(values: &[T], device: &Device) -> Result<Self> {
        match device {
            Device::Cpu => Self::from_slice(values),
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => Ok(Self::new(
                T::DTYPE,
                Allocation::Cuda(CudaAllocation::copy_async(bytes(values), device).await?),
            )),
            #[cfg(feature = "hip")]
            Device::Hip(device) => Ok(Self::new(
                T::DTYPE,
                Allocation::Hip(HipAllocation::copy_async(bytes(values), device).await?),
            )),
            #[cfg(feature = "dynamic")]
            Device::Dynamic(device) => Ok(Self::new(
                T::DTYPE,
                Allocation::Dynamic(
                    DynamicAllocation::copy(StorageFormat::Dense(T::DTYPE), bytes(values), device)
                        .boxed_local()
                        .await?,
                ),
            )),
        }
    }
    /// # Safety
    /// Before anything reads the storage, every byte must be initialized with a valid
    /// dtype representation, or its full GPU initialization must be successfully
    /// enqueued on the owner stream. A caller that builds it over bytes not yet written
    /// lets nothing read it until then.
    pub(crate) unsafe fn initialized(dtype: DType, allocation: Allocation) -> Self {
        Self::new(dtype, allocation)
    }
    /// Full initialization follows the same contract as initialized(). The
    /// sidecar returns its owner only when this Storage is finally destroyed.
    pub(crate) unsafe fn pooled(dtype: DType, allocation: crate::PooledAllocation) -> Self {
        Self::pooled_format(StorageFormat::Dense(dtype), allocation)
    }
    pub(crate) unsafe fn pooled_format(format: StorageFormat, allocation: crate::PooledAllocation) -> Self {
        let device = allocation.device().to_owned();
        Self {
            format,
            read_only: Cell::new(false),
            allocation: RefCell::new(Backing::Pooled(crate::pool::PooledBox::new_in(
                allocation,
                crate::PoolCache,
            ))),
            device,
            cpu_access: OnceCell::new(),
        }
    }
    #[inline]
    /// Original backing interpretation. Tensor may select a different dense or
    /// decoded dtype per view; the allocation and its owner remain unchanged.
    pub fn dtype(&self) -> DType {
        self.format.value_dtype()
    }
    pub fn format(&self) -> StorageFormat {
        self.format
    }
    /// Immutable shared-region backing, not merely untracked values.
    pub fn is_read_only(&self) -> bool {
        self.read_only.get()
    }
    pub(crate) fn require_writable(&self) -> Result<()> {
        anyhow::ensure!(
            !self.read_only.get(),
            "storage is read-only; make an explicit independent copy"
        );
        Ok(())
    }
    pub(crate) fn require_dense(&self, operation: &'static str) -> Result<()> {
        if matches!(self.format, StorageFormat::Dense(_)) {
            Ok(())
        } else {
            Err(TensorError::EncodedOperation { operation }.into())
        }
    }
    /// # Safety
    /// Complete valid blocks initialize the entire allocation; its decoded
    /// element count fits isize. GPU initialization precedes all reads.
    pub(crate) unsafe fn encoded(format: crate::QuantizedFormat, allocation: Allocation) -> Self {
        Self::with_format(StorageFormat::Encoded(format), allocation)
    }
    #[inline]
    pub fn num_bytes(&self) -> usize {
        match self.allocation.borrow().allocation() {
            Allocation::Cpu(value) => value.layout.size(),
            #[cfg(feature = "cuda")]
            Allocation::Cuda(value) => value.num_bytes(),
            #[cfg(feature = "hip")]
            Allocation::Hip(value) => value.num_bytes(),
            #[cfg(feature = "dynamic")]
            Allocation::Dynamic(value) => value.num_bytes(),
        }
    }
    /// Logical scalar capacity of the complete storage, not the byte or block count.
    #[inline]
    pub fn len(&self) -> usize {
        match self.format {
            StorageFormat::Dense(dtype) => self.num_bytes() / dtype.size_in_bytes(),
            StorageFormat::Encoded(format) => format
                .values_for_bytes(self.num_bytes())
                .expect("validated encoded allocation geometry"),
        }
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_bytes() == 0
    }
    /// Guaranteed base alignment; a view offset can reduce access alignment.
    pub fn alignment(&self) -> usize {
        match &*self.allocation.borrow() {
            Backing::Direct(value) => value.alignment(),
            Backing::Pooled(value) => value.alignment(),
            Backing::Region(value) => value.alignment,
        }
    }
    /// Borrow the execution identity without cloning the allocation's owner.
    pub fn device(&self) -> DeviceRef<'_> {
        self.device.as_ref()
    }
    // Only a checked view span is borrowed: its backing can contain a partial
    // trailing element in T, or unrelated values before/after the view.
    pub(crate) fn read_values<T: TensorElement>(&self, offset: usize, len: usize) -> Result<TensorRead<'_, T>> {
        if self.dtype() != T::DTYPE && crate::tensor::reinterpret::alignment(T::DTYPE).is_none() {
            return Err(TensorError::DType {
                expected: T::DTYPE,
                actual: self.dtype(),
            }
            .into());
        }
        let data = Ref::filter_map(self.read()?, |allocation| match allocation {
            Allocation::Cpu(value) => Some(value),
            #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
            _ => None,
        })
        .map_err(|_| TensorError::HostAccess)?;
        let start = offset.checked_mul(size_of::<T>()).ok_or(TensorError::StorageBounds)?;
        let bytes = len.checked_mul(size_of::<T>()).ok_or(TensorError::StorageBounds)?;
        let end = start.checked_add(bytes).ok_or(TensorError::StorageBounds)?;
        if end > data.num_bytes() || bytes > isize::MAX as usize {
            return Err(TensorError::StorageBounds.into());
        }
        let pointer = data.as_ptr().wrapping_add(start).cast::<T>();
        let pointer = if len == 0 && !pointer.is_aligned() {
            core::ptr::NonNull::<T>::dangling().as_ptr().cast_const()
        } else {
            pointer
        };
        if !pointer.is_aligned() {
            return Err(TensorError::Reinterpret {
                from: self.dtype(),
                to: T::DTYPE,
                reason: "view address is not aligned for the destination dtype",
            }
            .into());
        }
        // The original dtype is valid by Storage's initialization contract.
        // Other admitted T representations accept every initialized bit pattern.
        // This Ref retains the one backing borrow, including for an empty view.
        // SAFETY: the checks above keep `start..end` inside this CPU allocation with `bytes <= isize::MAX`, and
        // `pointer` is aligned for T (dangling only when `len == 0`); the `data` borrow excludes writers meanwhile.
        Ok(TensorRead(Ref::map(data, |_| unsafe {
            core::slice::from_raw_parts(pointer, len)
        })))
    }
    /// Transfer the exact backing, retaining a view's strides and absolute offset.
    /// CUDA/HIP transit shares one registered host allocation without a CPU copy.
    // Retain the read guard to exclude aliased writes during transfer. Completion
    // owns its buffers and does not need to borrow this storage cell again.
    // A dynamic device's arms are boxed, so a transfer between native owners
    // does not carry a provider's state.
    #[allow(clippy::await_holding_refcell_ref)]
    pub(crate) async fn copy_to(
        &self,
        device: &Device,
        #[cfg(feature = "dynamic")] view_alignment: usize,
    ) -> Result<Self> {
        match (&*self.read_encoded()?, device) {
            #[cfg(feature = "dynamic")]
            (Allocation::Cpu(value), Device::Dynamic(device)) => {
                async {
                    // SAFETY: published CPU storage is fully initialized; the read
                    // guard excludes writers while bytes are copied into owned staging.
                    let bytes = unsafe { value.slice::<u8>() };
                    Ok(Self::with_format(
                        self.format,
                        Allocation::Dynamic(
                            DynamicAllocation::copy_aligned(self.format, bytes, view_alignment, device).await?,
                        ),
                    ))
                }
                .boxed_local()
                .await
            }
            #[cfg(feature = "dynamic")]
            (Allocation::Dynamic(value), target) => {
                async {
                    // SAFETY: the enclosing read guard keeps the complete published
                    // range initialized and immutable through readback/cancellation.
                    let host = unsafe { value.download().await? };
                    let allocation = match target {
                        Device::Cpu => Allocation::Cpu(host),
                        Device::Dynamic(device) => {
                            // SAFETY: readback completed into this initialized owner.
                            Allocation::Dynamic(
                                DynamicAllocation::copy_aligned(
                                    self.format,
                                    unsafe { host.slice::<u8>() },
                                    view_alignment,
                                    device,
                                )
                                .await?,
                            )
                        }
                        #[cfg(feature = "cuda")]
                        Device::Cuda(device) => {
                            // SAFETY: readback completed into this initialized owner.
                            Allocation::Cuda(CudaAllocation::copy_async(unsafe { host.slice::<u8>() }, device).await?)
                        }
                        #[cfg(feature = "hip")]
                        Device::Hip(device) => {
                            // SAFETY: readback completed into this initialized owner.
                            Allocation::Hip(HipAllocation::copy_async(unsafe { host.slice::<u8>() }, device).await?)
                        }
                    };
                    Ok(Self::with_format(self.format, allocation))
                }
                .boxed_local()
                .await
            }
            #[cfg(all(feature = "dynamic", feature = "cuda"))]
            (Allocation::Cuda(value), Device::Dynamic(device)) => {
                async {
                    // SAFETY: the published range stays read-borrowed through native completion.
                    let host = unsafe { value.download().await? };
                    // SAFETY: readback returned a completely initialized CPU allocation.
                    let bytes = unsafe { host.slice::<u8>() };
                    Ok(Self::with_format(
                        self.format,
                        Allocation::Dynamic(
                            DynamicAllocation::copy_aligned(self.format, bytes, view_alignment, device).await?,
                        ),
                    ))
                }
                .boxed_local()
                .await
            }
            #[cfg(all(feature = "dynamic", feature = "hip"))]
            (Allocation::Hip(value), Device::Dynamic(device)) => {
                async {
                    // SAFETY: the published range stays read-borrowed through native completion.
                    let host = unsafe { value.download().await? };
                    // SAFETY: readback returned a completely initialized CPU allocation.
                    let bytes = unsafe { host.slice::<u8>() };
                    Ok(Self::with_format(
                        self.format,
                        Allocation::Dynamic(
                            DynamicAllocation::copy_aligned(self.format, bytes, view_alignment, device).await?,
                        ),
                    ))
                }
                .boxed_local()
                .await
            }
            #[cfg(feature = "hip")]
            // SAFETY: `slice::<u8>` needs only initialized bytes: the CPU payload of a Storage that is read is
            // fully initialized, and the `read_encoded` guard held for this match (or read-only region backing)
            // excludes writers.
            (Allocation::Cpu(value), Device::Hip(device)) => Ok(Self::with_format(
                self.format,
                Allocation::Hip(HipAllocation::copy(unsafe { value.slice::<u8>() }, device)?),
            )),
            #[cfg(feature = "hip")]
            // SAFETY: published Storage has its full extent initialized on its owning stream, where this
            // download is ordered; the `read_encoded` guard held for this match excludes writers.
            (Allocation::Hip(value), Device::Cpu) => Ok(Self::with_format(
                self.format,
                Allocation::Cpu(unsafe { value.download().await? }),
            )),
            #[cfg(feature = "hip")]
            (Allocation::Hip(value), Device::Hip(device)) => {
                // SAFETY: published Storage has its full extent initialized on its owning stream, where this
                // download is ordered; the `read_encoded` guard held for this match excludes writers.
                let host = unsafe { value.download().await? };
                // SAFETY: `host` is a freshly downloaded, fully initialized CPU copy owned by this arm.
                Ok(Self::with_format(
                    self.format,
                    Allocation::Hip(HipAllocation::copy(unsafe { host.slice::<u8>() }, device)?),
                ))
            }
            #[cfg(all(feature = "cuda", feature = "hip"))]
            (Allocation::Cuda(value), Device::Hip(device)) => {
                let data = transit_native(value.data.as_ref(), value.device().stream(), device.stream()).await?;
                Ok(Self::with_format(
                    self.format,
                    Allocation::Hip(HipAllocation {
                        data,
                        device: device.clone(),
                    }),
                ))
            }
            #[cfg(all(feature = "cuda", feature = "hip"))]
            (Allocation::Hip(value), Device::Cuda(device)) => {
                let data = transit_native(value.data.as_ref(), value.device().stream(), device.stream()).await?;
                Ok(Self::with_format(
                    self.format,
                    Allocation::Cuda(CudaAllocation {
                        data,
                        device: device.clone(),
                    }),
                ))
            }
            // SAFETY: `slice::<u8>` needs only initialized bytes: the CPU payload of a Storage that is read is
            // fully initialized, and the `read_encoded` guard held for this match (or read-only region backing)
            // excludes writers.
            (Allocation::Cpu(value), Device::Cpu) => Ok(Self::with_format(
                self.format,
                Allocation::Cpu(CpuAllocation::copy(
                    unsafe { value.slice::<u8>() },
                    value.layout.align(),
                )?),
            )),
            #[cfg(feature = "cuda")]
            // SAFETY: `slice::<u8>` needs only initialized bytes: the CPU payload of a Storage that is read is
            // fully initialized, and the `read_encoded` guard held for this match (or read-only region backing)
            // excludes writers.
            (Allocation::Cpu(value), Device::Cuda(device)) => Ok(Self::with_format(
                self.format,
                Allocation::Cuda(CudaAllocation::copy(unsafe { value.slice::<u8>() }, device)?),
            )),
            #[cfg(feature = "cuda")]
            // SAFETY: published Storage has its full extent initialized on its owning stream, where this
            // download is ordered; the `read_encoded` guard held for this match excludes writers.
            (Allocation::Cuda(value), Device::Cpu) => Ok(Self::with_format(
                self.format,
                Allocation::Cpu(unsafe { value.download().await? }),
            )),
            #[cfg(feature = "cuda")]
            (Allocation::Cuda(value), Device::Cuda(device)) => {
                // SAFETY: published Storage has its full extent initialized on its owning stream, where this
                // download is ordered; the `read_encoded` guard held for this match excludes writers.
                let host = unsafe { value.download().await? };
                // SAFETY: `host` is a freshly downloaded, fully initialized CPU copy owned by this arm.
                Ok(Self::with_format(
                    self.format,
                    Allocation::Cuda(CudaAllocation::copy(unsafe { host.slice::<u8>() }, device)?),
                ))
            }
        }
    }
    pub(crate) async fn copy_with_buffers(
        &self,
        source: &crate::HostBuffers,
        target: &crate::HostBuffers,
    ) -> Result<Self> {
        Ok(Self::with_format(
            self.format,
            source.copy_allocation(self, target).await?,
        ))
    }
}
impl<T: TensorElement> From<Box<[T]>> for Storage {
    fn from(values: Box<[T]>) -> Self {
        Self::from_boxed_slice(values)
    }
}

fn bytes<T: TensorElement>(values: &[T]) -> &[u8] {
    // TensorElement requires MemoryValue: no padding, pointers or uninitialized bytes.
    // SAFETY: the pointer and `size_of_val(values)` describe exactly the borrowed slice, u8 has alignment 1, and
    // the returned borrow shares the lifetime of `values`.
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

// Readback uses an available small owner-local staging slot, otherwise staging
// the driver registers for the transfer, which a long one crosses an extent at a
// time. The driver retains staging and source through completion. No borrowed
// destination pointer is handed to DMA, including when this future is forgotten.
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn download_native<B: clumsy_gpu_driver::GpuBackend>(
    data: Option<&clumsy_gpu_driver::Buffer<B, u8>>,
    stream: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
    pool: Option<clumsy_gpu_driver::TransferPool<B>>,
) -> Result<CpuAllocation> {
    let Some(data) = data else {
        return CpuAllocation::new(0, 64);
    };
    let mut output = CpuAllocation::new(data.len(), 64)?;
    // SAFETY: callers pass initialized storage on its owner stream. The fresh
    // output is writable for the full byte extent and is published only on success.
    unsafe {
        let bytes = core::ptr::slice_from_raw_parts_mut(output.as_mut_ptr(), data.len());
        read_native(data, stream, pool, bytes).await?;
    }
    Ok(output)
}

/// Read `data` into `dst` through the staging [`download_native`] describes.
/// A `dst` that is not as long as `data` is refused before anything is read.
/// # Safety
/// `data` is initialized storage on its owner stream, and every byte of `dst`
/// is writable whenever the returned future is polled.
#[cfg(any(feature = "cuda", feature = "hip"))]
async unsafe fn read_native<B: clumsy_gpu_driver::GpuBackend>(
    data: &clumsy_gpu_driver::Buffer<B, u8>,
    stream: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
    pool: Option<clumsy_gpu_driver::TransferPool<B>>,
    dst: *mut [u8],
) -> Result<()> {
    // SAFETY: the caller's contract is the driver's.
    unsafe {
        match pool {
            Some(pool) => pool.download_raw_async(data.clone(), dst).await?,
            None => stream.download_raw_async(data.clone(), dst).await?,
        }
    }
    Ok(())
}

// Ordinary transfers use the same copy owner as reusable buffers, but pay for
// request-sized registration at setup. No independent host-copy fallback.
#[cfg(all(feature = "cuda", feature = "hip"))]
async fn transit_native<B: clumsy_gpu_driver::GpuBackend, C: clumsy_gpu_driver::GpuBackend>(
    data: Option<&clumsy_gpu_driver::Buffer<B, u8>>,
    source: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
    target: &std::rc::Rc<clumsy_gpu_driver::Stream<C>>,
) -> Result<Option<clumsy_gpu_driver::Buffer<C, u8>>> {
    let Some(data) = data else {
        return Ok(None);
    };
    let source = clumsy_gpu_driver::TransferPool::new(source.clone(), data.len(), 1)?;
    let destination = source.share_with(target.clone())?;
    copy_native_shared(Some(data), &source, &destination, target).await
}

#[cfg(all(feature = "cuda", feature = "hip"))]
pub(crate) async fn copy_native_shared<B: clumsy_gpu_driver::GpuBackend, C: clumsy_gpu_driver::GpuBackend>(
    data: Option<&clumsy_gpu_driver::Buffer<B, u8>>,
    source: &clumsy_gpu_driver::TransferPool<B>,
    target: &clumsy_gpu_driver::TransferPool<C>,
    stream: &std::rc::Rc<clumsy_gpu_driver::Stream<C>>,
) -> Result<Option<clumsy_gpu_driver::Buffer<C, u8>>> {
    anyhow::ensure!(
        source.shares_memory(target),
        "transit buffers must share the same host allocations"
    );
    let Some(data) = data else {
        return Ok(None);
    };
    // SAFETY: `copy_to` overwrites all `data.len()` bytes on `target`'s stream before returning this buffer and
    // drops it unread on error; only the completed buffer is handed to `stream`.
    let destination = unsafe { target.stream().alloc::<u8>(data.len())? };
    let (_source, mut destination) = source.copy_to(data.clone(), target, destination).await?;
    destination.handoff(stream)?;
    Ok(Some(destination))
}
