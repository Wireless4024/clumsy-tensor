//! Shared host/device execution for the data fill/copy family.
use crate::storage::Allocation;
use crate::{
    DType,
    DynLayout,
    Result,
    Tensor,
    TensorElement,
    TensorError,
};
mod composition;
mod rows;
use clumsy_kernels::data::{
    PreparedCopy,
    arguments::{
        FillArgs,
        Stored,
        StoredWord,
    },
};

#[cfg(feature = "dynamic")]
use clumsy_kernels::data::arguments::FillKernel;
use futures_util::future::Either;

#[cfg(any(feature = "cuda", feature = "hip"))]
use anyhow::Context;
#[cfg(feature = "cuda")]
use clumsy_kernels::cuda::UseGuard;

pub(crate) async fn scalar_like(tensor: &Tensor, value: f64) -> Result<Tensor> {
    match tensor.dtype() {
        DType::F32 => Tensor::from_slice_on(&[value as f32], &[], &tensor.device().to_owned()).await,
        DType::F64 => Tensor::from_slice_on(&[value], &[], &tensor.device().to_owned()).await,
        DType::DECIMAL128 => {
            let value = <f64 as clumsy_compute::TryCastImpl<clumsy_compute::BigDecimal<3>>>::try_cast_into(value)?;
            Tensor::from_slice_on(&[value], &[], &tensor.device().to_owned()).await
        }
        DType::DECIMAL512 => {
            let value = <f64 as clumsy_compute::TryCastImpl<clumsy_compute::BigDecimal<15>>>::try_cast_into(value)?;
            Tensor::from_slice_on(&[value], &[], &tensor.device().to_owned()).await
        }
        _ => Err(TensorError::UnsupportedOperation {
            operation: "scalar_like",
            dtype: tensor.dtype(),
        }
        .into()),
    }
}
impl Tensor {
    /// Independent ones on the same owner and with the same shape.
    /// Stores one scalar and broadcasts it with zero strides; no input values
    /// are read and no derivative connection to this Tensor is created.
    pub async fn ones_like(&self) -> Result<Self> {
        crate::capture::if_capture(|| crate::capture::reject("ones_like scalar construction"))?;
        let one = match self.dtype() {
            DType::DECIMAL128 => {
                Tensor::from_slice_on(&[clumsy_compute::BigDecimal::<3>::ONE], &[], &self.device().to_owned()).await?
            }
            DType::DECIMAL512 => {
                Tensor::from_slice_on(&[clumsy_compute::BigDecimal::<15>::ONE], &[], &self.device().to_owned()).await?
            }
            _ => scalar_like(self, 1.).await?,
        };
        one.broadcast_as(&self.layout().dims().collect::<Vec<_>>())
    }
    /// Independent zeros on the same owner and with the same shape; see `ones_like`.
    pub async fn zeros_like(&self) -> Result<Self> {
        self.full_like(0.).await
    }
    /// Independent constant on the same owner and with the same shape, converted from
    /// f64 to this dtype. Stores one scalar and broadcasts it with zero strides; no
    /// input values are read and no derivative connection to this Tensor is created.
    pub async fn full_like(&self, value: f64) -> Result<Self> {
        crate::capture::if_capture(|| crate::capture::reject("full_like scalar construction"))?;
        scalar_like(self, value)
            .await?
            .broadcast_as(&self.layout().dims().collect::<Vec<_>>())
    }
}

// A CPU or native fill or copy is complete or enqueued on return. A dynamic
// device's allocation and launch are still to be awaited, and so is the copy
// a U24 fill is made of, on every owner.
type Pending<'a, T> = Either<T, crate::LocalFuture<'a, Result<T>>>;

async fn settle<T>(pending: Result<Pending<'_, T>>) -> Result<T> {
    match pending? {
        Either::Left(done) => Ok(done),
        Either::Right(launch) => launch.await,
    }
}

#[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::data::fill"))]
pub(crate) async fn fill<T: TensorElement>(target: &Tensor, value: T) -> Result<()> {
    settle(<() as Fill<T>>::apply(target, value)).await
}

trait Fill<T: TensorElement> {
    fn apply<'a>(target: &'a Tensor, value: T) -> Result<Pending<'a, ()>>;
    fn full<'a>(
        value: T,
        dims: &'a [usize],
        device: &'a crate::Device,
        pool: Option<&'a crate::TensorPool>,
    ) -> Result<Pending<'a, Tensor>>;
}
impl<T: TensorElement> Fill<T> for () {
    default fn apply<'a>(target: &'a Tensor, value: T) -> Result<Pending<'a, ()>> {
        if T::DTYPE == DType::U24 {
            return Ok(Either::Right(Box::pin(fill_by_copy(target, value))));
        }
        Err(TensorError::UnsupportedOperation {
            operation: "fill",
            dtype: target.dtype(),
        }
        .into())
    }
    default fn full<'a>(
        value: T,
        dims: &'a [usize],
        device: &'a crate::Device,
        pool: Option<&'a crate::TensorPool>,
    ) -> Result<Pending<'a, Tensor>> {
        if T::DTYPE == DType::U24 {
            return Ok(Either::Right(Box::pin(full_by_copy(value, dims, device, pool))));
        }
        Err(TensorError::UnsupportedOperation {
            operation: "full",
            dtype: T::DTYPE,
        }
        .into())
    }
}

/// One stored `value`, broadcast over `len` positions. A fill has no word for
/// the three bytes of a U24, so its values are copied from this.
async fn repeated<T: TensorElement>(value: T, len: usize, device: &crate::Device) -> Result<Tensor> {
    Tensor::from_slice_on(&[value], &[], device).await?.broadcast_as(&[len])
}

// The exclusive grant on the destination excludes every other access while a
// dynamic device prepares and submits. Nothing reborrows this cell meanwhile.
#[allow(clippy::await_holding_refcell_ref)]
async fn fill_by_copy<T: TensorElement>(target: &Tensor, value: T) -> Result<()> {
    if target.dtype() != T::DTYPE {
        return Err(TensorError::DType {
            expected: target.dtype(),
            actual: T::DTYPE,
        }
        .into());
    }
    let source = repeated(value, target.numel(), &target.device().to_owned()).await?;
    let mut storage = target.storage().write()?;
    copy_into(&source, &mut storage, target.start_offset()).await
}

async fn full_by_copy<T: TensorElement>(
    value: T,
    dims: &[usize],
    device: &crate::Device,
    pool: Option<&crate::TensorPool>,
) -> Result<Tensor> {
    let len = DynLayout::contiguous(dims).map_err(TensorError::from)?.numel();
    copy_new_in(&repeated(value, len, device).await?, pool)
        .await?
        .reshape(dims)
}
impl<T: TensorElement + StoredWord> Fill<T> for () {
    // The exclusive grant excludes every other access while a dynamic device
    // prepares and submits. Nothing reborrows this storage cell meanwhile.
    #[allow(clippy::await_holding_refcell_ref)]
    fn apply<'a>(target: &'a Tensor, value: T) -> Result<Pending<'a, ()>> {
        if target.dtype() != T::DTYPE {
            return Err(TensorError::DType {
                expected: target.dtype(),
                actual: T::DTYPE,
            }
            .into());
        }
        let mut storage = target.storage().write()?;
        #[cfg(feature = "dynamic")]
        if matches!(&*storage, Allocation::Dynamic(_)) {
            return Ok(Either::Right(Box::pin(async move {
                fill_dynamic(&mut storage, target.start_offset(), target.numel(), value).await
            })));
        }
        fill_allocation(&mut storage, target.start_offset(), target.numel(), value).map(Either::Left)
    }
    fn full<'a>(
        value: T,
        dims: &'a [usize],
        device: &'a crate::Device,
        pool: Option<&'a crate::TensorPool>,
    ) -> Result<Pending<'a, Tensor>> {
        let layout = DynLayout::contiguous(dims).map_err(TensorError::from)?;
        let bytes = layout
            .numel()
            .checked_mul(size_of::<T>())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(TensorError::Layout(crate::LayoutError::ArithmeticOverflow))?;
        #[cfg(feature = "dynamic")]
        if let crate::Device::Dynamic(dynamic) = device {
            return Ok(Either::Right(Box::pin(async move {
                let allocation = filled_dynamic(dynamic, &layout, value).await?;
                // SAFETY: the launch wrote every value of this exactly sized allocation, or it holds
                // none; an error drops it unpublished.
                Tensor::from_storage(unsafe { crate::Storage::initialized(T::DTYPE, allocation) }, layout, 0)
            })));
        }
        let mut allocation = if let Some(pool) = pool {
            pool.acquire(bytes, device.as_ref())?
        } else {
            crate::PooledAllocation::unpooled(Allocation::new(bytes, device.as_ref())?)
        };
        fill_allocation(allocation.allocation_mut(), 0, layout.numel(), value)?;
        // SAFETY: `fill_allocation` wrote, or enqueued on the owner stream, all `numel` T values of this exactly sized,
        // T-aligned allocation; an error drops it unpublished.
        Tensor::from_storage(unsafe { allocation.assume_init(T::DTYPE) }, layout, 0).map(Either::Left)
    }
}

#[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::data::full"))]
pub(crate) async fn full<T: TensorElement>(value: T, dims: &[usize], device: &crate::Device) -> Result<Tensor> {
    let pool = crate::pool::current_for(device.as_ref());
    full_in(value, dims, device, pool.as_ref()).await
}

pub(crate) async fn full_in<T: TensorElement>(
    value: T,
    dims: &[usize],
    device: &crate::Device,
    pool: Option<&crate::TensorPool>,
) -> Result<Tensor> {
    let attempt = settle(<() as Fill<T>>::full(value, dims, device, pool)).await;
    #[cfg(feature = "dynamic")]
    if let crate::Device::Dynamic(dynamic) = device {
        return match attempt {
            Err(refusal) => {
                crate::execution::dynamic::last_resort(dynamic, refusal, [], async |[]| {
                    Box::pin(full_in(value, dims, &crate::Device::Cpu, None)).await
                })
                .await
            }
            output => output,
        };
    }
    attempt
}

/// The catalogue module that holds the data family's entries.
#[cfg(feature = "dynamic")]
pub(crate) const DATA: crate::Module = crate::Module::registered("data");

/// A fresh allocation on a dynamic device holding `value` in every element of
/// the contiguous `layout`, written by the data family's fill entry. Such a
/// buffer takes its physical format at creation, so none comes from a pool.
/// It is allocated once the device admits the fill; a layout of no elements
/// is allocated without a launch.
#[cfg(feature = "dynamic")]
pub(crate) async fn filled_dynamic<T: TensorElement + StoredWord>(
    dynamic: &crate::DynamicDevice,
    layout: &DynLayout,
    value: T,
) -> Result<Allocation> {
    let owner = crate::Device::Dynamic(dynamic.clone());
    let len = layout.numel();
    let written = crate::ValueSpec {
        layout: layout.clone(),
        offset: 0,
        format: crate::StorageFormat::Dense(T::DTYPE),
        dtype: T::DTYPE,
        owner: owner.clone(),
    };
    let entry = <T::Word as FillKernel>::KERNEL;
    // SAFETY: the output is fresh and the fill entry writes all `len` T values of it
    // without reading any; the packet is the one the native devices bind.
    let mut output = unsafe {
        crate::operation::kernel::Kernel::new(&owner, &DATA, &entry)
            .built_in_fresh(dynamic, &[], &[], &[written], |_, outputs, _| {
                Ok(FillArgs::new(outputs[0].dense::<T>()?, len, value))
            })
            .await?
    };
    output
        .pop()
        .ok_or_else(|| anyhow::anyhow!("a fill launch returns its one output"))
}

/// Fill `len` values from element `offset` of a dynamic allocation through
/// the data family's fill entry. The destination is bound as exactly the
/// bytes written, so the launch declares nothing about the storage around
/// them, initialized or not.
#[cfg(feature = "dynamic")]
async fn fill_dynamic<T: TensorElement + StoredWord>(
    storage: &mut Allocation,
    offset: usize,
    len: usize,
    value: T,
) -> Result<()> {
    let Allocation::Dynamic(allocation) = storage else {
        return Err(TensorError::BackendMismatch.into());
    };
    if len == 0 {
        return Ok(());
    }
    let end = offset
        .checked_add(len)
        .and_then(|end| end.checked_mul(size_of::<T>()))
        .ok_or(TensorError::StorageBounds)?;
    let format = crate::StorageFormat::Dense(T::DTYPE);
    let mut destination = Allocation::Dynamic(allocation.region(offset * size_of::<T>()..end, format)?);
    let device = allocation.device();
    let owner = crate::Device::Dynamic(device.clone());
    let written = crate::ValueSpec {
        layout: DynLayout::contiguous(&[len]).map_err(TensorError::from)?,
        offset: 0,
        format,
        dtype: T::DTYPE,
        owner: owner.clone(),
    };
    let entry = <T::Word as FillKernel>::KERNEL;
    // SAFETY: the caller's exclusive access covers these bytes, which the
    // fill entry writes in full and never reads; the packet is the one the
    // native devices bind.
    unsafe {
        crate::operation::kernel::Kernel::new(&owner, &DATA, &entry)
            .built_in(device, &[], &[], &[written], &[&mut destination], |_, outputs, _| {
                Ok(FillArgs::new(outputs[0].dense::<T>()?, len, value))
            })
            .await
    }
}

pub(crate) fn fill_allocation<T: TensorElement + StoredWord>(
    storage: &mut Allocation,
    offset: usize,
    len: usize,
    value: T,
) -> Result<()> {
    match storage {
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(_) => Err(TensorError::UnsupportedBackend { operation: "fill" }.into()),
        #[cfg(feature = "hip")]
        Allocation::Hip(allocation) => {
            if len == 0 {
                return Ok(());
            }
            let device = allocation.device.clone();
            device.context().bind_to_thread()?;
            {
                let (output, _guard) = allocation.write();
                let args = FillArgs::new((output + (offset * size_of::<T>()) as u64) as *mut T, len, value);
                // SAFETY: callers keep `offset + len` inside this T-aligned allocation (contiguous TensorMut
                // view, exact `full` allocation or FP8 header extents); the write guard keeps the address owned
                // and ordered on this device's stream through the enqueue, and `args.kernel()` is the fill of T's word.
                unsafe {
                    device.launch(&clumsy_kernels::DATA, &args.kernel(), &args, &())?;
                }
            }
            device.context().check_err()?;
            Ok(())
        }
        Allocation::Cpu(allocation) => {
            let output = allocation.as_mut_ptr().cast::<T>().wrapping_add(offset);
            let args = FillArgs::new(output, len, value);
            // SAFETY: callers keep `offset + len` inside this T-aligned allocation, and `&mut Allocation` is exclusive.
            unsafe {
                args.kernel().dispatch(args);
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Allocation::Cuda(allocation) => {
            let device = allocation.device.clone();
            let stream = device.stream();
            device.context().bind_to_thread()?;
            let (output, _guard) = allocation.write();
            let output = (output + (offset * size_of::<T>()) as u64) as *mut T;
            let args = FillArgs::new(output, len, value);
            // SAFETY: as for HIP: callers bound `offset + len`, and the write guard keeps the address owned and ordered
            // on this device's stream through the typed launch.
            unsafe {
                let mut modules = device.modules().borrow_mut();
                if args.len != 0 {
                    modules.launch(&clumsy_kernels::DATA, stream, &args.kernel(), &args, &())?;
                }
            }
            device.context().check_err()?;
            Ok(())
        }
    }
}

// The exclusive grant on the destination excludes every other access while a
// dynamic device prepares and submits. Nothing reborrows this cell meanwhile.
#[allow(clippy::await_holding_refcell_ref)]
#[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::data::copy"))]
pub(crate) async fn copy(source: &Tensor, target: &Tensor) -> Result<()> {
    if !source.device().same_device(&target.device()) {
        return Err(TensorError::BackendMismatch.into());
    }
    if source.dtype() != target.dtype() {
        return Err(TensorError::DType {
            expected: target.dtype(),
            actual: source.dtype(),
        }
        .into());
    }
    if !source.layout().dims().eq(target.layout().dims()) {
        return Err(TensorError::ShapeMismatch.into());
    }
    // The copy kernels honour the source strides only and write the target in
    // contiguous logical order from its start offset.
    if !target.layout().is_contiguous() {
        return Err(TensorError::StridedDestination.into());
    }
    let mut target_storage = target.storage().write_ranges(&[target.byte_span()?])?;
    copy_into(source, &mut target_storage, target.start_offset()).await
}

macro_rules! copy_types {
    ($dispatch:ident) => {
        $dispatch!(
            U8 => u8, I8 => i8, U16 => u16, I16 => i16, U24 => crate::U24, U32 => u32, I32 => i32,
            U64 => u64, I64 => i64, F32 => f32, F64 => f64, F16 => crate::F16,
            BF16 => crate::BF16, F8E4M3FN => crate::F8E4M3FN, F8E5M2 => crate::F8E5M2,
            F8E8M0FNU => crate::F8E8M0FNU, F4E2M1FN => crate::F4E2M1FN,
        )
    };
}

fn component_copy(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::FloatExpansion32 { .. } | DType::FloatExpansion64 { .. } | DType::BigDecimal { .. }
    )
}

/// A dynamic buffer keeps its physical format. The native component-copy
/// adapter would have to bind that buffer as a writable U32 or U64 region.
#[cfg(feature = "dynamic")]
fn check_copy_format(device: &crate::DynamicDevice, source: &Tensor) -> Result<()> {
    if !source.is_empty() && component_copy(source.dtype()) {
        return Err(crate::execution::dynamic::unsupported(
            device,
            "copy of composite storage",
        ));
    }
    Ok(())
}

/// Copy `source`'s values in logical order into `target` from element
/// `offset`. A CPU or native owner has copied or enqueued by the first poll;
/// only a dynamic device suspends.
pub(crate) async fn copy_into(source: &Tensor, target: &mut Allocation, offset: usize) -> Result<()> {
    if component_copy(source.dtype()) {
        let (components, limbs) = source.composite_components()?;
        let offset = offset.checked_mul(limbs).ok_or(TensorError::StorageBounds)?;
        return match components.dtype() {
            DType::U32 => settle(copy_typed::<u32>(&components, target, offset)).await,
            DType::U64 => settle(copy_typed::<u64>(&components, target, offset)).await,
            _ => unreachable!("expansion component dtype"),
        };
    }
    macro_rules! dispatch {
        ($($variant:ident => $ty:ty),+ $(,)?) => {
            match source.dtype() { $(DType::$variant => settle(copy_typed::<$ty>(source, target, offset)).await,)+
                dtype => Err(TensorError::UnsupportedOperation { operation: "copy", dtype }.into()),
            }
        };
    }
    copy_types!(dispatch)
}

// A CPU or native owner has copied or enqueued on return. A dynamic device's
// launch is still to be awaited: its future owns the source's read grant, which
// excludes aliased writes while the device prepares and submits, and nothing
// reborrows that cell meanwhile.
#[allow(clippy::await_holding_refcell_ref)]
fn copy_typed<'a, T>(source: &'a Tensor, target: &'a mut Allocation, offset: usize) -> Result<Pending<'a, ()>>
where
    T: TensorElement + Stored,
{
    let prepared = PreparedCopy::<T>::new(source.layout()).map_err(TensorError::from)?;
    let source_ranges = [source.byte_span()?];
    let source_storage = source.storage().read_encoded_ranges(&source_ranges)?;
    #[cfg(feature = "dynamic")]
    if let (Allocation::Dynamic(read), Allocation::Dynamic(written)) = (&*source_storage, &*target)
        && read.device().same_device(written.device())
    {
        // Empty copies still require matching owners and a source grant, but
        // never bind a destination (in particular, not a component view).
        if source.is_empty() {
            return Ok(Either::Left(()));
        }
        return Ok(Either::Right(Box::pin(async move {
            let Allocation::Dynamic(written) = &*target else {
                return Err(TensorError::BackendMismatch.into());
            };
            let end = offset
                .checked_add(source.numel())
                .and_then(|end| end.checked_mul(size_of::<T>()))
                .ok_or(TensorError::StorageBounds)?;
            // Only a private encoder destination can be writable and encoded.
            // Copy its header, codes or scales as storage words without ever
            // changing the backing format or publishing a dense alias.
            let format = match written.buffer().spec().format() {
                clumsy_kernels::backend::Format::Encoded(codec) => crate::StorageFormat::Encoded(codec),
                clumsy_kernels::backend::Format::Dense(_) => crate::StorageFormat::Dense(T::DTYPE),
            };
            let mut region = Allocation::Dynamic(written.region(offset * size_of::<T>()..end, format)?);
            settle(copy_dynamic(
                source,
                written.device(),
                &prepared,
                Some((&source_storage, &mut region)),
            ))
            .await
        })));
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let target_range = offset * size_of::<T>()..(offset + source.numel()) * size_of::<T>();
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let target_ranges = core::slice::from_ref(&target_range);
    let copied: Result<()> = match (&*source_storage, target) {
        (Allocation::Cpu(source_allocation), Allocation::Cpu(target_allocation)) => {
            let source_pointer = source_allocation
                .as_ptr()
                .cast::<T>()
                .wrapping_add(source.start_offset());
            let output = target_allocation.as_mut_ptr().cast::<T>().wrapping_add(offset);
            // SAFETY: Tensor validation keeps the source layout inside its initialized storage; callers keep
            // `offset + numel` inside the T-aligned, exclusive target, which a same-storage read cannot borrow.
            unsafe {
                prepared.bind(source_pointer, output).dispatch();
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        (Allocation::Cuda(source_allocation), Allocation::Cuda(target_allocation))
            if source_allocation.device.same_device(&target_allocation.device) =>
        {
            let device = &source_allocation.device;
            let stream = device.stream();
            let metadata = if prepared.metadata().is_empty() {
                None
            } else {
                Some(
                    stream
                        .clone_htod(prepared.metadata())
                        .context("upload copy layout metadata")?,
                )
            };
            device.context().bind_to_thread()?;
            // SAFETY: source_ranges covers every element addressed by the checked layout.
            let (source_address, _source_guard) = unsafe { source_allocation.read_ranges(&source_ranges)? };
            // SAFETY: the contiguous destination copy writes exactly target_ranges.
            let (output_address, _output_guard) = unsafe { target_allocation.write_ranges(target_ranges)? };
            let (axes, _axes_guard) = match &metadata {
                Some(data) => data.device_ptr(stream)?,
                None => (0, UseGuard::empty()),
            };
            let source_pointer = (source_address + (source.start_offset() * size_of::<T>()) as u64) as *const T;
            let output = (output_address + (offset * size_of::<T>()) as u64) as *mut T;
            let args = prepared.bind(source_pointer, output).with_metadata(axes as *const u8);
            // SAFETY: extents as on CPU; the metadata upload completed in `clone_htod`, and the guards keep
            // every address owned and ordered on this shared device stream through the enqueue.
            unsafe {
                use clumsy_kernels::data::arguments::BoundCopyArgs;
                let mut modules = device.modules().borrow_mut();
                if !args.is_empty() {
                    match &args {
                        BoundCopyArgs::Flat(a) => modules.launch(&clumsy_kernels::DATA, stream, &a.kernel(), a, &())?,
                        BoundCopyArgs::Inline32(a) => {
                            modules.launch(&clumsy_kernels::DATA, stream, &a.kernel(), a, &())?
                        }
                        BoundCopyArgs::Strided64(a) => {
                            modules.launch(&clumsy_kernels::DATA, stream, &a.kernel(), a, &())?
                        }
                    };
                }
            }
            device.context().check_err()?;
            Ok(())
        }
        #[cfg(feature = "hip")]
        (Allocation::Hip(source_allocation), Allocation::Hip(target_allocation))
            if source_allocation.device.same_device(&target_allocation.device) =>
        {
            if source.numel() == 0 {
                return Ok(Either::Left(()));
            }
            use clumsy_kernels::data::arguments::BoundCopyArgs;
            use clumsy_kernels::hip::UseGuard;
            let device = &source_allocation.device;
            let stream = device.stream();
            let metadata = if prepared.metadata().is_empty() {
                None
            } else {
                Some(
                    device
                        .upload(prepared.metadata())
                        .context("upload copy layout metadata")?,
                )
            };
            device.context().bind_to_thread()?;
            {
                // SAFETY: source_ranges covers every element addressed by the checked layout.
                let (source_address, _source_guard) = unsafe { source_allocation.read_ranges(&source_ranges)? };
                // SAFETY: the contiguous destination copy writes exactly target_ranges.
                let (output_address, _output_guard) = unsafe { target_allocation.write_ranges(target_ranges)? };
                let (axes, _axes_guard) = match &metadata {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let source_pointer = (source_address + (source.start_offset() * size_of::<T>()) as u64) as *const T;
                let output = (output_address + (offset * size_of::<T>()) as u64) as *mut T;
                let args = prepared.bind(source_pointer, output).with_metadata(axes as *const u8);
                // SAFETY: extents as on CPU; the metadata upload completed in `upload`, and the guards keep
                // every address owned and ordered on this shared device stream through the enqueue.
                unsafe {
                    match &args {
                        BoundCopyArgs::Flat(a) => device.launch(&clumsy_kernels::DATA, &a.kernel(), a, &())?,
                        BoundCopyArgs::Inline32(a) => device.launch(&clumsy_kernels::DATA, &a.kernel(), a, &())?,
                        BoundCopyArgs::Strided64(a) => device.launch(&clumsy_kernels::DATA, &a.kernel(), a, &())?,
                    };
                }
            }
            device.context().check_err()?;
            Ok(())
        }
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => Err(TensorError::BackendMismatch.into()),
    };
    copied.map(Either::Left)
}

/// Check the copy `packed` needs for this view and return the resulting
/// element offset. Only a contiguous view keeps its original storage.
#[cfg(feature = "dynamic")]
pub(crate) fn packing_offered(device: &crate::DynamicDevice, source: &Tensor) -> Result<usize> {
    if source.layout().is_contiguous() {
        return Ok(source.start_offset());
    }
    if source.is_empty() {
        return Ok(0);
    }
    crate::execution::family::output_bytes(source.numel(), source.dtype().size_in_bytes())?;
    check_copy_format(device, source)?;
    macro_rules! dispatch {
        ($($variant:ident => $ty:ty),+ $(,)?) => {
            match source.dtype() {
                $(DType::$variant => {
                    let prepared = PreparedCopy::<$ty>::new(source.layout()).map_err(TensorError::from)?;
                    copy_dynamic(source, device, &prepared, None).map(|_| 0)
                },)+
                dtype => Err(TensorError::UnsupportedOperation { operation: "copy", dtype }.into()),
            }
        };
    }
    copy_types!(dispatch)
}

/// Use the same packet for admission and execution. With no storage grants
/// this only checks the entry; no device allocation or transfer takes place.
#[cfg(feature = "dynamic")]
fn copy_dynamic<'a, T: TensorElement + Stored>(
    source: &'a Tensor,
    device: &'a crate::DynamicDevice,
    prepared: &'a PreparedCopy<T>,
    grants: Option<(&'a Allocation, &'a mut Allocation)>,
) -> Result<Pending<'a, ()>> {
    use clumsy_kernels::data::arguments::BoundCopyArgs;
    // The layout fixes the packet type before binding any addresses.
    macro_rules! form {
        ($variant:ident, $args:ident) => {
            copy_entry(
                source,
                device,
                prepared,
                grants,
                $args.kernel(),
                |packet| match packet {
                    BoundCopyArgs::$variant(args) => Ok(args),
                    _ => anyhow::bail!("a copy's packet form changed between selection and binding"),
                },
            )
        };
    }
    match prepared.bind(core::ptr::null(), core::ptr::null_mut()) {
        BoundCopyArgs::Flat(args) => form!(Flat, args),
        BoundCopyArgs::Inline32(args) => form!(Inline32, args),
        BoundCopyArgs::Strided64(args) => form!(Strided64, args),
    }
}

#[cfg(feature = "dynamic")]
#[allow(clippy::await_holding_refcell_ref)] // Hold the metadata read through submission.
fn copy_entry<'a, T: TensorElement + Stored, A: 'a>(
    source: &'a Tensor,
    device: &'a crate::DynamicDevice,
    prepared: &'a PreparedCopy<T>,
    grants: Option<(&'a Allocation, &'a mut Allocation)>,
    entry: clumsy_compute::TypedKernel<A>,
    packet: fn(clumsy_kernels::data::arguments::BoundCopyArgs<T::Word>) -> Result<A>,
) -> Result<Pending<'a, ()>> {
    use crate::operation::kernel::{
        Input,
        Kernel,
        Output,
        Scratch,
    };
    let owner = crate::Device::Dynamic(device.clone());
    let written = crate::ValueSpec::dense::<T>(&[source.numel()], owner.clone())?;
    let words = prepared.metadata_words();
    if words.iter().any(|&word| word > u32::MAX as u64) {
        return Err(crate::execution::dynamic::unsupported(
            device,
            "copy axes outside shader index range",
        ));
    }
    let bind = move |inputs: &[Input<'_>], outputs: &[Output<'_>], _: &[Scratch]| {
        let mut args = prepared.bind(inputs[0].dense::<T>()?, outputs[0].dense::<T>()?);
        if let Some(table) = inputs.get(1) {
            // Substitute the table binding for PreparedCopy's host pointer.
            args = args.with_metadata(table.dense::<u64>()?.cast());
        }
        packet(args)
    };
    if grants.is_none() || !words.is_empty() {
        let table;
        let inputs: &[&Tensor] = if words.is_empty() {
            &[source]
        } else {
            table = Tensor::from_slice(words, &[words.len()])?;
            &[source, &table]
        };
        Kernel::new(&owner, &DATA, &entry).offered_fresh(device, inputs, core::slice::from_ref(&written), bind)?;
    }
    let Some((from, destination)) = grants else {
        return Ok(Either::Left(()));
    };
    Ok(Either::Right(Box::pin(async move {
        let (table, axes);
        let (inputs, reads): (&[&Tensor], &[&Allocation]) = if words.is_empty() {
            (&[source], &[from])
        } else {
            table = Tensor::from_slice_on(words, &[words.len()], &owner).await?;
            axes = table.storage().read()?;
            (&[source, &table], &[from, &axes])
        };
        // SAFETY: the caller holds the source read and exclusive exact destination
        // region. The validated source layout counts storage words; any external
        // axes are initialized and read-granted until submission.
        unsafe {
            Kernel::new(&owner, &DATA, &entry)
                .built_in(device, inputs, reads, &[written], &[destination], bind)
                .await
        }
    })))
}

pub(crate) async fn copy_new(source: &Tensor) -> Result<Tensor> {
    let pool = crate::pool::current_for(source.device());
    copy_new_in(source, pool.as_ref()).await
}

#[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::data::copy_new_in"))]
pub(crate) async fn copy_new_in(source: &Tensor, pool: Option<&crate::TensorPool>) -> Result<Tensor> {
    let attempt = copy_on_owner(source, pool).await;
    crate::execution::or_last_resort(source, attempt, [source], async |[source]| {
        Box::pin(copy_new_in(&source, None)).await
    })
    .await
}
/// Pack a kernel input without crossing devices or recording a second public
/// operation. Capture and derivatives refer to the original view.
#[cfg(feature = "dynamic")]
pub(crate) async fn packed(source: &Tensor) -> Result<Tensor> {
    if source.layout().is_contiguous() {
        Ok(source.clone())
    } else {
        copy_on_owner(source, None).await
    }
}

async fn copy_on_owner(source: &Tensor, pool: Option<&crate::TensorPool>) -> Result<Tensor> {
    source.storage().require_dense("dense copy")?;
    let dims: Vec<_> = source.layout().dims().collect();
    let layout = DynLayout::contiguous(&dims).map_err(TensorError::from)?;
    // Only a valid materialization may be offered to another device on refusal.
    let bytes = crate::execution::family::output_bytes(source.numel(), source.dtype().size_in_bytes())?;
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = source.device() {
        check_copy_format(device, source)?;
    }
    // A dynamic device's buffer takes its physical format at creation, so it
    // comes from the device and not from the byte pool.
    #[cfg(feature = "dynamic")]
    let pool = pool.filter(|_| !matches!(source.device(), crate::DeviceRef::Dynamic(_)));
    let mut allocation = if let Some(pool) = pool {
        pool.acquire(bytes, source.device())?
    } else {
        let format = crate::StorageFormat::Dense(source.dtype());
        crate::PooledAllocation::unpooled(Allocation::new_format(bytes, format, source.device()).await?)
    };
    // Initialize/enqueue into the owned raw backing BEFORE publishing readable
    // storage. A failed copy drops/recycles bytes, never a partially valid Tensor.
    copy_into(source, allocation.allocation_mut(), 0).await?;
    // SAFETY: `copy_into` wrote, or enqueued on the owner stream, all `numel` values of this exactly sized allocation.
    let storage = unsafe { allocation.assume_init(source.dtype()) };
    Tensor::from_storage(storage, layout, 0)
}
