//! Aligned CPU copies, dense constants, identity matrices, ranges and independent scalar broadcasts.
//! For writable storage use [`TensorMut::full`]. For random values draw from
//! [`crate::Rng`] and freeze the result with [`TensorMut::into_tensor`].
use crate::{
    BF16,
    CastImpl,
    DType,
    Device,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F16,
    FloatConstants,
    Result,
    Tensor,
    TensorElement,
    TensorError,
    TensorMut,
};
use anyhow::ensure;

/// Copy exactly `dims` worth of values into CPU storage with the requested
/// power-of-two base alignment (at least the element alignment). No elements
/// are added for padding. For the default alignment use [`Tensor::from_slice`].
pub fn from_slice_aligned<T: TensorElement>(values: &[T], dims: &[usize], alignment: usize) -> Result<Tensor> {
    let layout = crate::layout::checked_contiguous(values.len(), dims)?;
    Tensor::from_storage(crate::Storage::from_slice_aligned(values, alignment)?, layout, 0)
}

/// Element types with a known zero and one for [`eye`]. For other types use
/// [`full`] with an explicit value.
pub trait ConstantElement: TensorElement {
    /// The additive identity in this representation.
    const ZERO: Self;
    /// The multiplicative identity in this representation.
    const ONE: Self;
}
macro_rules! integer_constants {
    ($($ty:ty),+ $(,)?) => {$(
        impl ConstantElement for $ty {
            const ZERO: Self = 0;
            const ONE: Self = 1;
        }
    )+};
}
integer_constants!(u8, i8, u16, i16, u32, i32, u64, i64);
macro_rules! float_constants {
    ($($ty:ty),+ $(,)?) => {$(
        impl ConstantElement for $ty {
            const ZERO: Self = <$ty as FloatConstants>::ZERO;
            const ONE: Self = <$ty as FloatConstants>::ONE;
        }
    )+};
}
float_constants!(f32, f64, F16, BF16, F8E4M3FN, F8E5M2, F4E2M1FN);

/// Dense copies of one value on `device`; the Rust type selects the dtype.
/// Unlike [`full_like`], this initializes every storage element.
///
/// ```
/// use clumsy_tensor::{Device, operation::creation::full};
/// # clumsy_runtime::block_on(async {
/// let z = full(0f32, &[2, 3], &Device::Cpu).await?;
/// assert_eq!(z.as_slice::<f32>()?, &[0.0; 6]);
/// let o = full(1u32, &[2], &Device::Cpu).await?;
/// assert_eq!(o.as_slice::<u32>()?, &[1, 1]);
/// # Ok::<(), clumsy_tensor::Error>(())
/// # })?;
/// # Ok::<(), clumsy_tensor::Error>(())
/// ```
pub async fn full<T: TensorElement>(value: T, dims: &[usize], device: &Device) -> Result<Tensor> {
    Ok(TensorMut::full(value, dims, device).await?.into_tensor())
}

/// The `size` by `size` identity matrix, built on the CPU and transferred.
pub async fn eye<T: ConstantElement>(size: usize, device: &Device) -> Result<Tensor> {
    let count = size.checked_mul(size).ok_or(TensorError::StorageBounds)?;
    core::alloc::Layout::array::<T>(count).map_err(|_| TensorError::StorageBounds)?;
    let mut values = vec![T::ZERO; count];
    for index in 0..size {
        values[index * size + index] = T::ONE;
    }
    Tensor::from_vec(values, &[size, size])?.to_device(device).await
}

/// Values `start, start + step, ...` toward an exclusive `end`. Compute the
/// count and values in F64 on the CPU, cast each value once to `T`, then transfer.
/// A step pointing away from `end` yields an empty vector. Bounds and step must
/// be finite and the step nonzero.
///
/// ```
/// use clumsy_tensor::{Device, operation::creation::arange};
/// # clumsy_runtime::block_on(async {
/// let x = arange(0.0f32, 1.0, 0.25, &Device::Cpu).await?;
/// assert_eq!(x.as_slice::<f32>()?, &[0.0, 0.25, 0.5, 0.75]);
/// let empty = arange(3.0f64, 0.0, 1.0, &Device::Cpu).await?;
/// assert_eq!(empty.shape(), [0]);
/// # Ok::<(), clumsy_tensor::Error>(())
/// # })?;
/// # Ok::<(), clumsy_tensor::Error>(())
/// ```
pub async fn arange<T>(start: T, end: T, step: T, device: &Device) -> Result<Tensor>
where
    T: TensorElement + CastImpl<f64>,
    f64: CastImpl<T>,
{
    let (start, end, step): (f64, f64, f64) = (start.cast_into(), end.cast_into(), step.cast_into());
    ensure!(
        start.is_finite() && end.is_finite() && step.is_finite() && step != 0.0,
        "arange requires finite bounds and a nonzero finite step"
    );
    let span = (end - start) / step;
    let count = if span > 0.0 { span.ceil() } else { 0.0 };
    // Reject a span whose element count or byte size cannot be addressed instead
    // of letting the collection abort on capacity overflow.
    ensure!(
        count < (isize::MAX as usize / core::mem::size_of::<T>().max(1)) as f64,
        "arange would produce {count} elements, more than the addressable allocation"
    );
    let count = count as usize;
    let values = (0..count)
        .map(|index| (start + index as f64 * step).cast_into())
        .collect::<Vec<T>>();
    Tensor::from_vec(values, &[count])?.to_device(device).await
}

/// Independent ones with the shape, dtype and device of `input`. Uses exact
/// decimal one for registered decimals. Like [`full_like`], this broadcasts a
/// scalar without a gradient connection and rejects graph capture.
pub async fn ones_like(input: &Tensor) -> Result<Tensor> {
    crate::capture::if_capture(|| crate::capture::reject("ones_like scalar construction"))?;
    let one = match input.dtype() {
        DType::DECIMAL128 => {
            Tensor::from_slice_on(&[clumsy_compute::BigDecimal::<3>::ONE], &[], &input.device().to_owned()).await?
        }
        DType::DECIMAL512 => {
            Tensor::from_slice_on(
                &[clumsy_compute::BigDecimal::<15>::ONE],
                &[],
                &input.device().to_owned(),
            )
            .await?
        }
        _ => crate::data::scalar_like(input, 1.).await?,
    };
    one.broadcast_as(&input.shape())
}

/// Broadcast a scalar converted from `value` to the shape, dtype and device of
/// `input` (F32, F64 or registered decimal). No input values are read and no
/// derivative connection is created. Graph capture is not supported.
pub async fn full_like(input: &Tensor, value: f64) -> Result<Tensor> {
    crate::capture::if_capture(|| crate::capture::reject("full_like scalar construction"))?;
    crate::data::scalar_like(input, value)
        .await?
        .broadcast_as(&input.shape())
}
