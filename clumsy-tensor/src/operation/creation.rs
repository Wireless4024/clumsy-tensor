//! Aligned CPU copies, dense constants, identity matrices, ranges and independent scalar broadcasts.
//! For writable storage use [`TensorMut::full`]. For random values draw from
//! [`crate::Rng`] and freeze the result with [`TensorMut::into_tensor`].
use crate::{
    ArithmeticIdentity,
    BF16,
    Cast,
    CastImpl,
    Device,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
    Result,
    Tensor,
    TensorElement,
    TensorError,
    TensorMut,
};
use anyhow::ensure;
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalCastError,
    MathContext,
    RoundingMode,
};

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
macro_rules! real_constants {
    ($($ty:ty),+ $(,)?) => {$(
        impl ConstantElement for $ty {
            const ZERO: Self = <$ty as ArithmeticIdentity>::ZERO;
            const ONE: Self = <$ty as ArithmeticIdentity>::ONE;
        }
    )+};
}
real_constants!(
    f32,
    f64,
    F16,
    BF16,
    F8E4M3FN,
    F8E5M2,
    F4E2M1FN,
    BigDecimal<3>,
    BigDecimal<15>
);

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

/// Element types that can generate a CPU grid for [`arange`].
pub trait RangeElement: TensorElement {
    /// Generate the values before device transfer.
    fn range(start: Self, end: Self, step: Self) -> Result<Vec<Self>>;
}

/// Values `start, start + step, ...` toward an exclusive `end`.
/// Decimal grids count the exact steps and round each indexed value once,
/// half-even, at the destination precision. Other types compute the count and
/// values in F64 and cast each value once to `T`. Both paths run on the CPU.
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
pub async fn arange<T: RangeElement>(start: T, end: T, step: T, device: &Device) -> Result<Tensor> {
    let values = T::range(start, end, step)?;
    let count = values.len();
    Tensor::from_vec(values, &[count])?.to_device(device).await
}

macro_rules! primitive_ranges {
    ($($ty:ty),+ $(,)?) => {$(
        impl RangeElement for $ty {
            fn range(start: Self, end: Self, step: Self) -> Result<Vec<Self>> {
                primitive_range(start, end, step)
            }
        }
    )+};
}
primitive_ranges!(
    u8, i8, u16, i16, u32, i32, u64, i64, f32, f64, F16, BF16, F8E4M3FN, F8E5M2, F4E2M1FN, F8E8M0FNU
);

fn primitive_range<T>(start: T, end: T, step: T) -> Result<Vec<T>>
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
    Ok((0..count)
        .map(|index| (start + index as f64 * step).cast_into())
        .collect())
}

macro_rules! decimal_range {
    ($n:literal, $guard:literal, $($_rest:tt)*) => {
        impl RangeElement for BigDecimal<$n> {
            fn range(start: Self, end: Self, step: Self) -> Result<Vec<Self>> {
                decimal_grid::<$n, $guard>(start, end, step)
            }
        }
    };
}
clumsy_compute::registered_decimal_widths!(decimal_range);

fn decimal_grid<const N: usize, const A: usize>(
    start: BigDecimal<N>,
    end: BigDecimal<N>,
    step: BigDecimal<N>,
) -> Result<Vec<BigDecimal<N>>> {
    ensure!(step != BigDecimal::ZERO, "arange requires a nonzero step");
    if end.cmp(&start) != step.cmp(&BigDecimal::ZERO) {
        return Ok(Vec::new());
    }
    let (start, end, step) = (start.widen::<A>(), end.widen::<A>(), step.widen::<A>());
    // Every addressable index times a stored step fits exactly in the guard
    // (at most 20 extra digits). Rounding the positive span upward cannot cross
    // any such multiple. Likewise rounding the quotient up preserves its ceil,
    // even when a remote low digit puts the span just over an integer step.
    let up = MathContext::new(BigDecimal::<A>::max_precision(), RoundingMode::TowardPositive)?;
    let (span, stride) = if step > BigDecimal::ZERO {
        (end.sub_with_context(start, &up)?, step)
    } else {
        (start.sub_with_context(end, &up)?, step.exact_neg()?)
    };
    let length = span.div_with_context(stride, &up)?;
    let limit = isize::MAX as usize / size_of::<BigDecimal<N>>();
    ensure!(
        length <= BigInteger::from(limit).into(),
        "arange exceeds the addressable allocation"
    );
    let count = usize::from(length.rescale(0, RoundingMode::TowardPositive)?.coefficient());
    let context = BigDecimal::<N>::default_context();
    let mut values = Vec::with_capacity(count);
    for index in 0..count {
        let offset = step.exact_mul(BigInteger::from(index).into())?;
        let value = start.add_with_context(offset, &context)?;
        values.push(value.narrow_then_round(&context)?);
    }
    Ok(values)
}

/// A literal convertible directly to each real dtype supported by [`scalar_like`].
pub trait ScalarValue: TensorElement + CastImpl<f32> + CastImpl<f64> {
    fn decimal128(self) -> Result<BigDecimal<3>, DecimalCastError>;
    fn decimal512(self) -> Result<BigDecimal<15>, DecimalCastError>;
}

macro_rules! scalar_values {
    ($($ty:ty),+ => $short:ident, $wide:ident) => {$(
        impl ScalarValue for $ty {
            fn decimal128(self) -> Result<BigDecimal<3>, DecimalCastError> {
                scalar_values!($short self)
            }
            fn decimal512(self) -> Result<BigDecimal<15>, DecimalCastError> {
                scalar_values!($wide self)
            }
        }
    )+};
    (direct $value:ident) => { Ok($value.conv()) };
    (checked $value:ident) => { $value.try_conv() };
}
scalar_values!(u8, i8, u16, i16, u32, i32, u64, i64, BigDecimal<3> => direct, direct);
scalar_values!(BigDecimal<15> => checked, direct);
scalar_values!(f32, f64 => checked, checked);

/// Independent rank-zero constant on `input`'s device in its F32, F64 or
/// registered Decimal dtype. Pass an integer or parsed `BigDecimal` to avoid
/// binary rounding. Floating inputs import their stored value, not their text.
/// Never reads the input or records a gradient connection. Not capturable.
pub async fn scalar_like(input: &Tensor, value: impl ScalarValue) -> Result<Tensor> {
    crate::capture::if_capture(|| crate::capture::reject("scalar_like scalar construction"))?;
    crate::data::scalar_like(input, value).await
}

/// Independent ones with the shape, dtype and device of `input`. Like
/// [`full_like`], this broadcasts a scalar and rejects graph capture.
pub fn ones_like(input: &Tensor) -> impl Future<Output = Result<Tensor>> {
    full_like(input, 1u8)
}

/// Materialize a missing derivative as a broadcast zero, without a binary float import.
pub(crate) fn zeros_like(input: &Tensor) -> impl Future<Output = Result<Tensor>> {
    full_like(input, 0u8)
}

/// Broadcast [`scalar_like`] to the shape of `input` without copying its value.
pub async fn full_like(input: &Tensor, value: impl ScalarValue) -> Result<Tensor> {
    scalar_like(input, value)
        .await?
        .broadcast_as(&input.layout().dims().collect::<crate::ShapeVec>())
}
