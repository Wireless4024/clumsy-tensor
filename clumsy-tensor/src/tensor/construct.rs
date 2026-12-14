//! Allocating constructors over the shared fill, random and upload paths. Each
//! returns an ordinary read-only handle; use the `TensorMut` forms or
//! [`Rng`] directly when writable ownership or explicit distribution
//! parameters are needed.
use super::{
    Result,
    Tensor,
    TensorElement,
    TensorError,
};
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
    Rng,
    TensorMut,
};
use anyhow::ensure;

/// Element types with a known zero and one, for [`Tensor::zeros`],
/// [`Tensor::ones`] and [`Tensor::eye`]. Primitive integers and the F32, F64, F16,
/// BF16, F8E4M3FN, F8E5M2 and F4E2M1FN floating types are covered; other dtypes use
/// [`TensorMut::full`] with an explicit value.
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

impl Tensor {
    /// Dense zeros of the element type `T` on `device`.
    ///
    /// ```
    /// use clumsy_tensor::{Device, Tensor};
    /// # clumsy_runtime::block_on(async {
    /// let z = Tensor::zeros::<f32>(&[2, 3], &Device::Cpu).await?;
    /// assert_eq!(z.as_slice::<f32>()?, &[0.0; 6]);
    /// let o = Tensor::ones::<u32>(&[2], &Device::Cpu).await?;
    /// assert_eq!(o.as_slice::<u32>()?, &[1, 1]);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub async fn zeros<T: ConstantElement>(dims: &[usize], device: &Device) -> Result<Self> {
        Ok(TensorMut::full(T::ZERO, dims, device).await?.into_tensor())
    }
    /// Dense ones of the element type `T` on `device`; see [`Self::zeros`].
    pub async fn ones<T: ConstantElement>(dims: &[usize], device: &Device) -> Result<Self> {
        Ok(TensorMut::full(T::ONE, dims, device).await?.into_tensor())
    }
    /// Dense copies of one value on `device`; the Rust type selects the dtype.
    pub async fn full<T: TensorElement>(value: T, dims: &[usize], device: &Device) -> Result<Self> {
        Ok(TensorMut::full(value, dims, device).await?.into_tensor())
    }
    /// The `size` by `size` identity matrix, built on the CPU and transferred.
    pub async fn eye<T: ConstantElement>(size: usize, device: &Device) -> Result<Self> {
        let count = size.checked_mul(size).ok_or(TensorError::StorageBounds)?;
        let mut values = vec![T::ZERO; count];
        for index in 0..size {
            values[index * size + index] = T::ONE;
        }
        Self::from_vec(values, &[size, size])?.to_device(device).await
    }
    /// Values `start, start + step, ...` below `end`, computed in F64 and cast to
    /// `T` once each, built on the CPU and transferred. A step pointing away from
    /// `end` yields an empty vector; a zero or nonfinite step is an error.
    ///
    /// ```
    /// use clumsy_tensor::{Device, Tensor};
    /// # clumsy_runtime::block_on(async {
    /// let x = Tensor::arange(0.0f32, 1.0, 0.25, &Device::Cpu).await?;
    /// assert_eq!(x.as_slice::<f32>()?, &[0.0, 0.25, 0.5, 0.75]);
    /// let empty = Tensor::arange(3.0f64, 0.0, 1.0, &Device::Cpu).await?;
    /// assert_eq!(empty.shape(), [0]);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub async fn arange<T>(start: T, end: T, step: T, device: &Device) -> Result<Self>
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
        Self::from_vec(values, &[count])?.to_device(device).await
    }
    /// Uniform samples in `[0, 1)` from this thread's default generator; see
    /// [`Rng::thread_default`] for seeding and [`Rng::uniform`] for explicit
    /// generators, bounds and the working dtype contract. Random construction is
    /// rejected inside graph capture, like every generator draw.
    pub async fn rand(dims: &[usize], dtype: DType, device: &Device) -> Result<Self> {
        Ok(Rng::thread_default()
            .uniform(dims, dtype, device, 0., 1.)
            .await?
            .into_tensor())
    }
    /// Standard normal samples from this thread's default generator; see
    /// [`Rng::thread_default`] for seeding and [`Rng::normal`] for explicit
    /// generators and parameters. Rejected inside graph capture, like every
    /// generator draw.
    ///
    /// ```
    /// use clumsy_tensor::{DType, Device, Rng, Tensor};
    /// # clumsy_runtime::block_on(async {
    /// let x = Tensor::randn(&[4, 4], DType::F32, &Device::Cpu).await?;
    /// assert_eq!(x.shape(), [4, 4]);
    /// assert!(x.as_slice::<f32>()?.iter().all(|v| v.is_finite()));
    /// let explicit = Rng::new(7).normal(&[4, 4], DType::F32, &Device::Cpu, 0., 1.).await?;
    /// assert_eq!(explicit.shape(), [4, 4]);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub async fn randn(dims: &[usize], dtype: DType, device: &Device) -> Result<Self> {
        Ok(Rng::thread_default()
            .normal(dims, dtype, device, 0., 1.)
            .await?
            .into_tensor())
    }
}
