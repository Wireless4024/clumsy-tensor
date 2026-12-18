//! Operator syntax over the named asynchronous operations. Each operator clones
//! its handles (no numerical copy) and returns a [`Pending`] future that runs
//! the matching named method when awaited. This adds one boxed future per
//! expression and no numerical path of its own: `&a + &b` is `a.add(&b)`,
//! `&a * 2.0f32` is `a.mul_scalar(2.0)`, `2.0f32 - &a` subtracts from a
//! same-owner scalar tensor, and `-&a` is `a.neg()`. A [`Pending`] is itself an
//! operand, so `2.0f32 * &a - &b` awaits the product before subtracting.
use super::{
    Result,
    Tensor,
    TensorElement,
};
use core::{
    future::Future,
    pin::Pin,
    task::{
        Context,
        Poll,
    },
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;

/// The not-yet-executed result of an operator expression. Await it to run the
/// operation; dropping it without awaiting runs nothing.
///
/// ```
/// use clumsy_tensor::Tensor;
/// # clumsy_runtime::block_on(async {
/// let a = Tensor::from_slice(&[1.0f32, 2.0], &[2])?;
/// let b = Tensor::from_slice(&[10.0f32, 20.0], &[2])?;
/// let y = (&a + &b).await?;
/// assert_eq!(y.as_slice::<f32>()?, &[11.0, 22.0]);
/// let z = (2.0f32 * &y - &a).await?;
/// assert_eq!(z.as_slice::<f32>()?, &[21.0, 42.0]);
/// assert_eq!((-&a).await?.as_slice::<f32>()?, &[-1.0, -2.0]);
/// # Ok::<(), clumsy_tensor::Error>(())
/// # })?;
/// # Ok::<(), clumsy_tensor::Error>(())
/// ```
#[must_use = "an operator expression runs only when awaited"]
pub struct Pending(LocalBoxFuture<'static, Result<Tensor>>);
impl Pending {
    fn new(work: impl Future<Output = Result<Tensor>> + 'static) -> Self {
        Self(work.boxed_local())
    }
}
impl Future for Pending {
    type Output = Result<Tensor>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.0.as_mut().poll(cx)
    }
}
impl core::fmt::Debug for Pending {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Pending")
    }
}

macro_rules! tensor_operators {
    ($($trait:ident $method:ident),+ $(,)?) => {$(
        impl core::ops::$trait<&Tensor> for &Tensor {
            type Output = Pending;
            fn $method(self, rhs: &Tensor) -> Pending {
                let (lhs, rhs) = (self.clone(), rhs.clone());
                Pending::new(async move { Tensor::$method(&lhs, &rhs).await })
            }
        }
        impl core::ops::$trait<Tensor> for &Tensor {
            type Output = Pending;
            fn $method(self, rhs: Tensor) -> Pending {
                let lhs = self.clone();
                Pending::new(async move { Tensor::$method(&lhs, &rhs).await })
            }
        }
        impl core::ops::$trait<&Tensor> for Tensor {
            type Output = Pending;
            fn $method(self, rhs: &Tensor) -> Pending {
                let rhs = rhs.clone();
                Pending::new(async move { Tensor::$method(&self, &rhs).await })
            }
        }
        impl core::ops::$trait<Tensor> for Tensor {
            type Output = Pending;
            fn $method(self, rhs: Tensor) -> Pending {
                Pending::new(async move { Tensor::$method(&self, &rhs).await })
            }
        }
        impl core::ops::$trait<Pending> for &Tensor {
            type Output = Pending;
            fn $method(self, rhs: Pending) -> Pending {
                let lhs = self.clone();
                Pending::new(async move {
                    let rhs = rhs.await?;
                    Tensor::$method(&lhs, &rhs).await
                })
            }
        }
        impl core::ops::$trait<Pending> for Tensor {
            type Output = Pending;
            fn $method(self, rhs: Pending) -> Pending {
                Pending::new(async move {
                    let rhs = rhs.await?;
                    Tensor::$method(&self, &rhs).await
                })
            }
        }
        impl core::ops::$trait<&Tensor> for Pending {
            type Output = Pending;
            fn $method(self, rhs: &Tensor) -> Pending {
                let rhs = rhs.clone();
                Pending::new(async move {
                    let lhs = self.await?;
                    Tensor::$method(&lhs, &rhs).await
                })
            }
        }
        impl core::ops::$trait<Tensor> for Pending {
            type Output = Pending;
            fn $method(self, rhs: Tensor) -> Pending {
                Pending::new(async move {
                    let lhs = self.await?;
                    Tensor::$method(&lhs, &rhs).await
                })
            }
        }
        impl core::ops::$trait<Pending> for Pending {
            type Output = Pending;
            fn $method(self, rhs: Pending) -> Pending {
                Pending::new(async move {
                    let lhs = self.await?;
                    let rhs = rhs.await?;
                    Tensor::$method(&lhs, &rhs).await
                })
            }
        }
    )+};
}
tensor_operators!(Add add, Sub sub, Mul mul, Div div);

macro_rules! scalar_operators {
    ($($trait:ident $method:ident => $named:ident : $op:ident),+ $(,)?) => {$(
        impl<T: TensorElement> core::ops::$trait<T> for &Tensor
        where
            clumsy_compute::ops::$op: clumsy_compute::ops::BinaryOp<T>,
        {
            type Output = Pending;
            fn $method(self, rhs: T) -> Pending {
                let lhs = self.clone();
                Pending::new(async move { lhs.$named(rhs).await })
            }
        }
        impl<T: TensorElement> core::ops::$trait<T> for Tensor
        where
            clumsy_compute::ops::$op: clumsy_compute::ops::BinaryOp<T>,
        {
            type Output = Pending;
            fn $method(self, rhs: T) -> Pending {
                Pending::new(async move { self.$named(rhs).await })
            }
        }
        impl<T: TensorElement> core::ops::$trait<T> for Pending
        where
            clumsy_compute::ops::$op: clumsy_compute::ops::BinaryOp<T>,
        {
            type Output = Pending;
            fn $method(self, rhs: T) -> Pending {
                Pending::new(async move { self.await?.$named(rhs).await })
            }
        }
    )+};
}
scalar_operators!(Add add => add_scalar: Add, Sub sub => sub_scalar: Sub, Mul mul => mul_scalar: Mul, Div div => div_scalar: Div);

// Scalar left operands for the common floating types. Addition and
// multiplication commute onto the bound scalar path; subtraction and division
// build a same-owner scalar tensor so the arithmetic order is preserved.
macro_rules! reverse_scalar_operators {
    ($($scalar:ty),+ $(,)?) => {$(
        impl core::ops::Add<&Tensor> for $scalar {
            type Output = Pending;
            fn add(self, rhs: &Tensor) -> Pending {
                let rhs = rhs.clone();
                Pending::new(async move { rhs.add_scalar(self).await })
            }
        }
        impl core::ops::Add<Tensor> for $scalar {
            type Output = Pending;
            fn add(self, rhs: Tensor) -> Pending {
                Pending::new(async move { rhs.add_scalar(self).await })
            }
        }
        impl core::ops::Mul<&Tensor> for $scalar {
            type Output = Pending;
            fn mul(self, rhs: &Tensor) -> Pending {
                let rhs = rhs.clone();
                Pending::new(async move { rhs.mul_scalar(self).await })
            }
        }
        impl core::ops::Mul<Tensor> for $scalar {
            type Output = Pending;
            fn mul(self, rhs: Tensor) -> Pending {
                Pending::new(async move { rhs.mul_scalar(self).await })
            }
        }
        impl core::ops::Sub<&Tensor> for $scalar {
            type Output = Pending;
            fn sub(self, rhs: &Tensor) -> Pending {
                let rhs = rhs.clone();
                Pending::new(async move {
                    let lhs = Tensor::from_slice_on(&[self], &[], &rhs.device().to_owned()).await?;
                    Tensor::sub(&lhs, &rhs).await
                })
            }
        }
        impl core::ops::Sub<Tensor> for $scalar {
            type Output = Pending;
            fn sub(self, rhs: Tensor) -> Pending {
                Pending::new(async move {
                    let lhs = Tensor::from_slice_on(&[self], &[], &rhs.device().to_owned()).await?;
                    Tensor::sub(&lhs, &rhs).await
                })
            }
        }
        impl core::ops::Div<&Tensor> for $scalar {
            type Output = Pending;
            fn div(self, rhs: &Tensor) -> Pending {
                let rhs = rhs.clone();
                Pending::new(async move {
                    let lhs = Tensor::from_slice_on(&[self], &[], &rhs.device().to_owned()).await?;
                    Tensor::div(&lhs, &rhs).await
                })
            }
        }
        impl core::ops::Div<Tensor> for $scalar {
            type Output = Pending;
            fn div(self, rhs: Tensor) -> Pending {
                Pending::new(async move {
                    let lhs = Tensor::from_slice_on(&[self], &[], &rhs.device().to_owned()).await?;
                    Tensor::div(&lhs, &rhs).await
                })
            }
        }
        impl core::ops::Add<Pending> for $scalar {
            type Output = Pending;
            fn add(self, rhs: Pending) -> Pending {
                Pending::new(async move { rhs.await?.add_scalar(self).await })
            }
        }
        impl core::ops::Mul<Pending> for $scalar {
            type Output = Pending;
            fn mul(self, rhs: Pending) -> Pending {
                Pending::new(async move { rhs.await?.mul_scalar(self).await })
            }
        }
        impl core::ops::Sub<Pending> for $scalar {
            type Output = Pending;
            fn sub(self, rhs: Pending) -> Pending {
                Pending::new(async move {
                    let rhs = rhs.await?;
                    let lhs = Tensor::from_slice_on(&[self], &[], &rhs.device().to_owned()).await?;
                    Tensor::sub(&lhs, &rhs).await
                })
            }
        }
        impl core::ops::Div<Pending> for $scalar {
            type Output = Pending;
            fn div(self, rhs: Pending) -> Pending {
                Pending::new(async move {
                    let rhs = rhs.await?;
                    let lhs = Tensor::from_slice_on(&[self], &[], &rhs.device().to_owned()).await?;
                    Tensor::div(&lhs, &rhs).await
                })
            }
        }
    )+};
}
reverse_scalar_operators!(f32, f64);

impl core::ops::Neg for &Tensor {
    type Output = Pending;
    fn neg(self) -> Pending {
        let value = self.clone();
        Pending::new(async move { Tensor::neg(&value).await })
    }
}
impl core::ops::Neg for Tensor {
    type Output = Pending;
    fn neg(self) -> Pending {
        Pending::new(async move { Tensor::neg(&self).await })
    }
}
impl core::ops::Neg for Pending {
    type Output = Pending;
    fn neg(self) -> Pending {
        Pending::new(async move { Tensor::neg(&self.await?).await })
    }
}
