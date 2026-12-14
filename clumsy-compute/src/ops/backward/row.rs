//! Numerical row-VJP expressions shared by scalar kernels and recorded values.
//! Reduction traversal belongs to the interpreter. These expressions preserve
//! reciprocal-stddev convention, operand order and backend rsqrt.
use super::super::{
    Policy,
    Rsqrt,
    UnaryOp,
};
use core::{
    convert::Infallible,
    marker::PhantomData,
    ops::{
        Add,
        Div,
        Mul,
        Sub,
    },
};

#[clumsy_compute_macros::scalar_recipe]
#[allow(async_fn_in_trait)]
pub trait AsyncRowVjpAlgebra {
    type Value;
    type Error;
    async fn add(&self, lhs: &Self::Value, rhs: &Self::Value) -> Result<Self::Value, Self::Error>;
    async fn sub(&self, lhs: &Self::Value, rhs: &Self::Value) -> Result<Self::Value, Self::Error>;
    async fn mul(&self, lhs: &Self::Value, rhs: &Self::Value) -> Result<Self::Value, Self::Error>;
    async fn div(&self, lhs: &Self::Value, rhs: &Self::Value) -> Result<Self::Value, Self::Error>;
    /// Backend reciprocal-square-root primitive.
    async fn rsqrt(&self, value: &Self::Value) -> Result<Self::Value, Self::Error>;
}
pub struct ScalarAlgebra<T>(PhantomData<T>);
impl<T> ScalarAlgebra<T> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}
impl<T> Default for ScalarAlgebra<T> {
    fn default() -> Self {
        Self::new()
    }
}
#[clumsy_compute_macros::scalar_recipe]
impl<T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>> AsyncRowVjpAlgebra
    for ScalarAlgebra<T>
where
    Rsqrt: UnaryOp<T, Output = T>,
{
    type Value = T;
    type Error = Infallible;
    #[inline(always)]
    async fn add(&self, lhs: &T, rhs: &T) -> Result<T, Infallible> {
        Ok(*lhs + *rhs)
    }
    #[inline(always)]
    async fn sub(&self, lhs: &T, rhs: &T) -> Result<T, Infallible> {
        Ok(*lhs - *rhs)
    }
    #[inline(always)]
    async fn mul(&self, lhs: &T, rhs: &T) -> Result<T, Infallible> {
        Ok(*lhs * *rhs)
    }
    #[inline(always)]
    async fn div(&self, lhs: &T, rhs: &T) -> Result<T, Infallible> {
        Ok(*lhs / *rhs)
    }
    #[inline(always)]
    async fn rsqrt(&self, value: &T) -> Result<T, Infallible> {
        Ok(Rsqrt(Policy::Full).scalar(*value))
    }
}
#[inline(always)]
pub fn scalar<T>(value: Result<T, Infallible>) -> T {
    match value {
        Ok(value) => value,
        Err(never) => match never {},
    }
}

#[clumsy_compute_macros::scalar_recipe]
#[inline(always)]
pub async fn async_softmax<A: AsyncRowVjpAlgebra>(
    a: &A,
    probability: &A::Value,
    grad: &A::Value,
    dot: &A::Value,
) -> Result<A::Value, A::Error> {
    a.mul(probability, &a.sub(grad, dot).await?).await
}
/// Mean square followed by epsilon and the backend rsqrt primitive.
#[clumsy_compute_macros::scalar_recipe]
#[inline(always)]
pub async fn async_inverse_std<A: AsyncRowVjpAlgebra>(
    a: &A,
    squares: &A::Value,
    count: &A::Value,
    eps: &A::Value,
) -> Result<A::Value, A::Error> {
    a.rsqrt(&a.add(&a.div(squares, count).await?, eps).await?).await
}
/// RMS backward also subtracts its structural positive-zero mean.
#[clumsy_compute_macros::scalar_recipe]
#[inline(always)]
pub async fn async_normalized<A: AsyncRowVjpAlgebra>(
    a: &A,
    input: &A::Value,
    mean: &A::Value,
    inverse_std: &A::Value,
) -> Result<A::Value, A::Error> {
    a.mul(&a.sub(input, mean).await?, inverse_std).await
}
#[clumsy_compute_macros::scalar_recipe]
#[inline(always)]
pub async fn async_norm_input<A: AsyncRowVjpAlgebra>(
    a: &A,
    weighted_grad: &A::Value,
    average: &A::Value,
    xhat: &A::Value,
    projection: &A::Value,
    inverse_std: &A::Value,
) -> Result<A::Value, A::Error> {
    a.mul(
        &a.sub(&a.sub(weighted_grad, average).await?, &a.mul(xhat, projection).await?)
            .await?,
        inverse_std,
    )
    .await
}
