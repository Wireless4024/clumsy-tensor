//! Record the same compute-owned recipes used by scalar first-order kernels.
use crate::{
    DType,
    Result,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_compute::ops::{
    BinaryOp,
    Cos,
    Fma,
    Neg,
    NormCdf,
    Powf,
    Sin,
    UPowf,
    UPowi,
    backward::recipe::{
        AsyncUnaryVjpAlgebra,
        AsyncUnaryVjpRecipe,
        DerivativeExp,
        DerivativeSign,
    },
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;

pub(super) trait Capability<T> {
    fn supported() -> bool;
    fn gradient<'a>(
        &'a self,
        input: &'a Tensor,
        output: &'a Tensor,
        grad: &'a Tensor,
    ) -> LocalBoxFuture<'a, Result<Tensor>>;
}
impl<T, Op> Capability<T> for Op {
    default fn supported() -> bool {
        false
    }
    default fn gradient<'a>(
        &'a self,
        _: &'a Tensor,
        _: &'a Tensor,
        _: &'a Tensor,
    ) -> LocalBoxFuture<'a, Result<Tensor>> {
        async {
            Err(TensorError::HigherOrderNotSupported {
                operation: core::any::type_name::<Op>(),
            }
            .into())
        }
        .boxed_local()
    }
}
// Fractional powers are an optional recipe leaf, not a prerequisite for
// recording identities and polynomial arithmetic in other numeric formats.
trait Power<T: TensorElement> {
    fn apply(value: &Tensor, exponent: T) -> LocalBoxFuture<'_, Result<Tensor>>;
}
impl<T: TensorElement> Power<T> for () {
    default fn apply(_value: &Tensor, _exponent: T) -> LocalBoxFuture<'_, Result<Tensor>> {
        async {
            Err(TensorError::UnsupportedOperation {
                operation: "powf derivative",
                dtype: T::DTYPE,
            }
            .into())
        }
        .boxed_local()
    }
}
impl<T: TensorElement> Power<T> for ()
where
    Powf: BinaryOp<T>,
{
    fn apply(value: &Tensor, exponent: T) -> LocalBoxFuture<'_, Result<Tensor>> {
        value.apply(UPowf(exponent)).boxed_local()
    }
}
struct Algebra<'a>(&'a Tensor);
impl<T: TensorElement> AsyncUnaryVjpAlgebra<T> for Algebra<'_> {
    type Value = Tensor;
    type Predicate = Tensor;
    type Error = crate::Error;
    async fn constant(&self, value: T) -> Result<Tensor> {
        Tensor::from_slice_on(&[value], &[], &self.0.device().to_owned()).await
    }
    async fn constant_like(&self, value: T, like: &Tensor) -> Result<Tensor> {
        self.constant(value)
            .await?
            .broadcast_as(&like.layout().dims().collect::<crate::ShapeVec>())
    }
    async fn freeze(&self, value: &Tensor) -> Result<Tensor> {
        Ok(value.detach())
    }
    async fn unary<Op: clumsy_compute::ops::UnaryOp<T, Output = T> + 'static>(
        &self,
        value: &Tensor,
        op: Op,
    ) -> Result<Tensor> {
        value.apply(op).await
    }
    async fn add(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        lhs.add(rhs).await
    }
    async fn mul(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        lhs.mul(rhs).await
    }
    async fn div(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        lhs.div_custom(rhs, clumsy_compute::ops::Policy::Full).await
    }
    async fn div_full(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        lhs.div_custom(rhs, clumsy_compute::ops::Policy::Full).await
    }
    async fn mul_add(&self, lhs: &Tensor, rhs: &Tensor, addend: &Tensor) -> Result<Tensor> {
        crate::operation::invoke(
            Fma(clumsy_compute::ops::Policy::Full),
            &[lhs.clone(), rhs.clone(), addend.clone()],
        )
        .await
    }
    async fn neg(&self, value: &Tensor) -> Result<Tensor> {
        value.apply(Neg).await
    }
    async fn sin(&self, value: &Tensor) -> Result<Tensor> {
        value.apply(Sin).await
    }
    async fn cos(&self, value: &Tensor) -> Result<Tensor> {
        value.apply(Cos).await
    }
    async fn abs_continuation(&self, value: &Tensor) -> Result<Tensor> {
        let zero = crate::data::scalar_like(value, 0.).await?;
        value.lt(&zero).await?.where_cond(&value.apply(Neg).await?, value).await
    }
    async fn exp(&self, value: &Tensor) -> Result<Tensor> {
        value.exp().await
    }
    async fn tanh(&self, value: &Tensor) -> Result<Tensor> {
        value
            .apply(clumsy_compute::ops::Tanh::new(
                clumsy_compute::ops::TanhVariant::Accurate,
            ))
            .await
    }
    async fn tanh_slope(&self, value: &Tensor) -> Result<Tensor> {
        value.apply(clumsy_compute::ops::TanhSlope).await
    }
    async fn derivative_exp(&self, value: &Tensor, op: DerivativeExp) -> Result<Tensor> {
        value.apply(op).await
    }
    async fn normcdf(&self, value: &Tensor) -> Result<Tensor> {
        value.apply(NormCdf).await
    }
    async fn powf(&self, value: &Tensor, exponent: T) -> Result<Tensor> {
        <() as Power<T>>::apply(value, exponent).await
    }
    async fn powi(&self, value: &Tensor, exponent: u32) -> Result<Tensor> {
        value.apply(UPowi(exponent)).await
    }
    async fn is_sign_negative(&self, value: &Tensor) -> Result<Tensor> {
        value
            .detach()
            .apply(DerivativeSign)
            .await?
            .lt(&crate::data::scalar_like(value, 0.).await?)
            .await
    }
    async fn less(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        lhs.lt(rhs).await
    }
    async fn greater_equal(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        lhs.ge(rhs).await
    }
    async fn select<F: AsyncFnOnce() -> Result<Tensor>>(
        &self,
        condition: &Tensor,
        on_true: &Tensor,
        on_false: F,
    ) -> Result<Tensor> {
        condition.where_cond(on_true, &on_false().await?).await
    }
}
impl<T: TensorElement, Op: AsyncUnaryVjpRecipe<T>> Capability<T> for Op {
    fn supported() -> bool {
        matches!(
            T::DTYPE,
            DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512
        )
    }
    fn gradient<'a>(
        &'a self,
        input: &'a Tensor,
        output: &'a Tensor,
        grad: &'a Tensor,
    ) -> LocalBoxFuture<'a, Result<Tensor>> {
        async move {
            if !<Self as Capability<T>>::supported() {
                return Err(TensorError::HigherOrderNotSupported {
                    operation: core::any::type_name::<Op>(),
                }
                .into());
            }
            self.evaluate(&Algebra(input), input, output, grad).await
        }
        .boxed_local()
    }
}
