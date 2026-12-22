//! One erased call per graph node; the element loop statically calls compute's
//! UnaryBackward. The owned operation is saved without cloning or reconstructing
//! Default. Output is supplied by the graph walker, not retained in its own node.
use super::recording;
use super::series::degree_scale;
use super::{
    TanhSeries,
    TaylorSeries,
};
use crate::operation::creation;
use crate::spec::{
    GradientServices,
    services,
};
use crate::{
    ArithmeticIdentity,
    DType,
    Result,
    Tensor,
    TensorElement,
    TensorError,
    TensorMut,
};
use clumsy_compute::{
    Contiguous,
    RawTensor,
    Scalar,
    ops::{
        UnaryBackward,
        UnaryOp,
    },
};
use core::{
    fmt,
    marker::PhantomData,
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;
mod direct;
#[cfg(any(feature = "cuda", feature = "hip"))]
mod gpu;
mod graph;
mod special;
pub(crate) use clumsy_kernels::unary::backward::WriteMode;
pub(crate) use special::record_adjacent;

pub(crate) trait Rule: fmt::Debug {
    fn name(&self) -> &'static str;
    fn graph(&self) -> bool {
        false
    }
    fn taylor_supported(&self) -> bool {
        false
    }
    fn taylor_hint(&self) -> Option<&'static str> {
        None
    }
    async fn taylor(&self, _: &TaylorSeries, _: &Tensor, _: usize) -> Result<TaylorSeries> {
        anyhow::bail!("automatic Taylor unary unsupported for {}", self.name())
    }
    async fn gradients(&self, _: &Tensor, _: &Tensor, _: &Tensor) -> Result<Tensor> {
        Err(TensorError::HigherOrderNotSupported { operation: self.name() }.into())
    }
    fn backward(
        &self,
        input: &Tensor,
        output: &Tensor,
        grad: &Tensor,
        target: &mut TensorMut,
        mode: WriteMode,
    ) -> Result<()>;
}
pub(crate) struct Factory<Op> {
    pub record: fn(Op, &Tensor, Tensor) -> Result<Tensor>,
    pub input: &'static GradientServices,
    pub output: &'static GradientServices,
}
trait Capability<T>: Sized {
    fn factory() -> Option<Factory<Self>>;
}
impl<T, Op: 'static> Capability<T> for Op {
    default fn factory() -> Option<Factory<Self>> {
        None
    }
}
impl<T, Op> Capability<T> for Op
where
    T: TensorElement,
    Op: UnaryBackward<T> + 'static,
    Op::Output: TensorElement,
    Op::InputGrad: TensorElement + ArithmeticIdentity + core::ops::Add<Output = Op::InputGrad>,
    Op::OutputGrad: TensorElement + ArithmeticIdentity,
{
    default fn factory() -> Option<Factory<Self>> {
        Some(Factory {
            record: |op, input, output| {
                super::builtin::unary(
                    output,
                    input,
                    Mixed::<T, Op> { op, input: PhantomData },
                    services::<Op::OutputGrad>(),
                )
            },
            input: services::<Op::InputGrad>(),
            output: services::<Op::OutputGrad>(),
        })
    }
}
impl<T, Op> Capability<T> for Op
where
    T: TensorElement + ArithmeticIdentity + core::ops::Add<Output = T>,
    Op: UnaryBackward<T, Output = T, InputGrad = T, OutputGrad = T> + 'static,
{
    fn factory() -> Option<Factory<Self>> {
        Some(Factory {
            record: |op, input, output| {
                super::builtin::unary(
                    output,
                    input,
                    Local::<T, Op> { op, input: PhantomData },
                    services::<T>(),
                )
            },
            input: services::<T>(),
            output: services::<T>(),
        })
    }
}
pub(crate) fn prepare<T: TensorElement, Op: UnaryOp<T> + 'static>(
    input: &Tensor,
    op: &Op,
) -> Result<Option<Factory<Op>>> {
    if !recording() || !input.requires_grad() {
        return Ok(None);
    }
    input.storage().require_dense("unary derivative input")?;
    let factory = match input.device() {
        #[cfg(feature = "dynamic")]
        crate::DeviceRef::Dynamic(_) => {
            // Keep the composed F32 rules used by mean and normalization, including graph construction.
            let op_type = op as &dyn core::any::Any;
            if T::DTYPE == DType::F32
                && (op_type.is::<clumsy_compute::ops::Neg>()
                    || op_type.is::<clumsy_compute::ops::UDiv<f32>>()
                    || op_type.is::<clumsy_compute::ops::Rsqrt>())
            {
                <Op as Capability<T>>::factory()
            } else {
                <Op as direct::Capability<T>>::factory(op, input)?
            }
        }
        _ => {
            if let Some(factory) = <Op as direct::Capability<T>>::factory(op, input)? {
                Some(factory)
            } else if matches!(input.device(), crate::DeviceRef::Cpu) {
                <Op as Capability<T>>::factory()
            } else {
                <Op as GpuCapability<T>>::factory(input)?
            }
        }
    };
    let factory = factory.ok_or_else(|| TensorError::BackwardNotSupported {
        operation: core::any::type_name::<Op>(),
    })?;
    let actual = input.backprop().expect("tracked input").gradient.dtype;
    if actual != factory.input.dtype {
        return Err(TensorError::UnsupportedGradient {
            operation: core::any::type_name::<Op>(),
            expected: factory.input.dtype,
            actual,
        }
        .into());
    }
    Ok(Some(factory))
}
trait GpuCapability<T>: Sized {
    fn factory(input: &Tensor) -> Result<Option<Factory<Self>>>;
}
impl<T, Op: 'static> GpuCapability<T> for Op {
    default fn factory(_: &Tensor) -> Result<Option<Factory<Self>>> {
        Ok(None)
    }
}
#[cfg(any(feature = "cuda", feature = "hip"))]
impl<T, Op> GpuCapability<T> for Op
where
    T: TensorElement + ArithmeticIdentity,
    Op: clumsy_kernels::unary::backward::BackwardKernel<T>
        + UnaryBackward<T, Output = T, InputGrad = T, OutputGrad = T>
        + 'static,
{
    fn factory(input: &Tensor) -> Result<Option<Factory<Self>>> {
        gpu::check::<T, Op>(input)?;
        Ok(Some(Factory {
            record: gpu::record::<T, Op>,
            input: services::<T>(),
            output: services::<T>(),
        }))
    }
}
fn validate(input: &Tensor, output: &Tensor, grad: &Tensor, target: &TensorMut, types: [DType; 4]) -> Result<()> {
    for (value, expected) in [input, output, grad, target.as_tensor()].into_iter().zip(types) {
        if value.dtype() != expected {
            return Err(TensorError::DType {
                expected,
                actual: value.dtype(),
            }
            .into());
        }
    }
    if !target.layout().is_contiguous() {
        return Err(TensorError::NonContiguous.into());
    }
    for source in [input, output, grad] {
        if !target.device().same_device(&source.device()) {
            return Err(TensorError::BackendMismatch.into());
        }
        if !target.layout().dims().eq(source.layout().dims()) {
            return Err(TensorError::ShapeMismatch.into());
        }
        if target.shares_storage(source) {
            return Err(TensorError::AliasedMutation.into());
        }
    }
    Ok(())
}
// Explicit smooth rules propagate all degrees in one node visit. Unsupported
// or numerically approximate configurations fail preflight, never auto-fallback.
trait TaylorCapability {
    fn supported(&self, _dtype: DType) -> bool;
    /// Spelled-out alternative configuration that does have a rule, for the preflight error.
    fn hint(&self, _dtype: DType) -> Option<&'static str>;
    fn propagate<'a>(
        &'a self,
        _: &'a TaylorSeries,
        _: &'a Tensor,
        _: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>>;
}
impl<T> TaylorCapability for T {
    default fn supported(&self, _dtype: DType) -> bool {
        false
    }
    default fn hint(&self, _dtype: DType) -> Option<&'static str> {
        None
    }
    default fn propagate<'a>(
        &'a self,
        _: &'a TaylorSeries,
        _: &'a Tensor,
        _: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move { anyhow::bail!("automatic Taylor unary unsupported for {}", core::any::type_name::<T>()) }
            .boxed_local()
    }
}
async fn scaled(value: &Tensor, scale: f64) -> Result<Tensor> {
    match value.dtype() {
        DType::F32 => value.mul_scalar(scale as f32).await,
        DType::F64 => value.mul_scalar(scale).await,
        _ => unreachable!("validated homogeneous Taylor unary"),
    }
}
impl TaylorCapability for clumsy_compute::ops::Exp {
    fn supported(&self, _dtype: DType) -> bool {
        true
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let mut y = TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                let mut sum: Option<Tensor> = None;
                for j in 1..=k {
                    let term =
                        degree_scale(&x.coefficient(j).await?.mul(&y.coefficients()[k - j]).await?, j, false).await?;
                    sum = Some(if let Some(v) = sum { v.add(&term).await? } else { term });
                }
                y.push(degree_scale(&sum.expect("positive Taylor degree"), k, true).await?)?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::Exp2 {
    fn supported(&self, dtype: DType) -> bool {
        matches!(dtype, DType::DECIMAL128 | DType::DECIMAL512)
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let input = &x.coefficients()[0];
            let device = input.device().to_owned();
            let base = match input.dtype() {
                DType::DECIMAL128 => {
                    Tensor::from_slice_on(
                        &[clumsy_compute::BigDecimal::<3>::ln_2(
                            &clumsy_compute::BigDecimal::<3>::default_context(),
                        )?],
                        &[],
                        &device,
                    )
                    .await?
                }
                DType::DECIMAL512 => {
                    Tensor::from_slice_on(
                        &[clumsy_compute::BigDecimal::<15>::ln_2(
                            &clumsy_compute::BigDecimal::<15>::default_context(),
                        )?],
                        &[],
                        &device,
                    )
                    .await?
                }
                _ => return Err(TensorError::HigherOrderNotSupported { operation: "Exp2" }.into()),
            };
            let mut y = TaylorSeries::constant(output.clone())?;
            // y'=ln(2)*x'*y, with a full-width decimal constant and tracked history.
            for k in 1..=order {
                let mut sum: Option<Tensor> = None;
                for j in 1..=k {
                    let term =
                        degree_scale(&x.coefficient(j).await?.mul(&y.coefficients()[k - j]).await?, j, false).await?;
                    sum = Some(if let Some(v) = sum { v.add(&term).await? } else { term });
                }
                y.push(degree_scale(&sum.expect("positive Taylor degree").mul(&base).await?, k, true).await?)?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::Cbrt {
    fn supported(&self, dtype: DType) -> bool {
        matches!(dtype, DType::DECIMAL128 | DType::DECIMAL512)
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let mut y = TaylorSeries::constant(output.clone())?;
            // 3*x*y'=x'*y; the real branch is smooth on either side of zero.
            // Coefficient k: 3*k*x0*yk=sum_j (4*j-3*k)*xj*y(k-j).
            for k in 1..=order {
                let thrice = k
                    .checked_mul(3)
                    .ok_or_else(|| anyhow::anyhow!("Taylor degree overflow"))?;
                let mut sum: Option<Tensor> = None;
                for j in 1..=k {
                    let four = j
                        .checked_mul(4)
                        .ok_or_else(|| anyhow::anyhow!("Taylor degree overflow"))?;
                    let term = degree_scale(
                        &x.coefficient(j).await?.mul(&y.coefficients()[k - j]).await?,
                        four.abs_diff(thrice),
                        false,
                    )
                    .await?;
                    let term = if four < thrice { term.neg().await? } else { term };
                    sum = Some(if let Some(v) = sum { v.add(&term).await? } else { term });
                }
                let denominator = degree_scale(&x.coefficients()[0], thrice, false).await?;
                y.push(
                    sum.expect("positive Taylor degree")
                        .div_custom(&denominator, clumsy_compute::ops::Policy::Full)
                        .await?,
                )?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::Expm1 {
    fn supported(&self, _dtype: DType) -> bool {
        true
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            // Positive degrees belong to exp(x); expm1(x0)+1 can erase its tail.
            let base = x.coefficients()[0].exp().await?;
            let exponential = clumsy_compute::ops::Exp.propagate(x, &base, order).await?;
            let mut coefficients = exponential.into_coefficients();
            coefficients[0] = output.clone();
            TaylorSeries::new(coefficients)
        }
        .boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::TanhSlope {
    fn supported(&self, _dtype: DType) -> bool {
        true
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let mut tanh = TanhSeries::new(order)?;
            for k in 0..=order {
                tanh.push(x.coefficient(k).await?).await?;
            }
            let mut slope = TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                let mut sum: Option<Tensor> = None;
                for j in 1..=k {
                    let mut product: Option<Tensor> = None;
                    for i in 0..=k - j {
                        let term = tanh.coefficient(i)?.mul(&slope.coefficients()[k - j - i]).await?;
                        product = Some(if let Some(v) = product {
                            v.add(&term).await?
                        } else {
                            term
                        });
                    }
                    let term = degree_scale(
                        &x.coefficient(j)
                            .await?
                            .mul(&product.expect("nonempty convolution"))
                            .await?,
                        j,
                        false,
                    )
                    .await?;
                    sum = Some(if let Some(v) = sum { v.add(&term).await? } else { term });
                }
                let numerator = degree_scale(&sum.expect("positive degree"), 2, false)
                    .await?
                    .neg()
                    .await?;
                slope.push(degree_scale(&numerator, k, true).await?)?;
            }
            Ok(slope)
        }
        .boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::Recip {
    fn supported(&self, dtype: DType) -> bool {
        self.0 == clumsy_compute::ops::Policy::Full || matches!(dtype, DType::DECIMAL128 | DType::DECIMAL512)
    }
    fn hint(&self, _: DType) -> Option<&'static str> {
        Some("Taylor rules admit the Full policy on binary floats: use x.recip_with(clumsy_compute::ops::Policy::Full)")
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let mut y = TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                let mut sum: Option<Tensor> = None;
                for j in 1..=k {
                    let term = x.coefficient(j).await?.mul(&y.coefficients()[k - j]).await?;
                    sum = Some(if let Some(v) = sum { v.add(&term).await? } else { term });
                }
                y.push(
                    sum.expect("positive degree")
                        .neg()
                        .await?
                        .div_custom(&x.coefficients()[0], clumsy_compute::ops::Policy::Full)
                        .await?,
                )?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::Rsqrt {
    fn supported(&self, dtype: DType) -> bool {
        self.0 == clumsy_compute::ops::Policy::Full || matches!(dtype, DType::DECIMAL128 | DType::DECIMAL512)
    }
    fn hint(&self, _: DType) -> Option<&'static str> {
        Some(
            "Taylor rules admit the Full policy on binary floats: use x.apply(clumsy_compute::ops::Rsqrt(clumsy_compute::ops::Policy::Full))",
        )
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let mut y = TaylorSeries::constant(output.clone())?;
            // 2*x*y'+x'*y=0; retain the actual input, saved output and all producers.
            for k in 1..=order {
                let twice = k
                    .checked_mul(2)
                    .ok_or_else(|| anyhow::anyhow!("Taylor degree overflow"))?;
                let mut sum: Option<Tensor> = None;
                for j in 1..=k {
                    let term = degree_scale(
                        &x.coefficient(j).await?.mul(&y.coefficients()[k - j]).await?,
                        twice - j,
                        false,
                    )
                    .await?;
                    sum = Some(if let Some(v) = sum { v.add(&term).await? } else { term });
                }
                let denominator = degree_scale(&x.coefficients()[0], twice, false).await?;
                y.push(
                    sum.expect("positive degree")
                        .neg()
                        .await?
                        .div_custom(&denominator, clumsy_compute::ops::Policy::Full)
                        .await?,
                )?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::Log1p {
    fn supported(&self, _dtype: DType) -> bool {
        true
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let mut y = TaylorSeries::constant(output.clone())?;
            let input = &x.coefficients()[0];
            let shifted = creation::ones_like(input).await?.add(input).await?;
            // (1+x)*y'=x'. The tracked sum retains later derivatives even if it rounds to one.
            for k in 1..=order {
                let mut numerator = degree_scale(&x.coefficient(k).await?, k, false).await?;
                for j in 1..k {
                    let term = degree_scale(
                        &x.coefficient(j).await?.mul(&y.coefficients()[k - j]).await?,
                        k - j,
                        false,
                    )
                    .await?;
                    numerator = numerator.sub(&term).await?;
                }
                y.push(
                    numerator
                        .div_custom(
                            &degree_scale(&shifted, k, false).await?,
                            clumsy_compute::ops::Policy::Full,
                        )
                        .await?,
                )?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
macro_rules! logarithm_base_taylor {
    ($op:ident,$constant:ident) => {
        impl TaylorCapability for clumsy_compute::ops::$op {
            fn supported(&self, dtype: DType) -> bool {
                matches!(dtype, DType::DECIMAL128 | DType::DECIMAL512)
            }
            fn propagate<'a>(
                &'a self,
                x: &'a TaylorSeries,
                output: &'a Tensor,
                order: usize,
            ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
                async move {
                    let input = &x.coefficients()[0];
                    let device = input.device().to_owned();
                    let base = match input.dtype() {
                        DType::DECIMAL128 => {
                            Tensor::from_slice_on(
                                &[clumsy_compute::BigDecimal::<3>::$constant(
                                    &clumsy_compute::BigDecimal::<3>::default_context(),
                                )?],
                                &[],
                                &device,
                            )
                            .await?
                        }
                        DType::DECIMAL512 => {
                            Tensor::from_slice_on(
                                &[clumsy_compute::BigDecimal::<15>::$constant(
                                    &clumsy_compute::BigDecimal::<15>::default_context(),
                                )?],
                                &[],
                                &device,
                            )
                            .await?
                        }
                        _ => {
                            return Err(TensorError::HigherOrderNotSupported {
                                operation: stringify!($op),
                            }
                            .into());
                        }
                    };
                    let mut y = TaylorSeries::constant(output.clone())?;
                    // ln(base)*x*y'=x'. Both x_0 and every supplied coefficient retain
                    // history; degree factors and the base constant stay in decimal.
                    for k in 1..=order {
                        let mut numerator = degree_scale(&x.coefficient(k).await?, k, false)
                            .await?
                            .div_custom(&base, clumsy_compute::ops::Policy::Full)
                            .await?;
                        for j in 1..k {
                            let term = degree_scale(
                                &x.coefficient(j).await?.mul(&y.coefficients()[k - j]).await?,
                                k - j,
                                false,
                            )
                            .await?;
                            numerator = numerator.sub(&term).await?;
                        }
                        y.push(
                            numerator
                                .div_custom(
                                    &degree_scale(input, k, false).await?,
                                    clumsy_compute::ops::Policy::Full,
                                )
                                .await?,
                        )?;
                    }
                    Ok(y)
                }
                .boxed_local()
            }
        }
    };
}
logarithm_base_taylor!(Log2, ln_2);
logarithm_base_taylor!(Log10, ln_10);
impl TaylorCapability for clumsy_compute::ops::Sqrt {
    fn supported(&self, dtype: DType) -> bool {
        self.0 == clumsy_compute::ops::Policy::Full || matches!(dtype, DType::DECIMAL128 | DType::DECIMAL512)
    }
    fn hint(&self, _: DType) -> Option<&'static str> {
        Some(
            "Taylor rules admit the Full policy on binary floats: use x.apply(clumsy_compute::ops::Sqrt(clumsy_compute::ops::Policy::Full))",
        )
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let mut y = TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                let mut numerator = x.coefficient(k).await?;
                for j in 1..k {
                    numerator = numerator
                        .sub(&y.coefficients()[j].mul(&y.coefficients()[k - j]).await?)
                        .await?;
                }
                y.push(
                    numerator
                        .div_custom(
                            &degree_scale(output, 2, false).await?,
                            clumsy_compute::ops::Policy::Full,
                        )
                        .await?,
                )?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::Log {
    fn supported(&self, _dtype: DType) -> bool {
        true
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let input = &x.coefficients()[0];
            let base = if matches!(input.dtype(), DType::DECIMAL128 | DType::DECIMAL512) {
                creation::ones_like(input)
                    .await?
                    .div_custom(input, clumsy_compute::ops::Policy::Full)
                    .await?
            } else {
                input.recip_with(clumsy_compute::ops::Policy::Full).await?
            };
            let mut inverse = TaylorSeries::constant(base)?;
            let mut y = TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                let mut sum: Option<Tensor> = None;
                for j in 1..=k {
                    let term = degree_scale(
                        &x.coefficient(j).await?.mul(&inverse.coefficients()[k - j]).await?,
                        j,
                        false,
                    )
                    .await?;
                    sum = Some(if let Some(v) = sum { v.add(&term).await? } else { term });
                }
                y.push(degree_scale(&sum.expect("positive degree"), k, true).await?)?;
                let mut numerator: Option<Tensor> = None;
                for j in 1..=k {
                    let term = x.coefficient(j).await?.mul(&inverse.coefficients()[k - j]).await?;
                    numerator = Some(if let Some(v) = numerator {
                        v.add(&term).await?
                    } else {
                        term
                    });
                }
                inverse.push(
                    numerator
                        .expect("positive degree")
                        .neg()
                        .await?
                        .div_custom(input, clumsy_compute::ops::Policy::Full)
                        .await?,
                )?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::Tanh {
    fn supported(&self, dtype: DType) -> bool {
        self.variant == clumsy_compute::ops::TanhVariant::Accurate
            || matches!(dtype, DType::DECIMAL128 | DType::DECIMAL512)
    }
    fn hint(&self, _: DType) -> Option<&'static str> {
        Some(
            "Taylor rules admit the accurate variant on binary floats: use x.apply(Tanh::new(TanhVariant::Accurate)) instead of x.tanh()",
        )
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let mut cache = TanhSeries::new(order)?;
            for k in 0..=order {
                cache.push(x.coefficient(k).await?).await?;
            }
            let mut y = TaylorSeries::constant(output.clone())?;
            for coefficient in &cache.coefficients()[1..] {
                y.push(coefficient.clone())?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::Neg {
    fn supported(&self, _dtype: DType) -> bool {
        true
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let mut y = TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                y.push(x.coefficient(k).await?.neg().await?)?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
// Fixed public Abs convention: sign at the primal, zero at zero/NaN.
// Coefficients keep their histories; this is not an analytic series at a kink.
impl TaylorCapability for clumsy_compute::ops::Abs {
    fn supported(&self, _dtype: DType) -> bool {
        true
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let primal = x.coefficients()[0].detach();
            let zero = crate::data::scalar_like(output, 0.).await?;
            let one = crate::data::scalar_like(output, 1.).await?;
            let negative = primal
                .lt(&zero)
                .await?
                .where_cond(&crate::data::scalar_like(output, -1.).await?, &zero)
                .await?;
            let factor = primal.gt(&zero).await?.where_cond(&one, &negative).await?;
            let mut y = TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                y.push(x.coefficient(k).await?.mul(&factor).await?)?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::Sqr {
    fn supported(&self, _dtype: DType) -> bool {
        true
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let mut y = TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                y.push(x.mul_coefficient(x, k).await?)?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::Cube {
    fn supported(&self, _dtype: DType) -> bool {
        true
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let mut square = TaylorSeries::constant(x.coefficients()[0].mul(&x.coefficients()[0]).await?)?;
            for k in 1..=order {
                square.push(x.mul_coefficient(x, k).await?)?;
            }
            let mut y = TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                y.push(square.mul_coefficient(x, k).await?)?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
macro_rules! bound_taylor {
    ($op:ident,$binary:ident,$value:ident,$this:ident,$body:expr) => {
        impl<T: TensorElement> TaylorCapability for clumsy_compute::ops::$op<T>
        where
            clumsy_compute::ops::$binary: clumsy_compute::ops::BinaryOp<T>,
        {
            fn supported(&self, _dtype: DType) -> bool {
                true
            }
            fn propagate<'a>(
                &'a self,
                x: &'a TaylorSeries,
                output: &'a Tensor,
                order: usize,
            ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
                async move {
                    let mut y = TaylorSeries::constant(output.clone())?;
                    let $this = self;
                    for k in 1..=order {
                        let $value = x.coefficient(k).await?;
                        y.push($body)?;
                    }
                    Ok(y)
                }
                .boxed_local()
            }
        }
    };
}
bound_taylor!(UAdd, Add, value, _op, value);
bound_taylor!(USub, Sub, value, _op, value);
bound_taylor!(UMul, Mul, value, op, value.mul_scalar(op.0).await?);
bound_taylor!(UDiv, Div, value, op, value.div_scalar(op.0).await?);
impl TaylorCapability for clumsy_compute::ops::Identity {
    fn supported(&self, _dtype: DType) -> bool {
        true
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let mut y = TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                y.push(x.coefficient(k).await?)?;
            }
            Ok(y)
        }
        .boxed_local()
    }
}
async fn sincos(x: &TaylorSeries, output: &Tensor, order: usize, sine: bool) -> Result<TaylorSeries> {
    let mut sin = vec![if sine {
        output.clone()
    } else {
        x.coefficients()[0].sin().await?
    }];
    let mut cos = vec![if sine {
        x.coefficients()[0].cos().await?
    } else {
        output.clone()
    }];
    for k in 1..=order {
        let mut ds: Option<Tensor> = None;
        let mut dc: Option<Tensor> = None;
        for j in 1..=k {
            let sj = degree_scale(&x.coefficient(j).await?.mul(&cos[k - j]).await?, j, false).await?;
            let product = x.coefficient(j).await?.mul(&sin[k - j]).await?;
            let cj = if matches!(output.dtype(), DType::DECIMAL128 | DType::DECIMAL512) {
                degree_scale(&product, j, false).await?.neg().await?
            } else {
                scaled(&product, -(j as f64)).await?
            };
            ds = Some(if let Some(value) = ds {
                value.add(&sj).await?
            } else {
                sj
            });
            dc = Some(if let Some(value) = dc {
                value.add(&cj).await?
            } else {
                cj
            });
        }
        sin.push(degree_scale(&ds.expect("positive degree"), k, true).await?);
        cos.push(degree_scale(&dc.expect("positive degree"), k, true).await?);
    }
    TaylorSeries::new(if sine { sin } else { cos })
}
impl TaylorCapability for clumsy_compute::ops::Sin {
    fn supported(&self, _dtype: DType) -> bool {
        true
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        sincos(x, output, order, true).boxed_local()
    }
}
impl TaylorCapability for clumsy_compute::ops::Cos {
    fn supported(&self, _dtype: DType) -> bool {
        true
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        sincos(x, output, order, false).boxed_local()
    }
}
struct Local<T, Op> {
    op: Op,
    input: PhantomData<fn(T) -> T>,
}
impl<T, Op> fmt::Debug for Local<T, Op> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(core::any::type_name::<Op>())
    }
}
impl<T, Op> Rule for Local<T, Op>
where
    T: TensorElement + core::ops::Add<Output = T>,
    Op: UnaryBackward<T, Output = T, InputGrad = T, OutputGrad = T> + 'static,
{
    fn name(&self) -> &'static str {
        core::any::type_name::<Op>()
    }
    fn graph(&self) -> bool {
        <Op as graph::Capability<T>>::supported()
    }
    fn taylor_supported(&self) -> bool {
        self.graph() && self.op.supported(T::DTYPE)
    }
    fn taylor_hint(&self) -> Option<&'static str> {
        if self.taylor_supported() {
            None
        } else {
            self.op.hint(T::DTYPE)
        }
    }
    async fn taylor(&self, input: &TaylorSeries, output: &Tensor, order: usize) -> Result<TaylorSeries> {
        self.op.propagate(input, output, order).await
    }
    async fn gradients(&self, input: &Tensor, output: &Tensor, grad: &Tensor) -> Result<Tensor> {
        <Op as graph::Capability<T>>::gradient(&self.op, input, output, grad).await
    }
    fn backward(
        &self,
        input: &Tensor,
        output: &Tensor,
        grad: &Tensor,
        target: &mut TensorMut,
        mode: WriteMode,
    ) -> Result<()> {
        <Op as UnaryBackward<T>>::validate_backward(&self.op).map_err(anyhow::Error::msg)?;
        validate(
            input,
            output,
            grad,
            target,
            [T::DTYPE, Op::Output::DTYPE, Op::OutputGrad::DTYPE, Op::InputGrad::DTYPE],
        )?;
        let input_values = input.read_values::<T>()?;
        let output_values = output.read_values::<Op::Output>()?;
        let grad_values = grad.read_values::<Op::OutputGrad>()?;
        let len = input.numel();
        let mut storage = target.storage().write()?;
        let allocation = storage.cpu_mut("unary backward")?;
        let destination = RawTensor::from_raw_parts_mut(
            allocation
                .as_mut_ptr()
                .cast::<Op::InputGrad>()
                .wrapping_add(target.start_offset()),
            Contiguous::new(len),
        );
        let a = RawTensor::from_raw_parts(input_values.as_ptr(), input.layout());
        let y = RawTensor::from_raw_parts(output_values.as_ptr(), output.layout());
        let g = RawTensor::from_raw_parts(grad_values.as_ptr(), grad.layout());
        // All read guards and the single target write guard span execution.
        // The destination is disjoint from all saved inputs and the cotangent.
        // SAFETY: validate() checked dtypes, equal dims, a contiguous target and no shared storage; each
        // read_values slice spans its view's strided offsets (the flat Add path requires contiguous views),
        // and `destination` covers the target's numel initialized values under the held write guard, so
        // every traversal read and write stays in bounds without aliasing.
        self.op.unswitch(
            #[inline(always)]
            |op| unsafe {
                match mode {
                    WriteMode::Overwrite => a.map3(
                        &y,
                        &g,
                        &destination,
                        &(#[inline(always)]
                        |x, y, g| op.backward(x, y, g)),
                    ),
                    WriteMode::Add => {
                        let p = destination.as_mut_ptr();
                        if input.layout().is_contiguous()
                            && output.layout().is_contiguous()
                            && grad.layout().is_contiguous()
                        {
                            destination.generate(
                                #[inline(always)]
                                |i| {
                                    p.add(i).read()
                                        + op.backward(
                                            a.as_ptr().add(i).read(),
                                            y.as_ptr().add(i).read(),
                                            g.as_ptr().add(i).read(),
                                        )
                                },
                            );
                        } else {
                            destination.generate(
                                #[inline(always)]
                                |i| {
                                    let [x, y_at, g_at] =
                                        clumsy_compute::element::offsets_unchecked(i, &input.layout(), |axis| {
                                            [
                                                input.layout().stride(axis),
                                                output.layout().stride(axis),
                                                grad.layout().stride(axis),
                                            ]
                                        });
                                    p.add(i).read()
                                        + op.backward(
                                            a.as_ptr().add(x).read(),
                                            y.as_ptr().add(y_at).read(),
                                            g.as_ptr().add(g_at).read(),
                                        )
                                },
                            );
                        }
                    }
                }
            },
        );
        Ok(())
    }
}

// A typed heterogeneous CPU reference adapter. The established homogeneous
// path above keeps map3/packet behavior; no native ABI or numerical kernel changes.
struct Mixed<T, Op> {
    op: Op,
    input: PhantomData<fn(T) -> T>,
}
impl<T, Op> fmt::Debug for Mixed<T, Op> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(core::any::type_name::<Op>())
    }
}
impl<T, Op> Rule for Mixed<T, Op>
where
    T: TensorElement,
    Op: UnaryBackward<T> + 'static,
    Op::Output: TensorElement,
    Op::InputGrad: TensorElement + core::ops::Add<Output = Op::InputGrad>,
    Op::OutputGrad: TensorElement,
{
    fn name(&self) -> &'static str {
        core::any::type_name::<Op>()
    }
    fn backward(
        &self,
        input: &Tensor,
        output: &Tensor,
        grad: &Tensor,
        target: &mut TensorMut,
        mode: WriteMode,
    ) -> Result<()> {
        <Op as UnaryBackward<T>>::validate_backward(&self.op).map_err(anyhow::Error::msg)?;
        validate(
            input,
            output,
            grad,
            target,
            [T::DTYPE, Op::Output::DTYPE, Op::OutputGrad::DTYPE, Op::InputGrad::DTYPE],
        )?;
        let x = input.read_values::<T>()?;
        let y = output.read_values::<Op::Output>()?;
        let g = grad.read_values::<Op::OutputGrad>()?;
        let mut storage = target.storage().write()?;
        let allocation = storage.cpu_mut("typed unary backward")?;
        let destination = RawTensor::from_raw_parts_mut(
            allocation
                .as_mut_ptr()
                .cast::<Op::InputGrad>()
                .wrapping_add(target.start_offset()),
            Contiguous::new(input.numel()),
        );
        // SAFETY: validate() checked dtypes, equal dims, a contiguous target and no shared storage;
        // `destination` covers the target's numel initialized values under the held write guard, and the
        // strided source reads index bounds-checked read_values slices.
        self.op.unswitch(
            #[inline(always)]
            |op| unsafe {
                destination.generate(
                    #[inline(always)]
                    |i| {
                        let [xa, ya, ga] = clumsy_compute::element::offsets_unchecked(i, &input.layout(), |axis| {
                            [
                                input.layout().stride(axis),
                                output.layout().stride(axis),
                                grad.layout().stride(axis),
                            ]
                        });
                        let value = op.backward(x[xa], y[ya], g[ga]);
                        match mode {
                            WriteMode::Overwrite => value,
                            WriteMode::Add => destination.as_ptr().add(i).read() + value,
                        }
                    },
                );
            },
        );
        Ok(())
    }
}
