//! Small production adapters using the same producer/sink as downstream VJPs.
//! Numerical unary bodies and binary/shape formulas are unchanged. Other
//! families implement the same protocol in their numerical operation owners.
use super::{
    TaylorSeries,
    unary,
};
use crate::operation::{
    Contribution,
    GradientSink,
    record::{
        SingleRule,
        record_single as record,
    },
};
use crate::selection::destination;
use crate::spec::GradientServices;
use crate::{
    DType,
    Result,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_compute::{
    Scalar,
    ops::{
        Binary,
        BinaryOp,
        Policy,
    },
};
mod pointwise;

#[derive(Debug)]
struct Unary<R>(R);
impl<R: unary::Rule + 'static> SingleRule<1> for Unary<R> {
    fn key(&self) -> &'static str {
        self.0.name()
    }
    fn names(&self) -> &'static [&'static str] {
        &["input"]
    }
    fn graph(&self) -> bool {
        self.0.graph()
    }
    fn supports_jvp(&self, _: bool) -> bool {
        self.0.graph()
    }
    fn supports_taylor(&self, _: bool) -> bool {
        self.0.taylor_supported()
    }
    fn taylor_hint(&self) -> Option<&'static str> {
        self.0.taylor_hint()
    }
    async fn taylor(&self, [input]: &[TaylorSeries; 1], output: &Tensor, order: usize) -> Result<TaylorSeries> {
        self.0.taylor(input, output, order).await
    }
    async fn tangent(
        &self,
        [input]: &[Tensor; 1],
        output: &Tensor,
        [tangent]: &[Option<&Tensor>; 1],
    ) -> Result<Option<Tensor>> {
        // Same-domain elementwise Jacobians are diagonal. Evaluate the shared
        // compute recipe with the actual forward output and incoming tangent.
        match tangent {
            Some(value) => Ok(Some(self.0.gradients(input, output, value).await?)),
            None => Ok(None),
        }
    }
    async fn backward(
        &self,
        [input]: &[Tensor; 1],
        output: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        // Dynamic admits only unary rules with a composed derivative;
        // there is no native destination kernel on that owner.
        let composed = super::recording();
        #[cfg(feature = "dynamic")]
        let composed = composed || matches!(input.device(), crate::DeviceRef::Dynamic(_));
        if composed {
            sink.contribute(0, Contribution::Value(self.0.gradients(input, output, grad).await?))
                .await
        } else {
            sink.write(0, async |target, mode| {
                self.0.backward(input, output, grad, target, mode)
            })
            .await
        }
    }
}
pub(crate) fn unary<R: unary::Rule + 'static>(
    output: Tensor,
    input: &Tensor,
    rule: R,
    gradient: &'static GradientServices,
) -> Result<Tensor> {
    record(output, [input.clone()], Unary(rule), gradient)
}

#[derive(Debug)]
pub(crate) enum Shape {
    Reshape,
    Permute(Vec<usize>),
    Broadcast,
    SumTo,
    Copy,
}
impl SingleRule<1> for Shape {
    fn key(&self) -> &'static str {
        match self {
            Self::Reshape => "clumsy.view.reshape",
            Self::Permute(_) => "clumsy.view.permute",
            Self::Broadcast => "clumsy.view.broadcast",
            Self::SumTo => "clumsy.reduce.sum_to",
            Self::Copy => "clumsy.view.copy",
        }
    }
    fn names(&self) -> &'static [&'static str] {
        &["input"]
    }
    fn graph(&self) -> bool {
        true
    }
    fn supports_jvp(&self, _: bool) -> bool {
        true
    }
    fn supports_taylor(&self, _: bool) -> bool {
        true
    }
    async fn taylor(&self, [input]: &[TaylorSeries; 1], output: &Tensor, order: usize) -> Result<TaylorSeries> {
        let mut result = TaylorSeries::constant(output.clone())?;
        for k in 1..=order {
            let value = input.coefficient(k).await?;
            let value = match self {
                Self::Reshape => value
                    .contiguous()
                    .await?
                    .reshape(&output.layout().dims().collect::<Vec<_>>())?,
                Self::Permute(axes) => value.permute(axes)?,
                Self::Broadcast => value.broadcast_as(&output.layout().dims().collect::<Vec<_>>())?,
                Self::SumTo => crate::reduce::sum_to_shape(&value, &output.layout().dims().collect::<Vec<_>>()).await?,
                Self::Copy => value,
            };
            result.push(value)?;
        }
        Ok(result)
    }
    async fn tangent(
        &self,
        _: &[Tensor; 1],
        output: &Tensor,
        [tangent]: &[Option<&Tensor>; 1],
    ) -> Result<Option<Tensor>> {
        let Some(value) = tangent else {
            return Ok(None);
        };
        Ok(Some(match self {
            Self::Reshape => value
                .contiguous()
                .await?
                .reshape(&output.layout().dims().collect::<Vec<_>>()),
            Self::Permute(axes) => value.permute(axes),
            Self::Broadcast => value.broadcast_as(&output.layout().dims().collect::<Vec<_>>()),
            Self::SumTo => crate::reduce::sum_to_shape(value, &output.layout().dims().collect::<Vec<_>>()).await,
            Self::Copy => Ok((*value).clone()),
        }?))
    }
    async fn backward(
        &self,
        [input]: &[Tensor; 1],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        let value = match self {
            Self::Reshape => grad
                .contiguous()
                .await?
                .reshape(&input.layout().dims().collect::<Vec<_>>())?,
            Self::Permute(axes) => {
                let mut inverse = vec![0; axes.len()];
                for (i, &axis) in axes.iter().enumerate() {
                    inverse[axis] = i;
                }
                grad.permute(&inverse)?
            }
            Self::Broadcast => {
                let dims = input.layout().dims().collect::<Vec<_>>();
                if grad.dtype() == crate::DType::BF16 {
                    crate::reduce::sum_to_shape(&grad.to_dtype(crate::DType::F32).await?, &dims)
                        .await?
                        .to_dtype(crate::DType::BF16)
                        .await?
                } else {
                    crate::reduce::sum_to_shape(grad, &dims).await?
                }
            }
            Self::SumTo => grad.broadcast_as(&input.layout().dims().collect::<Vec<_>>())?,
            Self::Copy => grad.clone(),
        };
        sink.contribute(0, Contribution::Value(value)).await
    }
}
pub(crate) fn shape(output: Tensor, input: &Tensor, kind: Shape) -> Result<Tensor> {
    record(
        output,
        [input.clone()],
        kind,
        input.backprop().expect("tracked shape input").gradient,
    )
}

#[derive(Debug)]
struct Transfer;
impl SingleRule<1> for Transfer {
    fn key(&self) -> &'static str {
        "clumsy.transfer.to_device"
    }
    fn names(&self) -> &'static [&'static str] {
        &["input"]
    }
    fn graph(&self) -> bool {
        true
    }
    fn supports_jvp(&self, _: bool) -> bool {
        true
    }
    fn supports_taylor(&self, _: bool) -> bool {
        true
    }
    async fn taylor(&self, [input]: &[TaylorSeries; 1], output: &Tensor, order: usize) -> Result<TaylorSeries> {
        let mut values = vec![output.clone()];
        for k in 1..=order {
            let value = input.coefficient(k).await?;
            let value = if value.layout().is_contiguous()
                && value.start_offset() == 0
                && value.storage().len() == value.numel()
            {
                value
            } else {
                value.copy().await?
            };
            values.push(value.to_device(&output.device().to_owned()).await?);
        }
        TaylorSeries::new(values)
    }
    async fn tangent(
        &self,
        _: &[Tensor; 1],
        output: &Tensor,
        [tangent]: &[Option<&Tensor>; 1],
    ) -> Result<Option<Tensor>> {
        let Some(value) = tangent else {
            return Ok(None);
        };
        let packed;
        let value =
            if value.layout().is_contiguous() && value.start_offset() == 0 && value.storage().len() == value.numel() {
                value
            } else {
                packed = value.copy().await?;
                &packed
            };
        Ok(Some(value.to_device(&output.device().to_owned()).await?))
    }
    async fn backward(
        &self,
        [input]: &[Tensor; 1],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        // Forward preserves the whole backing. Its adjoint is a LOGICAL value:
        // a seed/view can cover only part of an unrelated parent allocation.
        // Packing is a recorded copy in graph mode, not a detached derivative.
        let packed;
        let grad = if grad.layout().is_contiguous() && grad.start_offset() == 0 && grad.storage().len() == grad.numel()
        {
            grad
        } else {
            packed = grad.copy().await?;
            &packed
        };
        let value = grad.to_device(&input.device().to_owned()).await?;
        sink.contribute(0, Contribution::Value(value)).await
    }
}
pub(crate) fn transfer(output: Tensor, input: &Tensor) -> Result<Tensor> {
    record(
        output,
        [input.clone()],
        Transfer,
        input.backprop().expect("tracked transfer input").gradient,
    )
}

pub(crate) fn binary<T: TensorElement, R: TensorElement, Op: BinaryOp<T, R>>(
    lhs: &Tensor,
    rhs: &Tensor,
) -> Result<Option<Binary>>
where
    Op::Output: TensorElement,
{
    if !super::recording() || !(lhs.requires_grad() || rhs.requires_grad()) {
        return Ok(None);
    }
    if matches!(
        Op::OP,
        Some(
            Binary::Equal
                | Binary::NotEqual
                | Binary::Less
                | Binary::LessEqual
                | Binary::Greater
                | Binary::GreaterEqual
        )
    ) && Op::Output::DTYPE == crate::DType::U8
    {
        return Ok(None);
    }
    let operation = Op::OP.map_or("map_binary", |kind| kind.name());
    if T::DTYPE != R::DTYPE {
        if (T::DTYPE, R::DTYPE, Op::Output::DTYPE, Op::OP) == (DType::BF16, DType::F32, DType::BF16, Some(Binary::Add))
        {
            // Widening the lhs for the add does not constrain its gradient destination.
            lhs.storage().require_dense(operation)?;
            crate::execution::family::check_same_dtype(rhs, operation)?;
            return Ok(Some(Binary::Add));
        }
        return Err(TensorError::BackwardNotSupported { operation }.into());
    }
    if T::DTYPE == crate::DType::BF16
        && Op::Output::DTYPE == T::DTYPE
        && let Some(kind @ (Binary::Add | Binary::Sub | Binary::Mul | Binary::Div | Binary::Minimum | Binary::Maximum)) =
            Op::OP
    {
        crate::execution::family::bf16_gradient(&[lhs, rhs], operation)?;
        return Ok(Some(kind));
    }
    crate::execution::family::check_same_dtype(lhs, operation)?;
    crate::execution::family::check_same_dtype(rhs, operation)?;
    match Op::OP {
        Some(kind @ (Binary::Add | Binary::Sub | Binary::Mul | Binary::Div | Binary::Maximum | Binary::Minimum))
            if Op::Output::DTYPE == T::DTYPE =>
        {
            Ok(Some(kind))
        }
        _ => Err(TensorError::BackwardNotSupported {
            operation: core::any::type_name::<Op>(),
        }
        .into()),
    }
}
#[derive(Debug)]
struct Arithmetic(Binary);
impl SingleRule<2> for Arithmetic {
    fn key(&self) -> &'static str {
        self.0.name()
    }
    fn names(&self) -> &'static [&'static str] {
        &["lhs", "rhs"]
    }
    fn graph(&self) -> bool {
        true
    }
    fn supports_jvp(&self, _: bool) -> bool {
        self.graph()
    }
    fn supports_taylor(&self, _: bool) -> bool {
        matches!(
            self.0,
            Binary::Add | Binary::Sub | Binary::Mul | Binary::Div | Binary::Maximum | Binary::Minimum
        )
    }
    async fn taylor(&self, [lhs, rhs]: &[TaylorSeries; 2], output: &Tensor, order: usize) -> Result<TaylorSeries> {
        let mut result = TaylorSeries::constant(output.clone())?;
        for k in 1..=order {
            let value = match self.0 {
                Binary::Add => lhs.coefficient(k).await?.add(&rhs.coefficient(k).await?).await?,
                Binary::Sub => lhs.coefficient(k).await?.sub(&rhs.coefficient(k).await?).await?,
                Binary::Mul => lhs.mul_coefficient(rhs, k).await?,
                Binary::Div => {
                    let mut numerator = lhs.coefficient(k).await?;
                    for i in 1..=k {
                        numerator = numerator
                            .sub(&result.coefficients()[k - i].mul(&rhs.coefficient(i).await?).await?)
                            .await?;
                    }
                    numerator.div_custom(&rhs.coefficients()[0], Policy::Full).await?
                }
                Binary::Maximum | Binary::Minimum => {
                    let left = lhs.coefficient(k).await?;
                    let right = rhs.coefficient(k).await?;
                    self.tangent(
                        &[lhs.coefficients()[0].clone(), rhs.coefficients()[0].clone()],
                        output,
                        &[Some(&left), Some(&right)],
                    )
                    .await?
                    .expect("both piecewise directions supplied")
                }
                _ => anyhow::bail!("automatic Taylor arithmetic unsupported for {}", self.key()),
            };
            result.push(value.broadcast_as(&output.layout().dims().collect::<Vec<_>>())?)?;
        }
        Ok(result)
    }
    async fn tangent(
        &self,
        [lhs, rhs]: &[Tensor; 2],
        output: &Tensor,
        [left, right]: &[Option<&Tensor>; 2],
    ) -> Result<Option<Tensor>> {
        if matches!(self.0, Binary::Maximum | Binary::Minimum) {
            if left.is_none() && right.is_none() {
                return Ok(None);
            }
            let zero = scalar_like(output, 0.).await?;
            let selected = if self.0 == Binary::Maximum {
                lhs.gt(rhs).await?
            } else {
                lhs.lt(rhs).await?
            };
            let left = left.unwrap_or(&zero);
            let right = right.unwrap_or(&zero);
            let value = if matches!(output.dtype(), crate::DType::DECIMAL128 | crate::DType::DECIMAL512) {
                // Preserve the winner without cancellation against an unused direction.
                // Mask before averaging so non-tie values cannot overflow that arithmetic.
                let tied = lhs.eq(rhs).await?;
                let tie_left = tied.where_cond(left, &zero).await?;
                let tie_right = tied.where_cond(right, &zero).await?;
                let average = tie_left
                    .add(&tie_right)
                    .await?
                    .div_custom(&scalar_like(output, 2.).await?, Policy::Full)
                    .await?;
                tied.where_cond(&average, &selected.where_cond(left, right).await?)
                    .await?
            } else {
                let winner = selected.where_cond(&scalar_like(output, 1.).await?, &zero).await?;
                let factor = lhs
                    .eq(rhs)
                    .await?
                    .where_cond(&scalar_like(output, 0.5).await?, &winner)
                    .await?;
                right.add(&factor.mul(&left.sub(right).await?).await?).await?
            };
            return Ok(Some(value.broadcast_as(&output.layout().dims().collect::<Vec<_>>())?));
        }
        if self.0 == Binary::Div {
            // `(left - right * quotient) / rhs`: PyTorch's forward rule, and
            // the form of this rule's first-order Taylor coefficient. The
            // quotient is divided again here, so an approximate forward
            // division does not reach the derivative.
            let term = match right {
                Some(right) => Some(lhs.div_custom(rhs, Policy::Full).await?.mul(right).await?),
                None => None,
            };
            let numerator = match (left, term) {
                (Some(left), Some(term)) => left.sub(&term).await?,
                (Some(left), None) => (*left).clone(),
                (None, Some(term)) => negate(&term).await?,
                (None, None) => return Ok(None),
            };
            let value = numerator.div_custom(rhs, Policy::Full).await?;
            return Ok(Some(value.broadcast_as(&output.layout().dims().collect::<Vec<_>>())?));
        }
        let left = if let Some(v) = left {
            Some(match self.0 {
                Binary::Add | Binary::Sub => Ok((*v).clone()),
                Binary::Mul => v.mul(rhs).await,
                _ => unreachable!("admitted arithmetic JVP"),
            }?)
        } else {
            None
        };
        let right = if let Some(v) = right {
            Some(match self.0 {
                Binary::Add => Ok((*v).clone()),
                Binary::Sub => negate(v).await,
                Binary::Mul => v.mul(lhs).await,
                _ => unreachable!("admitted arithmetic JVP"),
            }?)
        } else {
            None
        };
        let value = match (left, right) {
            (Some(a), Some(b)) => Some(a.add(&b).await?),
            (a, None) => a,
            (None, b) => b,
        };
        value
            .map(|v| v.broadcast_as(&output.layout().dims().collect::<Vec<_>>()))
            .transpose()
    }
    async fn backward(
        &self,
        [lhs, rhs]: &[Tensor; 2],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        let needed = sink.needed::<2>()?;
        if self.0 == Binary::Mul && !super::recording() && pointwise::admitted(lhs, rhs, grad) {
            for (i, other) in [rhs, lhs].into_iter().enumerate() {
                if needed[i] {
                    sink.write(i, async |target, mode| {
                        pointwise::multiply(grad, other, target, mode).await
                    })
                    .await?;
                } else {
                    sink.contribute(i, Contribution::Unrequested).await?;
                }
            }
            return Ok(());
        }
        if matches!(self.0, Binary::Maximum | Binary::Minimum) {
            let (left, right, count) = extreme_parts(self.0, lhs, rhs).await?;
            let share = grad.div_custom(&count, Policy::Full).await?;
            let zero = scalar_like(grad, 0.).await?;
            let direct = destination::admitted(grad, &[lhs, rhs]);
            for (i, (input, mask)) in [(lhs, left), (rhs, right)].into_iter().enumerate() {
                if needed[i]
                    && direct
                    && input.gradient_spec().expect("requested extreme operand").dtype() == grad.dtype()
                {
                    sink.write(i, async |target, mode| {
                        destination::write(&mask, &share, &zero, target, mode).await
                    })
                    .await?;
                    continue;
                }
                let value = if needed[i] {
                    Contribution::Value(
                        crate::reduce::sum_to_shape(
                            &mask.where_cond(&share, &zero).await?,
                            &input.layout().dims().collect::<Vec<_>>(),
                        )
                        .await?,
                    )
                } else {
                    Contribution::Unrequested
                };
                sink.contribute(i, value).await?;
            }
            return Ok(());
        }
        if needed[0] {
            let value = match self.0 {
                Binary::Add | Binary::Sub => grad.clone(),
                Binary::Mul => grad.mul(rhs).await?,
                Binary::Div => grad.div_custom(rhs, Policy::Full).await?,
                _ => unreachable!("validated binary signature"),
            };
            sink.contribute(
                0,
                Contribution::Value(
                    crate::reduce::sum_to_shape(&value, &lhs.layout().dims().collect::<Vec<_>>()).await?,
                ),
            )
            .await?;
        } else {
            sink.contribute(0, Contribution::Unrequested).await?;
        }
        if needed[1] {
            if self.0 == Binary::Div && !super::recording() && pointwise::division_admitted(lhs, rhs, grad) {
                return sink
                    .write(1, async |target, mode| {
                        pointwise::divide_rhs(lhs, rhs, grad, target, mode).await
                    })
                    .await;
            }
            let value = match self.0 {
                Binary::Add => grad.clone(),
                Binary::Sub => negate(grad).await?,
                Binary::Mul => grad.mul(lhs).await?,
                Binary::Div => negate(&grad.mul(&divisor_partial(lhs, rhs).await?).await?).await?,
                _ => unreachable!("validated binary signature"),
            };
            sink.contribute(
                1,
                Contribution::Value(
                    crate::reduce::sum_to_shape(&value, &rhs.layout().dims().collect::<Vec<_>>()).await?,
                ),
            )
            .await?;
        } else {
            sink.contribute(1, Contribution::Unrequested).await?;
        }
        Ok(())
    }
}
async fn extreme_parts(kind: Binary, lhs: &Tensor, rhs: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    // Comparisons are fixed decisions. Frozen/unselected operands still share ties.
    // Unordered operands receive the full gradient; only ordered losers are masked.
    let zero = Tensor::from_slice_on(&[0u8], &[], &lhs.device().to_owned()).await?;
    let (less, greater) = (lhs.lt(rhs).await?, lhs.gt(rhs).await?);
    let (left, right) = if kind == Binary::Maximum {
        (less.eq(&zero).await?, greater.eq(&zero).await?)
    } else {
        (greater.eq(&zero).await?, less.eq(&zero).await?)
    };
    let count = lhs
        .eq(rhs)
        .await?
        .where_cond(&scalar_like(lhs, 2.).await?, &scalar_like(lhs, 1.).await?)
        .await?;
    Ok((left, right, count))
}
pub(crate) fn arithmetic(output: Tensor, lhs: &Tensor, rhs: &Tensor, kind: Binary) -> Result<Tensor> {
    if output.dtype() == crate::DType::BF16 {
        // A mixed add has the same BF16 cotangent boundary as a final F32-to-BF16 cast.
        let gradient = if rhs.dtype() == DType::F32 {
            crate::spec::services::<crate::BF16>()
        } else {
            crate::execution::family::bf16_gradient(&[lhs, rhs], kind.name())?
        };
        return record(output, [lhs.clone(), rhs.clone()], NarrowArithmetic(kind), gradient);
    }
    let gradient = crate::execution::family::float_gradient(output.dtype(), kind.name())?;
    record(output, [lhs.clone(), rhs.clone()], Arithmetic(kind), gradient)
}
#[derive(Debug)]
struct NarrowArithmetic(Binary);
impl SingleRule<2> for NarrowArithmetic {
    fn key(&self) -> &'static str {
        self.0.name()
    }
    fn names(&self) -> &'static [&'static str] {
        &["lhs", "rhs"]
    }
    async fn backward(
        &self,
        inputs: &[Tensor; 2],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        let needed = sink.needed::<2>()?;
        if self.0 == Binary::Mul && pointwise::admitted(&inputs[0], &inputs[1], grad) {
            for (i, other) in [&inputs[1], &inputs[0]].into_iter().enumerate() {
                if needed[i] {
                    sink.write(i, async |target, mode| {
                        pointwise::multiply(grad, other, target, mode).await
                    })
                    .await?;
                } else {
                    sink.contribute(i, Contribution::Unrequested).await?;
                }
            }
            return Ok(());
        }
        let extremes = if matches!(self.0, Binary::Maximum | Binary::Minimum) {
            let (left, right, count) = extreme_parts(
                self.0,
                &inputs[0].to_dtype(DType::F32).await?,
                &inputs[1].to_dtype(DType::F32).await?,
            )
            .await?;
            let share = grad
                .to_dtype(DType::F32)
                .await?
                .div_custom(&count, Policy::Full)
                .await?;
            let zero = scalar_like(&share, 0.).await?;
            Some(([left, right], share, zero))
        } else {
            None
        };
        for (i, input) in inputs.iter().enumerate() {
            if needed[i]
                && let Some((masks, share, zero)) = extremes.as_ref()
                && destination::admitted(share, &[&inputs[0], &inputs[1]])
                && input.gradient_spec().expect("requested narrow extreme operand").dtype() == share.dtype()
            {
                sink.write(i, async |target, mode| {
                    destination::write(&masks[i], share, zero, target, mode).await
                })
                .await?;
                continue;
            }
            if i == 1
                && needed[i]
                && self.0 == Binary::Div
                && pointwise::division_admitted(&inputs[0], &inputs[1], grad)
            {
                sink.write(i, async |target, mode| {
                    pointwise::divide_rhs(&inputs[0], &inputs[1], grad, target, mode).await
                })
                .await?;
                continue;
            }
            let value = if needed[i] {
                let value = match self.0 {
                    Binary::Add => grad.clone(),
                    Binary::Sub if i == 0 => grad.clone(),
                    Binary::Sub => grad.neg().await?,
                    Binary::Mul => grad.mul(&inputs[1 - i].to_dtype(grad.dtype()).await?).await?,
                    Binary::Div => {
                        let g = grad.to_dtype(DType::F32).await?;
                        let rhs = inputs[1].to_dtype(DType::F32).await?;
                        if i == 0 {
                            g.div_custom(&rhs, Policy::Full).await?
                        } else {
                            let lhs = inputs[0].to_dtype(DType::F32).await?;
                            negate(&g.mul(&divisor_partial(&lhs, &rhs).await?).await?).await?
                        }
                    }
                    Binary::Minimum | Binary::Maximum => {
                        let (masks, share, zero) = extremes.as_ref().expect("prepared extremes");
                        masks[i].where_cond(share, zero).await?
                    }
                    _ => unreachable!("BF16 arithmetic admission"),
                };
                // BF16 arithmetic rounds before sum_to_size. Reduce in F32;
                // an F32 seed is never narrowed to fit the saved BF16 operand.
                Contribution::Value(
                    crate::reduce::sum_to_shape(
                        &value.to_dtype(crate::DType::F32).await?,
                        &input.layout().dims().collect::<Vec<_>>(),
                    )
                    .await?
                    .to_dtype(input.gradient_spec().expect("requested BF16 input").dtype())
                    .await?,
                )
            } else {
                Contribution::Unrequested
            };
            sink.contribute(i, value).await?;
        }
        Ok(())
    }
}
async fn scalar_like(tensor: &Tensor, value: f64) -> Result<Tensor> {
    crate::execution::family::check_same_dtype(tensor, "binary backward scalar")?;
    crate::data::scalar_like(tensor, value).await
}
/// `(lhs / rhs) / rhs`: a quotient's derivative in its divisor, before the
/// minus sign, evaluated in the order of the scalar rule for reverse mode.
/// `clumsy_compute::ops::BinaryBackward` for `Div` explains that order.
async fn divisor_partial(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    lhs.div_custom(rhs, Policy::Full)
        .await?
        .div_custom(rhs, Policy::Full)
        .await
}
async fn negate(tensor: &Tensor) -> Result<Tensor> {
    tensor.mul(&scalar_like(tensor, -1.).await?).await
}
