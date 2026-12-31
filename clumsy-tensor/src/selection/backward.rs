use super::destination;
use crate::operation::{
    Contribution,
    GradientSink,
    record::{
        SingleRule,
        record_single,
    },
};
use crate::{
    DType,
    Result,
    Tensor,
    autograd::TaylorSeries,
};

#[derive(Debug)]
struct Where {
    mask: Tensor,
    bf16: bool,
}
impl SingleRule<2> for Where {
    fn key(&self) -> &'static str {
        "where_cond"
    }
    fn names(&self) -> &'static [&'static str] {
        &["on_true", "on_false"]
    }
    fn saved_values<'a>(&'a self, visit: &mut dyn FnMut(&'a Tensor)) {
        visit(&self.mask);
    }
    fn graph(&self) -> bool {
        !self.bf16
    }
    fn supports_jvp(&self, _: bool) -> bool {
        !self.bf16
    }
    fn supports_taylor(&self, _: bool) -> bool {
        !self.bf16
    }
    async fn taylor(
        &self,
        [on_true, on_false]: &[TaylorSeries; 2],
        output: &Tensor,
        order: usize,
    ) -> Result<TaylorSeries> {
        let mut result = TaylorSeries::constant(output.clone())?;
        for k in 1..=order {
            let value = self
                .mask
                .where_cond(&on_true.coefficient(k).await?, &on_false.coefficient(k).await?)
                .await?;
            result.push(value.broadcast_as(&output.layout().dims().collect::<crate::ShapeVec>())?)?;
        }
        Ok(result)
    }
    async fn tangent(
        &self,
        _: &[Tensor; 2],
        output: &Tensor,
        [on_true, on_false]: &[Option<&Tensor>; 2],
    ) -> Result<Option<Tensor>> {
        if on_true.is_none() && on_false.is_none() {
            return Ok(None);
        }
        let zero = crate::data::scalar_like(output, 0u8).await?;
        let value = self
            .mask
            .where_cond(on_true.unwrap_or(&zero), on_false.unwrap_or(&zero))
            .await?;
        Ok(Some(
            value.broadcast_as(&output.layout().dims().collect::<crate::ShapeVec>())?,
        ))
    }
    async fn backward(
        &self,
        [on_true, on_false]: &[Tensor; 2],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        let needed = sink.needed::<2>()?;
        let grad = if self.bf16 {
            grad.to_dtype(DType::F32).await?
        } else {
            grad.clone()
        };
        let zero = crate::data::scalar_like(&grad, 0u8).await?;
        let direct =
            destination::admitted(&grad, &[on_true, on_false]) && self.mask.device().same_device(&grad.device());
        for (i, input) in [on_true, on_false].into_iter().enumerate() {
            if needed[i] && direct && input.gradient_spec().expect("requested branch").dtype() == grad.dtype() {
                let (selected_true, selected_false) = if i == 0 { (&grad, &zero) } else { (&zero, &grad) };
                sink.write(i, async |target, mode| {
                    destination::write(&self.mask, selected_true, selected_false, target, mode).await
                })
                .await?;
                continue;
            }
            let value = if needed[i] {
                let value = if i == 0 {
                    self.mask.where_cond(&grad, &zero).await?
                } else {
                    self.mask.where_cond(&zero, &grad).await?
                };
                let value = crate::reduce::sum_to_shape(&value, &input.layout().dims().collect::<Vec<_>>()).await?;
                Contribution::Value(if self.bf16 {
                    value
                        .to_dtype(input.gradient_spec().expect("requested branch").dtype())
                        .await?
                } else {
                    value
                })
            } else {
                Contribution::Unrequested
            };
            sink.contribute(i, value).await?;
        }
        Ok(())
    }
}
pub(super) fn record(
    output: Tensor,
    mask: &Tensor,
    on_true: &Tensor,
    on_false: &Tensor,
    gradient: &'static crate::spec::GradientServices,
) -> Result<Tensor> {
    record_single(
        output,
        [on_true.clone(), on_false.clone()],
        Where {
            mask: mask.detach(),
            bf16: on_true.dtype() == DType::BF16,
        },
        gradient,
    )
}
