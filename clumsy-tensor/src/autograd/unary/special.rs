//! Compose normalized local special-function coefficients with the input series.
//! Outer coefficient leaves retain their primal histories for later gradients.
use super::{
    DType,
    Result,
    TaylorCapability,
    TaylorSeries,
    Tensor,
    degree_scale,
};
use crate::operation::special;
use clumsy_compute::ops::{
    Gamma,
    LogGammaCoefficient,
    Polygamma,
    ZetaCoefficient,
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;

// Descending attachment retains only the next coefficient, never this output.
// The original input remains the sole differentiation input; the saved sibling
// already carries that same history for graph-producing later derivatives.
#[derive(Debug)]
struct AdjacentCoefficient {
    order: u32,
    zeta: Option<bool>,
    next: Tensor,
}
impl AdjacentCoefficient {
    async fn gradient(&self, grad: &Tensor) -> Result<Tensor> {
        degree_scale(&grad.mul(&self.next).await?, self.order as usize + 1, false).await
    }
}
impl crate::operation::record::SingleRule<1> for AdjacentCoefficient {
    fn key(&self) -> &'static str {
        if self.zeta.is_some() {
            core::any::type_name::<ZetaCoefficient>()
        } else {
            core::any::type_name::<LogGammaCoefficient>()
        }
    }
    fn names(&self) -> &'static [&'static str] {
        &["input"]
    }
    fn saved_values<'a>(&'a self, visit: &mut dyn FnMut(&'a Tensor)) {
        visit(&self.next);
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
        if let Some(deflated) = self.zeta {
            ZetaCoefficient {
                order: self.order,
                deflated,
            }
            .propagate(input, output, order)
            .await
        } else {
            LogGammaCoefficient(self.order).propagate(input, output, order).await
        }
    }
    async fn tangent(&self, _: &[Tensor; 1], _: &Tensor, [tangent]: &[Option<&Tensor>; 1]) -> Result<Option<Tensor>> {
        match tangent {
            Some(value) => Ok(Some(self.gradient(value).await?)),
            None => Ok(None),
        }
    }
    async fn backward(
        &self,
        _: &[Tensor; 1],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut crate::operation::GradientSink<'_>,
    ) -> Result<()> {
        sink.contribute(0, crate::operation::Contribution::Value(self.gradient(grad).await?))
            .await
    }
}
pub(crate) fn record_adjacent(
    input: &Tensor,
    output: Tensor,
    next: Tensor,
    order: u32,
    zeta: Option<bool>,
    gradient: &'static crate::spec::GradientServices,
) -> Result<Tensor> {
    anyhow::ensure!(order < 128, "adjacent coefficient derivative order exceeds 128");
    crate::operation::record::record_single(
        output,
        [input.clone()],
        AdjacentCoefficient { order, zeta, next },
        gradient,
    )
}

fn admit(base: u32, order: usize, dtype: DType) -> Result<()> {
    let order = u32::try_from(order)?;
    let maximum = if matches!(dtype, DType::F32 | DType::F64) {
        clumsy_compute::math::MAX_FLOAT_GAMMA_ORDER
    } else {
        128
    };
    anyhow::ensure!(
        base.checked_add(order).is_some_and(|n| n <= maximum),
        "special-function Taylor derivative order exceeds {maximum}"
    );
    Ok(())
}
async fn binomial(mut value: Tensor, base: u32, order: usize) -> Result<Tensor> {
    for k in 1..=order {
        value = degree_scale(&degree_scale(&value, base as usize + k, false).await?, k, true).await?;
    }
    Ok(value)
}
async fn compose(
    x: &TaylorSeries,
    output: &Tensor,
    order: usize,
    outer: impl AsyncFn(usize) -> Result<Tensor>,
) -> Result<TaylorSeries> {
    let mut rows: Vec<Option<Tensor>> = (0..order).map(|_| None).collect();
    let mut h = Vec::with_capacity(order);
    for k in 1..=order {
        h.push(x.coefficient(k).await?);
    }
    let mut power = h.clone();
    for j in 1..=order {
        let coefficient = outer(j).await?;
        for k in j..=order {
            let term = coefficient.mul(&power[k - j]).await?;
            rows[k - 1] = Some(if let Some(sum) = rows[k - 1].take() {
                sum.add(&term).await?
            } else {
                term
            });
        }
        if j < order {
            let mut next = Vec::with_capacity(order - j);
            for k in j + 1..=order {
                let mut sum: Option<Tensor> = None;
                for i in 1..=k - j {
                    let term = h[i - 1].mul(&power[k - i - j]).await?;
                    sum = Some(if let Some(sum) = sum {
                        sum.add(&term).await?
                    } else {
                        term
                    });
                }
                next.push(sum.expect("positive power coefficient"));
            }
            power = next;
        }
    }
    let mut result = TaylorSeries::constant(output.clone())?;
    for row in rows {
        result.push(row.expect("positive Taylor degree"))?;
    }
    Ok(result)
}
impl TaylorCapability for LogGammaCoefficient {
    fn supported(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512)
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            admit(self.0, order, output.dtype())?;
            let coefficients =
                special::log_gamma_coefficients(&x.coefficients()[0], self.0 + 1, self.0 + order as u32).await?;
            compose(x, output, order, async |j| {
                binomial(coefficients[j - 1].clone(), self.0, j).await
            })
            .await
        }
        .boxed_local()
    }
}
impl TaylorCapability for Polygamma {
    fn supported(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512)
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            let base = self
                .0
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("polygamma derivative order overflow"))?;
            admit(base, order, output.dtype())?;
            let coefficients =
                special::log_gamma_coefficients(&x.coefficients()[0], base + 1, base + order as u32).await?;
            compose(x, output, order, async |j| {
                let mut coefficient = coefficients[j - 1].clone();
                for k in j + 1..=base as usize + j {
                    coefficient = degree_scale(&coefficient, k, false).await?;
                }
                Ok(coefficient)
            })
            .await
        }
        .boxed_local()
    }
}
impl TaylorCapability for ZetaCoefficient {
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
            admit(self.order, order, output.dtype())?;
            let coefficients = special::zeta_coefficients(
                &x.coefficients()[0],
                self.order + 1,
                self.order + order as u32,
                self.deflated,
            )
            .await?;
            compose(x, output, order, async |j| {
                binomial(coefficients[j - 1].clone(), self.order, j).await
            })
            .await
        }
        .boxed_local()
    }
}
impl TaylorCapability for Gamma {
    fn supported(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512)
    }
    fn propagate<'a>(
        &'a self,
        x: &'a TaylorSeries,
        output: &'a Tensor,
        order: usize,
    ) -> LocalBoxFuture<'a, Result<TaylorSeries>> {
        async move {
            admit(0, order, output.dtype())?;
            let logarithm = x.coefficients()[0].log_gamma().await?;
            let series = LogGammaCoefficient(0).propagate(x, &logarithm, order).await?;
            clumsy_compute::ops::Exp.propagate(&series, output, order).await
        }
        .boxed_local()
    }
}
