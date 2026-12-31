//! Rebuild live row statistics with the compute-owned numerical expressions.
use crate::operation::shape;
use crate::operation::{
    Contribution,
    GradientSink,
    record::{
        SingleRule,
        record_single,
    },
};
use crate::{
    Result,
    Tensor,
};
use anyhow::Context;
use clumsy_compute::ops::{
    Policy,
    Rsqrt,
    backward::row::{
        self,
        AsyncRowVjpAlgebra,
    },
};

struct Algebra;
impl AsyncRowVjpAlgebra for Algebra {
    type Value = Tensor;
    type Error = crate::Error;
    async fn add(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        lhs.add(rhs).await
    }
    async fn sub(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        lhs.sub(rhs).await
    }
    async fn mul(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        lhs.mul(rhs).await
    }
    async fn div(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        lhs.div_custom(rhs, Policy::Full).await
    }
    async fn rsqrt(&self, value: &Tensor) -> Result<Tensor> {
        value.apply(Rsqrt(Policy::Full)).await
    }
}
fn row_shape(value: &Tensor) -> Vec<usize> {
    let mut dims = value.layout().dims().collect::<Vec<_>>();
    *dims.last_mut().expect("validated row rank") = 1;
    dims
}
async fn sum(value: &Tensor, dims: &[usize]) -> Result<Tensor> {
    // A scalar kernel reduction starts with +0 even for a single element.
    // The general Tensor reduction's equal-shape fast path is an identity.
    if value.layout().dims().eq(dims.iter().copied()) {
        crate::data::scalar_like(value, 0u8).await?.add(value).await
    } else {
        crate::reduce::sum_to_shape(value, dims).await
    }
}
pub(super) async fn softmax(output: &Tensor, grad: &Tensor) -> Result<Tensor> {
    let dot = sum(&output.mul(grad).await?, &row_shape(output)).await?;
    row::async_softmax(&Algebra, output, grad, &dot).await
}
pub(super) async fn softmax_taylor(
    input: &crate::autograd::TaylorSeries,
    output: &Tensor,
    order: usize,
) -> Result<crate::autograd::TaylorSeries> {
    use crate::autograd::{
        TaylorSeries,
        degree_scale,
    };
    let mut result = TaylorSeries::constant(output.clone())?;
    if order == 0 {
        return Ok(result);
    }
    let mut velocity = Vec::with_capacity(order);
    for k in 1..=order {
        velocity.push(degree_scale(&input.coefficient(k).await?, k, false).await?);
    }
    let velocity = TaylorSeries::new(velocity)?;
    let dims = row_shape(output);
    let mut centered: Option<TaylorSeries> = None;
    // y' = y * (x' - sum(y*x')) gives ordinary coefficients without
    // differentiating the maximum or recomputing unshifted exponentials.
    for k in 0..order {
        let mean = sum(&result.mul_coefficient(&velocity, k).await?, &dims).await?;
        let value = velocity.coefficients()[k].sub(&mean).await?;
        match &mut centered {
            Some(series) => series.push(value)?,
            None => centered = Some(TaylorSeries::constant(value)?),
        }
        let slope = result
            .mul_coefficient(centered.as_ref().expect("current centered coefficient"), k)
            .await?;
        result.push(degree_scale(&slope, k + 1, true).await?)?;
    }
    Ok(result)
}
struct NormStats {
    dims: Vec<usize>,
    count: Tensor,
    zero: Tensor,
    inverse_std: Tensor,
    centered: Tensor,
    xhat: Tensor,
    layer: bool,
}
async fn statistics_parts(value: &Tensor, dims: &[usize]) -> Result<(Tensor, Tensor)> {
    Ok((
        value.narrow(1, 0, 1)?.contiguous().await?.reshape(dims)?,
        value.narrow(1, 1, 1)?.contiguous().await?.reshape(dims)?,
    ))
}
async fn layer_statistics_tangent(
    centered: &Tensor,
    rstd: &Tensor,
    tangent: &Tensor,
    dims: &[usize],
) -> Result<(Tensor, Tensor)> {
    let factor =
        crate::data::scalar_like(tangent, 1. / tangent.layout().dim(tangent.layout().rank() - 1) as f64).await?;
    let dm = sum(tangent, dims).await?.mul(&factor).await?;
    // PyTorch's forward-AD rule centers the tangent and scales each product
    // before reduction. A rounded saved mean need not make sum(centered) zero.
    let negative_cube = rstd.mul(rstd).await?.mul(rstd).await?.neg().await?;
    let products = negative_cube.mul(&tangent.sub(&dm).await?).await?.mul(centered).await?;
    let dr = sum(&products, dims).await?.mul(&factor).await?;
    Ok((dm, dr))
}
/// Numerical values are the actual forward statistics. Reattach their analytic
/// dependence on the input when building a derivative graph.
/// Differentiate their mean/population-variance definitions, not the Welford
/// implementation's rounded intermediate values.
#[derive(Debug)]
struct LayerStatistics;
impl SingleRule<1> for LayerStatistics {
    fn key(&self) -> &'static str {
        "layer_norm statistics"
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
    async fn tangent(
        &self,
        [input]: &[Tensor; 1],
        output: &Tensor,
        [tangent]: &[Option<&Tensor>; 1],
    ) -> Result<Option<Tensor>> {
        let Some(tangent) = tangent else {
            return Ok(None);
        };
        let dims = row_shape(input);
        let (mean, rstd) = statistics_parts(output, &dims).await?;
        let (dm, dr) = layer_statistics_tangent(&input.sub(&mean).await?, &rstd, tangent, &dims).await?;
        let shape = [output.layout().dim(0), 1];
        Ok(Some(
            shape::cat(&[&dm.reshape(&shape)?, &dr.reshape(&shape)?], 1).await?,
        ))
    }
    async fn backward(
        &self,
        [input]: &[Tensor; 1],
        output: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        let dims = row_shape(input);
        let (mean, rstd) = statistics_parts(output, &dims).await?;
        let (gm, gr) = statistics_parts(grad, &dims).await?;
        let count = crate::data::scalar_like(input, input.layout().dim(input.layout().rank() - 1) as f64).await?;
        let scale = gr
            .mul(&rstd)
            .await?
            .mul(&rstd)
            .await?
            .mul(&rstd)
            .await?
            .div_custom(&count, Policy::Full)
            .await?;
        let value = gm
            .div_custom(&count, Policy::Full)
            .await?
            .sub(&input.sub(&mean).await?.mul(&scale).await?)
            .await?;
        sink.contribute(0, Contribution::Value(value)).await
    }
}
impl NormStats {
    async fn project(&self, direction: &Tensor) -> Result<Tensor> {
        let total = if self.layer {
            sum(direction, &self.dims).await?
        } else {
            self.zero.clone()
        };
        let average = total.div_custom(&self.count, Policy::Full).await?;
        let projection = sum(&direction.mul(&self.xhat).await?, &self.dims)
            .await?
            .div_custom(&self.count, Policy::Full)
            .await?;
        row::async_norm_input(
            &Algebra,
            direction,
            &average,
            &self.xhat,
            &projection,
            &self.inverse_std,
        )
        .await
    }
}
async fn normalise_stats(input: &Tensor, saved: Option<&Tensor>, eps: f64, layer: bool) -> Result<NormStats> {
    let dims = row_shape(input);
    let count = crate::data::scalar_like(input, input.layout().dim(input.layout().rank() - 1) as f64).await?;
    let zero = crate::data::scalar_like(input, 0.).await?;
    let (mean, inverse_std) = if layer && input.numel() != 0 {
        let value = saved
            .context("LayerNorm forward statistics are missing")?
            .permute(&[1, 0])?
            .contiguous()
            .await?;
        let value = if crate::autograd::recording() && input.requires_grad() {
            record_single(
                value,
                [input.clone()],
                LayerStatistics,
                super::family::float_gradient(input.dtype(), "layer_norm statistics")?,
            )?
        } else {
            value
        };
        statistics_parts(&value, &dims).await?
    } else {
        let mean = if layer {
            sum(input, &dims).await?.div_custom(&count, Policy::Full).await?
        } else {
            zero.clone()
        };
        let centered = input.sub(&mean).await?;
        let squares = sum(&centered.mul(&centered).await?, &dims).await?;
        let inverse_std =
            row::async_inverse_std(&Algebra, &squares, &count, &crate::data::scalar_like(input, eps).await?).await?;
        (mean, inverse_std)
    };
    let centered = input.sub(&mean).await?;
    let xhat = centered.mul(&inverse_std).await?;
    Ok(NormStats {
        dims,
        count,
        zero,
        inverse_std,
        centered,
        xhat,
        layer,
    })
}
pub(super) async fn normalise(
    input: &Tensor,
    weight: &Tensor,
    grad: &Tensor,
    statistics: Option<&Tensor>,
    eps: f64,
    layer: bool,
    input_needed: bool,
    weight_needed: bool,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    if !input_needed && !weight_needed {
        return Ok((None, None));
    }
    let stats = normalise_stats(input, statistics, eps, layer).await?;
    let dx = if input_needed {
        let weighted = grad.mul(weight).await?;
        Some(stats.project(&weighted).await?)
    } else {
        None
    };
    let dw = if weight_needed {
        Some(
            sum(
                &grad.mul(&stats.xhat).await?,
                &weight.layout().dims().collect::<Vec<_>>(),
            )
            .await?,
        )
    } else {
        None
    };
    Ok((dx, dw))
}
pub(super) async fn normalise_tangent<const N: usize>(
    input: &Tensor,
    weight: &Tensor,
    tangents: &[Option<&Tensor>; N],
    statistics: Option<&Tensor>,
    eps: f64,
) -> Result<Option<Tensor>> {
    let mut value = None;
    if tangents[0].is_some() || tangents[1].is_some() {
        let stats = normalise_stats(input, statistics, eps, N == 3).await?;
        // Layer forward AD uses PyTorch's explicit statistic tangents rather
        // than the reverse-mode projection; affine weighting follows it.
        if let Some(direction) = tangents[0] {
            let tangent = if N == 3 {
                let (dm, dr) =
                    layer_statistics_tangent(&stats.centered, &stats.inverse_std, direction, &stats.dims).await?;
                direction
                    .sub(&dm)
                    .await?
                    .mul(&stats.inverse_std)
                    .await?
                    .add(&stats.centered.mul(&dr).await?)
                    .await?
            } else {
                stats.project(direction).await?
            };
            value = Some(tangent.mul(weight).await?);
        }
        if let Some(direction) = tangents[1] {
            let term = stats.xhat.mul(direction).await?;
            value = Some(if let Some(value) = value {
                value.add(&term).await?
            } else {
                term
            });
        }
    }
    if N == 3
        && let Some(direction) = tangents[2]
    {
        let term = direction.broadcast_as(&input.layout().dims().collect::<crate::ShapeVec>())?;
        value = Some(if let Some(value) = value {
            value.add(&term).await?
        } else {
            term
        });
    }
    Ok(value)
}
