//! Operation-owned row VJPs over the existing dense reference adjoints.
//! Statistics are two scalars per row, not a full normalized copy.
use super::*;
use crate::operation::creation;
use crate::operation::{
    Contribution,
    GradientSink,
    kernel::{
        Input,
        Kernel,
    },
    record::{
        SingleRule,
        record_single,
    },
};
use anyhow::Context;
use clumsy_kernels::reduce::backward::{
    NormGradArgs,
    NormStatsArgs,
    RowBackwardKernel,
    SoftmaxGradArgs,
};
mod bf16;
mod graph;
#[cfg(feature = "dynamic")]
pub(super) use bf16::admit_rms_bf16;
pub(super) use bf16::{
    bf16_softmax_rows,
    rms_bf16,
};

#[derive(Debug)]
struct Extreme;
impl SingleRule<1> for Extreme {
    fn key(&self) -> &'static str {
        "extreme reduction"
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
        let Some(value) = tangent else {
            return Ok(None);
        };
        let (selected, _, count) = extreme_parts(input, output).await?;
        let sum = crate::reduce::sum_to_shape(
            &selected
                .where_cond(value, &crate::data::scalar_like(value, 0.).await?)
                .await?,
            &output.layout().dims().collect::<Vec<_>>(),
        )
        .await?;
        Ok(Some(sum.div_custom(&count, clumsy_compute::ops::Policy::Full).await?))
    }
    async fn backward(
        &self,
        [input]: &[Tensor; 1],
        output: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        if !crate::autograd::recording()
            && let Some(value) = extreme_rows(input, output, grad).await?
        {
            return sink.contribute(0, Contribution::Value(value)).await;
        }
        let (_, mask, count) = extreme_parts(input, output).await?;
        let value = grad
            .div_custom(&count, clumsy_compute::ops::Policy::Full)
            .await?
            .mul(&mask)
            .await?;
        sink.contribute(0, Contribution::Value(value)).await
    }
}
async fn extreme_rows(input: &Tensor, saved: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
    use clumsy_kernels::reduce::backward::extrema::{
        Args,
        clumsy_extreme_mask_rows_f32,
    };
    if matches!(input.device(), crate::DeviceRef::Cpu)
        || input.dtype() != DType::F32
        || saved.dtype() != DType::F32
        || input.layout().rank() != 2
        || input.numel() == 0
    {
        return Ok(None);
    }
    let rows = input.layout().dim(0);
    let cols = input.layout().dim(1);
    if !saved.layout().dims().eq([rows, 1]) {
        return Ok(None);
    }
    let owner = input.device().to_owned();
    let kernel = Kernel::new(&owner, &clumsy_kernels::REDUCE, &clumsy_extreme_mask_rows_f32::TYPED);
    // SAFETY: the original strides select initialized F32 inputs and one saved
    // value per row. Each logical input initializes one fresh dense mask element.
    let result = unsafe {
        kernel
            .allocate(
                &[input, saved],
                [crate::ValueSpec::dense::<f32>(&[rows, cols], owner.clone())?],
                &[],
                &(),
                |inputs, outputs, _| {
                    Ok(Args {
                        source: Global::new(inputs[0].dense::<f32>()?),
                        values: Global::new(inputs[1].dense::<f32>()?),
                        output: Global::new_mut(outputs[0].dense::<f32>()?),
                        rows: rows as u64,
                        cols: cols as u64,
                        source_row_stride: input.layout().stride(0) as u64,
                        source_col_stride: input.layout().stride(1) as u64,
                        value_row_stride: saved.layout().stride(0) as u64,
                    })
                },
            )
            .await
    };
    let mask = match result {
        Ok([mask]) => mask,
        #[cfg(feature = "dynamic")]
        Err(error) if matches!(input.device(), crate::DeviceRef::Dynamic(_)) && kernel.unavailable(&error) => {
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let count = crate::reduce::sum_to_shape(&mask, &[rows, 1]).await?;
    // Release the mask before the sink copies the result.
    Ok(Some(
        grad.div_custom(&count, clumsy_compute::ops::Policy::Full)
            .await?
            .mul(&mask)
            .await?,
    ))
}

async fn extreme_parts(input: &Tensor, output: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let selected = input.eq(output).await?;
    let shape: Vec<_> = output.layout().dims().collect();
    let mask = selected.to_dtype(input.dtype()).await?;
    let count = crate::reduce::sum_to_shape(&mask, &shape).await?;
    // Empty reductions are an extension with zero derivatives; nonempty NaN
    // buckets retain the reference's zero count and nonfinite arithmetic.
    let count = if input.numel() == 0 {
        creation::ones_like(&count).await?
    } else {
        count
    };
    Ok((selected, mask, count))
}
pub(super) fn record_extreme(output: Tensor, input: &Tensor) -> Result<Tensor> {
    let gradient = family::float_gradient(output.dtype(), "extreme reduction")?;
    record_single(output, [input.clone()], Extreme, gradient)
}

#[derive(Debug)]
struct Softmax;
impl SingleRule<1> for Softmax {
    fn key(&self) -> &'static str {
        "softmax"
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
    async fn taylor(
        &self,
        [input]: &[crate::autograd::TaylorSeries; 1],
        output: &Tensor,
        order: usize,
    ) -> Result<crate::autograd::TaylorSeries> {
        graph::softmax_taylor(input, output, order).await
    }
    async fn tangent(
        &self,
        _: &[Tensor; 1],
        output: &Tensor,
        [tangent]: &[Option<&Tensor>; 1],
    ) -> Result<Option<Tensor>> {
        match tangent {
            Some(tangent) => Ok(Some(softmax_vjp(output, tangent).await?)),
            None => Ok(None),
        }
    }
    async fn backward(
        &self,
        _: &[Tensor; 1],
        output: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        sink.contribute(0, Contribution::Value(softmax_vjp(output, grad).await?))
            .await
    }
}
pub(super) fn record_softmax(output: Tensor, input: &Tensor) -> Result<Tensor> {
    let gradient = family::float_gradient(output.dtype(), "softmax")?;
    record_single(output, [input.clone()], Softmax, gradient)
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
    if crate::autograd::recording() {
        return graph::normalise(input, weight, grad, statistics, eps, layer, input_needed, weight_needed).await;
    }
    match input.dtype() {
        DType::F32 => {
            normalise_backward::<f32>(input, weight, grad, statistics, eps, layer, input_needed, weight_needed).await
        }
        DType::F64 => {
            normalise_backward::<f64>(input, weight, grad, statistics, eps, layer, input_needed, weight_needed).await
        }
        _ => unreachable!(),
    }
}
pub(super) async fn normalise_tangent<const N: usize>(
    input: &Tensor,
    weight: &Tensor,
    tangents: &[Option<&Tensor>; N],
    statistics: Option<&Tensor>,
    eps: f64,
) -> Result<Option<Tensor>> {
    graph::normalise_tangent(input, weight, tangents, statistics, eps).await
}

/// # Safety
/// Bind initialized dense operands of the entry's declared extents and a
/// disjoint output which the entry fully initializes with `shape` values.
async unsafe fn row_output<T: TensorElement, A>(
    inputs: &[&Tensor],
    shape: &[usize],
    entry: TypedKernel<A>,
    bind: impl FnOnce(&[Input<'_>], *mut T) -> Result<A>,
) -> Result<Tensor> {
    let owner = inputs[0].device().to_owned();
    let output = crate::ValueSpec::dense::<T>(shape, owner.clone())?;
    let kernel = Kernel::new(&owner, &clumsy_kernels::REDUCE, &entry);
    // SAFETY: the caller supplies the packet and full-write guarantees above.
    let [result] = unsafe {
        kernel
            .allocate(inputs, [output], &[], &(), |i, o, _| bind(i, o[0].dense::<T>()?))
            .await?
    };
    Ok(result)
}

// A filtered shader bundle can still run the original composed VJP. Never
// retry a submission error or silently replace a missing native image.
#[cfg(feature = "dynamic")]
fn declined<A>(source: &Tensor, entry: TypedKernel<A>, error: &anyhow::Error) -> bool {
    let owner = source.device().to_owned();
    matches!(owner, crate::Device::Dynamic(_))
        && Kernel::new(&owner, &clumsy_kernels::REDUCE, &entry).unavailable(error)
}

pub(crate) async fn softmax_vjp(output: &Tensor, grad: &Tensor) -> Result<Tensor> {
    let composed = crate::autograd::recording() || matches!(output.dtype(), DType::DECIMAL128 | DType::DECIMAL512);
    if composed {
        return graph::softmax(output, grad).await;
    }
    match output.dtype() {
        DType::F32 => softmax_backward::<f32>(output, grad).await,
        DType::F64 => softmax_backward::<f64>(output, grad).await,
        _ => unreachable!(),
    }
}
async fn softmax_backward<T: TensorElement + RowBackwardKernel>(output: &Tensor, grad: &Tensor) -> Result<Tensor> {
    let grad = grad.contiguous().await?;
    let (rows, cols) = rows_and_cols(output);
    // SAFETY: packed probabilities and seed cover all rows*cols, as does dx.
    let result = unsafe {
        row_output::<T, _>(&[output, &grad], &output.shape(), T::SOFTMAX_BACKWARD, |i, out| {
            Ok(SoftmaxGradArgs {
                values: Global::new(i[0].dense::<T>()?),
                grad: Global::new(i[1].dense::<T>()?),
                output: Global::new_mut(out),
                rows: rows as u64,
                cols: cols as u64,
            })
        })
        .await
    };
    #[cfg(feature = "dynamic")]
    if let Err(error) = &result
        && declined(output, T::SOFTMAX_BACKWARD, error)
    {
        return graph::softmax(output, &grad).await;
    }
    result
}
async fn rms_statistics<T: TensorElement, S: TensorElement>(
    input: &Tensor,
    eps: T,
    entry: TypedKernel<NormStatsArgs<T, S>>,
) -> Result<Tensor> {
    let (rows, cols) = rows_and_cols(input);
    // SAFETY: each packed row writes exactly one (mean, inverse) pair.
    unsafe {
        row_output::<T, _>(&[input], &[rows, 2], entry, |i, out| {
            Ok(NormStatsArgs {
                source: Global::new(i[0].dense::<S>()?),
                output: Global::new_mut(out),
                rows: rows as u64,
                cols: cols as u64,
                eps,
            })
        })
        .await
    }
}
async fn normalise_backward<T: NormElement + RowBackwardKernel>(
    input: &Tensor,
    weight: &Tensor,
    grad: &Tensor,
    saved: Option<&Tensor>,
    eps: f64,
    layer: bool,
    input_needed: bool,
    weight_needed: bool,
) -> Result<(Option<Tensor>, Option<Tensor>)>
where
    f64: CastImpl<T>,
{
    if !input_needed && !weight_needed {
        return Ok((None, None));
    }
    if input.numel() == 0 {
        return Ok((
            if input_needed {
                Some(creation::full_like(input, 0.).await?)
            } else {
                None
            },
            if weight_needed {
                Some(creation::full_like(weight, 0.).await?)
            } else {
                None
            },
        ));
    }
    let input = input.contiguous().await?;
    let weight = weight.contiguous().await?;
    let grad = grad.contiguous().await?;
    let (rows, cols) = rows_and_cols(&input);
    let stats = if layer {
        saved
            .context("LayerNorm forward statistics are missing")?
            .permute(&[1, 0])?
            .contiguous()
            .await?
    } else {
        match rms_statistics::<T, T>(&input, eps.conv(), T::RMS_STATS).await {
            #[cfg(feature = "dynamic")]
            Err(error) if declined(&input, T::RMS_STATS, &error) => {
                return graph::normalise(&input, &weight, &grad, saved, eps, layer, input_needed, weight_needed).await;
            }
            result => result?,
        }
    };
    let launch = async |entry: TypedKernel<NormGradArgs<T>>, shape: &[usize]| {
        // SAFETY: dense x and seed, cols weights and two statistics per row.
        // The input entry writes rows*cols values, the weight entry writes cols.
        let result = unsafe {
            row_output::<T, _>(&[&input, &weight, &grad, &stats], shape, entry, |i, out| {
                Ok(NormGradArgs {
                    source: Global::new(i[0].dense::<T>()?),
                    weight: Global::new(i[1].dense::<T>()?),
                    grad: Global::new(i[2].dense::<T>()?),
                    stats: Global::new(i[3].dense::<T>()?),
                    output: Global::new_mut(out),
                    rows: rows as u64,
                    cols: cols as u64,
                })
            })
            .await
        };
        match result {
            #[cfg(feature = "dynamic")]
            Err(error) if declined(&input, entry, &error) => Ok(None),
            result => result.map(Some),
        }
    };
    let dx = if input_needed {
        launch(if layer { T::LAYER_INPUT } else { T::RMS_INPUT }, &input.shape()).await?
    } else {
        None
    };
    let dw = if weight_needed {
        launch(T::NORM_WEIGHT, &[cols]).await?
    } else {
        None
    };
    #[cfg(feature = "dynamic")]
    if (input_needed && dx.is_none()) || (weight_needed && dw.is_none()) {
        let (x, w) = graph::normalise(
            &input,
            &weight,
            &grad,
            saved,
            eps,
            layer,
            input_needed && dx.is_none(),
            weight_needed && dw.is_none(),
        )
        .await?;
        return Ok((dx.or(x), dw.or(w)));
    }
    Ok((dx, dw))
}
