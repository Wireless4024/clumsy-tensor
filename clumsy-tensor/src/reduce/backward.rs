//! Operation-owned row VJPs over the existing dense reference adjoints.
//! Statistics are two scalars per row, not a full normalized copy.
use super::*;
use crate::operation::creation;
use crate::operation::{
    Contribution,
    GradientSink,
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
    #[cfg(any(feature = "cuda", feature = "hip"))]
    {
        use clumsy_kernels::reduce::backward::extrema::{
            Args,
            clumsy_extreme_mask_rows_f32,
        };
        if input.dtype() != DType::F32
            || saved.dtype() != DType::F32
            || input.layout().rank() != 2
            || input.numel() == 0
        {
            return Ok(None);
        }
        match input.device() {
            #[cfg(feature = "cuda")]
            crate::DeviceRef::Cuda(_) => {}
            #[cfg(feature = "hip")]
            crate::DeviceRef::Hip(_) => {}
            _ => return Ok(None),
        }
        let rows = input.layout().dim(0);
        let cols = input.layout().dim(1);
        if !saved.layout().dims().eq([rows, 1]) {
            return Ok(None);
        }
        let layout = crate::DynLayout::contiguous(&[rows, cols])?;
        let allocation = family::launch(
            family::Family::Reduce,
            &[input, saved],
            output_bytes(input.numel(), size_of::<f32>())?,
            &[],
            clumsy_extreme_mask_rows_f32::TYPED,
            "extrema row mask",
            |p, out, _| Args {
                source: Global::new(p[0] as *const f32),
                values: Global::new(p[1] as *const f32),
                output: Global::new_mut(out as *mut f32),
                rows: rows as u64,
                cols: cols as u64,
                source_row_stride: input.layout().stride(0) as u64,
                source_col_stride: input.layout().stride(1) as u64,
                value_row_stride: saved.layout().stride(0) as u64,
            },
        )?;
        // SAFETY: the entry initializes every fresh dense logical mask element.
        let mask = Tensor::from_storage(unsafe { Storage::initialized(DType::F32, allocation) }, layout, 0)?;
        let count = crate::reduce::sum_to_shape(&mask, &[rows, 1]).await?;
        // Keep the temporaries local: releasing them before the sink copies the
        // result lets that copy reuse storage without an extra live mask plane.
        Ok(Some(
            grad.div_custom(&count, clumsy_compute::ops::Policy::Full)
                .await?
                .mul(&mask)
                .await?,
        ))
    }
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    {
        let _ = (input, saved, grad);
        Ok(None)
    }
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
    let composed = crate::autograd::recording();
    #[cfg(feature = "dynamic")]
    let composed = composed || matches!(input.device(), crate::DeviceRef::Dynamic(_));
    if composed {
        graph::normalise(input, weight, grad, statistics, eps, layer, input_needed, weight_needed).await
    } else {
        normalise_backward(input, weight, grad, statistics, eps, layer, input_needed, weight_needed).await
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

pub(crate) async fn softmax_vjp(output: &Tensor, grad: &Tensor) -> Result<Tensor> {
    let composed = crate::autograd::recording() || matches!(output.dtype(), DType::DECIMAL128 | DType::DECIMAL512);
    #[cfg(feature = "dynamic")]
    let composed = composed || matches!(output.device(), crate::DeviceRef::Dynamic(_));
    if composed {
        graph::softmax(output, grad).await
    } else {
        softmax_backward(output, grad).await
    }
}
async fn softmax_backward(output: &Tensor, grad: &Tensor) -> Result<Tensor> {
    let grad = grad.contiguous().await?;
    let (rows, cols) = rows_and_cols(output);
    fn run<T: TensorElement + RowBackwardKernel>(
        output: &Tensor,
        grad: &Tensor,
        rows: usize,
        cols: usize,
    ) -> Result<Tensor> {
        let allocation = family::launch(
            family::Family::Reduce,
            &[output, grad],
            output_bytes(output.numel(), size_of::<T>())?,
            &[],
            T::SOFTMAX_BACKWARD,
            "softmax backward",
            |p, out, _| SoftmaxGradArgs {
                values: Global::new(p[0] as *const T),
                grad: Global::new(p[1] as *const T),
                output: Global::new_mut(out as *mut T),
                rows: rows as u64,
                cols: cols as u64,
            },
        )?;
        Tensor::from_storage(
            // SAFETY: family::launch returns a fresh allocation of output numel = rows*cols T values; the
            // softmax VJP entry writes every column of every row, inline on CPU or enqueued on the owner stream.
            unsafe { Storage::initialized(T::DTYPE, allocation) },
            output.layout().clone(),
            0,
        )
    }
    match output.dtype() {
        DType::F32 => run::<f32>(output, &grad, rows, cols),
        DType::F64 => run::<f64>(output, &grad, rows, cols),
        _ => unreachable!(),
    }
}
fn rms_statistics<T: NormElement + RowBackwardKernel>(
    input: &Tensor,
    rows: usize,
    cols: usize,
    eps: T,
) -> Result<Tensor> {
    let layout = crate::DynLayout::contiguous(&[rows, 2])?;
    let allocation = family::launch(
        family::Family::Reduce,
        &[input],
        output_bytes(layout.numel(), size_of::<T>())?,
        &[],
        T::RMS_STATS,
        "RMSNorm statistics",
        |p, out, _| NormStatsArgs {
            source: Global::new(p[0] as *const T),
            output: Global::new_mut(out as *mut T),
            rows: rows as u64,
            cols: cols as u64,
            eps,
        },
    )?;
    // SAFETY: the allocation holds the [rows, 2] statistics and the stats entry writes both values
    // of every row, inline on CPU or enqueued on the input owner's stream.
    Tensor::from_storage(unsafe { Storage::initialized(T::DTYPE, allocation) }, layout, 0)
}
async fn rmsnorm_statistics(input: &Tensor, eps: f64) -> Result<Tensor> {
    let input = input.contiguous().await?;
    let (rows, cols) = rows_and_cols(&input);
    match input.dtype() {
        DType::F32 => rms_statistics::<f32>(&input, rows, cols, eps as f32),
        DType::F64 => rms_statistics::<f64>(&input, rows, cols, eps),
        _ => unreachable!(),
    }
}
async fn normalise_backward(
    input: &Tensor,
    weight: &Tensor,
    grad: &Tensor,
    saved: Option<&Tensor>,
    eps: f64,
    layer: bool,
    input_needed: bool,
    weight_needed: bool,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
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
        rmsnorm_statistics(&input, eps).await?
    };
    fn run<T: NormElement + RowBackwardKernel>(
        input: &Tensor,
        weight: &Tensor,
        grad: &Tensor,
        stats: &Tensor,
        layer: bool,
        rows: usize,
        cols: usize,
        input_needed: bool,
        weight_needed: bool,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let launch = |kernel: TypedKernel<NormGradArgs<T>>, count, name, parameter: bool| {
            let _ = parameter;
            family::launch(
                family::Family::Reduce,
                &[input, weight, grad, stats],
                output_bytes(count, size_of::<T>())?,
                &[],
                kernel,
                name,
                |p, out, _| NormGradArgs {
                    source: Global::new(p[0] as *const T),
                    weight: Global::new(p[1] as *const T),
                    grad: Global::new(p[2] as *const T),
                    stats: Global::new(p[3] as *const T),
                    output: Global::new_mut(out as *mut T),
                    rows: rows as u64,
                    cols: cols as u64,
                },
            )
        };
        let dx = if input_needed {
            let a = launch(
                if layer { T::LAYER_INPUT } else { T::RMS_INPUT },
                input.numel(),
                "normalization input backward",
                false,
            )?;
            Some(Tensor::from_storage(
                // SAFETY: `launch` returns a fresh allocation of input.numel() = rows*cols T values; the input
                // gradient entry writes every element, inline on CPU or enqueued on the owner stream.
                unsafe { Storage::initialized(T::DTYPE, a) },
                input.layout().clone(),
                0,
            )?)
        } else {
            None
        };
        let dw = if weight_needed {
            let a = launch(T::NORM_WEIGHT, cols, "normalization weight backward", true)?;
            Some(Tensor::from_storage(
                // SAFETY: `launch` returns a fresh allocation of cols T values; the weight gradient entry writes
                // every column (+0 when there are no rows), inline on CPU or enqueued on the owner stream.
                unsafe { Storage::initialized(T::DTYPE, a) },
                weight.layout().clone(),
                0,
            )?)
        } else {
            None
        };
        Ok((dx, dw))
    }
    match input.dtype() {
        DType::F32 => run::<f32>(
            &input,
            &weight,
            &grad,
            &stats,
            layer,
            rows,
            cols,
            input_needed,
            weight_needed,
        ),
        DType::F64 => run::<f64>(
            &input,
            &weight,
            &grad,
            &stats,
            layer,
            rows,
            cols,
            input_needed,
            weight_needed,
        ),
        _ => unreachable!(),
    }
}
