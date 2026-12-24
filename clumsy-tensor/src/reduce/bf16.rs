//! Retain F32 statistics and reduction terms, not F32 copies of BF16 inputs.
use super::*;
use crate::BF16;
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_kernels::reduce::backward::bf16::weight_sum::Args as WeightSumArgs;
use clumsy_kernels::reduce::backward::bf16::{
    Args,
    BackwardKernel,
    clumsy_rmsnorm_stats_bf16,
    rows::{
        SoftmaxArgs,
        clumsy_softmax_backward_bf16,
    },
    softmax_output::{
        Args as SoftmaxOutputArgs,
        clumsy_softmax_backward_bf16_f32_output,
    },
};

async fn softmax_output(probabilities: &Tensor, terms: &Tensor, dot: &Tensor) -> Result<Option<Tensor>> {
    let (rows, cols) = rows_and_cols(probabilities);
    let entry = clumsy_softmax_backward_bf16_f32_output::TYPED;
    // SAFETY: casts, binary terms and the reduction are dense; the finalizer
    // initializes every value of the fresh dense F32 output, including tails.
    let result = unsafe {
        row_output::<f32, _>(&[probabilities, terms, dot], &terms.shape(), entry, |i, out| {
            Ok(SoftmaxOutputArgs {
                values: Global::new(i[0].dense::<f32>()?),
                terms: Global::new(i[1].dense::<f32>()?),
                dot: Global::new(i[2].dense::<f32>()?),
                output: Global::new_mut(out),
                rows: rows as u64,
                cols: cols as u64,
            })
        })
        .await
    };
    match result {
        #[cfg(feature = "dynamic")]
        Err(error) if declined(probabilities, entry, &error) => Ok(None),
        result => result.map(Some),
    }
}

fn fused_rows(source: &Tensor) -> Result<bool> {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    {
        let gpu = match source.device() {
            #[cfg(feature = "cuda")]
            crate::DeviceRef::Cuda(device) => device.gpu(),
            #[cfg(feature = "hip")]
            crate::DeviceRef::Hip(device) => device.gpu(),
            _ => return Ok(false),
        };
        // The eliminated terms are contiguous F32 in the original logical shape.
        // Flattening retained axes before planning would admit a different tree.
        let mut shape = source.layout().dims().collect::<Vec<_>>();
        let layout = crate::DynLayout::contiguous(&shape)?;
        *shape.last_mut().expect("ranked BF16 rows") = 1;
        let prepared = PreparedReduce::new(&layout, &shape)?;
        Ok(prepared
            .column_sum_plan::<f32>(gpu)
            .is_some_and(|plan| plan.is_subgroup_input()))
    }
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    {
        let _ = source;
        Ok(false)
    }
}

fn softmax_fused(values: &Tensor, grad: &Tensor) -> Result<Tensor> {
    let (rows, cols) = rows_and_cols(values);
    let allocation = family::launch(
        family::Family::Reduce,
        &[values, grad],
        output_bytes(values.numel(), size_of::<BF16>())?,
        &[],
        clumsy_softmax_backward_bf16::TYPED,
        "BF16 softmax backward",
        |p, out, _| SoftmaxArgs {
            values: Global::new(p[0] as *const BF16),
            grad: Global::new(p[1] as *const BF16),
            output: Global::new_mut(out as *mut BF16),
            rows: rows as u64,
            cols: cols as u64,
        },
    )?;
    // SAFETY: the admitted dense row entry initializes every fresh output value.
    Tensor::from_storage(
        unsafe { Storage::initialized(DType::BF16, allocation) },
        values.layout().clone(),
        0,
    )
}

#[cfg(feature = "dynamic")]
fn offer_row_sum(device: &crate::DynamicDevice, layout: &crate::DynLayout) -> Result<()> {
    let mut shape = layout.dims().collect::<crate::ShapeVec>();
    *shape.last_mut().expect("ranked rows") = 1;
    sum_to_offered(
        device,
        &crate::DynLayout::contiguous(layout)?,
        &crate::DynLayout::contiguous(shape.as_slice())?,
    )
}

pub(crate) async fn bf16_softmax_rows(source: &Tensor) -> Result<Tensor> {
    let gradient = family::bf16_gradient(&[source], "BF16 softmax")?;
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = source.device()
        && crate::autograd::recording()
        && source.requires_grad()
        && !source.is_empty()
    {
        offer_row_sum(device, source.layout())?;
    }
    let (rows, cols) = rows_and_cols(source);
    let wide = crate::no_grad(source.to_dtype(DType::F32)).await?;
    let output = real_softmax::<f32>(&wide, rows, cols)
        .await?
        .to_dtype(DType::BF16)
        .await?;
    if crate::autograd::recording() && source.requires_grad() {
        record_single(output, [source.clone()], Bf16Softmax, gradient)
    } else {
        Ok(output)
    }
}

#[derive(Debug)]
struct Bf16Softmax;
impl SingleRule<1> for Bf16Softmax {
    fn key(&self) -> &'static str {
        "BF16 softmax"
    }
    fn names(&self) -> &'static [&'static str] {
        &["input"]
    }
    async fn backward(
        &self,
        _: &[Tensor; 1],
        output: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        if grad.dtype() == DType::BF16 && fused_rows(output)? {
            let values = output.contiguous().await?;
            let grad = grad.contiguous().await?;
            let dx = softmax_fused(&values, &grad)?;
            return sink.contribute(0, Contribution::Value(dx)).await;
        }
        // Use the stored probabilities, not the unrounded F32 forward result.
        // For a native BF16 seed the product rounds *before* the F32 row sum.
        let probabilities = output.to_dtype(grad.dtype()).await?;
        let terms = probabilities.mul(grad).await?.to_dtype(DType::F32).await?;
        let dot = terms.sum(crate::D::Minus1, true).await?;
        if grad.dtype() == DType::F32
            && !matches!(output.device(), crate::DeviceRef::Cpu)
            && let Some(dx) = softmax_output(&probabilities, &terms, &dot).await?
        {
            return sink.contribute(0, Contribution::Value(dx)).await;
        }
        let dx = terms
            .sub(&probabilities.to_dtype(DType::F32).await?.mul(&dot).await?)
            .await?
            .to_dtype(grad.dtype())
            .await?;
        sink.contribute(0, Contribution::Value(dx)).await
    }
}

// Unlike the real row VJP, the BF16 rounding boundaries need these stages.
// Admit only requested destinations, before accepting a tracked forward.
#[cfg(feature = "dynamic")]
pub(in crate::reduce) fn admit_rms_bf16<G: TensorElement + BackwardKernel>(
    device: &crate::DynamicDevice,
    layout: &crate::DynLayout,
    input: Option<&crate::GradientSpec>,
    weight_needed: bool,
) -> Result<()> {
    use crate::execution::dynamic::planned_kernel;
    use clumsy_kernels::REDUCE;
    use core::ptr::{
        null,
        null_mut,
    };
    let cols = layout.dim(layout.rank() - 1) as u64;
    let rows = layout.numel() as u64 / cols;
    planned_kernel::<f32, _>(
        device,
        &REDUCE,
        clumsy_rmsnorm_stats_bf16::TYPED,
        NormStatsArgs {
            source: Global::new(null()),
            output: Global::new_mut(null_mut()),
            rows,
            cols,
            eps: 0.,
        },
        &[0, 1],
        rows as usize * 2,
    )?;
    fn stage<G: TensorElement, O: TensorElement>(
        device: &crate::DynamicDevice,
        rows: u64,
        cols: u64,
        entry: TypedKernel<Args<G, O>>,
    ) -> Result<()> {
        planned_kernel::<O, _>(
            device,
            &REDUCE,
            entry,
            Args {
                source: Global::new(null()),
                weight: Global::new(null()),
                grad: Global::new(null()),
                stats: Global::new(null()),
                projection: Global::new(null()),
                output: Global::new_mut(null_mut()),
                rows,
                cols,
            },
            &[0, 1, 2, 3, 4, 5],
            (rows * cols) as usize,
        )
    }
    if weight_needed {
        stage(device, rows, cols, G::WEIGHT_TERMS)?;
        sum_to_offered(
            device,
            &crate::DynLayout::contiguous(layout)?,
            &crate::DynLayout::contiguous(&[cols as usize])?,
        )?;
    }
    if let Some(input) = input {
        stage(device, rows, cols, G::PROJECTION_TERMS)?;
        offer_row_sum(device, layout)?;
        if input.dtype() == DType::F32 {
            stage(device, rows, cols, G::INPUT_F32)?;
        } else {
            stage(device, rows, cols, G::INPUT_BF16)?;
        }
    }
    Ok(())
}

pub(crate) async fn rms_bf16(
    input: &Tensor,
    weight: &Tensor,
    grad: &Tensor,
    eps: f64,
    input_needed: bool,
    weight_needed: bool,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    if !input_needed && !weight_needed {
        return Ok((None, None));
    }
    let x = input.contiguous().await?;
    let w = weight.contiguous().await?;
    let g = grad.contiguous().await?;
    let stats = rms_statistics::<f32, BF16>(&x, eps as f32, clumsy_rmsnorm_stats_bf16::TYPED).await?;
    // Bind dense copies for execution, but keep the original leaf contracts.
    match grad.dtype() {
        DType::BF16 => run::<BF16>(input, weight, [&x, &w, &g, &stats], input_needed, weight_needed).await,
        DType::F32 => run::<f32>(input, weight, [&x, &w, &g, &stats], input_needed, weight_needed).await,
        _ => unreachable!("BF16 RMSNorm cotangent contract"),
    }
}

async fn launch<G: TensorElement, O: TensorElement>(
    [x, w, g, stats]: [&Tensor; 4],
    projection: &Tensor,
    kernel: TypedKernel<Args<G, O>>,
) -> Result<Tensor> {
    let (rows, cols) = rows_and_cols(x);
    // SAFETY: dense x and g cover rows*cols, w covers cols, stats holds
    // two values per row. Only dx reads the per-row projection. All three
    // stages initialize a full dense result in the shape of x.
    unsafe {
        row_output::<O, _>(&[x, w, g, stats, projection], &x.shape(), kernel, |i, out| {
            Ok(Args {
                source: Global::new(i[0].dense::<BF16>()?),
                weight: Global::new(i[1].dense::<BF16>()?),
                grad: Global::new(i[2].dense::<G>()?),
                stats: Global::new(i[3].dense::<f32>()?),
                projection: Global::new(i[4].dense::<f32>()?),
                output: Global::new_mut(out),
                rows: rows as u64,
                cols: cols as u64,
            })
        })
        .await
    }
}

async fn run<G: TensorElement + BackwardKernel>(
    input: &Tensor,
    weight: &Tensor,
    values: [&Tensor; 4],
    input_needed: bool,
    weight_needed: bool,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let cols = rows_and_cols(values[0]).1;
    // Term kernels do not read projection; use the existing F32 stats owner.
    let dw = if weight_needed {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        let fused = weight_sum::<G>(values)?;
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        let fused = None;
        let sum = match fused {
            Some(sum) => sum,
            None => crate::reduce::sum_to_shape(&launch(values, values[3], G::WEIGHT_TERMS).await?, &[cols]).await?,
        };
        Some(
            sum.to_dtype(weight.gradient_spec().expect("requested RMSNorm weight").dtype())
                .await?,
        )
    } else {
        None
    };
    let dx = if input_needed {
        let mut rows = input.layout().dims().collect::<Vec<_>>();
        *rows.last_mut().unwrap() = 1;
        let projection =
            crate::reduce::sum_to_shape(&launch(values, values[3], G::PROJECTION_TERMS).await?, &rows).await?;
        Some(match input.gradient_spec().expect("requested RMSNorm input").dtype() {
            DType::BF16 => launch(values, &projection, G::INPUT_BF16).await?,
            DType::F32 => launch(values, &projection, G::INPUT_F32).await?,
            _ => unreachable!("BF16 RMSNorm input gradient contract"),
        })
    } else {
        None
    };
    Ok((dx, dw))
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn weight_sum<G: TensorElement + BackwardKernel>(values: [&Tensor; 4]) -> Result<Option<Tensor>> {
    use clumsy_kernels::reduce::arguments::ColumnOutput;
    let [x, _, g, stats] = values;
    let gpu = match x.device() {
        #[cfg(feature = "cuda")]
        crate::DeviceRef::Cuda(device) => device.gpu(),
        #[cfg(feature = "hip")]
        crate::DeviceRef::Hip(device) => device.gpu(),
        _ => return Ok(None),
    };
    // Plan the eliminated fresh F32 matrix in its original logical rank.
    // CUDA/HIP allocation bases are at least 16-byte aligned; narrow source
    // view offsets do not select this virtual matrix's reduction schedule.
    let dims = x.layout().dims().collect::<Vec<_>>();
    let layout = crate::DynLayout::contiguous(&dims)?;
    let cols = rows_and_cols(x).1;
    let prepared = PreparedReduce::new(&layout, &[cols])?;
    let Some(schedule) = prepared
        .column_sum_plan::<f32>(gpu)
        .and_then(|p| p.produced_output::<f32>(16))
    else {
        return Ok(None);
    };
    let allocation = family::launch_dispatches(
        family::Family::Reduce,
        &[x, g, stats],
        output_bytes(cols, size_of::<f32>())?,
        &[],
        output_bytes(schedule.scratch_len(), size_of::<f32>())?,
        "BF16 RMSNorm weight gradient",
        |p, out, _, scratch| {
            let first = WeightSumArgs {
                source: Global::new(p[0] as *const BF16),
                grad: Global::new(p[1] as *const G),
                stats: Global::new(p[2] as *const f32),
                partials: Global::new(scratch as *const f32),
                output: Global::new_mut(if schedule.parts > 1 { scratch } else { out } as *mut f32),
                schedule,
            };
            let second = (schedule.parts > 1).then(|| {
                (
                    G::WEIGHT_SUM,
                    WeightSumArgs {
                        output: Global::new_mut(out as *mut f32),
                        schedule: ColumnOutput {
                            final_pass: 1,
                            ..schedule
                        },
                        ..first
                    },
                )
            });
            Ok(clumsy_compute::Passes::new((G::WEIGHT_SUM, first), second))
        },
    )?;
    // SAFETY: ordered passes initialize the complete scratch layout and
    // every final F32 column. Input and scratch owners survive submission.
    Ok(Some(Tensor::from_storage(
        unsafe { Storage::initialized(DType::F32, allocation) },
        prepared.output_layout().clone(),
        0,
    )?))
}
