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

fn native(source: &Tensor) -> bool {
    match source.device() {
        #[cfg(feature = "cuda")]
        crate::DeviceRef::Cuda(_) => true,
        #[cfg(feature = "hip")]
        crate::DeviceRef::Hip(_) => true,
        _ => false,
    }
}

fn softmax_output(probabilities: &Tensor, terms: &Tensor, dot: &Tensor) -> Result<Tensor> {
    let (rows, cols) = rows_and_cols(probabilities);
    let allocation = family::launch(
        family::Family::Reduce,
        &[probabilities, terms, dot],
        output_bytes(terms.numel(), size_of::<f32>())?,
        &[],
        clumsy_softmax_backward_bf16_f32_output::TYPED,
        "BF16 softmax F32 gradient output",
        |p, out, _| SoftmaxOutputArgs {
            values: Global::new(p[0] as *const f32),
            terms: Global::new(p[1] as *const f32),
            dot: Global::new(p[2] as *const f32),
            output: Global::new_mut(out as *mut f32),
            rows: rows as u64,
            cols: cols as u64,
        },
    )?;
    // SAFETY: casts, binary terms and the reduction are dense; the finalizer
    // initializes every value of the fresh dense F32 output, including tails.
    Tensor::from_storage(
        unsafe { Storage::initialized(DType::F32, allocation) },
        terms.layout().clone(),
        0,
    )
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

pub(crate) async fn bf16_softmax_rows(source: &Tensor) -> Result<Tensor> {
    let gradient = family::bf16_gradient(&[source], "BF16 softmax")?;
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
        let dot = terms.sum_keepdim(crate::D::Minus1).await?;
        if grad.dtype() == DType::F32 && native(output) {
            let dx = softmax_output(&probabilities, &terms, &dot)?;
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
    let (rows, cols) = rows_and_cols(&x);
    let layout = crate::DynLayout::contiguous(&[rows, 2])?;
    let allocation = family::launch(
        family::Family::Reduce,
        &[&x],
        output_bytes(layout.numel(), size_of::<f32>())?,
        &[],
        clumsy_rmsnorm_stats_bf16::TYPED,
        "BF16 RMSNorm statistics",
        |p, out, _| NormStatsArgs {
            source: Global::new(p[0] as *const BF16),
            output: Global::new_mut(out as *mut f32),
            rows: rows as u64,
            cols: cols as u64,
            eps: eps as f32,
        },
    )?;
    // SAFETY: the allocation holds the [rows, 2] F32 statistics, and the BF16 stats entry writes both
    // values of every row, inline on CPU or enqueued on the input owner's stream.
    let stats = Tensor::from_storage(unsafe { Storage::initialized(DType::F32, allocation) }, layout, 0)?;
    // Bind dense copies for execution, but keep the original leaf contracts.
    match grad.dtype() {
        DType::BF16 => run::<BF16>(input, weight, [&x, &w, &g, &stats], input_needed, weight_needed).await,
        DType::F32 => run::<f32>(input, weight, [&x, &w, &g, &stats], input_needed, weight_needed).await,
        _ => unreachable!("BF16 RMSNorm cotangent contract"),
    }
}

fn launch<G: TensorElement, O: TensorElement>(
    [x, w, g, stats]: [&Tensor; 4],
    projection: &Tensor,
    kernel: TypedKernel<Args<G, O>>,
) -> Result<Tensor> {
    let (rows, cols) = rows_and_cols(x);
    let allocation = family::launch(
        family::Family::Reduce,
        &[x, w, g, stats, projection],
        output_bytes(x.numel(), size_of::<O>())?,
        &[],
        kernel,
        "BF16 RMSNorm backward",
        |p, out, _| Args {
            source: Global::new(p[0] as *const BF16),
            weight: Global::new(p[1] as *const BF16),
            grad: Global::new(p[2] as *const G),
            stats: Global::new(p[3] as *const f32),
            projection: Global::new(p[4] as *const f32),
            output: Global::new_mut(out as *mut O),
            rows: rows as u64,
            cols: cols as u64,
        },
    )?;
    Tensor::from_storage(
        // SAFETY: the allocation holds x.numel() = rows*cols O values of the contiguous input, and every
        // BF16 RMSNorm term or input entry generates each of them, inline on CPU or enqueued on the owner stream.
        unsafe { Storage::initialized(O::DTYPE, allocation) },
        x.layout().clone(),
        0,
    )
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
            None => {
                launch(values, values[3], G::WEIGHT_TERMS)?
                    .sum_to_shape(&[cols])
                    .await?
            }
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
        let projection = launch(values, values[3], G::PROJECTION_TERMS)?
            .sum_to_shape(&rows)
            .await?;
        Some(match input.gradient_spec().expect("requested RMSNorm input").dtype() {
            DType::BF16 => launch(values, &projection, G::INPUT_BF16)?,
            DType::F32 => launch(values, &projection, G::INPUT_F32)?,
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
