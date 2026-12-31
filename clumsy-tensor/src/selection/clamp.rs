use super::{
    broadcast,
    gradient,
};
use crate::{
    DType,
    Result,
    Storage,
    Tensor,
    TensorError,
    execution::family,
    operation::{
        Contribution,
        GradientSink,
        record::{
            SingleRule,
            record_single,
        },
    },
};
use clumsy_compute::memory::Global;
use clumsy_kernels::ternary::clamp::{
    ClampArgs,
    ClampKernel,
};
use futures_util::FutureExt;
mod backward;

impl Tensor {
    /// Clamp between two same-dtype tensor bounds, broadcasting all three operands.
    /// For fixed scalar bounds use `x.apply(Clamp::new(lo, hi)?)` with [`crate::Clamp`].
    ///
    /// Forward (BF16/F16/F32/F64 and CPU DECIMAL128/512) applies the lower bound
    /// then the upper; any NaN propagates. A reversed finite interval therefore
    /// selects its upper bound. First-order VJP (all except F16) routes the seed
    /// to `x` on `lo <= x <= hi`,
    /// to `lo` on `x < lo && lo < hi`, and to `hi` on `x > hi || hi < lo`.
    /// Each gradient sums its broadcast axes. BF16 comparisons and broadcast
    /// sums use F32; each contribution converts to its BF16 or F32 gradient
    /// destination type before addition. Capture, retained
    /// derivatives, JVP and Taylor are not supported for tensor bounds.
    pub fn clamp(&self, min: &Self, max: &Self) -> impl Future<Output = Result<Self>> {
        clamp(self, min, max)
    }
}

async fn clamp(value: &Tensor, min: &Tensor, max: &Tensor) -> Result<Tensor> {
    let attempt = clamp_on_owner(value, min, max).await;
    crate::execution::or_last_resort(value, attempt, [value, min, max], async |[input, min, max]| {
        clamp_on_owner(&input, &min, &max).await
    })
    .await
}

async fn clamp_on_owner(value: &Tensor, min: &Tensor, max: &Tensor) -> Result<Tensor> {
    let inputs = [value, min, max];
    for input in inputs {
        input.storage().require_dense("clamp")?;
        if input.dtype() != value.dtype() {
            return Err(TensorError::DType {
                expected: value.dtype(),
                actual: input.dtype(),
            }
            .into());
        }
    }
    crate::capture::reject("tensor clamp capture is not implemented")?;
    let grad = gradient(&inputs, "clamp")?;
    let (layout, axes) = broadcast(&inputs)?;
    macro_rules! run {
        ($t:ty) => {{
            let bytes = family::output_bytes(layout.numel(), size_of::<$t>())?;
            let kernel = <$t as ClampKernel>::KERNEL;
            match value.device() {
                #[cfg(feature = "dynamic")]
                crate::DeviceRef::Dynamic(device) => {
                    let plan = crate::execution::dynamic::ternary_entry(&layout, &axes, kernel, kernel);
                    // SAFETY: the clamp entry accepts both flat and prepared layouts and
                    // writes every output value. Packing keeps all three origins in sync.
                    let output = unsafe {
                        super::launch_dynamic::<$t, _>(
                            device,
                            "clamp",
                            value,
                            &inputs,
                            &layout,
                            &plan,
                            |inputs, outputs| {
                                Ok(ClampArgs {
                                    input: Global::new(inputs[0].after_packing::<$t>(plan.pack)?),
                                    min: Global::new(inputs[1].after_packing::<$t>(plan.pack)?),
                                    max: Global::new(inputs[2].after_packing::<$t>(plan.pack)?),
                                    output: Global::new_mut(outputs[0].dense::<$t>()?),
                                    axes: plan.inline.unwrap_or_else(clumsy_compute::element::packet::Axes::flat),
                                    len: layout.numel() as u64,
                                })
                            },
                        )
                        .await?
                    };
                    match output {
                        super::Dynamic::Selected(output) => output,
                        super::Dynamic::Moved(moved) => {
                            return clamp(&moved[0], &moved[1], &moved[2]).boxed_local().await;
                        }
                    }
                }
                _ => {
                    if let Some(moved) =
                        family::prepare(family::Family::Ternary, value, &inputs, bytes, kernel, "clamp").await?
                    {
                        return clamp(&moved[0], &moved[1], &moved[2]).boxed_local().await;
                    }
                    let allocation = family::map_ternary(
                        &inputs,
                        &layout,
                        &axes,
                        bytes,
                        kernel,
                        family::Ternary::Clamp,
                        |p, out, len, axes| ClampArgs {
                            input: Global::new(p[0] as *const $t),
                            min: Global::new(p[1] as *const $t),
                            max: Global::new(p[2] as *const $t),
                            output: Global::new_mut(out as *mut $t),
                            axes,
                            len: len as u64,
                        },
                    )
                    .await?;
                    // SAFETY: the ternary kernel initializes every element of the fresh dense allocation.
                    let storage = unsafe { Storage::initialized(value.dtype(), allocation) };
                    Tensor::from_storage(storage, layout, 0)?
                }
            }
        }};
    }
    let result = match value.dtype() {
        DType::BF16 => run!(crate::BF16),
        DType::F16 => run!(crate::F16),
        DType::F32 => run!(f32),
        DType::F64 => run!(f64),
        DType::DECIMAL128 => run!(clumsy_compute::BigDecimal<3>),
        DType::DECIMAL512 => run!(clumsy_compute::BigDecimal<15>),
        dtype => {
            return Err(TensorError::UnsupportedOperation {
                operation: "clamp",
                dtype,
            }
            .into());
        }
    };
    match grad {
        Some(grad) => record_single(result, inputs.map(Clone::clone), TensorClamp, grad),
        None => Ok(result),
    }
}
#[derive(Debug)]
struct TensorClamp;
impl SingleRule<3> for TensorClamp {
    fn key(&self) -> &'static str {
        "clamp_tensor"
    }
    fn names(&self) -> &'static [&'static str] {
        &["input", "min", "max"]
    }
    async fn backward(
        &self,
        inputs: &[Tensor; 3],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        if backward::admitted(inputs, grad) {
            return backward::run(inputs, grad, sink).await;
        }
        let [x, lo, hi] = inputs;
        let grad = if x.dtype() == DType::BF16 {
            grad.to_dtype(DType::F32).await?
        } else {
            grad.clone()
        };
        let zero = crate::data::scalar_like(&grad, 0).await?;
        for (i, needed) in sink.needed::<3>()?.into_iter().enumerate() {
            if !needed {
                sink.contribute(i, Contribution::Unrequested).await?;
                continue;
            }
            let mask = match i {
                0 => x.ge(lo).await?.bitand(&x.le(hi).await?).await?,
                1 => x.lt(lo).await?.bitand(&lo.lt(hi).await?).await?,
                _ => x.gt(hi).await?.bitor(&hi.lt(lo).await?).await?,
            };
            let input = &inputs[i];
            let reduced = crate::reduce::sum_to_shape(
                &mask.where_cond(&grad, &zero).await?,
                &input.layout().dims().collect::<Vec<_>>(),
            )
            .await?;
            let value = reduced
                .to_dtype(input.gradient_spec().expect("requested clamp operand").dtype())
                .await?;
            sink.contribute(i, Contribution::Value(value)).await?;
        }
        Ok(())
    }
}
