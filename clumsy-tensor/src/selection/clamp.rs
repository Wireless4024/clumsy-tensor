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
use clumsy_compute::{
    element::packet::Axes,
    memory::Global,
};
use clumsy_kernels::ternary::clamp::{
    ClampArgs,
    ClampKernel,
};
mod backward;

impl Tensor {
    /// Clamp between two same-dtype tensor bounds, broadcasting all three operands.
    /// For fixed scalar bounds use `x.apply(Clamp::new(lo, hi)?)` with [`crate::Clamp`].
    ///
    /// Forward (BF16/F16/F32/F64) applies the lower bound then the upper; any NaN
    /// propagates. A reversed finite interval therefore selects its upper bound.
    /// First-order VJP (BF16/F32/F64) routes the seed to `x` on `lo <= x <= hi`,
    /// to `lo` on `x < lo && lo < hi`, and to `hi` on `x > hi || hi < lo`.
    /// Each gradient sums its broadcast axes. BF16 comparisons and broadcast
    /// sums use F32; each contribution converts to its BF16 or F32 gradient
    /// destination type before addition. Capture, retained
    /// derivatives, JVP and Taylor are not supported for tensor bounds.
    pub async fn clamp(&self, min: &Self, max: &Self) -> Result<Self> {
        let attempt = self.clamp_on_owner(min, max).await;
        crate::execution::or_last_resort(self, attempt, [self, min, max], async |[input, min, max]| {
            Box::pin(input.clamp(&min, &max)).await
        })
        .await
    }
    async fn clamp_on_owner(&self, min: &Self, max: &Self) -> Result<Self> {
        let inputs = [self, min, max];
        for input in inputs {
            input.storage().require_dense("clamp")?;
            if input.dtype() != self.dtype() {
                return Err(TensorError::DType {
                    expected: self.dtype(),
                    actual: input.dtype(),
                }
                .into());
            }
        }
        crate::capture::reject("tensor clamp capture is not implemented")?;
        let grad = gradient(&inputs, "clamp")?;
        let (layout, axes) = broadcast(&inputs)?;
        let inline = Axes::<6>::try_prepared::<3>(&axes, layout.rank(), layout.numel());
        let axes = if inline.is_some() { &[][..] } else { &axes };
        macro_rules! run {
            ($t:ty) => {{
                let bytes = family::output_bytes(layout.numel(), size_of::<$t>())?;
                let kernel = <$t as ClampKernel>::KERNEL;
                if let Some(moved) =
                    family::prepare(family::Family::Ternary, self, &inputs, bytes, kernel, "clamp").await?
                {
                    return Box::pin(moved[0].clamp(&moved[1], &moved[2])).await;
                }
                let allocation = family::launch(
                    family::Family::Ternary,
                    &inputs,
                    bytes,
                    axes,
                    kernel,
                    "clamp",
                    |p, out, meta| ClampArgs {
                        input: Global::new(p[0] as *const $t),
                        min: Global::new(p[1] as *const $t),
                        max: Global::new(p[2] as *const $t),
                        output: Global::new_mut(out as *mut $t),
                        axes: if let Some(inline) = inline {
                            inline
                        } else if axes.is_empty() {
                            Axes::flat()
                        } else {
                            Axes::external(Global::new(meta as *const u64), layout.rank())
                        },
                        len: layout.numel() as u64,
                    },
                )?;
                // SAFETY: the ternary kernel initializes every element of the fresh dense allocation.
                let storage = unsafe { Storage::initialized(self.dtype(), allocation) };
                Tensor::from_storage(storage, layout, 0)?
            }};
        }
        let result = match self.dtype() {
            DType::BF16 => run!(crate::BF16),
            DType::F16 => run!(crate::F16),
            DType::F32 => run!(f32),
            DType::F64 => run!(f64),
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
        let zero = crate::data::scalar_like(&grad, 0.).await?;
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
