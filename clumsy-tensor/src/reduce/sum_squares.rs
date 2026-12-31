use crate::execution::family;
use crate::operation::record::{
    SingleRule,
    record_single,
};
use crate::operation::{
    Contribution,
    GradientSink,
};
use crate::{
    DType,
    Result,
    Tensor,
};

/// Sum of squares over the contracted axes, in the input's element type.
///
/// The value is [`sum_to_shape`](super::sum_to_shape) of the squared input, with that sum's
/// element types, empty identity and reduction order. The derivative is a rule of its own, `2·x`
/// spread over the contracted axes, so a tracked result keeps the input and no squared copy of
/// it. The rule serves reverse mode, graph-building reverse mode and forward mode. Under forward
/// capture the operation is the recorded `sqr` and sum, which replay with their own rules.
pub async fn sum_squares_to_shape(input: &Tensor, dims: impl crate::Axes) -> Result<Tensor> {
    if crate::capture::is_active() {
        // A captured detach replays as a detach and would cut the input off from its gradient.
        return super::sum_to_shape(&input.sqr().await?, dims).await;
    }
    let tracked = family::track_values(&[input], "sum_squares_to_shape")?;
    let output = super::sum_to_shape(&input.detach().sqr().await?, dims).await?;
    if !tracked {
        return Ok(output);
    }
    let gradient = family::float_gradient(output.dtype(), "sum_squares_to_shape")?;
    record_single(output, [input.clone()], SumSquares, gradient)
}

#[derive(Debug)]
struct SumSquares;
impl SingleRule<1> for SumSquares {
    fn key(&self) -> &'static str {
        "sum of squares"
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
        let shape: Vec<_> = output.layout().dims().collect();
        let half = super::sum_to_shape(&input.mul(tangent).await?, &shape).await?;
        Ok(Some(half.add(&half).await?))
    }
    async fn backward(
        &self,
        [input]: &[Tensor; 1],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        // The cotangent has the contracted shape: double it there, then broadcast over the input.
        let value = grad.add(grad).await?.mul(input).await?;
        sink.contribute(0, Contribution::Value(value)).await
    }
}

/// Sum of squares after converting each input to F64, on the input's owner.
/// This has the value and differentiation semantics of
/// `to_dtype(F64).sqr().sum(.., false)`, including its backend reduction tree.
/// Native contiguous untracked F32/BF16 inputs can produce the squared values
/// inside that tree. Tracked values, capture, empty and other layouts use
/// the ordinary composition; this operation adds no differentiation rule.
///
/// For Decimal arithmetic use [`sum_squares_to_shape`] instead.
pub async fn sum_squares_f64(input: &Tensor) -> Result<Tensor> {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    if !input.requires_grad()
        && !crate::capture::is_recording_session()
        && input.numel() != 0
        && input.layout().is_contiguous()
        && matches!(input.dtype(), DType::F32 | DType::BF16)
    {
        let plan = match input.device() {
            #[cfg(feature = "cuda")]
            crate::DeviceRef::Cuda(device)
                if !device.stream().has_capture_frame() && !device.stream().is_capturing()? =>
            {
                clumsy_kernels::reduce::SumSquaresF64Plan::new(input.numel(), device.gpu())
            }
            #[cfg(feature = "hip")]
            crate::DeviceRef::Hip(device)
                if !device.stream().has_capture_frame() && !device.stream().is_capturing()? =>
            {
                clumsy_kernels::reduce::SumSquaresF64Plan::new(input.numel(), device.gpu())
            }
            _ => None,
        };
        if let Some(plan) = plan {
            input.storage().require_dense("to_dtype")?;
            // Preserve the eliminated materialization's extent validation.
            crate::execution::family::output_bytes(input.numel(), size_of::<f64>())?;
            return match input.dtype() {
                DType::F32 => execute::<f32>(input, &plan),
                DType::BF16 => execute::<crate::BF16>(input, &plan),
                _ => unreachable!(),
            };
        }
    }
    input.to_dtype(DType::F64).await?.sqr().await?.sum(.., false).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn execute<T: crate::TensorElement + clumsy_kernels::reduce::arguments::SumSquaresF64Kernel>(
    source: &Tensor,
    plan: &clumsy_kernels::reduce::SumSquaresF64Plan,
) -> Result<Tensor> {
    use crate::execution::family::{
        self,
        output_bytes,
    };
    let allocation = family::launch_dispatches(
        family::Family::Reduce,
        &[source],
        size_of::<f64>(),
        &[],
        output_bytes(plan.scratch_len(), size_of::<f64>())?,
        "sum_squares_f64",
        |p, out, _, scratch| {
            Ok(plan
                .bind(p[0] as *const T, out as *mut f64, scratch as *mut f64)
                .into_iter()
                .map(|args| (T::SUM_SQUARES_F64, args)))
        },
    )?;
    // SAFETY: the first pass initializes every partial; the final pass, or the
    // sole first pass, initializes the one disjoint F64 output on this owner.
    Tensor::from_storage(
        unsafe { crate::Storage::initialized(DType::F64, allocation) },
        crate::DynLayout::contiguous(&[])?,
        0,
    )
}

#[cfg(all(test, any(feature = "cuda", feature = "hip")))]
mod tests {
    use crate::{
        DType,
        Device,
        Result,
        Tensor,
    };

    #[clumsy_compute_macros::test]
    async fn sum_squares_f64_keeps_tracked_no_grad_composition() -> Result<()> {
        let device = Device::from_env()?;
        if matches!(device, Device::Cpu) {
            return Ok(());
        }
        let input = Tensor::from_slice_on(&[1f32, 2.], &[2], &device).await?.with_grad()?;
        let (output, tracked) =
            crate::capture::test_observer::observe(crate::no_grad(crate::reduce::sum_squares_f64(&input))).await?;
        assert!(!output.requires_grad());
        assert_eq!(output.dtype(), DType::F64);
        assert_eq!(tracked.iter().filter(|op| op.kind == "clumsy.math.sqr").count(), 1);
        let (_, untracked) =
            crate::capture::test_observer::observe(crate::reduce::sum_squares_f64(&input.detach())).await?;
        assert!(
            untracked.is_empty(),
            "untracked native input must use the producer path"
        );
        Ok(())
    }
}
