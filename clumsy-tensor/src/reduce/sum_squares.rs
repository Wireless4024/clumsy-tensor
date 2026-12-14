use crate::{
    DType,
    Result,
    Tensor,
};

impl Tensor {
    /// Sum of squares after widening each input to F64, on the input's owner.
    /// This has the value and differentiation semantics of
    /// `to_dtype(F64).sqr().sum_all()`, including its backend reduction tree.
    /// Native contiguous untracked F32/BF16 inputs can produce the squared values
    /// inside that tree. Tracked values, capture, empty and other layouts use
    /// the ordinary composition; this operation adds no differentiation rule.
    pub async fn sum_squares_f64(&self) -> Result<Self> {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if !self.requires_grad()
            && !crate::capture::is_recording_session()
            && self.numel() != 0
            && self.layout().is_contiguous()
            && matches!(self.dtype(), DType::F32 | DType::BF16)
        {
            let plan = match self.device() {
                #[cfg(feature = "cuda")]
                crate::DeviceRef::Cuda(device)
                    if !device.stream().has_capture_frame() && !device.stream().is_capturing()? =>
                {
                    clumsy_kernels::reduce::SumSquaresF64Plan::new(self.numel(), device.gpu())
                }
                #[cfg(feature = "hip")]
                crate::DeviceRef::Hip(device)
                    if !device.stream().has_capture_frame() && !device.stream().is_capturing()? =>
                {
                    clumsy_kernels::reduce::SumSquaresF64Plan::new(self.numel(), device.gpu())
                }
                _ => None,
            };
            if let Some(plan) = plan {
                self.storage().require_dense("to_dtype")?;
                // Preserve the eliminated materialization's extent validation.
                crate::execution::family::output_bytes(self.numel(), size_of::<f64>())?;
                return match self.dtype() {
                    DType::F32 => execute::<f32>(self, &plan),
                    DType::BF16 => execute::<crate::BF16>(self, &plan),
                    _ => unreachable!(),
                };
            }
        }
        self.to_dtype(DType::F64).await?.sqr().await?.sum_all().await
    }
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
        let (output, tracked) = crate::capture::test_observer::observe(crate::no_grad(input.sum_squares_f64())).await?;
        assert!(!output.requires_grad());
        assert_eq!(output.dtype(), DType::F64);
        assert_eq!(tracked.iter().filter(|op| op.kind == "clumsy.math.sqr").count(), 1);
        let (_, untracked) = crate::capture::test_observer::observe(input.detach().sum_squares_f64()).await?;
        assert!(
            untracked.is_empty(),
            "untracked native input must use the producer path"
        );
        Ok(())
    }
}
