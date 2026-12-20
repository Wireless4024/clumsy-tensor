use crate::{
    DType,
    GradientSpec,
    OutputSpec,
    Result,
    Storage,
    Tensor,
    ValueSpec,
    operation::{
        Forward,
        ForwardContext,
        Operation,
        TensorOperation,
        Vjp,
        invoke,
        kernel::Kernel,
    },
};
use clumsy_compute::memory::Global;
use clumsy_kernels::REDUCE;
use clumsy_kernels::reduce::{
    arguments::RowArgs,
    scan::{
        ScanDirection,
        ScanPlan,
    },
};

impl Tensor {
    /// Inclusive F32 sums along `dim`, preserving axis order. The result is
    /// contiguous for the last axis and may be strided for a non-last axis.
    /// CPU/CUDA/HIP share Sklansky scans and Fast's single-row register scan.
    /// Wide Fast rows use two ordered passes over bounded device-sized partitions.
    /// Floating-point rounding follows the selected partition. Strided inputs are packed;
    /// first-order F32 cotangents use an inclusive sum in the reverse direction.
    /// Dynamic providers use the unpartitioned forward entry for untracked inputs.
    pub async fn cumsum(&self, dim: impl crate::Dim) -> Result<Self> {
        cumsum(self, dim).await
    }
}

async fn cumsum(input: &Tensor, dim: impl crate::Dim) -> Result<Tensor> {
    let dim = dim.to_index(input.layout(), "cumsum")?;
    let attempt = cumsum_on_owner(input, dim).await;
    crate::execution::or_last_resort(input, attempt, [input], async |[value]| {
        cumsum_on_owner(&value, dim).await
    })
    .await
}

async fn cumsum_on_owner(input: &Tensor, dim: usize) -> Result<Tensor> {
    invoke(Cumsum, &[input.movedim(dim, crate::D::Minus1)?])
        .await?
        .movedim(crate::D::Minus1, dim)
}

struct Cumsum;
impl Operation for Cumsum {
    const KEY: &'static str = "clumsy.function.cumsum_rows";
    const INPUTS: &'static [&'static str] = &["input"];
}
impl TensorOperation<1, 1> for Cumsum {
    type Output = Tensor;
    type Backward = Self;
    fn resolve(&self, [input]: &[ValueSpec; 1], [gradient]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        anyhow::ensure!(
            input.dtype == DType::F32 && input.layout.rank() > 0,
            "cumsum requires ranked F32 input"
        );
        anyhow::ensure!(
            gradient.as_ref().is_none_or(|g| g.dtype() == DType::F32),
            "cumsum requires F32 cotangents"
        );
        #[cfg(feature = "dynamic")]
        if let crate::Device::Dynamic(device) = &input.owner
            && gradient.is_some()
        {
            return Err(crate::execution::dynamic::unsupported(
                device,
                "cumsum of a tracked input",
            ));
        }
        let dims = input.layout.dims().collect::<Vec<_>>();
        Ok([OutputSpec {
            value: ValueSpec::dense::<f32>(&dims, input.owner.clone())?,
            cotangent: Some(GradientSpec::dense::<f32>(&dims, input.owner.clone())?),
        }])
    }
    async fn forward(self, [input]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Self>> {
        cx.finish(scan_rows(input, ScanDirection::Forward).await?, |_| Ok(self))
    }
}

async fn scan_rows(input: &Tensor, direction: ScanDirection) -> Result<Tensor> {
    let input = input.contiguous().await?;
    let dims = input.layout().dims().collect::<Vec<_>>();
    let cols = *dims.last().unwrap();
    let rows = input.numel().checked_div(cols).unwrap_or(0);
    let owner = input.device().to_owned();
    let partitioned = match input.device() {
        crate::DeviceRef::Cpu => ScanPlan::new(rows, cols, None),
        #[cfg(feature = "cuda")]
        crate::DeviceRef::Cuda(device) => ScanPlan::new(rows, cols, Some(device.gpu())),
        #[cfg(feature = "hip")]
        crate::DeviceRef::Hip(device) => ScanPlan::new(rows, cols, Some(device.gpu())),
        #[cfg(feature = "dynamic")]
        crate::DeviceRef::Dynamic(_) => None,
    };
    if let Some(plan) = partitioned {
        use crate::execution::family::{
            self,
            output_bytes,
        };
        let allocation = family::launch_dispatches(
            family::Family::Reduce,
            &[&input],
            output_bytes(input.numel(), size_of::<f32>())?,
            &[],
            plan.scratch_bytes(),
            "cumsum",
            |p, output, _, scratch| {
                Ok(plan.bind(p[0] as *const f32, output as *mut f32, scratch as *mut f32, direction))
            },
        )?;
        // SAFETY: the ordered totals and partition-scan passes initialized
        // every F32 output; their scratch remains owned through submission.
        // Fresh output uses the declared dense strides, including when a
        // contiguous input retains noncanonical singleton-axis strides.
        let output = Tensor::from_storage(
            unsafe { Storage::initialized(DType::F32, allocation) },
            crate::DynLayout::contiguous(&dims)?,
            0,
        )?;
        return Ok(output);
    }
    let entry = direction.kernel();
    let kernel = Kernel::new(&owner, &REDUCE, &entry);
    // SAFETY: RowArgs is the selected scan packet, built only by the callback; the contiguous
    // F32 input and the fresh output both span rows*cols values, and the scan reads only the input
    // and writes every output once, on the input owner's stream.
    let [output] = unsafe {
        kernel
            .allocate(
                &[&input],
                [ValueSpec::dense::<f32>(&dims, owner.clone())?],
                &[],
                &(),
                |inputs, outputs, _| {
                    Ok(RowArgs {
                        source: Global::new(inputs[0].dense::<f32>()?),
                        output: Global::new_mut(outputs[0].dense::<f32>()?),
                        rows: rows as u64,
                        cols: cols as u64,
                    })
                },
            )
            .await?
    };
    Ok(output)
}
impl Vjp<1, 1> for Cumsum {
    async fn gradients(
        &self,
        _: &crate::operation::BackwardContext<'_>,
        [grad]: &[Option<&Tensor>; 1],
        [needed]: [bool; 1],
    ) -> Result<[crate::operation::Contribution; 1]> {
        use crate::operation::Contribution;
        if !needed {
            return Ok([Contribution::Unrequested]);
        }
        let Some(grad) = grad else {
            return Ok([Contribution::Zero]);
        };
        // Dynamic devices retain the existing composition and its fallback route.
        #[cfg(feature = "dynamic")]
        if matches!(grad.device(), crate::DeviceRef::Dynamic(_)) {
            let cols = grad.layout().dim(grad.layout().rank() - 1);
            let reverse = (0..cols).rev().map(|i| i as i64).collect::<Vec<_>>();
            let reverse = Tensor::from_slice_on(&reverse, &[cols], &grad.device().to_owned()).await?;
            let value = grad
                .index_select(&reverse, crate::D::Minus1)
                .await?
                .cumsum(-1)
                .await?
                .index_select(&reverse, crate::D::Minus1)
                .await?;
            return Ok([Contribution::Value(value)]);
        }
        // Pack strided and broadcast cotangents before traversing them backward.
        // The logical scan tree is unchanged; no rounded-total subtraction occurs.
        let value = scan_rows(grad, ScanDirection::Reverse).await?;
        Ok([Contribution::Value(value)])
    }
}
