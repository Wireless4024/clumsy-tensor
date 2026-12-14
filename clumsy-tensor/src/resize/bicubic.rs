//! Separable antialiased cubic resizing and its sparse linear transpose.
use crate::{
    DType,
    DynLayout,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
    execution::family,
};
use anyhow::ensure;
use clumsy_compute::memory::Global;
use clumsy_kernels::conv::{
    BicubicCoefficients,
    BicubicPlan,
    bicubic::{
        BicubicArgs,
        BicubicValue,
    },
};

impl Tensor {
    /// NCHW antialiased bicubic resize with half-pixel centers (`align_corners=false`).
    /// F32/F64 use Keys a=-0.5, normalized in-bounds taps, width then height, and
    /// preserve overshoot. U8 uses ATen's CPU fixed-point coefficients and rounds
    /// and saturates after each axis on every owner, including CUDA/HIP. This U8
    /// policy differs from torchvision's CUDA float-then-round-once conversion.
    /// Input strides/origins are respected; output storage is independent.
    /// F32/F64 support graph VJP/JVP via the exact transpose of prepared weights.
    /// No encoded input or graph capture; F16/BF16 are not supported.
    pub async fn resize_bicubic2d_aa(&self, size: [usize; 2]) -> Result<Self> {
        let attempt = self.resize_bicubic2d_aa_on_owner(size).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.resize_bicubic2d_aa(size)).await
        })
        .await
    }
    async fn resize_bicubic2d_aa_on_owner(&self, size: [usize; 2]) -> Result<Self> {
        ensure!(self.rank() == 4, "bicubic resize requires rank-four NCHW input");
        let input = [self.layout().dim(2), self.layout().dim(3)];
        let layout = DynLayout::contiguous(&[self.layout().dim(0), self.layout().dim(1), size[0], size[1]])?;
        ensure!(
            layout.is_empty() || !input.contains(&0),
            "nonempty bicubic output requires nonempty input axes"
        );
        Resize {
            input,
            output: size,
            transpose: false,
        }
        .apply(self)
        .await
    }
}
#[derive(Clone, Copy, Debug)]
struct Resize {
    input: [usize; 2],
    output: [usize; 2],
    transpose: bool,
}
impl Resize {
    async fn apply(self, source: &Tensor) -> Result<Tensor> {
        let operation = "resize_bicubic2d_aa";
        source.storage().require_dense(operation)?;
        ensure!(source.rank() == 4, "bicubic resize requires rank-four NCHW input");
        if !matches!(source.dtype(), DType::F32 | DType::F64 | DType::U8) {
            return Err(TensorError::UnsupportedOperation {
                operation,
                dtype: source.dtype(),
            }
            .into());
        }
        crate::capture::reject("bicubic resizing capture is not implemented")?;
        let tracked = crate::autograd::recording() && source.requires_grad();
        if tracked {
            family::check_same_dtype(source, operation)?;
        }
        let (from, to) = if self.transpose {
            (self.output, self.input)
        } else {
            (self.input, self.output)
        };
        ensure!(
            source.layout().dim(2) == from[0] && source.layout().dim(3) == from[1],
            "bicubic source geometry mismatch"
        );
        let dims = [source.layout().dim(0), source.layout().dim(1), to[0], to[1]];
        let layout = DynLayout::contiguous(&dims)?;
        let width = match source.dtype() {
            DType::F32 => 4,
            DType::F64 => 8,
            DType::U8 => 1,
            _ => unreachable!(),
        };
        family::output_bytes(layout.numel(), width)?;
        if from == to {
            return source.copy().await;
        }
        let result = if layout.is_empty() || source.numel() == 0 {
            let device = source.device().to_owned();
            match source.dtype() {
                DType::F32 => Tensor::zeros::<f32>(&dims, &device).await?,
                DType::F64 => Tensor::zeros::<f64>(&dims, &device).await?,
                DType::U8 => Tensor::zeros::<u8>(&dims, &device).await?,
                _ => unreachable!(),
            }
        } else {
            let axes = if self.transpose { [2, 3] } else { [3, 2] };
            let mut intermediate = [dims[0], dims[1], from[0], from[1]];
            // The separable intermediate can exceed both endpoint sizes. Check
            // every allocation's arithmetic before constructing filter tables.
            for axis in axes {
                intermediate[axis] = to[axis - 2];
                family::output_bytes(DynLayout::contiguous(&intermediate)?.numel(), width)?;
            }
            let mut plans = Vec::with_capacity(2);
            for axis in axes {
                if from[axis - 2] != to[axis - 2] {
                    let plan = BicubicPlan::new(self.input[axis - 2], self.output[axis - 2], source.dtype())?;
                    let plan = if self.transpose { plan.transpose()? } else { plan };
                    plans.push((axis, plan));
                }
            }
            let mut result = source.clone();
            for (axis, plan) in plans {
                result = apply_axis(&result, &plan, axis).await?;
            }
            result
        };
        if tracked {
            crate::operation::record::record_single(
                result,
                [source.clone()],
                self,
                family::float_gradient(source.dtype(), operation)?,
            )
        } else {
            Ok(result)
        }
    }
}
async fn apply_axis(source: &Tensor, plan: &BicubicPlan, axis: usize) -> Result<Tensor> {
    ensure!(source.layout().dim(axis) == plan.input(), "bicubic axis input mismatch");
    let mut dims: [usize; 4] = core::array::from_fn(|i| source.layout().dim(i));
    dims[axis] = plan.output();
    let layout = DynLayout::contiguous(&dims)?;
    let device = source.device().to_owned();
    let offsets = Tensor::from_slice_on(plan.offsets(), &[plan.offsets().len()], &device).await?;
    let indices = Tensor::from_slice_on(plan.indices(), &[plan.indices().len()], &device).await?;
    let (coefficients, precision) = match plan.coefficients() {
        BicubicCoefficients::F32(values) => (Tensor::from_slice_on(values, &[values.len()], &device).await?, 0),
        BicubicCoefficients::F64(values) => (Tensor::from_slice_on(values, &[values.len()], &device).await?, 0),
        BicubicCoefficients::U8 { values, precision } => (
            Tensor::from_slice_on(values, &[values.len()], &device).await?,
            *precision,
        ),
    };
    match source.dtype() {
        DType::F32 => launch::<f32>(source, &offsets, &indices, &coefficients, layout, axis, precision),
        DType::F64 => launch::<f64>(source, &offsets, &indices, &coefficients, layout, axis, precision),
        DType::U8 => launch::<u8>(source, &offsets, &indices, &coefficients, layout, axis, precision),
        _ => unreachable!(),
    }
}
fn launch<T: TensorElement + BicubicValue>(
    source: &Tensor,
    offsets: &Tensor,
    indices: &Tensor,
    coefficients: &Tensor,
    layout: DynLayout,
    axis: usize,
    precision: u32,
) -> Result<Tensor>
where
    BicubicArgs<T, T::Coefficient>: clumsy_compute::Entry,
{
    let allocation = crate::execution::conv::launch(
        &[source, offsets, indices, coefficients],
        family::output_bytes(layout.numel(), size_of::<T>())?,
        <BicubicArgs<T, T::Coefficient> as clumsy_compute::Entry>::KERNEL,
        "bicubic axis",
        |p, out| BicubicArgs {
            source: Global::new(p[0] as *const T),
            output: Global::new_mut(out as *mut T),
            offsets: Global::new(p[1] as *const u64),
            indices: Global::new(p[2] as *const u64),
            coefficients: Global::new(p[3] as *const T::Coefficient),
            len: layout.numel() as u64,
            dims: core::array::from_fn(|i| layout.dim(i) as u64),
            source_strides: core::array::from_fn(|i| source.layout().stride(i) as u64),
            axis: axis as u32,
            precision,
        },
    )?;
    // SAFETY: the checked plan has in-bounds sparse rows and bounded integer
    // accumulation. The shared kernel writes every output exactly once into
    // this fresh allocation, inline on CPU or ordered on the source stream.
    Tensor::from_storage(unsafe { Storage::initialized(T::DTYPE, allocation) }, layout, 0)
}
impl crate::operation::record::SingleRule<1> for Resize {
    fn key(&self) -> &'static str {
        if self.transpose {
            "clumsy.resize_bicubic2d_aa.adjoint"
        } else {
            "resize_bicubic2d_aa"
        }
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
    async fn tangent(&self, _: &[Tensor; 1], _: &Tensor, [tangent]: &[Option<&Tensor>; 1]) -> Result<Option<Tensor>> {
        match tangent {
            Some(value) => Ok(Some(self.apply(value).await?)),
            None => Ok(None),
        }
    }
    async fn backward(
        &self,
        _: &[Tensor; 1],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut crate::operation::GradientSink<'_>,
    ) -> Result<()> {
        let adjoint = Self {
            transpose: !self.transpose,
            ..*self
        };
        sink.contribute(0, crate::operation::Contribution::Value(adjoint.apply(grad).await?))
            .await
    }
}
