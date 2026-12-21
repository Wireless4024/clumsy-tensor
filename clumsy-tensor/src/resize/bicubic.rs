//! Separable antialiased cubic resizing and its sparse linear transpose.
use crate::operation::creation;
use crate::{
    DType,
    Device,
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
use std::rc::Rc;

/// NCHW antialiased bicubic resize with half-pixel centers (`align_corners=false`).
/// F32/F64 use Keys a=-0.5, normalized in-bounds taps, width then height, and
/// preserve overshoot. U8 uses ATen's CPU fixed-point coefficients and rounds
/// and saturates after each axis on every owner, including CUDA/HIP. This U8
/// policy differs from torchvision's CUDA float-then-round-once conversion.
/// Input strides/origins are respected; output storage is independent.
/// Tracked F32/F64 results retain both orientations of the sparse weights on
/// the input device for JVP and graph VJP. Untracked resizes only prepare forward rows.
/// No encoded input or graph capture; F16/BF16 are not supported.
pub async fn resize_bicubic2d_aa(source: &Tensor, size: [usize; 2]) -> Result<Tensor> {
    let attempt = resize_bicubic2d_aa_on_owner(source, size).await;
    crate::execution::or_last_resort(source, attempt, [source], async |[input]| {
        resize_bicubic2d_aa_on_owner(&input, size).await
    })
    .await
}

async fn resize_bicubic2d_aa_on_owner(source: &Tensor, size: [usize; 2]) -> Result<Tensor> {
    ensure!(source.rank() == 4, "bicubic resize requires rank-four NCHW input");
    let input = [source.layout().dim(2), source.layout().dim(3)];
    let layout = DynLayout::contiguous(&[source.layout().dim(0), source.layout().dim(1), size[0], size[1]])?;
    ensure!(
        layout.is_empty() || !input.contains(&0),
        "nonempty bicubic output requires nonempty input axes"
    );
    Resize {
        input,
        output: size,
        transpose: false,
        filters: [None, None],
    }
    .apply(source)
    .await
}

#[derive(Clone, Debug)]
struct Resize {
    input: [usize; 2],
    output: [usize; 2],
    transpose: bool,
    filters: [Option<Rc<[Rows; 2]>>; 2],
}
impl Resize {
    async fn apply(mut self, source: &Tensor) -> Result<Tensor> {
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
                DType::F32 => creation::full(0f32, &dims, &device).await?,
                DType::F64 => creation::full(0f64, &dims, &device).await?,
                DType::U8 => creation::full(0u8, &dims, &device).await?,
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
            let mut forward_only = [None, None];
            for axis in axes {
                let i = axis - 2;
                if from[i] == to[i] || self.filters[i].is_some() {
                    continue;
                }
                let plan = BicubicPlan::new(from[i], to[i], source.dtype())?;
                let device = source.device().to_owned();
                if tracked {
                    let pair = Rc::new(Rows::pair(&plan, &device).await?);
                    // The same resize along both axes has identical sparse rows.
                    // Axis and source strides belong to the launch, not the filter.
                    if from[0] == from[1] && to[0] == to[1] {
                        self.filters[1 - i] = Some(Rc::clone(&pair));
                    }
                    self.filters[i] = Some(pair);
                } else {
                    forward_only[i] = Some(Rows::forward(&plan, &device).await?);
                }
            }
            let mut result = source.clone();
            for axis in axes {
                let i = axis - 2;
                let rows = self.filters[i]
                    .as_ref()
                    .map(|pair| &pair[usize::from(self.transpose)])
                    .or(forward_only[i].as_ref());
                if let Some(rows) = rows {
                    result = rows.apply(&result, axis, to[i])?;
                }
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

#[derive(Debug)]
struct Rows {
    offsets: Tensor,
    indices: Tensor,
    coefficients: Tensor,
    precision: u32,
}

// Upload like-typed arrays together, then bind ordinary bounded views. Each
// kernel sees its own zero-based sparse rows, not offsets into a shared plan.
async fn upload<T: TensorElement, const N: usize>(parts: [&[T]; N], device: &Device) -> Result<[Tensor; N]> {
    let mut values = Vec::new();
    values.try_reserve_exact(parts.iter().map(|part| part.len()).sum())?;
    for part in parts {
        values.extend_from_slice(part);
    }
    let packed = Tensor::from_slice_on(&values, &[values.len()], device).await?;
    let mut start = 0;
    let mut views = parts.map(|_| packed.clone());
    for (view, part) in views.iter_mut().zip(parts) {
        *view = packed.narrow(0, start, part.len())?;
        start += part.len();
    }
    Ok(views)
}

impl Rows {
    async fn forward(plan: &BicubicPlan, device: &Device) -> Result<Self> {
        let offsets = Tensor::from_slice_on(plan.offsets(), &[plan.offsets().len()], device).await?;
        let indices = Tensor::from_slice_on(plan.indices(), &[plan.indices().len()], device).await?;
        let (coefficients, precision) = match plan.coefficients() {
            BicubicCoefficients::F32(values) => (Tensor::from_slice_on(values, &[values.len()], device).await?, 0),
            BicubicCoefficients::F64(values) => (Tensor::from_slice_on(values, &[values.len()], device).await?, 0),
            BicubicCoefficients::U8 { values, precision } => (
                Tensor::from_slice_on(values, &[values.len()], device).await?,
                *precision,
            ),
        };
        Ok(Self {
            offsets,
            indices,
            coefficients,
            precision,
        })
    }

    // A recorded map owns both orientations. Reverse swaps them and JVP uses
    // the current orientation, including on a graph of the adjoint itself.
    async fn pair(plan: &BicubicPlan, device: &Device) -> Result<[Self; 2]> {
        let reverse = plan.transpose()?;
        let [offsets, indices, reverse_offsets, reverse_indices] = upload(
            [plan.offsets(), plan.indices(), reverse.offsets(), reverse.indices()],
            device,
        )
        .await?;
        let [coefficients, reverse_coefficients] = match (plan.coefficients(), reverse.coefficients()) {
            (BicubicCoefficients::F32(a), BicubicCoefficients::F32(b)) => upload([a, b], device).await?,
            (BicubicCoefficients::F64(a), BicubicCoefficients::F64(b)) => upload([a, b], device).await?,
            _ => unreachable!("the linear transpose preserves floating coefficient type"),
        };
        Ok([
            Self {
                offsets,
                indices,
                coefficients,
                precision: 0,
            },
            Self {
                offsets: reverse_offsets,
                indices: reverse_indices,
                coefficients: reverse_coefficients,
                precision: 0,
            },
        ])
    }

    fn apply(&self, source: &Tensor, axis: usize, output: usize) -> Result<Tensor> {
        let mut dims: [usize; 4] = core::array::from_fn(|i| source.layout().dim(i));
        dims[axis] = output;
        let layout = DynLayout::contiguous(&dims)?;
        match (source.dtype(), self.coefficients.dtype()) {
            (DType::F32, DType::F32) => launch::<f32>(source, self, layout, axis),
            (DType::F64, DType::F64) => launch::<f64>(source, self, layout, axis),
            (DType::U8, DType::I16) => launch::<u8>(source, self, layout, axis),
            _ => anyhow::bail!("bicubic coefficient type mismatch"),
        }
    }
}

fn launch<T: TensorElement + BicubicValue>(
    source: &Tensor,
    rows: &Rows,
    layout: DynLayout,
    axis: usize,
) -> Result<Tensor>
where
    BicubicArgs<T, T::Coefficient>: clumsy_compute::Entry,
{
    let allocation = crate::execution::conv::launch(
        &[source, &rows.offsets, &rows.indices, &rows.coefficients],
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
            precision: rows.precision,
        },
    )?;
    // SAFETY: the checked plan has in-bounds sparse rows and bounded integer
    // accumulation. The shared kernel writes every output exactly once into
    // this fresh allocation, inline on CPU or ordered on the source stream.
    Tensor::from_storage(unsafe { Storage::initialized(T::DTYPE, allocation) }, layout, 0)
}
impl crate::operation::record::SingleRule<1> for Resize {
    fn saved_values<'a>(&'a self, visit: &mut dyn FnMut(&'a Tensor)) {
        for filter in self.filters.iter().flatten() {
            for rows in filter.iter() {
                visit(&rows.offsets);
                visit(&rows.indices);
                visit(&rows.coefficients);
            }
        }
    }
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
            Some(value) => Ok(Some(self.clone().apply(value).await?)),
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
            ..self.clone()
        };
        sink.contribute(0, crate::operation::Contribution::Value(adjoint.apply(grad).await?))
            .await
    }
}
