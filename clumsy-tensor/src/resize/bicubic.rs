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
    crate::execution::on_owner([source], move |[input]: [Tensor; 1]| {
        resize_bicubic2d_aa_on_owner(input, size)
    })
    .await
}

async fn resize_bicubic2d_aa_on_owner(source: Tensor, size: [usize; 2]) -> Result<Tensor> {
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
    .apply(&source)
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
        let width = source.dtype().size_in_bytes();
        family::output_bytes(layout.numel(), width)?;
        if from == to {
            return source.copy().await;
        }
        let result = if layout.is_empty() || source.numel() == 0 {
            #[cfg(feature = "dynamic")]
            if tracked
                && source.numel() != 0
                && let crate::DeviceRef::Dynamic(device) = source.device()
            {
                // The transpose of an empty grid still writes a dense zero image.
                let len = source.numel();
                macro_rules! offer {
                    ($ty:ty) => {{
                        let args = clumsy_kernels::data::arguments::FillArgs::new(core::ptr::null_mut(), len, 0 as $ty);
                        crate::execution::dynamic::planned_kernel::<$ty, _>(
                            device,
                            &crate::data::DATA,
                            args.kernel(),
                            args,
                            &[0],
                            len,
                        )?;
                    }};
                }
                match source.dtype() {
                    DType::F32 => offer!(f32),
                    DType::F64 => offer!(f64),
                    _ => unreachable!("tracked floating bicubic resize"),
                }
            }
            let device = source.device().to_owned();
            match source.dtype() {
                DType::F32 => creation::full(0f32, &dims, &device).await?,
                DType::F64 => creation::full(0f64, &dims, &device).await?,
                DType::U8 => creation::full(0u8, &dims, &device).await?,
                _ => unreachable!(),
            }
        } else {
            let axes = if self.transpose { [2, 3] } else { [3, 2] };
            let mut previous = source.layout().clone();
            #[cfg(feature = "dynamic")]
            let mut origin = source.start_offset() * width;
            // The separable intermediate can exceed both endpoint sizes. Check
            // every allocation's arithmetic before constructing filter tables.
            for axis in axes {
                if from[axis - 2] == to[axis - 2] {
                    continue;
                }
                let next = axis_layout(&previous, axis, to[axis - 2])?;
                family::output_bytes(next.numel(), width)?;
                #[cfg(feature = "dynamic")]
                if let crate::DeviceRef::Dynamic(device) = source.device() {
                    // The sparse indices in storage, unlike dimensions in the
                    // packet, aren't checked by the shader argument decoder.
                    if previous.dim(axis) > u32::MAX as usize {
                        return Err(crate::execution::dynamic::unsupported(device, "bicubic source axis"));
                    }
                    macro_rules! offer {
                        ($ty:ty) => {{
                            offer_axis::<$ty>(device, &previous, &next, axis, origin)?;
                            if tracked {
                                offer_axis::<$ty>(device, &next, &previous, axis, 0)?;
                            }
                        }};
                    }
                    match source.dtype() {
                        DType::F32 => offer!(f32),
                        DType::F64 => offer!(f64),
                        DType::U8 => offer!(u8),
                        _ => unreachable!(),
                    }
                    origin = 0;
                }
                previous = next;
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
                    result = rows.apply(&result, axis, to[i]).await?;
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

    async fn apply(&self, source: &Tensor, axis: usize, output: usize) -> Result<Tensor> {
        let layout = axis_layout(source.layout(), axis, output)?;
        match (source.dtype(), self.coefficients.dtype()) {
            (DType::F32, DType::F32) => launch::<f32>(source, self, layout, axis).await,
            (DType::F64, DType::F64) => launch::<f64>(source, self, layout, axis).await,
            (DType::U8, DType::I16) => launch::<u8>(source, self, layout, axis).await,
            _ => anyhow::bail!("bicubic coefficient type mismatch"),
        }
    }
}

fn axis_layout(source: &DynLayout, axis: usize, output: usize) -> Result<DynLayout> {
    let mut dims: [usize; 4] = core::array::from_fn(|i| source.dim(i));
    dims[axis] = output;
    Ok(DynLayout::contiguous(&dims)?)
}

fn axis_args<T: BicubicValue>(
    source: &DynLayout,
    layout: &DynLayout,
    axis: usize,
    precision: u32,
    [input, output, offsets, indices, coefficients]: [usize; 5],
) -> BicubicArgs<T, T::Coefficient> {
    BicubicArgs {
        source: Global::new(input as *const T),
        output: Global::new_mut(output as *mut T),
        offsets: Global::new(offsets as *const u64),
        indices: Global::new(indices as *const u64),
        coefficients: Global::new(coefficients as *const T::Coefficient),
        len: layout.numel() as u64,
        dims: core::array::from_fn(|i| layout.dim(i) as u64),
        source_strides: core::array::from_fn(|i| source.stride(i) as u64),
        axis: axis as u32,
        precision,
    }
}

#[cfg(feature = "dynamic")]
fn offer_axis<T: TensorElement + BicubicValue>(
    device: &crate::DynamicDevice,
    source: &DynLayout,
    layout: &DynLayout,
    axis: usize,
    origin: usize,
) -> Result<()>
where
    BicubicArgs<T, T::Coefficient>: clumsy_compute::Entry + clumsy_compute::shader_arg::ShaderArg,
{
    // Check the entry and the destination before allocating tables. Submission
    // binds the actual packed row views and the plan's checked U8 precision.
    crate::execution::dynamic::planned_kernel::<T, _>(
        device,
        &clumsy_kernels::CONV,
        <BicubicArgs<T, T::Coefficient> as clumsy_compute::Entry>::KERNEL,
        axis_args::<T>(source, layout, axis, 0, [origin, 0, 0, 0, 0]),
        &[0, 4, 1, 2, 3],
        layout.numel(),
    )
}

async fn launch<T: TensorElement + BicubicValue>(
    source: &Tensor,
    rows: &Rows,
    layout: DynLayout,
    axis: usize,
) -> Result<Tensor>
where
    BicubicArgs<T, T::Coefficient>: clumsy_compute::Entry,
    T::Coefficient: TensorElement,
{
    let inputs = &[source, &rows.offsets, &rows.indices, &rows.coefficients];
    let entry = <BicubicArgs<T, T::Coefficient> as clumsy_compute::Entry>::KERNEL;
    let bind = |addresses| axis_args::<T>(source.layout(), &layout, axis, rows.precision, addresses);
    let allocation = match source.device() {
        #[cfg(feature = "dynamic")]
        crate::DeviceRef::Dynamic(device) => {
            // SAFETY: all sparse rows are initialized, read-only inputs from
            // this axis plan. Each lane writes its own fresh output element.
            let ([output], _) = unsafe {
                family::launch_dynamic(
                    family::Family::Conv,
                    device,
                    inputs,
                    [(T::DTYPE, &layout)],
                    (T::DTYPE, &[]),
                    |i, o, _| {
                        let args = bind([
                            i[0].dense::<T>()? as usize,
                            o[0].dense::<T>()? as usize,
                            i[1].dense::<u64>()? as usize,
                            i[2].dense::<u64>()? as usize,
                            i[3].dense::<T::Coefficient>()? as usize,
                        ]);
                        Ok(clumsy_compute::Passes::new((entry, args), None))
                    },
                )
                .await?
            };
            output
        }
        _ => crate::execution::conv::launch(
            inputs,
            family::output_bytes(layout.numel(), size_of::<T>())?,
            entry,
            "bicubic axis",
            |p, out| bind([p[0], out, p[1], p[2], p[3]]),
        )?,
    };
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
