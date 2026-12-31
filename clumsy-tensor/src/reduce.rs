//! Tensor binding for the shared reduction family.
use crate::capture::builtin;
use crate::execution::family::{
    self,
    output_bytes,
};
use crate::storage::Allocation;
use crate::{
    DType,
    LayoutError,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_compute::{
    Cast,
    CastImpl,
    TypedKernel,
    memory::Global,
};
use clumsy_kernels::reduce::{
    PreparedReduce,
    ReduceError,
    arguments::{
        ExtremeKernel,
        NormArgs,
        ReduceArgs,
        ReduceKernel,
        RowArgs,
        RowKernel,
    },
    exports,
};
mod max_index;
pub mod normalization;
mod scan;
mod sum_squares;
mod weighted;
#[cfg(any(feature = "cuda", feature = "hip"))]
use anyhow::Context;
pub(crate) use backward::softmax_vjp;

pub use max_index::max_with_index;
pub use sum_squares::{
    sum_squares_f64,
    sum_squares_to_shape,
};
pub use weighted::{
    weighted_mean_to_shape,
    weighted_sum_to_shape,
};

impl Tensor {
    /// Sum over `dims`. `..` selects every axis, `()` selects none, and negative
    /// indices count from the end. `keepdim` retains selected axes at size one.
    /// See [`sum_to_shape`] for arithmetic, empty inputs and device support.
    pub async fn sum(&self, dims: impl crate::Dims, keepdim: bool) -> Result<Self> {
        reduce(self, dims, keepdim, "sum", async |target| {
            sum_to_shape(self, target).await
        })
        .await
    }

    /// Mean over `dims`, with [`Self::sum`]'s axis rules and [`mean_to_shape`]'s empty policy.
    pub async fn mean(&self, dims: impl crate::Dims, keepdim: bool) -> Result<Self> {
        reduce(self, dims, keepdim, "mean", async |target| {
            mean_to_shape(self, target).await
        })
        .await
    }

    /// Minimum over `dims`, with [`Self::sum`]'s axis rules and [`min_to_shape`]'s value rules.
    pub async fn min(&self, dims: impl crate::Dims, keepdim: bool) -> Result<Self> {
        reduce(self, dims, keepdim, "min", async |target| {
            min_to_shape(self, target).await
        })
        .await
    }

    /// Maximum over `dims`, with [`Self::sum`]'s axis rules and [`max_to_shape`]'s value rules.
    pub async fn max(&self, dims: impl crate::Dims, keepdim: bool) -> Result<Self> {
        reduce(self, dims, keepdim, "max", async |target| {
            max_to_shape(self, target).await
        })
        .await
    }

    /// U32 position of a minimum, retaining `axis` with extent one. Uses
    /// `clumsy_compute::math::STRICT_MATH`; see [`extreme_index`] for ties and NaNs.
    pub async fn argmin(&self, axis: impl crate::Dim) -> Result<Self> {
        arg_extreme(self, axis, Extremum::Min).await
    }

    /// U32 position of a maximum along `axis`; see [`Self::argmin`].
    pub async fn argmax(&self, axis: impl crate::Dim) -> Result<Self> {
        arg_extreme(self, axis, Extremum::Max).await
    }

    /// Softmax along `dim`, preserving the shape and dtype. Each row subtracts
    /// its maximum, exponentiates and normalizes. Non-last axes use a packed row
    /// kernel followed by a view restoring axis order; the result may be strided.
    /// F32/F64 and registered decimals support graph derivatives and automatic
    /// Taylor propagation. Decimals use finite arithmetic and widened sums.
    /// BF16 uses F32 forward arithmetic and a first-order VJP using the stored
    /// BF16 probabilities, with products rounded to the cotangent dtype before summation.
    ///
    /// Shader execution supports F32, BF16 and device-enabled F64 when the rows
    /// can be packed on-device and the selected workgroup fits the adapter.
    pub async fn softmax(&self, dim: impl crate::Dim) -> Result<Self> {
        softmax(self, dim).await
    }
}

async fn reduce<D: crate::Dims>(
    input: &Tensor,
    dims: D,
    keepdim: bool,
    op: &'static str,
    apply: impl AsyncFnOnce(&crate::DynLayout) -> Result<Tensor>,
) -> Result<Tensor> {
    // A full reduction targets the scalar directly, including in the captured
    // graph. Explicit axis lists contract in place before dropping the axes.
    if D::ALL_AXES && !keepdim {
        return apply(&crate::DynLayout::contiguous(&[])?).await;
    }
    let axes = dims.to_indexes(input.layout(), op)?;
    let target = input.layout().reduced(axes.as_ref(), true)?;
    if keepdim {
        return apply(&target).await;
    }
    let output = input.layout().reduced(axes.as_ref(), false)?;
    let result = apply(&target).await?;
    if result.layout().dims().eq(output.dims()) {
        return Ok(result);
    }
    result.contiguous().await?.reshape(&output)
}

/// Sum to a right-aligned broadcast-compatible shape. `&[]` gives a scalar.
/// Returns F32/F64, C64/C128 or registered decimal values on the source device.
/// Complex sums reduce both components independently, without autograd or capture.
/// Floating outputs sum in the input dtype using a backend reduction tree. Native
/// full sums, batched F32/F64 columns and F32 rows use specialized schedules.
/// Decimal128/512 use 57/288-digit half-even accumulators and round to 28/144 digits.
/// Empty sums produce positive zero; no numerical-zero shortcut is taken.
/// Shader devices support F32 and, with Float64, F64. Nonempty reductions that keep
/// multiple outputs use an uploaded stride table. Backward broadcasts the incoming gradient.
pub async fn sum_to_shape(input: &Tensor, dims: impl crate::Axes) -> Result<Tensor> {
    let attempt = sum_to_shape_on_owner(input, dims).await;
    crate::execution::or_last_resort(input, attempt, [input], async |[input]| {
        sum_to_shape_on_owner(&input, dims).await
    })
    .await
}
async fn sum_to_shape_on_owner(input: &Tensor, dims: impl crate::Axes) -> Result<Tensor> {
    if !dims.valid() {
        return Err(TensorError::Layout(LayoutError::RankMismatch).into());
    }
    if matches!(input.dtype(), DType::C64 | DType::C128) {
        // Keep the pair axis intact so one ordinary strided reduction handles
        // both components. Neither view allocates a second data buffer.
        let mut target = (0..dims.len()).map(|i| dims.get(i)).collect::<crate::ShapeVec>();
        target.push(2);
        return sum_components(&input.view_as_real()?, target.as_slice())
            .await?
            .view_as_complex();
    }
    sum_components(input, dims).await
}
async fn sum_components(input: &Tensor, dims: impl crate::Axes) -> Result<Tensor> {
    if !matches!(
        input.dtype(),
        DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512
    ) {
        return Err(TensorError::UnsupportedOperation {
            operation: "sum_to_shape",
            dtype: input.dtype(),
        }
        .into());
    }
    if input.layout().dims().eq((0..dims.len()).map(|axis| dims.get(axis))) {
        if crate::capture::is_active() {
            // The literal target may come from another input's shape. Keep
            // the reduction boundary even when this observation skips work.
            let output = input.capture_fresh_alias();
            crate::capture::record(
                || {
                    builtin::SumTo {
                        dims: output.layout().dims().collect(),
                    }
                    .describe()
                },
                &[input],
                &[],
                &output,
            )?;
            return Ok(output);
        }
        return Ok(input.clone());
    }
    let prepared = PreparedReduce::new(input.layout(), dims).map_err(|error| match error {
        ReduceError::Layout(error) => TensorError::Layout(error),
        ReduceError::Shape => TensorError::ShapeMismatch,
    })?;
    let allocation = match input.dtype() {
        #[cfg(feature = "dynamic")]
        DType::F32 | DType::F64 if matches!(input.device(), crate::DeviceRef::Dynamic(_)) => {
            let crate::DeviceRef::Dynamic(device) = input.device() else {
                unreachable!("the guard matched a dynamic device")
            };
            crate::PooledAllocation::unpooled(if input.dtype() == DType::F64 {
                sum_dynamic::<f64>(device, input, &prepared).await?
            } else {
                sum_dynamic::<f32>(device, input, &prepared).await?
            })
        }
        DType::F32 => execute::<f32>(input, &prepared)?,
        DType::F64 => execute::<f64>(input, &prepared)?,
        DType::DECIMAL128 => crate::PooledAllocation::unpooled(launch_decimal(
            input,
            &prepared,
            exports::clumsy_sum_to_decimal128::TYPED,
            "decimal sum_to_shape",
        )?),
        DType::DECIMAL512 => crate::PooledAllocation::unpooled(launch_decimal(
            input,
            &prepared,
            exports::clumsy_sum_to_decimal512::TYPED,
            "decimal sum_to_shape",
        )?),
        _ => unreachable!(),
    };
    let result = Tensor::from_storage(
        // SAFETY: the fresh allocation holds output numel values of input.dtype(); each sum entry (generic, full,
        // column or decimal) writes every output, +0 for empty reductions, inline on CPU or enqueued on
        // the source owner's stream. A dynamic device's empty reduction has the data family's fill write them.
        unsafe { allocation.assume_init(input.dtype()) },
        prepared.into_output_layout(),
        0,
    )?;
    let result = if crate::autograd::recording() && input.requires_grad() {
        crate::autograd::builtin::shape(result, input, crate::autograd::builtin::Shape::SumTo)?
    } else {
        result
    };
    crate::capture::record(
        || {
            builtin::SumTo {
                dims: result.layout().dims().collect(),
            }
            .describe()
        },
        &[input],
        &[],
        &result,
    )?;
    Ok(result)
}

/// [`sum_to_shape`] divided by the reduced element count. Empty reductions
/// yield NaN where floating-point division preserves NaNs (not guaranteed on
/// shaders) and an error for finite-only decimals. Backward follows both operations.
pub async fn mean_to_shape(input: &Tensor, dims: impl crate::Axes) -> Result<Tensor> {
    require_real(input, "mean_to_shape")?;
    let count = prepare(input, dims)?.reduced_len();
    if matches!(input.dtype(), DType::DECIMAL128 | DType::DECIMAL512) && count == 0 {
        return Err(clumsy_compute::DecimalError::DivisionByZero.into());
    }
    let sum = sum_to_shape(input, dims).await?;
    divide_mean(sum, count).await
}

// Shared numerical scaling for ordinary reductions and a vmap logical sample.
// PreparedReduce intentionally reports zero physical work for an empty batch;
// the mapped caller supplies its separately validated logical reduction count.
pub(crate) async fn divide_mean(sum: Tensor, count: usize) -> Result<Tensor> {
    if matches!(sum.dtype(), DType::DECIMAL128 | DType::DECIMAL512) && count == 0 {
        return Err(clumsy_compute::DecimalError::DivisionByZero.into());
    }
    match sum.dtype() {
        DType::F32 => sum.div_scalar(count as f32).await,
        DType::F64 => sum.div_scalar(count as f64).await,
        DType::DECIMAL128 => {
            sum.div_scalar(clumsy_compute::BigDecimal::<3>::from(clumsy_compute::BigInteger::from(
                count as u128,
            )))
            .await
        }
        DType::DECIMAL512 => {
            sum.div_scalar(clumsy_compute::BigDecimal::<15>::from(
                clumsy_compute::BigInteger::from(count as u128),
            ))
            .await
        }
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "mean_to_shape",
            dtype,
        }
        .into()),
    }
}

/// Indexed sums retain the logical order of `PreparedReduce`. A full sum
/// instead carries its axes inline and folds the partials of a large input
/// in a second launch.
#[cfg(feature = "dynamic")]
enum DynamicSum {
    Fill,
    Indexed,
    Full(clumsy_kernels::reduce::FullSumInlinePlan),
}

#[cfg(feature = "dynamic")]
fn sum_plan<T: ReduceKernel>(
    device: &crate::DynamicDevice,
    source: &crate::DynLayout,
    prepared: &PreparedReduce,
) -> Result<DynamicSum> {
    use crate::execution::dynamic::unsupported;

    if prepared.reduced_len() == 0 {
        return Ok(DynamicSum::Fill);
    }
    if prepared.output_layout().numel() != 1 {
        let axes = prepared.metadata();
        if source.numel() > i32::MAX as usize
            || size_of_val(axes) > i32::MAX as usize
            || axes.iter().any(|&word| word > u32::MAX as u64)
        {
            return Err(unsupported(device, "axis sum outside shader index limits"));
        }
        return Ok(DynamicSum::Indexed);
    }
    let entry = T::FULL_SUM_INLINE;
    // The shader fixes the workgroup size; the sum packet can use a smaller prefix.
    let shaders =
        clumsy_kernels::catalogue::with_variant(&clumsy_kernels::REDUCE, device.erased().backend(), |_, variant| {
            variant.and_then(clumsy_kernels::Variant::shaders)
        });
    let workgroup_size = shaders
        .and_then(|shaders| shaders.entries.iter().find(|shader| shader.name == entry.name()))
        .map(|shader| shader.workgroup)
        .ok_or_else(|| unsupported(device, "sum without a published shader entry"))?;
    prepared
        .full_sum_inline_plan(workgroup_size)
        .map(DynamicSum::Full)
        .ok_or_else(|| unsupported(device, "full sum outside inline shader index limits"))
}

/// Check an F32 broadcast adjoint before its fresh, zero-origin source exists.
#[cfg(feature = "dynamic")]
pub(crate) fn sum_to_offered(
    device: &crate::DynamicDevice,
    source: &crate::DynLayout,
    target: &crate::DynLayout,
) -> Result<()> {
    use crate::execution::dynamic::planned_kernel;
    use clumsy_kernels::REDUCE;
    use core::ptr::{
        null,
        null_mut,
    };

    if source.dims().eq(target.dims()) || target.is_empty() {
        return Ok(());
    }
    let prepared = PreparedReduce::new(source, target)?;
    match sum_plan::<f32>(device, source, &prepared)? {
        DynamicSum::Fill => {
            let args = clumsy_kernels::data::arguments::FillArgs::new(null_mut(), target.numel(), 0f32);
            // Even an empty batch can expand a scalar view into a large, dense dW.
            planned_kernel::<f32, _>(device, &crate::data::DATA, args.kernel(), args, &[0], target.numel())
        }
        DynamicSum::Indexed => {
            // Packet order: source, output, axes. Bind both inputs before the output.
            let args = prepared.bind::<f32, f32>(null(), null_mut()).with_metadata(null());
            planned_kernel::<f32, _>(device, &REDUCE, args.kernel(), args, &[0, 2, 1], target.numel())
        }
        DynamicSum::Full(plan) => {
            let entry = <f32 as ReduceKernel>::FULL_SUM_INLINE;
            planned_kernel::<f32, _>(
                device,
                &REDUCE,
                entry,
                plan.first(null(), null_mut()),
                &[0, 1],
                plan.partials().max(1),
            )?;
            if plan.partials() != 0 {
                planned_kernel::<f32, _>(device, &REDUCE, entry, plan.second(null(), null_mut()), &[0, 1], 1)?;
            }
            Ok(())
        }
    }
}

#[cfg(feature = "dynamic")]
async fn sum_dynamic<T>(device: &crate::DynamicDevice, source: &Tensor, prepared: &PreparedReduce) -> Result<Allocation>
where
    T: TensorElement + ReduceKernel + clumsy_compute::FloatConstants + clumsy_kernels::data::arguments::StoredWord,
{
    let output = prepared.output_layout();
    let plan = match sum_plan::<T>(device, source.layout(), prepared)? {
        DynamicSum::Fill => return crate::data::filled_dynamic(device, output, T::ZERO).await,
        DynamicSum::Indexed => {
            // SAFETY: PreparedReduce derives the ranks, extents and strides from
            // this validated source. Each retained coordinate owns one output.
            return unsafe {
                family::launch_dense(
                    family::Family::Reduce,
                    source,
                    output,
                    prepared.metadata(),
                    T::KERNEL,
                    "sum_to_shape",
                    |input, out, axes| prepared.bind(input, out).with_metadata(axes),
                )
                .await
            };
        }
        DynamicSum::Full(plan) => plan,
    };
    let entry = T::FULL_SUM_INLINE;
    let first = if plan.partials() == 0 {
        output.clone()
    } else {
        crate::DynLayout::contiguous(&[plan.partials()])?
    };
    // SAFETY: the plan describes this source and writes either the complete
    // result or one value for each part of the first pass.
    let written = unsafe {
        family::launch_dense(
            family::Family::Reduce,
            source,
            &first,
            &[],
            entry,
            "sum_all",
            |input, out, _| plan.first(input, out),
        )
        .await?
    };
    if plan.partials() == 0 {
        return Ok(written);
    }
    // SAFETY: the first pass initialized every partial.
    let partials = Tensor::from_storage(unsafe { Storage::initialized(T::DTYPE, written) }, first, 0)?;
    // SAFETY: the second pass folds exactly those partials into one value.
    unsafe {
        family::launch_dense(
            family::Family::Reduce,
            &partials,
            output,
            &[],
            entry,
            "sum_all",
            |input, out, _| plan.second(input, out),
        )
        .await
    }
}

fn execute<T: TensorElement + ReduceKernel>(
    source: &Tensor,
    prepared: &PreparedReduce,
) -> Result<crate::PooledAllocation> {
    let bytes = prepared
        .output_layout()
        .numel()
        .checked_mul(size_of::<T>())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(TensorError::Layout(LayoutError::ArithmeticOverflow))?;
    let mut output = crate::pool::allocate(bytes, source.device())?;
    let input = source.storage().read()?;
    match &*input {
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(_) => Err(TensorError::UnsupportedBackend { operation: "reduction" }.into()),
        Allocation::Cpu(input) => {
            let raw = output.cpu_mut()?;
            let args = prepared.bind(
                input.as_ptr().cast::<T>().wrapping_add(source.start_offset()),
                raw.as_mut_ptr().cast::<T>(),
            );
            // SAFETY: `args` carries PreparedReduce metadata built from source.layout(), whose offsets from the
            // element origin Tensor::validate bounded inside this dtype-aligned, initialized allocation (held by
            // `input`); the fresh scalar-aligned output owns len T values, disjoint from source and metadata.
            unsafe {
                args.dispatch();
            }
            Ok(output)
        }
        #[cfg(feature = "cuda")]
        Allocation::Cuda(input) => {
            use clumsy_kernels::cuda::UseGuard;
            let device = &input.device;
            if bytes == 0 {
                return Ok(output);
            }
            device.context().bind_to_thread()?;
            let full = prepared.full_sum_plan(device.gpu());
            let column = prepared.column_sum_plan::<T>(device.gpu());
            let axes = if column.is_some() {
                &[][..]
            } else {
                full.as_ref().map_or(prepared.metadata(), |plan| plan.metadata())
            };
            let metadata = if axes.is_empty() {
                None
            } else {
                Some(crate::pool::upload_metadata(axes, source.device()).context("upload reduction metadata")?)
            };
            let scratch_len =
                column.map_or_else(|| full.map_or(0, |plan| plan.scratch_len()), |plan| plan.scratch_len());
            let mut scratch = if scratch_len == 0 {
                None
            } else {
                Some(crate::CudaAllocation::new(scratch_len * size_of::<T>(), device)?)
            };
            {
                let (source_address, _input_guard) = input.read();
                let (destination, _output_guard) = output.cuda_mut()?.write();
                let (axes, _axes_guard) = match &metadata {
                    Some(data) => data.cuda()?.read(),
                    None => (0, UseGuard::empty()),
                };
                let source = (source_address + (source.start_offset() * size_of::<T>()) as u64) as *const T;
                if let Some(plan) = full {
                    let (temporary, _scratch_guard) = match &mut scratch {
                        Some(data) => data.write(),
                        None => (0, UseGuard::empty()),
                    };
                    let passes = plan.bind(source, destination as *mut T, axes as *const u64, temporary as *mut T);
                    // SAFETY: FullSumPlan's len and axes come from the validated source layout and are uploaded
                    // to `device`; with parts > 1, `scratch` holds the parts slots the first pass fills before
                    // the second folds them. Every address belongs to `device`; guards live through enqueue.
                    unsafe {
                        for args in passes {
                            device.launch(&clumsy_kernels::REDUCE, &T::FULL_SUM, &args, &())?;
                        }
                    }
                } else if let Some(plan) = column {
                    let (temporary, _scratch_guard) = match &mut scratch {
                        Some(data) => data.write(),
                        None => (0, UseGuard::empty()),
                    };
                    let passes = plan.bind(source, destination as *mut T, temporary as *mut T);
                    // SAFETY: ColumnSumPlan derives rows, columns and strides from the validated source layout and
                    // bind checked vector alignment of `source`; `scratch` holds scratch_len partial slots for any
                    // vector width and the output owns every column. Guards live through enqueue on `device`.
                    unsafe {
                        for args in passes {
                            device.launch(&clumsy_kernels::REDUCE, &T::COLUMN_SUM, &args, &())?;
                        }
                    }
                } else {
                    let args = prepared
                        .bind(source, destination as *mut T)
                        .with_metadata(axes as *const u64);
                    // SAFETY: `args` carries PreparedReduce's dims and strides for the validated source layout,
                    // with that metadata uploaded to `device`; the fresh output owns len T values, and every
                    // guard lives through enqueue on the device stream.
                    unsafe {
                        device.launch(&clumsy_kernels::REDUCE, &args.kernel(), &args, &())?;
                    }
                }
            }
            device.context().check_err()?;
            Ok(output)
        }
        #[cfg(feature = "hip")]
        Allocation::Hip(input) => {
            use clumsy_kernels::hip::UseGuard;
            let device = &input.device;
            if bytes == 0 {
                return Ok(output);
            }
            device.context().bind_to_thread()?;
            let full = prepared.full_sum_plan(device.gpu());
            let column = prepared.column_sum_plan::<T>(device.gpu());
            let axes = if column.is_some() {
                &[][..]
            } else {
                full.as_ref().map_or(prepared.metadata(), |plan| plan.metadata())
            };
            let metadata = if axes.is_empty() {
                None
            } else {
                Some(crate::pool::upload_metadata(axes, source.device()).context("upload reduction metadata")?)
            };
            let scratch_len =
                column.map_or_else(|| full.map_or(0, |plan| plan.scratch_len()), |plan| plan.scratch_len());
            let mut scratch = if scratch_len == 0 {
                None
            } else {
                Some(crate::HipAllocation::new(scratch_len * size_of::<T>(), device)?)
            };
            {
                let (source_address, _input_guard) = input.read();
                let (destination, _output_guard) = output.hip_mut()?.write();
                let (axes, _axes_guard) = match &metadata {
                    Some(data) => data.hip()?.read(),
                    None => (0, UseGuard::empty()),
                };
                let source = (source_address + (source.start_offset() * size_of::<T>()) as u64) as *const T;
                if let Some(plan) = full {
                    let (temporary, _scratch_guard) = match &mut scratch {
                        Some(data) => data.write(),
                        None => (0, UseGuard::empty()),
                    };
                    let passes = plan.bind(source, destination as *mut T, axes as *const u64, temporary as *mut T);
                    // SAFETY: FullSumPlan's len and axes come from the validated source layout and are uploaded
                    // to `device`; with parts > 1, `scratch` holds the parts slots the first pass fills before
                    // the second folds them. Every address belongs to `device`; guards live through enqueue.
                    unsafe {
                        for args in passes {
                            device.launch(&clumsy_kernels::REDUCE, &T::FULL_SUM, &args, &())?;
                        }
                    }
                } else if let Some(plan) = column {
                    let (temporary, _scratch_guard) = match &mut scratch {
                        Some(data) => data.write(),
                        None => (0, UseGuard::empty()),
                    };
                    let passes = plan.bind(source, destination as *mut T, temporary as *mut T);
                    // SAFETY: ColumnSumPlan derives rows, columns and strides from the validated source layout and
                    // bind checked vector alignment of `source`; `scratch` holds scratch_len partial slots for any
                    // vector width and the output owns every column. Guards live through enqueue on `device`.
                    unsafe {
                        for args in passes {
                            device.launch(&clumsy_kernels::REDUCE, &T::COLUMN_SUM, &args, &())?;
                        }
                    }
                } else {
                    let args = prepared
                        .bind(source, destination as *mut T)
                        .with_metadata(axes as *const u64);
                    // SAFETY: `args` carries PreparedReduce's dims and strides for the validated source layout,
                    // with that metadata uploaded to `device`; the fresh output owns len T values, and every
                    // guard lives through enqueue on the device stream.
                    unsafe {
                        device.launch(&clumsy_kernels::REDUCE, &args.kernel(), &args, &())?;
                    }
                }
            }
            device.context().check_err()?;
            Ok(output)
        }
    }
}

/// Minimum over the contracted axes, with [`sum_to_shape`]'s shape rules.
/// F32/F64 use positive infinity for an empty bucket and propagate NaNs.
/// Signed-zero bits and NaN payloads may depend on the backend's schedule.
/// CPU DECIMAL128/512 select a stored value without rounding. An empty bucket
/// returns [`clumsy_compute::DecimalError::Domain`]; an empty output is valid.
/// Backward shares the cotangent among equal winners; a NaN output has no
/// equal winners and produces NaN input gradients.
pub async fn min_to_shape(input: &Tensor, dims: impl crate::Axes) -> Result<Tensor> {
    extreme(input, dims, false).await
}

/// Maximum with [`min_to_shape`]'s rules, except the F32/F64 empty identity
/// is negative infinity.
pub async fn max_to_shape(input: &Tensor, dims: impl crate::Axes) -> Result<Tensor> {
    extreme(input, dims, true).await
}

async fn extreme(input: &Tensor, dims: impl crate::Axes, maximum: bool) -> Result<Tensor> {
    let attempt = extreme_on_owner(input, dims, maximum).await;
    crate::execution::or_last_resort(input, attempt, [input], async |[value]| {
        extreme_on_owner(&value, dims, maximum).await
    })
    .await
}

async fn extreme_on_owner(input: &Tensor, dims: impl crate::Axes, maximum: bool) -> Result<Tensor> {
    let operation = if maximum { "max_to_shape" } else { "min_to_shape" };
    require_real(input, operation)?;
    family::track_values(&[input], operation)?;
    let prepared = prepare(input, dims)?;
    if matches!(input.dtype(), DType::DECIMAL128 | DType::DECIMAL512)
        && prepared.output_layout().numel() != 0
        && prepared.reduced_len() == 0
    {
        return Err(clumsy_compute::DecimalError::Domain.into());
    }
    let allocation = match input.dtype() {
        #[cfg(feature = "dynamic")]
        DType::F32 if matches!(input.device(), crate::DeviceRef::Dynamic(_)) => {
            dynamic_extreme::<f32>(input, &prepared, maximum, false, clumsy_compute::math::STRICT_MATH).await?
        }
        #[cfg(feature = "dynamic")]
        DType::F64 if matches!(input.device(), crate::DeviceRef::Dynamic(_)) => {
            dynamic_extreme::<f64>(input, &prepared, maximum, false, clumsy_compute::math::STRICT_MATH).await?
        }
        DType::F32 => launch_extreme::<f32>(input, &prepared, maximum, false, true, operation)?,
        DType::F64 => launch_extreme::<f64>(input, &prepared, maximum, false, true, operation)?,
        DType::DECIMAL128 => launch_decimal(
            input,
            &prepared,
            if maximum {
                exports::clumsy_max_to_decimal128::TYPED
            } else {
                exports::clumsy_min_to_decimal128::TYPED
            },
            operation,
        )?,
        DType::DECIMAL512 => launch_decimal(
            input,
            &prepared,
            if maximum {
                exports::clumsy_max_to_decimal512::TYPED
            } else {
                exports::clumsy_min_to_decimal512::TYPED
            },
            operation,
        )?,
        _ => unreachable!(),
    };
    let result = Tensor::from_storage(
        // SAFETY: every output gets a selected value or an IEEE empty identity;
        // Decimal buckets were checked above. Any second pass follows its partials
        // in order on the source owner's stream.
        unsafe { Storage::initialized(input.dtype(), allocation) },
        prepared.into_output_layout(),
        0,
    )?;
    let result = if crate::autograd::recording() && input.requires_grad() {
        backward::record_extreme(result, input)?
    } else {
        result
    };
    crate::capture::record(
        || {
            let dims = result.layout().dims().collect();
            if maximum {
                builtin::MaxTo { dims }.describe()
            } else {
                builtin::MinTo { dims }.describe()
            }
        },
        &[input],
        &[],
        &result,
    )?;
    Ok(result)
}

/// Which value to locate with [`extreme_index`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Extremum {
    Min,
    Max,
}

impl Extremum {
    fn operation(self) -> &'static str {
        match self {
            Self::Min => "argmin",
            Self::Max => "argmax",
        }
    }
}

async fn arg_extreme(input: &Tensor, axis: impl crate::Dim, which: Extremum) -> Result<Tensor> {
    let axis = axis.to_index(input.layout(), which.operation())?;
    let strict = clumsy_compute::math::STRICT_MATH;
    let attempt = extreme_index_on_owner(input, axis, which, strict).await;
    crate::execution::or_last_resort(input, attempt, [input], async |[value]| {
        extreme_index_on_owner(&value, axis, which, strict).await
    })
    .await
}

/// Like [`extreme_index`], including its explicit tie and NaN policy, but also
/// permits asynchronous providers. Never transfers the reduction to another owner.
pub async fn extreme_index_on_owner(
    input: &Tensor,
    axis: impl crate::Dim,
    which: Extremum,
    strict: bool,
) -> Result<Tensor> {
    #[cfg(feature = "dynamic")]
    if matches!(input.device(), crate::DeviceRef::Dynamic(_))
        && matches!(input.dtype(), DType::F32 | DType::F64 | DType::BF16)
    {
        let axis = axis.to_index(input.layout(), which.operation())?;
        let prepared = index_plan(input, axis, which.operation())?;
        let maximum = which == Extremum::Max;
        let allocation = match input.dtype() {
            DType::F32 => dynamic_extreme::<f32>(input, &prepared, maximum, true, strict).await?,
            DType::F64 => dynamic_extreme::<f64>(input, &prepared, maximum, true, strict).await?,
            DType::BF16 => dynamic_extreme::<crate::BF16>(input, &prepared, maximum, true, strict).await?,
            _ => unreachable!(),
        };
        return index_result(input, axis, maximum, strict, prepared, allocation);
    }
    extreme_index(input, axis, which, strict)
}

fn index_plan(input: &Tensor, axis: usize, operation: &'static str) -> Result<PreparedReduce> {
    if input.dtype() == DType::BF16 {
        input.storage().require_dense(operation)?;
    } else {
        require_real(input, operation)?;
    }
    let dims = input.layout().reduced(&[axis], true)?;
    let prepared = prepare(input, &dims)?;
    if prepared.reduced_len() > u32::MAX as usize {
        return Err(TensorError::Layout(LayoutError::ArithmeticOverflow).into());
    }
    Ok(prepared)
}

/// U32 index of an extremum along `axis`, retaining that axis with extent one.
/// Strict mode selects the lowest logical index on ties and the first NaN
/// over other values. Relaxed mode
/// permits any tied extremum on NaN-free inputs; NaN selection is unspecified.
/// Nonempty reductions return an in-bounds index; empty axes report zero.
/// CPU DECIMAL128/512 compare stored values and select the first tie in either mode.
/// Indices are untracked. This explicit flag overrides the strict-math default.
/// On dynamic devices use [`extreme_index_on_owner`] or the async [`Tensor::argmin`] and [`Tensor::argmax`].
pub fn extreme_index(input: &Tensor, axis: impl crate::Dim, which: Extremum, strict: bool) -> Result<Tensor> {
    let operation = which.operation();
    let maximum = which == Extremum::Max;
    let axis = axis.to_index(input.layout(), operation)?;
    let prepared = index_plan(input, axis, operation)?;
    let allocation = match input.dtype() {
        DType::F32 => launch_extreme::<f32>(input, &prepared, maximum, true, strict, operation)?,
        DType::F64 => launch_extreme::<f64>(input, &prepared, maximum, true, strict, operation)?,
        DType::BF16 => launch_extreme::<clumsy_compute::BF16>(input, &prepared, maximum, true, strict, operation)?,
        DType::DECIMAL128 => launch_decimal(
            input,
            &prepared,
            if maximum {
                exports::clumsy_argmax_decimal128::TYPED
            } else {
                exports::clumsy_argmin_decimal128::TYPED
            },
            operation,
        )?,
        DType::DECIMAL512 => launch_decimal(
            input,
            &prepared,
            if maximum {
                exports::clumsy_argmax_decimal512::TYPED
            } else {
                exports::clumsy_argmin_decimal512::TYPED
            },
            operation,
        )?,
        _ => unreachable!(),
    };
    index_result(input, axis, maximum, strict, prepared, allocation)
}

fn index_result(
    input: &Tensor,
    axis: usize,
    maximum: bool,
    strict: bool,
    prepared: PreparedReduce,
    allocation: Allocation,
) -> Result<Tensor> {
    let result = Tensor::from_storage(
        // SAFETY: both index launches initialize the entire fresh U32
        // output on its owner, including zero for an empty axis.
        unsafe { Storage::initialized(DType::U32, allocation) },
        prepared.into_output_layout(),
        0,
    )?;
    crate::capture::record(
        || {
            if maximum {
                builtin::ArgMax { axis, strict }.describe()
            } else {
                builtin::ArgMin { axis, strict }.describe()
            }
        },
        &[input],
        &[],
        &result,
    )?;
    Ok(result)
}

async fn softmax(input: &Tensor, dim: impl crate::Dim) -> Result<Tensor> {
    let dim = dim.to_index(input.layout(), "softmax")?;
    let rows = input.movedim(dim, crate::D::Minus1)?;
    let attempt = softmax_rows(&rows).await;
    crate::execution::or_last_resort(&rows, attempt, [&rows], async |[value]| softmax_rows(&value).await)
        .await?
        .movedim(crate::D::Minus1, dim)
}

async fn softmax_rows(input: &Tensor) -> Result<Tensor> {
    if input.dtype() != DType::BF16 {
        require_real(input, "softmax")?;
    }
    if input.layout().rank() == 0 {
        return Err(TensorError::Layout(LayoutError::RankMismatch).into());
    }
    // Check the original operand before packing rows or widening BF16.
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = input.device()
        && (!matches!(input.dtype(), DType::F32 | DType::F64 | DType::BF16) || input.numel() > i32::MAX as usize)
    {
        return Err(crate::execution::dynamic::unsupported(
            device,
            "shader softmax requires F32, F64 or BF16 and fewer than 2^31 values",
        ));
    }
    if input.dtype() == DType::BF16 {
        let source = input.contiguous().await?;
        return crate::capture::opaque(
            || builtin::Softmax {}.describe(source.dtype()),
            core::slice::from_ref(&source),
            backward::bf16_softmax_rows(&source),
        )
        .await;
    }
    family::track_values(&[input], "softmax")?;
    let source = input.contiguous().await?;
    let (rows, cols) = rows_and_cols(&source);
    let result = if matches!(input.dtype(), DType::DECIMAL128 | DType::DECIMAL512) {
        decimal_softmax(&source, rows, cols).await?
    } else {
        match input.dtype() {
            DType::F32 => real_softmax::<f32>(&source, rows, cols).await?,
            DType::F64 => real_softmax::<f64>(&source, rows, cols).await?,
            _ => unreachable!(),
        }
    };
    let result = if crate::autograd::recording() && source.requires_grad() {
        backward::record_softmax(result, &source)?
    } else {
        result
    };
    crate::capture::record(
        || builtin::Softmax {}.describe(source.dtype()),
        &[&source],
        &[],
        &result,
    )?;
    Ok(result)
}

fn require_real(tensor: &Tensor, operation: &'static str) -> Result<()> {
    tensor.storage().require_dense(operation)?;
    if matches!(
        tensor.dtype(),
        DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512
    ) {
        Ok(())
    } else {
        Err(TensorError::UnsupportedOperation {
            operation,
            dtype: tensor.dtype(),
        }
        .into())
    }
}

#[path = "reduce/backward.rs"]
mod backward;
fn prepare(tensor: &Tensor, dims: impl crate::Axes) -> Result<PreparedReduce> {
    PreparedReduce::new(tensor.layout(), dims).map_err(|error| match error {
        ReduceError::Layout(error) => TensorError::Layout(error).into(),
        ReduceError::Shape => TensorError::ShapeMismatch.into(),
    })
}
/// A dense tensor as rows of its last dimension; no rows when that dimension is empty.
fn rows_and_cols(dense: &Tensor) -> (usize, usize) {
    let cols = dense.layout().dim(dense.layout().rank() - 1);
    (dense.numel().checked_div(cols).unwrap_or(0), cols)
}

/// # Safety
/// Bind initialized dense operands of the entry's declared extents and a
/// disjoint output which the entry fully initializes with `shape` values.
pub(crate) async unsafe fn row_output<T: TensorElement, A>(
    inputs: &[&Tensor],
    shape: &[usize],
    entry: TypedKernel<A>,
    bind: impl FnOnce(&[crate::operation::kernel::Input<'_>], *mut T) -> Result<A>,
) -> Result<Tensor> {
    use crate::operation::kernel::Kernel;

    let owner = inputs[0].device().to_owned();
    let output = crate::ValueSpec::dense::<T>(shape, owner.clone())?;
    let kernel = Kernel::new(&owner, &clumsy_kernels::REDUCE, &entry);
    // SAFETY: the caller supplies the packet and full-write guarantees above.
    let [result] = unsafe {
        kernel
            .allocate(inputs, [output], &[], &(), |i, o, _| bind(i, o[0].dense::<T>()?))
            .await?
    };
    Ok(result)
}

#[cfg(feature = "dynamic")]
#[allow(clippy::await_holding_refcell_ref)] // Protect the source during table upload and submission.
async fn dynamic_extreme<T>(
    source: &Tensor,
    prepared: &PreparedReduce,
    maximum: bool,
    index: bool,
    strict: bool,
) -> Result<Allocation>
where
    T: TensorElement + ExtremeKernel + clumsy_compute::IeeeFloat + clumsy_kernels::data::arguments::StoredWord,
{
    use crate::execution::dynamic::unsupported;
    use crate::operation::kernel::{
        Input,
        Kernel,
        Output,
        Scratch,
        offer_family,
    };

    let crate::DeviceRef::Dynamic(device) = source.device() else {
        return Err(TensorError::BackendMismatch.into());
    };
    let output = prepared.output_layout();
    let dtype = if index { DType::U32 } else { T::DTYPE };
    let bytes = output_bytes(output.numel(), dtype.size_in_bytes())?;
    if bytes > i32::MAX as usize || source.numel() > i32::MAX as usize {
        return Err(unsupported(device, "extrema outside shader index limits"));
    }
    let _read = source.storage().read()?;
    if prepared.reduced_len() == 0 {
        return if index {
            crate::data::filled_dynamic(device, output, 0u32).await
        } else {
            let identity = if maximum { T::NEG_INFINITY } else { T::INFINITY };
            crate::data::filled_dynamic(device, output, identity).await
        };
    }
    let plan = prepared.shader_extreme_plan::<T>(index)?;
    let metadata = plan.metadata();
    if source.byte_span()?.end > i32::MAX as usize
        || size_of_val(metadata) > i32::MAX as usize
        || metadata.iter().any(|&word| word > u32::MAX as u64)
    {
        return Err(unsupported(device, "extrema outside shader index limits"));
    }
    // Every packet slot names a distinct binding, even for unused partials
    // in the single pass and an empty table for a scalar.
    let metadata = if metadata.is_empty() { &[0][..] } else { metadata };
    let scratch = &[size_of::<u32>()];
    let entry = plan.kernel(maximum, strict);
    let bind = |inputs: &[Input<'_>], outputs: &[Output<'_>], scratch: &[Scratch]| {
        let out = if index {
            outputs[0].dense::<u32>()?.cast::<u8>()
        } else {
            outputs[0].dense::<T>()?.cast::<u8>()
        };
        let passes = plan.bind(
            inputs[0].dense::<T>()?,
            out,
            inputs[1].dense::<u64>()?,
            scratch[0].pointer::<u8>()?,
            maximum,
            strict,
        );
        anyhow::ensure!(passes.second().is_none(), "shader extrema require one pass");
        Ok(passes.first().1)
    };
    let owner = source.device().to_owned();
    let destination = crate::ValueSpec {
        layout: output.clone(),
        offset: 0,
        format: crate::StorageFormat::Dense(dtype),
        dtype,
        owner: owner.clone(),
    };
    let shape = &[metadata.len()];
    let host = Tensor::from_slice(metadata, shape)?;
    offer_family(
        &Kernel::new(&owner, &clumsy_kernels::REDUCE, &entry),
        device,
        &[source, &host],
        &[destination],
        scratch,
        bind,
    )?;
    let axes = Tensor::from_slice_on(metadata, shape, &owner).await?;
    // SAFETY: the plan describes this validated source. Its scalar tiles
    // initialize every value or U32 index without touching partial storage.
    let ([result], _) = unsafe {
        family::launch_dynamic(
            family::Family::Reduce,
            device,
            &[source, &axes],
            [(dtype, output)],
            (DType::U8, scratch),
            |inputs, outputs, scratch| {
                Ok(clumsy_compute::Passes::new(
                    (entry, bind(inputs, outputs, scratch)?),
                    None,
                ))
            },
        )
        .await?
    };
    Ok(result)
}

fn launch_decimal<T: TensorElement, O: TensorElement>(
    source: &Tensor,
    prepared: &PreparedReduce,
    kernel: TypedKernel<ReduceArgs<T, O>>,
    operation: &'static str,
) -> Result<Allocation> {
    family::launch(
        family::Family::Reduce,
        &[source],
        output_bytes(prepared.output_layout().numel(), size_of::<O>())?,
        prepared.metadata(),
        kernel,
        operation,
        |p, out, axes| {
            prepared
                .bind(p[0] as *const T, out as *mut O)
                .with_metadata(axes as *const u64)
        },
    )
}

fn launch_extreme<T: TensorElement + ExtremeKernel>(
    source: &Tensor,
    prepared: &PreparedReduce,
    maximum: bool,
    index: bool,
    strict: bool,
    operation: &'static str,
) -> Result<Allocation> {
    let device = source.device();
    let gpu = match &device {
        #[cfg(feature = "cuda")]
        crate::DeviceRef::Cuda(device) => Some(device.gpu()),
        #[cfg(feature = "hip")]
        crate::DeviceRef::Hip(device) => Some(device.gpu()),
        _ => None,
    };
    let plan = prepared.extreme_plan::<T>(gpu, index)?;
    let bytes = output_bytes(
        prepared.output_layout().numel(),
        if index { size_of::<u32>() } else { size_of::<T>() },
    )?;
    family::launch_dispatches(
        family::Family::Reduce,
        &[source],
        bytes,
        plan.metadata(),
        plan.scratch_bytes(),
        operation,
        |p, out, axes, scratch| {
            Ok(plan.bind(
                p[0] as *const T,
                out as *mut u8,
                axes as *const u64,
                scratch as *mut u8,
                maximum,
                strict,
            ))
        },
    )
}
async fn real_softmax<T: TensorElement + RowKernel>(source: &Tensor, rows: usize, cols: usize) -> Result<Tensor> {
    // SAFETY: the caller packed rows*cols contiguous values of T. The selected
    // specialization covers this width and writes the same number of values.
    let allocation = unsafe {
        family::launch_dense(
            family::Family::Reduce,
            source,
            source.layout(),
            &[],
            T::softmax(cols),
            "softmax",
            |input, output, _| RowArgs {
                source: Global::new(input),
                output: Global::new_mut(output),
                rows: rows as u64,
                cols: cols as u64,
            },
        )
        .await?
    };
    // SAFETY: the row kernel fills this fresh allocation with rows*cols values of T.
    Tensor::from_storage(
        unsafe { Storage::initialized(T::DTYPE, allocation) },
        source.layout().clone(),
        0,
    )
}
async fn decimal_softmax(source: &Tensor, rows: usize, cols: usize) -> Result<Tensor> {
    // The public operation records the smooth softmax rule, not the stabilizing
    // maximum or a second graph through the numerical forward implementation.
    let source = source.detach();
    if source.numel() == 0 {
        return Ok(source);
    }
    fn maximum<T: TensorElement>(
        source: &Tensor,
        rows: usize,
        cols: usize,
        kernel: TypedKernel<RowArgs<T>>,
    ) -> Result<Allocation> {
        family::launch(
            family::Family::Reduce,
            &[source],
            output_bytes(rows, size_of::<T>())?,
            &[],
            kernel,
            "decimal softmax row max",
            |p, out, _| RowArgs {
                source: Global::new(p[0] as *const T),
                output: Global::new_mut(out as *mut T),
                rows: rows as u64,
                cols: cols as u64,
            },
        )
    }
    let allocation = match source.dtype() {
        DType::DECIMAL128 => maximum(
            &source,
            rows,
            cols,
            clumsy_kernels::reduce::exports::clumsy_row_max_decimal128::TYPED,
        )?,
        DType::DECIMAL512 => maximum(
            &source,
            rows,
            cols,
            clumsy_kernels::reduce::exports::clumsy_row_max_decimal512::TYPED,
        )?,
        _ => unreachable!(),
    };
    let mut shape = source.layout().dims().collect::<Vec<_>>();
    *shape.last_mut().expect("validated row rank") = 1;
    let maximum = Tensor::from_storage(
        // SAFETY: source.numel() != 0 here, so rows and cols are nonzero and the decimal row_max entry
        // generates all rows outputs of this fresh allocation, inline on CPU or enqueued on the source
        // owner's stream.
        unsafe { Storage::initialized(source.dtype(), allocation) },
        crate::DynLayout::contiguous(&shape)?,
        0,
    )?;
    let exponentials = source.sub(&maximum).await?.exp().await?;
    exponentials
        .div(&crate::reduce::sum_to_shape(&exponentials, &shape).await?)
        .await
}

#[cfg(feature = "dynamic")]
async fn rms_workgroup<T: TensorElement, A: Copy>(
    device: &crate::DynamicDevice,
    source: &Tensor,
    weight: &Tensor,
    layout: &crate::DynLayout,
    eps: A,
    entry: TypedKernel<clumsy_kernels::reduce::arguments::RmsNormArgs<T, A>>,
) -> Result<Option<Allocation>> {
    let (rows, cols) = rows_and_cols(source);
    let packet = |source, weight, output| clumsy_kernels::reduce::arguments::RmsNormArgs {
        source: Global::new(source),
        weight: Global::new(weight),
        output: Global::new_mut(output),
        rows: rows as u64,
        cols: cols as u64,
        eps,
    };
    if !entry
        .admission()
        .is_some_and(|admit| admit(&packet(core::ptr::null(), core::ptr::null(), core::ptr::null_mut())).is_ok())
    {
        return Ok(None);
    }
    // SAFETY: packed rows and one weight per column; the workgroup writes
    // every value of every row into the fresh output.
    let result = unsafe {
        family::launch_dynamic(
            family::Family::Reduce,
            device,
            &[source, weight],
            [(T::DTYPE, layout)],
            (DType::U8, &[]),
            |i, o, _| {
                let args = packet(i[0].dense::<T>()?, i[1].dense::<T>()?, o[0].dense::<T>()?);
                Ok(clumsy_compute::Passes::new((entry, args), None))
            },
        )
        .await
    };
    let owner = source.device().to_owned();
    match result {
        Ok(([output], _)) => Ok(Some(output)),
        Err(error)
            if crate::operation::kernel::Kernel::new(&owner, &clumsy_kernels::REDUCE, &entry).unavailable(&error) =>
        {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[cfg(feature = "dynamic")]
async fn rms_rows<T: TensorElement, A: Copy>(
    device: &crate::DynamicDevice,
    source: &Tensor,
    weight: &Tensor,
    layout: &crate::DynLayout,
    eps: A,
    entry: TypedKernel<NormArgs<T, A>>,
    wide: Option<TypedKernel<clumsy_kernels::reduce::arguments::RmsNormArgs<T, A>>>,
) -> Result<Allocation> {
    if let Some(wide) = wide
        && let Some(output) = rms_workgroup(device, source, weight, layout, eps, wide).await?
    {
        return Ok(output);
    }
    let (rows, cols) = rows_and_cols(source);
    // SAFETY: the regular entry covers all packed rows. Its unused bias slot
    // names the same initialized, read-only column vector as the weight.
    let ([output], _) = unsafe {
        family::launch_dynamic(
            family::Family::Reduce,
            device,
            &[source, weight],
            [(T::DTYPE, layout)],
            (DType::U8, &[]),
            |i, o, _| {
                let args = NormArgs {
                    source: Global::new(i[0].dense::<T>()?),
                    weight: Global::new(i[1].dense::<T>()?),
                    bias: Global::new(i[1].dense::<T>()?),
                    output: Global::new_mut(o[0].dense::<T>()?),
                    rows: rows as u64,
                    cols: cols as u64,
                    eps,
                };
                Ok(clumsy_compute::Passes::new((entry, args), None))
            },
        )
        .await?
    };
    Ok(output)
}
trait NormElement: TensorElement {}
impl NormElement for f32 {}
impl NormElement for f64 {}
fn launch_norm<T: NormElement + RowKernel>(
    inputs: &[&Tensor],
    rows: usize,
    cols: usize,
    eps: f64,
    layer: bool,
    operation: &'static str,
) -> Result<(Allocation, Option<Allocation>)>
where
    f64: CastImpl<T>,
{
    let bytes = output_bytes(inputs[0].numel(), size_of::<T>())?;
    let eps = eps.conv::<T>();
    if layer {
        let plan = clumsy_kernels::reduce::LayerNormPlan::new(rows, cols)?;
        let scratch_bytes = output_bytes(plan.scratch_len(), size_of::<T>())?;
        return family::launch_dispatches_retained(
            family::Family::Reduce,
            inputs,
            bytes,
            &[],
            scratch_bytes,
            operation,
            |p, output, _, scratch| {
                Ok(plan.bind(
                    p[0] as *const T,
                    p[1] as *const T,
                    p[2] as *const T,
                    output as *mut T,
                    scratch as *mut T,
                    eps,
                ))
            },
        );
    }
    launch_norm_native(inputs, rows, cols, eps, T::RMSNORM, operation).map(|output| (output, None))
}
fn launch_norm_native<T: TensorElement, A: Copy>(
    inputs: &[&Tensor],
    rows: usize,
    cols: usize,
    eps: A,
    kernel: TypedKernel<NormArgs<T, A>>,
    operation: &'static str,
) -> Result<Allocation> {
    family::launch(
        family::Family::Reduce,
        inputs,
        output_bytes(inputs[0].numel(), size_of::<T>())?,
        &[],
        kernel,
        operation,
        |p, output, _| NormArgs {
            source: Global::new(p[0] as *const T),
            weight: Global::new(p[1] as *const T),
            bias: Global::new(p.get(2).copied().unwrap_or(0) as *const T),
            output: Global::new_mut(output as *mut T),
            rows: rows as u64,
            cols: cols as u64,
            eps,
        },
    )
}
