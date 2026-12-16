//! Tensor binding for the shared reduction family.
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
        ReduceKernel,
        RowArgs,
        RowKernel,
    },
};
pub mod normalization;
mod scan;
mod sum_squares;
#[cfg(any(feature = "cuda", feature = "hip"))]
use anyhow::Context;
pub(crate) use backward::softmax_vjp;

impl Tensor {
    /// Sum over selected axes, removing them from the output shape.
    /// An empty selection is an identity. Arithmetic is owned by `sum_to_shape`.
    pub async fn sum(&self, dims: impl crate::Dims) -> Result<Self> {
        let (keep, output) = reduction_shapes(self, dims, "sum")?;
        reduction_output(self.sum_to_shape(&keep).await?, &output).await
    }
    /// Sum over selected axes, retaining each with extent one.
    pub async fn sum_keepdim(&self, dims: impl crate::Dims) -> Result<Self> {
        self.sum_to_shape(&reduction_shapes(self, dims, "sum")?.0).await
    }
    /// Mean over selected axes, removing them. Uses `mean_to_shape`'s empty policy.
    pub async fn mean(&self, dims: impl crate::Dims) -> Result<Self> {
        let (keep, output) = reduction_shapes(self, dims, "mean")?;
        reduction_output(self.mean_to_shape(&keep).await?, &output).await
    }
    /// Mean over selected axes, retaining each with extent one.
    pub async fn mean_keepdim(&self, dims: impl crate::Dims) -> Result<Self> {
        self.mean_to_shape(&reduction_shapes(self, dims, "mean")?.0).await
    }
    /// Minimum over selected axes, removing them. Uses `min_to_shape`'s value rules.
    pub async fn min(&self, dims: impl crate::Dims) -> Result<Self> {
        let (keep, output) = reduction_shapes(self, dims, "min")?;
        reduction_output(self.min_to_shape(&keep).await?, &output).await
    }
    /// Minimum over selected axes, retaining each with extent one.
    pub async fn min_keepdim(&self, dims: impl crate::Dims) -> Result<Self> {
        self.min_to_shape(&reduction_shapes(self, dims, "min")?.0).await
    }
    /// Maximum over selected axes, removing them. Uses `max_to_shape`'s value rules.
    pub async fn max(&self, dims: impl crate::Dims) -> Result<Self> {
        let (keep, output) = reduction_shapes(self, dims, "max")?;
        reduction_output(self.max_to_shape(&keep).await?, &output).await
    }
    /// Maximum over selected axes, retaining each with extent one.
    pub async fn max_keepdim(&self, dims: impl crate::Dims) -> Result<Self> {
        self.max_to_shape(&reduction_shapes(self, dims, "max")?.0).await
    }
    pub async fn sum_all(&self) -> Result<Self> {
        self.sum_to_shape(&[]).await
    }

    /// Reference reduction to a right-aligned broadcast-compatible shape.
    /// Returns dense F32/F64/registered decimal values on the source device. Each float output sums its
    /// source values in the input dtype using a backend reduction tree. Native
    /// full sums, batched F32/F64 columns and F32 rows use specialized schedules.
    /// Decimal128/512 use 57/288-digit half-even accumulators and round to 28/144 digits.
    /// Empty sums produce positive zero; no numerical-zero shortcut is taken.
    /// On shader devices, nonempty F32 reductions that keep multiple outputs
    /// use an uploaded stride table. Backward broadcasts the incoming gradient.
    pub async fn sum_to_shape(&self, dims: impl crate::Axes) -> Result<Self> {
        let attempt = self.sum_to_shape_on_owner(dims).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.sum_to_shape(dims)).await
        })
        .await
    }
    async fn sum_to_shape_on_owner(&self, dims: impl crate::Axes) -> Result<Self> {
        if !matches!(
            self.dtype(),
            DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512
        ) {
            return Err(TensorError::UnsupportedOperation {
                operation: "sum_to_shape",
                dtype: self.dtype(),
            }
            .into());
        }
        if !dims.valid() {
            return Err(TensorError::Layout(LayoutError::RankMismatch).into());
        }
        if self.layout().dims().eq((0..dims.len()).map(|axis| dims.get(axis))) {
            if crate::capture::is_active() {
                // The literal target may come from another input's shape. Keep
                // the reduction boundary even when this observation skips work.
                let output = self.capture_fresh_alias();
                crate::capture::view(
                    "clumsy.view.sum_to",
                    || serde_json::json!({"dims": output.shape()}),
                    self,
                    &output,
                    || crate::capture::ShapeRule::Opaque,
                )?;
                return Ok(output);
            }
            return Ok(self.clone());
        }
        let prepared = PreparedReduce::new(self.layout(), dims).map_err(|error| match error {
            ReduceError::Layout(error) => TensorError::Layout(error),
            ReduceError::Shape => TensorError::ShapeMismatch,
        })?;
        let allocation = match self.dtype() {
            #[cfg(feature = "dynamic")]
            DType::F32 if matches!(self.device(), crate::DeviceRef::Dynamic(_)) => {
                let crate::DeviceRef::Dynamic(device) = self.device() else {
                    unreachable!("the guard matched a dynamic device")
                };
                crate::PooledAllocation::unpooled(sum_dynamic(device, self, &prepared).await?)
            }
            DType::F32 => execute::<f32>(self, &prepared)?,
            DType::F64 => execute::<f64>(self, &prepared)?,
            DType::DECIMAL128 => crate::PooledAllocation::unpooled(family::launch(
                family::Family::Reduce,
                &[self],
                output_bytes(
                    prepared.output_layout().numel(),
                    size_of::<clumsy_compute::BigDecimal<3>>(),
                )?,
                prepared.metadata(),
                clumsy_kernels::reduce::exports::clumsy_sum_to_decimal128::TYPED,
                "decimal sum_to_shape",
                |p, out, axes| {
                    prepared
                        .bind(
                            p[0] as *const clumsy_compute::BigDecimal<3>,
                            out as *mut clumsy_compute::BigDecimal<3>,
                        )
                        .with_metadata(axes as *const u64)
                },
            )?),
            DType::DECIMAL512 => crate::PooledAllocation::unpooled(family::launch(
                family::Family::Reduce,
                &[self],
                output_bytes(
                    prepared.output_layout().numel(),
                    size_of::<clumsy_compute::BigDecimal<15>>(),
                )?,
                prepared.metadata(),
                clumsy_kernels::reduce::exports::clumsy_sum_to_decimal512::TYPED,
                "decimal sum_to_shape",
                |p, out, axes| {
                    prepared
                        .bind(
                            p[0] as *const clumsy_compute::BigDecimal<15>,
                            out as *mut clumsy_compute::BigDecimal<15>,
                        )
                        .with_metadata(axes as *const u64)
                },
            )?),
            _ => unreachable!(),
        };
        let result = Tensor::from_storage(
            // SAFETY: the fresh allocation holds output numel values of self.dtype(); each sum entry (generic, full,
            // column or decimal) writes every output, +0 for empty reductions, inline on CPU or enqueued on
            // the source owner's stream. A dynamic device's empty reduction has the data family's fill write them.
            unsafe { allocation.assume_init(self.dtype()) },
            prepared.into_output_layout(),
            0,
        )?;
        let result = if crate::autograd::recording() && self.requires_grad() {
            crate::autograd::builtin::shape(result, self, crate::autograd::builtin::Shape::SumTo)?
        } else {
            result
        };
        crate::capture::view(
            "clumsy.view.sum_to",
            || serde_json::json!({"dims": result.layout().dims().collect::<Vec<_>>()}),
            self,
            &result,
            || crate::capture::ShapeRule::Opaque,
        )?;
        Ok(result)
    }
}

fn reduction_shapes(
    tensor: &Tensor,
    dims: impl crate::Dims,
    op: &'static str,
) -> Result<(crate::DynLayout, crate::DynLayout)> {
    let axes = dims.to_indexes(tensor.layout(), op)?;
    Ok((
        tensor.layout().reduced(axes.as_ref(), true)?,
        tensor.layout().reduced(axes.as_ref(), false)?,
    ))
}

async fn reduction_output(result: Tensor, layout: &crate::DynLayout) -> Result<Tensor> {
    if result.layout().dims().eq(layout.dims()) {
        return Ok(result);
    }
    result.contiguous().await?.reshape(layout)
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
fn sum_plan(device: &crate::DynamicDevice, source: &crate::DynLayout, prepared: &PreparedReduce) -> Result<DynamicSum> {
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
    let entry = <f32 as ReduceKernel>::FULL_SUM_INLINE;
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
    match sum_plan(device, source, &prepared)? {
        DynamicSum::Fill => {
            let args = clumsy_kernels::data::arguments::FillArgs::new(null_mut(), target.numel(), 0f32);
            // Even an empty batch can expand a scalar view into a large, dense dW.
            planned_kernel::<f32, _>(device, &crate::data::DATA, args.kernel(), args, &[0], target.numel())
        }
        DynamicSum::Indexed => {
            // Packet order: source, output, axes. Bind both inputs before the output.
            let args = prepared.bind::<f32>(null(), null_mut()).with_metadata(null());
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
async fn sum_dynamic(device: &crate::DynamicDevice, source: &Tensor, prepared: &PreparedReduce) -> Result<Allocation> {
    let output = prepared.output_layout();
    let plan = match sum_plan(device, source.layout(), prepared)? {
        DynamicSum::Fill => return crate::data::filled_dynamic(device, output, 0f32).await,
        DynamicSum::Indexed => {
            // SAFETY: PreparedReduce derives the ranks, extents and strides from
            // this validated source. Each retained coordinate owns one output.
            return unsafe {
                family::launch_dense(
                    family::Family::Reduce,
                    source,
                    output,
                    prepared.metadata(),
                    <f32 as ReduceKernel>::KERNEL,
                    "sum_to_shape",
                    |input, out, axes| prepared.bind(input, out).with_metadata(axes),
                )
                .await
            };
        }
        DynamicSum::Full(plan) => plan,
    };
    let entry = <f32 as ReduceKernel>::FULL_SUM_INLINE;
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
    let partials = Tensor::from_storage(unsafe { Storage::initialized(DType::F32, written) }, first, 0)?;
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

impl Tensor {
    pub async fn min_all(&self) -> Result<Self> {
        self.min_to_shape(&[]).await
    }
    pub async fn max_all(&self) -> Result<Self> {
        self.max_to_shape(&[]).await
    }
    /// Minimum over the contracted axes of dense F32 or F64 values, with
    /// `sum_to_shape`'s shape rules. An empty reduction yields positive infinity; any NaN makes its
    /// output bucket NaN. Signed-zero bits and NaN payloads may depend on the
    /// backend's reduction schedule. Backward shares the cotangent among equal winners;
    /// a NaN output has no equal winners and produces NaN input gradients.
    pub async fn min_to_shape(&self, dims: impl crate::Axes) -> Result<Self> {
        let attempt = self.extreme(dims, false).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.min_to_shape(dims)).await
        })
        .await
    }
    /// Maximum over the contracted axes; the empty identity is negative infinity.
    pub async fn max_to_shape(&self, dims: impl crate::Axes) -> Result<Self> {
        let attempt = self.extreme(dims, true).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.max_to_shape(dims)).await
        })
        .await
    }
    /// Position of a minimum along `axis` as U32, keeping that axis with extent one.
    /// Strictness defaults to `clumsy_compute::math::STRICT_MATH`; see `extreme_index`.
    pub async fn argmin(&self, axis: impl crate::Dim) -> Result<Self> {
        let axis = axis.to_index(self.layout(), "argmin")?;
        let attempt = self.arg_extreme(axis, false).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.argmin(axis)).await
        })
        .await
    }
    /// Position of a maximum along `axis`; see `argmin`.
    pub async fn argmax(&self, axis: impl crate::Dim) -> Result<Self> {
        let axis = axis.to_index(self.layout(), "argmax")?;
        let attempt = self.arg_extreme(axis, true).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.argmax(axis)).await
        })
        .await
    }
    pub async fn mean_all(&self) -> Result<Self> {
        self.mean_to_shape(&[]).await
    }
    /// `sum_to_shape` divided by the reduced element count, so an empty reduction is
    /// NaN for floats, where the owner's division keeps NaNs as a shader's need not, and an error for
    /// finite-only decimal. Backward follows from the two recorded operations.
    pub async fn mean_to_shape(&self, dims: impl crate::Axes) -> Result<Self> {
        if !matches!(self.dtype(), DType::DECIMAL128 | DType::DECIMAL512) {
            require_float(self, "mean_to_shape")?;
        }
        let count = prepare(self, dims)?.reduced_len();
        if matches!(self.dtype(), DType::DECIMAL128 | DType::DECIMAL512) && count == 0 {
            return Err(clumsy_compute::DecimalError::DivisionByZero.into());
        }
        let sum = self.sum_to_shape(dims).await?;
        divide_mean(sum, count).await
    }
    /// Softmax along `dim`, preserving the shape. Non-last axes use a packed row
    /// kernel followed by a view restoring axis order; the result may be strided.
    /// Shader execution supports F32 inputs whose rows can be packed on the
    /// device and whose selected workgroup fits the adapter. Backward uses
    /// the stored probabilities and device reductions.
    pub async fn softmax(&self, dim: impl crate::Dim) -> Result<Self> {
        let dim = dim.to_index(self.layout(), "softmax")?;
        self.movedim(dim, crate::D::Minus1)?
            .softmax_rows()
            .await?
            .movedim(crate::D::Minus1, dim)
    }
    /// Softmax over the last dimension of a dense copy, in the input dtype: each
    /// row subtracts its maximum, exponentiates and normalises. F32/F64 use the
    /// optimized row kernels; registered decimals use their finite arithmetic and
    /// widened sum. Both support graph derivatives and automatic Taylor propagation.
    /// BF16 uses F32 forward arithmetic and a first-order VJP using the stored
    /// BF16 probabilities, with products rounded to the cotangent dtype before summation.
    pub async fn softmax_last_dim(&self) -> Result<Self> {
        self.softmax(crate::D::Minus1).await
    }
    async fn softmax_rows(&self) -> Result<Self> {
        let attempt = self.softmax_rows_on_owner().await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.softmax_rows()).await
        })
        .await
    }
    async fn softmax_rows_on_owner(&self) -> Result<Self> {
        if !matches!(self.dtype(), DType::BF16 | DType::DECIMAL128 | DType::DECIMAL512) {
            require_float(self, "softmax_last_dim")?;
        }
        if self.layout().rank() == 0 {
            return Err(TensorError::Layout(LayoutError::RankMismatch).into());
        }
        // Check the original operand before packing rows or widening BF16.
        #[cfg(feature = "dynamic")]
        if let crate::DeviceRef::Dynamic(device) = self.device()
            && (self.dtype() != DType::F32 || self.numel() > i32::MAX as usize)
        {
            return Err(crate::execution::dynamic::unsupported(
                device,
                "shader softmax requires F32 and fewer than 2^31 values",
            ));
        }
        if self.dtype() == DType::BF16 {
            let source = self.contiguous().await?;
            return crate::capture::opaque(
                || {
                    Ok(crate::capture::Description::new(
                        "clumsy.view.softmax",
                        1,
                        serde_json::json!({}),
                        &["input"],
                        &["output"],
                    )
                    .with_shape_rule(crate::capture::ShapeRule::PreserveLayout { input: 0 }))
                },
                core::slice::from_ref(&source),
                backward::bf16_softmax_rows(&source),
            )
            .await;
        }
        family::track_values(&[self], "softmax_last_dim")?;
        let source = self.contiguous().await?;
        let (rows, cols) = rows_and_cols(&source);
        let result = if matches!(self.dtype(), DType::DECIMAL128 | DType::DECIMAL512) {
            decimal_softmax(&source, rows, cols).await?
        } else {
            match self.dtype() {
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
        crate::capture::view(
            "clumsy.view.softmax",
            || serde_json::json!({}),
            &source,
            &result,
            || {
                if matches!(source.dtype(), DType::F32 | DType::F64) {
                    crate::capture::ShapeRule::PreserveLayout { input: 0 }
                } else {
                    crate::capture::ShapeRule::Opaque
                }
            },
        )?;
        Ok(result)
    }
    async fn extreme(&self, dims: impl crate::Axes, maximum: bool) -> Result<Self> {
        let operation = if maximum { "max_to_shape" } else { "min_to_shape" };
        require_float(self, operation)?;
        family::track_values(&[self], operation)?;
        let prepared = prepare(self, dims)?;
        let allocation = match self.dtype() {
            #[cfg(feature = "dynamic")]
            DType::F32 if matches!(self.device(), crate::DeviceRef::Dynamic(_)) => {
                dynamic_extreme::<f32>(self, &prepared, maximum, false).await?
            }
            DType::F32 => launch_extreme::<f32>(self, &prepared, maximum, false, true, operation)?,
            DType::F64 => launch_extreme::<f64>(self, &prepared, maximum, false, true, operation)?,
            _ => unreachable!(),
        };
        let result = Tensor::from_storage(
            // SAFETY: the bound min/max passes write every element of the fresh output, including the
            // identity for an empty reduction. If a second pass is needed, it runs after the partials
            // are written: inline on CPU or in order on the source owner's stream.
            unsafe { Storage::initialized(self.dtype(), allocation) },
            prepared.into_output_layout(),
            0,
        )?;
        let result = if crate::autograd::recording() && self.requires_grad() {
            backward::record_extreme(result, self)?
        } else {
            result
        };
        crate::capture::view(
            if maximum {
                "clumsy.view.max_to"
            } else {
                "clumsy.view.min_to"
            },
            || serde_json::json!({"dims": result.layout().dims().collect::<Vec<_>>()}),
            self,
            &result,
            || crate::capture::ShapeRule::Opaque,
        )?;
        Ok(result)
    }
    async fn arg_extreme(&self, axis: usize, maximum: bool) -> Result<Self> {
        let strict = clumsy_compute::math::STRICT_MATH;
        #[cfg(feature = "dynamic")]
        if matches!(self.device(), crate::DeviceRef::Dynamic(_)) && matches!(self.dtype(), DType::F32 | DType::BF16) {
            let prepared = self.index_plan(axis, if maximum { "argmax" } else { "argmin" })?;
            let allocation = match self.dtype() {
                DType::F32 => dynamic_extreme::<f32>(self, &prepared, maximum, true).await?,
                DType::BF16 => dynamic_extreme::<crate::BF16>(self, &prepared, maximum, true).await?,
                _ => unreachable!(),
            };
            return self.index_result(axis, maximum, strict, prepared, allocation);
        }
        self.extreme_index(axis, maximum, strict)
    }

    fn index_plan(&self, axis: usize, operation: &'static str) -> Result<PreparedReduce> {
        self.storage().require_dense(operation)?;
        if self.dtype() != DType::BF16 {
            require_float(self, operation)?;
        }
        let dims = self.layout().reduced(&[axis], true)?;
        let prepared = prepare(self, &dims)?;
        if prepared.reduced_len() > u32::MAX as usize {
            return Err(TensorError::Layout(LayoutError::ArithmeticOverflow).into());
        }
        Ok(prepared)
    }

    /// U32 index of an extremum along `axis`, retaining that axis with extent one.
    /// `maximum` selects argmax rather than argmin. Strict mode selects the lowest
    /// logical index on ties and the first NaN over other values. Relaxed mode
    /// permits any tied extremum on NaN-free inputs; NaN selection is unspecified.
    /// Nonempty reductions return an in-bounds index; empty axes report zero.
    /// Indices are untracked. This explicit flag overrides the strict-math default.
    /// Dynamic devices require the async [`Self::argmin`] or [`Self::argmax`] instead.
    pub fn extreme_index(&self, axis: impl crate::Dim, maximum: bool, strict: bool) -> Result<Self> {
        let operation = if maximum { "argmax" } else { "argmin" };
        let axis = axis.to_index(self.layout(), operation)?;
        let prepared = self.index_plan(axis, operation)?;
        let allocation = match self.dtype() {
            DType::F32 => launch_extreme::<f32>(self, &prepared, maximum, true, strict, operation)?,
            DType::F64 => launch_extreme::<f64>(self, &prepared, maximum, true, strict, operation)?,
            DType::BF16 => launch_extreme::<clumsy_compute::BF16>(self, &prepared, maximum, true, strict, operation)?,
            _ => unreachable!(),
        };
        self.index_result(axis, maximum, strict, prepared, allocation)
    }

    fn index_result(
        &self,
        axis: usize,
        maximum: bool,
        strict: bool,
        prepared: PreparedReduce,
        allocation: Allocation,
    ) -> Result<Self> {
        let result = Tensor::from_storage(
            // SAFETY: both index launches initialize the entire fresh U32
            // output on its owner, including zero for an empty axis.
            unsafe { Storage::initialized(DType::U32, allocation) },
            prepared.into_output_layout(),
            0,
        )?;
        crate::capture::view(
            if maximum {
                "clumsy.view.argmax"
            } else {
                "clumsy.view.argmin"
            },
            || serde_json::json!({"axis": axis,"strict": strict}),
            self,
            &result,
            || crate::capture::ShapeRule::Opaque,
        )?;
        Ok(result)
    }
}

fn require_float(tensor: &Tensor, operation: &'static str) -> Result<()> {
    tensor.storage().require_dense(operation)?;
    if matches!(tensor.dtype(), DType::F32 | DType::F64) {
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

#[cfg(feature = "dynamic")]
#[allow(clippy::await_holding_refcell_ref)] // Protect the source during table upload and submission.
async fn dynamic_extreme<T: TensorElement + ExtremeKernel>(
    source: &Tensor,
    prepared: &PreparedReduce,
    maximum: bool,
    index: bool,
) -> Result<Allocation> {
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
            let identity = if maximum { f32::NEG_INFINITY } else { f32::INFINITY };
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
    let strict = clumsy_compute::math::STRICT_MATH;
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
            "softmax_last_dim",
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
    exponentials.div(&exponentials.sum_to_shape(&shape).await?).await
}
/// RMSNorm of dense rows on a dynamic device through the type's workgroup
/// entry. Its metadata predicate rejects unsupported rows before allocation.
macro_rules! rms_norm_dynamic {
    ($name:ident, $ty:ty, $accum:ty, $dtype:expr, $entry:ident) => {
        #[cfg(feature = "dynamic")]
        pub(crate) async fn $name(
            device: &crate::DynamicDevice,
            source: &Tensor,
            weight: &Tensor,
            output_layout: &crate::DynLayout,
            rows: usize,
            cols: usize,
            eps: $accum,
        ) -> Result<Allocation> {
            use clumsy_kernels::reduce::arguments::RmsNormArgs;
            let entry = clumsy_kernels::reduce::exports::$entry::TYPED;
            let packet = |source: *const $ty, weight: *const $ty, output: *mut $ty| RmsNormArgs {
                source: Global::new(source),
                weight: Global::new(weight),
                output: Global::new_mut(output),
                rows: rows as u64,
                cols: cols as u64,
                eps,
            };
            let admitted = entry.admission().is_some_and(|admit| {
                admit(&packet(
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null_mut(),
                ))
                .is_ok()
            });
            if !admitted {
                return Err(crate::execution::dynamic::unsupported(
                    device,
                    "RMSNorm of no values, of rows under 128 values or of 2^31 values or more",
                ));
            }
            // SAFETY: dense rows and one weight per column; the entry writes
            // every value of every row into the fresh output.
            let ([output], _) = unsafe {
                family::launch_dynamic(
                    family::Family::Reduce,
                    device,
                    &[source, weight],
                    [($dtype, output_layout)],
                    (DType::U8, &[]),
                    |inputs, outputs, _| {
                        let args = packet(
                            inputs[0].dense::<$ty>()?,
                            inputs[1].dense::<$ty>()?,
                            outputs[0].dense::<$ty>()?,
                        );
                        Ok(clumsy_compute::Passes::new((entry, args), None))
                    },
                )
                .await?
            };
            Ok(output)
        }
    };
}
rms_norm_dynamic!(
    rms_norm_dynamic_bf16,
    clumsy_compute::BF16,
    f32,
    DType::BF16,
    clumsy_rmsnorm_bf16_workgroup
);
rms_norm_dynamic!(rms_norm_dynamic_f32, f32, f32, DType::F32, clumsy_rmsnorm_f32_workgroup);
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
