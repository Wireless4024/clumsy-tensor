//! Checked index operations and deterministic value adjoints.
use crate::execution::family;
use crate::{
    DType,
    Device,
    DynLayout,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_kernels::indexing::{
    IndexOp,
    PreparedIndex,
    arguments::{
        IndexKernel,
        IndexValue,
        ValidateArgs,
        ValidateKernel,
    },
};
mod backward;

impl Tensor {
    /// Select an axis with one-dimensional integer indices. Other axes retain
    /// their shape. Source and indices may be strided; result is a fresh dense copy.
    /// U8/U16/U24/U32/I64 maximum is a zero-producing sentinel; other out-of-range
    /// indices, including negatives, are errors. F32/F64 and first-order BF16 value gradients sum
    /// duplicate reads; integer indices are nondifferentiable.
    /// On WGPU, tracked indexing also checks the shaders needed for value gradients.
    pub async fn index_select(&self, indices: &Self, dim: impl crate::Dim) -> Result<Self> {
        execute(self, indices, None, dim, IndexOp::IndexSelect, "index_select", true).await
    }
    /// The same selection without forward bounds validation. Backward still
    /// validates the saved indices, so tracked WGPU calls need the validator.
    /// Shape, storage, dtype and owner validation remain unchanged.
    /// # Safety
    /// Every index must be in `[0, self.layout().dim(resolved_dim))` or the dtype's maximum
    /// sentinel, for every execution including graph replay. Validate changing host
    /// IDs before upload, or use a device producer that guarantees this bound.
    pub async unsafe fn index_select_unchecked(&self, indices: &Self, dim: impl crate::Dim) -> Result<Self> {
        execute(self, indices, None, dim, IndexOp::IndexSelect, "index_select", false).await
    }
    /// Per-element axis selection. Result shape equals indices; non-axis index
    /// dimensions may be smaller than the corresponding source dimensions.
    /// Uses index_select's dtype, sentinel and value-gradient contract.
    pub async fn gather(&self, indices: &Self, dim: impl crate::Dim) -> Result<Self> {
        execute(self, indices, None, dim, IndexOp::Gather, "gather", true).await
    }
    /// Return an updated copy of self. Indices match source shape, and all
    /// non-axis dimensions match self. Duplicate destinations use the last source
    /// position along the axis; maximum-index sentinels leave the base unchanged.
    pub async fn scatter(&self, indices: &Self, source: &Self, dim: impl crate::Dim) -> Result<Self> {
        execute(source, indices, Some(self), dim, IndexOp::Scatter, "scatter", true).await
    }
    /// Scatter into a copy of self, adding every source contribution.
    /// CPU/CUDA/HIP F32/F64 may use atomics: duplicate addition order is unspecified.
    /// WGPU adds in source-axis order.
    /// Integers wrap; F16/BF16 round after each addition.
    /// F32/F64 and first-order BF16 gradients preserve the base and gather each source contribution.
    pub async fn scatter_add(&self, indices: &Self, source: &Self, dim: impl crate::Dim) -> Result<Self> {
        execute(
            source,
            indices,
            Some(self),
            dim,
            IndexOp::ScatterAdd,
            "scatter_add",
            true,
        )
        .await
    }
    /// Add source axis slices into a copy of self using one-dimensional indices.
    /// The index count equals source's selected axis. Other axes match self.
    /// Duplicate slices are added in source-axis order. Sentinel and
    /// integer/narrow arithmetic rules are those of scatter_add.
    pub async fn index_add(&self, indices: &Self, source: &Self, dim: impl crate::Dim) -> Result<Self> {
        execute(source, indices, Some(self), dim, IndexOp::IndexAdd, "index_add", true).await
    }
}
async fn execute(
    source: &Tensor,
    indices: &Tensor,
    base: Option<&Tensor>,
    dim: impl crate::Dim,
    op: IndexOp,
    name: &'static str,
    checked: bool,
) -> Result<Tensor> {
    let dim = dim.to_index(base.unwrap_or(source).layout(), name)?;
    let inputs: &[&Tensor] = match base {
        Some(base) => &[source, indices, base],
        None => &[source, indices],
    };
    let attempt = execute_on_owner(inputs, dim, op, name, checked).await;
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = base.unwrap_or(source).device() {
        return match attempt {
            Err(refusal) => {
                crate::execution::dynamic::last_resort_of(device, refusal, inputs, |moved: Vec<Tensor>| {
                    execute_on_owner(moved, dim, op, name, checked)
                })
                .await
            }
            output => output,
        };
    }
    attempt
}
async fn execute_on_owner(
    handles: impl crate::operation::shape::TensorSlice,
    dim: usize,
    op: IndexOp,
    name: &'static str,
    checked: bool,
) -> Result<Tensor> {
    let source = handles.get(0).expect("indexing source");
    let indices = handles.get(1).expect("indexing indices");
    let base = handles.get(2);
    let inputs: &[&Tensor] = match base {
        Some(base) => &[source, indices, base],
        None => &[source, indices],
    };
    for input in inputs {
        input.storage().require_dense(name)?;
    }
    let tracked = {
        let values: &[&Tensor] = match base {
            Some(base) => &[source, base],
            None => &[source],
        };
        if source.dtype() == DType::BF16 && crate::autograd::recording() && values.iter().any(|v| v.requires_grad()) {
            Some(family::bf16_gradient(values, name)?)
        } else if family::track_values(values, name)? {
            Some(family::float_gradient(source.dtype(), name)?)
        } else {
            None
        }
    };
    crate::capture::reject("indexing capture is not implemented")?;
    if let Some(base) = base
        && base.dtype() != source.dtype()
    {
        return Err(TensorError::DType {
            expected: base.dtype(),
            actual: source.dtype(),
        }
        .into());
    }
    let prepared = PreparedIndex::new(op, source.layout(), indices.layout(), base.map(Tensor::layout), dim)?;
    macro_rules! run {
        ($I:ty,$T:ty) => {{
            let target = base.unwrap_or(source);
            let bytes = family::output_bytes(prepared.output_layout().numel(), size_of::<$T>())?;
            let moved = family::prepare(
                family::Family::Indexing,
                target,
                inputs,
                bytes,
                <$I as IndexKernel<$T>>::kernel(op),
                name,
            )
            .await?;
            let inputs: &[&Tensor] = match moved.as_deref() {
                None => inputs,
                Some([source, indices]) => &[source, indices],
                Some([source, indices, base]) => &[source, indices, base],
                Some(_) => unreachable!("one transfer per indexing input"),
            };
            #[cfg(feature = "dynamic")]
            if let (Some(gradient), crate::DeviceRef::Dynamic(device)) = (tracked, target.device()) {
                backward::offered::<$I>(device, inputs, &prepared, dim, checked, gradient.dtype)?;
            }
            let result = typed::<$I, $T>(inputs, &prepared, name, checked).await?;
            let result = if let Some(gradient) = tracked {
                backward::record(result, inputs, dim, op, name, gradient)?
            } else {
                result
            };
            Ok::<_, crate::Error>(result)
        }};
    }
    macro_rules! values {
        ($I:ty) => {
            match source.dtype() {
                DType::F32 => run!($I, f32),
                DType::F64 => run!($I, f64),
                DType::F16 => run!($I, crate::F16),
                DType::BF16 => run!($I, crate::BF16),
                DType::U8 => run!($I, u8),
                DType::U16 => run!($I, u16),
                DType::U32 => run!($I, u32),
                DType::I64 => run!($I, i64),
                dtype => Err(TensorError::UnsupportedOperation {
                    operation: name,
                    dtype,
                }
                .into()),
            }
        };
    }
    let result = match indices.dtype() {
        DType::U8 => values!(u8),
        DType::U16 => values!(u16),
        DType::U24 => values!(crate::U24),
        DType::U32 => values!(u32),
        DType::I64 => values!(i64),
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "index dtype",
            dtype,
        }
        .into()),
    }?;
    Ok(result)
}
/// Bind an indexing entry's external axes as a final, initialized input.
/// # Safety
/// `bind` must use the checked layouts of these inputs and initialize all
/// output elements, without writing the inputs or relying on prior output.
#[cfg(feature = "dynamic")]
async unsafe fn launch_shader<O: TensorElement, A>(
    device: &crate::DynamicDevice,
    inputs: &[&Tensor],
    output: &DynLayout,
    axes: &[u64],
    entry: clumsy_compute::TypedKernel<A>,
    bind: impl Fn(&[crate::operation::kernel::Input<'_>], *mut O, *const u64) -> Result<A>,
) -> Result<crate::storage::Allocation> {
    use crate::operation::kernel::{
        Input,
        Kernel,
        Output,
        Scratch,
    };

    let owner = Device::Dynamic(device.clone());
    let mut values = inputs.to_vec();
    let packet = |reads: &[Input<'_>], writes: &[Output<'_>], _: &[Scratch]| {
        let (table, operands) = reads.split_last().expect("external axes");
        bind(operands, writes[0].dense::<O>()?, table.dense::<u64>()?)
    };
    let (host, table);
    if !output.is_empty() {
        // A broadcast view can have far more logical coordinates than the
        // provider's physical byte limit. Keep shader loop counters in range.
        if inputs
            .iter()
            .map(|t| t.layout())
            .chain([output])
            .any(|layout| layout.numel() > i32::MAX as usize || layout.dims().any(|dim| dim > i32::MAX as usize))
        {
            return Err(clumsy_kernels::backend::UnsupportedOperation {
                backend: device.erased().backend(),
                operation: entry.name(),
            }
            .into());
        }
        let destination = crate::ValueSpec {
            layout: output.clone(),
            offset: 0,
            dtype: O::DTYPE,
            format: crate::StorageFormat::Dense(O::DTYPE),
            owner: owner.clone(),
        };
        let shape = &[axes.len()];
        host = Tensor::from_slice(axes, shape)?;
        values.push(&host);
        Kernel::new(&owner, &clumsy_kernels::INDEXING, &entry).offered_fresh(
            device,
            &values,
            &[destination],
            packet,
        )?;
        table = host.to_device(&owner).await?;
        values[inputs.len()] = &table;
    }
    // SAFETY: the caller supplies the extent proof. No scratch or auxiliary
    // passes; the family adapter skips binding entirely for an empty result.
    let ([allocation], _) = unsafe {
        family::launch_dynamic(
            family::Family::Indexing,
            device,
            &values,
            [(O::DTYPE, output)],
            (O::DTYPE, &[]),
            |reads, writes, scratch| {
                Ok(clumsy_compute::Passes::new(
                    (entry, packet(reads, writes, scratch)?),
                    None,
                ))
            },
        )
        .await?
    };
    Ok(allocation)
}

#[allow(clippy::await_holding_refcell_ref)] // Do not let aliases change IDs between validation and use.
async fn typed<I: TensorElement + IndexKernel<T>, T: TensorElement + IndexValue>(
    inputs: &[&Tensor],
    prepared: &PreparedIndex,
    name: &'static str,
    checked: bool,
) -> Result<Tensor> {
    let bytes = family::output_bytes(prepared.output_layout().numel(), size_of::<T>())?;
    let _indices = inputs[1].storage().read()?;
    if checked {
        validate::<I>(inputs[1], prepared, name).await?;
    }
    let entry = prepared.kernel::<I, T>();
    #[cfg(feature = "cuda")]
    if bytes != 0
        && prepared.operation().updates()
        && let crate::DeviceRef::Cuda(device) = inputs[0].device()
    {
        let shared = clumsy_kernels::indexing::operations::SCATTER_SHARED_BYTES
            .min(device.gpu().shared_bytes_per_workgroup_optin);
        device.set_max_dynamic_shared_bytes(&clumsy_kernels::INDEXING, &entry, shared)?;
    }
    let launch = || {
        family::launch_dispatches(
            family::Family::Indexing,
            inputs,
            bytes,
            prepared.metadata(),
            0,
            name,
            |p, out, metadata, _| {
                let (first, second) = prepared.passes(
                    prepared
                        .bind(
                            p[0] as *const T,
                            p[1] as *const I,
                            p.get(2).copied().unwrap_or(0) as *const T,
                            out as *mut T,
                        )
                        .with_metadata(metadata as *const u64),
                );
                Ok(clumsy_compute::Passes::new(first, second).map(|args| (entry, args)))
            },
        )
    };
    let allocation = match inputs[0].device() {
        #[cfg(feature = "dynamic")]
        crate::DeviceRef::Dynamic(device) => {
            // SAFETY: PreparedIndex checked every layout. A read doesn't
            // access the base slot; bind the source there, not a null view.
            // Updates initialize each full lane from base before applying IDs.
            unsafe {
                launch_shader::<T, _>(
                    device,
                    inputs,
                    prepared.output_layout(),
                    prepared.metadata(),
                    I::kernel(prepared.operation()),
                    |reads, out, axes| {
                        let source = reads[0].dense::<T>()?;
                        let base = reads.get(2).map_or(Ok(source), |input| input.dense::<T>())?;
                        let mut args = prepared
                            .bind(source, reads[1].dense::<I>()?, base, out)
                            .with_metadata(axes);
                        args.read_slice = 0;
                        Ok(args)
                    },
                )
                .await?
            }
        }
        _ => launch()?,
    };
    Tensor::from_storage(
        // SAFETY: `allocation` holds output numel T values. The read entry writes every element (zero for
        // masked or invalid ids) and update entries copy the whole base before applying sources; CPU runs
        // them inline, CUDA/HIP enqueue them on the owner stream.
        unsafe { Storage::initialized(T::DTYPE, allocation) },
        prepared.output_layout().clone(),
        0,
    )
}
async fn validate<I: TensorElement + ValidateKernel>(
    indices: &Tensor,
    prepared: &PreparedIndex,
    name: &'static str,
) -> Result<()> {
    if prepared.needs_validation() && indices.numel() != 0 {
        let status_count = clumsy_kernels::indexing::arguments::validation_status_count(indices.numel());
        let status_bytes = family::output_bytes(status_count, size_of::<u64>())?;
        let axes = indices
            .layout()
            .dims()
            .chain(indices.layout().strides())
            .map(|n| n as u64)
            .collect::<Vec<_>>();
        let layout = DynLayout::contiguous(&[status_count])?;
        let bind = |ids, out, metadata| {
            ValidateArgs::new(
                ids,
                out,
                metadata,
                indices.layout().rank(),
                indices.numel(),
                prepared.index_bound(),
            )
        };
        let allocation = match indices.device() {
            #[cfg(feature = "dynamic")]
            crate::DeviceRef::Dynamic(device) => {
                // SAFETY: the validated view covers every logical ID, and
                // the validator writes exactly one status per chunk.
                unsafe {
                    launch_shader::<u64, _>(device, &[indices], &layout, &axes, I::VALIDATE, |reads, out, axes| {
                        Ok(bind(reads[0].dense::<I>()?, out, axes))
                    })
                    .await?
                }
            }
            _ => family::launch(
                family::Family::Indexing,
                &[indices],
                status_bytes,
                &axes,
                I::VALIDATE,
                name,
                |p, out, metadata| bind(p[0] as *const I, out as *mut u64, metadata as *const u64),
            )?,
        };
        let status = Tensor::from_storage(
            // SAFETY: each validator row writes its complete u64 status, initializing this allocation,
            // ordered on the indices' owner stream before the CPU readback below.
            unsafe { Storage::initialized(DType::U64, allocation) },
            layout,
            0,
        )?
        .to_device(&Device::Cpu)
        .await?;
        if let Some(position) = status
            .as_slice::<u64>()?
            .iter()
            .filter_map(|&word| clumsy_compute::KernelStatus::from_raw(word).position())
            .min()
        {
            anyhow::bail!(
                "{name}: index at logical position {position} is negative or outside axis length {}",
                prepared.index_bound()
            );
        }
    }
    Ok(())
}
