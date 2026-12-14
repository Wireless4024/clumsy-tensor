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
    pub async fn index_select(&self, indices: &Self, dim: impl crate::Dim) -> Result<Self> {
        execute(self, indices, None, dim, IndexOp::IndexSelect, "index_select", true).await
    }
    /// The same selection kernel without the device-to-host bounds-validation pass.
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
    /// F32/F64 may use atomics: duplicate addition order is unspecified.
    /// Integers wrap; F16/BF16 round after each addition.
    /// F32/F64 gradients preserve the base and gather each source contribution.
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
    let attempt = execute_on_owner(source, indices, base, dim, op, name, checked).await;
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = base.unwrap_or(source).device() {
        return match attempt {
            Err(refusal) => {
                let inputs: Vec<&Tensor> = [Some(source), Some(indices), base].into_iter().flatten().collect();
                crate::execution::dynamic::last_resort_of(device, refusal, &inputs, async |moved: Vec<Tensor>| {
                    Box::pin(execute(&moved[0], &moved[1], moved.get(2), dim, op, name, checked)).await
                })
                .await
            }
            output => output,
        };
    }
    attempt
}
async fn execute_on_owner(
    source: &Tensor,
    indices: &Tensor,
    base: Option<&Tensor>,
    dim: usize,
    op: IndexOp,
    name: &'static str,
    checked: bool,
) -> Result<Tensor> {
    let mut inputs = vec![source, indices];
    if let Some(base) = base {
        inputs.push(base);
    }
    for input in &inputs {
        input.storage().require_dense(name)?;
    }
    let tracked = {
        let values = core::iter::once(source).chain(base).collect::<Vec<_>>();
        if source.dtype() == DType::BF16 && crate::autograd::recording() && values.iter().any(|v| v.requires_grad()) {
            family::bf16_gradient(&values, name)?;
            true
        } else {
            family::track_values(&values, name)?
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
                &inputs,
                bytes,
                <$I as IndexKernel<$T>>::kernel(op),
                name,
            )
            .await?;
            let inputs = moved
                .as_ref()
                .map_or(inputs, |values| values.iter().collect::<Vec<_>>());
            let result = typed::<$I, $T>(&inputs, &prepared, name, checked).await?;
            let result = if tracked {
                backward::record(result, inputs[0], inputs[1], inputs.get(2).copied(), dim, op, name)?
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
async fn typed<I: TensorElement + IndexKernel<T>, T: TensorElement + IndexValue>(
    inputs: &[&Tensor],
    prepared: &PreparedIndex,
    name: &'static str,
    checked: bool,
) -> Result<Tensor> {
    let bytes = family::output_bytes(prepared.output_layout().numel(), size_of::<T>())?;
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
    let allocation = launch()?;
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
        let launch = || {
            family::launch(
                family::Family::Indexing,
                &[indices],
                status_bytes,
                &axes,
                I::VALIDATE,
                name,
                |p, out, metadata| {
                    ValidateArgs::new(
                        p[0] as *const I,
                        out as *mut u64,
                        metadata as *const u64,
                        indices.layout().rank(),
                        indices.numel(),
                        prepared.index_bound(),
                    )
                },
            )
        };
        let allocation = launch()?;
        let status = Tensor::from_storage(
            // SAFETY: each validator row writes its complete u64 status, initializing this allocation,
            // ordered on the indices' owner stream before the CPU readback below.
            unsafe { Storage::initialized(DType::U64, allocation) },
            DynLayout::contiguous(&[status_count])?,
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
