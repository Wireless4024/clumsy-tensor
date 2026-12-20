//! Shared writable role over the ordinary Tensor representation, not a new backend.
use crate::storage::Allocation;
#[cfg(any(feature = "cuda", feature = "hip"))]
mod accumulate;
use crate::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorElement,
    TensorError,
};

/// A contiguous writable Tensor handle. `clone` and `to_tensor` explicitly share
/// storage; neither freezes it nor creates a snapshot. Use `copy` for independent
/// data. Writes require no uniqueness check, only the short-lived storage borrow.
///
/// Updating values saved by a still-live backward graph is the caller's
/// responsibility. No version checks or copy-on-write are performed.
/// Fill and set use the shared data family on supported CPU/GPU owners.
/// Explicit accumulation and optimizer updates preserve the existing storage.
#[derive(Clone, Debug)]
pub struct TensorMut(Tensor);
impl AsRef<Tensor> for TensorMut {
    fn as_ref(&self) -> &Tensor {
        &self.0
    }
}
impl core::ops::Deref for TensorMut {
    type Target = Tensor;
    fn deref(&self) -> &Tensor {
        &self.0
    }
}
impl TensorMut {
    /// Explicit mutation owns the write. Detach only the local kernel binding,
    /// keeping the caller's leaf identity and storage intact.
    #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
    pub(crate) fn untracked_alias(&mut self) -> Self {
        Self(self.0.detach())
    }
    /// Adopt initialized storage as a dense, zero-offset writable value. This
    /// moves ownership; it does not upgrade an existing read-only Tensor handle.
    pub fn from_storage(storage: crate::Storage, dims: &[usize]) -> Result<Self> {
        storage.require_dense("mutable encoded storage")?;
        storage.require_writable()?;
        let layout = crate::layout::checked_contiguous(storage.len(), dims)?;
        Ok(Self(Tensor::from_storage(storage, layout, 0)?))
    }
    /// Initialize the final allocation directly through the shared data family.
    pub async fn full<T: TensorElement>(value: T, dims: &[usize], device: &Device) -> Result<Self> {
        Ok(Self(crate::data::full(value, dims, device).await?))
    }
    /// Decode row-major little-endian scalar bytes into independent dense storage.
    pub async fn from_le_bytes(bytes: &[u8], dtype: DType, dims: &[usize], device: &Device) -> Result<Self> {
        Ok(Self(crate::bytes::from_le_bytes(bytes, dtype, dims, device).await?))
    }
    /// Decode independent storage on CPU, numerically cast, then upload the final
    /// dtype once. This retains writable ownership of newly imported values; it
    /// does not upgrade an existing read-only Tensor.
    pub async fn from_le_bytes_cast(
        bytes: &[u8],
        source_dtype: DType,
        dtype: DType,
        dims: &[usize],
        device: &Device,
    ) -> Result<Self> {
        let value = crate::bytes::from_le_bytes(bytes, source_dtype, dims, &Device::Cpu).await?;
        Ok(Self(value.to_dtype(dtype).await?.to_device(device).await?))
    }
    pub fn from_vec<T: TensorElement>(values: Vec<T>, dims: &[usize]) -> Result<Self> {
        Ok(Self(Tensor::from_vec(values, dims)?))
    }
    pub fn from_slice<T: TensorElement>(values: &[T], dims: &[usize]) -> Result<Self> {
        Ok(Self(Tensor::from_slice(values, dims)?))
    }
    pub async fn from_slice_on<T: TensorElement>(values: &[T], dims: &[usize], device: &Device) -> Result<Self> {
        Ok(Self(Tensor::from_slice_on(values, dims, device).await?))
    }
    /// Allocate independent, dense values on the source owner, with no backward history.
    /// This is an explicit data copy, not a Tensor-to-mutable ownership upgrade.
    pub async fn copy(source: &Tensor) -> Result<Self> {
        Ok(Self(source.detach().copy().await?))
    }
    pub(crate) async fn copy_in(source: &Tensor, pool: Option<&crate::TensorPool>) -> Result<Self> {
        Ok(Self(crate::data::copy_new_in(source, pool).await?))
    }
    pub(crate) async fn full_in<T: TensorElement>(
        value: T,
        dims: &[usize],
        device: &Device,
        pool: Option<&crate::TensorPool>,
    ) -> Result<Self> {
        Ok(Self(crate::data::full_in(value, dims, device, pool).await?))
    }
    pub fn as_tensor(&self) -> &Tensor {
        &self.0
    }
    pub fn to_tensor(&self) -> Tensor {
        self.0.clone()
    }
    pub fn into_tensor(self) -> Tensor {
        self.0
    }
    /// Mark this logical value using its leaf cotangent convention; other buffers stay untracked
    /// unless the caller explicitly opts in. Tensor aliases share its leaf ID.
    pub fn with_grad(self) -> Result<Self> {
        Ok(Self(self.0.with_grad()?))
    }
    pub fn with_grad_dtype(self, dtype: DType) -> Result<Self> {
        Ok(Self(self.0.with_grad_dtype(dtype)?))
    }

    /// Copy matching logical values into the existing allocation. Strided sources
    /// are read directly. Exact self-assignment is a no-op; other overlapping
    /// layouts require the caller to make an explicit independent copy. Mixed-owner
    /// sources require auto-transfer permission; the destination owner/identity stays.
    pub async fn set(&mut self, source: &Tensor) -> Result<()> {
        self.write(source, "TensorMut::set mutation").await
    }

    /// Copy into a rectangular region of this allocation. The source has the
    /// same rank; its dimensions determine the region's extents. A region whose
    /// trailing axes are partial is not contiguous and is written one contiguous
    /// block at a time. This retains ordinary set ownership, dtype and
    /// overlapping-alias checks.
    pub async fn set_region(&mut self, starts: &[usize], source: &Tensor) -> Result<()> {
        if starts.len() != self.layout().rank() || source.layout().rank() != starts.len() {
            return Err(TensorError::ShapeMismatch.into());
        }
        let mut region = self.0.clone();
        for (axis, &start) in starts.iter().enumerate() {
            region = region.narrow(axis, start, source.layout().dim(axis))?;
        }
        Self(region).write(source, "TensorMut::set_region mutation").await
    }

    async fn write(&mut self, source: &Tensor, action: &'static str) -> Result<()> {
        crate::reject_capture(action)?;
        self.validate_source(source)?;
        if self.shares_storage(source) {
            if self.same_mapping(source) {
                return Ok(());
            }
            return Err(TensorError::AliasedMutation.into());
        }
        let source = crate::transfer::prepare_input(source, self.device()).await?;
        if self.0.layout().is_contiguous() {
            crate::data::copy(&source, &self.0).await
        } else {
            copy_blocks(&source, &self.0).await
        }
    }

    /// Replace all values from host memory without allocating another device
    /// tensor. A successful await proves the copy complete; independent setters
    /// can be polled together with `try_join_all`. Native copies own staging and
    /// retain the destination permission and allocator owner while pending.
    /// Cooperative completion yields; a blocking owner retains its policy.
    /// Dropping a submitted native future drains it, while forgetting retains
    /// its resources. Errors or cancellation may leave changed values. This
    /// explicit mutation preserves tracked-leaf roles and is outside capture.
    pub async fn set_slice<T: TensorElement>(&mut self, values: &[T]) -> Result<()> {
        crate::Upload::new(self, values)?.write().await
    }

    /// Add a matching BF16/F32/F64/Decimal128/Decimal512 contribution, preserving the destination storage
    /// and layout. CPU, CUDA and HIP update initialized storage directly; dynamic
    /// devices use a disjoint Add temporary followed by a shared data copy.
    /// Neither path broadcasts or records a backward graph.
    /// With auto-transfer enabled only the source moves, never the destination.
    pub async fn add_assign(&mut self, source: &Tensor) -> Result<()> {
        crate::capture::reject("TensorMut::add_assign mutation")?;
        self.validate_source(source)?;
        let shared = self.shares_storage(source);
        if shared && !self.same_mapping(source) {
            return Err(TensorError::AliasedMutation.into());
        }
        if !matches!(
            self.dtype(),
            DType::BF16 | DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512
        ) {
            return Err(TensorError::UnsupportedOperation {
                operation: "add_assign",
                dtype: self.dtype(),
            }
            .into());
        }
        let prepared = crate::transfer::prepare_input(source, self.device()).await?;
        let source = prepared.as_ref();
        if !matches!(self.device(), crate::DeviceRef::Cpu) {
            #[cfg(any(feature = "cuda", feature = "hip"))]
            if match self.device() {
                #[cfg(feature = "cuda")]
                crate::DeviceRef::Cuda(_) => true,
                #[cfg(feature = "hip")]
                crate::DeviceRef::Hip(_) => true,
                _ => false,
            } {
                return crate::no_grad(accumulate::add(self, source, shared)).await;
            }
            let updated = crate::no_grad(self.as_tensor().add(source)).await?;
            return self.set(&updated).await;
        }
        // Exact self-add is handled under ONE exclusive borrow, never by forming
        // an immutable input slice and mutable output slice to the same bytes.
        let source_data = if shared { None } else { Some(source.storage().read()?) };
        let mut target_data = self.storage().write()?;
        let dst = target_data.cpu_mut("TensorMut::add_assign")?;
        macro_rules! add {
            ($ty:ty) => {{
                let output = dst.as_mut_ptr().cast::<$ty>();
                let input = match source_data.as_deref() {
                    Some(Allocation::Cpu(src)) => src.as_ptr().cast::<$ty>(),
                    None => output.cast_const(),
                    #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
                    _ => unreachable!("backend checked before borrowing"),
                };
                for i in 0..self.numel() {
                    let at = source.start_offset() + logical_offset(source.layout(), i);
                    // SAFETY: `i < numel` stays inside the offset-0 contiguous destination and `at` inside the
                    // validated source layout; both hold initialized values of this dtype, and an aliased source
                    // has `at == i`.
                    unsafe {
                        output.add(i).write(output.add(i).read() + input.add(at).read());
                    }
                }
            }};
        }
        match self.dtype() {
            DType::BF16 => add!(crate::BF16),
            DType::F32 => add!(f32),
            DType::F64 => add!(f64),
            DType::DECIMAL128 => add!(clumsy_compute::BigDecimal<3>),
            DType::DECIMAL512 => add!(clumsy_compute::BigDecimal<15>),
            dtype => {
                return Err(TensorError::UnsupportedOperation {
                    operation: "add_assign",
                    dtype,
                }
                .into());
            }
        }
        Ok(())
    }

    /// Fill existing storage with a value of exactly its dtype.
    pub async fn fill<T: TensorElement>(&mut self, value: T) -> Result<()> {
        crate::capture::reject("TensorMut::fill mutation")?;
        crate::data::fill(&self.0, value).await
    }

    fn validate_source(&self, source: &Tensor) -> Result<()> {
        if !self.device().same_device(&source.device()) {
            crate::transfer::check_implicit("TensorMut write", &self.0, source)?;
        }
        if self.dtype() != source.dtype() {
            return Err(TensorError::DType {
                expected: self.dtype(),
                actual: source.dtype(),
            }
            .into());
        }
        if !self.layout().dims().eq(source.layout().dims()) {
            return Err(TensorError::ShapeMismatch.into());
        }
        source.storage().require_dense("mutable copy source")?;
        Ok(())
    }
    fn same_mapping(&self, source: &Tensor) -> bool {
        self.storage().allocation_offset() + self.start_offset() * self.dtype().size_in_bytes()
            == source.storage().allocation_offset() + source.start_offset() * source.dtype().size_in_bytes()
            && self.layout().strides().eq(source.layout().strides())
    }
}

/// Row-major logical index to a validated layout's stored-element offset.
/// Called only for an in-bounds logical index (so empty dimensions never divide).
pub(crate) fn logical_offset(layout: &DynLayout, mut index: usize) -> usize {
    let mut offset = 0;
    for axis in (0..layout.rank()).rev() {
        offset += (index % layout.dim(axis)) * layout.stride(axis);
        index /= layout.dim(axis);
    }
    offset
}

impl Tensor {
    /// Reuse a contiguous readable value, or explicitly materialize logical order.
    pub async fn contiguous(&self) -> Result<Self> {
        if self.layout().is_contiguous() {
            if !crate::capture::is_active() {
                return Ok(self.clone());
            }
            // A singleton axis can make a permuted view contiguous. Capture the
            // alias decision so another extent cannot silently require a copy.
            let output = self.capture_fresh_alias();
            crate::capture::view(
                "clumsy.identity",
                || serde_json::json!({}),
                self,
                &output,
                || crate::capture::ShapeRule::Contiguous,
            )?;
            Ok(output)
        } else {
            self.copy_with_shape(|| crate::capture::ShapeRule::Contiguous).await
        }
    }
    /// Explicit independent data copy in logical order; the result is dense.
    pub async fn copy(&self) -> Result<Self> {
        self.copy_with_shape(|| crate::capture::ShapeRule::Preserve { input: 0 })
            .await
    }
    async fn copy_with_shape(&self, shape: impl FnOnce() -> crate::capture::ShapeRule) -> Result<Self> {
        let output = crate::data::copy_new(self).await?;
        let output = if crate::autograd::recording() && self.requires_grad() {
            crate::autograd::builtin::shape(output, self, crate::autograd::builtin::Shape::Copy)?
        } else {
            output
        };
        crate::capture::view("clumsy.view.copy", || serde_json::json!({}), self, &output, shape)?;
        Ok(output)
    }
}

/// Copy `source` into `target`. The copy kernels write a contiguous destination,
/// so a strided target is split along its leading axes until every block is
/// contiguous; a region with full trailing extents stays a single copy. The
/// splits in progress wait on a stack: the walk holds one block per level, as
/// a recursion would, without a future of itself.
async fn copy_blocks(source: &Tensor, target: &Tensor) -> Result<()> {
    struct Split {
        source: Tensor,
        target: Tensor,
        axis: usize,
        next: usize,
    }
    let mut splits = Vec::<Split>::new();
    let mut block_pair = Some((source.clone(), target.clone()));
    loop {
        let (source, target) = match block_pair.take() {
            Some(pair) => pair,
            None => {
                let Some(split) = splits.last_mut() else {
                    return Ok(());
                };
                if split.next == split.target.layout().dim(split.axis) {
                    splits.pop();
                    continue;
                }
                split.next += 1;
                (
                    block(&split.source, split.axis, split.next - 1)?,
                    block(&split.target, split.axis, split.next - 1)?,
                )
            }
        };
        if target.layout().is_contiguous() {
            crate::data::copy(&source, &target).await?;
            continue;
        }
        let axis = (0..target.layout().rank())
            .find(|&axis| target.layout().dim(axis) > 1)
            .expect("a non-contiguous layout has an axis with more than one element");
        splits.push(Split {
            source,
            target,
            axis,
            next: 0,
        });
    }
}

/// The unit-extent slice of `tensor` at `index` along `axis`, as an unrecorded view.
fn block(tensor: &Tensor, axis: usize, index: usize) -> Result<Tensor> {
    let mut dims = tensor.layout().dims().collect::<crate::ShapeVec>();
    dims[axis] = 1;
    let strides = tensor.layout().strides().collect::<crate::ShapeVec>();
    let layout = crate::DynLayout::strided(&dims, &strides)?;
    let offset = index
        .checked_mul(tensor.layout().stride(axis))
        .and_then(|v| v.checked_add(tensor.start_offset()))
        .ok_or(TensorError::StorageBounds)?;
    tensor.view_unrecorded(layout, offset)
}
