use crate::{
    IndexOp,
    arguments::{
        IndexArgs,
        IndexKernel,
        IndexValue,
    },
};
use alloc::vec::Vec;
use clumsy_compute::{
    DynLayout,
    LayoutError,
    TypedKernel,
    memory::Global,
    prepared_axes::PreparedAxes,
};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum IndexError {
    #[error("{0}")]
    Layout(#[from] LayoutError),
    #[error("indexing axis is outside the input rank")]
    Axis,
    #[error("indexing shapes are incompatible")]
    Shape,
}
/// Validated shapes and strided offsets, shared by CPU, native dispatch and tests.
pub struct PreparedIndex {
    operation: IndexOp,
    output: DynLayout,
    axes: PreparedAxes<3>,
    axis: usize,
    left: usize,
    right: usize,
    source_dim: usize,
    output_dim: usize,
    read_slice: usize,
    validate: bool,
}
impl PreparedIndex {
    pub fn new(
        operation: IndexOp,
        source: &DynLayout,
        indices: &DynLayout,
        base: Option<&DynLayout>,
        axis: usize,
    ) -> Result<Self, IndexError> {
        let rank = source.rank();
        if axis >= rank {
            return Err(IndexError::Axis);
        }
        if operation.updates() != base.is_some() {
            return Err(IndexError::Shape);
        }
        if operation.vector_indices() {
            if indices.rank() != 1 || (operation.updates() && indices.numel() != source.dim(axis)) {
                return Err(IndexError::Shape);
            }
        } else if indices.rank() != rank {
            return Err(IndexError::Shape);
        }
        let output = match operation {
            IndexOp::IndexSelect => {
                let mut dims = Vec::new();
                dims.try_reserve_exact(rank)
                    .map_err(|_| LayoutError::AllocationFailed)?;
                dims.extend(source.dims());
                dims[axis] = indices.numel();
                DynLayout::contiguous(&dims)?
            }
            IndexOp::Gather => {
                if (0..rank).any(|a| a != axis && indices.dim(a) > source.dim(a)) {
                    return Err(IndexError::Shape);
                }
                DynLayout::contiguous(indices)?
            }
            _ => {
                let base = base.unwrap();
                if base.rank() != rank || (0..rank).any(|a| a != axis && base.dim(a) != source.dim(a)) {
                    return Err(IndexError::Shape);
                }
                if !operation.vector_indices() && !indices.dims().eq(source.dims()) {
                    return Err(IndexError::Shape);
                }
                DynLayout::contiguous(base)?
            }
        };
        let (left, right) = if output.numel() == 0 {
            (0, 0)
        } else {
            // For a nonempty, checked contiguous layout, every partial product fits.
            (output.dims().take(axis).product(), output.stride(axis))
        };
        let axes = PreparedAxes::<3>::reserve(rank)?;
        let output_dim = output.dim(axis);
        let mut selected_axis = axis;
        let mut dimensions: Vec<[usize; 4]> = Vec::new();
        dimensions
            .try_reserve_exact(rank)
            .map_err(|_| LayoutError::AllocationFailed)?;
        // Empty layouts permit arbitrary strides. No source/index element is
        // addressed in that case, so do not evaluate their unused offset products.
        for (a, size) in output.dims().enumerate() {
            let source_stride = if source.is_empty() { 0 } else { source.stride(a) };
            let index_stride = if indices.is_empty() {
                0
            } else if operation.vector_indices() {
                if a == axis { indices.stride(0) } else { 0 }
            } else {
                indices.stride(a)
            };
            let dim = [size, source_stride, index_stride, base.map_or(0, |b| b.stride(a))];
            if !operation.updates() && output.numel() != 0 {
                if a == axis {
                    selected_axis = dimensions.len();
                } else {
                    if dim[0] == 1 {
                        continue;
                    }
                    let previous_axis = a > axis && dimensions.len() - 1 == selected_axis;
                    if let Some(previous) = dimensions.last_mut()
                        && !previous_axis
                        && dim[0].checked_mul(dim[1]) == Some(previous[1])
                        && dim[0].checked_mul(dim[2]) == Some(previous[2])
                    {
                        previous[0] *= dim[0];
                        previous[1] = dim[1];
                        previous[2] = dim[2];
                        continue;
                    }
                }
            }
            dimensions.push(dim);
        }
        let rank = dimensions.len();
        let last = dimensions[rank - 1];
        let read_slice = if !operation.updates()
            && output.numel() != 0
            && selected_axis != rank - 1
            && last[1] == 1
            && last[2] == 0
            && last[0] > 1
        {
            last[0]
        } else {
            0
        };
        let axes = PreparedAxes::wide_in(axes, dimensions.iter().map(|dim| (dim[0], [dim[1], dim[2], dim[3]])))?;
        let validate = if operation.updates() {
            source.numel() != 0
        } else {
            output.numel() != 0
        };
        Ok(Self {
            operation,
            output,
            axes,
            axis: selected_axis,
            left,
            right,
            source_dim: source.dim(axis),
            output_dim,
            read_slice,
            validate,
        })
    }
    pub fn operation(&self) -> IndexOp {
        self.operation
    }
    pub fn output_layout(&self) -> &DynLayout {
        &self.output
    }
    pub fn metadata(&self) -> &[u64] {
        self.axes.words()
    }
    pub fn needs_validation(&self) -> bool {
        self.validate
    }
    pub fn index_bound(&self) -> usize {
        if self.operation.updates() {
            self.output_dim
        } else {
            self.source_dim
        }
    }
    pub fn work(&self) -> usize {
        if self.operation.updates() {
            self.left * self.right
        } else {
            self.output.numel()
        }
    }
    fn atomic_kernel<I: IndexKernel<T>, T: IndexValue>(&self) -> Option<TypedKernel<IndexArgs<I, T>>> {
        let axes = self.axes.words();
        let source_len = self.left * self.source_dim * self.right;
        let output_len = self.output.numel();
        // Two launches amortize from 16K elements for row-major axis-zero
        // updates. Keep the fused path for small work, last axes and transposes.
        if self.operation != IndexOp::ScatterAdd
            || axes.len() != 8
            || self.axis != 0
            || source_len < 16384
            || output_len < 16384
            || source_len > u32::MAX as usize
            || output_len > u32::MAX as usize
            || (1..4).any(|field| axes[field * 2] < axes[field * 2 + 1])
        {
            return None;
        }
        I::atomic_scatter_add()
    }
    /// Select the CPU/CUDA/HIP entry used for every packet from `passes`.
    pub fn kernel<I: IndexKernel<T>, T: IndexValue>(&self) -> TypedKernel<IndexArgs<I, T>> {
        self.atomic_kernel::<I, T>()
            .unwrap_or_else(|| I::kernel(self.operation))
    }
    /// Submit both returned packets to `kernel` in order for a complete operation.
    pub fn passes<I: IndexKernel<T>, T: IndexValue>(
        &self,
        mut args: IndexArgs<I, T>,
    ) -> (IndexArgs<I, T>, Option<IndexArgs<I, T>>) {
        if self.atomic_kernel::<I, T>().is_none() {
            return (args, None);
        }
        args.update_phase = 1;
        let mut update = args;
        update.update_phase = 2;
        (args, Some(update))
    }
    pub fn bind<I, T>(&self, source: *const T, indices: *const I, base: *const T, output: *mut T) -> IndexArgs<I, T> {
        IndexArgs {
            source: Global::new(source),
            indices: Global::new(indices),
            base: Global::new(base),
            output: Global::new_mut(output),
            axes: clumsy_compute::element::packet::Axes::external(
                Global::new(self.axes.words().as_ptr()),
                self.axes.words().len() / 4,
            ),
            axis: self.axis as u64,
            left: self.left as u64,
            source_dim: self.source_dim as u64,
            output_dim: self.output_dim as u64,
            right: self.right as u64,
            read_slice: self.read_slice as u64,
            update_phase: 0,
        }
    }
}
