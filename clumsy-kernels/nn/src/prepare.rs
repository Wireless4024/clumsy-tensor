//! Validate matrix shapes and own batch metadata before binding either backend.
use crate::arguments::{
    BatchAxes,
    InlineMatmulArgs,
    MatrixStrides,
    WideMatmulArgs,
};
use alloc::{
    boxed::Box,
    vec::Vec,
};
use clumsy_compute::{
    DynLayout,
    LayoutError,
    element::packet::Dividers,
    memory::Global,
};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PrepareError {
    #[error("{0}")]
    Layout(LayoutError),
    #[error("matmul requires rank at least two, got {lhs} and {rhs}")]
    Rank { lhs: usize, rhs: usize },
    #[error("matmul inner dimensions differ: {lhs} and {rhs}")]
    Inner { lhs: usize, rhs: usize },
    #[error("cannot broadcast batch axis {axis}: {lhs} against {rhs}")]
    Broadcast { axis: usize, lhs: usize, rhs: usize },
}
impl From<LayoutError> for PrepareError {
    fn from(value: LayoutError) -> Self {
        Self::Layout(value)
    }
}

/// Shapes and strides only: no data ownership, dtype or device policy. Metadata
/// is borrowed by bound CPU args, or uploaded and rebound before CUDA execution;
/// an inline packet carries its own simplified copy of the batch axes.
pub struct PreparedMatmul {
    output: DynLayout,
    k: usize,
    strides: [[u64; 2]; 2],
    axes: Box<[u64]>,
}

/// Borrowed, allocation-free matrix traversal, independent of native arguments.
///
/// Output is contiguous. All input strides are in elements, relative to each
/// input's logical origin. Batch slices have equal lengths and retain the
/// prepared broadcast mapping, including zero strides for broadcast inputs.
/// An all-singleton batch prefix is omitted from execution; the full logical
/// shape remains available through [`PreparedMatmul::output_layout`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MatmulTraversal<'a> {
    /// Total number of output elements across all batches.
    pub len: u64,
    /// Output rows per matrix.
    pub m: u64,
    /// Output columns per matrix.
    pub n: u64,
    /// Contraction dimension shared by the inputs.
    pub k: u64,
    /// Lhs strides for `[m, k]`.
    pub lhs_strides: [u64; 2],
    /// Rhs strides for `[k, n]`.
    pub rhs_strides: [u64; 2],
    pub batch_dims: &'a [u64],
    pub lhs_batch_strides: &'a [u64],
    pub rhs_batch_strides: &'a [u64],
}

impl PreparedMatmul {
    pub fn new(lhs: &DynLayout, rhs: &DynLayout) -> Result<Self, PrepareError> {
        if lhs.rank() < 2 || rhs.rank() < 2 {
            return Err(PrepareError::Rank {
                lhs: lhs.rank(),
                rhs: rhs.rank(),
            });
        }
        let (a, b) = (lhs.rank() - 2, rhs.rank() - 2);
        let (m, k, n) = (lhs.dim(a), lhs.dim(a + 1), rhs.dim(b + 1));
        if k != rhs.dim(b) {
            return Err(PrepareError::Inner {
                lhs: k,
                rhs: rhs.dim(b),
            });
        }
        let rank = a.max(b);
        let count = rank
            .checked_mul(3)
            .filter(|&count| count <= isize::MAX as usize / 8)
            .ok_or(LayoutError::ArithmeticOverflow)?;
        let mut dims = Vec::new();
        dims.try_reserve_exact(rank + 2)
            .map_err(|_| LayoutError::AllocationFailed)?;
        let mut axes = Vec::new();
        axes.try_reserve_exact(count)
            .map_err(|_| LayoutError::AllocationFailed)?;
        axes.resize(count, 0);
        for axis in 0..rank {
            let left = axis.checked_sub(rank - a);
            let right = axis.checked_sub(rank - b);
            let x = left.map_or(1, |i| lhs.dim(i));
            let y = right.map_or(1, |i| rhs.dim(i));
            let dim = if x == y || y == 1 {
                x
            } else if x == 1 {
                y
            } else {
                return Err(PrepareError::Broadcast { axis, lhs: x, rhs: y });
            };
            dims.push(dim);
            axes[axis] = dim as u64;
            axes[rank + axis] = left.filter(|_| x != 1).map_or(0, |i| lhs.stride(i) as u64);
            axes[2 * rank + axis] = right.filter(|_| y != 1).map_or(0, |i| rhs.stride(i) as u64);
        }
        if dims.iter().all(|&dim| dim == 1) {
            axes.clear();
        }
        dims.extend_from_slice(&[m, n]);
        let output = DynLayout::contiguous(&dims)?;
        let strides = [
            [lhs.stride(a) as u64, lhs.stride(a + 1) as u64],
            [rhs.stride(b) as u64, rhs.stride(b + 1) as u64],
        ];
        Ok(Self {
            output,
            k,
            strides,
            axes: axes.into_boxed_slice(),
        })
    }
    pub fn output_layout(&self) -> &DynLayout {
        &self.output
    }
    pub fn into_output_layout(self) -> DynLayout {
        self.output
    }
    /// Inspect validated matrix and batch traversal without binding data pointers.
    pub fn traversal(&self) -> MatmulTraversal<'_> {
        let rank = self.axes.len() / 3;
        let matrix_axis = self.output.rank() - 2;
        let (batch_dims, strides) = self.axes.split_at(rank);
        let (lhs_batch_strides, rhs_batch_strides) = strides.split_at(rank);
        MatmulTraversal {
            len: self.output.numel() as u64,
            m: self.output.dim(matrix_axis) as u64,
            n: self.output.dim(matrix_axis + 1) as u64,
            k: self.k as u64,
            lhs_strides: self.strides[0],
            rhs_strides: self.strides[1],
            batch_dims,
            lhs_batch_strides,
            rhs_batch_strides,
        }
    }
    pub fn metadata(&self) -> &[u64] {
        &self.axes
    }
    pub fn bind<T>(&self, lhs: *const T, rhs: *const T, output: *mut T) -> WideMatmulArgs<T> {
        let matrix_axis = self.output.rank() - 2;
        WideMatmulArgs {
            lhs: Global::new(lhs),
            rhs: Global::new(rhs),
            output: Global::new_mut(output),
            len: self.output.numel() as u64,
            m: self.output.dim(matrix_axis) as u64,
            n: self.output.dim(matrix_axis + 1) as u64,
            k: self.k as u64,
            lhs_strides: self.strides[0],
            rhs_strides: self.strides[1],
            axes: Global::new(self.axes.as_ptr()),
            batch_rank: (self.axes.len() / 3) as u64,
        }
    }
    /// The packet for an entry that reads no batch table, with the batch in
    /// its simplest form: an axis of one matrix is dropped, the innermost
    /// axes become rows of the left operand where the right one is shared and
    /// the rows continue from one matrix into the next, and neighbouring axes
    /// that are contiguous in both operands become one. The output's elements
    /// keep their order, so a stack of row vectors against one matrix is a
    /// single product with more rows.
    ///
    /// There is no packet when more than [`BatchAxes::CAPACITY`] axes remain
    /// or a dimension or stride does not fit 32 bits; the entry's admission
    /// judges the extents.
    pub fn bind_inline<T>(&self, lhs: *const T, rhs: *const T, output: *mut T) -> Option<InlineMatmulArgs<T>> {
        const CAPACITY: usize = BatchAxes::CAPACITY;
        let traversal = self.traversal();
        let narrow = |value: u64| u32::try_from(value).ok();
        let strides = |[row, column]: [u64; 2]| {
            Some(MatrixStrides {
                row: narrow(row)?,
                column: narrow(column)?,
            })
        };
        let mut m = traversal.m;
        // Dimension, left stride and right stride of each axis kept, innermost first.
        let (mut kept, mut count) = ([[0u64; 3]; CAPACITY], 0);
        let mut rows = true;
        for axis in (0..traversal.batch_dims.len()).rev() {
            let [dim, left, right] = [
                traversal.batch_dims[axis],
                traversal.lhs_batch_strides[axis],
                traversal.rhs_batch_strides[axis],
            ];
            if dim == 1 {
                continue;
            }
            if rows && right == 0 && m.checked_mul(traversal.lhs_strides[0]) == Some(left) {
                m = m.checked_mul(dim)?;
                continue;
            }
            rows = false;
            if let Some(inner) = kept[..count].last_mut()
                && inner[0].checked_mul(inner[1]) == Some(left)
                && inner[0].checked_mul(inner[2]) == Some(right)
            {
                inner[0] = inner[0].checked_mul(dim)?;
                continue;
            }
            if count == CAPACITY {
                return None;
            }
            kept[count] = [dim, left, right];
            count += 1;
        }
        let (mut planes, mut batches) = ([[0u32; CAPACITY]; 3], 1u64);
        for (axis, values) in kept[..count].iter().rev().enumerate() {
            for (plane, value) in planes.iter_mut().zip(values) {
                plane[axis] = narrow(*value)?;
            }
            batches = batches.checked_mul(values[0])?;
        }
        let [dims, left, right] = &planes;
        Some(InlineMatmulArgs {
            lhs: Global::new(lhs),
            rhs: Global::new(rhs),
            output: Global::new_mut(output),
            m: narrow(m)?,
            n: narrow(traversal.n)?,
            k: narrow(traversal.k)?,
            lhs_strides: strides(traversal.lhs_strides)?,
            rhs_strides: strides(traversal.rhs_strides)?,
            batches: narrow(batches)?,
            batch_axes: BatchAxes::inline(&dims[..count], [&left[..count], &right[..count]], Dividers::None),
        })
    }
}
