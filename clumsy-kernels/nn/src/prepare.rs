//! Validate matrix shapes and own batch metadata before binding either backend.
use crate::arguments::MatmulArgs;
use alloc::{
    boxed::Box,
    vec::Vec,
};
use clumsy_compute::{
    DynLayout,
    LayoutError,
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
/// is borrowed by CPU args, or uploaded and rebound for device execution.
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
    /// Bind physical origins to the logical GEMM traversal. Empty outputs
    /// use no matrix dimensions. Replace only unrepresentable, unused fields
    /// with zero; the logical traversal stays wide. Rebind `axes` on device.
    pub fn gemm<A, B, D>(
        &self,
        lhs: *const A,
        rhs: *const B,
        output: *mut D,
    ) -> Result<crate::gemm::GemmArgs<A, B, D>, LayoutError> {
        let t = self.traversal();
        let empty = t.len == 0;
        let narrow = |x: u64, unused: bool| match u32::try_from(x) {
            Ok(value) => Ok(value),
            Err(_) if unused => Ok(0),
            Err(_) => Err(LayoutError::ArithmeticOverflow),
        };
        let stride = |x, extent| narrow(x, empty || t.k == 0 || extent <= 1);
        Ok(crate::gemm::GemmArgs {
            lhs: Global::new(lhs),
            rhs: Global::new(rhs),
            output: Global::new_mut(output),
            axes: Global::new(self.axes.as_ptr()),
            len: t.len,
            m: narrow(t.m, empty)?,
            n: narrow(t.n, empty)?,
            k: narrow(t.k, empty)?,
            batch_rank: narrow(t.batch_dims.len() as u64, empty)?,
            lhs_strides: [stride(t.lhs_strides[0], t.m)?, stride(t.lhs_strides[1], t.k)?],
            rhs_strides: [stride(t.rhs_strides[0], t.k)?, stride(t.rhs_strides[1], t.n)?],
        })
    }
    pub fn bind<T>(&self, lhs: *const T, rhs: *const T, output: *mut T) -> MatmulArgs<T> {
        let matrix_axis = self.output.rank() - 2;
        MatmulArgs {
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
}
