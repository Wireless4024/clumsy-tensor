//! By-value matrix ABI shared by host and CUDA entries.
pub use clumsy_compute::TypedKernel as Kernel;
use clumsy_compute::{
    element::packet::Axes,
    memory::{
        Access,
        Global,
        Memory,
        NoAlias,
        ReadOnly,
        ReadWrite,
    },
};

pub(crate) mod sealed {
    pub trait Matmul {}
}

/// Sources are already offset to their logical origins. External metadata is
/// batch dimensions, lhs batch strides, then rhs batch strides, all in elements.
/// Matrix strides preserve transposes, padding and read-only broadcast views.
/// Only the three logical matrix dimensions depend on `D`; storage quantities
/// are wide even when an entry accepts only `u32` coordinates.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct MatmulArgs<T, D = u32, A: Access = ReadOnly> {
    pub lhs: Global<T, A>,
    pub rhs: Global<T, A>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub m: D,
    pub n: D,
    pub k: D,
    pub lhs_strides: [u64; 2],
    pub rhs_strides: [u64; 2],
    pub axes: Global<u64>,
    pub batch_rank: u64,
}
pub type WideMatmulArgs<T> = MatmulArgs<T, u64>;

/// Row and column strides of one matrix operand, in elements.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, clumsy_compute::ShaderArg)]
pub struct MatrixStrides {
    pub row: u32,
    pub column: u32,
}

/// Batch dimensions, then each operand's element strides over them, outermost
/// axis first, for at most [`BatchAxes::CAPACITY`] axes.
pub type BatchAxes = Axes<3, 4>;

/// `m x k` by `k x n` products with three views at their logical origins and
/// inline 32-bit dimensions, strides and batch axes. Unlike [`MatmulArgs`], this
/// packet needs no separate metadata binding. Shader admission bounds the
/// extents and requires the batch axes to fit the packet.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct InlineMatmulArgs<T> {
    pub lhs: Global<T>,
    pub rhs: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// Strides of the `m x k` left operand.
    pub lhs_strides: MatrixStrides,
    /// Strides of the `k x n` right operand.
    pub rhs_strides: MatrixStrides,
    /// Matrices in the output: the product of the batch dimensions, one for a
    /// single product.
    pub batches: u32,
    /// Where each matrix of the batch starts in the operands. Flat for a
    /// single product. An operand that every matrix shares has stride zero.
    pub batch_axes: BatchAxes,
}
impl<T> Copy for InlineMatmulArgs<T> {}
impl<T> Clone for InlineMatmulArgs<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> InlineMatmulArgs<T> {
    /// Whether the staged ALU tile computes this product: one matrix whose
    /// left operand is dense and row-major and whose right operand is dense
    /// and either row-major or [transposed](Self::transposed). A batch or any
    /// other layout takes the reference worker. The admission and the entry
    /// ask this one question, so a launch counts the invocations of the
    /// worker that runs.
    #[inline(always)]
    pub fn tiled(&self) -> bool {
        self.dense_rows() && (self.transposed() || self.rhs_strides.row == self.n && self.rhs_strides.column == 1)
    }
    /// Whether the tile reads the right operand as it lies in memory, `[n, k]`:
    /// the layout of a weight stored `[out, in]` under activations `[.., in]`.
    /// As [`alu::tiled`](clumsy_compute::nn::gemm::alu::tiled) decides for a
    /// native packet, the tile transposes a panel only under an output that
    /// covers at least one whole tile.
    #[inline(always)]
    pub fn transposed(&self) -> bool {
        self.dense_rows()
            && self.m >= clumsy_compute::nn::gemm::alu::BM as u32
            && self.n >= clumsy_compute::nn::gemm::alu::BN as u32
            && self.rhs_strides.row == 1
            && self.rhs_strides.column == self.k
    }
    /// One nonempty product whose left operand is dense and row-major, which
    /// either form of the tile stages.
    #[inline(always)]
    fn dense_rows(&self) -> bool {
        self.batches == 1
            && self.m > 0
            && self.n > 0
            && self.k > 0
            && self.lhs_strides.row == self.k
            && self.lhs_strides.column == 1
    }
}
impl<T> clumsy_compute::nn::gemm::Dense<T> for InlineMatmulArgs<T> {
    type Dim = u64;
    type LhsMemory = Global<T>;
    type RhsMemory = Global<T>;
    type OutputMemory = Global<T, ReadWrite>;
    type AxesMemory = Global<u64>;
    fn lhs(&self) -> Self::LhsMemory {
        self.lhs
    }
    fn rhs(&self) -> Self::RhsMemory {
        self.rhs
    }
    fn output(&self) -> Self::OutputMemory {
        self.output
    }
    /// An admitted packet's element count fits 32 bits.
    fn len(&self) -> u64 {
        u64::from(self.batches.wrapping_mul(self.m).wrapping_mul(self.n))
    }
    fn m(&self) -> u64 {
        u64::from(self.m)
    }
    fn n(&self) -> u64 {
        u64::from(self.n)
    }
    fn k(&self) -> u64 {
        u64::from(self.k)
    }
    fn lhs_strides(&self) -> [u64; 2] {
        [u64::from(self.lhs_strides.row), u64::from(self.lhs_strides.column)]
    }
    fn rhs_strides(&self) -> [u64; 2] {
        [u64::from(self.rhs_strides.row), u64::from(self.rhs_strides.column)]
    }
    /// The packet has no table: [`Self::batch_offsets`] reads its inline axes.
    fn axes(&self) -> Self::AxesMemory {
        Global::dangling()
    }
    /// Zero for a batch as well, since no table holds its axes: the batch
    /// count is `batches`, and [`Self::tiled`] decides the tile instead of a
    /// reader that takes rank zero for one matrix.
    fn batch_rank(&self) -> u64 {
        0
    }
    #[inline(always)]
    unsafe fn batch_offsets(&self, batch: usize) -> (usize, usize) {
        // SAFETY: an admitted packet's axes are flat or inline and describe
        // `batches` matrices, and the caller keeps `batch` below that count.
        let [lhs, rhs] = unsafe { self.batch_axes.offsets::<2>(batch, self.batches as usize) };
        (lhs, rhs)
    }
}

/// The output elements of an inline packet's shape, and the elements its
/// strides reach in each operand across every matrix of the batch; an empty
/// contraction reaches none. `None` when the output is empty, or when the
/// batch axes are kept in a table, are more than the packet holds, hold an
/// axis of no matrices or do not hold `batches` matrices. Sums saturate.
#[clumsy_compute::kernel(plan)]
pub(crate) fn inline_extents(
    [m, n, k]: [u32; 3],
    strides: [MatrixStrides; 2],
    batches: u32,
    axes: &BatchAxes,
) -> Option<(u64, [u64; 2])> {
    let (m, n, k) = (u64::from(m), u64::from(n), u64::from(k));
    let rank = axes.rank();
    if axes.is_indirect() || rank > BatchAxes::CAPACITY {
        return None;
    }
    // SAFETY: the axes are flat or inline, and a flat packet's planes are zeros.
    let [dims, lhs_strides, rhs_strides] = unsafe { axes.inline_planes() };
    // The matrices of the batch, and how far its last one starts into each operand.
    let (mut held, mut reach) = (1u64, [0u64; 2]);
    for axis in 0..rank {
        let dim = u64::from(dims[axis]);
        if dim == 0 {
            return None;
        }
        // Each product fits 64 bits; the running values need not.
        held = held.saturating_mul(dim);
        reach[0] = reach[0].saturating_add((dim - 1) * u64::from(lhs_strides[axis]));
        reach[1] = reach[1].saturating_add((dim - 1) * u64::from(rhs_strides[axis]));
    }
    if m == 0 || n == 0 || held != u64::from(batches) {
        return None;
    }
    let extent = |rows: u64, columns: u64, strides: MatrixStrides, reach: u64| {
        if k == 0 {
            0
        } else {
            reach
                .saturating_add((rows - 1) * u64::from(strides.row))
                .saturating_add((columns - 1) * u64::from(strides.column) + 1)
        }
    };
    Some((
        held.saturating_mul(m * n),
        [extent(m, k, strides[0], reach[0]), extent(k, n, strides[1], reach[1])],
    ))
}

impl<T> WideMatmulArgs<T> {
    /// Host-side packet selection. A failed conversion leaves the wide work valid.
    pub fn try_narrow(&self) -> Option<MatmulArgs<T>> {
        Some(MatmulArgs {
            m: self.m.try_into().ok()?,
            n: self.n.try_into().ok()?,
            k: self.k.try_into().ok()?,
            lhs: self.lhs,
            rhs: self.rhs,
            output: self.output,
            len: self.len,
            lhs_strides: self.lhs_strides,
            rhs_strides: self.rhs_strides,
            axes: self.axes,
            batch_rank: self.batch_rank,
        })
    }
}
impl<T, D> MatmulArgs<T, D> {
    /// # Safety
    /// The complete GEMM invocation keeps every physical input byte read
    /// unwritten and its output disjoint from those bytes. The readers may
    /// overlap. No reference is created, including for empty or strided inputs.
    #[inline(always)]
    pub(crate) unsafe fn noalias_inputs(self) -> MatmulArgs<T, D, NoAlias> {
        MatmulArgs {
            lhs: unsafe { Global::new_noalias(self.lhs.as_ptr()) },
            rhs: unsafe { Global::new_noalias(self.rhs.as_ptr()) },
            output: self.output,
            len: self.len,
            m: self.m,
            n: self.n,
            k: self.k,
            lhs_strides: self.lhs_strides,
            rhs_strides: self.rhs_strides,
            axes: self.axes,
            batch_rank: self.batch_rank,
        }
    }
    pub fn with_metadata(mut self, axes: *const u64) -> Self {
        self.axes = Global::new(axes);
        self
    }
}
pub trait MatmulKernel: clumsy_compute::Scalar + sealed::Matmul {
    const KERNEL: Kernel<WideMatmulArgs<Self>>;
}
impl<T: MatmulKernel> WideMatmulArgs<T> {
    pub fn kernel(&self) -> Kernel<Self> {
        T::KERNEL
    }
    pub fn kernel_params(&self) -> [*mut core::ffi::c_void; 1] {
        clumsy_compute::kernel_params(self)
    }
    #[cfg(clumsy_host)]
    /// # Safety
    /// All arguments satisfy matmul::map's complete data and metadata contract.
    pub unsafe fn dispatch(self) {
        self.kernel().dispatch(self);
    }
}

/// NN's host and native-CUDA ABI exposes raw Global memory handles.
impl<T, D: Copy, A: Access> clumsy_compute::nn::gemm::Dense<T> for MatmulArgs<T, D, A> {
    type Dim = D;
    type LhsMemory = Global<T, A>;
    type RhsMemory = Global<T, A>;
    type OutputMemory = Global<T, ReadWrite>;
    type AxesMemory = Global<u64>;
    fn lhs(&self) -> Self::LhsMemory {
        self.lhs
    }
    fn rhs(&self) -> Self::RhsMemory {
        self.rhs
    }
    fn output(&self) -> Self::OutputMemory {
        self.output
    }
    fn len(&self) -> u64 {
        self.len
    }
    fn m(&self) -> D {
        self.m
    }
    fn n(&self) -> D {
        self.n
    }
    fn k(&self) -> D {
        self.k
    }
    fn lhs_strides(&self) -> [u64; 2] {
        self.lhs_strides
    }
    fn rhs_strides(&self) -> [u64; 2] {
        self.rhs_strides
    }
    fn axes(&self) -> Self::AxesMemory {
        self.axes
    }
    fn batch_rank(&self) -> u64 {
        self.batch_rank
    }
}
