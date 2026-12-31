//! By-value reduction ABI shared by host and device entries.
pub use clumsy_compute::TypedKernel as Kernel;
use clumsy_compute::{
    element::packet::Axes,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
};
pub(crate) mod sealed {
    pub trait Reduce {}
}

/// Metadata contains rank dimensions followed by rank source strides. Retained
/// axes come first, then reduced axes; each group keeps its original axis order.
/// Source points at its logical origin; output is dense and disjoint. Index
/// reductions write U32 rather than the source element type.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ReduceArgs<T, O = T> {
    pub source: Global<T>,
    pub output: Global<O, ReadWrite>,
    pub len: u64,
    pub reduced_len: u64,
    pub axes: Global<u64>,
    pub rank: u64,
    pub kept_rank: u64,
}
impl<T, O> Copy for ReduceArgs<T, O> {}
impl<T, O> Clone for ReduceArgs<T, O> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, O> ReduceArgs<T, O> {
    pub fn with_metadata(mut self, axes: *const u64) -> Self {
        self.axes = Global::new(axes);
        self
    }
}
pub trait ReduceKernel: clumsy_compute::Scalar + sealed::Reduce {
    const KERNEL: Kernel<ReduceArgs<Self>>;
    const FULL_SUM: Kernel<FullSumArgs<Self>>;
    /// The full sum of a packet that carries its axes; see [`InlineAxes`].
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    const FULL_SUM_INLINE: Kernel<FullSumArgs<Self, InlineAxes>>;
    const COLUMN_SUM: Kernel<ColumnSumArgs<Self>>;
}
impl<T: ReduceKernel> ReduceArgs<T> {
    pub fn kernel(&self) -> Kernel<Self> {
        T::KERNEL
    }
    #[cfg(clumsy_host)]
    /// # Safety
    /// All arguments satisfy sum::map's complete data and metadata contract.
    pub unsafe fn dispatch(self) {
        self.kernel().dispatch(self);
    }
}

/// How a full sum finds its elements in a layout that is not dense.
pub trait SumAxes: Copy {
    /// The source offset of logical element `index`.
    ///
    /// # Safety
    /// The metadata describes `rank >= 2` axes of positive dimensions whose
    /// product is `len`, `index` is below `len`, the offset fits `usize` and,
    /// for a borrowed table, its words are readable on this processor.
    unsafe fn offset(&self, rank: usize, len: usize, index: usize) -> usize;
    /// The source stride of a layout of one axis.
    ///
    /// # Safety
    /// The metadata describes one axis, readable as for [`Self::offset`].
    unsafe fn stride(&self) -> usize;
}
/// A borrowed table of `rank` dimensions followed by `rank` strides, fastest
/// axis first.
impl SumAxes for Global<u64> {
    #[inline(always)]
    unsafe fn offset(&self, rank: usize, _: usize, mut index: usize) -> usize {
        unsafe {
            let mut at = 0;
            for axis in 0..rank - 1 {
                let dim = core::num::NonZeroUsize::new_unchecked(self.get(axis) as usize).get();
                at += (index % dim) * self.get(rank + axis) as usize;
                index /= dim;
            }
            at + index * self.get(2 * rank - 1) as usize
        }
    }
    #[inline(always)]
    unsafe fn stride(&self) -> usize {
        unsafe { self.get(1) as usize }
    }
}
/// Up to six 32-bit dimensions and strides carried in the packet itself,
/// slowest axis first as the pointwise packets hold theirs. The inline shader
/// entry needs no axes binding; the table form reads U64 words separately.
pub type InlineAxes = Axes<2>;
impl SumAxes for InlineAxes {
    #[inline(always)]
    unsafe fn offset(&self, _: usize, len: usize, index: usize) -> usize {
        unsafe { self.offsets::<1>(index, len)[0] }
    }
    #[inline(always)]
    unsafe fn stride(&self) -> usize {
        unsafe { self.inline_planes()[1][0] as usize }
    }
}

/// One workgroup per interleaved full-sum partition. Rank zero denotes dense input;
/// otherwise axes holds the dimensions and source strides its [`SumAxes`]
/// reads. Source points at its logical origin. Output has parts disjoint
/// scalar slots. A vectorized pass needs at least four logical work items to
/// cover its head and tail elements.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct FullSumArgs<T, A = Global<u64>> {
    pub source: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub axes: A,
    pub len: u64,
    pub rank: u64,
    pub parts: u64,
    /// Logical participants per partition. A workgroup can be wider.
    pub work_items: u32,
    pub vectorize: u32,
    pub final_pass: u32,
    /// Initialized tail of the launch packet.
    pub reserved: u32,
}
impl<T, A: Copy> Copy for FullSumArgs<T, A> {}
impl<T, A: Copy> Clone for FullSumArgs<T, A> {
    fn clone(&self) -> Self {
        *self
    }
}

/// F64 sum of locally widened squares. The first pass reads contiguous T;
/// the final pass reads initialized F64 partials through its separate pointer.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct SumSquaresF64Args<T> {
    pub source: Global<T>,
    pub partial_source: Global<f64>,
    pub output: Global<f64, ReadWrite>,
    pub len: u64,
    pub parts: u64,
    /// Logical participants per partition. A workgroup can be wider.
    pub work_items: u32,
    pub vectorize: u32,
    pub final_pass: u32,
    pub reserved: u32,
}
impl<T> Copy for SumSquaresF64Args<T> {}
impl<T> Clone for SumSquaresF64Args<T> {
    fn clone(&self) -> Self {
        *self
    }
}
pub trait SumSquaresF64Kernel: clumsy_compute::Scalar + sealed::Reduce {
    const SUM_SQUARES_F64: Kernel<SumSquaresF64Args<Self>>;
}

/// Batched two-axis sums, canonicalized as reduced rows and retained columns.
/// Source starts at the logical origin. Partials are
/// `[batch][output group][partition][x lane][vector component]`.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ColumnSumArgs<T> {
    pub source: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub columns: u64,
    pub rows: u64,
    pub column_stride: u64,
    pub row_stride: u64,
    pub batches: u64,
    pub batch_stride: u64,
    pub parts: u32,
    pub height: u32,
    pub output_vec: u32,
    pub reduce_x: u32,
    pub final_pass: u32,
    /// Initialized tail of the native launch packet.
    pub reserved: [u8; align_of::<u64>() - size_of::<u32>()],
}
impl<T> Copy for ColumnSumArgs<T> {}
impl<T> Clone for ColumnSumArgs<T> {
    fn clone(&self) -> Self {
        *self
    }
}

/// One batch of the workgroup-Y column schedule, independent of its term storage.
/// Partial slots are `[output group][partition][x lane][vector component]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ColumnOutput {
    pub columns: u64,
    pub rows: u64,
    pub parts: u32,
    pub height: u32,
    pub output_vec: u32,
    pub final_pass: u32,
}
impl ColumnOutput {
    pub(crate) fn from_args<T>(args: &ColumnSumArgs<T>) -> Self {
        Self {
            columns: args.columns,
            rows: args.rows,
            parts: args.parts,
            height: args.height,
            output_vec: args.output_vec,
            final_pass: args.final_pass,
        }
    }
    /// Number of partial scalars needed between passes, or zero for one pass.
    pub fn scratch_len(&self) -> usize {
        if self.parts > 1 {
            (self.columns.div_ceil(32 * u64::from(self.output_vec))
                * u64::from(self.parts)
                * 32
                * u64::from(self.output_vec)) as usize
        } else {
            0
        }
    }
}

/// Row operations over a dense `[rows, cols]` matrix, one job per row.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct RowArgs<T> {
    pub source: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
}
impl<T> Copy for RowArgs<T> {}
impl<T> Clone for RowArgs<T> {
    fn clone(&self) -> Self {
        *self
    }
}
/// Two ordered passes over contiguous partitions of one F32 row. `partials`
/// has `parts` slots, overwritten by the totals pass before the scan pass.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ScanArgs {
    pub source: Global<f32>,
    pub output: Global<f32, ReadWrite>,
    pub partials: Global<f32, ReadWrite>,
    pub cols: u64,
    pub part_cols: u64,
    pub parts: u32,
    pub reserved: u32,
}
/// Normalisation over dense rows with per-column parameters; `bias` is read by
/// layer normalisation only and may be null otherwise.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct NormArgs<T, A = T> {
    pub source: Global<T>,
    pub weight: Global<T>,
    pub bias: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
    pub eps: A,
}
impl<T, A: Copy> Copy for NormArgs<T, A> {}
impl<T, A: Copy> Clone for NormArgs<T, A> {
    fn clone(&self) -> Self {
        *self
    }
}
/// RMS normalisation over dense rows with a per-column weight. Unlike
/// `NormArgs`, this workgroup packet needs no unused bias binding.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct RmsNormArgs<T, A = T> {
    pub source: Global<T>,
    pub weight: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
    pub eps: A,
}
impl<T, A: Copy> Copy for RmsNormArgs<T, A> {}
impl<T, A: Copy> Clone for RmsNormArgs<T, A> {
    fn clone(&self) -> Self {
        *self
    }
}
/// Shared LayerNorm phases. Mean and rstd each cover rows disjoint elements of
/// the input dtype. The vector phase writes both; scalar moments initializes
/// both before affine reads them. Only the vector and affine phases access
/// `output`; the unused slot in moments can name the source. Writes never
/// overlap each other or any reads.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct LayerNormArgs<T> {
    pub source: Global<T>,
    pub weight: Global<T>,
    pub bias: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub mean: Global<T, ReadWrite>,
    pub rstd: Global<T, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
    pub eps: T,
}
impl<T: Copy> Copy for LayerNormArgs<T> {}
impl<T: Copy> Clone for LayerNormArgs<T> {
    fn clone(&self) -> Self {
        *self
    }
}
/// ATen-style extrema. Metadata is dimensions, source strides, then logical
/// strides, fastest-first within reduced axes followed by retained axes.
/// Retained logical strides are dense by construction, even for strided
/// inputs, so a flat output index already addresses its destination.
/// Partial accumulators are private to one ordered, non-overlapping execution.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ExtremeArgs<T> {
    pub source: Global<T>,
    pub output: Global<u8, ReadWrite>,
    pub partials: Global<u8, ReadWrite>,
    pub axes: Global<u64>,
    pub len: u64,
    pub reduced_len: u64,
    pub rank: u32,
    pub reduced_rank: u32,
    pub workgroup_size_x: u32,
    pub workgroup_size_y: u32,
    pub groups: u32,
    pub parts: u32,
    pub reduce_x: u32,
    pub reduce_y: u32,
    pub input_vec: u32,
    pub output_vec: u32,
    /// The second pass combines the first pass's partials, one workgroup per output group.
    pub final_pass: u32,
    /// Initialize the trailing word in the native packet.
    pub reserved: u32,
}
impl<T> Copy for ExtremeArgs<T> {}
impl<T> Clone for ExtremeArgs<T> {
    fn clone(&self) -> Self {
        *self
    }
}
/// Output vector width selected after address binding.
#[derive(Clone, Copy, Debug)]
pub enum ExtremeWidth {
    V1,
    V2,
    V4,
}
impl ExtremeWidth {
    /// Elements per output vector.
    pub const fn elements(self) -> u32 {
        1 << self as u32
    }
}

/// Value reductions have no strict specialization; simple index reductions have no vector width.
#[derive(Clone, Copy, Debug)]
pub enum ExtremeEntry {
    Value {
        maximum: bool,
        width: ExtremeWidth,
    },
    Index {
        maximum: bool,
        strict: bool,
        width: ExtremeWidth,
    },
    SimpleIndex {
        maximum: bool,
        strict: bool,
    },
}
impl ExtremeEntry {
    pub const COUNT: usize = Self::SimpleIndex {
        maximum: true,
        strict: true,
    }
    .slot()
        + 1;

    pub const fn slot(self) -> usize {
        let widths = ExtremeWidth::V4 as usize + 1;
        let (maximum, strict, offset) = match self {
            Self::Value { maximum, width } => return maximum as usize * widths + width as usize,
            Self::Index { maximum, strict, width } => (maximum, strict, width as usize),
            Self::SimpleIndex { maximum, strict } => (maximum, strict, widths),
        };
        2 * widths + (2 * maximum as usize + strict as usize) * (widths + 1) + offset
    }

    pub fn kernel<T: ExtremeKernel>(self) -> Kernel<ExtremeArgs<T>> {
        T::EXTREMA[self.slot()]
    }
}
pub trait ExtremeKernel: clumsy_compute::Scalar + sealed::Reduce {
    const EXTREMA: &'static [Kernel<ExtremeArgs<Self>>];
}
pub trait RowKernel: clumsy_compute::Scalar + sealed::Reduce {
    const SOFTMAX: Kernel<RowArgs<Self>>;
    /// Consecutive log2 capacities, beginning at zero.
    const SOFTMAX_SUBGROUP: &'static [Kernel<RowArgs<Self>>];
    /// Consecutive register counts, beginning just beyond the persistent capacity.
    const SOFTMAX_REG: &'static [Kernel<RowArgs<Self>>];
    /// ATen's persistent and register-block specializations, then the general entry.
    fn softmax(cols: usize) -> Kernel<RowArgs<Self>> {
        match SoftmaxRoute::for_cols::<Self>(cols) {
            route @ SoftmaxRoute::Persistent(_) => Self::SOFTMAX_SUBGROUP[route.slot()],
            route @ SoftmaxRoute::Register(_) => Self::SOFTMAX_REG[route.slot()],
            SoftmaxRoute::Stream => Self::SOFTMAX,
        }
    }
    const RMSNORM: Kernel<NormArgs<Self>>;
    const LAYERNORM_VECTOR: Option<Kernel<LayerNormArgs<Self>>>;
    /// CPU evaluation of [`Self::LAYERNORM_VECTOR`] with `workgroup_size` workers in its workgroup.
    /// # Safety
    /// The entry exists, and `args` satisfies its dispatch predicate and contract.
    #[cfg(clumsy_host)]
    unsafe fn layernorm_vector_host(args: &LayerNormArgs<Self>, workgroup_size: u32);
    const LAYERNORM_MOMENTS: Kernel<LayerNormArgs<Self>>;
    const LAYERNORM_AFFINE: Kernel<LayerNormArgs<Self>>;
}

/// Persistent log2 capacity, register block slot, or the general streaming entry.
pub(crate) enum SoftmaxRoute {
    Persistent(usize),
    Register(usize),
    Stream,
}

impl SoftmaxRoute {
    const REGISTER_BLOCK_COLS: usize = 1024;
    const LAST_REGISTER_BLOCK: usize = 9;

    const fn persistent_limit<T: RowKernel>() -> usize {
        1usize << (T::SOFTMAX_SUBGROUP.len() - 1)
    }

    const fn for_cols<T: RowKernel>(cols: usize) -> Self {
        let persistent_limit = Self::persistent_limit::<T>();
        if cols != 0 && cols <= persistent_limit {
            Self::Persistent(cols.next_power_of_two().ilog2() as usize)
        } else if cols > persistent_limit && cols <= Self::LAST_REGISTER_BLOCK * Self::REGISTER_BLOCK_COLS {
            Self::Register(cols.div_ceil(Self::REGISTER_BLOCK_COLS) - persistent_limit / Self::REGISTER_BLOCK_COLS - 1)
        } else {
            Self::Stream
        }
    }

    /// Position in the persistent or register list; Stream has no table slot.
    const fn slot(self) -> usize {
        match self {
            Self::Persistent(slot) | Self::Register(slot) => slot,
            Self::Stream => panic!("the streaming softmax entry has no table slot"),
        }
    }

    /// Exported specializations must cover the route's key space in slot order.
    pub(crate) const fn assert_tables<T: RowKernel>(persistent: &[usize], register: &[usize]) {
        assert!(!persistent.is_empty());
        assert!(persistent.len() == T::SOFTMAX_SUBGROUP.len());
        assert!(register.len() == T::SOFTMAX_REG.len());
        let persistent_blocks = Self::persistent_limit::<T>() / Self::REGISTER_BLOCK_COLS;
        assert!(persistent_blocks + register.len() == Self::LAST_REGISTER_BLOCK);

        let mut slot = 0;
        while slot < persistent.len() {
            assert!(persistent[slot] == Self::Persistent(slot).slot());
            slot += 1;
        }
        slot = 0;
        while slot < register.len() {
            assert!(register[slot] == persistent_blocks + Self::Register(slot).slot() + 1);
            slot += 1;
        }
    }
}
