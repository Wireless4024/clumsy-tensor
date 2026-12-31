//! Checked broadcast reduction metadata, shared by every execution backend.
mod extreme;
use crate::arguments::{
    ColumnOutput,
    ColumnSumArgs,
    FullSumArgs,
    InlineAxes,
    Kernel,
    LayerNormArgs,
    ReduceArgs,
    ReduceKernel,
    RowKernel,
    SumSquaresF64Args,
};
use alloc::{
    boxed::Box,
    vec::Vec,
};
use clumsy_compute::{
    Axes,
    DynLayout,
    LayoutError,
    Passes,
    memory::Global,
};
pub use extreme::{
    ExtremeError,
    ExtremePlan,
};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ReduceError {
    #[error("{0}")]
    Layout(#[from] LayoutError),
    #[error("reduction shape is not right-aligned broadcast-compatible")]
    Shape,
}

pub struct PreparedReduce {
    output: DynLayout,
    reduced_len: usize,
    kept_rank: usize,
    axes: Box<[u64]>,
    full_axes: Box<[u64]>,
}
impl PreparedReduce {
    pub fn new(source: &DynLayout, dims: impl Axes) -> Result<Self, ReduceError> {
        if !dims.valid() {
            return Err(LayoutError::RankMismatch.into());
        }
        if dims.len() > source.rank() {
            return Err(ReduceError::Shape);
        }
        let leading = source.rank() - dims.len();
        for axis in 0..dims.len() {
            let dim = dims.get(axis);
            if dim != 1 && dim != source.dim(leading + axis) {
                return Err(ReduceError::Shape);
            }
        }
        let output = DynLayout::contiguous(dims)?;
        // Singleton coordinates are always zero, irrespective of their stride.
        // Omitting them preserves logical order without per-element division.
        let rank = source.dims().filter(|&dim| dim != 1).count();
        let count = rank
            .checked_mul(2)
            .filter(|&n| n <= isize::MAX as usize / 8)
            .ok_or(LayoutError::ArithmeticOverflow)?;
        let mut axes = Vec::<u64>::new();
        axes.try_reserve_exact(count)
            .map_err(|_| LayoutError::AllocationFailed)?;
        axes.resize(count, 0);
        let is_kept = |axis: usize| axis >= leading && dims.get(axis - leading) != 1;
        let kept_rank = (0..source.rank())
            .filter(|&axis| source.dim(axis) != 1 && is_kept(axis))
            .count();
        let mut next = 0;
        for keep in [true, false] {
            for axis in 0..source.rank() {
                if source.dim(axis) != 1 && is_kept(axis) == keep {
                    // Adjacent linear reduced axes share the same logical traversal.
                    // Do not merge across the retained/reduced boundary or reorder axes.
                    if !keep
                        && next > kept_rank
                        && source.dim(axis).checked_mul(source.stride(axis)) == Some(axes[rank + next - 1] as usize)
                    {
                        axes[next - 1] = axes[next - 1]
                            .checked_mul(source.dim(axis) as u64)
                            .ok_or(LayoutError::ArithmeticOverflow)?;
                        axes[rank + next - 1] = source.stride(axis) as u64;
                        continue;
                    }
                    axes[next] = source.dim(axis) as u64;
                    axes[rank + next] = source.stride(axis) as u64;
                    next += 1;
                }
            }
        }
        axes.copy_within(rank..rank + next, next);
        axes.truncate(next * 2);
        let reduced_len = if output.numel() == 0 || source.numel() == 0 {
            0
        } else {
            axes[kept_rank..next]
                .iter()
                .try_fold(1usize, |n, &dim| n.checked_mul(dim as usize))
                .ok_or(LayoutError::ArithmeticOverflow)?
        };
        let full_axes = if output.numel() == 1 && kept_rank == 0 && reduced_len != 0 {
            full_sum_axes(source)?
        } else {
            Box::default()
        };
        Ok(Self {
            output,
            reduced_len,
            kept_rank,
            axes: axes.into_boxed_slice(),
            full_axes,
        })
    }
    pub fn output_layout(&self) -> &DynLayout {
        &self.output
    }
    pub fn into_output_layout(self) -> DynLayout {
        self.output
    }
    pub fn metadata(&self) -> &[u64] {
        &self.axes
    }
    /// Elements each output reduces; zero when the source or the output is empty.
    pub fn reduced_len(&self) -> usize {
        self.reduced_len
    }
    /// ATen CUDA's full-sum width and interleaved workgroup partition. The final fold
    /// runs as a second invocation instead of using last-workgroup synchronization.
    /// Row/column and empty reductions retain the ordinary policy. So does a
    /// device whose lane width no launch accepts; the ordinary entry reports it.
    pub fn full_sum_plan(&self, gpu: &clumsy_compute::launch::Gpu) -> Option<FullSumPlan<'_>> {
        if self.output.numel() != 1 || self.kept_rank != 0 || self.reduced_len == 0 {
            return None;
        }
        full_sum_schedule(self.reduced_len as u64, &self.full_axes, gpu)
    }
    /// F32/F64 native columns and F32 rows with one linear reduced axis.
    /// Leading retained axes may form a linear batch of column reductions.
    /// None leaves the ordinary reduction schedule available, including when
    /// native lanes are unsupported. Its launch reports unsupported geometry
    /// for nonempty output and skips empty output without requiring a lane width.
    pub fn column_sum_plan<T: ReduceKernel>(&self, gpu: &clumsy_compute::launch::Gpu) -> Option<ColumnSumPlan> {
        gpu.lanes().ok()?;
        if self.output.numel() == 0 || self.kept_rank == 0 || self.axes.len() != 2 * (self.kept_rank + 1) {
            return None;
        }
        let rank = self.kept_rank + 1;
        let last = self.kept_rank - 1;
        let columns = self.axes[last];
        let rows = self.reduced_len as u64;
        let column_stride = self.axes[rank + last];
        let row_stride = self.axes[rank + self.kept_rank];
        let batches = self.output.numel() as u64 / columns;
        let batch_stride = if last == 0 { 0 } else { self.axes[rank + last - 1] };
        for axis in 0..last.saturating_sub(1) {
            if self.axes[rank + axis] != self.axes[axis + 1].checked_mul(self.axes[rank + axis + 1])? {
                return None;
            }
        }
        let logical_rows = self.output.dims().last()? <= 1;
        if logical_rows && size_of::<T>() != 4 {
            return None;
        }
        let reduce_x = row_stride != 0 && column_stride > row_stride;
        if reduce_x {
            // The reference gives each of sixteen subgroups an independent column.
            // At 256 values per lane it instead splits one column across subgroups.
            if batches != 1
                || size_of::<T>() != 4
                || rows < 128
                || rows.div_ceil(32) >= 256
                || columns < 16
                || (!logical_rows && row_stride != 1)
            {
                return None;
            }
        } else if column_stride == 0 || row_stride <= column_stride || rows < 128 || columns < 128 {
            return None;
        }
        let plan = ColumnSumPlan {
            columns,
            rows,
            column_stride,
            row_stride,
            batches,
            batch_stride,
            reduce_x,
            multiprocessor_count: gpu.multiprocessor_count,
            max_work_items_per_multiprocessor: gpu.max_work_items_per_multiprocessor,
        };
        if batches > u64::from(gpu.max_grid(2, 1)) {
            return None;
        }
        for vector in [1, 2, 4] {
            let (height, parts) = plan.geometry(vector);
            let groups = columns.div_ceil(if reduce_x {
                u64::from(height)
            } else {
                32 * u64::from(vector)
            });
            // The launch workgroup is 32 work items by `height` on X and one on Y and Z.
            if groups > u64::from(gpu.max_grid(0, 32 * height))
                || parts > gpu.max_grid(1, 1)
                || groups
                    .checked_mul(batches)?
                    .checked_mul(u64::from(parts))?
                    .checked_mul(32 * u64::from(vector))?
                    > (isize::MAX as usize / size_of::<T>()) as u64
            {
                return None;
            }
        }
        Some(plan)
    }
    pub fn bind<T, O>(&self, source: *const T, output: *mut O) -> ReduceArgs<T, O> {
        ReduceArgs {
            source: Global::new(source),
            output: Global::new_mut(output),
            len: self.output.numel() as u64,
            reduced_len: self.reduced_len as u64,
            axes: Global::new(self.axes.as_ptr()),
            rank: (self.axes.len() / 2) as u64,
            kept_rank: self.kept_rank as u64,
        }
    }
}

fn full_sum_schedule<'a>(len: u64, axes: &'a [u64], gpu: &clumsy_compute::launch::Gpu) -> Option<FullSumPlan<'a>> {
    if len == 0 {
        return None;
    }
    let lanes = gpu.lanes().ok()?.get();
    let vectorize = axes.is_empty() && len >= 128;
    let width = (len / if vectorize { 4 } else { 1 }).min(512) as u32;
    let work_items = 1u32 << (31 - width.leading_zeros());
    let values = len.div_ceil(u64::from(work_items));
    let parts = if values >= 256 {
        let target =
            u64::from(gpu.multiprocessor_count) * u64::from(gpu.max_work_items_per_multiprocessor / work_items);
        target
            .min(values.div_ceil(16))
            .max(values.div_ceil(256))
            // The launch workgroup is at least one subgroup wide.
            .min(u64::from(gpu.max_grid(0, work_items.max(lanes))))
            .max(1)
    } else {
        1
    };
    Some(FullSumPlan {
        len,
        axes,
        parts,
        work_items,
        vectorize,
    })
}

// Full sums may permute reduced axes; ordinary reductions may not. Mirror
// TensorIterator's reverse-order insertion sort (zero strides are ambiguous),
// then coalesce adjacent axes. Metadata is fastest-first, as in ATen's iterator.
fn full_sum_axes(source: &DynLayout) -> Result<Box<[u64]>, LayoutError> {
    let rank = source.rank();
    let count = rank
        .checked_mul(2)
        .filter(|&n| n <= isize::MAX as usize / 8)
        .ok_or(LayoutError::ArithmeticOverflow)?;
    let mut axes = Vec::<u64>::new();
    axes.try_reserve_exact(count)
        .map_err(|_| LayoutError::AllocationFailed)?;
    axes.resize(count, 0);
    for axis in 0..rank {
        axes[axis] = source.dim(rank - 1 - axis) as u64;
        axes[rank + axis] = source.stride(rank - 1 - axis) as u64;
    }
    for i in 1..rank {
        let mut at = i;
        for prior in (0..i).rev() {
            let (a, b) = (axes[rank + prior], axes[rank + at]);
            if a == 0 || b == 0 {
                continue;
            }
            if a > b || (a == b && axes[prior] > axes[at]) {
                axes.swap(prior, at);
                axes.swap(rank + prior, rank + at);
                at = prior;
            } else if a < b {
                break;
            }
        }
    }
    let mut next = 0;
    for axis in 0..rank {
        if next != 0
            && (axes[next - 1] == 1
                || axes[axis] == 1
                || axes[next - 1].checked_mul(axes[rank + next - 1]) == Some(axes[rank + axis]))
        {
            if axes[next - 1] == 1 {
                axes[rank + next - 1] = axes[rank + axis];
            }
            axes[next - 1] = axes[next - 1]
                .checked_mul(axes[axis])
                .ok_or(LayoutError::ArithmeticOverflow)?;
        } else {
            axes[next] = axes[axis];
            axes[rank + next] = axes[rank + axis];
            next += 1;
        }
    }
    axes.copy_within(rank..rank + next, next);
    axes.truncate(next * 2);
    if next == 1 && axes[1] == 1 {
        axes.clear();
    }
    Ok(axes.into_boxed_slice())
}

/// Partition policy and packets shared by production Tensor sums and prepared
/// benchmarks. Both passes use the same entry; no atomics or persistent counters.
#[derive(Clone, Copy, Debug)]
pub struct FullSumPlan<'a> {
    len: u64,
    axes: &'a [u64],
    parts: u64,
    work_items: u32,
    vectorize: bool,
}
impl FullSumPlan<'_> {
    pub fn metadata(&self) -> &[u64] {
        self.axes
    }
    pub fn scratch_len(&self) -> usize {
        if self.parts > 1 { self.parts as usize } else { 0 }
    }
    /// Metadata is FullSumPlan::metadata on the execution device. Scratch
    /// owns scratch_len T slots, all overwritten by the first pass before reuse.
    pub fn bind<T>(
        &self,
        source: *const T,
        output: *mut T,
        axes: *const u64,
        scratch: *mut T,
    ) -> Passes<FullSumArgs<T>> {
        let second = (self.parts > 1).then(|| FullSumArgs {
            source: Global::new(scratch),
            output: Global::new_mut(output),
            axes: Global::new(core::ptr::null()),
            len: self.parts,
            rank: 0,
            parts: 1,
            work_items: self.work_items,
            vectorize: 0,
            final_pass: 1,
            reserved: 0,
        });
        let first = FullSumArgs {
            source: Global::new(source),
            output: Global::new_mut(if second.is_some() { scratch } else { output }),
            axes: Global::new(axes),
            len: self.len,
            rank: (self.axes.len() / 2) as u64,
            parts: self.parts,
            work_items: self.work_items,
            vectorize: u32::from(self.vectorize),
            final_pass: 0,
            reserved: 0,
        };
        Passes::new(first, second)
    }
}

/// Full-sum schedule of a fresh dense F64 square plane, without materializing
/// it. Scalar-aligned producer origins never alter the virtual plane's alignment.
#[derive(Clone, Copy, Debug)]
pub struct SumSquaresF64Plan {
    full: FullSumPlan<'static>,
}
impl SumSquaresF64Plan {
    pub fn new(len: usize, gpu: &clumsy_compute::launch::Gpu) -> Option<Self> {
        if len > isize::MAX as usize / size_of::<f64>() {
            return None;
        }
        Some(Self {
            full: full_sum_schedule(len as u64, &[], gpu)?,
        })
    }
    pub fn scratch_len(&self) -> usize {
        self.full.scratch_len()
    }
    /// Source covers the contiguous producer values. Scratch owns scratch_len
    /// F64 slots, all overwritten before the second invocation reads them.
    pub fn bind<T>(&self, source: *const T, output: *mut f64, scratch: *mut f64) -> Passes<SumSquaresF64Args<T>> {
        let second = (self.full.parts > 1).then(|| SumSquaresF64Args {
            source: Global::new(source),
            partial_source: Global::new(scratch),
            output: Global::new_mut(output),
            len: self.full.parts,
            parts: 1,
            work_items: self.full.work_items,
            vectorize: 0,
            final_pass: 1,
            reserved: 0,
        });
        let first = SumSquaresF64Args {
            source: Global::new(source),
            partial_source: Global::new(core::ptr::null()),
            output: Global::new_mut(if second.is_some() { scratch } else { output }),
            len: self.full.len,
            parts: self.full.parts,
            work_items: self.full.work_items,
            vectorize: u32::from(self.full.vectorize),
            final_pass: 0,
            reserved: 0,
        };
        Passes::new(first, second)
    }
}

/// The full sum's schedule for a device that takes the packet with its axes
/// inline and runs workgroups of a fixed width. Both passes use the inline entry;
/// the second folds the first's partials.
#[derive(Clone, Copy)]
pub struct FullSumInlinePlan {
    len: u64,
    axes: InlineAxes,
    parts: u64,
    work_items: u32,
}
impl FullSumInlinePlan {
    /// Partial sums the first pass writes for a second to fold, or zero when
    /// one pass writes the sum itself.
    pub fn partials(&self) -> usize {
        if self.parts > 1 { self.parts as usize } else { 0 }
    }
    /// The first pass, into [`Self::partials`] values or, without a second
    /// pass, into the sum.
    pub fn first<T>(&self, source: *const T, output: *mut T) -> FullSumArgs<T, InlineAxes> {
        FullSumArgs {
            source: Global::new(source),
            output: Global::new_mut(output),
            axes: self.axes,
            len: self.len,
            rank: self.axes.rank() as u64,
            parts: self.parts,
            work_items: self.work_items,
            vectorize: 0,
            final_pass: 0,
            reserved: 0,
        }
    }
    /// The pass that folds the first's partials into the sum.
    pub fn second<T>(&self, partials: *const T, output: *mut T) -> FullSumArgs<T, InlineAxes> {
        FullSumArgs {
            source: Global::new(partials),
            output: Global::new_mut(output),
            axes: InlineAxes::flat(),
            len: self.parts,
            rank: 0,
            parts: 1,
            work_items: self.work_items,
            vectorize: 0,
            final_pass: 1,
            reserved: 0,
        }
    }
}
impl PreparedReduce {
    /// The full sum on a device whose workgroups are `workgroup_size` work items wide, or
    /// `None` where this is no full sum or its layout fits no inline packet:
    /// more axes than the packet holds, a dimension or stride past 32 bits,
    /// or 2^31 elements or more, since a work item steps its 32-bit index past
    /// the count before it stops. Each work item folds up to 256 values of its
    /// part.
    pub fn full_sum_inline_plan(&self, workgroup_size: u32) -> Option<FullSumInlinePlan> {
        if self.output.numel() != 1 || self.kept_rank != 0 || self.reduced_len == 0 || workgroup_size == 0 {
            return None;
        }
        let len = u32::try_from(self.reduced_len)
            .ok()
            .filter(|&len| len <= i32::MAX as u32)?;
        let rank = self.full_axes.len() / 2;
        let axes = if rank == 0 {
            InlineAxes::flat()
        } else {
            if rank > InlineAxes::CAPACITY {
                return None;
            }
            // The table holds its fastest axis first and the packet its slowest.
            let mut dims = [0u32; InlineAxes::CAPACITY];
            let mut strides = [0u32; InlineAxes::CAPACITY];
            for axis in 0..rank {
                dims[rank - 1 - axis] = u32::try_from(self.full_axes[axis]).ok()?;
                strides[rank - 1 - axis] = u32::try_from(self.full_axes[rank + axis]).ok()?;
            }
            InlineAxes::inline::<1>(
                &dims[..rank],
                [&strides[..rank]],
                clumsy_compute::element::packet::Dividers::None,
            )
        };
        let width = len.min(workgroup_size).min(512);
        let work_items = 1u32 << (31 - width.leading_zeros());
        let values = u64::from(len).div_ceil(u64::from(work_items));
        let parts = if values >= 256 { values.div_ceil(256) } else { 1 };
        Some(FullSumInlinePlan {
            len: u64::from(len),
            axes,
            parts,
            work_items,
        })
    }
}

/// Source layout and logical32 schedule shared by Tensor and prepared replay. The
/// bound source address selects output vector width; scratch reserves the maximum
/// of those alignments, and every used slot is overwritten before the final pass.
#[derive(Clone, Copy, Debug)]
pub struct ColumnSumPlan {
    columns: u64,
    rows: u64,
    column_stride: u64,
    row_stride: u64,
    reduce_x: bool,
    batches: u64,
    batch_stride: u64,
    multiprocessor_count: u32,
    max_work_items_per_multiprocessor: u32,
}
impl ColumnSumPlan {
    /// Each logical32 group reduces one output using four interleaved accumulators.
    pub fn is_subgroup_input(&self) -> bool {
        self.reduce_x
    }
    fn geometry(&self, vector: u32) -> (u32, u32) {
        let height = 16 / vector;
        if self.reduce_x {
            return (16, 1);
        }
        let values = self.rows.div_ceil(u64::from(height));
        let groups = self.columns.div_ceil(32 * u64::from(vector)) * self.batches;
        let target =
            u64::from(self.multiprocessor_count) * u64::from(self.max_work_items_per_multiprocessor / (32 * height));
        let parts = if values >= 256 && groups <= target {
            target
                .div_ceil(groups)
                .min(values.div_ceil(16))
                .max(values.div_ceil(256))
        } else {
            1
        };
        (height, parts.min(u64::from(u32::MAX)) as u32)
    }
    pub fn scratch_len(&self) -> usize {
        if self.reduce_x {
            return 0;
        }
        [1, 2, 4]
            .into_iter()
            .map(|vector| {
                let (_, parts) = self.geometry(vector);
                if parts > 1 {
                    self.batches
                        * self.columns.div_ceil(32 * u64::from(vector))
                        * u64::from(parts)
                        * 32
                        * u64::from(vector)
                } else {
                    0
                }
            })
            .max()
            .unwrap() as usize
    }
    fn output_vector<T>(&self, alignment: usize) -> u32 {
        if !self.reduce_x && self.column_stride == 1 {
            [4, 2, 1]
                .into_iter()
                .find(|&v| {
                    self.columns.is_multiple_of(v)
                        && self.row_stride.is_multiple_of(v)
                        && (self.batches == 1 || self.batch_stride.is_multiple_of(v))
                        && alignment.is_multiple_of(v as usize * size_of::<T>())
                })
                .unwrap() as u32
        } else {
            1
        }
    }
    /// The workgroup-Y schedule of a single fresh dense term matrix. `alignment`
    /// describes the eliminated allocation's guaranteed base alignment, not
    /// the possibly narrower or offset operands that produce each term.
    pub fn produced_output<T: ReduceKernel>(&self, alignment: usize) -> Option<ColumnOutput> {
        if self.reduce_x
            || self.batches != 1
            || self.column_stride != 1
            || self.row_stride != self.columns
            || !alignment.is_power_of_two()
            || alignment < align_of::<T>()
        {
            return None;
        }
        let vector = self.output_vector::<T>(alignment);
        let (height, parts) = self.geometry(vector);
        Some(ColumnOutput {
            columns: self.columns,
            rows: self.rows,
            parts,
            height,
            output_vec: vector,
            final_pass: 0,
        })
    }
    /// Scratch owns scratch_len T slots; no metadata or counter initialization
    /// is required. Source points at its actual logical origin.
    pub fn bind<T: ReduceKernel>(&self, source: *const T, output: *mut T, scratch: *mut T) -> Passes<ColumnSumArgs<T>> {
        let vector = self.output_vector::<T>(source as usize);
        let (height, parts) = self.geometry(vector);
        let first = ColumnSumArgs {
            source: Global::new(source),
            output: Global::new_mut(if parts > 1 { scratch } else { output }),
            columns: self.columns,
            rows: self.rows,
            column_stride: self.column_stride,
            row_stride: self.row_stride,
            batches: self.batches,
            batch_stride: self.batch_stride,
            parts,
            height,
            output_vec: vector,
            reduce_x: u32::from(self.reduce_x),
            final_pass: 0,
            reserved: [0; _],
        };
        let second = (parts > 1).then(|| ColumnSumArgs {
            source: Global::new(scratch),
            output: Global::new_mut(output),
            final_pass: 1,
            ..first
        });
        Passes::new(first, second)
    }
}

/// Shared LayerNorm routing. Actual logical-origin addresses, including the
/// destination, select aligned vector IO during binding.
/// Both routes write mean/rstd; scratch is two arrays of rows input-dtype values.
#[derive(Clone, Copy, Debug)]
pub struct LayerNormPlan {
    rows: usize,
    cols: usize,
}
type LayerNormDispatch<T> = (Kernel<LayerNormArgs<T>>, LayerNormArgs<T>);
impl LayerNormPlan {
    /// CUDA/HIP and host callers execute one-pass Welford statistics with vector or
    /// scalar loading selected from the bound layout.
    pub fn new(rows: usize, cols: usize) -> Result<Self, LayoutError> {
        rows.checked_mul(2).ok_or(LayoutError::ArithmeticOverflow)?;
        Ok(Self { rows, cols })
    }
    pub fn scratch_len(&self) -> usize {
        self.rows * 2
    }
    /// The destinations are disjoint from each other and the inputs; scratch covers
    /// scratch_len elements. Each execution initializes both statistics arrays.
    pub fn bind<T: RowKernel>(
        &self,
        source: *const T,
        weight: *const T,
        bias: *const T,
        output: *mut T,
        scratch: *mut T,
        eps: T,
    ) -> Passes<LayerNormDispatch<T>> {
        self.bind_statistics(
            source,
            weight,
            bias,
            output,
            [scratch, scratch.wrapping_add(self.rows)],
            eps,
        )
    }

    /// Bind the two statistics independently. Shader storage bindings that
    /// permit writes must not share a root, even for disjoint arrays.
    /// Each statistics pointer covers `rows` values, disjoint from all others.
    pub fn bind_statistics<T: RowKernel>(
        &self,
        source: *const T,
        weight: *const T,
        bias: *const T,
        output: *mut T,
        [mean, rstd]: [*mut T; 2],
        eps: T,
    ) -> Passes<LayerNormDispatch<T>> {
        let args = LayerNormArgs {
            source: Global::new(source),
            weight: Global::new(weight),
            bias: Global::new(bias),
            output: Global::new_mut(output),
            mean: Global::new_mut(mean),
            rstd: Global::new_mut(rstd),
            rows: self.rows as u64,
            cols: self.cols as u64,
            eps,
        };
        if let Some(vector) = crate::rows::layer::vector_entry(&args) {
            return Passes::new((vector, args), None);
        }
        // Moments never touches the affine destination. Its unused binding
        // is read-only in the shader layout, so name an initialized input,
        // not a destination that will only become valid in the second pass.
        let moments = LayerNormArgs {
            output: Global::new_mut(source.cast_mut()),
            ..args
        };
        Passes::new((T::LAYERNORM_MOMENTS, moments), Some((T::LAYERNORM_AFFINE, args)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    fn gpu() -> clumsy_compute::launch::Gpu {
        clumsy_compute::launch::Gpu {
            backend: clumsy_compute::launch::Backend::Cuda,
            compute_capability: (8, 9),
            compute_unit_count: 76,
            multiprocessor_count: 76,
            subgroup_size: 32,
            max_work_items_per_workgroup: 1024,
            max_workgroup_size: [1024, 1024, 64],
            max_grid_dim: [i32::MAX as u32, 65535, 65535],
            max_work_items_per_multiprocessor: 1536,
            max_workgroups_per_multiprocessor: 24,
            registers_per_workgroup: 65536,
            registers_per_multiprocessor: 65536,
            shared_bytes_per_multiprocessor: 102400,
            shared_bytes_per_workgroup: 49152,
            shared_bytes_per_workgroup_optin: 101376,
            l2_bytes: 0,
        }
    }
    #[test]
    fn full_sum_packets_overwrite_partials_and_handle_layouts_and_alignment() {
        macro_rules! check {
            ($ty:ty) => {{
                for strides in [[1, 17], [2, 34], [1, 19], [0, 2]] {
                    for origin in [0, 1, 3] {
                        let layout = DynLayout::strided(&[17, 257], &strides).unwrap();
                        let prepared = PreparedReduce::new(&layout, &[]).unwrap();
                        let source: Vec<$ty> = (0..layout.numel() * 2 + 4)
                            .map(|i| (i % 17) as $ty - 8.)
                            .collect();
                        let mut expected = 0.;
                        for i in 0..17 {
                            for j in 0..257 {
                                expected += source[origin + i * strides[0] + j * strides[1]];
                            }
                        }
                        for parts in [1, 3] {
                            let mut plan = prepared.full_sum_plan(&gpu()).unwrap();
                            plan.parts = parts;
                            let mut scratch = vec![<$ty>::NAN; plan.scratch_len()];
                            let mut output = [<$ty>::NAN];
                            let passes = plan.bind(
                                unsafe { source.as_ptr().add(origin) },
                                output.as_mut_ptr(),
                                plan.metadata().as_ptr(),
                                scratch.as_mut_ptr(),
                            );
                            for _ in 0..2 {
                                scratch.fill(<$ty>::NAN);
                                unsafe {
                                    for args in &passes {
                                        <$ty as crate::arguments::ReduceKernel>::FULL_SUM.dispatch(*args);
                                    }
                                }
                                assert_eq!(output, [expected]);
                            }
                        }
                    }
                }
            }};
        }
        check!(f32);
        check!(f64);
    }
    #[test]
    fn full_sum_reference_metadata_and_partition_do_not_change_logical_indices() {
        for strides in [[256, 1], [1, 4096], [512, 2], [0, 3]] {
            let layout = DynLayout::strided(&[4096, 256], &strides).unwrap();
            let prepared = PreparedReduce::new(&layout, &[]).unwrap();
            let ordinary = prepared.metadata().to_vec();
            let plan = prepared.full_sum_plan(&gpu()).unwrap();
            let dense = strides == [256, 1] || strides == [1, 4096];
            assert_eq!(plan.vectorize, dense);
            assert_eq!((plan.work_items, plan.parts), (512, 128));
            if dense {
                assert!(plan.metadata().is_empty());
            } else if strides == [512, 2] {
                assert_eq!(plan.metadata(), [1048576, 2]);
            } else {
                assert_eq!(plan.metadata(), [256, 4096, 3, 0]);
            }
            assert_eq!(prepared.metadata(), ordinary);
        }
        let layout = DynLayout::contiguous(&[4096]).unwrap();
        let prepared = PreparedReduce::new(&layout, &[]).unwrap();
        let plan = prepared.full_sum_plan(&gpu()).unwrap();
        assert_eq!((plan.work_items, plan.parts), (512, 1));
        let unsupported = clumsy_compute::launch::Gpu {
            subgroup_size: 48,
            ..gpu()
        };
        assert!(prepared.full_sum_plan(&unsupported).is_none());
    }
    #[test]
    fn inline_vector_full_sum_requires_workers_for_head_and_tail() {
        #[repr(align(16))]
        struct Input([f32; 132]);
        let input = Input([1.; 132]);
        for (work_items, vectorize) in [(1, 0), (2, 0), (1, 1), (2, 1), (4, 1)] {
            let mut output = 0.;
            let args = FullSumArgs {
                source: Global::new(unsafe { input.0.as_ptr().add(1) }),
                output: Global::new_mut(&raw mut output),
                axes: InlineAxes::flat(),
                len: 128,
                rank: 0,
                parts: 1,
                work_items,
                vectorize,
                final_pass: 0,
                reserved: 0,
            };
            let admission = crate::full_sum::admit_inline(&args);
            assert_eq!(admission.is_ok(), vectorize == 0 || work_items >= 4);
            if admission.is_ok() {
                unsafe { <f32 as ReduceKernel>::FULL_SUM_INLINE.dispatch(args) };
                assert_eq!(output, 128., "work_items={work_items}, phase=4");
            }
        }
    }

    #[test]
    fn inline_vector_full_sum_preserves_four_slot_rounding() {
        #[repr(align(16))]
        struct Input([f32; 128]);
        let mut input = Input([0.; 128]);
        for packet in input.0.as_chunks_mut::<4>().0 {
            packet.copy_from_slice(&[1e20, 1., -1e20, 3.]);
        }
        for (parts, work_items, expected) in [(1, 32, &[96.][..]), (3, 4, &[36., 36., 24.][..])] {
            let mut partials = [f32::NAN; 3];
            let first = FullSumArgs {
                source: Global::new(input.0.as_ptr()),
                output: Global::new_mut(partials.as_mut_ptr()),
                axes: InlineAxes::flat(),
                len: 128,
                rank: 0,
                parts,
                work_items,
                vectorize: 1,
                final_pass: 0,
                reserved: 0,
            };
            assert_eq!(crate::full_sum::admit_inline(&first), Ok(parts * u64::from(work_items)));
            // Each aligned group rounds ((1e20 + 1) - 1e20) + 3 to 3.
            // The interleaved parts own respectively 32 or [12, 12, 8] groups.
            unsafe { <f32 as ReduceKernel>::FULL_SUM_INLINE.dispatch(first) };
            assert_eq!(&partials[..parts as usize], expected);
            for invalid in [
                FullSumArgs { vectorize: 2, ..first },
                FullSumArgs { len: 127, ..first },
                FullSumArgs { rank: 1, ..first },
                FullSumArgs { final_pass: 1, ..first },
            ] {
                assert!(crate::full_sum::admit_inline(&invalid).is_err());
            }
        }
    }

    #[test]
    fn inline_full_sums_fold_the_layouts_a_packet_holds_and_refuse_the_rest() {
        let data: Vec<f32> = (0..40_000).map(|at| (at % 251) as f32 - 125.0).collect();
        for (dims, strides, workgroup_size) in [
            (&[40_000usize][..], &[1usize][..], 64),
            (&[5][..], &[3][..], 64),
            (&[100, 300][..], &[300, 1][..], 64),
            (&[300, 100][..], &[1, 300][..], 64),
            (&[50, 60][..], &[600, 5][..], 32),
            (&[7, 3, 4][..], &[100, 1, 30][..], 512),
        ] {
            let layout = DynLayout::strided(dims, strides).unwrap();
            let prepared = PreparedReduce::new(&layout, &[]).unwrap();
            let plan = prepared.full_sum_inline_plan(workgroup_size).unwrap();
            assert!(plan.work_items <= workgroup_size && plan.work_items.is_power_of_two());
            // Sums of small integers are exact in F32 in any order.
            let mut expected = 0f32;
            for index in 0..layout.numel() {
                let (mut rest, mut at) = (index, 0);
                for axis in (0..dims.len()).rev() {
                    at += rest % dims[axis] * strides[axis];
                    rest /= dims[axis];
                }
                expected += data[at];
            }
            let mut partials = vec![f32::NAN; plan.partials()];
            let mut sum = f32::NAN;
            let first = plan.first(
                data.as_ptr(),
                if partials.is_empty() {
                    &raw mut sum
                } else {
                    partials.as_mut_ptr()
                },
            );
            assert_eq!(
                crate::full_sum::admit_inline(&first),
                Ok(first.parts * u64::from(first.work_items))
            );
            // SAFETY: the plan describes `layout` inside `data`; the outputs own their slots.
            unsafe {
                <f32 as ReduceKernel>::FULL_SUM_INLINE.dispatch(first);
                if !partials.is_empty() {
                    let second = plan.second(partials.as_ptr(), &raw mut sum);
                    assert_eq!(crate::full_sum::admit_inline(&second), Ok(u64::from(second.work_items)));
                    <f32 as ReduceKernel>::FULL_SUM_INLINE.dispatch(second);
                }
            }
            assert_eq!(sum, expected, "{dims:?} {strides:?}");
        }
        // A repeated axis reaches the count a 32-bit index cannot step past.
        let plan = |rows| {
            let repeated = DynLayout::strided(&[rows, 32_768], &[0, 1]).unwrap();
            PreparedReduce::new(&repeated, &[]).unwrap().full_sum_inline_plan(64)
        };
        assert!(plan(65_536).is_none());
        let largest = plan(65_535).unwrap();
        let first = largest.first(data.as_ptr(), core::ptr::null_mut());
        assert_eq!(
            crate::full_sum::admit_inline(&first),
            Ok(first.parts * u64::from(first.work_items))
        );
        assert!(first.len + 4 * first.parts * u64::from(first.work_items) <= u64::from(u32::MAX));
        for refused in [
            FullSumArgs { len: 1 << 31, ..first },
            // Workgroups so wide apart that the index passes 32 bits before the count.
            FullSumArgs {
                parts: first.len,
                ..first
            },
        ] {
            assert!(crate::full_sum::admit_inline(&refused).is_err());
        }
        // Seven axes that do not coalesce fit no packet, and nothing but a full sum has a plan.
        let wide = DynLayout::strided(&[2; 7], &[3, 5, 11, 23, 47, 95, 191]).unwrap();
        assert!(
            PreparedReduce::new(&wide, &[])
                .unwrap()
                .full_sum_inline_plan(64)
                .is_none()
        );
        let rows = DynLayout::contiguous(&[4, 8]).unwrap();
        assert!(
            PreparedReduce::new(&rows, &[4, 1])
                .unwrap()
                .full_sum_inline_plan(64)
                .is_none()
        );
    }
    #[test]
    fn column_packets_preserve_layout_alignment_partials_and_fallbacks() {
        macro_rules! check {
            ($ty:ty) => {{
                for (rows, columns, strides, origin, axis) in [
                    (4096, 256, [256, 1], 0, 0),
                    (4096, 256, [256, 1], 1, 0),
                    (4096, 256, [256, 1], 2, 0),
                    (4096, 256, [1, 4096], 0, 0),
                    (4096, 256, [512, 2], 1, 0),
                    (4097, 129, [301, 1], 1, 0),
                    (4099, 129, [1, 4101], 1, 0),
                    (128, 257, [257, 1], 1, 1),
                    (128, 257, [1, 128], 0, 1),
                    (128, 257, [514, 2], 1, 1),
                    (32, 128, [128, 1], 0, 1),
                ] {
                    let layout = DynLayout::strided(&[rows, columns], &strides).unwrap();
                    let mut target = [rows, columns];
                    let reduced = target[axis];
                    target[axis] = 1;
                    let kept = target[1 - axis];
                    let recipe = PreparedReduce::new(&layout, &target).unwrap();
                    let metadata = recipe.metadata().to_vec();
                    let Some(plan) = recipe.column_sum_plan::<$ty>(&gpu()) else {
                        assert_eq!(size_of::<$ty>(), 8);
                        assert!(axis == 1 || strides[0] == 1);
                        continue;
                    };
                    let source: Vec<$ty> = (0..(rows - 1) * strides[0] + (columns - 1) * strides[1] + 9)
                        .map(|i| (i % 17) as $ty - 8.)
                        .collect();
                    let origin = origin + (4 - source.as_ptr() as usize / size_of::<$ty>() % 4) % 4;
                    let mut output = vec![<$ty>::NAN; kept + 2];
                    let mut scratch = vec![<$ty>::NAN; plan.scratch_len() + 2];
                    let passes = plan.bind(
                        unsafe { source.as_ptr().add(origin) },
                        unsafe { output.as_mut_ptr().add(1) },
                        unsafe { scratch.as_mut_ptr().add(1) },
                    );
                    let first = passes.first();
                    if axis == 0 && strides == [256, 1] {
                        let address = source.as_ptr() as usize / size_of::<$ty>() + origin;
                        let vector = if address % 4 == 0 {
                            4
                        } else if address % 2 == 0 {
                            2
                        } else {
                            1
                        };
                        assert_eq!(
                            (first.output_vec, first.height, first.parts),
                            (vector, 16 / vector, 16 * vector)
                        );
                    }
                    for _ in 0..2 {
                        scratch.fill(<$ty>::NAN);
                        unsafe {
                            for args in &passes {
                                <$ty as ReduceKernel>::COLUMN_SUM.dispatch(*args);
                            }
                        }
                        for column in 0..kept {
                            let expected: $ty = (0..reduced)
                                .map(|row| source[origin + row * strides[axis] + column * strides[1 - axis]])
                                .sum();
                            assert_eq!(
                                output[column + 1],
                                expected,
                                "{rows}x{columns}, strides={strides:?}, origin={origin}, column={column}"
                            );
                        }
                        assert!(output[0].is_nan() && output[kept + 1].is_nan());
                        assert!(scratch[0].is_nan() && scratch[plan.scratch_len() + 1].is_nan());
                    }
                    assert_eq!(recipe.metadata(), metadata);
                }
                for (shape, target, strides) in [
                    ([16, 256], [1, 256], [256, 1]),
                    ([16, 256], [1, 256], [1, 16]),
                    ([16, 256], [1, 256], [512, 2]),
                    ([8, 256], [8, 1], [256, 1]),
                    ([8, 256], [8, 1], [1, 8]),
                    ([8, 256], [8, 1], [512, 2]),
                    ([128, 8161], [128, 1], [8161, 1]),
                    ([128, 8161], [128, 1], [16322, 2]),
                    ([4096, 256], [1, 1], [256, 1]),
                    ([4096, 256], [1, 256], [0, 1]),
                ] {
                    let recipe = PreparedReduce::new(&DynLayout::strided(&shape, &strides).unwrap(), &target).unwrap();
                    assert!(recipe.column_sum_plan::<$ty>(&gpu()).is_none());
                }
            }};
        }
        check!(f32);
        check!(f64);
    }
    #[test]
    fn batched_columns_share_the_native_fold_with_aligned_and_scalar_inputs() {
        for (rows, stride) in [(128, 128), (4096, 260)] {
            for origin in 0..4 {
                let columns = 128;
                let batches = 6;
                let batch_stride = rows * stride + 4;
                let layout =
                    DynLayout::strided(&[2, 3, rows, columns], &[3 * batch_stride, batch_stride, stride, 1]).unwrap();
                let prepared = PreparedReduce::new(&layout, &[2, 3, 1, columns]).unwrap();
                let plan = prepared.column_sum_plan::<f32>(&gpu()).unwrap();
                let source: Vec<f32> = (0..batches * batch_stride + 4).map(|i| (i % 31) as f32 - 15.).collect();
                let mut output = vec![f32::NAN; batches * columns + 2];
                let mut scratch = vec![f32::NAN; plan.scratch_len() + 2];
                let passes = plan.bind(
                    unsafe { source.as_ptr().add(origin) },
                    unsafe { output.as_mut_ptr().add(1) },
                    unsafe { scratch.as_mut_ptr().add(1) },
                );
                for _ in 0..2 {
                    scratch.fill(f32::NAN);
                    unsafe {
                        for args in &passes {
                            <f32 as ReduceKernel>::COLUMN_SUM.dispatch(*args);
                        }
                    }
                    for batch in 0..batches {
                        for column in 0..columns {
                            let expected: f32 = (0..rows)
                                .map(|row| source[origin + batch * batch_stride + row * stride + column])
                                .sum();
                            assert_eq!(output[1 + batch * columns + column], expected);
                        }
                    }
                    assert!(output[0].is_nan() && output[batches * columns + 1].is_nan());
                    assert!(scratch[0].is_nan() && scratch[plan.scratch_len() + 1].is_nan());
                }
            }
        }
        let empty = PreparedReduce::new(&DynLayout::contiguous(&[0, 128, 128]).unwrap(), &[0, 1, 128]).unwrap();
        assert!(empty.column_sum_plan::<f32>(&gpu()).is_none());
    }
    #[test]
    fn coalesces_reduced_axes_without_changing_logical_order() {
        for (strides, target, expected) in [
            ([12, 4, 1], &[][..], &[24, 1][..]),
            ([24, 8, 2], &[][..], &[24, 2][..]),
            ([1, 2, 6], &[][..], &[2, 3, 4, 1, 2, 6][..]),
            ([0, 0, 0], &[][..], &[24, 0][..]),
            ([0, 4, 1], &[][..], &[2, 12, 0, 1][..]),
            ([12, 4, 1], &[2usize, 1, 1][..], &[2, 12, 12, 1][..]),
            ([12, 4, 1], &[2, 3, 1][..], &[2, 3, 4, 12, 4, 1][..]),
        ] {
            let layout = DynLayout::strided(&[2, 3, 4], &strides).unwrap();
            let prepared = PreparedReduce::new(&layout, target).unwrap();
            assert_eq!(prepared.metadata(), expected);
            let source: Vec<f32> = (0..48).map(|i| (i % 13) as f32 - 6.).collect();
            let mut output = vec![0.; prepared.output_layout().numel()];
            unsafe {
                prepared.bind(source.as_ptr(), output.as_mut_ptr()).dispatch();
            }
            let mut reference = vec![0.; output.len()];
            for i in 0..2 {
                for j in 0..3 {
                    for k in 0..4 {
                        let index = if target.is_empty() {
                            0
                        } else if target[1] == 1 {
                            i
                        } else {
                            i * 3 + j
                        };
                        reference[index] += source[i * strides[0] + j * strides[1] + k * strides[2]];
                    }
                }
            }
            assert_eq!(output, reference);
        }
    }
}
