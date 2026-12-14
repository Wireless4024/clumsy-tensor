//! One host preparation for either backend. The executor only binds allocations.
use crate::arguments::{
    BinaryArgs,
    BoundBinaryArgs,
};
use clumsy_compute::{
    DynLayout,
    LayoutError,
    element::packet::{
        Axes,
        Dividers,
    },
    prepared_axes::{
        PreparedAxes,
        contiguous_output,
    },
};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PrepareError {
    #[error("{0}")]
    Layout(LayoutError),
    #[error("cannot broadcast axis {axis}: {lhs} against {rhs}")]
    Broadcast { axis: usize, lhs: usize, rhs: usize },
}
impl From<LayoutError> for PrepareError {
    fn from(value: LayoutError) -> Self {
        Self::Layout(value)
    }
}

/// Validated broadcast shape and normalized metadata. No input/output allocation,
/// address ownership, backend selection, or numerical implementation lives here.
/// Inline metadata allocates nothing and moves into the bound argument. External
/// metadata is borrowed: keep this owner alive for CPU reads or its GPU upload.
pub struct Prepared {
    output: DynLayout,
    metadata: PreparedAxes<2, Axes<5>>,
}

/// Borrowed, allocation-free traversal of a prepared binary operation.
///
/// Each axis is `[dimension, lhs_stride, rhs_stride]`, with strides in elements.
/// Singleton axes have been removed and adjacent axes merged only when both
/// input mappings permit it. Flat work has one logical `[len, 1, 1]` axis,
/// including empty and singleton domains; it does not expose the native packet's
/// rank-zero contiguous encoding. No data addresses or metadata pointers are bound.
#[derive(Clone, Copy)]
pub struct Traversal<'a> {
    prepared: &'a Prepared,
}

impl Traversal<'_> {
    pub fn len(&self) -> usize {
        self.prepared.output.numel()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn rank(&self) -> usize {
        match &self.prepared.metadata {
            PreparedAxes::Flat => 1,
            PreparedAxes::Inline(layout) => layout.rank(),
            PreparedAxes::Wide { rank, .. } => *rank,
        }
    }
    /// Return a normalized axis, or `None` when `index >= rank()`.
    pub fn axis(&self, index: usize) -> Option<[u64; 3]> {
        (index < self.rank()).then(|| self.normalized_axis(index))
    }
    pub fn axes(&self) -> impl ExactSizeIterator<Item = [u64; 3]> + DoubleEndedIterator + '_ {
        (0..self.rank()).map(|index| self.normalized_axis(index))
    }
    fn normalized_axis(&self, index: usize) -> [u64; 3] {
        match &self.prepared.metadata {
            PreparedAxes::Flat => [self.len() as u64, 1, 1],
            PreparedAxes::Inline(layout) => {
                let planes = unsafe { layout.inline_planes() };
                [
                    u64::from(planes[0][index]),
                    u64::from(planes[1][index]),
                    u64::from(planes[2][index]),
                ]
            }
            PreparedAxes::Wide { words, rank } => [words[index], words[*rank + index], words[2 * *rank + index]],
        }
    }
}

impl Prepared {
    pub fn output_layout(&self) -> &DynLayout {
        &self.output
    }
    pub fn into_output_layout(self) -> DynLayout {
        self.output
    }
    /// Inspect normalized element traversal without binding a native argument.
    pub fn traversal(&self) -> Traversal<'_> {
        Traversal { prepared: self }
    }
    /// Candidate GPU work/proof while metadata belongs to the host. The policy
    /// resolves effective addresses later; retain this when uploading external axes.
    pub fn work<T: clumsy_compute::memory::MemoryValue>(
        &self,
    ) -> Result<clumsy_compute::raw_tensor::MapWork, clumsy_compute::launch::LaunchError> {
        self.work_for::<T, T, T>()
    }
    /// Input/output capabilities must both support a packet before planning one.
    pub fn work_for<
        T: clumsy_compute::memory::MemoryValue,
        R: clumsy_compute::memory::MemoryValue,
        U: clumsy_compute::memory::MemoryValue,
    >(
        &self,
    ) -> Result<clumsy_compute::raw_tensor::MapWork, clumsy_compute::launch::LaunchError> {
        if size_of::<T>() != size_of::<R>() {
            return Ok(clumsy_compute::raw_tensor::MapWork::scalar(self.output.numel() as u64));
        }
        fn describe<T: clumsy_compute::memory::MemoryValue, U: clumsy_compute::memory::MemoryValue>(
            lhs: impl clumsy_compute::Layout,
            rhs: impl clumsy_compute::Layout,
            len: usize,
        ) -> Result<clumsy_compute::raw_tensor::MapWork, clumsy_compute::launch::LaunchError> {
            use clumsy_compute::{
                Contiguous,
                RawTensor,
            };
            let a = RawTensor::from_raw_parts(core::ptr::null::<T>(), lhs);
            let b = RawTensor::from_raw_parts(core::ptr::null::<T>(), rhs);
            let output = RawTensor::from_raw_parts_mut(core::ptr::null_mut::<U>(), Contiguous::new(len));
            a.map2_work(&b, &output)
        }
        let len = self.output.numel();
        match &self.metadata {
            PreparedAxes::Flat => describe::<T, U>(
                clumsy_compute::Contiguous::new(len),
                clumsy_compute::Contiguous::new(len),
                len,
            ),
            PreparedAxes::Inline(layout) => {
                let rank = layout.rank();
                let planes = unsafe { layout.inline_planes() };
                let [dims, lhs, rhs] = [(rank, &planes[0]), (rank, &planes[1]), (rank, &planes[2])];
                describe::<T, U>((len, dims, lhs), (len, dims, rhs), len)
            }
            PreparedAxes::Wide { words, rank } => {
                let (dims, strides) = words.split_at(*rank);
                let (lhs, rhs) = strides.split_at(*rank);
                describe::<T, U>((len, dims, lhs), (len, dims, rhs), len)
            }
        }
    }
    /// External metadata requiring upload. Flat and inline forms return empty:
    /// small axes travel within the argument itself, not a separate device buffer.
    pub fn metadata(&self) -> &[u8] {
        self.metadata.metadata()
    }
    /// Bind raw data pointers without copying payload or cloning owners. CPU execution and
    /// GPU submission use the same contained struct. Only external metadata
    /// requires uploading metadata() and rebinding its pointer before GPU use.
    pub fn bind<T, R, U>(&self, lhs: *const T, rhs: *const R, output: *mut U) -> BoundBinaryArgs<T, U, R> {
        let args = BinaryArgs::new(lhs, rhs, output, self.output.numel());
        match &self.metadata {
            PreparedAxes::Flat => args,
            PreparedAxes::Inline(layout) => args.with_inline(*layout),
            PreparedAxes::Wide { words, rank } => args.with_strides(words.as_ptr(), *rank),
        }
    }
}

fn dimension(layout: &DynLayout, rank: usize, axis: usize) -> usize {
    if axis < rank - layout.rank() {
        1
    } else {
        layout.dim(axis - (rank - layout.rank()))
    }
}
fn stride(layout: &DynLayout, rank: usize, axis: usize) -> usize {
    if axis < rank - layout.rank() {
        return 0;
    }
    let axis = axis - (rank - layout.rank());
    if layout.dim(axis) == 1 { 0 } else { layout.stride(axis) }
}
/// Prepare binary shape/strides once, independent of dtype and CPU/GPU allocation.
/// Input layouts must already describe valid readable storage at the executor.
/// The typed executor additionally validates output bytes for its output dtype.
pub fn prepare(lhs: &DynLayout, rhs: &DynLayout) -> Result<Prepared, PrepareError> {
    let rank = lhs.rank().max(rhs.rank());
    let output = contiguous_output(rank, |axis| {
        let a = dimension(lhs, rank, axis);
        let b = dimension(rhs, rank, axis);
        if a == b || b == 1 {
            Ok(a)
        } else if a == 1 {
            Ok(b)
        } else {
            Err(PrepareError::Broadcast { axis, lhs: a, rhs: b })
        }
    })?;
    let metadata = PreparedAxes::normalized::<6>(
        &output,
        |axis| [stride(lhs, rank, axis), stride(rhs, rank, axis)],
        |dims, [lhs, rhs]| Axes::inline(dims, [lhs, rhs], Dividers::Count),
    )?;
    Ok(Prepared { output, metadata })
}
