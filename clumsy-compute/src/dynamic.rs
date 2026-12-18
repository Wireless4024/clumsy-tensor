use crate::element::{
    self,
    Axes,
    Layout,
};
use alloc::{
    boxed::Box,
    vec::Vec,
};

const INLINE_RANK: usize = clumsy_compute_macros::clumsy_config_literal!("clumsy.layout.inline_rank", [0..=255], 6);

/// Invalid metadata, never a claim about allocation ownership or write access.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum LayoutError {
    #[error("dimension/stride or coordinate rank mismatch")]
    RankMismatch,
    #[error("layout extent or offset overflow")]
    ArithmeticOverflow,
    #[error("layout metadata allocation failed")]
    AllocationFailed,
    #[error("axis outside layout rank")]
    AxisOutOfBounds,
    #[error("coordinate outside layout")]
    CoordinateOutOfBounds,
    #[error("axes must be a permutation of the layout rank")]
    InvalidPermutation,
    #[error("reshape requires contiguous storage and equal element counts")]
    IncompatibleReshape,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Axis {
    dim: usize,
    stride: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Metadata {
    Inline {
        rank: u8,
        contiguous: bool,
        dims: [u32; INLINE_RANK],
        strides: [u32; INLINE_RANK],
    },
    Indirect {
        contiguous: bool,
        axes: Box<[Axis]>,
    },
}

/// Owned, runtime-rank element layout with zero-based offsets.
///
/// Up to six axes fit inline by default when each stored dimension/stride fits u32.
/// `clumsy.layout.inline_rank` selects 0..=255 at build time; missing/null uses six.
/// The bound preserves the inline u8 rank; zero keeps only scalar metadata inline.
/// Element counts, spans, and computations always use usize, even for inline
/// metadata. Large fields or high rank use ONE indirect axis allocation. Clone
/// of an inline layout allocates nothing; indirect clone copies its metadata.
/// The allocation's base offset belongs to its tensor/view, not this layout.
///
/// Read-only broadcast/overlap is representable; no writable-injectivity proof
/// is implied. Rank zero is a scalar. Any zero dimension makes an empty domain.
/// Byte-layout/swizzle maps are not implicitly converted to element strides.
///
/// ```
/// use clumsy_compute::{DynLayout, Layout};
/// let layout = DynLayout::strided(&[2, 3], &[1, 2]).unwrap();
/// assert_eq!(layout.offset(&[1, 2]).unwrap(), 5);
/// fn kernel_metadata<L: Layout>(layout: L) -> usize { layout.numel() }
/// assert_eq!(kernel_metadata(&layout), 6);
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DynLayout {
    metadata: Metadata,
    numel: usize,
    span: usize,
}

fn count(mut dims: impl Iterator<Item = usize> + Clone) -> Result<usize, LayoutError> {
    if dims.clone().any(|dim| dim == 0) {
        return Ok(0);
    }
    dims.try_fold(1usize, |n, d| n.checked_mul(d).ok_or(LayoutError::ArithmeticOverflow))
}

impl DynLayout {
    /// Configured maximum rank for inline metadata. Larger ranks use indirect storage.
    pub const INLINE_RANK: usize = INLINE_RANK;

    pub fn contiguous(dims: impl Axes) -> Result<Self, LayoutError> {
        if !dims.valid() {
            return Err(LayoutError::RankMismatch);
        }
        Self::contiguous_from((0..dims.len()).map(move |axis| dims.get(axis)))
    }

    fn contiguous_from(dims: impl DoubleEndedIterator<Item = usize> + Clone) -> Result<Self, LayoutError> {
        let rank = dims.clone().count();
        let numel = count(dims.clone())?;
        // The checked product proves these suffix products fit. Empty layouts
        // canonically use zero strides, without computing unused products.
        let axes = dims.rev().scan(1usize, move |stride, dim| {
            let axis = Axis {
                dim,
                stride: if numel == 0 { 0 } else { *stride },
            };
            if numel != 0 {
                *stride *= dim;
            }
            Some(axis)
        });
        Self::build(rank, numel, axes)
    }

    pub fn strided(dims: &[usize], strides: &[usize]) -> Result<Self, LayoutError> {
        if dims.len() != strides.len() {
            return Err(LayoutError::RankMismatch);
        }
        Self::build(
            dims.len(),
            count(dims.iter().copied())?,
            dims.iter()
                .zip(strides)
                .rev()
                .map(|(&dim, &stride)| Axis { dim, stride }),
        )
    }

    fn build<I: Iterator<Item = Axis> + Clone>(rank: usize, numel: usize, axes: I) -> Result<Self, LayoutError> {
        let mut dims = [0u32; INLINE_RANK];
        let mut strides = [0u32; INLINE_RANK];
        let mut inline = rank <= INLINE_RANK;
        let mut max_offset = 0usize;
        let mut expected = 1usize;
        let mut contiguous = true;
        for (reverse_axis, axis) in axes.clone().enumerate() {
            if inline {
                if let (Ok(dim), Ok(stride)) = (u32::try_from(axis.dim), u32::try_from(axis.stride)) {
                    dims[rank - 1 - reverse_axis] = dim;
                    strides[rank - 1 - reverse_axis] = stride;
                } else {
                    inline = false;
                }
            }
            if numel != 0 {
                let term = (axis.dim - 1)
                    .checked_mul(axis.stride)
                    .ok_or(LayoutError::ArithmeticOverflow)?;
                max_offset = max_offset.checked_add(term).ok_or(LayoutError::ArithmeticOverflow)?;
                contiguous &= axis.dim <= 1 || axis.stride == expected;
                expected *= axis.dim; // count() already checked the full product.
            }
        }
        let span = if numel == 0 {
            0
        } else {
            max_offset.checked_add(1).ok_or(LayoutError::ArithmeticOverflow)?
        };
        let metadata = if inline {
            Metadata::Inline {
                rank: rank as u8,
                contiguous,
                dims,
                strides,
            }
        } else {
            let mut owned = Vec::new();
            owned
                .try_reserve_exact(rank)
                .map_err(|_| LayoutError::AllocationFailed)?;
            owned.extend(axes);
            owned.reverse();
            Metadata::Indirect {
                contiguous,
                axes: owned.into_boxed_slice(),
            }
        };
        Ok(Self { metadata, numel, span })
    }

    #[inline]
    pub fn rank(&self) -> usize {
        match &self.metadata {
            Metadata::Inline { rank, .. } => *rank as usize,
            Metadata::Indirect { axes, .. } => axes.len(),
        }
    }
    #[inline]
    pub fn is_inline(&self) -> bool {
        matches!(self.metadata, Metadata::Inline { .. })
    }
    #[inline]
    pub fn numel(&self) -> usize {
        self.numel
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.numel == 0
    }
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        match &self.metadata {
            Metadata::Inline { contiguous, .. } | Metadata::Indirect { contiguous, .. } => *contiguous,
        }
    }
    /// Required storage span in ELEMENTS, including the last element.
    #[inline]
    pub fn span_elements(&self) -> usize {
        self.span
    }
    #[inline]
    pub fn dim(&self, axis: usize) -> usize {
        match &self.metadata {
            Metadata::Inline { rank, dims, .. } => {
                assert!(axis < *rank as usize);
                dims[axis] as usize
            }
            Metadata::Indirect { axes, .. } => axes[axis].dim,
        }
    }
    #[inline]
    pub fn stride(&self, axis: usize) -> usize {
        match &self.metadata {
            Metadata::Inline { rank, strides, .. } => {
                assert!(axis < *rank as usize);
                strides[axis] as usize
            }
            Metadata::Indirect { axes, .. } => axes[axis].stride,
        }
    }
    /// Widen one stored value at a time; no temporary wide metadata buffer.
    pub fn dims(&self) -> impl ExactSizeIterator<Item = usize> + DoubleEndedIterator + Clone + '_ {
        (0..self.rank()).map(|i| self.dim(i))
    }
    pub fn strides(&self) -> impl ExactSizeIterator<Item = usize> + DoubleEndedIterator + '_ {
        (0..self.rank()).map(|i| self.stride(i))
    }
    pub fn offset(&self, coordinates: &[usize]) -> Result<usize, LayoutError> {
        if coordinates.len() != self.rank() {
            return Err(LayoutError::RankMismatch);
        }
        let mut offset = 0;
        for (axis, &index) in coordinates.iter().enumerate() {
            if index >= self.dim(axis) {
                return Err(LayoutError::CoordinateOutOfBounds);
            }
            offset += index * self.stride(axis); // Validated full span bounds every term.
        }
        Ok(offset)
    }
    pub fn permute(&self, axes: &[usize]) -> Result<Self, LayoutError> {
        if axes.len() != self.rank() {
            return Err(LayoutError::RankMismatch);
        }
        for (i, &axis) in axes.iter().enumerate() {
            if axis >= self.rank() || axes[..i].contains(&axis) {
                return Err(LayoutError::InvalidPermutation);
            }
        }
        Self::build(
            self.rank(),
            self.numel,
            axes.iter().rev().map(|&axis| Axis {
                dim: self.dim(axis),
                stride: self.stride(axis),
            }),
        )
    }
    pub fn reshape(&self, dims: impl Axes) -> Result<Self, LayoutError> {
        if !self.is_contiguous() {
            return Err(LayoutError::IncompatibleReshape);
        }
        let output = Self::contiguous(dims)?;
        if output.numel() != self.numel {
            return Err(LayoutError::IncompatibleReshape);
        }
        Ok(output)
    }

    /// Contiguous output layout after reducing selected axes. Other dimensions
    /// retain their order; selected axes are removed or kept with extent one.
    pub fn reduced(&self, axes: &[usize], keepdim: bool) -> Result<Self, LayoutError> {
        for (i, &axis) in axes.iter().enumerate() {
            if axis >= self.rank() {
                return Err(LayoutError::AxisOutOfBounds);
            }
            if axes[..i].contains(&axis) {
                return Err(LayoutError::InvalidPermutation);
            }
        }
        Self::contiguous_from(self.dims().enumerate().filter_map(|(axis, dim)| {
            if axes.contains(&axis) {
                keepdim.then_some(1)
            } else {
                Some(dim)
            }
        }))
    }
}

impl element::sealed::Axes for &Vec<usize> {}
impl Axes for &Vec<usize> {
    fn len(&self) -> usize {
        Vec::len(self)
    }
    fn get(&self, axis: usize) -> usize {
        self[axis]
    }
    unsafe fn get_unchecked(&self, axis: usize) -> usize {
        *<[usize]>::get_unchecked(self, axis)
    }
    unsafe fn reverse_unchecked(&self, f: impl FnMut(usize, usize)) {
        self.as_slice().reverse_unchecked(f)
    }
}
impl element::sealed::Axes for &Box<[usize]> {}
impl Axes for &Box<[usize]> {
    fn len(&self) -> usize {
        self.as_ref().len()
    }
    fn get(&self, axis: usize) -> usize {
        self[axis]
    }
    unsafe fn get_unchecked(&self, axis: usize) -> usize {
        *self.as_ref().get_unchecked(axis)
    }
    unsafe fn reverse_unchecked(&self, f: impl FnMut(usize, usize)) {
        self.as_ref().reverse_unchecked(f)
    }
}

// The owned metadata is not Copy. A borrowed descriptor IS Copy, so the existing
// kernel view/traversal contract can consume it without a second layout trait.
impl element::sealed::Axes for &DynLayout {}
impl Axes for &DynLayout {
    #[inline(always)]
    fn len(&self) -> usize {
        self.rank()
    }
    #[inline(always)]
    fn get(&self, axis: usize) -> usize {
        self.dim(axis)
    }
    #[inline(always)]
    unsafe fn get_unchecked(&self, axis: usize) -> usize {
        self.dim(axis)
    }
    #[inline(always)]
    unsafe fn reverse_unchecked(&self, mut f: impl FnMut(usize, usize)) {
        for axis in (0..self.rank()).rev() {
            f(axis, self.dim(axis));
        }
    }
}
impl element::sealed::Layout for &DynLayout {}
impl<'a> Layout for &'a DynLayout {
    const RANK: usize = 0;
    type Dimensions<const R: usize> = &'a DynLayout;
    #[inline(always)]
    fn dimensions<const R: usize>(&self) -> Self::Dimensions<R> {
        const {
            assert!(R == 0, "runtime layouts use a runtime-rank view");
        }
        self
    }
    #[inline(always)]
    fn rank(&self) -> usize {
        DynLayout::rank(self)
    }
    #[inline(always)]
    fn dim(&self, axis: usize) -> usize {
        DynLayout::dim(self, axis)
    }
    #[inline(always)]
    fn stride(&self, axis: usize) -> usize {
        DynLayout::stride(self, axis)
    }
    #[inline(always)]
    fn numel(&self) -> usize {
        DynLayout::numel(self)
    }
    #[inline(always)]
    fn is_contiguous(&self) -> bool {
        DynLayout::is_contiguous(self)
    }
}
