use crate::arguments::{
    BoundCopyArgs,
    CopyArgs,
    Stored,
};
use clumsy_compute::{
    DynLayout,
    LayoutError,
    element::packet::{
        Axes,
        Dividers,
    },
    prepared_axes::PreparedAxes,
};
use core::marker::PhantomData;

/// Host-owned source-layout metadata for a copy of `T` values into contiguous
/// logical order, in the words that move them.
pub struct PreparedCopy<T> {
    /// Words copied: those of one value for each value of the layout.
    len: usize,
    metadata: PreparedAxes<1, Axes<2, 4>>,
    value: PhantomData<fn(T)>,
}
impl<T: Stored> PreparedCopy<T> {
    pub fn new(layout: &DynLayout) -> Result<Self, LayoutError> {
        let values = layout.numel();
        let len = values.checked_mul(T::WORDS).ok_or(LayoutError::ArithmeticOverflow)?;
        let metadata = if layout.is_contiguous() || values <= 1 {
            PreparedAxes::Flat
        } else {
            // The words of a wider value are its innermost axis, and every
            // other stride counts them.
            let outer = layout.rank();
            let rank = outer
                .checked_add(usize::from(T::WORDS > 1))
                .ok_or(LayoutError::ArithmeticOverflow)?;
            // Copy distinguishes word-count overflow from a reservation that
            // exceeds Vec's byte-capacity limit, including on 32-bit hosts.
            rank.checked_mul(2).ok_or(LayoutError::ArithmeticOverflow)?;
            // A unit axis's stride addresses nothing and may hold any value,
            // so a wider value's scaling leaves it out.
            let unused = |axis: usize| T::WORDS > 1 && layout.dim(axis) == 1;
            for axis in (0..outer).filter(|&axis| !unused(axis)) {
                layout
                    .stride(axis)
                    .checked_mul(T::WORDS)
                    .ok_or(LayoutError::ArithmeticOverflow)?;
            }
            PreparedAxes::preserved::<{ Axes::<2, 4>::CAPACITY }>(
                rank,
                |axis| {
                    if axis >= outer {
                        (T::WORDS, [1])
                    } else if unused(axis) {
                        (1, [0])
                    } else {
                        (layout.dim(axis), [layout.stride(axis) * T::WORDS])
                    }
                },
                |dims, [strides]| Axes::inline(dims, [strides], Dividers::None),
            )
            .map_err(|error| match error {
                LayoutError::ArithmeticOverflow => LayoutError::AllocationFailed,
                error => error,
            })?
        };
        Ok(Self {
            len,
            metadata,
            value: PhantomData,
        })
    }
    pub fn metadata(&self) -> &[u8] {
        self.metadata.metadata()
    }
    /// Dimension and stride planes for a typed, read-only shader binding.
    pub fn metadata_words(&self) -> &[u64] {
        self.metadata.words()
    }
    pub fn bind(&self, source: *const T, output: *mut T) -> BoundCopyArgs<T::Word> {
        let args = CopyArgs::new(source.cast::<T::Word>(), output.cast::<T::Word>(), self.len);
        match &self.metadata {
            PreparedAxes::Flat => BoundCopyArgs::Flat(args),
            PreparedAxes::Inline(layout) => BoundCopyArgs::Inline32(args.with_inline(*layout)),
            PreparedAxes::Wide { words, rank } => BoundCopyArgs::Strided64(args.with_strides(words.as_ptr(), *rank)),
        }
    }
}
