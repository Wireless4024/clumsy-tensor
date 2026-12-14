//! Layout metadata with prepared logical-coordinate division.
use super::{
    Layout,
    sealed,
};

/// Borrow prepared dividers without narrowing the layout's storage offsets.
#[derive(Clone, Copy, Debug)]
pub struct PreparedLayout<'a, L> {
    layout: L,
    divisors: [&'a [u32; 6]; 2],
}

impl<'a, L: Layout> PreparedLayout<'a, L> {
    /// Retain divider metadata already validated by the argument producer.
    /// # Safety
    /// The layout must have valid metadata, rank <= 6, a matching shape/count
    /// and count <= INT32_MAX. For a nonempty layout, every active dimension
    /// is positive and its multiplier/shift pair equals prepare_divisor(dim).
    /// Divider axes have the same order as the layout. Strides and accumulated
    /// storage offsets remain governed by the ordinary layout/IO contracts.
    #[inline(always)]
    pub const unsafe fn new(layout: L, divisors: [&'a [u32; 6]; 2]) -> Self {
        Self { layout, divisors }
    }
}

impl<L: Layout> sealed::Layout for PreparedLayout<'_, L> {}
impl<L: Layout> Layout for PreparedLayout<'_, L> {
    const RANK: usize = L::RANK;
    type Dimensions<const R: usize> = L::Dimensions<R>;
    #[inline(always)]
    fn dimensions<const R: usize>(&self) -> Self::Dimensions<R> {
        self.layout.dimensions()
    }
    #[inline(always)]
    fn rank(&self) -> usize {
        self.layout.rank()
    }
    #[inline(always)]
    fn metadata_valid(&self) -> bool {
        self.layout.metadata_valid()
    }
    #[inline(always)]
    fn dim(&self, axis: usize) -> usize {
        self.layout.dim(axis)
    }
    #[inline(always)]
    fn stride(&self, axis: usize) -> usize {
        self.layout.stride(axis)
    }
    #[inline(always)]
    unsafe fn stride_unchecked(&self, axis: usize) -> usize {
        self.layout.stride_unchecked(axis)
    }
    #[inline(always)]
    unsafe fn reverse_dimensions_unchecked(&self, f: impl FnMut(usize, usize)) {
        self.layout.reverse_dimensions_unchecked(f);
    }
    #[inline(always)]
    fn numel(&self) -> usize {
        self.layout.numel()
    }
    #[inline(always)]
    unsafe fn coordinates_unchecked(&self, index: usize, mut coordinate: impl FnMut(usize, usize)) {
        super::offset::prepared_coordinates::<0>(
            index as u32,
            self.rank(),
            #[inline(always)]
            |axis| self.dim(axis) as u32,
            self.divisors,
            #[inline(always)]
            |axis, value| coordinate(axis, value as usize),
        );
    }
}
