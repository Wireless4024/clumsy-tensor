use core::num::NonZeroUsize;

/// Row-major coordinates with three positive inner extents.
///
/// The outer extent is not needed to decode an index: its coordinate is the
/// final quotient. This also represents NCL as `[N, C, 1, L]`, or any other
/// four-axis domain whose last three extents are known to be positive.
#[derive(Clone, Copy, Debug)]
pub struct Dense4 {
    inner: [NonZeroUsize; 3],
}

impl Dense4 {
    /// # Safety
    /// Every inner extent must be positive. Construct after handling empty
    /// domains. This proves division is valid; it does not validate a total
    /// element count, allocation extent or a later memory access.
    #[inline(always)]
    pub const unsafe fn new_unchecked(inner: [usize; 3]) -> Self {
        Self {
            inner: [
                NonZeroUsize::new_unchecked(inner[0]),
                NonZeroUsize::new_unchecked(inner[1]),
                NonZeroUsize::new_unchecked(inner[2]),
            ],
        }
    }

    #[inline(always)]
    pub const fn inner(self) -> [usize; 3] {
        [self.inner[0].get(), self.inner[1].get(), self.inner[2].get()]
    }

    /// Decode without multiplying extents or reducing the outer coordinate.
    #[inline(always)]
    pub fn unravel(self, index: usize) -> [usize; 4] {
        let [channels, height, width] = self.inner();
        let x = index % width;
        let row = index / width;
        let y = row % height;
        let plane = row / height;
        [plane / channels, plane % channels, y, x]
    }
}

/// Four physical strides in stored elements, including zero broadcast strides.
/// This is pure address arithmetic; it neither accesses nor validates memory.
#[derive(Clone, Copy, Debug)]
pub struct Strides4([usize; 4]);

impl Strides4 {
    #[inline(always)]
    pub const fn new(strides: [usize; 4]) -> Self {
        Self(strides)
    }

    #[inline(always)]
    pub const fn get(self, axis: usize) -> usize {
        self.0[axis]
    }

    /// Form an element offset. Products and their sum must fit usize; callers
    /// establish the allocation bounds separately before accessing this offset.
    #[inline(always)]
    pub fn offset(self, [outer, channel, y, x]: [usize; 4]) -> usize {
        outer * self.0[0] + channel * self.0[1] + y * self.0[2] + x * self.0[3]
    }
}
