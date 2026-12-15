//! Nonowning coordinate maps. Byte offsets are deliberately distinct from the
//! element strides of the existing RawTensor Layout trait (not changed here).
//! <https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html>
use core::marker::ConstParamTy;

/// Typed left-to-right composition; never moves data or allocates storage.
/// map is checked where the map has a bounded domain. Custom implementations
/// define their own domain; map_unchecked accepts only valid intermediate values.
pub trait Mapping: Sized {
    type Input;
    type Output;
    fn map(&self, input: Self::Input) -> Self::Output;
    /// # Safety
    /// Input and every intermediate coordinate/offset must be in this mapping's
    /// domain, with all arithmetic representable. Does not validate any memory.
    #[inline(always)]
    unsafe fn map_unchecked(&self, input: Self::Input) -> Self::Output {
        self.map(input)
    }
    #[inline(always)]
    fn then<N: Mapping<Input = Self::Output>>(self, next: N) -> Then<Self, N> {
        Then(self, next)
    }
    /// Select local coordinates BEFORE applying the parent, including its swizzle.
    /// The tile must fit the parent's domain when mapped; construction alone does
    /// not prove that. In particular, no additive rebasing of a swizzle is assumed.
    #[inline(always)]
    fn tile<const R: usize>(self, shape: [usize; R], origin: [usize; R]) -> Then<Tile<R>, Self>
    where
        Self: Mapping<Input = [usize; R]>,
    {
        Then(Tile::new(shape, origin), self)
    }
}

impl<M: Mapping> Mapping for &M {
    type Input = M::Input;
    type Output = M::Output;
    #[inline(always)]
    fn map(&self, x: Self::Input) -> Self::Output {
        M::map(*self, x)
    }
    #[inline(always)]
    unsafe fn map_unchecked(&self, x: Self::Input) -> Self::Output {
        unsafe { M::map_unchecked(*self, x) }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Then<A, B>(A, B);
impl<A: Mapping, B: Mapping<Input = A::Output>> Mapping for Then<A, B> {
    type Input = A::Input;
    type Output = B::Output;
    #[inline(always)]
    fn map(&self, c: Self::Input) -> Self::Output {
        self.1.map(self.0.map(c))
    }
    #[inline(always)]
    unsafe fn map_unchecked(&self, c: Self::Input) -> Self::Output {
        unsafe { self.1.map_unchecked(self.0.map_unchecked(c)) }
    }
}

/// Affine byte layout, constructed by const fns or from runtime metadata.
/// Nonnegative strides include broadcast/aliasing. A layout NEVER proves unique
/// writable storage, allocation size, alignment, or collective participation.
/// Rank zero is one scalar at offset zero. Any zero extent makes an empty domain.
/// ```
/// use clumsy_compute::layout::{Layout, Mapping};
/// const L: Layout<2> = Layout::row_major::<u32>([3, 5]);
/// assert_eq!(L.map([2, 4]), 56);
/// assert_eq!(L.permute([1, 0]).map([4, 2]), 56);
/// assert_eq!(L.span_bytes(4), 60);
/// ```
/// ```compile_fail
/// use clumsy_compute::layout::Layout;
/// const BAD: Layout<2> = Layout::row_major::<u32>([3, 5]).permute([0, 0]);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq, ConstParamTy)]
pub struct Layout<const R: usize> {
    shape: [usize; R],
    strides: [usize; R],
}
impl<const R: usize> Layout<R> {
    /// Validate representable offsets. Empty domains accept unused strides.
    pub const fn strided_bytes(shape: [usize; R], strides: [usize; R]) -> Self {
        let out = Self { shape, strides };
        let _ = out.max_offset();
        out
    }
    /// Construct a layout whose affine starting offsets are already proven.
    /// # Safety
    /// For a nonempty domain, every term and the sum of
    /// `(shape[i] - 1) * strides[i]` must fit `usize`. Empty domains permit
    /// arbitrary unused strides; rank zero denotes the scalar at offset zero.
    /// This proves no backing span, value width, alignment or writable uniqueness.
    #[inline(always)]
    pub(crate) const unsafe fn strided_bytes_unchecked(shape: [usize; R], strides: [usize; R]) -> Self {
        Self { shape, strides }
    }
    /// Empty row-major layouts canonically use zero strides, avoiding irrelevant
    /// overflow in a shape whose other dimensions may be arbitrarily large.
    pub const fn row_major<T>(shape: [usize; R]) -> Self {
        assert!(size_of::<T>() != 0, "zero-sized layout elements are unsupported");
        let mut out = Self { shape, strides: [0; R] };
        if out.is_empty() {
            return out;
        }
        let mut p = size_of::<T>();
        let mut i = R;
        while i > 0 {
            i -= 1;
            out.strides[i] = p;
            p = match p.checked_mul(shape[i]) {
                Some(n) => n,
                None => panic!("layout byte extent overflow"),
            };
        }
        out
    }
    pub const fn rank(self) -> usize {
        R
    }
    pub const fn shape(self) -> [usize; R] {
        self.shape
    }
    pub const fn strides_bytes(self) -> [usize; R] {
        self.strides
    }
    pub const fn is_empty(self) -> bool {
        let mut i = 0;
        while i < R {
            if self.shape[i] == 0 {
                return true;
            }
            i += 1;
        }
        false
    }
    /// Maximum starting offset; None denotes an empty domain, not a scalar.
    pub const fn max_offset(self) -> Option<usize> {
        if self.is_empty() {
            return None;
        }
        let mut n = 0usize;
        let mut i = 0;
        while i < R {
            let term = match (self.shape[i] - 1).checked_mul(self.strides[i]) {
                Some(v) => v,
                None => panic!("layout offset overflow"),
            };
            n = match n.checked_add(term) {
                Some(v) => v,
                None => panic!("layout offset overflow"),
            };
            i += 1;
        }
        Some(n)
    }
    /// Required address span including one stored value, NOT the number of
    /// logical values times their width. Broadcast and pitched layouts differ.
    pub const fn span_bytes(self, value_bytes: usize) -> usize {
        assert!(value_bytes > 0, "zero-sized layout elements are unsupported");
        match self.max_offset() {
            None => 0,
            Some(n) => match n.checked_add(value_bytes) {
                Some(v) => v,
                None => panic!("layout byte extent overflow"),
            },
        }
    }
    pub const fn offset(self, c: [usize; R]) -> usize {
        let mut n = 0;
        let mut i = 0;
        while i < R {
            assert!(c[i] < self.shape[i], "coordinate outside layout");
            n += c[i] * self.strides[i];
            i += 1;
        }
        n
    }
    pub const fn permute(self, axes: [usize; R]) -> Self {
        let mut out = self;
        let mut seen = [false; R];
        let mut i = 0;
        while i < R {
            assert!(axes[i] < R, "permutation axis outside rank");
            assert!(!seen[axes[i]], "duplicate permutation axis");
            seen[axes[i]] = true;
            out.shape[i] = self.shape[axes[i]];
            out.strides[i] = self.strides[axes[i]];
            i += 1;
        }
        out
    }
}
impl<const R: usize> Mapping for Layout<R> {
    type Input = [usize; R];
    type Output = usize;
    #[inline(always)]
    fn map(&self, c: Self::Input) -> usize {
        self.offset(c)
    }
    #[inline(always)]
    unsafe fn map_unchecked(&self, c: Self::Input) -> usize {
        let mut n = 0;
        let mut i = 0;
        while i < R {
            n += c[i] * self.strides[i];
            i += 1;
        }
        n
    }
}

/// Local bounded coordinate -> parent coordinate. No storage or data movement.
#[derive(Clone, Copy, Debug)]
pub struct Tile<const R: usize> {
    shape: [usize; R],
    origin: [usize; R],
}
impl<const R: usize> Tile<R> {
    pub const fn new(shape: [usize; R], origin: [usize; R]) -> Self {
        let mut i = 0;
        let mut empty = false;
        while i < R {
            empty |= shape[i] == 0;
            i += 1;
        }
        if !empty {
            i = 0;
            while i < R {
                assert!(
                    origin[i].checked_add(shape[i] - 1).is_some(),
                    "tile coordinate overflow"
                );
                i += 1;
            }
        }
        Self { shape, origin }
    }
}
impl<const R: usize> Mapping for Tile<R> {
    type Input = [usize; R];
    type Output = [usize; R];
    #[inline(always)]
    fn map(&self, c: Self::Input) -> Self::Output {
        core::array::from_fn(
            #[inline(always)]
            |i| {
                assert!(c[i] < self.shape[i], "coordinate outside tile");
                self.origin[i] + c[i]
            },
        )
    }
    #[inline(always)]
    unsafe fn map_unchecked(&self, c: Self::Input) -> Self::Output {
        core::array::from_fn(
            #[inline(always)]
            |i| self.origin[i] + c[i],
        )
    }
}

/// Add an allocation/partition base AFTER swizzling local offsets.
#[derive(Clone, Copy, Debug)]
pub struct ByteOffset(pub usize);
impl Mapping for ByteOffset {
    type Input = usize;
    type Output = usize;
    #[inline(always)]
    fn map(&self, x: usize) -> usize {
        self.0.checked_add(x).expect("byte offset overflow")
    }
    #[inline(always)]
    unsafe fn map_unchecked(&self, x: usize) -> usize {
        self.0 + x
    }
}

/// XOR source bits BASE+SHIFT..+BITS into disjoint target bits BASE..+BITS.
/// Involution over offsets; the low BASE bits are unchanged. The caller must
/// separately prove it preserves the intended storage extent and access pattern.
/// ```compile_fail
/// use clumsy_compute::layout::{Mapping, XorSwizzle};
/// let _ = XorSwizzle::<4, 4, 2>.map(0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct XorSwizzle<const BITS: u32, const BASE: u32, const SHIFT: u32>;
impl<const BITS: u32, const BASE: u32, const SHIFT: u32> Mapping for XorSwizzle<BITS, BASE, SHIFT> {
    type Input = usize;
    type Output = usize;
    #[inline(always)]
    fn map(&self, x: usize) -> usize {
        const { validate_swizzle(BITS, BASE, SHIFT) }
        x ^ ((x >> SHIFT) & (((1usize << BITS) - 1) << BASE))
    }
}

const fn validate_swizzle(bits: u32, base: u32, shift: u32) {
    assert!(
        bits < usize::BITS
            && base < usize::BITS
            && shift < usize::BITS
            && shift >= bits
            && (base as u64 + shift as u64 + bits as u64) <= usize::BITS as u64,
        "invalid XOR bit fields"
    );
}

#[cfg(test)]
mod tests {
    use super::{
        Layout,
        Mapping,
    };

    #[test]
    fn proven_affine_layouts_retain_checked_mapping_and_empty_domains() {
        for (shape, strides) in [([3, 5], [32, 4]), ([2, 7], [0, 2]), ([1, 1], [usize::MAX, usize::MAX])] {
            let checked = Layout::strided_bytes(shape, strides);
            // Every nonzero term and its sum fit; unit extents contribute zero.
            let proven = unsafe { Layout::strided_bytes_unchecked(shape, strides) };
            assert_eq!(proven, checked);
            for row in 0..shape[0] {
                for column in 0..shape[1] {
                    assert_eq!(proven.map([row, column]), row * strides[0] + column * strides[1]);
                }
            }
        }
        for shape in [[0, usize::MAX], [usize::MAX, 0]] {
            // Empty domains never form an offset, regardless of unused strides.
            let empty = unsafe { Layout::strided_bytes_unchecked(shape, [usize::MAX; 2]) };
            assert_eq!(empty.max_offset(), None);
            assert_eq!(empty.span_bytes(4), 0);
        }
        // Rank zero is a scalar, with an empty sum of offsets.
        let scalar = unsafe { Layout::strided_bytes_unchecked([], []) };
        assert_eq!(scalar.map([]), 0);
        assert_eq!(scalar.span_bytes(4), 4);
    }

    #[test]
    #[should_panic(expected = "layout offset overflow")]
    fn checked_affine_layout_still_rejects_overflow() {
        let _ = Layout::strided_bytes([2, 2], [usize::MAX, 1]);
    }
}
