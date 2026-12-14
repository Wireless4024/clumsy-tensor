//! Nonowning element-stride layouts and borrowed compact axes.
//! Arithmetic uses usize; metadata may use u32, u64, or usize storage.

mod dense4;
mod offset;
mod prepared;
pub use dense4::{
    Dense4,
    Strides4,
};
pub use prepared::PreparedLayout;
pub mod packet;
pub mod window;
pub use offset::{
    offsets,
    offsets_unchecked,
    prepare_divisor,
    prepared_offsets,
};
mod mapping;
pub use mapping::{
    INLINE_AXIS_CAP,
    MappingAxes,
};
mod memory;
pub use memory::MemoryAxes;

pub(crate) mod sealed {
    pub trait Layout {}
    pub trait Axes {}
}

/// Borrowed or fixed axis values. Runtime-rank views do not expand these values
/// into per-work-item arrays. The sealed implementations support native usize and
/// U32/U64 metadata; all arithmetic widens before indexing.
#[allow(private_bounds)]
pub trait Axes: sealed::Axes + Copy {
    fn len(&self) -> usize;
    /// Whether the axis list has rank zero, not whether any extent is zero.
    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn valid(&self) -> bool {
        true
    }
    fn get(&self, axis: usize) -> usize;
    /// # Safety
    /// The axis must be below len(), and the metadata representation valid.
    unsafe fn get_unchecked(&self, axis: usize) -> usize;
    /// Visits active axes from innermost to outermost. Bounded arrays expose a
    /// constant loop bound; borrowed slices retain a runtime rank.
    #[inline(always)]
    fn reverse(&self, f: impl FnMut(usize, usize)) {
        assert!(self.valid(), "axis rank exceeds backing array");
        unsafe {
            self.reverse_unchecked(f);
        }
    }
    /// # Safety
    /// The representation must be valid. This skips the bounded-rank check.
    unsafe fn reverse_unchecked(&self, f: impl FnMut(usize, usize));
}
impl<const N: usize> sealed::Axes for [usize; N] {}
impl<const N: usize> Axes for [usize; N] {
    #[inline(always)]
    fn len(&self) -> usize {
        N
    }
    #[inline(always)]
    fn get(&self, axis: usize) -> usize {
        self[axis]
    }
    #[inline(always)]
    unsafe fn get_unchecked(&self, axis: usize) -> usize {
        *self.as_slice().get_unchecked(axis)
    }
    #[inline(always)]
    unsafe fn reverse_unchecked(&self, mut f: impl FnMut(usize, usize)) {
        #[rustc_unroll(never)]
        for axis in (0..N).rev() {
            f(axis, self[axis]);
        }
    }
}
impl<const N: usize> sealed::Axes for &[usize; N] {}
impl<const N: usize> Axes for &[usize; N] {
    fn len(&self) -> usize {
        N
    }
    fn get(&self, axis: usize) -> usize {
        self[axis]
    }
    unsafe fn get_unchecked(&self, axis: usize) -> usize {
        *self.as_slice().get_unchecked(axis)
    }
    unsafe fn reverse_unchecked(&self, f: impl FnMut(usize, usize)) {
        self.as_slice().reverse_unchecked(f)
    }
}
macro_rules! borrowed_axes {
    ($ty:ty) => {
        impl sealed::Axes for &[$ty] {}
        impl Axes for &[$ty] {
            #[inline(always)]
            fn len(&self) -> usize {
                <[$ty]>::len(self)
            }
            #[inline(always)]
            fn valid(&self) -> bool {
                size_of::<$ty>() <= size_of::<usize>()
                    || self.iter().all(
                        #[inline(always)]
                        |&v| v as u64 <= usize::MAX as u64,
                    )
            }
            #[inline(always)]
            fn get(&self, axis: usize) -> usize {
                usize::try_from(self[axis]).expect("axis exceeds pointer width")
            }
            #[inline(always)]
            unsafe fn get_unchecked(&self, axis: usize) -> usize {
                *<[$ty]>::get_unchecked(self, axis) as usize
            }
            #[inline(always)]
            unsafe fn reverse_unchecked(&self, mut f: impl FnMut(usize, usize)) {
                for axis in (0..<[$ty]>::len(self)).rev() {
                    f(axis, self[axis] as usize);
                }
            }
        }
        impl<const N: usize> sealed::Axes for (usize, &[$ty; N]) {}
        impl<const N: usize> Axes for (usize, &[$ty; N]) {
            #[inline(always)]
            fn len(&self) -> usize {
                self.0
            }
            #[inline(always)]
            fn valid(&self) -> bool {
                self.0 <= N
                    && (size_of::<$ty>() <= size_of::<usize>()
                        || self.1[..self.0].iter().all(
                            #[inline(always)]
                            |&v| v as u64 <= usize::MAX as u64,
                        ))
            }
            #[inline(always)]
            fn get(&self, axis: usize) -> usize {
                assert!(axis < self.0);
                usize::try_from(self.1[axis]).expect("axis exceeds pointer width")
            }
            #[inline(always)]
            unsafe fn get_unchecked(&self, axis: usize) -> usize {
                *self.1.as_slice().get_unchecked(axis) as usize
            }
            #[inline(always)]
            unsafe fn reverse_unchecked(&self, mut f: impl FnMut(usize, usize)) {
                #[rustc_unroll(full)]
                for axis in (0..N).rev() {
                    if axis < self.0 {
                        f(axis, self.1[axis] as usize);
                    }
                }
            }
        }
    };
}
borrowed_axes!(u32);
borrowed_axes!(u64);
borrowed_axes!(usize);

/// Layouts supported by the pointer header. Strides are in stored `T` elements,
/// not bytes or logical lanes of a packed type. RANK=0 denotes borrowed runtime
/// rank; fixed layouts retain compile-time rank and chained indexing.
#[allow(private_bounds)]
pub trait Layout: sealed::Layout + Copy {
    const RANK: usize;
    type Dimensions<const R: usize>: Axes;
    fn dimensions<const R: usize>(&self) -> Self::Dimensions<R>;
    #[inline(always)]
    fn rank(&self) -> usize {
        Self::RANK
    }
    fn metadata_valid(&self) -> bool {
        true
    }
    fn dim(&self, axis: usize) -> usize;
    fn stride(&self, axis: usize) -> usize;
    /// # Safety
    /// axis must be below rank(); metadata must satisfy the layout contract.
    #[inline(always)]
    unsafe fn stride_unchecked(&self, axis: usize) -> usize {
        self.stride(axis)
    }

    /// Visit active dimensions from innermost to outermost, preserving any
    /// compile-time bound of inline axes instead of erasing it to a runtime loop.
    /// # Safety
    /// The layout metadata must be valid. Each active axis is visited once.
    #[inline(always)]
    unsafe fn reverse_dimensions_unchecked(&self, mut f: impl FnMut(usize, usize)) {
        #[rustc_unroll(never)]
        for axis in (0..self.rank()).rev() {
            f(axis, self.dim(axis));
        }
    }

    /// Visit the coordinates of a row-major index from innermost to outermost.
    /// Layouts with prepared division can retain their logical integer width
    /// across the whole decoder; consumers receive full-width coordinates.
    /// # Safety
    /// Metadata and count must agree, every dimension must be nonzero, and
    /// index must be below numel(). Each active axis is visited exactly once.
    #[inline(always)]
    unsafe fn coordinates_unchecked(&self, mut index: usize, mut coordinate: impl FnMut(usize, usize)) {
        self.reverse_dimensions_unchecked(
            #[inline(always)]
            |axis, dim| {
                let value = if axis == 0 {
                    index
                } else {
                    let dim = core::num::NonZeroUsize::new_unchecked(dim).get();
                    let remainder = index % dim;
                    index /= dim;
                    remainder
                };
                coordinate(axis, value);
            },
        );
    }

    /// Product of dimensions. It must fit usize unless a dimension is zero;
    /// Debug assertions diagnose arithmetic overflow.
    #[inline(always)]
    fn numel(&self) -> usize {
        numel(self, 0)
    }

    /// Row-major contiguity of the whole layout, ignoring singleton strides.
    /// Empty layouts are contiguous; this says nothing about pointer alignment.
    #[inline(always)]
    fn is_contiguous(&self) -> bool {
        contiguous(self, 0)
    }

    #[inline(always)]
    fn is_same_shape(&self, rhs: &impl Layout) -> bool {
        let lhs = self;
        if !lhs.metadata_valid() || !rhs.metadata_valid() || lhs.rank() != rhs.rank() {
            return false;
        }
        let mut dim_match = true;
        for axis in 0..lhs.rank() {
            dim_match &= lhs.dim(axis) == rhs.dim(axis);
        }
        dim_match && lhs.numel() == rhs.numel()
    }
}

/// One contiguous dimension. The length is functional range/indexing metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Contiguous {
    len: usize,
}
impl Contiguous {
    #[inline(always)]
    pub const fn new(len: usize) -> Self {
        Self { len }
    }
}
impl sealed::Layout for Contiguous {}
impl Layout for Contiguous {
    const RANK: usize = 1;
    type Dimensions<const R: usize> = [usize; R];
    #[inline(always)]
    fn dimensions<const R: usize>(&self) -> [usize; R] {
        core::array::from_fn(
            #[inline(always)]
            |_| self.len,
        )
    }
    #[inline(always)]
    fn dim(&self, axis: usize) -> usize {
        [self.len][axis]
    }
    #[inline(always)]
    fn stride(&self, axis: usize) -> usize {
        [1][axis]
    }
}

/// Fixed-rank, nonnegative element strides; zero strides permit input broadcast.
/// Layout construction describes numbers only and does not validate storage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Strided<const RANK: usize> {
    dims: [usize; RANK],
    strides: [usize; RANK],
}
impl<const RANK: usize> Strided<RANK> {
    #[inline(always)]
    pub const fn new(dims: [usize; RANK], strides: [usize; RANK]) -> Self {
        Self { dims, strides }
    }
    #[inline(always)]
    pub const fn dims(&self) -> &[usize; RANK] {
        &self.dims
    }
    #[inline(always)]
    pub const fn strides(&self) -> &[usize; RANK] {
        &self.strides
    }
}
impl<const N: usize> sealed::Layout for Strided<N> {}
impl<const N: usize> Layout for Strided<N> {
    const RANK: usize = N;
    type Dimensions<const R: usize> = [usize; R];
    #[inline(always)]
    fn dimensions<const R: usize>(&self) -> [usize; R] {
        core::array::from_fn(
            #[inline(always)]
            |axis| self.dims[N - R + axis],
        )
    }
    #[inline(always)]
    fn dim(&self, axis: usize) -> usize {
        self.dims[axis]
    }
    #[inline(always)]
    fn stride(&self, axis: usize) -> usize {
        self.strides[axis]
    }
}

// A layout directly borrows argument axes. Count is already known by dispatch;
// checked mapping diagnoses product/count agreement. No descriptor conversion,
// data allocation, or ownership transfer occurs. Both axis lists must be valid,
// equal-rank and wide enough for all performed accesses on the target.
impl<D: Axes, S: Axes> sealed::Layout for (usize, D, S) {}
impl<D: Axes, S: Axes> Layout for (usize, D, S) {
    const RANK: usize = 0;
    type Dimensions<const R: usize> = D;
    #[inline(always)]
    fn dimensions<const R: usize>(&self) -> D {
        const {
            assert!(R == 0, "runtime layouts use a runtime-rank view");
        }
        self.1
    }
    #[inline(always)]
    fn rank(&self) -> usize {
        self.1.len()
    }
    #[inline(always)]
    fn metadata_valid(&self) -> bool {
        self.1.valid() && self.2.valid() && self.1.len() == self.2.len()
    }
    #[inline(always)]
    fn dim(&self, axis: usize) -> usize {
        self.1.get(axis)
    }
    #[inline(always)]
    fn stride(&self, axis: usize) -> usize {
        self.2.get(axis)
    }
    #[inline(always)]
    unsafe fn stride_unchecked(&self, axis: usize) -> usize {
        self.2.get_unchecked(axis)
    }
    #[inline(always)]
    unsafe fn reverse_dimensions_unchecked(&self, f: impl FnMut(usize, usize)) {
        self.1.reverse_unchecked(f);
    }
    #[inline(always)]
    fn numel(&self) -> usize {
        self.0
    }
}

#[doc(hidden)]
#[inline(always)]
pub fn add(a: usize, b: usize) -> usize {
    crate::device_assert!(a.checked_add(b).is_some(), "RawTensor::offset");
    a.wrapping_add(b)
}
#[doc(hidden)]
#[inline(always)]
pub fn mul(a: usize, b: usize) -> usize {
    crate::device_assert!(a.checked_mul(b).is_some(), "RawTensor::offset");
    a.wrapping_mul(b)
}
#[doc(hidden)]
#[inline(always)]
pub fn empty<L: Layout>(layout: &L, first: usize) -> bool {
    let mut is_empty = false;
    #[rustc_unroll(never)]
    for axis in first..layout.rank() {
        is_empty |= layout.dim(axis) == 0;
    }
    is_empty
}
#[doc(hidden)]
#[inline(always)]
pub fn numel<L: Layout>(layout: &L, first: usize) -> usize {
    if empty(layout, first) {
        return 0;
    }
    let mut count = 1;
    #[rustc_unroll(never)]
    for axis in first..layout.rank() {
        count = mul(count, layout.dim(axis));
    }
    count
}
#[doc(hidden)]
#[inline(always)]
pub fn contiguous<L: Layout>(layout: &L, first: usize) -> bool {
    if empty(layout, first) {
        return true;
    }
    let mut stride = 1;
    #[rustc_unroll(never)]
    for axis in (first..layout.rank()).rev() {
        if layout.dim(axis) > 1 && layout.stride(axis) != stride {
            return false;
        }
        stride = mul(stride, layout.dim(axis));
    }
    true
}
