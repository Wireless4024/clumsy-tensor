//! Chained indexing over a borrowed RawTensor.
//! The trailing zero-sized slice carries an element offset in pointer metadata.
//! Every child borrows the same live RawTensor header; it allocates/copies no
//! header or layout. Only the final index accesses numerical storage.
use super::RawTensor;
use crate::{
    Contiguous,
    Layout,
    Strided,
    memory::{
        Memory,
        Writable,
    },
};
use core::{
    ops::{
        Index,
        IndexMut,
    },
    ptr,
};

/// Rank-reduced view borrowing one RawTensor header. Chained indexing supports
/// fixed ranks one through four; full coordinate arrays support any fixed rank.
/// Constructed only through unsafe indexed()/indexed_mut(). These are raw,
/// caller-qualified accesses, not a safe indexing container: all performed
/// indices, references, lifetimes and aliasing must satisfy those contracts.
#[repr(C)]
pub struct BorrowedRawTensor<T, L: Layout, M: Memory<T>, const RANK: usize> {
    header: RawTensor<T, L, M>,
    offset: [()],
}
impl<T, L: Layout, M: Memory<T>, const RANK: usize> BorrowedRawTensor<T, L, M, RANK> {
    #[inline(always)]
    fn borrow(header: &RawTensor<T, L, M>, offset: usize) -> &Self {
        // repr(C) keeps the complete header as the prefix. The [()] tail adds
        // no bytes, even though its metadata carries a nonzero element offset.
        unsafe { &*ptr::from_raw_parts::<Self>(ptr::from_ref(header).cast::<()>(), offset) }
    }
    #[inline(always)]
    fn borrow_mut(header: &mut RawTensor<T, L, M>, offset: usize) -> &mut Self {
        unsafe { &mut *ptr::from_raw_parts_mut::<Self>(ptr::from_mut(header).cast::<()>(), offset) }
    }
    #[inline(always)]
    fn first_axis(&self) -> usize {
        if RANK == 0 { 0 } else { self.header.layout.rank() - RANK }
    }
    #[inline(always)]
    pub fn rank(&self) -> usize {
        if RANK == 0 { self.header.layout.rank() } else { RANK }
    }
    #[inline(always)]
    pub fn dim(&self, axis: usize) -> usize {
        self.header.layout.dim(self.first_axis() + axis)
    }
    #[inline(always)]
    pub fn stride(&self, axis: usize) -> usize {
        self.header.layout.stride(self.first_axis() + axis)
    }
    #[inline(always)]
    pub fn as_ptr(&self) -> *const T {
        self.header.memory.as_ptr().wrapping_add(ptr::metadata(self))
    }
    #[inline(always)]
    pub fn as_mut_ptr(&self) -> *mut T
    where
        M::Access: Writable,
    {
        self.header.memory.as_mut_ptr().wrapping_add(ptr::metadata(self))
    }
    #[inline(always)]
    // Keep the reference's bounded range. Replacing it with iter().skip(4)
    // inhibited offset folding in the independently checked NVPTX controls.
    #[allow(clippy::needless_range_loop)]
    fn coordinate_offset<const N: usize>(&self, indices: [usize; N]) -> usize {
        let mut offset = ptr::metadata(self);
        // The reference spells out four axes to keep them constant in NVPTX.
        macro_rules! axis {
            ($i:literal) => {
                if N > $i {
                    let index = indices[$i];
                    crate::device_assert!(index < self.dim($i), "RawTensor::index");
                    offset = crate::element::add(offset, crate::element::mul(index, self.stride($i)));
                }
            };
        }
        axis!(0);
        axis!(1);
        axis!(2);
        axis!(3);
        for axis in 4..N {
            let index = indices[axis];
            crate::device_assert!(index < self.dim(axis), "RawTensor::index");
            offset = crate::element::add(offset, crate::element::mul(index, self.stride(axis)));
        }
        offset
    }
    #[inline(always)]
    unsafe fn element_ptr(&self, offset: usize) -> *mut T {
        crate::device_assume!(
            offset
                .checked_mul(size_of::<T>())
                .is_some_and(|n| n <= isize::MAX as usize),
            "RawTensor::offset"
        );
        self.header.memory.as_ptr().cast_mut().add(offset)
    }
}

macro_rules! views {
    ($layout:ty, $rank:expr $(, $n:ident)?) => {
        impl<T, M: Memory<T> $(, const $n: usize)?> RawTensor<T,$layout,M> {
            /// Borrow a chained-index view without moving memory or layout.
            /// # Safety
            /// Every performed index is in bounds; metadata/arithmetic are valid.
            /// Each produced reference addresses a naturally aligned initialized
            /// T for its whole borrow, on the executing processor, with no
            /// conflicting access. Optional device assertions are diagnostics,
            /// not a safe container. Use `MaybeUninit<T>` for uninitialized slots.
            /// References bypass Memory transfer/scratch diagnostics; mapping
            /// and read/write keep using those hooks. Children cannot outlive self.
            #[inline(always)]
            pub unsafe fn indexed(&self) -> &BorrowedRawTensor<T,$layout,M,{$rank}> {
                BorrowedRawTensor::borrow(self,0)
            }
            /// Mutable counterpart; each produced data reference is exclusive.
            /// # Safety
            /// indexed()'s contract and exclusive access to every borrowed output
            /// apply. Aliased/broadcast outputs do not grant independent writes.
            #[inline(always)]
            pub unsafe fn indexed_mut(&mut self) -> &mut BorrowedRawTensor<T,$layout,M,{$rank}>
            where M::Access: Writable { BorrowedRawTensor::borrow_mut(self,0) }
        }
    };
}
views!(Contiguous, 1);
views!(Strided<N>, N, N);

macro_rules! rank_step {
    ($rank:literal, $next:literal) => {
        impl<T, L: Layout, M: Memory<T>> Index<usize> for BorrowedRawTensor<T, L, M, $rank> {
            type Output = BorrowedRawTensor<T, L, M, $next>;
            #[inline(always)]
            fn index(&self, index: usize) -> &Self::Output {
                BorrowedRawTensor::borrow(&self.header, self.coordinate_offset([index]))
            }
        }
        impl<T, L: Layout, M: Memory<T, Access: Writable>> IndexMut<usize> for BorrowedRawTensor<T, L, M, $rank> {
            #[inline(always)]
            fn index_mut(&mut self, index: usize) -> &mut Self::Output {
                let offset = self.coordinate_offset([index]);
                BorrowedRawTensor::borrow_mut(&mut self.header, offset)
            }
        }
    };
}
rank_step!(4, 3);
rank_step!(3, 2);
rank_step!(2, 1);
impl<T, L: Layout, M: Memory<T>> Index<usize> for BorrowedRawTensor<T, L, M, 1> {
    type Output = T;
    #[inline(always)]
    fn index(&self, index: usize) -> &T {
        unsafe { &*self.element_ptr(self.coordinate_offset([index])) }
    }
}
impl<T, L: Layout, M: Memory<T, Access: Writable>> IndexMut<usize> for BorrowedRawTensor<T, L, M, 1> {
    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut T {
        unsafe { &mut *self.element_ptr(self.coordinate_offset([index])) }
    }
}
impl<T, L: Layout, M: Memory<T>, const N: usize> Index<[usize; N]> for BorrowedRawTensor<T, L, M, N> {
    type Output = T;
    #[inline(always)]
    fn index(&self, indices: [usize; N]) -> &T {
        unsafe { &*self.element_ptr(self.coordinate_offset(indices)) }
    }
}
impl<T, L: Layout, M: Memory<T, Access: Writable>, const N: usize> IndexMut<[usize; N]>
    for BorrowedRawTensor<T, L, M, N>
{
    #[inline(always)]
    fn index_mut(&mut self, indices: [usize; N]) -> &mut T {
        unsafe { &mut *self.element_ptr(self.coordinate_offset(indices)) }
    }
}
