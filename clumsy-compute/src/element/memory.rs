//! Borrowed U64 axes through Memory IO, including pointerless descriptors.
use super::{
    Axes,
    sealed,
};
use crate::memory::Memory;

pub struct MemoryAxes<'a, M> {
    source: &'a M,
    rank: usize,
}
impl<M> Copy for MemoryAxes<'_, M> {}
impl<M> Clone for MemoryAxes<'_, M> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<'a, M: Memory<u64>> MemoryAxes<'a, M> {
    /// # Safety
    /// Source contains rank initialized, readable U64 values satisfying Memory's
    /// alignment contract. Values fit usize and remain unchanged while borrowed.
    #[inline(always)]
    pub unsafe fn new(source: &'a M, rank: usize) -> Self {
        Self { source, rank }
    }
}
impl<M> sealed::Axes for MemoryAxes<'_, M> {}
impl<M: Memory<u64>> Axes for MemoryAxes<'_, M> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.rank
    }
    #[inline(always)]
    fn get(&self, axis: usize) -> usize {
        assert!(axis < self.rank);
        unsafe { self.get_unchecked(axis) }
    }
    #[inline(always)]
    unsafe fn get_unchecked(&self, axis: usize) -> usize {
        self.source.get(axis) as usize
    }
    #[inline(always)]
    unsafe fn reverse_unchecked(&self, mut f: impl FnMut(usize, usize)) {
        for axis in (0..self.rank).rev() {
            f(axis, self.get_unchecked(axis));
        }
    }
}
