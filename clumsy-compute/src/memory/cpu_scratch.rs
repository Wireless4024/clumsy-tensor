use super::{
    Global,
    ReadWrite,
};
use core::mem::MaybeUninit;

/// Caller-owned, at least 16-byte-aligned CPU scratch for shared kernel code.
#[repr(C, align(16))]
pub struct CpuScratch<T, const N: usize>(MaybeUninit<[T; N]>);

impl<T, const N: usize> CpuScratch<T, N> {
    /// Reserve storage for `N` elements without initializing them.
    pub const fn uninit() -> Self {
        Self(MaybeUninit::uninit())
    }

    /// Return a non-owning view. Keep the owner alive and in place while using it,
    /// and write each element before reading it.
    pub fn view_mut(&mut self) -> Global<T, ReadWrite> {
        Global::new_mut(self.0.as_mut_ptr().cast::<T>())
    }
}
