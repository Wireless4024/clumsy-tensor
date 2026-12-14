//! Caller-owned stack storage for tests of nonowning Memory handles.
#![allow(dead_code)]
use clumsy_compute::memory::{
    Global,
    ReadWrite,
};
use core::mem::MaybeUninit;

#[repr(C, align(64))]
pub struct Buffer<T, const N: usize>(MaybeUninit<[T; N]>);
impl<T, const N: usize> Buffer<T, N> {
    pub const fn new() -> Self {
        Self(MaybeUninit::uninit())
    }
    pub fn memory(&mut self) -> Global<T, ReadWrite> {
        Global::new_mut(self.0.as_mut_ptr().cast::<T>())
    }
}
