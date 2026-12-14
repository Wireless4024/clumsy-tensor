//! Exact-size global-allocator ownership. Layout is the only stored extent.
//! <https://doc.rust-lang.org/std/alloc/fn.dealloc.html>
use crate::{
    LayoutError,
    Result,
    TensorElement,
    TensorError,
};
use std::{
    alloc::{
        Layout,
        alloc,
        dealloc,
    },
    ptr::NonNull,
};

/// Exact-size, dtype-independent CPU allocation. New storage is uninitialized;
/// raw writes and unsafe typed reads are available for external kernel authors.
/// Ownership fields cannot be replaced; Drop always uses the original layout.
pub struct CpuAllocation {
    pub(crate) pointer: NonNull<u8>,
    pub(crate) layout: Layout,
}
impl CpuAllocation {
    /// Allocate exactly bytes with the requested power-of-two alignment.
    /// No initialization or element destructors are implied, including for zero bytes.
    pub fn new(bytes: usize, alignment: usize) -> Result<Self> {
        let layout = Layout::from_size_align(bytes, alignment)
            .map_err(|_| TensorError::AllocationLayout { bytes, alignment })?;
        let pointer = if bytes == 0 {
            layout.dangling_ptr()
        } else {
            // SAFETY: `layout` was validated by `Layout::from_size_align` and has nonzero size here; null is rejected.
            NonNull::new(unsafe { alloc(layout) }).ok_or(TensorError::Layout(LayoutError::AllocationFailed))?
        };
        Ok(Self { pointer, layout })
    }
    pub fn from_boxed_slice<T: TensorElement>(values: Box<[T]>) -> Self {
        let layout = Layout::for_value(values.as_ref());
        // Box is nonnull even when empty. Its exact original layout must be
        // retained: an accidentally over-aligned address is not a new contract.
        // SAFETY: `Box::into_raw` never returns null, including for empty slices and zero-sized T.
        let pointer = unsafe { NonNull::new_unchecked(Box::into_raw(values).cast::<T>().cast::<u8>()) };
        Self { pointer, layout }
    }
    pub fn copy(bytes: &[u8], alignment: usize) -> Result<Self> {
        let allocation = Self::new(bytes.len(), alignment)?;
        if !bytes.is_empty() {
            // SAFETY: `allocation` is a fresh, distinct block of exactly `bytes.len()` bytes; u8 has alignment 1.
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), allocation.pointer.as_ptr(), bytes.len());
            }
        }
        Ok(allocation)
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn num_bytes(&self) -> usize {
        self.layout.size()
    }
    pub fn as_ptr(&self) -> *const u8 {
        self.pointer.as_ptr()
    }
    /// Raw access only. Do not write through it while references to the data live.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.pointer.as_ptr()
    }
    /// # Safety
    /// T must be nonzero-sized; the byte extent must be a multiple of its size
    /// and the pointer aligned for T. Every element must be fully initialized and
    /// valid as T, with no conflicting writes for the returned reference's lifetime.
    pub unsafe fn slice<T>(&self) -> &[T] {
        core::slice::from_raw_parts(self.pointer.as_ptr().cast(), self.layout.size() / size_of::<T>())
    }
}
impl Drop for CpuAllocation {
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            // SAFETY: an owned nonzero-size allocation came from `alloc(layout)` or a Box with `Layout::for_value`, so
            // `layout` is its original layout. Region descriptors stay in `ManuallyDrop` and never drop here.
            unsafe {
                dealloc(self.pointer.as_ptr(), self.layout);
            }
        }
    }
}
impl core::fmt::Debug for CpuAllocation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CpuAllocation")
            .field("pointer", &self.pointer)
            .field("layout", &self.layout)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_extent_and_alignment_have_no_length_or_capacity_word() {
        assert_eq!(
            size_of::<CpuAllocation>(),
            size_of::<NonNull<u8>>() + size_of::<Layout>()
        );
        for alignment in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
            for bytes in [0, 1, 3, 12, 17, 68, 513] {
                let value = CpuAllocation::new(bytes, alignment).unwrap();
                assert_eq!(value.layout.size(), bytes);
                assert_eq!(value.pointer.as_ptr().addr() % alignment, 0);
            }
        }
    }
}
