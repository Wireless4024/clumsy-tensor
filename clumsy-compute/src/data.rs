//! Shared bit-preserving data movement for CPU references and device kernels.
use crate::{
    Layout,
    memory::{
        Memory,
        MemoryValue,
        Writable,
    },
};

/// Fill one contiguous destination with copies of `value`.
///
/// # Safety
/// `output` addresses `len` writable initialized-or-overwritable T slots with
/// no conflicting accesses. GPU addresses satisfy T's transfer alignment.
/// Empty work touches no pointer.
#[inline(always)]
pub unsafe fn fill<T: MemoryValue>(value: T, output: &impl Memory<T, Access: Writable>, len: usize) {
    crate::raw_tensor::mapping::generate(
        output,
        len,
        #[inline(always)]
        |_| value,
    );
}

/// Copy one logical strided source into a contiguous destination.
/// Shares RawTensor::copy_to's traversal and bounded Memory::copy_to transfers;
/// no complete T value is loaded or passed through an identity callback.
///
/// # Safety
/// `layout` is valid and describes exactly the readable source domain. Every
/// selected source offset addresses initialized T and every logical output index
/// addresses one writable T slot. Source and destination are disjoint, except an
/// exact identity copy may be handled by the caller as a no-op. GPU addresses
/// satisfy T's transfer alignment. Empty work touches no pointer.
#[inline(always)]
pub unsafe fn copy<T: MemoryValue>(
    source: &impl Memory<T>,
    output: &impl Memory<T, Access: Writable>,
    layout: &impl Layout,
) {
    crate::raw_tensor::mapping::copy(source, output, layout);
}
