//! Synchronous CPU transport between caller-owned memory regions.
use super::{
    Access,
    AsyncCopyTarget,
    Global,
    L2Prefetch,
    Memory,
    Writable,
};

#[inline(always)]
unsafe fn copy_bytes(source: *const u8, destination: *mut u8, bytes: usize, valid_bytes: usize) {
    assert!(
        bytes.is_multiple_of(4) && valid_bytes <= bytes,
        "invalid copy extent/prefix"
    );
    if bytes == 0 {
        return;
    }
    let width = super::transaction_width(bytes);
    assert!(destination.addr().is_multiple_of(width), "misaligned copy destination");
    if valid_bytes != 0 {
        assert!(source.addr().is_multiple_of(width), "misaligned copy source");
        let end = source
            .addr()
            .checked_add(valid_bytes)
            .expect("copy source extent overflow");
        let dst_end = destination
            .addr()
            .checked_add(bytes)
            .expect("copy destination extent overflow");
        assert!(
            end <= destination.addr() || dst_end <= source.addr(),
            "overlapping copy"
        );
        core::ptr::copy_nonoverlapping(source, destination, valid_bytes);
    }
    destination.add(valid_bytes).write_bytes(0, bytes - valid_bytes);
}

impl<T, A: Access> AsyncCopyTarget<Global<T, A>> for *mut T {
    #[inline(always)]
    unsafe fn copy(source: &Global<T, A>, destination: &Self, bytes: usize, valid_bytes: usize, hint: L2Prefetch) {
        if valid_bytes != 0 {
            source.prefetch_l2(hint);
        }
        copy_bytes(
            source.as_ptr().cast::<u8>(),
            (*destination).cast::<u8>(),
            bytes,
            valid_bytes,
        );
    }
}
impl<T, A: Access, B: Writable> AsyncCopyTarget<Global<T, A>> for Global<T, B> {
    #[inline(always)]
    unsafe fn copy(source: &Global<T, A>, destination: &Self, bytes: usize, valid_bytes: usize, hint: L2Prefetch) {
        if valid_bytes != 0 {
            source.prefetch_l2(hint);
        }
        copy_bytes(
            source.as_ptr().cast::<u8>(),
            destination.as_mut_ptr().cast::<u8>(),
            bytes,
            valid_bytes,
        );
    }
}
macro_rules! native_copy {
    ($source:ty) => {
        impl<T> AsyncCopyTarget<$source> for *mut T {
            #[inline(always)]
            unsafe fn copy(source: &$source, destination: &Self, bytes: usize, valid_bytes: usize, _: L2Prefetch) {
                copy_bytes(
                    *source as *const u8,
                    (*destination).cast::<u8>(),
                    bytes,
                    valid_bytes,
                );
            }
        }
        impl<T, A: Writable> AsyncCopyTarget<$source> for Global<T, A> {
            #[inline(always)]
            unsafe fn copy(source: &$source, destination: &Self, bytes: usize, valid_bytes: usize, _: L2Prefetch) {
                copy_bytes(
                    *source as *const u8,
                    destination.as_mut_ptr().cast::<u8>(),
                    bytes,
                    valid_bytes,
                );
            }
        }
    };
}
native_copy!(*const T);
native_copy!(*mut T);
