//! Global and LDS accesses. The AMD pass lowers Global's pointer annotation to
//! address space 1; static and launch-sized LDS retain address space 3 by inlining.
//! LLVM owns instruction selection, waits and the atomic memory model.
use super::{
    AtomicOp,
    AtomicValue,
    MemoryValue,
    Scope,
    atomic,
};
use core::sync::atomic::Ordering;
pub(super) type SharedAddress = *mut u8;

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.ptr.annotation.p0.p0"]
    fn annotate(pointer: *mut u8, annotation: *const u8, file: *const u8, line: i32, arguments: *const u8) -> *mut u8;
}
/// Carry Global's address-space promise through the Rust pointer ABI.
/// Without the AMD pass LLVM treats the annotation as an identity, retaining
/// ordinary flat IO without another implementation or a runtime branch.
#[inline(always)]
pub(super) fn global_pointer<T>(pointer: *mut T) -> *mut T {
    unsafe {
        annotate(
            pointer.cast(),
            c"clumsy.global".as_ptr().cast(),
            c"".as_ptr().cast(),
            0,
            core::ptr::null(),
        )
        .cast()
    }
}

#[inline(always)]
pub(super) fn shared_offset(address: SharedAddress, bytes: u32) -> SharedAddress {
    address.wrapping_add(bytes as usize)
}
#[inline(always)]
pub(super) unsafe fn shared_pointer(address: SharedAddress) -> *mut u8 {
    address
}
#[inline(always)]
pub(super) unsafe fn shared_load<V: MemoryValue>(address: SharedAddress) -> V {
    super::width::<V>();
    shared_pointer(address).cast::<V>().read()
}
#[inline(always)]
pub(super) unsafe fn shared_store<V: MemoryValue>(address: SharedAddress, value: V) {
    super::width::<V>();
    shared_pointer(address).cast::<V>().write(value);
}
#[inline(always)]
pub(super) unsafe fn atomic_load<V: AtomicValue>(address: SharedAddress, order: Ordering, scope: Scope) -> V {
    atomic::load(shared_pointer(address), atomic::SHARED, order, scope)
}
#[inline(always)]
pub(super) unsafe fn atomic_store<V: AtomicValue>(address: SharedAddress, value: V, order: Ordering, scope: Scope) {
    atomic::store(shared_pointer(address), atomic::SHARED, value, order, scope);
}
#[inline(always)]
pub(super) unsafe fn atomic_rmw<V: AtomicValue>(
    address: SharedAddress,
    op: AtomicOp,
    value: V,
    order: Ordering,
    scope: Scope,
) -> V {
    atomic::rmw(shared_pointer(address), atomic::SHARED, op, value, order, scope)
}
#[inline(always)]
pub(super) unsafe fn atomic_compare_exchange<V: AtomicValue>(
    address: SharedAddress,
    expected: V,
    desired: V,
    order: Ordering,
    scope: Scope,
) -> V {
    atomic::compare_exchange(shared_pointer(address), atomic::SHARED, expected, desired, order, scope)
}

// Blocking exact-prefix copy: an ignored source is never inspected or offset.
// Completion hooks are no-ops; peer publication still requires a block barrier.
#[inline(always)]
pub(super) unsafe fn copy(dst: SharedAddress, source: *const u8, bytes: usize, valid_bytes: usize) {
    let destination = shared_pointer(dst);
    if valid_bytes != 0 {
        core::ptr::copy_nonoverlapping(source, destination, valid_bytes);
    }
    if valid_bytes < bytes {
        core::ptr::write_bytes(destination.add(valid_bytes), 0, bytes - valid_bytes);
    }
}
