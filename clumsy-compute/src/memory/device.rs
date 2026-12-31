//! Qualified CUDA global/shared IO; raw-pointer accesses retain generic addressing.

use super::{
    AtomicOp,
    AtomicValue,
    MemoryValue,
    Scope,
    atomic,
    transaction_width,
};
use core::sync::atomic::Ordering;
pub(super) type SharedAddress = u32;

// The atomic leaves take a generic pointer; their shared-space cast folds with
// this one back to the 32-bit window address.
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
#[inline(always)]
pub(super) fn shared_offset(address: SharedAddress, bytes: u32) -> SharedAddress {
    // SAFETY: unproven. Nothing in this safe signature keeps a shared cursor
    // inside the 32-bit shared address space.
    unsafe { crate::device_assume!(address.checked_add(bytes).is_some(), "shared::offset") };
    address.wrapping_add(bytes)
}
unsafe extern "C" {
    #[link_name = "clumsy_nvptx_shared_pointer"]
    pub(super) fn shared_pointer(address: u32) -> *mut u8;
    #[link_name = "clumsy_nvptx_shared_address"]
    pub(super) fn shared_address(pointer: *mut u8) -> u32;
    #[link_name = "clumsy_nvptx_prefetch_l2"]
    pub(super) fn prefetch_l2(pointer: *const u8);
    fn clumsy_nvptx_global_load(out: *mut u8, pointer: *const u8, bytes: usize, align: usize);
    fn clumsy_nvptx_global_store(pointer: *mut u8, value: *const u8, bytes: usize, align: usize);
    fn clumsy_nvptx_shared_load(out: *mut u8, address: u32, bytes: usize, align: usize);
    fn clumsy_nvptx_shared_store(address: u32, value: *const u8, bytes: usize, align: usize);
}

#[inline(always)]
fn shared_width<V: MemoryValue>() {
    const {
        assert!(
            matches!(size_of::<V>(), 1 | 2 | 4 | 8 | 16),
            "unsupported shared transfer width"
        )
    }
}

#[inline(always)]
pub(super) unsafe fn shared_load<V: MemoryValue>(address: u32) -> V {
    shared_width::<V>();
    let mut out = core::mem::MaybeUninit::<V>::uninit();
    clumsy_nvptx_shared_load(
        out.as_mut_ptr().cast(),
        address,
        size_of::<V>(),
        super::alignment::<V>(),
    );
    out.assume_init()
}
#[inline(always)]
pub(super) unsafe fn shared_store<V: MemoryValue>(address: u32, value: V) {
    shared_width::<V>();
    clumsy_nvptx_shared_store(
        address,
        core::ptr::from_ref(&value).cast(),
        size_of::<V>(),
        super::alignment::<V>(),
    );
}

/// Ordinary global IO. The promised device alignment can be less than the transfer size.
#[inline(always)]
pub(super) unsafe fn global_load<V: MemoryValue>(pointer: *const u8) -> V {
    super::width::<V>();
    let mut out = core::mem::MaybeUninit::<V>::uninit();
    clumsy_nvptx_global_load(
        out.as_mut_ptr().cast(),
        pointer,
        size_of::<V>(),
        super::alignment::<V>(),
    );
    out.assume_init()
}
#[inline(always)]
pub(super) unsafe fn global_store<V: MemoryValue>(pointer: *mut u8, value: V) {
    super::width::<V>();
    clumsy_nvptx_global_store(
        pointer,
        core::ptr::from_ref(&value).cast(),
        size_of::<V>(),
        super::alignment::<V>(),
    );
}

#[inline(always)]
pub(super) unsafe fn global_spanning_load<V: MemoryValue>(pointer: *const u8) -> V {
    let misalignment = pointer.addr() & 3;
    let base = pointer.wrapping_sub(misalignment);
    spanning::<V>(
        misalignment,
        #[inline(always)]
        |word| global_load::<u32>(base.wrapping_add(word * 4)),
    )
}

/// Unaligned load that reads every aligned word the value spans through the
/// pointer's generic addressing; see `Memory::load_unaligned_spanning`.
#[inline(always)]
pub(super) unsafe fn spanning_load<V: MemoryValue>(pointer: *const u8) -> V {
    let misalignment = pointer.addr() & 3;
    let base = pointer.wrapping_sub(misalignment).cast::<u32>();
    spanning::<V>(
        misalignment,
        #[inline(always)]
        |word| base.add(word).read(),
    )
}
/// Assemble a little-endian V from aligned words, the first starting
/// `misalignment` bytes before the value. Only words overlapping V are read.
#[inline(always)]
pub(super) unsafe fn spanning<V: MemoryValue>(misalignment: usize, word: impl Fn(usize) -> u32) -> V {
    super::width::<V>();
    let size = size_of::<V>();
    let mut value = core::mem::MaybeUninit::<V>::uninit();
    let destination = value.as_mut_ptr().cast::<u8>();
    let shift = (misalignment * 8) as u32;
    let mut current = word(0);
    let mut produced = 0;
    let mut index = 1;
    while produced < size {
        let next = if misalignment + size > index * 4 {
            word(index)
        } else {
            0
        };
        let bits = if shift == 0 {
            current
        } else {
            (current >> shift) | (next << (32 - shift))
        };
        let count = (size - produced).min(4);
        let mut byte = 0;
        while byte < count {
            destination.add(produced + byte).write((bits >> (byte * 8)) as u8);
            byte += 1;
        }
        produced += 4;
        current = next;
        index += 1;
    }
    value.assume_init()
}

cfg_if::cfg_if! {
    if #[cfg(target_feature = "sm_80")] {
        pub(super) use sm80::copy;
        pub(super) const NATIVE_CP_ASYNC: bool = true;
    } else {
        pub(super) use copy_blocking as copy;
        pub(super) const NATIVE_CP_ASYNC: bool = false;
    }
}

#[cfg(target_feature = "sm_80")]
mod sm80 {
    use super::super::L2Prefetch;
    use super::{
        global_load,
        shared_store,
        transaction_width,
    };

    unsafe extern "C" {
        fn clumsy_nvptx_cp_async(dst: u32, src: *const u8, width: u32);
        fn clumsy_nvptx_cp_async_zero(dst: u32, ignored: usize, width: u32);
        #[cfg(clumsy_min_ptx = "74")]
        fn clumsy_nvptx_cp_async_l2(dst: u32, src: *const u8, width: u32, prefetch: u32);
    }

    #[inline(always)]
    unsafe fn copy_range<const WIDTH: u32>(
        dst: u32,
        source: *const u8,
        bytes: usize,
        valid_bytes: usize,
        hint: L2Prefetch,
    ) {
        const { assert!(matches!(WIDTH, 4 | 8 | 16)) }
        for offset in (0..bytes).step_by(WIDTH as usize) {
            let d = dst + offset as u32;
            let valid = valid_bytes.saturating_sub(offset).min(WIDTH as usize);
            if valid == 0 {
                // Reuse the aligned base rather than materializing a null register pair
                // for each padded packet. An empty source need not even be aligned:
                // never offset it or require an allocation for these zero-byte reads.
                let base = source.addr();
                let ignored = if base.is_multiple_of(WIDTH as usize) { base } else { 0 };
                clumsy_nvptx_cp_async_zero(d, ignored, WIDTH);
            } else if valid == WIDTH as usize {
                let src = source.add(offset);
                #[cfg(clumsy_min_ptx = "74")]
                if hint != L2Prefetch::None {
                    // LLVM's cp.async intrinsics have no prefetch-size operand.
                    let prefetch = match hint {
                        L2Prefetch::B64 => 64,
                        L2Prefetch::B128 => 128,
                        L2Prefetch::B256 => 256,
                        L2Prefetch::None => unreachable!(),
                    };
                    clumsy_nvptx_cp_async_l2(d, src, WIDTH, prefetch);
                    continue;
                }
                let _ = hint;
                clumsy_nvptx_cp_async(d, src, WIDTH);
            } else {
                // A partial source can end at the allocation boundary. SM89 memcheck
                // reports a full-width read for cp.async with a partial src-size.
                // Complete only this disjoint transaction synchronously.
                for byte in 0..WIDTH as usize {
                    let value = if byte < valid {
                        global_load::<u8>(source.add(offset + byte))
                    } else {
                        0
                    };
                    shared_store(d + byte as u32, value);
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn copy(dst: u32, source: *const u8, bytes: usize, valid_bytes: usize, hint: L2Prefetch) {
        match transaction_width(bytes) {
            16 => copy_range::<16>(dst, source, bytes, valid_bytes, hint),
            8 => copy_range::<8>(dst, source, bytes, valid_bytes, hint),
            _ => copy_range::<4>(dst, source, bytes, valid_bytes, hint),
        }
    }
}

// Generic-address source, shared destination, for raw pointers or below SM80. Completion is local:
// consumers on other work items still need their explicit publication barrier.
#[inline(always)]
unsafe fn blocking_transaction<const WIDTH: usize>(dst: u32, source: *const u8, valid: usize) {
    if valid == WIDTH {
        match WIDTH {
            16 => shared_store(dst, source.cast::<crate::Simd128<u8>>().read()),
            8 => shared_store(dst, source.cast::<u64>().read()),
            _ => shared_store(dst, source.cast::<u32>().read()),
        }
    } else if valid == 0 {
        match WIDTH {
            16 => shared_store(dst, 0u128),
            8 => shared_store(dst, 0u64),
            _ => shared_store(dst, 0u32),
        }
    } else {
        // Exact partial source extent: never round up the readable allocation.
        for byte in 0..WIDTH {
            let value = if byte < valid { source.add(byte).read() } else { 0 };
            shared_store(dst + byte as u32, value);
        }
    }
}
#[inline(always)]
unsafe fn blocking_range<const WIDTH: usize>(dst: u32, source: *const u8, bytes: usize, valid_bytes: usize) {
    let mut offset = 0;
    while offset < bytes {
        let valid = valid_bytes.saturating_sub(offset).min(WIDTH);
        let src = if valid == 0 {
            core::ptr::null()
        } else {
            source.add(offset)
        };
        blocking_transaction::<WIDTH>(dst + offset as u32, src, valid);
        offset += WIDTH;
    }
}
#[inline(always)]
pub(super) unsafe fn copy_blocking(dst: u32, source: *const u8, bytes: usize, valid_bytes: usize) {
    if bytes == 0 {
        return;
    }
    match transaction_width(bytes) {
        16 => blocking_range::<16>(dst, source, bytes, valid_bytes),
        8 => blocking_range::<8>(dst, source, bytes, valid_bytes),
        _ => blocking_range::<4>(dst, source, bytes, valid_bytes),
    }
}
