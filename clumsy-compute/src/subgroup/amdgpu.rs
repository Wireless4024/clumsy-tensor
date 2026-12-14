//! LLVM 23 native wave operations. No LDS or cooperating second wave is used.
//! See the pinned IntrinsicsAMDGPU-23.td ballot/readlane/wave.shuffle contracts.
use super::ShuffleValue;
use clumsy_gpu_intrinsics::amdgpu as llvm;

/// Fixed XOR within each 32-lane half. The bitmask control preserves all five
/// lane bits; bit 15 remains clear (bitmask, not quad mode).
#[inline(always)]
unsafe fn xor_half<const CONTROL: u32, T: ShuffleValue>(value: T) -> T {
    let bits = value.shuffle_bits();
    let low = unsafe { llvm::ds_swizzle::<CONTROL>(bits as u32) } as u64;
    let high = if size_of::<T>() > 4 {
        (unsafe { llvm::ds_swizzle::<CONTROL>((bits >> 32) as u32) } as u64) << 32
    } else {
        0
    };
    T::from_shuffle_bits(low | high)
}

/// Preserve the ascending XOR tree in lane zero of a complete native wave.
/// All lanes must participate; only lane zero may consume the returned value.
#[inline(always)]
pub(super) unsafe fn fold_first<const LANES: usize, T: ShuffleValue>(mut value: T, combine: impl Fn(T, T) -> T) -> T {
    macro_rules! step {
        ($distance:expr) => {
            value = combine(value, unsafe { xor_half::<{ 31 | ($distance << 10) }, T>(value) });
        };
    }
    step!(1);
    step!(2);
    step!(4);
    step!(8);
    step!(16);
    if LANES == 64 {
        // XOR32's peer for lane zero is lane 32. A uniform broadcast avoids
        // the general wave64 shuffle's active-peer scan without changing this tree.
        let bits = value.shuffle_bits();
        let low = unsafe { llvm::readlane_i32(bits as u32, 32) } as u64;
        let high = if size_of::<T>() > 4 {
            (unsafe { llvm::readlane_i32((bits >> 32) as u32, 32) } as u64) << 32
        } else {
            0
        };
        value = combine(value, T::from_shuffle_bits(low | high));
    }
    value
}

/// All active callers visit the same source lanes in the same order. readlane's
/// source MUST be uniform, even when callers belong to different masked groups.
/// Apply membership inside f; do not narrow this loop to a per-caller mask.
#[inline(always)]
pub(super) unsafe fn for_each_active<T: ShuffleValue>(value: T, mut f: impl FnMut(u32, T)) {
    let bits = value.shuffle_bits();
    let mut remaining = unsafe { llvm::ballot_i64(1) };
    while remaining != 0 {
        let peer = remaining.trailing_zeros();
        let low = unsafe { llvm::readlane_i32(bits as u32, peer) } as u64;
        let high = if size_of::<T>() > 4 {
            (unsafe { llvm::readlane_i32((bits >> 32) as u32, peer) } as u64) << 32
        } else {
            0
        };
        f(peer, T::from_shuffle_bits(low | high));
        remaining &= remaining - 1;
    }
}

#[inline(always)]
pub(super) unsafe fn shuffle<const LANES: usize, T: ShuffleValue>(value: T, source: u32) -> T {
    if LANES == 32 {
        let bits = value.shuffle_bits();
        let low = unsafe { llvm::wave_shuffle_i32(bits as u32, source) } as u64;
        let high = if size_of::<T>() > 4 {
            (unsafe { llvm::wave_shuffle_i32((bits >> 32) as u32, source) } as u64) << 32
        } else {
            0
        };
        T::from_shuffle_bits(low | high)
    } else {
        // LLVM 23's general wave64 shuffle crashes for gfx1036. A uniform
        // broadcast sequence implements the same active-source contract on
        // one native wave64. It is a correctness path, not a throughput claim.
        let mut result = value;
        unsafe {
            for_each_active(
                value,
                #[inline(always)]
                |peer, v| {
                    if peer == source {
                        result = v;
                    }
                },
            );
        }
        result
    }
}

#[inline(always)]
pub(super) unsafe fn ballot(mask: u64, predicate: bool) -> u64 {
    (unsafe { llvm::ballot_i64(u32::from(predicate)) }) & mask
}

#[inline(always)]
pub(super) unsafe fn sync() {
    // LLVM's execution-barrier memory model requires release/acquire ordering.
    // Rust fences conservatively cover system scope and all address spaces.
    // wave_barrier alone has IntrNoMem and does not publish peer stores.
    // https://releases.llvm.org/23.1.0/docs/AMDGPUUsage.html#memory-model
    core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
    unsafe {
        llvm::wave_barrier();
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
}
