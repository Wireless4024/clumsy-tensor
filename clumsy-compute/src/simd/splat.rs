//! Representation-only splatting. The packet remains opaque primitive SIMD.
//! <https://doc.rust-lang.org/core/ptr/fn.copy_nonoverlapping.html>
//! <https://doc.rust-lang.org/core/arch/x86_64/fn._mm256_set1_epi8.html>
use core::{
    mem::{
        MaybeUninit,
        size_of,
    },
    ptr,
};

/// # Safety
/// Equal-sized, initialized, padding-free source/destination representations;
/// the copied bits must satisfy the destination's validity and library invariants.
#[inline(always)]
pub(super) const unsafe fn bit_copy<S: Copy, D: Copy>(source: S) -> D {
    assert!(size_of::<S>() == size_of::<D>());
    let mut output = MaybeUninit::<D>::uninit();
    ptr::copy_nonoverlapping(
        ptr::from_ref(&source).cast::<u8>(),
        output.as_mut_ptr().cast::<u8>(),
        size_of::<D>(),
    );
    output.assume_init()
}

cfg_if::cfg_if! {
    if #[cfg(target_arch = "x86_64")] {
        pub(super) use core::arch::x86_64 as arch;
    } else if #[cfg(target_arch = "x86")] {
        pub(super) use core::arch::x86 as arch;
    }
}

// Keeping the repeated value as a 32-bit vector operand prevents LLVM
// from first synthesizing a u64 multiply (two dependent SM89 IMADs).
#[derive(Clone, Copy)]
#[repr(simd)]
pub(super) struct Words128([u32; 4]);
#[inline(always)]
pub(super) const fn byte_words(value: u8) -> Words128 {
    cfg_if::cfg_if! {
        if #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))] {
            unsafe { bit_copy(arch::_mm_set1_epi8(value as i8)) }
        } else {
            Words128([(value as u32) * 0x0101_0101; 4])
        }
    }
}

// The x86 intrinsics express a native byte broadcast rather than a u64
// multiplication. Wider packets on narrower CPUs repeat an available register.
// Only the byte case needs this override; word/dword/qword arrays already lower
// to the matching broadcast without integer preparation in the qualified builds.
macro_rules! splat_byte {
    ($raw:ty, 16, $value:expr) => {{ splat::bit_copy::<_, $raw>(splat::byte_words($value)) }};
    ($raw:ty, 32, $value:expr) => {{
        let value = $value;
        cfg_if::cfg_if! {
            if #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "avx"))] {
                splat::bit_copy::<_, $raw>(splat::arch::_mm256_set1_epi8(value as i8))
            } else if #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))] {
                splat::bit_copy::<_, $raw>([splat::arch::_mm_set1_epi8(value as i8); 2])
            } else {
                splat::bit_copy::<_, $raw>([value; 32])
            }
        }
    }};
    ($raw:ty, 64, $value:expr) => {{
        let value = $value;
        cfg_if::cfg_if! {
            if #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "avx512f"))] {
                splat::bit_copy::<_, $raw>(splat::arch::_mm512_set1_epi8(value as i8))
            } else if #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "avx"))] {
                splat::bit_copy::<_, $raw>([splat::arch::_mm256_set1_epi8(value as i8); 2])
            } else if #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))] {
                splat::bit_copy::<_, $raw>([splat::arch::_mm_set1_epi8(value as i8); 4])
            } else {
                splat::bit_copy::<_, $raw>([value; 64])
            }
        }
    }};
}
