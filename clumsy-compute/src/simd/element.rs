//! Packet traversal eligibility, width-specific working arrays and raw-bit eligibility.
use crate::{
    BF16,
    BF16x2,
    F4E2M1FN,
    F4E2M1FNx2,
    F4E2M1FNx4,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E4M3FNx4,
    F8E5M2,
    F8E5M2x2,
    F8E5M2x4,
    F8E8M0FNU,
    F16,
    F16x2,
    memory::MemoryValue,
};

/// One stored value in a packet of `BYTES` bytes; not necessarily one scalar.
///
/// `Buffer` is the ordinary typed working array, not an allocation request.
/// Packed elements count as one stored value but several logical scalar values.
/// This trait is open to downstream-owned representations through its safety
/// contract. It does not imply that arbitrary raw bits represent valid elements.
///
/// # Safety
/// `Self` must be nonzero-sized, padding-free, pointer-free and fully initialized
/// in every valid value. `Buffer` must have exactly the layout and validity of
/// `[Self; VALUES]`, without extra state/padding, and occupy exactly `BYTES` bytes.
/// Its AsRef/AsMut slices must refer to those same VALUES consecutive elements.
/// VALUES and LOGICAL_ELEMENTS must be nonzero and correctly count the stored
/// values and their logical scalars. `splat_buffer` must repeat the value's exact
/// representation VALUES times. Copying a valid Buffer's bytes out and back must
/// preserve validity. `Mapped<U>` must have the layout/validity of `[U; VALUES]`,
/// and expose exactly those values through AsRef/AsMut; it need not fit BYTES.
/// mapped/gather must evaluate each index exactly once in increasing order.
/// Only implement the supported widths 16, 32 and 64.
///
/// Implementing this trait does not authorize an arbitrary-bit import; that
/// additionally requires [`VectorBits`]. No scalar arithmetic is supplied here.
pub unsafe trait VectorElement<const BYTES: usize>: Copy + 'static {
    const VALUES: usize;
    const LOGICAL_ELEMENTS: usize;
    type Buffer: Copy + AsRef<[Self]> + AsMut<[Self]>;
    /// Exactly VALUES outputs, independent of U's size. The slices expose that
    /// same array in lane order. Construction calls f once per index, in order.
    type Mapped<U: Copy>: Copy + AsRef<[U]> + AsMut<[U]>;
    fn mapped<U: Copy>(f: impl FnMut(usize) -> U) -> Self::Mapped<U>;
    /// Construct the ordinary input buffer without requiring Default or zero.
    fn gather(f: impl FnMut(usize) -> Self) -> Self::Buffer;
    fn splat_buffer(value: Self) -> Self::Buffer;
}

macro_rules! packet_element {
    ($($wide:tt)*) => {
        /// Element supported by the shared packet traversal on this compilation target.
        ///
        /// Includes [`MemoryValue`] and [`VectorElement`] for 16-byte packets.
        /// Host builds also require the 32- and 64-byte widths, independently of
        /// the active SIMD width. Native CUDA/HIP and `clumsy_spirv` builds
        /// require only the 16-byte width.
        ///
        /// Every type satisfying these bounds implements this trait automatically.
        /// This does not imply [`VectorBits`]. Ordinary mapping APIs still accept
        /// `MemoryValue` types without packet support through their scalar fallback.
        pub trait PacketElement: MemoryValue + VectorElement<16> $($wide)* {}

        impl<T> PacketElement for T
        where T: MemoryValue + VectorElement<16> $($wide)* {}
    };
}
cfg_if::cfg_if! {
    if #[cfg(clumsy_host)] {
        packet_element!(+ VectorElement<32> + VectorElement<64>);
    } else {
        packet_element!();
    }
}

/// Additional eligibility for safe raw-word import and bit reinterpretation.
///
/// Ordinary byte-sized FP4 is deliberately excluded: its upper nibble must be
/// zero. The explicit packed FP4 types use every bit and implement this trait.
///
/// # Safety
/// Every fully initialized bit pattern of Self must be valid and satisfy all
/// library invariants. Self must contain no padding, pointers or references.
/// Combined with VectorElement this permits arbitrary initialized packet bytes
/// to be interpreted as the element's working buffer.
pub unsafe trait VectorBits: Copy + 'static {}

macro_rules! element {
    ($name:ident, $raw:ident, $bytes:literal, $words:literal; $ty:ty, $logical:literal) => {
        // Concrete arrays provide the exact extent, initialization and slice
        // contracts required by VectorElement; the scalar/pack is pointer-free.
        unsafe impl VectorElement<$bytes> for $ty {
            const VALUES: usize = $bytes / core::mem::size_of::<Self>();
            const LOGICAL_ELEMENTS: usize = <Self as VectorElement<$bytes>>::VALUES * $logical;
            type Buffer = [$ty; $bytes / core::mem::size_of::<$ty>()];
            type Mapped<U: Copy> = [U; $bytes / core::mem::size_of::<$ty>()];
            #[inline(always)]
            fn mapped<U: Copy>(f: impl FnMut(usize) -> U) -> Self::Mapped<U> {
                core::array::from_fn(f)
            }
            #[inline(always)]
            fn gather(f: impl FnMut(usize) -> Self) -> Self::Buffer {
                core::array::from_fn(f)
            }
            #[inline(always)]
            fn splat_buffer(value: Self) -> Self::Buffer {
                [value; $bytes / core::mem::size_of::<$ty>()]
            }
        }
        const _: () = {
            assert!($bytes % core::mem::size_of::<$ty>() == 0);
            assert!(core::mem::size_of::<<$ty as VectorElement<$bytes>>::Buffer>() == $bytes);
        };
    };
}
pub(crate) use element as vector_element;

macro_rules! elements {
    ($($ty:ty => $logical:literal),+ $(,)?) => { $(
        super::for_packet_widths!(element; $ty, $logical);
    )+ };
}
elements!(u8 => 1, i8 => 1, u16 => 1, i16 => 1, u32 => 1, i32 => 1,
    u64 => 1, i64 => 1, f32 => 1, f64 => 1, F16 => 1, BF16 => 1,
    F8E4M3FN => 1, F8E5M2 => 1, F8E8M0FNU => 1, F4E2M1FN => 1,
    F16x2 => 2, BF16x2 => 2, F8E4M3FNx2 => 2, F8E5M2x2 => 2,
    F8E4M3FNx4 => 4, F8E5M2x4 => 4, F4E2M1FNx2 => 2, F4E2M1FNx4 => 4);

macro_rules! raw_bits {
    ($($ty:ty),+ $(,)?) => { $(
        // These native scalars and transparent integer wrappers accept all bits.
        unsafe impl VectorBits for $ty {}
    )+ };
}
raw_bits!(
    u8, i8, u16, i16, u32, i32, u64, i64, f32, f64, F16, BF16, F8E4M3FN, F8E5M2, F8E8M0FNU, F16x2, BF16x2, F8E4M3FNx2,
    F8E5M2x2, F8E4M3FNx4, F8E5M2x4, F4E2M1FNx2, F4E2M1FNx4
);
