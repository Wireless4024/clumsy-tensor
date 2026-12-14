//! Explicit-width packets with opaque primitive SIMD backing.
//!
//! A GPU packet groups values owned by ONE work item, not a subgroup. Width does not
//! imply an arithmetic instruction, atomic transfer, or synchronization.
//! `ActiveSimd` selects a default at compile time; explicit widths remain usable.
//!
//! Generic operations copy the whole backing to the element's ordinary Buffer,
//! compute in place, and reconstruct the value. They never project a SIMD field.
//! No physical temporary or copy instruction is required to survive optimization.
//! <https://doc.rust-lang.org/core/ptr/fn.copy_nonoverlapping.html>
//! <https://doc.rust-lang.org/core/mem/union.MaybeUninit.html>
//!
//! External IO belongs to memory handles. Packet load/store methods only forward
//! to `Memory<T>`, which infers T and owns alignment/address-space behavior.
//! Internal buffer conversions remain value operations, not external memory IO.
//!
//! ```compile_fail
//! use clumsy_compute::{Simd128, F4E2M1FN};
//! let _ = Simd128::<F4E2M1FN>::from_words([u64::MAX; 2]);
//! // Byte-sized FP4 does not accept arbitrary upper-nibble bits.
//! ```
//! ```compile_fail
//! use clumsy_compute::{Simd128, F4E2M1FN};
//! let _ = Simd128::<u8>::from_words([0; 2]).reinterpret::<F4E2M1FN>();
//! ```
//! ```
//! use clumsy_compute::{Simd128, F16x2};
//! let x = Simd128::<F16x2>::splat(F16x2::from_bits(0x3c00_3c00));
//! assert_eq!((x + x).into_buffer().map(F16x2::to_bits), [0x4000_4000; 4]);
//! // Arithmetic comes from F16x2; packets supply only element forwarding.
//! ```
//! ```compile_fail
//! use clumsy_compute::{Simd128, Scalar};
//! fn scalar<T: Scalar>() {}
//! scalar::<Simd128<f32>>(); // A packet is not a scalar dtype.
//! ```
use crate::memory::{
    Memory,
    Writable,
};
use core::{
    marker::PhantomData,
    mem::MaybeUninit,
    ptr,
};

// Explicit-width declarations share one availability rule. This is distinct
// from PacketElement's traversal bounds and ActiveSimd's default-width policy.
macro_rules! for_packet_widths {
    ($callback:ident $(; $($context:tt)*)?) => {
        $callback!(Simd128, Raw128, 16, 2 $(; $($context)*)?);
        cfg_if::cfg_if! {
            if #[cfg(clumsy_wide_packets)] {
                $callback!(Simd256, Raw256, 32, 4 $(; $($context)*)?);
                $callback!(Simd512, Raw512, 64, 8 $(; $($context)*)?);
            }
        }
    };
}
pub(crate) use for_packet_widths;

mod element;
pub(crate) use element::vector_element;
pub use element::{
    PacketElement,
    VectorBits,
    VectorElement,
};
mod view;
pub use view::SimdView;
#[macro_use]
mod splat;

use crate::encoding::DenseBlock;

macro_rules! packet {
    ($name:ident, $raw:ident, $bytes:tt, $words:literal) => {
        // The field is deliberately opaque. Projecting into repr(simd) arrays
        // is unsupported; all representation copies address the WHOLE object.
        #[derive(Clone, Copy)]
        #[repr(simd)]
        struct $raw([u64; $words]);

        #[doc = concat!(stringify!($bytes), "-byte packet. Opaque primitive SIMD backing, no allocation.")]
        #[derive(Clone, Copy)]
        #[repr(transparent)]
        pub struct $name<T: VectorElement<$bytes>> {
            raw: $raw,
            element: PhantomData<T>,
        }
        impl<T: VectorElement<$bytes>> $name<T> {
            pub const BYTES: usize = $bytes;
            pub const VALUES: usize = T::VALUES;
            pub const LOGICAL_ELEMENTS: usize = T::LOGICAL_ELEMENTS;
            /// Construct from a valid ordinary typed buffer. This is NOT an
            /// external aligned load: Buffer may have weaker alignment than Self.
            #[inline(always)]
            pub fn from_buffer(values: T::Buffer) -> Self {
                let mut raw = MaybeUninit::<$raw>::uninit();
                // VectorElement guarantees BYTES fully initialized, padding-free
                // bytes. Byte copying requires alignment 1 and disjoint locals.
                unsafe {
                    ptr::copy_nonoverlapping(
                        ptr::from_ref(&values).cast::<u8>(),
                        raw.as_mut_ptr().cast::<u8>(),
                        $bytes,
                    );
                    Self {
                        raw: raw.assume_init(),
                        element: PhantomData,
                    }
                }
            }
            /// Reconstruct the element's working buffer without SIMD projection.
            #[inline(always)]
            pub fn into_buffer(self) -> T::Buffer {
                let mut values = MaybeUninit::<T::Buffer>::uninit();
                // All constructors preserve valid T encodings. Read the whole
                // raw object; do not borrow or project its internal SIMD field.
                unsafe {
                    ptr::copy_nonoverlapping(
                        ptr::from_ref(&self.raw).cast::<u8>(),
                        values.as_mut_ptr().cast::<u8>(),
                        $bytes,
                    );
                    values.assume_init()
                }
            }
            /// Repeat one STORED value, including every lane of a packed value.
            #[inline(always)]
            pub fn splat(value: T) -> Self {
                Self::splat_bits(value)
            }
            /// Repeat the exact stored representation, also in constant evaluation.
            /// This preserves signed zeros, NaN payloads and every packed lane.
            /// One byte-sized FP4 value remains one byte; no implicit nibble packing.
            /// CPU byte broadcasts and GPU 32-bit word replication avoid first
            /// constructing a 64-bit repeated-byte integer. No numerical cast occurs.
            #[inline(always)]
            pub const fn splat_bits(value: T) -> Self {
                // VectorElement guarantees initialized, padding-free value bytes
                // and a packet that contains an exact, nonzero number of values.
                let raw = unsafe {
                    match core::mem::size_of::<T>() {
                        1 => splat_byte!($raw, $bytes, splat::bit_copy::<T, u8>(value)),
                        2 => splat::bit_copy::<_, $raw>([splat::bit_copy::<T, u16>(value); $bytes / 2]),
                        4 => splat::bit_copy::<_, $raw>([splat::bit_copy::<T, u32>(value); $bytes / 4]),
                        8 => splat::bit_copy::<_, $raw>([splat::bit_copy::<T, u64>(value); $words]),
                        _ => {
                            // Downstream elements may be wider than a machine
                            // word. Repeat their complete representation, never
                            // truncate to the first u64 or assume numeric zero.
                            let size = core::mem::size_of::<T>();
                            assert!(size != 0 && $bytes % size == 0);
                            let mut raw = MaybeUninit::<$raw>::uninit();
                            let mut offset = 0;
                            while offset < $bytes {
                                ptr::copy_nonoverlapping(
                                    ptr::from_ref(&value).cast::<u8>(),
                                    raw.as_mut_ptr().cast::<u8>().add(offset),
                                    size,
                                );
                                offset += size;
                            }
                            raw.assume_init()
                        }
                    }
                };
                Self {
                    raw,
                    element: PhantomData,
                }
            }
            #[inline(always)]
            pub fn map(self, operation: impl FnMut(T) -> T) -> Self {
                <Self as DenseBlock>::map(self, operation)
            }
            #[inline(always)]
            pub fn map2(self, rhs: Self, operation: impl FnMut(T, T) -> T) -> Self {
                <Self as DenseBlock>::map2(self, rhs, operation)
            }
            /// Raw native-endian words in memory order, not numerical conversion.
            #[inline(always)]
            pub fn into_words(self) -> [u64; $words] {
                let mut words = MaybeUninit::<[u64; $words]>::uninit();
                unsafe {
                    ptr::copy_nonoverlapping(
                        ptr::from_ref(&self.raw).cast::<u8>(),
                        words.as_mut_ptr().cast::<u8>(),
                        $bytes,
                    );
                    words.assume_init()
                }
            }
            /// Import arbitrary initialized words only for all-bit-valid elements.
            #[inline(always)]
            pub const fn from_words(words: [u64; $words]) -> Self
            where
                T: VectorBits,
            {
                Self {
                    raw: $raw(words),
                    element: PhantomData,
                }
            }
            /// Preserve bytes, not numerical values or logical element counts.
            /// Only all-bit-valid target types permit arbitrary reinterpretation.
            /// Reinterprets an owned packet, never a reference into source memory.
            /// Useful after loading bytes whose source is not aligned for U.
            #[inline(always)]
            pub fn reinterpret<U: VectorElement<$bytes> + VectorBits>(self) -> $name<U> {
                $name {
                    raw: self.raw,
                    element: PhantomData,
                }
            }
            /// Split contiguous stored elements into indexed packet body and scalar
            /// tail views. No head scan, pointer query, owner clone, or data access.
            /// Body indices count packets; tail indices count whole stored T values.
            /// ALIGNED=false uses backend-default IO (unaligned on capable CPU
            /// handles); GPU targets accept true only.
            /// # Safety
            /// Nonempty input must span len contiguous T storage slots without
            /// wrapping, at most isize::MAX bytes. ALIGNED=true requires alignment
            /// for this packet type; false adds no alignment beyond Memory::load.
            /// Empty input needs no valid address. Initialization, lifetime and
            /// nonconflicting accesses are checked by contract at each unsafe load,
            /// not proved by these views. No bounds/alignment scan is performed.
            #[inline(always)]
            pub unsafe fn split_simd<'a, const ALIGNED: bool>(
                memory: &'a impl Memory<T>,
                len: usize,
            ) -> (
                SimdView<'a, T, Self, impl Memory<T> + 'a, ALIGNED>,
                SimdView<'a, T, T, impl Memory<T> + 'a, false>,
            )
            where
                T: crate::memory::MemoryValue,
            {
                view::split::<T, Self, _, ALIGNED>(memory, len)
            }
            /// Load from the current position of a typed memory handle.
            /// # Safety
            /// Memory::load's extent, validity and access obligations. Native
            /// GPU pointers require packet alignment; logical shader packets
            /// use exact unaligned IO and are lowered to physical words.
            #[inline(always)]
            pub unsafe fn load<M: Memory<T>>(memory: &M) -> Self {
                cfg_if::cfg_if! {
                    if #[cfg(clumsy_spirv)] { memory.load_unaligned() }
                    else { memory.load() }
                }
            }
            /// # Safety
            /// Memory::load_aligned's complete-transfer alignment and IO contract.
            #[inline(always)]
            pub unsafe fn load_aligned<M: Memory<T>>(memory: &M) -> Self {
                memory.load_aligned()
            }
            /// # Safety
            /// Memory::store's writable extent and nonconflicting access contract.
            /// Native GPU pointers require packet alignment; logical shader
            /// packets use exact unaligned IO.
            #[inline(always)]
            pub unsafe fn store<M: Memory<T>>(self, memory: &M)
            where
                M::Access: Writable,
            {
                cfg_if::cfg_if! {
                    if #[cfg(clumsy_spirv)] { memory.store_unaligned(self); }
                    else { memory.store(self); }
                }
            }
            /// # Safety
            /// Memory::store_aligned's full transfer alignment and IO contract.
            #[inline(always)]
            pub unsafe fn store_aligned<M: Memory<T>>(self, memory: &M)
            where
                M::Access: Writable,
            {
                memory.store_aligned(self);
            }
            /// # Safety
            /// Memory::load_unaligned's contract. For element-misaligned data,
            /// prefer a byte memory view, then reinterpret the owned packet.
            #[inline(always)]
            pub unsafe fn load_unaligned<M: Memory<T>>(memory: &M) -> Self {
                memory.load_unaligned()
            }
            /// # Safety
            /// Memory::store_unaligned's writable extent and access obligations.
            #[inline(always)]
            pub unsafe fn store_unaligned<M: Memory<T>>(self, memory: &M)
            where
                M::Access: Writable,
            {
                memory.store_unaligned(self);
            }
        }
        impl<T: VectorElement<$bytes>> crate::encoding::Block for $name<T> {
            type Parameter = ();
            const HEADER_BYTES: usize = 0;
        }
        impl<T: VectorElement<$bytes>> DenseBlock for $name<T> {
            type Element = T;
            type Buffer = T::Buffer;
            const BYTES: usize = Self::BYTES;
            const VALUES: usize = Self::VALUES;
            const LOGICAL_ELEMENTS: usize = Self::LOGICAL_ELEMENTS;
            #[inline(always)]
            fn from_buffer(values: Self::Buffer) -> Self {
                Self::from_buffer(values)
            }
            #[inline(always)]
            fn into_buffer(self) -> Self::Buffer {
                self.into_buffer()
            }
            #[inline(always)]
            fn splat(value: T) -> Self {
                Self::splat(value)
            }
        }
        const _: () = {
            assert!(core::mem::size_of::<$raw>() == $bytes);
            assert!(core::mem::align_of::<$raw>() == $bytes);
            assert!(core::mem::size_of::<$name<u8>>() == $bytes);
        };
    };
}
for_packet_widths!(packet);

// Same stored-element forwarding as kernel-support's vector_forward_ops.
// Each operator has its own bound; shifts use a packet of per-element counts.
// Division runs Div's default policy, the element's Full leaf.
macro_rules! vector_forward_ops {
    ($packet:ident, $bytes:literal; $($op:ident::$call:ident),+ $(,)?) => {
        $(impl<T: VectorElement<$bytes> + core::ops::$op<Output = T>> core::ops::$op for $packet<T> {
            type Output = Self;
            #[inline(always)]
            fn $call(self, rhs: Self) -> Self { self.map2(rhs, core::ops::$op::$call) }
        })+
        impl<T: VectorElement<$bytes> + core::ops::Not<Output = T>> core::ops::Not for $packet<T> {
            type Output = Self;
            #[inline(always)] fn not(self) -> Self { self.map(core::ops::Not::not) }
        }
        impl<T: VectorElement<$bytes> + core::ops::Neg<Output = T>> core::ops::Neg for $packet<T> {
            type Output = Self;
            #[inline(always)] fn neg(self) -> Self { self.map(core::ops::Neg::neg) }
        }
    };
}
macro_rules! packet_ops {
    ($packet:ident, $raw:ident, $bytes:literal, $words:literal) => {
        vector_forward_ops!($packet, $bytes;
            Add::add, Sub::sub, Mul::mul, Rem::rem,
            BitOr::bitor, BitAnd::bitand, BitXor::bitxor, Shl::shl, Shr::shr);
        impl<T: VectorElement<$bytes> + core::ops::Div<Output = T>> core::ops::Div for $packet<T> {
            type Output = Self;
            #[inline(always)]
            fn div(self, rhs: Self) -> Self {
                self.map2(rhs, #[inline(always)] |a,b| crate::ops::BinaryOp::scalar(&crate::ops::Div::default(), a, b))
            }
        }
    };
}
for_packet_widths!(packet_ops);

cfg_if::cfg_if! {
    if #[cfg(any(clumsy_cuda, clumsy_hip))] {
        /// Compile-time default. Explicit Simd128 remains available everywhere.
        pub type ActiveSimd<T> = Simd128<T>;
        pub const ACTIVE_SIMD_BYTES: usize = 16;
    } else if #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "avx512f"))] {
        /// Compile-time default, not a runtime CPU feature query or speed promise.
        pub type ActiveSimd<T> = Simd512<T>;
        pub const ACTIVE_SIMD_BYTES: usize = 64;
    } else if #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "avx2"))] {
        /// Compile-time default, not a runtime CPU feature query or speed promise.
        pub type ActiveSimd<T> = Simd256<T>;
        pub const ACTIVE_SIMD_BYTES: usize = 32;
    } else {
        /// Conservative default; target-specific implementations may split it.
        pub type ActiveSimd<T> = Simd128<T>;
        pub const ACTIVE_SIMD_BYTES: usize = 16;
    }
}
