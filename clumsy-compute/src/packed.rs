//! Explicit word-backed packs of existing scalar encodings.
//!
//! Lane zero occupies the least-significant bits. Packing never converts a
//! numerical value: zeros and NaN encodings are preserved. FP4 scalar values
//! remain byte-sized; packing them combines nibbles rather than casting an array.
//! These types own no memory, imply no vector load, and are not scalar dtypes.
//! <https://doc.rust-lang.org/reference/type-layout.html#the-transparent-representation>

use crate::{
    BF16,
    CastImpl,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F16,
    Scalar,
};

mod conversion;

/// A fixed number of scalar encodings packed into one value.
///
/// This is a representation interface, not an arithmetic or pointer-casting
/// contract. It does not authorize borrowing a scalar slice as aligned words.
/// `Lanes` contains exactly `LANES` values, ordered least-significant lane first.
/// No `Scalar`, floating arithmetic, or vector-transfer capability is implied.
///
/// ```
/// use clumsy_compute::{Packed, FloatConstants, F16, F16x2, F4E2M1FN, F4E2M1FNx2};
/// const PAIR: F16x2 = F16x2::from_lanes([F16::ONE, F16::NEG_ZERO]);
/// assert_eq!(PAIR.to_bits(), 0x8000_3c00);
/// assert_eq!(PAIR.map_lanes(|x| x).to_bits(), PAIR.to_bits());
/// let tiny = F4E2M1FNx2::from_lanes([F4E2M1FN::ONE, F4E2M1FN::NEG_ZERO]);
/// assert_eq!(tiny.to_bits(), 0x82);
/// assert_eq!(core::mem::size_of_val(&tiny), 1);
/// assert_eq!(core::mem::size_of_val(&tiny.lanes()), 2);
/// ```
/// ```compile_fail
/// use clumsy_compute::{Scalar, F16x2};
/// fn scalar<T: Scalar>() {}
/// scalar::<F16x2>(); // A pair is not one scalar tensor element.
/// ```
/// ```compile_fail
/// use clumsy_compute::{Cast, F16x2, F8E4M3FNx4};
/// let _: F8E4M3FNx4 = F16x2::from_bits(0).conv(); // Equal bytes, unequal lane counts.
/// ```
/// ```
/// use clumsy_compute::F16x2;
/// assert_eq!((F16x2::from_bits(0x3c00_3c00) + F16x2::from_bits(0x3c00_3c00)).to_bits(), 0x4000_4000);
/// ```
pub trait Packed: Copy {
    const LANES: usize;
    type Base: Scalar;
    type Bits: Copy;
    type Lanes: Copy + AsRef<[Self::Base]> + AsMut<[Self::Base]>;

    fn from_bits(bits: Self::Bits) -> Self;
    fn to_bits(self) -> Self::Bits;
    fn lanes(self) -> Self::Lanes;
    fn from_lanes(lanes: Self::Lanes) -> Self;
    fn splat(value: Self::Base) -> Self;

    /// Apply the supplied scalar operation once per lane, in lane order.
    #[inline(always)]
    fn map_lanes(self, mut f: impl FnMut(Self::Base) -> Self::Base) -> Self {
        let mut lanes = self.lanes();
        for lane in lanes.as_mut() {
            *lane = f(*lane);
        }
        Self::from_lanes(lanes)
    }

    /// Apply the supplied operation to corresponding lanes, in lane order.
    #[inline(always)]
    fn map_lanes2(self, other: Self, mut f: impl FnMut(Self::Base, Self::Base) -> Self::Base) -> Self {
        let mut lhs = self.lanes();
        let rhs = other.lanes();
        for (a, b) in lhs.as_mut().iter_mut().zip(rhs.as_ref()) {
            *a = f(*a, *b);
        }
        Self::from_lanes(lhs)
    }
}

macro_rules! packed {
    ($name:ident, $base:ty, $bits:ty, $width:literal, $lanes:literal, [$($index:literal),+]) => {
        #[doc = concat!("A pack of ", stringify!($lanes), " `", stringify!($base),
            "` encodings, transparent over `", stringify!($bits), "`. Lane zero is least significant.")]
        #[derive(Clone, Copy, Debug, Default)]
        #[repr(transparent)]
        pub struct $name($bits);

        impl $name {
            pub const LANES: usize = $lanes;
            /// Preserve every bit of the packed word, including NaN encodings.
            #[inline(always)]
            pub const fn from_bits(bits: $bits) -> Self { Self(bits) }
            #[inline(always)]
            pub const fn to_bits(self) -> $bits { self.0 }
            /// Extract encoded values without numerical conversion.
            #[inline(always)]
            pub const fn lanes(self) -> [$base; $lanes] {
                [$(<$base>::from_bits((self.0 >> ($index * $width)) as _)),+]
            }
            /// Combine encoded values without rounding or reinterpreting memory.
            #[inline(always)]
            pub const fn from_lanes(lanes: [$base; $lanes]) -> Self {
                Self(0 $(| ((lanes[$index].to_bits() as $bits & ((1 << $width) - 1)) << ($index * $width)))+)
            }
            #[inline(always)]
            pub const fn splat(value: $base) -> Self { Self::from_lanes([value; $lanes]) }
        }

        impl Packed for $name {
            const LANES: usize = $lanes;
            type Base = $base;
            type Bits = $bits;
            type Lanes = [$base; $lanes];
            #[inline(always)] fn from_bits(bits: $bits) -> Self { Self::from_bits(bits) }
            #[inline(always)] fn to_bits(self) -> $bits { self.to_bits() }
            #[inline(always)] fn lanes(self) -> Self::Lanes { self.lanes() }
            #[inline(always)] fn from_lanes(lanes: Self::Lanes) -> Self { Self::from_lanes(lanes) }
            #[inline(always)] fn splat(value: $base) -> Self { Self::splat(value) }
        }
        impl CastImpl<$name> for $name {
            #[inline(always)] fn cast_into(self) -> $name { self }
        }
        impl CastImpl<[$base; $lanes]> for $name {
            #[inline(always)] fn cast_into(self) -> [$base; $lanes] { self.lanes() }
        }
        impl CastImpl<$name> for [$base; $lanes] {
            #[inline(always)] fn cast_into(self) -> $name { $name::from_lanes(self) }
        }
        const _: () = {
            assert!(<$bits>::BITS == $width * $lanes);
            assert!(core::mem::size_of::<$name>() == core::mem::size_of::<$bits>());
            assert!(core::mem::align_of::<$name>() == core::mem::align_of::<$bits>());
        };
    };
}

packed!(F16x2, F16, u32, 16, 2, [0, 1]);
packed!(BF16x2, BF16, u32, 16, 2, [0, 1]);
packed!(F8E4M3FNx2, F8E4M3FN, u16, 8, 2, [0, 1]);
packed!(F8E5M2x2, F8E5M2, u16, 8, 2, [0, 1]);
packed!(F8E4M3FNx4, F8E4M3FN, u32, 8, 4, [0, 1, 2, 3]);
packed!(F8E5M2x4, F8E5M2, u32, 8, 4, [0, 1, 2, 3]);
packed!(F4E2M1FNx2, F4E2M1FN, u8, 4, 2, [0, 1]);
packed!(F4E2M1FNx4, F4E2M1FN, u16, 4, 4, [0, 1, 2, 3]);
