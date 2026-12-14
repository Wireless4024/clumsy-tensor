//! Integer code words, independent of any quantization scale or codebook.
//!
//! Lane zero occupies the least-significant bits. Add/sub wrap independently
//! within each lane, in every build profile. Bitwise operators retain the type.
//! Multiplication of the 32-bit source packs preserves lane count and widens
//! each lane; it never multiplies the backing words as if that were lane-wise.
//! <https://aggregate.org/SWAR/over.html>
//! <https://doc.rust-lang.org/core/ops/trait.Mul.html>
//!
//! ```
//! use clumsy_compute::swar::{I2x16, I4x16, I4x8, U4x8, I8x8};
//! let product: I4x16 = I2x16::splat(-2) * I2x16::splat(-2);
//! assert_eq!(product.lanes(), [4; 16]);
//! let weights: I8x8 = I4x8::splat(-8) * U4x8::splat(15);
//! assert_eq!(weights.lanes(), [-120; 8]);
//! assert_eq!((I2x16::splat(1) + I2x16::splat(1)).lanes(), [-2; 16]);
//! ```
use crate::{
    Packed,
    VectorBits,
    VectorElement,
    memory::MemoryValue,
    simd::vector_element,
};

macro_rules! integer_pack {
    ($name:ident,$base:ty,$bits:ty,$width:literal,$lanes:literal,$signed:literal,$min:expr,$max:expr) => {
        #[doc=concat!(stringify!($lanes), " integer lanes, ", stringify!($width), " bits each. All backing bits are valid.")]
        #[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
        #[repr(transparent)]
        pub struct $name($bits);
        impl $name {
            pub const LANES:usize=$lanes;
            pub const LANE_BITS:u32=$width;
            const MASK:$bits=(1<<$width)-1;
            const HIGH:$bits=(<$bits>::MAX/Self::MASK)*(1<<($width-1));
            #[inline(always)] pub const fn from_bits(bits:$bits)->Self { Self(bits) }
            #[inline(always)] pub const fn to_bits(self)->$bits { self.0 }
            /// Extract a signed/two's-complement or unsigned mathematical lane.
            #[inline(always)] pub const fn lane(self,index:usize)->$base {
                assert!(index<$lanes,"integer pack lane out of bounds");
                let code=((self.0>>(index*$width))&Self::MASK) as u8;
                if $signed { ((code^(1<<($width-1))) as i16-(1<<($width-1))) as $base } else { code as $base }
            }
            #[inline(always)] pub const fn lanes(self)->[$base;$lanes] {
                let mut values=[0;$lanes];let mut i=0;
                while i<$lanes {values[i]=self.lane(i);i+=1;} values
            }
            /// Checked packing; out-of-range values panic instead of truncating.
            #[inline(always)] pub const fn from_lanes(values:[$base;$lanes])->Self {
                let mut bits=0;let mut i=0;
                while i<$lanes {
                    assert!((values[i] as i16)>=$min && (values[i] as i16)<=$max,"integer lane out of range");
                    bits|=((values[i] as $bits)&Self::MASK)<<(i*$width);i+=1;
                } Self(bits)
            }
            #[inline(always)] pub const fn splat(value:$base)->Self { Self::from_lanes([value;$lanes]) }
            /// Guard-bit addition: lower fields cannot carry into the next lane.
            #[inline(always)] pub const fn wrapping_add(self,rhs:Self)->Self {
                Self((self.0&!Self::HIGH).wrapping_add(rhs.0&!Self::HIGH)^((self.0^rhs.0)&Self::HIGH))
            }
            /// Set each guard bit before subtracting, isolating all lane borrows.
            #[inline(always)] pub const fn wrapping_sub(self,rhs:Self)->Self {
                Self((self.0|Self::HIGH).wrapping_sub(rhs.0&!Self::HIGH)^((self.0^!rhs.0)&Self::HIGH))
            }
        }
        impl Packed for $name {
            const LANES:usize=$lanes;type Base=$base;type Bits=$bits;type Lanes=[$base;$lanes];
            #[inline(always)] fn from_bits(v:$bits)->Self { Self::from_bits(v) }
            #[inline(always)] fn to_bits(self)->$bits { self.to_bits() }
            #[inline(always)] fn from_lanes(v:Self::Lanes)->Self { Self::from_lanes(v) }
            #[inline(always)] fn lanes(self)->Self::Lanes { self.lanes() }
            #[inline(always)] fn splat(v:$base)->Self { Self::splat(v) }
        }
        impl core::ops::Add for $name { type Output=Self;#[inline(always)] fn add(self,rhs:Self)->Self {self.wrapping_add(rhs)} }
        impl core::ops::Sub for $name { type Output=Self;#[inline(always)] fn sub(self,rhs:Self)->Self {self.wrapping_sub(rhs)} }
        impl core::ops::BitAnd for $name { type Output=Self;#[inline(always)] fn bitand(self,rhs:Self)->Self {Self(self.0&rhs.0)} }
        impl core::ops::BitOr for $name { type Output=Self;#[inline(always)] fn bitor(self,rhs:Self)->Self {Self(self.0|rhs.0)} }
        impl core::ops::BitXor for $name { type Output=Self;#[inline(always)] fn bitxor(self,rhs:Self)->Self {Self(self.0^rhs.0)} }
        impl core::ops::Not for $name { type Output=Self;#[inline(always)] fn not(self)->Self {Self(!self.0)} }
        // Fully initialized, pointer/padding-free, all-bit-valid integer words.
        unsafe impl MemoryValue for $name {}
        unsafe impl VectorBits for $name {}
        crate::simd::for_packet_widths!(vector_element; $name, $lanes);
    };
}
integer_pack!(I2x16, i8, u32, 2, 16, true, -2, 1);
integer_pack!(U2x16, u8, u32, 2, 16, false, 0, 3);
integer_pack!(I4x8, i8, u32, 4, 8, true, -8, 7);
integer_pack!(U4x8, u8, u32, 4, 8, false, 0, 15);
integer_pack!(I4x16, i8, u64, 4, 16, true, -8, 7);
integer_pack!(U4x16, u8, u64, 4, 16, false, 0, 15);
integer_pack!(I8x8, i8, u64, 8, 8, true, -128, 127);
integer_pack!(U8x8, u8, u64, 8, 8, false, 0, 255);

macro_rules! widening_mul {
    ($lhs:ident,$rhs:ident,$out:ident,$base:ty,$lanes:literal) => {
        impl core::ops::Mul<$rhs> for $lhs {
            type Output = $out;
            #[inline(always)]
            fn mul(self, rhs: $rhs) -> $out {
                // Reference lowering: signedness is evaluated in i16, then
                // checked packing. Native specialization is a separate decision.
                let values = core::array::from_fn(
                    #[inline(always)]
                    |i| (self.lane(i) as i16 * rhs.lane(i) as i16) as $base,
                );
                $out::from_lanes(values)
            }
        }
    };
}
widening_mul!(I2x16, I2x16, I4x16, i8, 16);
widening_mul!(U2x16, U2x16, U4x16, u8, 16);
widening_mul!(I2x16, U2x16, I4x16, i8, 16);
widening_mul!(I4x8, I4x8, I8x8, i8, 8);
widening_mul!(U4x8, U4x8, U8x8, u8, 8);
widening_mul!(I4x8, U4x8, I8x8, i8, 8);
