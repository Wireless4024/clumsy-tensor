//! Invertible row keys shared by heap comparisons, comparison tiles and radix passes.
use crate::memory::MemoryValue;

mod sealed {
    pub trait Key {}
}

/// Equal keys have identical stored bits. Narrow values occupy a whole word in
/// shared memory, but floating-point order is defined on the original encoding.
pub trait SortKey: MemoryValue + sealed::Key {
    type Bits: MemoryValue + crate::subgroup::ShuffleValue + Ord + Into<u64> + core::ops::Shr<u32, Output = Self::Bits>;
    /// Only the original encoding varies. Widening and descending inversion
    /// leave uniform high bits; stable passes keep all-ones padding last.
    const BITS: u32 = (size_of::<Self>() * 8) as u32;
    const PAD: Self::Bits;
    /// Limit the register footprint shared by the packed and radix paths.
    const COMPACT_TILES: bool = true;
    fn key(self, descending: bool) -> Self::Bits;
    fn value(key: Self::Bits, descending: bool) -> Self;

    #[inline(always)]
    fn digit(key: Self::Bits, shift: u32) -> u32 {
        (key >> shift).into() as u32 & 15
    }

    /// Ascending key for comparisons that do not stage the working representation.
    #[inline(always)]
    fn sort_key(self) -> u64 {
        self.key(false).into()
    }
}

macro_rules! integers {($($ty:ty => $word:ty, $sign:expr);+ $(;)?) => {$(
    impl sealed::Key for $ty {}
    impl SortKey for $ty {
        type Bits = $word;
        const PAD: $word = <$word>::MAX;

        #[inline(always)]
        fn key(self, descending: bool) -> $word {
            let key = (self as $word) ^ $sign;
            if descending { !key } else { key }
        }
        #[inline(always)]
        fn value(key: $word, descending: bool) -> Self {
            let key = if descending { !key } else { key };
            (key ^ $sign) as Self
        }
    }
)+};}
integers!(u8 => u32, 0; u16 => u32, 0; u32 => u32, 0; i64 => u64, 1 << 63);

macro_rules! floats {($($ty:ty => $bits:ty, $word:ty, $compact:expr);+ $(;)?) => {$(
    impl sealed::Key for $ty {}
    impl SortKey for $ty {
        type Bits = $word;
        const PAD: $word = <$word>::MAX;
        const COMPACT_TILES: bool = $compact;

        #[inline(always)]
        fn key(self, descending: bool) -> $word {
            let bits = self.to_bits();
            let sign = (1 as $bits) << (<$bits>::BITS - 1);
            let key = (if bits & sign != 0 { !bits } else { bits ^ sign }) as $word;
            if descending { !key } else { key }
        }
        #[inline(always)]
        fn value(key: $word, descending: bool) -> Self {
            let key = (if descending { !key } else { key }) as $bits;
            let sign = (1 as $bits) << (<$bits>::BITS - 1);
            Self::from_bits(if key & sign != 0 { key ^ sign } else { !key })
        }
    }
)+};}
floats!(crate::F16 => u16, u32, true; crate::BF16 => u16, u32, true);
#[cfg(not(clumsy_spirv))]
floats!(f32 => u32, u32, false; f64 => u64, u64, false);
