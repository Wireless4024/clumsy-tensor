//! A three-byte unsigned integer for ids and indices that outgrow 16 bits
//! without the fourth byte of a `u32`: stored little-endian, computed as `u32`.

/// An unsigned integer of 24 bits in three little-endian bytes, converted to
/// and from `u32` for arithmetic. Any three bytes are a value.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct U24([u8; 3]);
impl U24 {
    /// The largest value.
    pub const MAX: u32 = (1 << 24) - 1;
    /// The low 24 bits of `value`.
    #[inline(always)]
    pub const fn new(value: u32) -> Self {
        Self([value as u8, (value >> 8) as u8, (value >> 16) as u8])
    }
    /// Construct an ID without silently discarding high bits.
    #[inline(always)]
    pub const fn checked(value: u32) -> Option<Self> {
        if value <= Self::MAX {
            Some(Self::new(value))
        } else {
            None
        }
    }
    #[inline(always)]
    pub const fn get(self) -> u32 {
        self.0[0] as u32 | (self.0[1] as u32) << 8 | (self.0[2] as u32) << 16
    }
}
const impl crate::ScalarBits for U24 {
    type Bits = u32;
    fn from_bits(bits: u32) -> Self {
        Self::new(bits)
    }
    fn to_bits(self) -> u32 {
        self.get()
    }
}
impl From<U24> for u32 {
    #[inline(always)]
    fn from(value: U24) -> Self {
        value.get()
    }
}
impl core::fmt::Debug for U24 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.get().fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::U24;
    #[test]
    fn round_trips_the_low_24_bits() {
        for value in [0, 1, 255, 256, 65535, 65536, 0x0012_3456, U24::MAX] {
            assert_eq!(U24::new(value).get(), value);
            assert_eq!(u32::from(U24::new(value)), value);
        }
        assert_eq!(U24::new(0xAB12_3456).get(), 0x0012_3456);
        assert_eq!(U24::new(0x0012_3456).0, [0x56, 0x34, 0x12]);
        assert_eq!(size_of::<U24>(), 3);
        assert_eq!(align_of::<U24>(), 1);
        assert_eq!(U24::checked(U24::MAX).unwrap().get(), U24::MAX);
        assert_eq!(U24::checked(U24::MAX + 1), None);
    }
}
