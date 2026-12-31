//! Typed scalar configuration, with allocation-free, exact-bit Serde encoding.
use crate::{
    DType,
    Scalar,
    memory::MemoryValue,
};
use serde::{
    Deserialize,
    Serialize,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum LiteralError {
    #[error("literal bits exceed scalar encoding")]
    Bits,
    #[error("literal dtype is unsupported or differs from requested scalar")]
    DType,
}

/// A dtype and its exact encoding, not a numerical conversion through F64.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Literal {
    pub dtype: DType,
    #[serde(with = "hex_bits")]
    pub bits: u64,
}
impl Literal {
    pub fn new(dtype: DType, bits: u64) -> Result<Self, LiteralError> {
        let value = Self { dtype, bits };
        value.validate()?;
        Ok(value)
    }
    pub const fn f32(value: f32) -> Self {
        Self {
            dtype: DType::F32,
            bits: value.to_bits() as u64,
        }
    }
    pub const fn f64(value: f64) -> Self {
        Self {
            dtype: DType::F64,
            bits: value.to_bits(),
        }
    }
    pub fn validate(self) -> Result<(), LiteralError> {
        if matches!(
            self.dtype,
            DType::C64
                | DType::C128
                | DType::FloatExpansion32 { .. }
                | DType::FloatExpansion64 { .. }
                | DType::BigInteger { .. }
                | DType::UBigInteger { .. }
                | DType::BigDecimal { .. }
                | DType::ComplexDecimal { .. }
        ) {
            return Err(LiteralError::DType);
        }
        let width = self.dtype.bit_width();
        if width > u64::BITS as u64 {
            return Err(LiteralError::DType);
        }
        if width != 64 && self.bits >= (1u64 << width) {
            return Err(LiteralError::Bits);
        }
        Ok(())
    }
    pub fn get<T: LiteralValue>(self) -> Result<T, LiteralError> {
        self.validate()?;
        if self.dtype != T::DTYPE {
            return Err(LiteralError::DType);
        }
        Ok(T::from_literal_bits(self.bits))
    }
}
/// Implemented from the existing scalar catalogue, not a second NN dtype table.
pub trait LiteralValue: Scalar + MemoryValue {
    fn literal(self) -> Literal;
    /// The caller checks dtype/bit-width before interpreting a serialized value.
    fn from_literal_bits(bits: u64) -> Self;
}
/// Runtime dtype selection once, while constructing a concrete typed operation.
pub trait LiteralVisitor: Sized {
    type Output;
    fn visit<T: LiteralValue>(self, value: T) -> Self::Output;
}
mod hex_bits {
    use core::fmt;
    use serde::{
        Deserializer,
        Serializer,
        de::{
            Error,
            Visitor,
        },
    };
    pub fn serialize<S: Serializer>(bits: &u64, serializer: S) -> Result<S::Ok, S::Error> {
        let mut text = [b'0'; 16];
        for (i, ch) in text.iter_mut().enumerate() {
            *ch = b"0123456789abcdef"[((bits >> ((15 - i) * 4)) & 15) as usize];
        }
        serializer.serialize_str(core::str::from_utf8(&text).expect("hexadecimal ASCII"))
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
        struct Bits;
        impl Visitor<'_> for Bits {
            type Value = u64;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("1..16 hexadecimal digits")
            }
            fn visit_str<E: Error>(self, text: &str) -> Result<u64, E> {
                if text.is_empty() || text.len() > 16 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(E::custom("invalid scalar bit string"));
                }
                u64::from_str_radix(text, 16).map_err(E::custom)
            }
        }
        deserializer.deserialize_str(Bits)
    }
}
