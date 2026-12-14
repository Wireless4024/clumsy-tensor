//! Tagged storage for declared metadata and inferred JSON. The document, not
//! a number's storage width, determines whether a reader may convert that number.
use serde::{
    Deserialize,
    Serialize,
};
use serde_json::Value;
use std::collections::BTreeMap;

/// A declared or inferred scalar, packed array, or nested document. The wire
/// tag is always present, including for an empty explicitly typed array. Use
/// `MetadataValue::from(json)` for ordinary `serde_json::Value` input instead:
/// it infers the narrowest lossless width within each numeric kind.
/// Equality compares float bits, including signed zero and NaN payloads.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum MetadataValue {
    Null,
    Bool(bool),
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(#[serde(with = "bits32")] f32),
    F64(#[serde(with = "bits64")] f64),
    String(Box<str>),
    Array(MetadataArray),
    List(Box<[MetadataValue]>),
    Object(BTreeMap<Box<str>, MetadataValue>),
}

/// One tag and a contiguous slice instead of one enum per tokenizer entry.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum MetadataArray {
    U8(Box<[u8]>),
    I8(Box<[i8]>),
    U16(Box<[u16]>),
    I16(Box<[i16]>),
    U32(Box<[u32]>),
    I32(Box<[i32]>),
    U64(Box<[u64]>),
    I64(Box<[i64]>),
    F32(#[serde(with = "bits32::array")] Box<[f32]>),
    F64(#[serde(with = "bits64::array")] Box<[f64]>),
    Bool(Box<[bool]>),
    String(Box<[Box<str>]>),
}

impl PartialEq for MetadataValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::U8(a), Self::U8(b)) => a == b,
            (Self::I8(a), Self::I8(b)) => a == b,
            (Self::U16(a), Self::U16(b)) => a == b,
            (Self::I16(a), Self::I16(b)) => a == b,
            (Self::U32(a), Self::U32(b)) => a == b,
            (Self::I32(a), Self::I32(b)) => a == b,
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::F32(a), Self::F32(b)) => a.to_bits() == b.to_bits(),
            (Self::F64(a), Self::F64(b)) => a.to_bits() == b.to_bits(),
            (Self::String(a), Self::String(b)) => a == b,
            (Self::Array(a), Self::Array(b)) => a == b,
            (Self::List(a), Self::List(b)) => a == b,
            (Self::Object(a), Self::Object(b)) => a == b,
            _ => false,
        }
    }
}

impl PartialEq for MetadataArray {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::U8(a), Self::U8(b)) => a == b,
            (Self::I8(a), Self::I8(b)) => a == b,
            (Self::U16(a), Self::U16(b)) => a == b,
            (Self::I16(a), Self::I16(b)) => a == b,
            (Self::U32(a), Self::U32(b)) => a == b,
            (Self::I32(a), Self::I32(b)) => a == b,
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::F32(a), Self::F32(b)) => a.iter().map(|x| x.to_bits()).eq(b.iter().map(|x| x.to_bits())),
            (Self::F64(a), Self::F64(b)) => a.iter().map(|x| x.to_bits()).eq(b.iter().map(|x| x.to_bits())),
            (Self::String(a), Self::String(b)) => a == b,
            _ => false,
        }
    }
}

// JSON numbers cannot represent infinities or NaN payloads. The tag already
// supplies the width, so the bit pattern is an unambiguous integer.
macro_rules! float_bits {
    ($module:ident, $float:ty, $bits:ty) => {
        mod $module {
            use serde::{
                Deserialize,
                Deserializer,
                Serialize,
                Serializer,
            };
            pub fn serialize<S: Serializer>(x: &$float, s: S) -> Result<S::Ok, S::Error> {
                x.to_bits().serialize(s)
            }
            pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<$float, D::Error> {
                <$bits>::deserialize(d).map(<$float>::from_bits)
            }
            pub mod array {
                use super::*;
                pub fn serialize<S: Serializer>(xs: &[$float], s: S) -> Result<S::Ok, S::Error> {
                    s.collect_seq(xs.iter().map(|x| x.to_bits()))
                }
                pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Box<[$float]>, D::Error> {
                    Ok(Vec::<$bits>::deserialize(d)?
                        .into_iter()
                        .map(<$float>::from_bits)
                        .collect())
                }
            }
        }
    };
}
float_bits!(bits32, f32, u32);
float_bits!(bits64, f64, u64);

impl From<Value> for MetadataValue {
    fn from(value: Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(b),
            Value::Number(n) => {
                if let Some(x) = n.as_u64() {
                    if let Ok(v) = u8::try_from(x) {
                        Self::U8(v)
                    } else if let Ok(v) = u16::try_from(x) {
                        Self::U16(v)
                    } else if let Ok(v) = u32::try_from(x) {
                        Self::U32(v)
                    } else {
                        Self::U64(x)
                    }
                } else if let Some(x) = n.as_i64() {
                    if let Ok(v) = i8::try_from(x) {
                        Self::I8(v)
                    } else if let Ok(v) = i16::try_from(x) {
                        Self::I16(v)
                    } else if let Ok(v) = i32::try_from(x) {
                        Self::I32(v)
                    } else {
                        Self::I64(x)
                    }
                } else {
                    let x = n.as_f64().expect("JSON number");
                    if f64::from(x as f32) == x {
                        Self::F32(x as f32)
                    } else {
                        Self::F64(x)
                    }
                }
            }
            Value::String(s) => Self::String(s.into_boxed_str()),
            Value::Object(object) => Self::Object(object.into_iter().map(|(k, v)| (k.into(), v.into())).collect()),
            Value::Array(values) => Self::infer_array(values),
        }
    }
}

impl MetadataValue {
    /// Deserialize using the destination's Serde visitors. Unlike a declared
    /// header field, this permits numeric conversions (including f64 to f32
    /// rounding) without altering the stored value.
    pub fn from_value<'de, T: Deserialize<'de>>(&'de self) -> crate::Result<T> {
        Ok(super::de::document(self, false)?)
    }

    fn infer_array(values: Vec<Value>) -> Self {
        use MetadataArray as A;
        if values.is_empty() {
            return Self::List(Box::new([]));
        }
        if values.iter().all(Value::is_string) {
            return Self::Array(A::String(
                values
                    .into_iter()
                    .map(|v| match v {
                        Value::String(s) => s.into_boxed_str(),
                        _ => unreachable!(),
                    })
                    .collect(),
            ));
        }
        if values.iter().all(Value::is_boolean) {
            return Self::Array(A::Bool(values.iter().map(|v| v.as_bool().unwrap()).collect()));
        }
        if values.iter().all(Value::is_f64) {
            let floats = || values.iter().map(|v| v.as_f64().unwrap());
            return Self::Array(if floats().all(|x| f64::from(x as f32) == x) {
                A::F32(floats().map(|x| x as f32).collect())
            } else {
                A::F64(floats().collect())
            });
        }
        // Choose a single type for the whole range, including mixed signs.
        // A negative and a u64 above i64::MAX need separate tags.
        let integer = |v: &Value| v.as_i64().map(i128::from).or_else(|| v.as_u64().map(i128::from));
        let bounds = values
            .iter()
            .try_fold((0, 0), |(lo, hi), v| integer(v).map(|x| (lo.min(x), hi.max(x))));
        if let Some((lo, hi)) = bounds {
            macro_rules! pack {
                ($($kind:ident: $ty:ty),+) => {$(
                    if <$ty>::try_from(lo).is_ok() && <$ty>::try_from(hi).is_ok() {
                        return Self::Array(A::$kind(values.iter().map(|v| integer(v).unwrap() as $ty).collect()));
                    }
                )+};
            }
            if lo >= 0 {
                pack!(U8:u8, U16:u16, U32:u32, U64:u64);
            } else {
                pack!(I8:i8, I16:i16, I32:i32, I64:i64);
            }
        }
        Self::List(values.into_iter().map(Self::from).collect())
    }
}
