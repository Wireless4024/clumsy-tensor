//! Explicit wire types are checked before visiting. For JSON, storage width
//! is inferred and the destination's Serde visitor owns range checks.
use super::{
    MetadataArray,
    MetadataValue,
};
use crate::MetadataError;
use serde::{
    Deserialize,
    Deserializer,
    de::{
        self,
        DeserializeSeed,
        IntoDeserializer,
        MapAccess,
        Visitor,
        value::{
            BorrowedStrDeserializer,
            MapAccessDeserializer,
            MapDeserializer,
            SeqDeserializer,
        },
    },
};
use std::{
    collections::BTreeMap,
    fmt,
};

#[derive(Debug)]
pub(super) enum Error {
    Missing(&'static str),
    Message(Box<str>),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(name) => write!(f, "missing field {name}"),
            Self::Message(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for Error {}
impl de::Error for Error {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::Message(msg.to_string().into())
    }
    fn missing_field(name: &'static str) -> Self {
        Self::Missing(name)
    }
}
struct Fields<'a, I> {
    iter: I,
    current: Option<(&'a str, &'a MetadataValue)>,
}
impl<'de, I: Iterator<Item = (&'de str, &'de str, &'de MetadataValue)>> MapAccess<'de> for Fields<'de, I> {
    type Error = Error;
    fn next_key_seed<K: DeserializeSeed<'de>>(&mut self, seed: K) -> Result<Option<K::Value>, Error> {
        let Some((key, suffix, v)) = self.iter.next() else {
            return Ok(None);
        };
        self.current = Some((key, v));
        seed.deserialize(BorrowedStrDeserializer::new(suffix)).map(Some)
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, Error> {
        let (key, v) = self
            .current
            .take()
            .ok_or_else(|| de::Error::custom("value without a GGUF key"))?;
        seed.deserialize(Wire::<true>::from(v))
            .map_err(|e| de::Error::custom(format_args!("{key}: {e}")))
    }
}
pub(crate) fn header<'de, T: Deserialize<'de>>(
    map: &'de BTreeMap<Box<str>, MetadataValue>,
    prefix: &str,
) -> Result<T, MetadataError> {
    let mut iter = map
        .iter()
        .filter_map(|(k, v)| {
            let suffix = if prefix.is_empty() {
                k
            } else {
                k.strip_prefix(prefix)?.strip_prefix('.')?
            };
            Some((k.as_ref(), suffix, v))
        })
        .peekable();
    if !prefix.is_empty() && iter.peek().is_none() {
        return Err(MetadataError::Missing { name: prefix.into() });
    }
    T::deserialize(MapAccessDeserializer::new(Fields { iter, current: None })).map_err(|e| match e {
        Error::Missing(field) => MetadataError::Missing {
            name: if prefix.is_empty() {
                field.into()
            } else {
                format!("{prefix}.{field}").into()
            },
        },
        e => MetadataError::invalid(if prefix.is_empty() { "GGUF" } else { prefix }, e),
    })
}

pub(super) fn document<'de, T: Deserialize<'de>>(value: &'de MetadataValue, declared: bool) -> Result<T, Error> {
    if declared {
        T::deserialize(Wire::<true>::from(value))
    } else {
        T::deserialize(Wire::<false>::from(value))
    }
}

macro_rules! wire {
    ($(($kind:ident, $ty:ty, $method:ident, $visit:ident, $label:literal)),+) => {
        enum Wire<'a, const STRICT: bool> {
            $($kind($ty),)+
            String(&'a str),
            Array(&'a MetadataArray),
            Null,
            List(&'a [MetadataValue]),
            Object(&'a BTreeMap<Box<str>, MetadataValue>),
        }
        impl<'a, const STRICT: bool> From<&'a MetadataValue> for Wire<'a, STRICT> {
            fn from(value: &'a MetadataValue) -> Self {
                match value {
                    $(MetadataValue::$kind(x) => Self::$kind(*x),)+
                    MetadataValue::String(s) => Self::String(s),
                    MetadataValue::Array(a) => Self::Array(a),
                    MetadataValue::Null => Self::Null,
                    MetadataValue::List(xs) => Self::List(xs),
                    MetadataValue::Object(map) => Self::Object(map),
                }
            }
        }
        impl<'de, const STRICT: bool> Deserializer<'de> for Wire<'de, STRICT> {
            type Error = Error;
            fn deserialize_any<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                match self {
                    $(Self::$kind(x) => v.$visit(x),)+
                    Self::String(s) => v.visit_borrowed_str(s),
                    Self::Array(a) => match a {
                        $(MetadataArray::$kind(xs) => SeqDeserializer::new(xs.iter().copied().map(Self::$kind)).deserialize_seq(v),)+
                        MetadataArray::String(xs) => SeqDeserializer::new(xs.iter().map(|s| Self::String(s))).deserialize_seq(v),
                    },
                    Self::Null => v.visit_unit(),
                    Self::List(xs) => SeqDeserializer::new(xs.iter().map(Self::from)).deserialize_seq(v),
                    Self::Object(map) => Self::fields(map).deserialize_map(v),
                }
            }
            $(fn $method<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                match self {
                    Self::$kind(x) => v.$visit(x),
                    _ if !STRICT => self.deserialize_any(v),
                    _ => Err(de::Error::custom(concat!("expected ", $label))),
                }
            })+
            fn deserialize_option<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                if matches!(self, Self::Null) { v.visit_none() } else { v.visit_some(self) }
            }
            fn deserialize_newtype_struct<V: Visitor<'de>>(self, name: &'static str, v: V) -> Result<V::Value, Error> {
                if STRICT && name == crate::MetadataSizes::SERDE_NAME { self.sizes(v) } else { v.visit_newtype_struct(self) }
            }
            fn deserialize_ignored_any<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                v.visit_unit()
            }
            fn deserialize_enum<V: Visitor<'de>>(self, name: &'static str, variants: &'static [&'static str], v: V) -> Result<V::Value, Error> {
                match self {
                    Self::String(s) => v.visit_enum(BorrowedStrDeserializer::new(s)),
                    Self::Object(map) if map.len() == 1 => Self::fields(map).deserialize_enum(name, variants, v),
                    _ => Err(de::Error::custom("expected a variant name or a single variant object")),
                }
            }
            serde::forward_to_deserialize_any! { char str string bytes byte_buf unit unit_struct seq tuple tuple_struct map struct identifier i128 u128 }
        }
    };
}
wire!(
    (U8, u8, deserialize_u8, visit_u8, "UINT8"),
    (I8, i8, deserialize_i8, visit_i8, "INT8"),
    (U16, u16, deserialize_u16, visit_u16, "UINT16"),
    (I16, i16, deserialize_i16, visit_i16, "INT16"),
    (U32, u32, deserialize_u32, visit_u32, "UINT32"),
    (I32, i32, deserialize_i32, visit_i32, "INT32"),
    (U64, u64, deserialize_u64, visit_u64, "UINT64"),
    (I64, i64, deserialize_i64, visit_i64, "INT64"),
    (F32, f32, deserialize_f32, visit_f32, "FLOAT32"),
    (F64, f64, deserialize_f64, visit_f64, "FLOAT64"),
    (Bool, bool, deserialize_bool, visit_bool, "BOOL")
);
impl<'de, const STRICT: bool> IntoDeserializer<'de, Error> for Wire<'de, STRICT> {
    type Deserializer = Self;
    fn into_deserializer(self) -> Self {
        self
    }
}

impl<'de, const STRICT: bool> Wire<'de, STRICT> {
    fn fields(map: &'de BTreeMap<Box<str>, MetadataValue>) -> impl Deserializer<'de, Error = Error> {
        let entries = map
            .iter()
            .map(|(key, value)| (BorrowedStrDeserializer::new(key), Self::from(value)));
        MapAccessDeserializer::new(MapDeserializer::new(entries))
    }

    fn sizes<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
        // Check the array tag even when there is no element to visit. Only
        // this newtype uses Serde's range-checked primitive sequence readers.
        match self {
            Self::U32(n) => v.visit_u32(n),
            Self::Array(MetadataArray::U32(xs)) => SeqDeserializer::new(xs.iter().copied()).deserialize_seq(v),
            Self::Array(MetadataArray::I32(xs)) => SeqDeserializer::new(xs.iter().copied()).deserialize_seq(v),
            _ => Err(de::Error::custom("expected GGUF UINT32, UINT32 array or INT32 array")),
        }
    }
}
