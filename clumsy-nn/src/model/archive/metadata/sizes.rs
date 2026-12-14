use serde::{
    Deserialize,
    Deserializer,
    de::{
        self,
        SeqAccess,
        Visitor,
    },
};
use std::fmt;

/// One dimension or an explicit list of dimensions. GGUF accepts a UINT32
/// scalar or a UINT32/INT32 array; JSON accepts nonnegative integers that fit
/// `usize`. A one-element array stays `Many`, distinct from a scalar `One`.
#[derive(Debug, PartialEq, Eq)]
pub enum MetadataSizes {
    One(usize),
    Many(Box<[usize]>),
}

impl MetadataSizes {
    pub(crate) const SERDE_NAME: &'static str = "clumsy_nn::MetadataSizes";

    /// Expand a scalar to `count` entries or return the existing list without
    /// copying. An explicit list of any other length is a mismatch, not a broadcast.
    pub fn or_repeat(self, count: usize) -> anyhow::Result<Box<[usize]>> {
        match self {
            Self::One(size) => Ok(vec![size; count].into_boxed_slice()),
            Self::Many(sizes) => {
                anyhow::ensure!(sizes.len() == count, "expected {count} sizes, got {}", sizes.len());
                Ok(sizes)
            }
        }
    }
}

/// A scalar becomes a singleton, never a broadcast. A list moves without copying.
impl From<MetadataSizes> for Box<[usize]> {
    fn from(sizes: MetadataSizes) -> Self {
        match sizes {
            MetadataSizes::One(size) => Box::new([size]),
            MetadataSizes::Many(sizes) => sizes,
        }
    }
}

impl<'de> Deserialize<'de> for MetadataSizes {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Sizes;
        impl<'de> Visitor<'de> for Sizes {
            type Value = MetadataSizes;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a nonnegative size or an array of sizes that fit usize")
            }
            fn visit_newtype_struct<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
                d.deserialize_any(self)
            }
            fn visit_u64<E: de::Error>(self, n: u64) -> Result<Self::Value, E> {
                usize::try_from(n).map(MetadataSizes::One).map_err(E::custom)
            }
            fn visit_i64<E: de::Error>(self, n: i64) -> Result<Self::Value, E> {
                usize::try_from(n).map(MetadataSizes::One).map_err(E::custom)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut sizes = Vec::new();
                while let Some(n) = seq
                    .next_element::<usize>()
                    .map_err(|e| <A::Error as de::Error>::custom(format_args!("size[{}]: {e}", sizes.len())))?
                {
                    sizes.push(n);
                }
                Ok(MetadataSizes::Many(sizes.into_boxed_slice()))
            }
        }
        d.deserialize_newtype_struct(Self::SERDE_NAME, Sizes)
    }
}
