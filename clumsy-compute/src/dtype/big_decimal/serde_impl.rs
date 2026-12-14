//! Exact, bounded scalar metadata; arithmetic never runs during decoding.
use super::{
    BigDecimal,
    BigInteger,
    DecimalScale,
};
use core::{
    fmt,
    marker::PhantomData,
};
use serde::{
    Deserialize,
    Deserializer,
    Serialize,
    Serializer,
    de::{
        Error,
        SeqAccess,
        Visitor,
    },
    ser::SerializeStruct,
};

impl<const N: usize, S: DecimalScale + Serialize> Serialize for BigDecimal<N, S> {
    fn serialize<T: Serializer>(&self, serializer: T) -> Result<T::Ok, T::Error> {
        let mut value = serializer.serialize_struct("BigDecimal", 2)?;
        value.serialize_field("coefficient", &self.coefficient().limbs.as_slice())?;
        value.serialize_field("scale", &self.scale())?;
        value.end()
    }
}
fn limbs<'de, D: Deserializer<'de>, const N: usize>(deserializer: D) -> Result<[u32; N], D::Error> {
    struct Words<const N: usize>(PhantomData<[u32; N]>);
    impl<'de, const N: usize> Visitor<'de> for Words<N> {
        type Value = [u32; N];
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "exactly {N} unsigned coefficient words")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut words = [0; N];
            for (i, word) in words.iter_mut().enumerate() {
                *word = seq.next_element()?.ok_or_else(|| A::Error::invalid_length(i, &self))?;
            }
            if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                return Err(A::Error::invalid_length(N + 1, &self));
            }
            Ok(words)
        }
    }
    deserializer.deserialize_seq(Words::<N>(PhantomData))
}
impl<'de, const N: usize, S: DecimalScale + Deserialize<'de>> Deserialize<'de> for BigDecimal<N, S> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Parts<const N: usize, S> {
            #[serde(deserialize_with = "limbs")]
            coefficient: [u32; N],
            scale: S,
        }
        if N == 0 || N > u32::MAX as usize {
            return Err(D::Error::custom("decimal coefficient width must fit a nonzero u32"));
        }
        let parts = Parts::<N, S>::deserialize(deserializer)?;
        Ok(Self {
            coefficient: BigInteger {
                limbs: parts.coefficient,
            },
            scale: parts.scale,
        })
    }
}
