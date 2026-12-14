#![allow(dead_code)]
use clumsy_compute::{
    DType,
    FloatExpansion32,
    FloatExpansion64,
    Scalar,
};
use core::num::NonZeroU32;
pub struct Expected {
    pub dtype: DType,
    pub status: u8,
    pub bytes: Vec<u8>,
}
pub struct Case {
    pub dtype: DType,
    pub bytes: Vec<u8>,
    pub expected: Vec<Expected>,
}
pub fn dtype(name: &str) -> DType {
    match name {
        "f32" => DType::F32,
        "f64" => DType::F64,
        "fe32x2" => DType::FloatExpansion32 {
            limbs: NonZeroU32::new(2).unwrap(),
        },
        "fe32x4" => DType::FloatExpansion32 {
            limbs: NonZeroU32::new(4).unwrap(),
        },
        "fe64x2" => DType::FloatExpansion64 {
            limbs: NonZeroU32::new(2).unwrap(),
        },
        "fe64x4" => DType::FloatExpansion64 {
            limbs: NonZeroU32::new(4).unwrap(),
        },
        _ => panic!("unknown fixture dtype"),
    }
}
fn bytes(value: &serde_json::Value) -> Vec<u8> {
    value
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|bits| {
            let text = bits.as_str().unwrap();
            let raw = u64::from_str_radix(text, 16).unwrap().to_le_bytes();
            raw[..text.len() / 2].to_vec()
        })
        .collect()
}
pub fn cases() -> Vec<Case> {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/expansion_conversion.json")).unwrap();
    fixture["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|record| Case {
            dtype: dtype(record["source"].as_str().unwrap()),
            bytes: bytes(&record["input"]),
            expected: record["results"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(target, expected)| Expected {
                    dtype: dtype(target),
                    status: expected["status"].as_u64().unwrap() as u8,
                    bytes: bytes(&expected["bits"]),
                })
                .collect(),
        })
        .collect()
}
pub trait Value: Scalar {
    fn decode(bytes: &[u8]) -> Self;
    fn bytes(self) -> Vec<u8>;
}
macro_rules! primitive {
    ($ty:ty) => {
        impl Value for $ty {
            fn decode(bytes: &[u8]) -> Self {
                <$ty>::from_le_bytes(bytes.try_into().unwrap())
            }
            fn bytes(self) -> Vec<u8> {
                self.to_le_bytes().to_vec()
            }
        }
    };
}
primitive!(f32);
primitive!(f64);
impl<const N: usize> Value for FloatExpansion32<N> {
    fn decode(bytes: &[u8]) -> Self {
        Self {
            limbs: core::array::from_fn(|i| f32::decode(&bytes[i * 4..i * 4 + 4])),
        }
    }
    fn bytes(self) -> Vec<u8> {
        self.limbs.into_iter().flat_map(f32::to_le_bytes).collect()
    }
}
impl<const N: usize> Value for FloatExpansion64<N> {
    fn decode(bytes: &[u8]) -> Self {
        Self {
            limbs: core::array::from_fn(|i| f64::decode(&bytes[i * 8..i * 8 + 8])),
        }
    }
    fn bytes(self) -> Vec<u8> {
        self.limbs.into_iter().flat_map(f64::to_le_bytes).collect()
    }
}
