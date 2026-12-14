use clumsy_compute::{
    BigDecimal,
    BigInteger,
};

/// Read a reference pair without normalizing its coefficient or scale.
#[track_caller]
pub fn value<const N: usize>(parts: &serde_json::Value) -> BigDecimal<N> {
    let text = parts[0].as_str().unwrap();
    let coefficient = text.parse::<BigInteger<N>>().unwrap();
    assert_eq!(coefficient.to_string(), text);
    BigDecimal::from_parts(coefficient, parts[1].as_i64().unwrap().try_into().unwrap())
}
