use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
pub type Decimal<const N: usize> = BigDecimal<N>;
pub struct Case<const N: usize> {
    pub a: Decimal<N>,
    pub b: Decimal<N>,
    pub expected: [Decimal<N>; 8],
    pub comparison: i64,
}
fn value<const N: usize>(parts: &serde_json::Value) -> Decimal<N> {
    let text = parts[0].as_str().unwrap();
    let coefficient = text.parse::<BigInteger<N>>().unwrap();
    assert_eq!(coefficient.to_string(), text);
    Decimal::from_parts(coefficient, parts[1].as_i64().unwrap().try_into().unwrap())
}
pub fn cases<const N: usize>() -> Vec<Case<N>> {
    let text = match N {
        3 => include_str!("../fixtures/big_decimal_128.json"),
        15 => include_str!("../fixtures/big_decimal_512.json"),
        _ => panic!("no decimal reference for this width"),
    };
    let fixture: serde_json::Value = serde_json::from_str(text).unwrap();
    assert_eq!(fixture["limbs"], N);
    assert_eq!(fixture["storage_bits"], size_of::<Decimal<N>>() * 8);
    assert_eq!(fixture["precision"], Decimal::<N>::max_precision());
    assert_eq!(fixture["rounding"], "half-even");
    assert_eq!(
        fixture["operations"],
        serde_json::json!(["add", "sub", "mul", "div", "neg", "abs", "sqr", "cube"])
    );
    fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| Case {
            a: value(&row["a"]),
            b: value(&row["b"]),
            comparison: row["comparison"].as_i64().unwrap(),
            expected: core::array::from_fn(|i| value(&row["expected"][i])),
        })
        .collect()
}
pub fn assert_parts<const N: usize>(actual: Decimal<N>, expected: Decimal<N>) {
    assert_eq!(
        actual.coefficient().limbs,
        expected.coefficient().limbs,
        "{actual:e} != {expected:e}"
    );
    assert_eq!(actual.scale(), expected.scale(), "{actual:e} != {expected:e}");
}
