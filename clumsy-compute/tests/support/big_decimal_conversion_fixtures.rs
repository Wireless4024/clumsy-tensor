use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
pub type Decimal<const N: usize> = BigDecimal<N>;
fn fixture<const N: usize>() -> serde_json::Value {
    let text = match N {
        3 => include_str!("../fixtures/big_decimal_conversions_128.json"),
        15 => include_str!("../fixtures/big_decimal_conversions_512.json"),
        _ => panic!("no decimal conversion reference for this width"),
    };
    let root: serde_json::Value = serde_json::from_str(text).unwrap();
    assert_eq!(root["limbs"], N);
    assert_eq!(root["storage_bits"], size_of::<Decimal<N>>() * 8);
    assert_eq!(root["precision"], Decimal::<N>::max_precision());
    assert_eq!(root["rounding"], "half-even");
    root
}
fn parts<const N: usize>(value: &serde_json::Value) -> Decimal<N> {
    let text = value["coefficient"].as_str().unwrap();
    let coefficient = text.parse::<BigInteger<N>>().unwrap();
    assert_eq!(coefficient.to_string(), text);
    Decimal::from_parts(coefficient, value["scale"].as_i64().unwrap().try_into().unwrap())
}
pub fn imports32<const N: usize>() -> Vec<(u32, Decimal<N>)> {
    fixture::<N>()["imports32"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| (v["bits"].as_u64().unwrap().try_into().unwrap(), parts(&v["expected"])))
        .collect()
}
pub fn imports64<const N: usize>() -> Vec<(u64, Decimal<N>)> {
    fixture::<N>()["imports64"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| (v["bits"].as_u64().unwrap(), parts(&v["expected"])))
        .collect()
}
pub fn exports<const N: usize>() -> Vec<(Decimal<N>, u32, u64)> {
    fixture::<N>()["exports"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| {
            (
                parts(&v["value"]),
                v["f32"].as_u64().unwrap().try_into().unwrap(),
                v["f64"].as_u64().unwrap(),
            )
        })
        .collect()
}
