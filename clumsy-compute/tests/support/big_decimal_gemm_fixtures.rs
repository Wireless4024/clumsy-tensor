use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
pub struct Fixture<const N: usize> {
    pub lhs: Vec<BigDecimal<N>>,
    pub rhs: Vec<BigDecimal<N>>,
    pub expected: Vec<BigDecimal<N>>,
    pub labels: Vec<String>,
    pub k: usize,
}
fn value<const N: usize>(parts: &serde_json::Value) -> BigDecimal<N> {
    let text = parts[0].as_str().unwrap();
    let coefficient = text.parse::<BigInteger<N>>().unwrap();
    assert_eq!(coefficient.to_string(), text);
    BigDecimal::from_parts(coefficient, parts[1].as_i64().unwrap().try_into().unwrap())
}
pub fn fixture<const N: usize, const A: usize>() -> Fixture<N> {
    let text = match N {
        3 => include_str!("../fixtures/big_decimal_gemm_128.json"),
        15 => include_str!("../fixtures/big_decimal_gemm_512.json"),
        _ => panic!("no decimal GEMM fixture for this width"),
    };
    let json: serde_json::Value = serde_json::from_str(text).unwrap();
    assert_eq!(json["limbs"], N);
    assert_eq!(json["storage_bits"], size_of::<BigDecimal<N>>() * 8);
    assert_eq!(json["precision"], BigDecimal::<N>::max_precision());
    assert_eq!(json["work_limbs"], A);
    assert_eq!(json["work_precision"], BigDecimal::<A, i64>::max_precision());
    assert_eq!(json["work_scale_bits"], 64);
    assert_eq!(json["rounding"], "half-even");
    assert_eq!(json["sequence"], "wide product; wide add in increasing k; output round");
    let rows = json["cases"].as_array().unwrap();
    let k = rows
        .iter()
        .map(|row| row["lhs"].as_array().unwrap().len())
        .max()
        .unwrap();
    let mut result = Fixture {
        lhs: Vec::new(),
        rhs: Vec::new(),
        expected: Vec::new(),
        labels: Vec::new(),
        k,
    };
    for row in rows {
        let lhs = row["lhs"].as_array().unwrap();
        let rhs = row["rhs"].as_array().unwrap();
        assert_eq!(lhs.len(), rhs.len());
        result.lhs.extend(lhs.iter().map(value::<N>));
        result.lhs.extend(core::iter::repeat_n(BigDecimal::ZERO, k - lhs.len()));
        result.rhs.extend(rhs.iter().map(value::<N>));
        result.rhs.extend(core::iter::repeat_n(BigDecimal::ZERO, k - rhs.len()));
        result.expected.push(value(&row["expected"]));
        result.labels.push(row["label"].as_str().unwrap().to_owned());
    }
    result
}
