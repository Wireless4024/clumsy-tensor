use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalError,
    MathContext,
    RoundingMode,
};
fn mode(name: &str) -> RoundingMode {
    use RoundingMode::*;
    match name {
        "HalfEven" => HalfEven,
        "HalfUp" => HalfUp,
        "HalfDown" => HalfDown,
        "TowardZero" => TowardZero,
        "AwayFromZero" => AwayFromZero,
        "TowardPositive" => TowardPositive,
        "TowardNegative" => TowardNegative,
        _ => panic!("mode"),
    }
}
fn check<const N: usize>() {
    type Json = serde_json::Value;
    let fixture: Json = serde_json::from_str(include_str!("fixtures/big_decimal_constants.json")).unwrap();
    let mut count = 0;
    for case in fixture["cases"].as_array().unwrap().iter().filter(|c| c["limbs"] == N) {
        let context = MathContext::new(
            case["precision"].as_u64().unwrap() as u32,
            mode(case["rounding"].as_str().unwrap()),
        )
        .unwrap();
        macro_rules! call {
            ($scale:ty) => {
                match case["function"].as_str().unwrap() {
                    "pi" => BigDecimal::<N, $scale>::pi(&context),
                    "tau" => BigDecimal::<N, $scale>::tau(&context),
                    "frac_pi_2" => BigDecimal::<N, $scale>::frac_pi_2(&context),
                    "frac_pi_4" => BigDecimal::<N, $scale>::frac_pi_4(&context),
                    "e" => BigDecimal::<N, $scale>::e(&context),
                    "ln_2" => BigDecimal::<N, $scale>::ln_2(&context),
                    "ln_10" => BigDecimal::<N, $scale>::ln_10(&context),
                    _ => panic!("function"),
                }
            };
        }
        let text = case["expected"][0].as_str().unwrap();
        let coefficient = text.parse::<BigInteger<N>>().unwrap();
        assert_eq!(coefficient.to_string(), text);
        let scale = case["expected"][1].as_i64().unwrap();
        assert_eq!(
            call!(i32),
            Ok(BigDecimal::from_parts(coefficient, scale as i32)),
            "{case}"
        );
        assert_eq!(call!(i64), Ok(BigDecimal::from_parts(coefficient, scale)), "{case}");
        count += 1;
    }
    assert_eq!(count, 196);
    let invalid = MathContext::new(BigDecimal::<N>::max_precision() + 1, RoundingMode::HalfEven).unwrap();
    let exact = MathContext::new(BigDecimal::<N>::max_precision(), RoundingMode::Unnecessary).unwrap();
    for context in [invalid, exact] {
        let expected = Err(if context == invalid {
            DecimalError::InvalidPrecision
        } else {
            DecimalError::Inexact
        });
        assert_eq!(BigDecimal::<N>::pi(&context), expected);
        assert_eq!(BigDecimal::<N>::tau(&context), expected);
        assert_eq!(BigDecimal::<N>::frac_pi_2(&context), expected);
        assert_eq!(BigDecimal::<N>::frac_pi_4(&context), expected);
        assert_eq!(BigDecimal::<N>::e(&context), expected);
        assert_eq!(BigDecimal::<N>::ln_2(&context), expected);
        assert_eq!(BigDecimal::<N>::ln_10(&context), expected);
    }
}
#[test]
fn one_limb() {
    check::<1>();
}
#[test]
fn decimal128() {
    check::<3>();
}
#[test]
fn guard128() {
    check::<9>();
}
#[test]
fn decimal512() {
    check::<15>();
}
#[test]
fn guard512() {
    check::<33>();
}
#[test]
fn unregistered_beyond_cache() {
    check::<40>();
}
#[test]
fn generic_129_limbs() {
    check::<129>();
}
