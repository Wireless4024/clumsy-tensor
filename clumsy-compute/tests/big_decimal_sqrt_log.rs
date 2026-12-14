use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalElementary,
    DecimalError,
    MathContext,
    RoundingMode,
    ops::{
        Log,
        Policy,
        Sqrt,
        UnaryOp,
    },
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
        _ => panic!("fixture rounding"),
    }
}
fn value<const N: usize>(parts: &serde_json::Value) -> BigDecimal<N> {
    let text = parts[0].as_str().unwrap();
    let coefficient = text.parse::<BigInteger<N>>().unwrap();
    assert_eq!(coefficient.to_string(), text);
    BigDecimal::from_parts(coefficient, parts[1].as_i64().unwrap().try_into().unwrap())
}
macro_rules! width {
    ($module:ident,$n:literal,$fixture:literal) => {
        mod $module {
            use super::*;
            type Decimal = BigDecimal<$n>;
            #[test]
            fn mpfr_rounding() {
                let fixture: serde_json::Value = serde_json::from_str(include_str!($fixture)).unwrap();
                assert_eq!(
                    fixture["precision"].as_u64().unwrap(),
                    u64::from(Decimal::max_precision())
                );
                for case in fixture["cases"].as_array().unwrap() {
                    let x = value::<$n>(&case["input"]);
                    let expected = value::<$n>(&case["expected"]);
                    let context = MathContext::new(
                        case["precision"].as_u64().unwrap() as u32,
                        mode(case["rounding"].as_str().unwrap()),
                    )
                    .unwrap();
                    let result = match case["function"].as_str().unwrap() {
                        "sqrt" => x.sqrt_with_context(&context),
                        "log" => x.ln_with_context(&context),
                        _ => panic!("fixture operation"),
                    };
                    assert_eq!(result, Ok(expected), "{case}");
                }
            }
            #[test]
            fn exact_domain_and_policy() {
                let default = Decimal::default_context();
                let exact = MathContext::new(Decimal::max_precision(), RoundingMode::Unnecessary).unwrap();
                let two = MathContext::new(2, RoundingMode::Unnecessary).unwrap();
                assert_eq!(Decimal::ZERO.sqrt_with_context(&exact), Ok(Decimal::ZERO));
                assert_eq!(
                    "1.5625".parse::<Decimal>().unwrap().sqrt_with_context(&exact),
                    Ok("1.25".parse::<Decimal>().unwrap())
                );
                assert_eq!(
                    "1.5625".parse::<Decimal>().unwrap().sqrt_with_context(&two),
                    Err(DecimalError::Inexact)
                );
                assert_eq!(Decimal::TWO.sqrt_with_context(&exact), Err(DecimalError::Inexact));
                assert_eq!(Decimal::ONE.ln_with_context(&exact), Ok(Decimal::ZERO));
                assert_eq!(Decimal::TWO.ln_with_context(&exact), Err(DecimalError::Inexact));
                assert_eq!(
                    Decimal::NEG_ONE.sqrt_with_context(&default),
                    Err(DecimalError::Domain)
                );
                for x in [Decimal::ZERO, Decimal::NEG_ONE] {
                    assert_eq!(x.ln_with_context(&default), Err(DecimalError::Domain));
                }
                let invalid = MathContext::new(Decimal::max_precision() + 1, RoundingMode::HalfEven).unwrap();
                assert_eq!(
                    Decimal::ZERO.sqrt_with_context(&invalid),
                    Err(DecimalError::InvalidPrecision)
                );
                assert_eq!(
                    Decimal::ONE.ln_with_context(&invalid),
                    Err(DecimalError::InvalidPrecision)
                );
                for policy in [Policy::Full, Policy::Approx] {
                    assert_eq!(
                        Sqrt(policy).scalar(Decimal::from(BigInteger::from(4))),
                        Decimal::TWO
                    );
                }
                assert_eq!(Log.scalar(Decimal::ONE), Decimal::ZERO);
                for scale in [i32::MIN, i32::MAX - 1] {
                    assert_eq!(
                        Decimal::from_parts(BigInteger::ONE, scale).sqrt_with_context(&exact),
                        Ok(Decimal::from_parts(BigInteger::ONE, scale / 2))
                    );
                }
            }
        }
    };
}
width!(decimal128, 3, "fixtures/big_decimal_sqrt_log_128.json");
width!(decimal512, 15, "fixtures/big_decimal_sqrt_log_512.json");
