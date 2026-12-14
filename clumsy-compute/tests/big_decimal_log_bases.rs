use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalElementary,
    DecimalError,
    MathContext,
    RoundingMode,
    ops::{
        Log2,
        Log10,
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
                    let context = MathContext::new(
                        case["precision"].as_u64().unwrap() as u32,
                        mode(case["rounding"].as_str().unwrap()),
                    )
                    .unwrap();
                    let result = match case["function"].as_str().unwrap() {
                        "log2" => x.log2_with_context(&context),
                        "log10" => x.log10_with_context(&context),
                        _ => panic!("fixture operation"),
                    };
                    assert_eq!(result, Ok(value::<$n>(&case["expected"])), "{case}");
                }
            }
            #[test]
            fn exact_powers_domain_and_context() {
                let default = Decimal::default_context();
                let exact = MathContext::new(Decimal::max_precision(), RoundingMode::Unnecessary).unwrap();
                let one = MathContext::new(1, RoundingMode::Unnecessary).unwrap();
                let three = Decimal::from(BigInteger::from(3i32));
                assert_eq!(Decimal::ONE.log2_with_context(&exact), Ok(Decimal::ZERO));
                assert_eq!(Decimal::ONE.log10_with_context(&exact), Ok(Decimal::ZERO));
                assert_eq!(
                    "2.00".parse::<Decimal>().unwrap().log2_with_context(&exact),
                    Ok(Decimal::ONE)
                );
                assert_eq!(
                    "0.50".parse::<Decimal>().unwrap().log2_with_context(&exact),
                    Ok(Decimal::NEG_ONE)
                );
                assert_eq!(
                    "0.0100".parse::<Decimal>().unwrap().log10_with_context(&exact),
                    Ok(-Decimal::TWO)
                );
                assert_eq!(
                    Decimal::from_parts(BigInteger::ONE, -1000).log10_with_context(&one),
                    Ok(Decimal::from(BigInteger::from(1000)))
                );
                for scale in [-25, 25] {
                    assert_eq!(
                        Decimal::from_parts(BigInteger::ONE, scale).log10_with_context(&one),
                        Err(DecimalError::Inexact)
                    );
                }
                let power = Decimal::from(BigInteger::from(1u64 << 25));
                assert_eq!(power.log2_with_context(&one), Err(DecimalError::Inexact));
                assert_eq!(three.log2_with_context(&exact), Err(DecimalError::Inexact));
                assert_eq!(three.log10_with_context(&exact), Err(DecimalError::Inexact));
                for x in [Decimal::ZERO, Decimal::NEG_ONE, -Decimal::TWO] {
                    assert_eq!(x.log2_with_context(&default), Err(DecimalError::Domain));
                    assert_eq!(x.log10_with_context(&default), Err(DecimalError::Domain));
                }
                let invalid = MathContext::new(Decimal::max_precision() + 1, RoundingMode::HalfEven).unwrap();
                for x in [Decimal::ZERO, Decimal::NEG_ONE, Decimal::ONE, Decimal::TWO] {
                    assert_eq!(x.log2_with_context(&invalid), Err(DecimalError::InvalidPrecision));
                    assert_eq!(
                        x.log10_with_context(&invalid),
                        Err(DecimalError::InvalidPrecision)
                    );
                }
                assert_eq!(Log2.scalar(Decimal::from(BigInteger::from(8))), three);
                assert_eq!(Log10.scalar(Decimal::from(BigInteger::from(1000))), three);
            }
            #[test]
            fn base_conversion_is_not_destination_rounded_composition() {
                let context = MathContext::new(3, RoundingMode::HalfEven).unwrap();
                let x = Decimal::from(BigInteger::from(3));
                let expected2 = "1.58".parse::<Decimal>().unwrap();
                let expected10 = "0.477".parse::<Decimal>().unwrap();
                assert_eq!(x.log2_with_context(&context), Ok(expected2));
                assert_eq!(x.log10_with_context(&context), Ok(expected10));
                let natural = x.ln_with_context(&context).unwrap();
                assert_ne!(
                    natural
                        .div_with_context(Decimal::ln_2(&context).unwrap(), &context)
                        .unwrap(),
                    expected2
                );
                assert_ne!(
                    natural
                        .div_with_context(Decimal::ln_10(&context).unwrap(), &context)
                        .unwrap(),
                    expected10
                );
            }
        }
    };
}
width!(decimal128, 3, "fixtures/big_decimal_log_bases_128.json");
width!(decimal512, 15, "fixtures/big_decimal_log_bases_512.json");
