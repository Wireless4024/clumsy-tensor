use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalElementary,
    DecimalError,
    MathContext,
    RoundingMode,
    ops::{
        Log1p,
        Policy,
        Recip,
        Rsqrt,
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
                        "recip" => x.recip_with_context(&context),
                        "rsqrt" => x.rsqrt_with_context(&context),
                        "log1p" => x.log1p_with_context(&context),
                        _ => panic!("fixture operation"),
                    };
                    let expected = if case["error"] == "ScaleOverflow" {
                        Err(DecimalError::ScaleOverflow)
                    } else {
                        Ok(value::<$n>(&case["expected"]))
                    };
                    assert_eq!(result, expected, "{case}");
                }
            }
            #[test]
            fn exact_domain_and_policy() {
                let default = Decimal::default_context();
                let exact = MathContext::new(Decimal::max_precision(), RoundingMode::Unnecessary).unwrap();
                let two = MathContext::new(2, RoundingMode::Unnecessary).unwrap();
                let three = Decimal::from(BigInteger::from(3i32));
                assert_eq!(
                    Decimal::TWO.recip_with_context(&exact),
                    Ok("0.5".parse::<Decimal>().unwrap())
                );
                assert_eq!((-three).recip_with_context(&exact), Err(DecimalError::Inexact));
                let x = "1.5625".parse::<Decimal>().unwrap();
                let expected = "0.8".parse::<Decimal>().unwrap();
                assert_eq!(x.rsqrt_with_context(&two), Ok(expected));
                let rounded = MathContext::new(2, RoundingMode::HalfEven).unwrap();
                assert_ne!(
                    x.sqrt_with_context(&rounded)
                        .unwrap()
                        .recip_with_context(&rounded)
                        .unwrap(),
                    expected
                );
                assert_eq!(
                    "0.64".parse::<Decimal>().unwrap().rsqrt_with_context(&two),
                    Err(DecimalError::Inexact)
                );
                assert_eq!(
                    Decimal::TWO.rsqrt_with_context(&exact),
                    Err(DecimalError::Inexact)
                );
                assert_eq!(Decimal::ZERO.log1p_with_context(&exact), Ok(Decimal::ZERO));
                assert_eq!(
                    Decimal::ONE.log1p_with_context(&exact),
                    Err(DecimalError::Inexact)
                );
                assert_eq!(
                    Decimal::ZERO.recip_with_context(&default),
                    Err(DecimalError::DivisionByZero)
                );
                assert_eq!(
                    Decimal::ZERO.rsqrt_with_context(&default),
                    Err(DecimalError::DivisionByZero)
                );
                assert_eq!(
                    Decimal::NEG_ONE.rsqrt_with_context(&default),
                    Err(DecimalError::Domain)
                );
                for x in [Decimal::NEG_ONE, -Decimal::TWO] {
                    assert_eq!(x.log1p_with_context(&default), Err(DecimalError::Domain));
                }
                let invalid = MathContext::new(Decimal::max_precision() + 1, RoundingMode::HalfEven).unwrap();
                for x in [Decimal::ZERO, Decimal::NEG_ONE] {
                    assert_eq!(
                        x.recip_with_context(&invalid),
                        Err(DecimalError::InvalidPrecision)
                    );
                    assert_eq!(
                        x.rsqrt_with_context(&invalid),
                        Err(DecimalError::InvalidPrecision)
                    );
                    assert_eq!(
                        x.log1p_with_context(&invalid),
                        Err(DecimalError::InvalidPrecision)
                    );
                }
                for policy in [Policy::Full, Policy::Approx] {
                    assert_eq!(Recip(policy).scalar(Decimal::TWO), Decimal::ONE / Decimal::TWO);
                    assert_eq!(Rsqrt(policy).scalar(x), expected);
                }
                assert_eq!(Log1p.scalar(Decimal::ZERO), Decimal::ZERO);
                let tiny = Decimal::from_parts(BigInteger::ONE, i32::MAX);
                assert_eq!(tiny.log1p_with_context(&default), Ok(tiny));
                assert_eq!((-tiny).log1p_with_context(&default), Ok(-tiny));
                let up = MathContext::new(Decimal::max_precision(), RoundingMode::TowardPositive).unwrap();
                let down = MathContext::new(Decimal::max_precision(), RoundingMode::TowardNegative).unwrap();
                assert_eq!(tiny.log1p_with_context(&up), Ok(tiny));
                assert_eq!((-tiny).log1p_with_context(&up), Ok(-tiny));
                assert_eq!(tiny.log1p_with_context(&down), Err(DecimalError::ScaleOverflow));
                assert_eq!(
                    (-tiny).log1p_with_context(&down),
                    Err(DecimalError::ScaleOverflow)
                );
            }
        }
    };
}
width!(decimal128, 3, "fixtures/big_decimal_recip_log1p_128.json");
width!(decimal512, 15, "fixtures/big_decimal_recip_log1p_512.json");
