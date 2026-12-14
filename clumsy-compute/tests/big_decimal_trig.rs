use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalElementary,
    DecimalError,
    MathContext,
    RoundingMode,
    ops::{
        Cos,
        Sin,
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
        _ => panic!("mode"),
    }
}
fn value<const N: usize>(parts: &serde_json::Value) -> BigDecimal<N> {
    let text = parts[0].as_str().unwrap();
    let coefficient = text.parse::<BigInteger<N>>().unwrap();
    assert_eq!(coefficient.to_string(), text);
    BigDecimal::from_parts(coefficient, parts[1].as_i64().unwrap() as i32)
}
macro_rules! width {
    ($module:ident,$n:literal,$fixture:literal,$large:literal) => {
        mod $module {
            use super::*;
            type Decimal = BigDecimal<$n>;
            #[test]
            fn mpfr_rounding() {
                let fixture: serde_json::Value = serde_json::from_str(include_str!($fixture)).unwrap();
                for case in fixture["cases"].as_array().unwrap() {
                    let context = MathContext::new(
                        case["precision"].as_u64().unwrap() as u32,
                        mode(case["rounding"].as_str().unwrap()),
                    )
                    .unwrap();
                    let x = value::<$n>(&case["input"]);
                    let got = match case["function"].as_str().unwrap() {
                        "sin" => x.sin_with_context(&context),
                        "cos" => x.cos_with_context(&context),
                        _ => panic!("function"),
                    };
                    assert_eq!(got, Ok(value::<$n>(&case["expected"])), "{case}");
                }
            }
            #[test]
            fn identities_range_and_tiny_endpoints() {
                let default = Decimal::default_context();
                let p = Decimal::max_precision();
                let exact = MathContext::new(p, RoundingMode::Unnecessary).unwrap();
                let invalid = MathContext::new(p + 1, RoundingMode::HalfEven).unwrap();
                assert_eq!(Decimal::ZERO.sin_with_context(&exact), Ok(Decimal::ZERO));
                assert_eq!(Decimal::ZERO.cos_with_context(&exact), Ok(Decimal::ONE));
                assert_eq!(Decimal::ONE.sin_with_context(&exact), Err(DecimalError::Inexact));
                assert_eq!(Decimal::ONE.cos_with_context(&exact), Err(DecimalError::Inexact));
                assert_eq!(
                    Decimal::ZERO.sin_with_context(&invalid),
                    Err(DecimalError::InvalidPrecision)
                );
                assert_eq!(
                    Decimal::ZERO.cos_with_context(&invalid),
                    Err(DecimalError::InvalidPrecision)
                );
                assert_eq!(Sin.scalar(Decimal::ZERO), Decimal::ZERO);
                assert_eq!(Cos.scalar(Decimal::ZERO), Decimal::ONE);
                for scale in [i32::MIN, -$large] {
                    let x = Decimal::from_parts(BigInteger::ONE, scale);
                    assert_eq!(x.sin_with_context(&default), Err(DecimalError::RoundingUncertain));
                    assert_eq!(x.cos_with_context(&default), Err(DecimalError::RoundingUncertain));
                }
                let mut power = BigInteger::<$n>::ONE;
                for _ in 0..p {
                    power = power * BigInteger::TEN;
                }
                let below_one = Decimal::from_parts(power - BigInteger::ONE, p as i32);
                for sign in [-1i32, 1] {
                    let x = Decimal::from_parts(BigInteger::from(sign), i32::MAX);
                    assert_eq!(x.sin_with_context(&default), Ok(x));
                    assert_eq!(x.cos_with_context(&default), Ok(Decimal::ONE));
                    for rounding in [
                        RoundingMode::TowardZero,
                        RoundingMode::TowardPositive,
                        RoundingMode::TowardNegative,
                        RoundingMode::AwayFromZero,
                    ] {
                        let context = MathContext::new(p, rounding).unwrap();
                        let inward = rounding == RoundingMode::TowardZero
                            || (sign > 0 && rounding == RoundingMode::TowardNegative)
                            || (sign < 0 && rounding == RoundingMode::TowardPositive);
                        assert_eq!(
                            x.sin_with_context(&context),
                            if inward {
                                Err(DecimalError::ScaleOverflow)
                            } else {
                                Ok(x)
                            }
                        );
                        assert_eq!(
                            x.cos_with_context(&context),
                            Ok(
                                if matches!(rounding, RoundingMode::TowardZero | RoundingMode::TowardNegative) {
                                    below_one
                                } else {
                                    Decimal::ONE
                                }
                            )
                        );
                    }
                }
            }
        }
    };
}
width!(decimal128, 3, "fixtures/big_decimal_trig_128.json", 70);
width!(decimal512, 15, "fixtures/big_decimal_trig_512.json", 250);
