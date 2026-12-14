use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalElementary,
    DecimalError,
    MathContext,
    RoundingMode,
    ops::{
        Exp,
        Expm1,
        Tanh,
        UnaryOp,
    },
};
#[test]
fn registered_widths_support_generic_elementary_math() {
    fn evaluate<D: DecimalElementary>(x: D) -> Result<D, DecimalError> {
        x.exp().ln_with_context(&D::default_context())
    }
    assert_eq!(evaluate(BigDecimal::<3>::ZERO), Ok(BigDecimal::<3>::ZERO));
    assert_eq!(evaluate(BigDecimal::<15>::ZERO), Ok(BigDecimal::<15>::ZERO));
}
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
    ($name:ident,$n:literal,$fixture:literal) => {
        mod $name {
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
                        "exp" => x.exp_with_context(&context),
                        "expm1" => x.expm1_with_context(&context),
                        "tanh" => x.tanh_with_context(&context),
                        "tanh_slope" => x.tanh_slope_with_context(&context),
                        _ => panic!("fixture operation"),
                    };
                    assert_eq!(result, Ok(expected), "{case}");
                }
            }
            #[test]
            fn identities_ranges_and_adapters() {
                assert_eq!(Exp.scalar(Decimal::ZERO), Decimal::ONE);
                assert_eq!(Expm1.scalar(Decimal::ZERO), Decimal::ZERO);
                assert_eq!(Tanh::default().scalar(Decimal::ZERO), Decimal::ZERO);
                assert_eq!(Decimal::ZERO.tanh_slope(), Decimal::ONE);
                let exact = MathContext::new(Decimal::max_precision(), RoundingMode::Unnecessary).unwrap();
                assert_eq!(Decimal::ONE.exp_with_context(&exact), Err(DecimalError::Inexact));
                let invalid = MathContext::new(Decimal::max_precision() + 1, RoundingMode::HalfEven).unwrap();
                assert_eq!(
                    Decimal::ZERO.exp_with_context(&invalid),
                    Err(DecimalError::InvalidPrecision)
                );
                let huge = Decimal::from_parts(BigInteger::ONE, i32::MIN);
                assert_eq!(
                    huge.exp_with_context(&Decimal::default_context()),
                    Err(DecimalError::ScaleOverflow)
                );
                assert_eq!(
                    (-huge).exp_with_context(&Decimal::default_context()),
                    Err(DecimalError::ScaleOverflow)
                );
                assert_eq!(huge.tanh(), Decimal::ONE);
                assert_eq!((-huge).expm1(), Decimal::NEG_ONE);
                let tiny = Decimal::from_parts(BigInteger::ONE, i32::MAX);
                assert_eq!(tiny.exp(), Decimal::ONE);
                assert_eq!(tiny.expm1(), tiny);
                assert_eq!(tiny.tanh(), tiny);
                assert_eq!(tiny.tanh_slope(), Decimal::ONE);
                // A range failure must not flush a positive exp result to zero.
                let outside = Decimal::from(BigInteger::from(-5_000_000_000i64));
                assert_eq!(
                    outside.exp_with_context(&Decimal::default_context()),
                    Err(DecimalError::ScaleOverflow)
                );
                // The mirrored argument leaves the scale range at the other
                // end: restoring zeros up to the I32 floor cannot express it.
                assert_eq!(
                    (-outside).exp_with_context(&Decimal::default_context()),
                    Err(DecimalError::ScaleOverflow)
                );
            }
        }
    };
}
width!(decimal128, 3, "fixtures/big_decimal_elementary_128.json");
width!(decimal512, 15, "fixtures/big_decimal_elementary_512.json");
