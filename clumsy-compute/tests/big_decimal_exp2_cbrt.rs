use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalElementary,
    DecimalError,
    MathContext,
    RoundingMode,
    ops::{
        Cbrt,
        Exp2,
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
                        "exp2" => x.exp2_with_context(&context),
                        "cbrt" => x.cbrt_with_context(&context),
                        _ => panic!("fixture operation"),
                    };
                    assert_eq!(result, Ok(value::<$n>(&case["expected"])), "{case}");
                }
            }
            #[test]
            fn exact_values_ties_and_context() {
                let p = Decimal::max_precision();
                let exact = MathContext::new(p, RoundingMode::Unnecessary).unwrap();
                let two = MathContext::new(2, RoundingMode::Unnecessary).unwrap();
                for (input, expected) in [(0, 1), (2, 4), (-3, 0)] {
                    let x = Decimal::from(BigInteger::from(input));
                    if input == -3 {
                        assert_eq!(
                            x.exp2_with_context(&exact),
                            Ok("0.125".parse::<Decimal>().unwrap())
                        );
                    } else {
                        assert_eq!(
                            x.exp2_with_context(&exact),
                            Ok(Decimal::from(BigInteger::from(expected)))
                        );
                    }
                }
                assert_eq!(
                    "2.00".parse::<Decimal>().unwrap().exp2_with_context(&exact),
                    Ok(Decimal::from(BigInteger::from(4)))
                );
                for n in [0, 1, -1, 2, -2, 7, -7, 10, -10] {
                    let r = Decimal::from(BigInteger::from(n));
                    assert_eq!((r * r * r).cbrt_with_context(&exact), Ok(r));
                }
                assert_eq!(Decimal::TWO.cbrt_with_context(&exact), Err(DecimalError::Inexact));
                assert_eq!(
                    Decimal::from_parts(BigInteger::ONE, 1).exp2_with_context(&exact),
                    Err(DecimalError::Inexact)
                );
                assert_eq!(
                    Decimal::from(BigInteger::from(-3)).exp2_with_context(&two),
                    Err(DecimalError::Inexact)
                );
                assert_eq!(
                    "1.953125".parse::<Decimal>().unwrap().cbrt_with_context(&two),
                    Err(DecimalError::Inexact)
                );
                let invalid = MathContext::new(p + 1, RoundingMode::HalfEven).unwrap();
                for x in [Decimal::ZERO, Decimal::ONE, Decimal::NEG_ONE] {
                    assert_eq!(x.exp2_with_context(&invalid), Err(DecimalError::InvalidPrecision));
                    assert_eq!(x.cbrt_with_context(&invalid), Err(DecimalError::InvalidPrecision));
                }
                assert_eq!(Exp2.scalar(Decimal::TWO), Decimal::from(BigInteger::from(4)));
                assert_eq!(
                    Cbrt.scalar(Decimal::from(BigInteger::from(-27))),
                    Decimal::from(BigInteger::from(-3))
                );
            }
            #[test]
            fn exp2_scale_limits_and_directed_neighbors() {
                use RoundingMode::*;
                let p = Decimal::max_precision();
                let power = (0..p).fold(BigInteger::<$n>::ONE, |x, _| x * BigInteger::TEN);
                let predecessor = Decimal::from_parts(power - BigInteger::ONE, p as i32);
                let successor = Decimal::from_parts(power / BigInteger::TEN + BigInteger::ONE, p as i32 - 1);
                for mode in [
                    HalfEven,
                    HalfUp,
                    HalfDown,
                    TowardZero,
                    AwayFromZero,
                    TowardPositive,
                    TowardNegative,
                ] {
                    let context = MathContext::new(p, mode).unwrap();
                    for negative in [false, true] {
                        let input = Decimal::from_parts(
                            if negative {
                                BigInteger::NEG_ONE
                            } else {
                                BigInteger::ONE
                            },
                            i32::MAX,
                        );
                        let expected = if negative && matches!(mode, TowardZero | TowardNegative) {
                            predecessor
                        } else if !negative && matches!(mode, AwayFromZero | TowardPositive) {
                            successor
                        } else {
                            Decimal::ONE
                        };
                        assert_eq!(
                            input.exp2_with_context(&context),
                            Ok(expected),
                            "{negative} {mode:?}"
                        );
                        let huge = Decimal::from_parts(input.coefficient(), i32::MIN);
                        assert_eq!(huge.exp2_with_context(&context), Err(DecimalError::ScaleOverflow));
                    }
                }
            }
        }
    };
}
width!(decimal128, 3, "fixtures/big_decimal_exp2_cbrt_128.json");
width!(decimal512, 15, "fixtures/big_decimal_exp2_cbrt_512.json");

#[test]
fn unsigned_cube_root_invariants() {
    use clumsy_compute::UBigInteger;
    for n in 0..4096u64 {
        let root = UBigInteger::<1>::from(n).icbrt().limbs[0] as u64;
        assert!(
            root * root * root <= n && (root + 1) * (root + 1) * (root + 1) > n,
            "{n}"
        );
    }
    fn maximum<const N: usize>() {
        let n = UBigInteger::<N> { limbs: [u32::MAX; N] };
        let root = n.icbrt();
        let next = root + UBigInteger::ONE;
        assert!(n / root / root >= root);
        assert!(n / next / next < next);
    }
    maximum::<1>();
    maximum::<3>();
    maximum::<15>();
    maximum::<46>();
}
