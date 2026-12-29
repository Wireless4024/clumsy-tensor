#[path = "support/case_shards.rs"]
mod case_shards;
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
    ($module:ident,$n:literal,$guard:literal,$fixture:literal, $(#[$reference_test:meta])*) => {
        mod $module {
            use super::*;
            type Decimal = BigDecimal<$n>;
            $(#[$reference_test])*
            #[allow(dead_code)]
            fn arb_rounding() {
                let fixture: serde_json::Value = serde_json::from_str(include_str!($fixture)).unwrap();
                let cases = fixture["cases"].as_array().unwrap();
                let single = std::env::var("CLUMSY_SPECIAL_CASE").ok();
                let shard = std::env::var("CLUMSY_SPECIAL_SHARD").ok();
                let indices = case_shards::selected(cases.len(), single.as_deref(), shard.as_deref());
                let visited = case_shards::run_cases(&indices, |index| {
                    let case = &cases[index];
                    let x = value::<$n>(&case["input"]);
                    let order = case["order"].as_u64().unwrap() as u32;
                    let context = MathContext::new(
                        case["precision"].as_u64().unwrap() as u32,
                        mode(case["rounding"].as_str().unwrap()),
                    )
                    .unwrap();
                    let start = std::time::Instant::now();
                    let actual = match case["function"].as_str().unwrap() {
                        "gamma" => x.gamma_with_context(&context),
                        "log_gamma" => x.log_gamma_with_context(&context),
                        "log_gamma_coefficient" => x.log_gamma_coefficient_with_context(order, &context),
                        "polygamma" => x.polygamma_with_context(order, &context),
                        "zeta" => x.zeta_coefficient_with_context(order, false, &context),
                        "deflated_zeta" => x.zeta_coefficient_with_context(order, true, &context),
                        _ => panic!("fixture function"),
                    };
                    assert_eq!(actual, Ok(value::<$n>(&case["expected"])), "case {index}: {case}");
                    println!(
                        "SPECIAL_CASE width={} index={index} function={} order={order} seconds={:.4}",
                        32 * ($n + 1),
                        case["function"],
                        start.elapsed().as_secs_f64()
                    );
                });
                assert!(visited > 0, "special-function selector matched no scalar cases");
            }
            #[test]
            fn tiny_positive_zeta() {
                let x = Decimal::from_parts(BigInteger::ONE, 1000);
                let half = "0.5".parse::<Decimal>().unwrap();
                assert_eq!(x.zeta_with_context(&Decimal::default_context()), Ok(-half));
                assert_eq!(
                    x.deflated_zeta_with_context(&Decimal::default_context()),
                    Ok(half)
                );
            }
            #[test]
            fn large_argument_zeta_is_decided_by_its_first_term() {
                use RoundingMode::*;
                let context = |rounding| MathContext::new(28, rounding).unwrap();
                let above = "1.000000000000000000000000001".parse::<Decimal>().unwrap();
                let below = "0.9999999999999999999999999999".parse::<Decimal>().unwrap();
                let largest_i32 = Decimal::from(BigInteger::from(i32::MAX));
                let far = Decimal::from_parts(BigInteger::ONE, -1000);
                // 2^-s is below every DECIMAL128 working precision from s=476, and
                // q^-s leaves the exponent range near s=1.5e9.
                for s in [Decimal::from(BigInteger::from(476)), largest_i32, far] {
                    for rounding in [HalfEven, HalfUp, HalfDown, TowardZero, TowardNegative] {
                        assert_eq!(s.zeta_with_context(&context(rounding)), Ok(Decimal::ONE), "{rounding:?}");
                    }
                    for rounding in [AwayFromZero, TowardPositive] {
                        assert_eq!(s.zeta_with_context(&context(rounding)), Ok(above), "{rounding:?}");
                    }
                }
                for (rounding, expected) in [
                    (HalfEven, Decimal::ONE),
                    (TowardPositive, Decimal::ONE),
                    (TowardZero, below),
                    (TowardNegative, below),
                ] {
                    assert_eq!(far.deflated_zeta_with_context(&context(rounding)), Ok(expected), "{rounding:?}");
                }
                assert_eq!(
                    far.deflated_zeta_with_context(&MathContext::new(1, TowardZero).unwrap()),
                    Ok("0.9".parse().unwrap())
                );
                assert_eq!(
                    largest_i32.deflated_zeta_with_context(&MathContext::new(14, HalfDown).unwrap()),
                    Ok("0.99999999953434".parse().unwrap())
                );
                // 1 - 1/1000 is a finite decimal, and the value lies just above it.
                let s = Decimal::from(BigInteger::from(1001));
                assert_eq!(
                    s.deflated_zeta_with_context(&context(TowardZero)),
                    Ok("0.999".parse().unwrap())
                );
                assert_eq!(
                    s.deflated_zeta_with_context(&context(TowardPositive)),
                    Ok("0.9990000000000000000000000001".parse().unwrap())
                );
                // The first-order coefficient is about 2^-s, below every scale.
                assert_eq!(
                    far.zeta_coefficient_with_context(1, false, &context(HalfEven)),
                    Err(DecimalError::ScaleOverflow)
                );
            }
            #[test]
            fn generated_coefficient_source() {
                let fixture: serde_json::Value = serde_json::from_str(include_str!($fixture)).unwrap();
                let mut lower = vec![BigDecimal::<$guard, i64>::ZERO; 256];
                let mut upper = lower.clone();
                let mut functions = clumsy_compute::DecimalSpecialFunctions::new(&mut lower, &mut upper).unwrap();
                let context = Decimal::default_context();
                for case in fixture["ad"].as_array().unwrap() {
                    let x = value::<$n>(&case["input"]);
                    let order = case["order"].as_u64().unwrap() as u32;
                    let result = match case["function"].as_str().unwrap() {
                        "gamma" => functions.gamma(x, &context),
                        "log_gamma" | "log_gamma_coefficient" => functions.log_gamma_coefficient(x, order, &context),
                        "polygamma" => functions.polygamma(x, order, &context),
                        "zeta" => functions.zeta_coefficient(x, order, false, &context),
                        "deflated_zeta" => functions.zeta_coefficient(x, order, true, &context),
                        _ => panic!("fixture function"),
                    };
                    assert_eq!(
                        result,
                        Ok(value::<$n>(&case["expected"]["forward"])),
                        "generated source {case}"
                    );
                }
            }
            #[test]
            fn exact_values_and_failures() {
                let exact = MathContext::new(Decimal::max_precision(), RoundingMode::Unnecessary).unwrap();
                for (x, y) in [(1, 1), (2, 1), (3, 2), (5, 24), (10, 362880)] {
                    assert_eq!(
                        Decimal::from(BigInteger::from(x)).gamma_with_context(&exact),
                        Ok(Decimal::from(BigInteger::from(y)))
                    );
                }
                for x in [Decimal::ONE, Decimal::TWO] {
                    assert_eq!(x.log_gamma_with_context(&exact), Ok(Decimal::ZERO));
                }
                assert_eq!(
                    Decimal::ZERO.zeta_with_context(&exact),
                    Ok("-0.5".parse::<Decimal>().unwrap())
                );
                assert_eq!(
                    Decimal::ZERO.deflated_zeta_with_context(&exact),
                    Ok("0.5".parse::<Decimal>().unwrap())
                );
                assert_eq!(
                    Decimal::ZERO.gamma_with_context(&exact),
                    Err(DecimalError::Domain)
                );
                assert_eq!(
                    Decimal::NEG_ONE.zeta_with_context(&exact),
                    Err(DecimalError::Domain)
                );
                assert_eq!(
                    Decimal::ONE.zeta_with_context(&exact),
                    Err(DecimalError::DivisionByZero)
                );
                assert_eq!(
                    Decimal::TWO.zeta_coefficient_with_context(129, false, &exact),
                    Err(DecimalError::InvalidOrder)
                );
                for order in [129, u32::MAX - 1, u32::MAX] {
                    assert_eq!(
                        Decimal::TWO.log_gamma_coefficient_with_context(order, &exact),
                        Err(DecimalError::InvalidOrder)
                    );
                    assert_eq!(
                        Decimal::TWO.zeta_coefficient_with_context(order, true, &exact),
                        Err(DecimalError::InvalidOrder)
                    );
                }
                for order in [128, u32::MAX - 1, u32::MAX] {
                    assert_eq!(
                        Decimal::TWO.polygamma_with_context(order, &exact),
                        Err(DecimalError::InvalidOrder)
                    );
                }
                assert_eq!(
                    Decimal::TWO.log_gamma_coefficient_with_context(1, &exact),
                    Err(DecimalError::Inexact)
                );
                if $n == 15 {
                    let mut factorial = Decimal::ONE;
                    for k in 1..=105 {
                        factorial = factorial.exact_mul(Decimal::from(BigInteger::from(k))).unwrap();
                        if k == 100 || k == 105 {
                            assert_eq!(
                                Decimal::from(BigInteger::from(k + 1)).gamma_with_context(&exact),
                                Ok(factorial)
                            );
                        }
                    }
                    assert_eq!(
                        Decimal::from(BigInteger::from(107)).gamma_with_context(&exact),
                        Err(DecimalError::Inexact)
                    );
                }
                let invalid = MathContext::new(Decimal::max_precision() + 1, RoundingMode::HalfEven).unwrap();
                assert_eq!(
                    Decimal::ONE.gamma_with_context(&invalid),
                    Err(DecimalError::InvalidPrecision)
                );
                assert_eq!(
                    Decimal::ZERO.deflated_zeta_with_context(&invalid),
                    Err(DecimalError::InvalidPrecision)
                );
            }
        }
    };
}
width!(
    decimal128,
    3,
    15,
    "fixtures/big_decimal_special_128.json",
    #[test]
);
width!(
    decimal512,
    15,
    33,
    "fixtures/big_decimal_special_512.json",
    // Manual-only all-core reference workload; --include-ignored must not select it.
    // #[test]
);

#[test]
fn workspace_accepts_equal_result_and_work_width() {
    let mut lower = [BigDecimal::<3, i64>::ZERO; 64];
    let mut upper = lower;
    let mut functions = clumsy_compute::DecimalSpecialFunctions::new(&mut lower, &mut upper).unwrap();
    let context = MathContext::new(8, RoundingMode::HalfEven).unwrap();
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/big_decimal_special_128.json")).unwrap();
    let case = fixture["ad"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["function"] == "gamma")
        .unwrap();
    let expected = value::<3>(&case["expected"]["forward"]).round(&context).unwrap();
    assert_eq!(functions.gamma(value::<3>(&case["input"]), &context), Ok(expected));
}

#[test]
fn equal_width_workspace_rounds_zeta_toward_its_first_term() {
    // The work width equals the result width, so there is one working
    // precision and it cannot resolve 2^-100.
    let mut lower = [BigDecimal::<3, i64>::ZERO; 64];
    let mut upper = lower;
    let mut functions = clumsy_compute::DecimalSpecialFunctions::new(&mut lower, &mut upper).unwrap();
    let context = |rounding| MathContext::new(8, rounding).unwrap();
    let s = BigDecimal::<3>::from(BigInteger::from(100));
    assert_eq!(
        functions.zeta(s, &context(RoundingMode::TowardZero)),
        Ok(BigDecimal::ONE)
    );
    assert_eq!(
        functions.zeta(s, &context(RoundingMode::TowardPositive)),
        Ok("1.0000001".parse().unwrap())
    );
    let s = BigDecimal::<3>::from(BigInteger::from(101));
    assert_eq!(
        functions.deflated_zeta(s, &context(RoundingMode::TowardZero)),
        Ok("0.99".parse().unwrap())
    );
    assert_eq!(
        functions.deflated_zeta(s, &context(RoundingMode::TowardPositive)),
        Ok("0.99000001".parse().unwrap())
    );
}

#[test]
fn uncertified_rounding_is_an_error_instead_of_a_guess() {
    use RoundingMode::*;
    type Decimal = BigDecimal<3>;
    let context = |rounding| MathContext::new(28, rounding).unwrap();
    let power = |exponent: i32| Decimal::from_parts(BigInteger::ONE, -exponent);
    let uncertain = Err(DecimalError::RoundingUncertain);
    // Each value lies closer to a representable decimal than the working
    // precision resolves: half-even returns that decimal, a directed mode
    // cannot tell its side.
    assert_eq!(power(-200).gamma_with_context(&context(HalfEven)), Ok(power(200)));
    assert_eq!(power(-200).gamma_with_context(&context(TowardZero)), uncertain);
    let half = Decimal::from_parts(BigInteger::from(-5), 1);
    assert_eq!(power(-1000).zeta_with_context(&context(HalfEven)), Ok(half));
    assert_eq!(power(-1000).zeta_with_context(&context(TowardPositive)), uncertain);
    assert_eq!(
        power(200).polygamma_with_context(1, &context(HalfEven)),
        Ok(power(-200))
    );
    assert_eq!(
        power(200).polygamma_with_context(1, &context(TowardNegative)),
        uncertain
    );
    // The pole term 1/1000^2 is a finite decimal and the rest is about 2^-1001.
    let s = Decimal::from(BigInteger::from(1001));
    assert_eq!(
        s.zeta_coefficient_with_context(1, true, &context(HalfEven)),
        Ok(power(-6))
    );
    assert_eq!(
        s.zeta_coefficient_with_context(1, true, &context(TowardZero)),
        uncertain
    );
    // An enclosure that ends at the candidate cannot prove the result inexact.
    let s = Decimal::from(BigInteger::from(1000));
    assert_eq!(s.zeta_with_context(&context(Unnecessary)), uncertain);
    assert_eq!(
        Decimal::TWO.zeta_with_context(&context(Unnecessary)),
        Err(DecimalError::Inexact)
    );
}

#[test]
fn gamma_functions_beside_a_zero_are_certified() {
    type Decimal = BigDecimal<15>;
    let context = |precision| MathContext::new(precision, RoundingMode::HalfEven).unwrap();
    let decimal = |digits: &str, scale| Decimal::from_parts(digits.parse::<BigInteger<15>>().unwrap(), scale);
    // log Gamma vanishes at 1 and 2. Beside them its series sum cancels down
    // to about -g*h at 1+h and (1-g)*h at 2+h, with Euler's g = 0.5772156649...,
    // and no series term passes the stop that is relative to that result.
    let x = decimal(&format!("1{}1", "0".repeat(142)), 143);
    assert_eq!(
        x.log_gamma_with_context(&context(7)),
        Ok(Decimal::from_parts(BigInteger::from(-5772157), 150))
    );
    // Gamma is about 1-g*h and 1+(1-g)*h there. The nearest 144-digit decimals
    // are the one just below 1 for h = 10^-144, and 1 for h = 10^-143.
    let x = decimal(&format!("1{}1", "0".repeat(143)), 144);
    assert_eq!(x.gamma_with_context(&context(144)), Ok(decimal(&"9".repeat(144), 144)));
    let x = decimal(&format!("2{}1", "0".repeat(142)), 143);
    assert_eq!(x.gamma_with_context(&context(144)), Ok(Decimal::ONE));
    // Digamma vanishes near 1.4616. This argument is that zero cut to 143
    // decimal places, where digamma is about -8.1e-144.
    let x = decimal(
        concat!(
            "146163214496836234126265954232572132846819620400644635129598840859878644",
            "035380181024307499273372559275055679336553305334161736577846698582917716",
        ),
        143,
    );
    let expected = decimal(
        concat!(
            "-811068526155040801692701700837059659094702281780422059052677391460222070",
            "942657641062754036975088324204619458426169019460030406127951965425549139",
        ),
        287,
    );
    assert_eq!(x.digamma_with_context(&context(144)), Ok(expected));
}
