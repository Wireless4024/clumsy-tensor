#[path = "support/case_shards.rs"]
mod case_shards;
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalCoefficientScratch,
    DecimalError,
    MathContext,
    RoundingMode,
};
use core::mem::MaybeUninit;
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
        _ => panic!("rounding mode"),
    }
}
fn value<const N: usize>(parts: &serde_json::Value) -> BigDecimal<N> {
    let text = parts[0].as_str().unwrap();
    let coefficient = text.parse::<BigInteger<N>>().unwrap();
    assert_eq!(coefficient.to_string(), text);
    BigDecimal::from_parts(coefficient, parts[1].as_i64().unwrap().try_into().unwrap())
}
macro_rules! width {
    ($name:ident,$n:literal,$a:literal,$fixture:literal, $(#[$reference_test:meta])*) => {
        mod $name {
            use super::*;
            type Decimal = BigDecimal<$n>;
            $(#[$reference_test])*
            #[allow(dead_code)]
            fn arb_prefixes() {
                let fixture: serde_json::Value = serde_json::from_str(include_str!($fixture)).unwrap();
                let cases = fixture["cases"].as_array().unwrap();
                let single = std::env::var("CLUMSY_PREFIX_CASE").ok();
                let indices = case_shards::selected(cases.len(), single.as_deref(), None);
                let count = std::sync::atomic::AtomicUsize::new(0);
                case_shards::run_cases(&indices, |index| {
                    let case = &cases[index];
                    let first = case["first"].as_u64().unwrap() as u32;
                    let end = case["end"].as_u64().unwrap() as u32;
                    let input = value::<$n>(&case["input"]);
                    let context = MathContext::new(
                        case["precision"].as_u64().unwrap() as u32,
                        mode(case["rounding"].as_str().unwrap()),
                    )
                    .unwrap();
                    let mut scratch =
                        Vec::<MaybeUninit<DecimalCoefficientScratch<$a>>>::with_capacity(end as usize + 1);
                    scratch.resize_with(end as usize + 1, MaybeUninit::uninit);
                    let sentinel = Decimal::from(BigInteger::from(987654321));
                    let mut output = vec![sentinel; 3 * (end - first + 1) as usize + 2];
                    let start = std::time::Instant::now();
                    for pass in 0..2 {
                        unsafe {
                            core::ptr::write_bytes(
                                scratch.as_mut_ptr().cast::<u8>(),
                                if pass == 0 { 0xa5 } else { 0x5a },
                                scratch.len() * core::mem::size_of::<DecimalCoefficientScratch<$a>>(),
                            );
                        }
                        output.fill(sentinel);
                        unsafe {
                            let destination = output.as_mut_ptr().add(1);
                            let scratch = scratch.as_mut_ptr().cast::<DecimalCoefficientScratch<$a>>();
                            let result = if case["function"] == "log_gamma" {
                                input.log_gamma_coefficients_into(first, end, &context, destination, 3, scratch)
                            } else {
                                input.zeta_coefficients_into(
                                    first,
                                    end,
                                    case["function"] == "deflated_zeta",
                                    &context,
                                    destination,
                                    3,
                                    scratch,
                                )
                            };
                            assert_eq!(result, Ok(()), "case {index}: {case}");
                        }
                        for (n, wanted) in case["expected"].as_array().unwrap().iter().enumerate() {
                            assert_eq!(
                                output[1 + 3 * n],
                                value::<$n>(wanted),
                                "case {index} degree {}",
                                first as usize + n
                            );
                            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        for (i, &v) in output.iter().enumerate() {
                            if i % 3 != 1 || i > 3 * (end - first) as usize + 1 {
                                assert_eq!(v, sentinel, "output guard {i}");
                            }
                        }
                    }
                    println!(
                        "PREFIX_CPU width={} case={index} seconds={:.6}",
                        32 * ($n + 1),
                        start.elapsed().as_secs_f64()
                    );
                });
                let count = count.into_inner();
                assert!(count > 0);
                println!("PREFIX_CPU_PASS width={} comparisons={count}", 32 * ($n + 1));
            }
            #[test]
            fn errors_do_not_publish() {
                let context = Decimal::default_context();
                let exact = MathContext::new(context.precision(), RoundingMode::Unnecessary).unwrap();
                let mut scratch = [const { MaybeUninit::<DecimalCoefficientScratch<$a>>::uninit() }; 2];
                let mut output = [Decimal::TWO; 2];
                unsafe {
                    let scratch = scratch.as_mut_ptr().cast::<DecimalCoefficientScratch<$a>>();
                    assert_eq!(
                        Decimal::ONE.log_gamma_coefficients_into(0, 0, &exact, output.as_mut_ptr(), 1, scratch),
                        Ok(())
                    );
                    assert_eq!(output[0], Decimal::ZERO);
                    output.fill(Decimal::TWO);
                    assert_eq!(
                        Decimal::ONE.log_gamma_coefficients_into(0, 1, &exact, output.as_mut_ptr(), 1, scratch),
                        Err(DecimalError::Inexact)
                    );
                    assert_eq!(output, [Decimal::TWO; 2]);
                    assert_eq!(
                        Decimal::ONE.zeta_coefficients_into(0, 1, false, &context, output.as_mut_ptr(), 1, scratch),
                        Err(DecimalError::DivisionByZero)
                    );
                    assert_eq!(
                        Decimal::ZERO.log_gamma_coefficients_into(0, 1, &context, output.as_mut_ptr(), 1, scratch),
                        Err(DecimalError::Domain)
                    );
                    assert_eq!(
                        Decimal::ONE.log_gamma_coefficients_into(2, 1, &context, output.as_mut_ptr(), 1, scratch),
                        Err(DecimalError::InvalidOrder)
                    );
                    assert_eq!(
                        Decimal::ONE.log_gamma_coefficients_into(0, 129, &context, output.as_mut_ptr(), 1, scratch),
                        Err(DecimalError::InvalidOrder)
                    );
                    let invalid = MathContext::new(context.precision() + 1, RoundingMode::HalfEven).unwrap();
                    assert_eq!(
                        Decimal::ONE.log_gamma_coefficients_into(0, 1, &invalid, output.as_mut_ptr(), 1, scratch),
                        Err(DecimalError::InvalidPrecision)
                    );
                    assert_eq!(output, [Decimal::TWO; 2]);
                }
            }
            #[test]
            fn large_arguments_match_the_scalar_coefficients() {
                let context = MathContext::new(28, RoundingMode::TowardZero).unwrap();
                let mut scratch = [const { MaybeUninit::<DecimalCoefficientScratch<$a>>::uninit() }; 2];
                let scratch = scratch.as_mut_ptr().cast::<DecimalCoefficientScratch<$a>>();
                let mut output = [Decimal::TWO; 2];
                let far = Decimal::from_parts(BigInteger::ONE, -1000);
                let near = Decimal::from(BigInteger::from(1000));
                for deflated in [false, true] {
                    // Order zero alone needs no q^-s; the first-order coefficient
                    // is about 2^-s, below every scale.
                    unsafe {
                        assert_eq!(
                            far.zeta_coefficients_into(0, 0, deflated, &context, output.as_mut_ptr(), 1, scratch),
                            Ok(())
                        );
                    }
                    assert_eq!(Ok(output[0]), far.zeta_coefficient_with_context(0, deflated, &context));
                    unsafe {
                        assert_eq!(
                            far.zeta_coefficients_into(0, 1, deflated, &context, output.as_mut_ptr(), 1, scratch),
                            Err(DecimalError::ScaleOverflow)
                        );
                    }
                    // Order zero shares the series with order one, where 2^-s is
                    // below every working precision.
                    unsafe {
                        assert_eq!(
                            near.zeta_coefficients_into(0, 1, deflated, &context, output.as_mut_ptr(), 1, scratch),
                            Ok(())
                        );
                    }
                    for order in 0..2 {
                        assert_eq!(
                            Ok(output[order as usize]),
                            near.zeta_coefficient_with_context(order, deflated, &context),
                            "order {order}"
                        );
                    }
                }
            }
        }
    };
}
width!(
    decimal128,
    3,
    15,
    "fixtures/big_decimal_prefix_128.json",
    #[test]
);
width!(
    decimal512,
    15,
    33,
    "fixtures/big_decimal_prefix_512.json",
    // Manual-only all-core reference workload; --include-ignored must not select it.
    // #[test]
);

#[test]
fn coefficients_beside_a_log_gamma_zero_are_certified() {
    type Decimal = BigDecimal<15>;
    let context = MathContext::new(1, RoundingMode::HalfEven).unwrap();
    let mut scratch = [const { MaybeUninit::<DecimalCoefficientScratch<33>>::uninit() }; 2];
    let scratch = scratch.as_mut_ptr().cast::<DecimalCoefficientScratch<33>>();
    let mut output = [Decimal::TWO; 2];
    // At 1+h log Gamma is about -g*h and its first coefficient about -g, with
    // Euler's g = 0.577.... The first 143 decimal places of the order-zero sum
    // cancel, and no series term passes the stop that is relative to the rest.
    let x = Decimal::from_parts(format!("1{}1", "0".repeat(142)).parse().unwrap(), 143);
    unsafe {
        assert_eq!(
            x.log_gamma_coefficients_into(0, 1, &context, output.as_mut_ptr(), 1, scratch),
            Ok(())
        );
    }
    let rounded = |scale| Decimal::from_parts(BigInteger::from(-6), scale);
    assert_eq!(output, [rounded(144), rounded(1)]);
}
