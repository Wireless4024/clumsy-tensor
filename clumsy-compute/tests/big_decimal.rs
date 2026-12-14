use RoundingMode::*;
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalError,
    MathContext,
    RoundingMode,
};

fn decimal(value: i32, scale: i32) -> BigDecimal<1> {
    BigDecimal::from_parts(BigInteger::from(value), scale)
}
fn context(precision: u32, mode: RoundingMode) -> MathContext {
    MathContext::new(precision, mode).unwrap()
}
const MODES: [RoundingMode; 8] = [
    HalfEven,
    HalfUp,
    HalfDown,
    TowardZero,
    AwayFromZero,
    TowardPositive,
    TowardNegative,
    Unnecessary,
];

#[test]
fn cooperative_status_codes_preserve_their_meaning() {
    use DecimalError::*;
    for (code, error) in [
        (1, InvalidPrecision),
        (2, InvalidOrder),
        (3, CoefficientOverflow),
        (4, ScaleOverflow),
        (5, Inexact),
        (6, DivisionByZero),
        (7, RoundingUncertain),
        (8, Domain),
    ] {
        assert_eq!(error.code(), code);
        assert_eq!(DecimalError::from_code(code), Some(error));
    }
    assert_eq!(DecimalError::from_code(0), None);
    assert_eq!(DecimalError::from_code(255), None);
}

#[test]
fn associated_constants_are_exact_and_scale_zero() {
    macro_rules! check {
        ($n:literal, $scale:ty) => {{
            type Decimal = BigDecimal<$n, $scale>;
            const VALUES: [(Decimal, i32); 5] = [
                (Decimal::ZERO, 0),
                (Decimal::ONE, 1),
                (Decimal::TWO, 2),
                (Decimal::TEN, 10),
                (Decimal::NEG_ONE, -1),
            ];
            for (value, coefficient) in VALUES {
                assert_eq!(value.coefficient().limbs, BigInteger::<$n>::from(coefficient).limbs);
                assert_eq!(value.scale(), 0);
                assert_eq!(value.to_string(), coefficient.to_string());
            }
            let scaled_zero = Decimal::ZERO.exact_rescale(7).unwrap();
            assert_eq!(scaled_zero.scale(), 7);
            for zero in [
                Decimal::ONE.exact_sub(Decimal::ONE).unwrap(),
                scaled_zero.exact_div(Decimal::ONE).unwrap(),
            ] {
                assert_eq!(zero.coefficient().limbs, [0; $n]);
                assert_eq!(zero.scale(), 0);
            }
        }};
    }
    check!(1, i32);
    check!(5, i64);
}

#[test]
fn parts_precision_and_exact_arithmetic() {
    type Decimal = BigDecimal<1>;
    assert_eq!(BigDecimal::<1>::max_precision(), 9);
    assert_eq!(BigDecimal::<4>::max_precision(), 38);
    assert_eq!(RoundingMode::default(), HalfEven);
    assert_eq!(MathContext::new(0, HalfEven), Err(DecimalError::InvalidPrecision));
    assert_eq!(
        Decimal::ZERO.round(&context(10, HalfEven)),
        Err(DecimalError::InvalidPrecision)
    );
    for result in [
        Decimal::ZERO.add_with_context(Decimal::ZERO, &context(10, HalfEven)),
        Decimal::ZERO.sub_with_context(Decimal::ZERO, &context(10, HalfEven)),
        Decimal::ZERO.mul_with_context(Decimal::ZERO, &context(10, HalfEven)),
        Decimal::ZERO.div_with_context(Decimal::ZERO, &context(10, HalfEven)),
    ] {
        assert_eq!(result, Err(DecimalError::InvalidPrecision));
    }
    let value = decimal(12345, 2);
    assert_eq!(i32::from(value.coefficient()), 12345);
    assert_eq!(value.scale(), 2);
    assert_eq!(value.exact_add(decimal(55, 3)).unwrap().to_string(), "123.505");
    assert_eq!(value.exact_sub(decimal(55, 3)).unwrap().to_string(), "123.395");
    assert_eq!(value.exact_mul(decimal(2, 1)).unwrap().to_string(), "24.69");
    assert_eq!(Decimal::ONE.exact_div(decimal(8, 0)).unwrap().to_string(), "0.125");
    assert_eq!(Decimal::ONE.exact_div(decimal(3, 0)), Err(DecimalError::Inexact));
    assert_eq!(Decimal::ONE.try_div(decimal(3, 0)).unwrap().to_string(), "0.333333333");
    assert_eq!(Decimal::ONE.try_div(Decimal::ZERO), Err(DecimalError::DivisionByZero));
    assert_eq!(
        Decimal::ZERO.exact_div(Decimal::ZERO),
        Err(DecimalError::DivisionByZero)
    );
    assert_eq!(
        decimal(i32::MAX, 0).exact_add(Decimal::ONE),
        Err(DecimalError::CoefficientOverflow)
    );
    assert_eq!(
        decimal(i32::MAX, 0).try_add(Decimal::ONE).unwrap().to_string(),
        "2147483650"
    );
    assert_eq!(decimal(i32::MIN, 0).exact_neg(), Err(DecimalError::CoefficientOverflow));
    assert_eq!(
        decimal(i32::MIN, 0).exact_div(Decimal::NEG_ONE),
        Err(DecimalError::CoefficientOverflow)
    );
    assert_eq!(
        decimal(i32::MIN, 0)
            .div_with_context(Decimal::NEG_ONE, &context(9, HalfEven))
            .unwrap()
            .to_string(),
        "2147483650"
    );
    assert_eq!(
        decimal(1000000001, 0)
            .add_with_context(decimal(-1000000000, 0), &context(1, HalfEven))
            .unwrap(),
        decimal(1, 0)
    );
    assert_eq!(decimal(9999, 1).round(&context(3, HalfEven)).unwrap(), decimal(1, -3));
    assert_eq!(
        decimal(123456, 0).round(&context(4, HalfEven)).unwrap(),
        decimal(1235, -2)
    );
}

#[test]
fn operators_use_uniform_half_even_and_forward_through_compute_ops() {
    use clumsy_compute::ops::{
        BinaryOp,
        Div,
        Policy,
        Rounding,
    };
    type Decimal = BigDecimal<1>;
    for rounding in [Rounding::Ceil, Rounding::Floor] {
        assert_eq!(
            Div(Policy::Full, rounding).scalar(Decimal::ONE, Decimal::TWO),
            Decimal::ONE / Decimal::TWO
        );
    }
    for (lhs, rhs, expected) in [
        (Decimal::ONE, Decimal::TWO, "0.5"),
        (Decimal::ONE, decimal(3, 0), "0.333333333"),
        (Decimal::NEG_ONE, decimal(3, 0), "-0.333333333"),
        (Decimal::ONE, decimal(6, 0), "0.166666667"),
        (decimal(i32::MIN, 0), Decimal::NEG_ONE, "2147483650"),
        (decimal(i32::MAX, 0), Decimal::TEN, "214748365"),
        (decimal(0, 37), decimal(3, 0), "0"),
    ] {
        let result = lhs / rhs;
        assert_eq!(result.to_string(), expected);
        let mut assigned = lhs;
        assigned /= rhs;
        assert_eq!(assigned, result);
        for op in [
            Div::default(),
            Div(Policy::Full, Rounding::Default),
            Div(Policy::Approx, Rounding::Default),
        ] {
            assert_eq!(op.scalar(lhs, rhs), result);
        }
    }
    fn rounded<const N: usize, S: clumsy_compute::DecimalScale>() {
        for coefficient in [BigInteger::<N>::MIN, BigInteger::<N>::MAX] {
            let value = BigDecimal::<N, S>::from(coefficient);
            for result in [
                value + BigDecimal::ZERO,
                BigDecimal::ZERO + value,
                value - BigDecimal::ZERO,
                value * BigDecimal::ONE,
                BigDecimal::ONE * value,
                value / BigDecimal::ONE,
            ] {
                assert_eq!(result, value.round(&BigDecimal::<N, S>::default_context()).unwrap());
            }
            for result in [
                value.exact_add(BigDecimal::ZERO).unwrap(),
                value.exact_mul(BigDecimal::ONE).unwrap(),
                value.exact_div(BigDecimal::ONE).unwrap(),
            ] {
                assert_eq!(result, value);
            }
        }
    }
    rounded::<1, i32>();
    rounded::<4, i64>();
    rounded::<129, i32>();
    let third = BigDecimal::<4, i64>::ONE / BigDecimal::from(BigInteger::from(3u8));
    assert_eq!(third.to_string(), format!("0.{}", "3".repeat(38)));
    let sixth = BigDecimal::<4, i64>::ONE / BigDecimal::from(BigInteger::from(6u8));
    assert_eq!(sixth.to_string(), format!("0.1{}7", "6".repeat(36)));
}

#[test]
fn add_sub_mul_operators_round_half_even_without_wrapping() {
    use clumsy_compute::ops::{
        Add,
        BinaryOp,
        Mul,
        Sub,
    };
    for (lhs, rhs, expected) in [
        (decimal(12345, 2), decimal(55, 3), ["123.505", "123.395", "6.78975"]),
        (
            decimal(i32::MAX, 0),
            decimal(1, 0),
            ["2147483650", "2147483650", "2147483650"],
        ),
        (
            decimal(i32::MIN, 0),
            decimal(-1, 0),
            ["-2147483650", "-2147483650", "2147483650"],
        ),
        (decimal(0, 37), decimal(i32::MIN, 0), ["-2147483650", "2147483650", "0"]),
        (
            decimal(i32::MAX, 0),
            decimal(i32::MAX, 0),
            ["4294967290", "0", "4611686010000000000"],
        ),
        (
            decimal(i32::MAX, 0),
            decimal(i32::MIN, 0),
            ["-1", "4294967300", "-4611686020000000000"],
        ),
        (
            decimal(999999999, 0),
            decimal(1, 0),
            ["1000000000", "999999998", "999999999"],
        ),
        (
            decimal(1000000001, 0),
            decimal(1000000000, 0),
            ["2000000000", "1", "1000000000000000000"],
        ),
    ] {
        let results = [lhs + rhs, lhs - rhs, lhs * rhs];
        let mut assigned = [lhs; 3];
        assigned[0] += rhs;
        assigned[1] -= rhs;
        assigned[2] *= rhs;
        let forwarded = [Add.scalar(lhs, rhs), Sub.scalar(lhs, rhs), Mul.scalar(lhs, rhs)];
        for i in 0..3 {
            assert_eq!(results[i].to_string(), expected[i], "{lhs} op={i} {rhs}");
            assert_eq!(expected[i].parse(), Ok(results[i]), "{lhs} op={i} {rhs}");
            assert_eq!(assigned[i], results[i]);
            assert_eq!(forwarded[i], results[i]);
            if results[i] == BigDecimal::ZERO {
                assert_eq!(results[i].scale(), 0);
            }
        }
    }
    // Exercise both exact alignment and the bounded fractional-tail path.
    for gap in [10, 22, 23, 100, i32::MAX] {
        let tiny = decimal(1, gap);
        for whole in [1, 2, 3, i32::MAX] {
            let positive = decimal(whole, 0);
            let negative = decimal(-whole, 0);
            let expected = positive.round(&BigDecimal::<1>::default_context()).unwrap();
            assert_eq!(positive + tiny, expected);
            assert_eq!(tiny + positive, expected);
            assert_eq!(positive - tiny, expected);
            assert_eq!(tiny - positive, -expected);
            assert_eq!(negative + tiny, -expected);
            assert_eq!(negative - tiny, -expected);
        }
        assert_eq!(decimal(i32::MIN, 0) + tiny, decimal(-214748365, -1));
        assert_eq!(decimal(i32::MIN, 0) - tiny, decimal(-214748365, -1));
    }
}

#[test]
fn operators_keep_zero_divisor_and_range_failures_explicit() {
    use std::panic::{
        AssertUnwindSafe,
        catch_unwind,
    };
    type Decimal = BigDecimal<1>;
    for (lhs, rhs) in [
        (Decimal::ONE, Decimal::ZERO),
        (Decimal::ZERO, Decimal::ZERO),
        (decimal(1, i32::MIN), decimal(1, i32::MAX)),
        (decimal(1, i32::MAX), decimal(3, 0)),
        (decimal(i32::MAX, i32::MIN), decimal(1, 1)),
    ] {
        assert!(catch_unwind(|| lhs / rhs).is_err());
        let mut value = lhs;
        assert!(catch_unwind(AssertUnwindSafe(|| value /= rhs)).is_err());
        assert_eq!(value, lhs);
    }
    let large = BigDecimal::<1, i64>::from_parts(BigInteger::ONE, i64::MIN);
    let tiny = BigDecimal::<1, i64>::from_parts(BigInteger::ONE, i64::MAX);
    assert!(catch_unwind(|| large / tiny).is_err());
    assert!(catch_unwind(|| large * large).is_err());
    assert!(catch_unwind(|| tiny * tiny).is_err());
    let large = decimal(i32::MAX, i32::MIN);
    assert!(catch_unwind(|| large + large).is_err());
    assert!(catch_unwind(|| decimal(i32::MIN, i32::MIN) - large).is_err());
    for (lhs, rhs) in [(large, Decimal::TEN), (decimal(1, i32::MAX), decimal(1, 1))] {
        assert!(catch_unwind(|| lhs * rhs).is_err());
    }
    let mut assigned = large;
    assert!(catch_unwind(AssertUnwindSafe(|| assigned += large)).is_err());
    assert_eq!(assigned, large);
    assert!(catch_unwind(AssertUnwindSafe(|| assigned -= large.exact_neg().unwrap())).is_err());
    assert_eq!(assigned, large);
    assert!(catch_unwind(AssertUnwindSafe(|| assigned *= Decimal::TEN)).is_err());
    assert_eq!(assigned, large);
}

#[test]
fn rounding_modes_ties_and_explicit_fractional_places() {
    for (input, expected) in [
        (125, [12, 13, 12, 12, 13, 13, 12]),
        (-125, [-12, -13, -12, -12, -13, -12, -13]),
        (135, [14, 14, 13, 13, 14, 14, 13]),
        (-135, [-14, -14, -13, -13, -14, -13, -14]),
    ] {
        for (mode, expected) in MODES[..7].iter().zip(expected) {
            let rounded = decimal(input, 2).rescale(1, *mode).unwrap();
            assert_eq!(i32::from(rounded.coefficient()), expected, "{input} {mode:?}");
            assert_eq!(rounded.scale(), 1);
        }
        assert_eq!(decimal(input, 2).exact_rescale(1), Err(DecimalError::Inexact));
    }
    assert_eq!(decimal(123, 2).exact_rescale(4).unwrap().coefficient().limbs, [12300]);
    assert_eq!(decimal(12300, 4).exact_rescale(2).unwrap(), decimal(123, 2));
    assert_eq!(
        decimal(i32::MAX, 0).exact_rescale(1),
        Err(DecimalError::CoefficientOverflow)
    );
    assert_eq!(decimal(1, i32::MAX).rescale(i32::MIN, HalfEven).unwrap(), decimal(0, 0));
    assert_eq!(
        decimal(-1, i32::MAX).rescale(i32::MIN, TowardNegative).unwrap(),
        decimal(-1, i32::MIN)
    );
    assert_eq!(decimal(1, i32::MAX).exact_rescale(i32::MIN), Err(DecimalError::Inexact));
    assert_eq!(
        decimal(1, i32::MIN).exact_rescale(i32::MAX),
        Err(DecimalError::CoefficientOverflow)
    );
    let zero = decimal(0, i32::MIN).exact_rescale(i32::MAX).unwrap();
    assert_eq!(zero.scale(), i32::MAX);
    // Tiny opposite/same-sign tails break exact midpoint ties in either direction.
    for (whole, tiny, expected) in [(25, 1, 30), (25, -1, 20), (15, -1, 10), (-25, 1, -20), (-25, -1, -30)] {
        assert_eq!(
            decimal(whole, 0)
                .add_with_context(decimal(tiny, 100), &context(1, HalfEven))
                .unwrap(),
            decimal(expected, 0)
        );
    }
}

// Independent native-rational oracle: keep the numerator/denominator exact, then
// locate a p-digit quotient and round from the full remainder (no bigint code).
fn rational(
    mut numerator: i128,
    mut denominator: i128,
    precision: u32,
    mode: RoundingMode,
) -> Result<(i128, i32), DecimalError> {
    if denominator == 0 {
        return Err(DecimalError::DivisionByZero);
    }
    if numerator == 0 {
        return Ok((0, 0));
    }
    let negative = (numerator < 0) != (denominator < 0);
    numerator = numerator.abs();
    denominator = denominator.abs();
    let upper = 10i128.pow(precision);
    let lower = upper / 10;
    let mut scale = 0;
    while numerator / denominator >= upper {
        denominator *= 10;
        scale -= 1;
    }
    while numerator / denominator < lower {
        numerator *= 10;
        scale += 1;
    }
    let mut quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if remainder != 0 {
        let twice = 2 * remainder;
        let increment = match mode {
            Unnecessary => return Err(DecimalError::Inexact),
            TowardZero => false,
            AwayFromZero => true,
            TowardPositive => !negative,
            TowardNegative => negative,
            HalfUp => twice >= denominator,
            HalfDown => twice > denominator,
            HalfEven => twice > denominator || (twice == denominator && quotient % 2 != 0),
        };
        quotient += i128::from(increment);
    }
    while quotient % 10 == 0 {
        quotient /= 10;
        scale -= 1;
    }
    Ok((if negative { -quotient } else { quotient }, scale))
}
fn ratio(coefficient: i32, scale: i32) -> (i128, i128) {
    if scale >= 0 {
        (coefficient as i128, 10i128.pow(scale as u32))
    } else {
        (coefficient as i128 * 10i128.pow((-scale) as u32), 1)
    }
}

#[test]
fn context_operations_and_default_operators_match_native_rational_reference() {
    let values = [
        i32::MIN,
        -999999999,
        -250000005,
        -101,
        -1,
        0,
        1,
        101,
        250000005,
        999999999,
        i32::MAX,
    ];
    for i in 0..84 {
        let a = values[i % values.len()];
        let b = values[(i * 7 + 3) % values.len()];
        let sa = i as i32 % 7 - 3;
        let sb = (i as i32 * 3) % 7 - 3;
        let precision = [1, 4, 9][i % 3];
        let (an, ad) = ratio(a, sa);
        let (bn, bd) = ratio(b, sb);
        let lhs = decimal(a, sa);
        let rhs = decimal(b, sb);
        let cases = [
            (Some(lhs + rhs), an * bd + bn * ad, ad * bd),
            (Some(lhs - rhs), an * bd - bn * ad, ad * bd),
            (Some(lhs * rhs), an * bn, ad * bd),
            ((b != 0).then(|| lhs / rhs), an * bd, ad * bn),
        ];
        for (operation, (actual, n, d)) in cases.into_iter().enumerate() {
            let Some(actual) = actual else {
                continue;
            };
            let expected = rational(n, d, 9, HalfEven).unwrap();
            assert_eq!(
                (i128::from(actual.coefficient()), actual.scale()),
                expected,
                "{a}e-({sa}), {b}e-({sb}), op={operation}"
            );
        }
        for mode in MODES {
            let ctx = context(precision, mode);
            assert_eq!(lhs.cmp(&rhs), (an * bd).cmp(&(bn * ad)));
            let cases = [
                (lhs.add_with_context(rhs, &ctx), an * bd + bn * ad, ad * bd),
                (lhs.sub_with_context(rhs, &ctx), an * bd - bn * ad, ad * bd),
                (lhs.mul_with_context(rhs, &ctx), an * bn, ad * bd),
                (lhs.div_with_context(rhs, &ctx), an * bd, ad * bn),
            ];
            for (operation, (actual, n, d)) in cases.into_iter().enumerate() {
                let actual = actual.map(|x| (i128::from(x.coefficient()), x.scale()));
                assert_eq!(
                    actual,
                    rational(n, d, precision, mode),
                    "{a}e-({sa}), {b}e-({sb}), p={precision}, {mode:?}, op={operation}"
                );
            }
        }
    }
}

#[test]
fn scale_extremes_do_not_expand_work_or_wrap_intermediates() {
    fn check<S: clumsy_compute::DecimalScale>(min: S, max: S, zero: S, one: S, minus_one: S, min_plus_one: S) {
        let d = |coefficient, scale| BigDecimal::<1, S>::from_parts(BigInteger::from(coefficient), scale);
        let large = d(1i32, min);
        let tiny = d(1, max);
        assert!(large > tiny);
        assert!(d(-1, min) < d(-1, max));
        assert_eq!(large.add_with_context(tiny, &context(1, HalfEven)).unwrap(), large);
        assert_eq!(
            large.add_with_context(tiny, &context(1, AwayFromZero)).unwrap(),
            d(2, min)
        );
        assert_eq!(
            large.sub_with_context(tiny, &context(1, TowardZero)).unwrap(),
            d(9, min_plus_one)
        );
        assert_eq!(large.sub_with_context(tiny, &context(1, HalfEven)).unwrap(), large);
        assert_eq!(large.exact_add(tiny), Err(DecimalError::CoefficientOverflow));
        assert_eq!(
            large.add_with_context(tiny, &context(1, Unnecessary)),
            Err(DecimalError::Inexact)
        );
        assert_eq!(large + tiny, large);
        assert_eq!(large - large, d(0, zero));
        assert_eq!(tiny + tiny, d(2, max));
        assert_eq!(d(0, max) * large, d(0, zero));
        // Intermediate scales overflow, but the final exact coefficient/scale fits.
        assert_eq!(d(10, max).exact_mul(d(1, one)).unwrap(), d(1, max));
        assert_eq!(d(10, max) * d(1, one), d(1, max));
        assert_eq!(d(2000000001, max) * d(2, one), d(400000000, max));
        assert_eq!(
            d(12, max).mul_with_context(d(1, one), &context(1, HalfEven)).unwrap(),
            d(1, max)
        );
        assert_eq!(d(1, min).exact_mul(d(1, minus_one)).unwrap(), d(10, min));
        assert_eq!(d(1, min) * d(1, minus_one), d(10, min));
        assert_eq!(
            d(1, min).mul_with_context(d(1, minus_one), &context(1, HalfEven)),
            Err(DecimalError::ScaleOverflow)
        );
        assert_eq!(d(1, max).exact_mul(d(1, one)), Err(DecimalError::ScaleOverflow));
        // The zeros that would bring the scale up to its floor do not fit the
        // coefficient: the value is outside the scale range, not too wide.
        assert_eq!(
            d(1_000_000_001, min).exact_mul(d(1, minus_one)),
            Err(DecimalError::ScaleOverflow)
        );
        // This product is too wide before any zero is restored.
        assert_eq!(
            d(1_999_999_999, min).exact_mul(d(3, minus_one)),
            Err(DecimalError::CoefficientOverflow)
        );
        assert_eq!(d(1, max).exact_div(d(10, one)).unwrap(), d(1, max));
        assert_eq!(d(1, max) / d(10, one), d(1, max));
        assert_eq!(large / d(1, zero), large);
        assert_eq!(tiny / d(1, zero), tiny);
        assert_eq!(large / d(1, one), d(10, min));
        assert_eq!(large / large, d(1, zero));
        assert_eq!(tiny.rescale(min, HalfEven).unwrap(), d(0, min));
        assert_eq!(large.exact_div(large).unwrap(), d(1, zero));
        assert_eq!(d(0, min), d(0, max));
    }
    check(i32::MIN, i32::MAX, 0i32, 1, -1, i32::MIN + 1);
    check(i64::MIN, i64::MAX, 0i64, 1, -1, i64::MIN + 1);
}

#[test]
fn numeric_comparison_and_exact_formatting() {
    assert_eq!(decimal(100, 2), decimal(1, 0));
    assert_eq!(decimal(123, -2), decimal(12300, 0));
    assert!(decimal(-124, 0) < decimal(-123, 0));
    assert!(decimal(0, i32::MAX) < decimal(1, i32::MAX));
    assert_eq!(decimal(-12345, 2).to_string(), "-123.45");
    assert_eq!(decimal(123, 5).to_string(), "0.00123");
    assert_eq!(decimal(123, -3).to_string(), "123000");
    assert_eq!(format!("{:+010}", decimal(12345, 2)), "+000123.45");
    assert_eq!(format!("{:é^10}", decimal(-123, 1)), "éé-12.3ééé");
    assert_eq!(format!("{:.1}", decimal(12345, 2)), "123.45");
    assert_eq!(format!("{:e}", decimal(12345, 2)), "1.2345e2");
    assert_eq!(format!("{:E}", decimal(-123, 5)), "-1.23E-3");
    let largest_scale = BigDecimal::<1, i64>::from_parts(BigInteger::ONE, i64::MIN);
    assert_eq!(format!("{:e}", largest_scale), "1e9223372036854775808");
    let smallest_scale = BigDecimal::<1, i64>::from_parts(BigInteger::NEG_ONE, i64::MAX);
    assert_eq!(format!("{:e}", smallest_scale), "-1e-9223372036854775807");
    assert_eq!(decimal(0, i32::MAX).to_string(), "0");
}

#[test]
fn plain_text_is_exact_or_rejected() {
    use clumsy_compute::ParseDecimalError::{
        Range,
        Syntax,
    };
    type I = BigInteger<1>;
    type D = BigDecimal<1, i64>;

    for text in ["", "+", "-", " 1", "1e3", "1_0", "１２", "--1"] {
        assert_eq!(text.parse::<D>(), Err(Syntax), "{text}");
        assert_eq!(text.parse::<I>(), Err(Syntax), "{text}");
    }
    for text in [".", "1.2.3"] {
        assert_eq!(text.parse::<D>(), Err(Syntax));
    }
    assert_eq!("1.0".parse::<I>(), Err(Syntax));
    assert_eq!("+00042".parse::<I>(), Ok(I::from(42)));
    for text in ["2147483648", "-2147483649", "4294967296", "10000000001"] {
        assert_eq!(text.parse::<I>(), Err(Range));
        assert_eq!(text.parse::<D>(), Err(Range));
    }
    assert_eq!("2147483650".parse::<I>(), Err(Range));
    assert_eq!("-0.000".parse::<D>(), Ok(D::ZERO));
    assert_eq!("+.0012300".parse::<D>().unwrap().to_string(), "0.0012300");
    assert_eq!("2147483647.".parse::<D>().unwrap().coefficient(), I::MAX);
    assert_eq!("-2147483648.0".parse::<D>().unwrap().coefficient(), I::MIN);
    let wide = D::from_parts(I::MIN, -50);
    assert_eq!(wide.to_string().parse(), Ok(wide));
}

#[test]
fn wide_operations_match_independent_decimal_reference() {
    // Python decimal reference, using these exact integers and per-row context.
    // A = 2^254 + 2^137 + 123456789; B = -(2^200 - 2^65 + 987654321).
    let a = BigDecimal::<8>::from_parts(
        BigInteger {
            limbs: [123456789, 0, 0, 0, 512, 0, 0, 1073741824],
        },
        37,
    );
    let b = BigDecimal::<8>::from_parts(
        -BigInteger {
            limbs: [987654321, 0, 4294967294, 4294967295, 4294967295, 4294967295, 255, 0],
        },
        -8,
    );
    // Default half-even at 76 digits, independently generated with Python decimal.
    for (result, coefficient, scale) in [
        (
            a + b,
            "-160693804425899027554196209231221458021283705143875365760029302286245793197",
            6,
        ),
        (
            a - b,
            "160693804425899027554196209237011062483149514915053915010463697713754206803",
            6,
        ),
        (
            a * b,
            "-4651767835491884099515672370483229047860007186269595031329377852099727615839",
            -32,
        ),
    ] {
        assert_eq!(result.coefficient().to_string(), coefficient);
        assert_eq!(result.scale(), scale);
    }
    for (op, precision, mode, coefficient, scale) in [
        (
            '+',
            76,
            HalfEven,
            "-160693804425899027554196209231221458021283705143875365760029302286245793197",
            6,
        ),
        (
            '-',
            76,
            HalfEven,
            "160693804425899027554196209237011062483149514915053915010463697713754206803",
            6,
        ),
        (
            '*',
            76,
            HalfEven,
            "-4651767835491884099515672370483229047860007186269595031329377852099727615839",
            -32,
        ),
        (
            '/',
            76,
            HalfEven,
            "-1801439850948198400000000000000000010842063083885670884259484938278086189228",
            104,
        ),
        ('*', 38, HalfUp, "-46517678354918840995156723704832290479", -70),
        ('/', 38, TowardZero, "-18014398509481984000000000000000000108", 66),
        ('/', 1, TowardNegative, "-2", 29),
    ] {
        let context = context(precision, mode);
        let result = match op {
            '+' => a.add_with_context(b, &context),
            '-' => a.sub_with_context(b, &context),
            '*' => a.mul_with_context(b, &context),
            '/' => a.div_with_context(b, &context),
            _ => unreachable!(),
        }
        .unwrap();
        assert_eq!(result.coefficient().to_string(), coefficient, "{op}, p={precision}");
        assert_eq!(result.scale(), scale, "{op}, p={precision}");
    }
}

#[test]
fn arbitrary_limb_count_keeps_all_product_digits_before_rounding() {
    let one = BigInteger::<129>::ONE;
    let mut power = one;
    for _ in 0..200 {
        power = power * BigInteger::from(1000u32);
    }
    let a = BigDecimal::<129>::from(power + one);
    let product = a.exact_mul(a).unwrap();
    assert_eq!(a * a, product);
    assert_eq!(
        product.to_string(),
        format!("1{}2{}1", "0".repeat(599), "0".repeat(599))
    );
    let rounded = a.mul_with_context(a, &context(1000, HalfEven)).unwrap();
    assert_eq!(rounded.coefficient().to_string(), format!("1{}2", "0".repeat(599)));
    assert_eq!(rounded.scale(), -600);
    let rounded = a.mul_with_context(a, &context(600, HalfEven)).unwrap();
    assert_eq!(rounded.coefficient().to_string(), "1");
    assert_eq!(rounded.scale(), -1200);
}

#[test]
fn default_unary_rounding_ties_carries_and_sticky_tails() {
    use clumsy_compute::ops::{
        Abs,
        Identity,
        Neg,
        UnaryOp,
    };
    for (coefficient, expected) in [
        (1234567845, 123456784),
        (1234567855, 123456786),
        (i32::MAX, 214748365),
        (i32::MIN, -214748365),
    ] {
        let value = decimal(coefficient, 0);
        let rounded = decimal(expected, -1);
        assert_eq!(value + BigDecimal::ZERO, rounded);
        assert_eq!(-value, rounded.exact_neg().unwrap());
        assert_eq!(Neg.scalar(value), -value);
        assert_eq!(value.abs(), decimal(expected.abs(), -1));
        assert_eq!(Abs.scalar(value), value.abs());
        assert_eq!(Identity.scalar(value).coefficient(), value.coefficient());
        assert_eq!(-(-value), rounded);
    }
    assert_eq!(decimal(999999999, 8) + decimal(5, 9), decimal(1, -1));
    for sign in [-1, 1] {
        let tie = decimal(sign * 1234567845, 0);
        assert_eq!(tie + decimal(sign, 100), decimal(sign * 123456785, -1));
        assert_eq!(tie - decimal(sign, 100), decimal(sign * 123456784, -1));
    }
    assert_eq!(BigDecimal::<16>::default_context(), context(153, HalfEven));
    let tiny = BigDecimal::<16>::from_parts(BigInteger::ONE, 100);
    assert_eq!((BigDecimal::ONE + tiny) - BigDecimal::ONE, tiny);
}

#[path = "support/big_decimal_fixtures.rs"]
mod fixtures;

fn decimal_default_operators_match_reference<const N: usize>() {
    use clumsy_compute::ops::{
        Cube,
        Sqr,
        UnaryOp,
    };
    let cases = fixtures::cases::<N>();
    for (index, case) in cases.iter().enumerate() {
        assert_eq!(case.a.cmp(&case.b), case.comparison.cmp(&0), "comparison case={index}");
        let results = [
            case.a + case.b,
            case.a - case.b,
            case.a * case.b,
            case.a / case.b,
            -case.a,
            case.a.abs(),
            Sqr.scalar(case.a),
            Cube.scalar(case.a),
        ];
        for (operation, (actual, expected)) in results.into_iter().zip(case.expected).enumerate() {
            assert_eq!(actual, expected, "case={index} operation={operation}");
            fixtures::assert_parts(actual, expected);
        }
    }
    println!(
        "DECIMAL{}_MPFR_REFERENCE_PASS cases={} results={}",
        32 * (N + 1),
        cases.len(),
        cases.len() * 8
    );
}

#[test]
fn explicit_unary_context_rounds_the_result_sign_and_rejects_invalid_precision() {
    for sign in [-1, 1] {
        let value = decimal(sign * 125, 2);
        let negated = if sign > 0 {
            [-12, -13, -12, -12, -13, -12, -13]
        } else {
            [12, 13, 12, 12, 13, 13, 12]
        };
        let absolute = [12, 13, 12, 12, 13, 13, 12];
        for (index, mode) in MODES[..7].iter().enumerate() {
            let ctx = context(2, *mode);
            assert_eq!(
                value.neg_with_context(&ctx).unwrap(),
                decimal(negated[index], 1),
                "{sign} {mode:?}"
            );
            assert_eq!(
                value.abs_with_context(&ctx).unwrap(),
                decimal(absolute[index], 1),
                "{sign} {mode:?}"
            );
        }
        assert_eq!(
            value.neg_with_context(&context(2, Unnecessary)),
            Err(DecimalError::Inexact)
        );
        assert_eq!(
            value.abs_with_context(&context(2, Unnecessary)),
            Err(DecimalError::Inexact)
        );
        assert_eq!(
            value.neg_with_context(&context(10, HalfEven)),
            Err(DecimalError::InvalidPrecision)
        );
        assert_eq!(
            value.abs_with_context(&context(10, HalfEven)),
            Err(DecimalError::InvalidPrecision)
        );
    }
}

#[test]
fn decimal128_default_operators_match_mpfr_enclosed_rational_reference() {
    decimal_default_operators_match_reference::<3>();
}
#[test]
fn decimal512_default_operators_match_mpfr_enclosed_rational_reference() {
    decimal_default_operators_match_reference::<15>();
}
