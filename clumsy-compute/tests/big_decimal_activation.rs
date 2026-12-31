use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalElementary,
    DecimalError,
    MathContext,
    RoundingMode,
    ops::GeluVariant,
};

fn value<const N: usize>(parts: &serde_json::Value) -> BigDecimal<N> {
    BigDecimal::from_parts(
        parts[0].as_str().unwrap().parse().unwrap(),
        parts[1].as_i64().unwrap().try_into().unwrap(),
    )
}

#[test]
fn mpfr_rounding() {
    fn check<const N: usize>(cases: &serde_json::Value)
    where
        BigDecimal<N>: DecimalElementary,
    {
        let alpha = value::<N>(&cases["alpha"]);
        let evaluate = |case: &serde_json::Value, context: &MathContext| {
            let x = value::<N>(&case[1]);
            match case[0].as_str().unwrap() {
                "sigmoid" => x.sigmoid_with_context(context),
                "silu" => x.silu_with_context(context),
                "elu" => x.elu_with_context(alpha, context),
                "erf" => x.erf_with_context(context),
                "normcdf" => x.normcdf_with_context(context),
                "full" => x.gelu_with_context(GeluVariant::Full, context),
                "quick" => x.gelu_with_context(GeluVariant::Quick, context),
                "tanh" => x.gelu_with_context(GeluVariant::Tanh, context),
                _ => panic!("unknown operation: {case}"),
            }
        };
        for row in cases["rows"].as_array().unwrap() {
            assert_eq!(
                evaluate(row, &BigDecimal::<N>::default_context()),
                Ok(value(&row[2])),
                "{row}"
            );
        }
        for row in cases["directed"].as_array().unwrap() {
            use RoundingMode::*;
            let mode = [
                HalfEven,
                HalfUp,
                HalfDown,
                TowardNegative,
                TowardPositive,
                TowardZero,
                AwayFromZero,
            ]
            .into_iter()
            .find(|mode| format!("{mode:?}") == row[2])
            .unwrap();
            assert_eq!(
                evaluate(row, &MathContext::new(7, mode).unwrap()),
                Ok(value(&row[3])),
                "{row}"
            );
        }
    }
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/big_decimal_activation.json")).unwrap();
    check::<3>(&fixture["3"]);
    check::<15>(&fixture["15"]);
}

#[test]
fn exact_values_and_extreme_scales() {
    fn check<const N: usize>()
    where
        BigDecimal<N>: DecimalElementary,
    {
        let d = |s: &str| s.parse::<BigDecimal<N>>().unwrap();
        let exact = MathContext::new(BigDecimal::<N>::max_precision(), RoundingMode::Unnecessary).unwrap();
        let up = MathContext::new(2, RoundingMode::TowardPositive).unwrap();
        let down = MathContext::new(2, RoundingMode::TowardNegative).unwrap();
        let zero = d("0");
        let half = d("0.5");
        let tiny = BigDecimal::from_parts(BigInteger::ONE, i32::MAX);
        let huge = BigDecimal::from_parts(BigInteger::ONE, i32::MIN);
        assert_eq!(zero.sigmoid_with_context(&exact), Ok(half));
        assert_eq!(zero.normcdf_with_context(&exact), Ok(half));
        assert_eq!(zero.erf_with_context(&exact), Ok(zero));
        assert_eq!(zero.silu_with_context(&exact), Ok(zero));
        assert_eq!(huge.elu_with_context(-huge, &exact), Ok(huge));
        assert_eq!((-huge).elu_with_context(zero, &exact), Ok(zero));
        assert_eq!((-huge).elu_with_context(half, &up), Ok(d("-0.49")));
        assert_eq!(half.normcdf_with_context(&exact), Err(DecimalError::Inexact));
        assert_eq!(huge.erf_with_context(&down), Ok(d("0.99")));
        assert_eq!((-huge).erf_with_context(&up), Ok(d("-0.99")));
        assert_eq!(huge.normcdf_with_context(&down), Ok(d("0.99")));
        assert_eq!(tiny.sigmoid_with_context(&up), Ok(d("0.51")));
        assert_eq!((-tiny).normcdf_with_context(&down), Ok(d("0.49")));
        assert_eq!((-huge).normcdf_with_context(&down), Err(DecimalError::ScaleOverflow));
        assert_eq!((-huge).sigmoid_with_context(&up), Err(DecimalError::ScaleOverflow));
        for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
            assert_eq!(zero.gelu_with_context(variant, &exact), Ok(zero));
            assert_eq!(
                huge.gelu_with_context(variant, &BigDecimal::<N>::default_context()),
                Ok(huge)
            );
        }
    }
    check::<3>();
    check::<15>();
}
