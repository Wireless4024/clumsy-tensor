use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalElementary,
    DecimalError,
    MathContext,
    RoundingMode::{
        self,
        *,
    },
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
        for row in cases.as_array().unwrap() {
            let base = value::<N>(&row[0]);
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
            .find(|mode| format!("{mode:?}") == row[3])
            .unwrap();
            let context = MathContext::new(row[2].as_u64().unwrap() as u32, mode).unwrap();
            let actual = if row[1].is_null() {
                base.asin_with_context(&context)
            } else {
                base.powf_with_context(value(&row[1]), &context)
            };
            assert_eq!(actual, Ok(value(&row[4])), "{row}");
        }
    }
    let fixture: serde_json::Value = serde_json::from_str(include_str!("fixtures/big_decimal_power.json")).unwrap();
    check::<3>(&fixture["3"]);
    check::<15>(&fixture["15"]);
}

#[test]
fn exact_powers_and_boundaries() {
    fn check<const N: usize>()
    where
        BigDecimal<N>: DecimalElementary,
    {
        let d = |s: &str| s.parse::<BigDecimal<N>>().unwrap();
        let exact = MathContext::new(BigDecimal::<N>::max_precision(), Unnecessary).unwrap();
        for (base, exponent, expected) in [
            ("0", "0", "1"),
            ("0", "0.1", "0"),
            ("-2", "-3.00", "-0.125"),
            ("-2", "4", "16"),
            ("32", "-0.2", "0.5"),
            ("0.00032", "0.4", "0.04"),
            ("1024", "0.1", "2"),
            ("81", "1.25", "243"),
            ("1.5625", "0.5", "1.25"),
        ] {
            assert_eq!(
                d(base).powf_with_context(d(exponent), &exact),
                Ok(d(expected)),
                "{base}^{exponent}"
            );
        }
        let round = |mode: RoundingMode| MathContext::new(2, mode).unwrap();
        for (mode, expected) in [(HalfEven, "1.2"), (HalfUp, "1.3"), (HalfDown, "1.2")] {
            assert_eq!(d("1.5625").powf_with_context(d("0.5"), &round(mode)), Ok(d(expected)));
        }
        assert_eq!(
            d("-0.5").powf_with_context(d("3"), &round(TowardNegative)),
            Ok(d("-0.13"))
        );
        assert_eq!(d("2").powf_with_context(d("0.5"), &exact), Err(DecimalError::Inexact));
        assert_eq!(
            d("0").powf_with_context(d("-1"), &exact),
            Err(DecimalError::DivisionByZero)
        );
        assert_eq!(d("-1").powf_with_context(d("0.2"), &exact), Err(DecimalError::Domain));
        assert_eq!(d("-1.01").asin_with_context(&exact), Err(DecimalError::Domain));
        assert_eq!(d("0").asin_with_context(&exact), Ok(d("0")));
        assert_eq!(d("1").asin_with_context(&exact), Err(DecimalError::Inexact));
        let tiny = BigDecimal::from_parts(BigInteger::ONE, i32::MAX);
        let huge = BigDecimal::from_parts(BigInteger::ONE, i32::MIN);
        assert_eq!(tiny.asin(), tiny);
        assert_eq!(d("-1").powf(huge), d("1"));
        assert_eq!(
            huge.powf(d("0.5")),
            BigDecimal::from_parts(BigInteger::ONE, i32::MIN / 2)
        );
        assert_eq!(
            d("2").powf_with_context(huge, &round(HalfEven)),
            Err(DecimalError::ScaleOverflow)
        );
        assert_eq!(d("2").powf_with_context(tiny, &round(TowardPositive)), Ok(d("1.1")));
    }
    check::<3>();
    check::<15>();
}
