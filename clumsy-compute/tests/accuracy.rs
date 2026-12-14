#![cfg(feature = "alloc")]
use clumsy_compute::{
    BF16,
    CastImpl,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F16,
    FloatConstants,
    accuracy::{
        LengthMismatch,
        UlpPercentiles,
        ulp_report,
    },
};

#[test]
fn bf16_distribution_uses_reference_spacing() {
    let actual = [0u16, 1, 2, 3, 5, 9, 17, 33, 0].map(|offset| BF16::from_bits(0x3f80 + offset));
    let reference = [BF16::ONE; 9];
    let report = ulp_report(&actual, &reference).unwrap();
    assert_eq!(
        (
            report.count,
            report.finite_pairs,
            report.nan_pairs,
            report.infinite_pairs
        ),
        (9, 9, 0, 0)
    );
    assert_eq!(report.buckets, [2, 1, 1, 1, 1, 1, 1, 1]);
    assert_eq!(
        report.percentiles,
        Some(UlpPercentiles {
            p50: 3.0,
            p90: 33.0,
            p95: 33.0,
            p99: 33.0
        })
    );
    let worst = report.worst.unwrap();
    assert_eq!(
        (worst.index, worst.actual, worst.reference, worst.ulps),
        (7, 1.2578125, 1.0, 33.0)
    );
    assert_eq!(worst.absolute_error, 33.0 / 128.0);
    assert_eq!(report.max_absolute_error, Some(worst.absolute_error));
    assert!((report.rmse.unwrap() - (1498.0f64 / 9.0).sqrt() / 128.0).abs() < 1e-15);
    assert_eq!(actual[7].to_bits(), 0x3fa1);

    #[expect(
        clippy::excessive_precision,
        reason = "full decimal spellings document the exact BF16 reference values"
    )]
    let reference = [BF16::from_f32(0.06005859375), BF16::from_f32(-0.000010609626770019531)];
    #[expect(
        clippy::excessive_precision,
        reason = "full decimal spellings document the exact BF16 test values"
    )]
    let actual = [BF16::from_f32(0.060302734375), BF16::from_f32(-0.0003681182861328125)];
    let report = ulp_report(&actual, &reference).unwrap();
    assert_eq!(report.buckets, [0, 1, 0, 0, 0, 0, 0, 1]);
    assert_eq!(report.worst.unwrap().ulps, 5998.0);
    assert_eq!(report.worst.unwrap().absolute_error, 0.00035750865936279297);
}

#[test]
fn formats_cover_exponent_boundaries_subnormals_and_signed_zero() {
    fn check<T: FloatConstants + CastImpl<f64>>()
    where
        f64: CastImpl<T>,
    {
        let epsilon: f64 = T::EPSILON.cast_into();
        let minimum: f64 = T::MIN_SUBNORMAL.cast_into();
        let normal: f64 = T::MIN_POSITIVE.cast_into();
        for (actual, reference, expected) in [
            (1.0 + epsilon, 1.0, 1.0),
            (-1.0 - epsilon, -1.0, 1.0),
            (2.0 - epsilon, 2.0, 0.5),
            (2.0, 2.0 - epsilon, 1.0),
            (minimum, 0.0, 1.0),
            (minimum, -minimum, 2.0),
            (normal, normal - minimum, 1.0),
            (-0.0, 0.0, 0.0),
        ] {
            let report = ulp_report::<T>(&[actual.cast_into()], &[reference.cast_into()]).unwrap();
            assert_eq!(
                report.worst.unwrap().ulps,
                expected,
                "{:?}: {actual} vs {reference}",
                T::DTYPE
            );
            assert_eq!(report.percentiles.unwrap().p99, expected);
        }
    }
    check::<BF16>();
    check::<F16>();
    check::<f32>();
    check::<f64>();
    check::<F8E4M3FN>();
    check::<F8E5M2>();
    check::<F4E2M1FN>();
}

#[test]
fn lengths_empty_inputs_and_nonfinite_pairs_are_explicit() {
    assert_eq!(
        ulp_report(&[1f32], &[]),
        Err(LengthMismatch {
            actual: 1,
            reference: 0
        })
    );
    let empty = ulp_report::<f32>(&[], &[]).unwrap();
    assert_eq!(empty.count, 0);
    assert_eq!(empty.buckets, [0; 8]);
    assert_eq!(
        (empty.percentiles, empty.worst, empty.max_absolute_error, empty.rmse),
        (None, None, None, None)
    );
    let actual = [f32::NAN, 1.0, f32::INFINITY, f32::NEG_INFINITY, 0.0, 1.0];
    let reference = [
        f32::INFINITY,
        f32::NAN,
        f32::INFINITY,
        f32::INFINITY,
        -0.0,
        1.0 + f32::EPSILON,
    ];
    let report = ulp_report(&actual, &reference).unwrap();
    assert_eq!(
        (
            report.count,
            report.finite_pairs,
            report.nan_pairs,
            report.infinite_pairs
        ),
        (6, 2, 2, 2)
    );
    assert_eq!(report.buckets, [1, 1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(report.worst.unwrap().index, 5);
    let invalid = ulp_report(&actual[..4], &reference[..4]).unwrap();
    assert_eq!(invalid.finite_pairs, 0);
    assert_eq!(
        (
            invalid.percentiles,
            invalid.worst,
            invalid.max_absolute_error,
            invalid.rmse
        ),
        (None, None, None, None)
    );
}

#[test]
fn f64_statistics_do_not_silently_lose_extreme_errors() {
    for value in [1e200, 1e-200] {
        let report = ulp_report(&[value, 0.0], &[0.0f64; 2]).unwrap();
        assert!((report.rmse.unwrap() / value - 0.5f64.sqrt()).abs() < 1e-15);
    }
    let report = ulp_report(&[f64::MAX, 0.0], &[0.0f64; 2]).unwrap();
    assert_eq!(report.finite_pairs, 2);
    assert_eq!(report.infinite_pairs, 0);
    assert_eq!(report.worst.unwrap().ulps, f64::INFINITY);
    assert!(report.rmse.unwrap().is_finite());
    let report = ulp_report(&[f64::MAX; 2], &[-f64::MAX; 2]).unwrap();
    assert_eq!(report.max_absolute_error, Some(f64::INFINITY));
    assert_eq!(report.rmse, Some(f64::INFINITY));
    assert!(report.worst.unwrap().ulps.is_finite());
    assert_eq!(report.worst.unwrap().index, 0);
}
