#[path = "support/numerics.rs"]
mod numerics;

use clumsy_nn::{
    DType,
    Device,
    Result,
    Tensor,
};
use numerics::{
    Budget,
    compare_values,
};

#[test]
fn bf16_rounding_and_small_cancellation_are_accepted() -> Result<()> {
    let expected = vec![1.0; 1024];
    let mut actual = expected.clone();
    actual[0] = 1.0078125;
    actual[1] = 0.99609375;
    actual[2] = 1.015625;
    let result = compare_values(DType::BF16, &actual, &expected)?;
    assert!(result.passed(), "{result}");
    let result = compare_values(DType::BF16, &[1.0, -1.0, 1.0 / 8192.0], &[1.0, -1.0, 0.0])?;
    assert!(result.passed(), "{result}");
    Ok(())
}

#[test]
fn bf16_global_drift_and_local_corruption_are_separate_failures() -> Result<()> {
    let expected = vec![1.0; 1024];
    let drift = compare_values(DType::BF16, &[1.015625; 1024], &expected)?;
    assert_eq!(drift.outside, 0);
    assert!(
        !drift.passed(),
        "global drift must not disappear behind an element count"
    );
    let mut actual = expected.clone();
    actual[513] = 1.125;
    let spike = compare_values(DType::BF16, &actual, &expected)?;
    assert!(spike.relative_l2 < 0.01);
    assert_eq!(spike.outside, 1);
    assert_eq!(spike.hard_outside, 1);
    assert!(
        !spike.passed(),
        "an isolated large error must not disappear in the norm"
    );
    assert!(spike.to_string().contains("worst_index=513"));
    Ok(())
}

#[test]
fn isolated_small_overruns_have_bounded_count_and_magnitude() -> Result<()> {
    for count in [320, 1024, 10_000] {
        let expected = vec![1.0; count];
        let mut actual = expected.clone();
        let allowance = (count / 1000).max(1);
        actual[..allowance].fill(1.046875);
        let allowed = compare_values(DType::BF16, &actual, &expected)?;
        assert_eq!(allowed.outside, allowance);
        assert!(allowed.passed(), "{allowed}");
        assert!(allowed.to_string().contains("PASS(bounded_tail)"));
        actual[allowance] = 1.046875;
        let widespread = compare_values(DType::BF16, &actual, &expected)?;
        assert_eq!(widespread.hard_outside, 0);
        assert!(!widespread.passed(), "{widespread}");
        assert!(widespread.to_string().contains("FAIL(tail_count)"));
    }
    // The one-exception minimum cannot waive aggregate error on a scalar.
    assert!(!compare_values(DType::BF16, &[1.046875], &[1.0])?.passed());
    Ok(())
}

#[test]
fn relu_zeros_allow_small_crossings_without_sparse_outlier_masking() -> Result<()> {
    let mut expected = vec![0.0; 1024];
    expected[..512].fill(1.0);
    let mut actual = expected.clone();
    actual[700] = 0.001953125;
    let relu = compare_values(DType::BF16, &actual, &expected)?;
    assert!(relu.absolute_tolerance > 0.0);
    assert!(relu.passed(), "{relu}");

    let mut sparse = vec![0.0; 1024];
    sparse[0] = 8192.0;
    sparse[1] = 8192.0;
    sparse[2] = 1.0;
    for replacement in [0.0, -1.0] {
        let mut corrupted = sparse.clone();
        corrupted[2] = replacement;
        let result = compare_values(DType::BF16, &corrupted, &sparse)?;
        assert!(!result.passed(), "{result}");
    }
    sparse[1] = 0.0;
    sparse[2] = 0.0;
    let mut contaminated = vec![1.0; 1024];
    contaminated[0] = sparse[0];
    assert!(!compare_values(DType::BF16, &contaminated, &sparse)?.passed());
    Ok(())
}

#[test]
fn an_outlier_cannot_hide_erased_or_inverted_features() -> Result<()> {
    let mut expected = vec![1.0; 1024];
    expected[0] = 8192.0;
    for value in [0.0, -1.0, 101.0] {
        let mut actual = vec![value; 1024];
        actual[0] = expected[0];
        let result = compare_values(DType::BF16, &actual, &expected)?;
        assert!(!result.passed(), "{result}");
        assert_eq!(result.outside, 1023);
    }
    let short = compare_values(DType::BF16, &[8192.0, 0.0], &[8192.0, 1.0])?;
    assert!(!short.passed(), "{short}");
    Ok(())
}

#[test]
fn zero_and_nonfinite_references_have_no_implicit_allowance() -> Result<()> {
    assert!(compare_values(DType::BF16, &[0.0, -0.0], &[0.0, 0.0])?.passed());
    assert!(!compare_values(DType::BF16, &[1.0 / 8192.0], &[0.0])?.passed());
    assert!(compare_values(DType::BF16, &[], &[])?.passed());
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(compare_values(DType::BF16, &[value], &[0.0]).is_err());
        assert!(compare_values(DType::BF16, &[0.0], &[value]).is_err());
    }
    assert!(compare_values(DType::BF16, &[0.0], &[]).is_err());
    Ok(())
}

#[test]
fn f32_keeps_its_existing_elementwise_contract() -> Result<()> {
    assert!(compare_values(DType::F32, &[1.00005], &[1.0])?.passed());
    assert!(!compare_values(DType::F32, &[1.0001], &[1.0])?.passed());
    let near_zero = compare_values(DType::F32, &[0.00002], &[0.0])?;
    assert!(near_zero.passed(), "F32 does not acquire the BF16 aggregate guard");
    assert!(near_zero.relative_l2_limit.is_none());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn tensor_structure_and_internal_consistency_remain_strict() -> Result<()> {
    let expected = Tensor::from_slice_on(&[1.0f32, 1.0], &[2], &Device::Cpu)
        .await?
        .to_dtype(DType::BF16)
        .await?;
    let actual = Tensor::from_slice_on(&[1.0078125f32, 1.0], &[2], &Device::Cpu)
        .await?
        .to_dtype(DType::BF16)
        .await?;
    assert!(numerics::compare(&actual, &expected).await?.passed());
    for budget in [Budget::SameImplementation, Budget::Exact] {
        assert!(!numerics::compare_with(&actual, &expected, budget).await?.passed());
    }
    assert!(numerics::compare(&actual.reshape(&[1, 2])?, &expected).await.is_err());
    assert!(
        numerics::compare(&actual.to_dtype(DType::F32).await?, &expected)
            .await
            .is_err()
    );
    assert!(
        numerics::compare_with(&actual, &expected, Budget::Bf16DerivedReference)
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_derived_f32_requires_an_explicit_budget_and_measures_uncast_values() -> Result<()> {
    // A non-power-of-two F32 scale does not preserve BF16 representability.
    let scale = 3.0f32.sqrt();
    let expected = Tensor::from_slice_on(&[scale; 2], &[2], &Device::Cpu).await?;
    let actual = Tensor::from_slice_on(&[1.0078125 * scale, scale], &[2], &Device::Cpu).await?;
    assert!(!numerics::compare(&actual, &expected).await?.passed());
    let derived = numerics::compare_with(&actual, &expected, Budget::Bf16DerivedReference).await?;
    assert!(derived.passed(), "{derived}");
    assert_eq!(derived.dtype, DType::F32);
    assert_eq!(derived.worst.unwrap().expected, scale);
    assert!(derived.max_bf16_steps.is_none());
    Ok(())
}
