//! Saved SDPA reference policy; not a change to scalar math accuracy contracts.

pub fn tolerance(bf16: bool) -> (f32, f32) {
    if bf16 { (1e-3, 8e-3) } else { (3e-5, 3e-5) }
}

pub fn matches(actual: f32, reference: f32, bf16: bool) -> bool {
    if !actual.is_finite() || !reference.is_finite() {
        return false;
    }
    let (atol, rtol) = tolerance(bf16);
    (actual - reference).abs() <= atol + rtol * reference.abs()
}

#[test]
#[expect(
    clippy::excessive_precision,
    reason = "exact BF16 boundary values document the reference tolerance budget"
)]
fn reference_budget_is_bounded() {
    assert!(matches(0.060302734375, 0.06005859375, true));
    assert!(!matches(0.060302734375, 0.06005859375, false));
    assert!(matches(0.00099945068359375, 0.0, true));
    assert!(!matches(0.001007080078125, 0.0, true));
    assert!(matches(1.0078125, 1.0, true));
    assert!(matches(-1.0078125, -1.0, true));
    assert!(!matches(1.015625, 1.0, true));
    assert!(!matches(1.0001, 1.0, false));
    for bf16 in [false, true] {
        assert!(matches(1.00001, 1.0, bf16));
        assert!(matches(-0.0, 0.0, bf16));
        assert!(!matches(f32::NAN, 1.0, bf16));
        assert!(!matches(1.0, f32::NAN, bf16));
        assert!(!matches(f32::INFINITY, f32::INFINITY, bf16));
        assert!(!matches(f32::NEG_INFINITY, 1.0, bf16));
    }
}
