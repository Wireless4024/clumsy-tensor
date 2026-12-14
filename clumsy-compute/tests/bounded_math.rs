use clumsy_compute::math::*;

#[test]
fn bounded_math_preserves_boundaries_zero_signs_and_pair_order() {
    for x in [-0.0f32, 0.0, f32::from_bits(1), -f32::from_bits(1)] {
        let (s, c) = sin_cos_f32_bounded(x);
        assert_eq!(s.to_bits(), x.to_bits());
        assert_eq!(c, 1.);
        assert_eq!(exp_f32_bounded(x), 1.);
    }
    for i in 0..131073 {
        let x = -87.0 + 175.0 * (i as f32 / 131072.0);
        let got = exp_f32_bounded(x);
        let want = libm::expf(x);
        assert!(
            got.is_finite() && got > 0. && got.to_bits().abs_diff(want.to_bits()) <= 2,
            "exp {x}"
        );
        let x = -124.999 + 249.998 * (i as f32 / 131072.0);
        let (s, c) = sin_cos_f32_bounded(x);
        assert_eq!(sin_f32_bounded(x).to_bits(), s.to_bits());
        assert_eq!(cos_f32_bounded(x).to_bits(), c.to_bits());
        assert!(s.to_bits().abs_diff(libm::sinf(x).to_bits()) <= 2, "sin {x}");
        assert!(c.to_bits().abs_diff(libm::cosf(x).to_bits()) <= 2, "cos {x}");
    }
}

#[test]
fn bounded_activations_keep_zero_signs_and_the_documented_endpoints() {
    for x in [-0.0f32, 0.0] {
        assert_eq!(sigmoid_f32_bounded(x), 0.5);
        assert_eq!(silu_f32_bounded(x).to_bits(), x.to_bits());
    }
    for x in [-87f32, -8., -1., -f32::from_bits(1), f32::from_bits(1), 1., 8., 87.] {
        assert!((0.0..=1.0).contains(&sigmoid_f32_bounded(x)));
        let silu = silu_f32_bounded(x);
        assert!(silu.is_finite() && silu.is_sign_negative() == x.is_sign_negative());
    }
}
