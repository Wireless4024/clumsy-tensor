use clumsy_compute::ops::{
    Exp,
    UnaryBackward,
};

#[test]
fn exp_f32_uses_supplied_output_and_existing_fma_contract() {
    let outputs = [
        7.25f32,
        -0.,
        0.,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
    ];
    let seeds = [
        0.3f32,
        -0.,
        0.,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for output in outputs {
        for seed in seeds {
            // Deliberately unlike exp(-1000): using/recomputing the input is detectable.
            let actual = Exp.backward(-1000f32, output, seed);
            let expected = seed.mul_add(output, -0.);
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}

#[test]
fn exp_f64_uses_supplied_output_without_narrowing() {
    for output in [
        7.25f64 + f64::EPSILON * 8.,
        -0.,
        0.,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
    ] {
        for seed in [
            0.3f64,
            -0.,
            0.,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::INFINITY,
            f64::NAN,
        ] {
            let actual = Exp.backward(-1000f64, output, seed);
            let expected = seed * output;
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}
