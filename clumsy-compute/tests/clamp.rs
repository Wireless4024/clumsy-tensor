use clumsy_compute::{
    BF16,
    F16,
    ops::{
        Clamp,
        UnaryBackward,
        UnaryOp,
    },
};

macro_rules! real {
    ($name:ident, $ty:ty, $nan:expr) => {
        #[test]
        fn $name() {
            let clamp = Clamp::new(-1 as $ty, 1 as $ty).unwrap();
            for (input, expected) in [
                (<$ty>::NEG_INFINITY, -1.),
                (-2., -1.),
                (-1., -1.),
                (-0., -0.),
                (0., 0.),
                (0.5, 0.5),
                (1., 1.),
                (2., 1.),
                (<$ty>::INFINITY, 1.),
            ] {
                assert_eq!(clamp.scalar(input).to_bits(), (expected as $ty).to_bits());
                let inside = (-1.0..=1.0).contains(&input);
                for seed in [-2.0, -0.0, 0.0, <$ty>::INFINITY, <$ty>::NAN] {
                    let actual = clamp.backward(input, 99., seed);
                    let expected = if inside { seed } else { 0.0 };
                    if expected.is_nan() {
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    }
                }
            }
            let nan: $ty = $nan;
            assert_eq!(clamp.scalar(nan).to_bits(), nan.to_bits());
            assert_eq!(clamp.backward(nan, nan, <$ty>::NAN), 0.0);
            assert!(Clamp::new(nan, 1.0).is_err());
            assert!(Clamp::new(-1.0, nan).is_err());
            assert!(Clamp::new(2.0 as $ty, 1.0).is_err());
            let unbounded = Clamp::new(<$ty>::NEG_INFINITY, <$ty>::INFINITY).unwrap();
            assert_eq!(unbounded.scalar(<$ty>::INFINITY), <$ty>::INFINITY);
            assert_eq!(unbounded.backward(<$ty>::INFINITY, <$ty>::INFINITY, 3.0), 3.0);
            let point = Clamp::new(0.5 as $ty, 0.5).unwrap();
            assert_eq!(point.scalar(-3.0), 0.5);
            assert_eq!(point.scalar(3.0), 0.5);
            assert_eq!(point.backward(0.5, 0.5, 3.0), 3.0);
            assert_eq!(point.backward(0.6, 0.5, 3.0), 0.0);
        }
    };
}
real!(f32_values_and_inclusive_subgradients, f32, f32::from_bits(0x7fc0_1234));
real!(
    f64_values_and_inclusive_subgradients,
    f64,
    f64::from_bits(0x7ff8_0000_0000_1234)
);

#[test]
fn narrow_bounds_and_nan_payloads_keep_their_storage_bits() {
    macro_rules! check {
        ($ty:ty, $nan:expr) => {{
            let op = Clamp::new(<$ty>::from_f32(-1.0), <$ty>::from_f32(1.0)).unwrap();
            for value in [-2.0, -1.0, -0.0, 0.0, 0.5, 1.0, 2.0] {
                let x = <$ty>::from_f32(value);
                assert_eq!(op.scalar(x).to_f32(), value.clamp(-1.0, 1.0));
                assert_eq!(
                    op.backward(x, x, 2.0),
                    if (-1.0..=1.0).contains(&value) { 2.0 } else { 0.0 }
                );
            }
            let nan = <$ty>::from_bits($nan);
            assert_eq!(op.scalar(nan).to_bits(), nan.to_bits());
            assert!(Clamp::new(nan, <$ty>::from_f32(1.0)).is_err());
            assert_eq!(op.backward(nan, nan, f32::NAN), 0.0);
            let minus_zero = <$ty>::from_f32(-0.0);
            assert_eq!(op.scalar(minus_zero).to_bits(), minus_zero.to_bits());
        }};
    }
    check!(F16, 0x7e55);
    check!(BF16, 0x7fd5);
}

#[cfg(feature = "serde")]
#[test]
fn configuration_preserves_typed_bounds_and_rejects_invalid_intervals() {
    use clumsy_compute::{
        Literal,
        ops::{
            ClampConfig,
            OperationConfig,
        },
    };
    let op = Clamp::new(-0.0f64, f64::INFINITY).unwrap();
    let text = serde_json::to_string(&op.config()).unwrap();
    let loaded = Clamp::<f64>::from_config(serde_json::from_str(&text).unwrap()).unwrap();
    assert_eq!(loaded.min().to_bits(), (-0.0f64).to_bits());
    assert_eq!(loaded.max(), f64::INFINITY);
    for config in [
        ClampConfig {
            min: Literal::f64(2.0),
            max: Literal::f64(1.0),
        },
        ClampConfig {
            min: Literal::f64(f64::NAN),
            max: Literal::f64(1.0),
        },
        ClampConfig {
            min: Literal::f32(-1.0),
            max: Literal::f64(1.0),
        },
    ] {
        assert!(Clamp::<f64>::from_config(config).is_err());
    }
}
