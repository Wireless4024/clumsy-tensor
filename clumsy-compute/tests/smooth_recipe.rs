//! Strict first-order contracts from 42e0f772, plus the predicate's bit contract.
//! Algebraic formulas are covered by the independent numerical VJP tests.
use clumsy_compute::ops::backward::recipe::DerivativeSign;
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
    ops::*,
};

macro_rules! preservation {
    ($name:ident,$ty:ty,$module:ident,$exp:path) => {
        #[test]
        fn $name() {
            let points: [$ty; 19] = [
                -<$ty>::MAX,
                -40.5,
                -6.,
                -2.,
                -0.75,
                -<$ty>::MIN_POSITIVE,
                -<$ty>::from_bits(1),
                -0.,
                0.,
                <$ty>::from_bits(1),
                <$ty>::MIN_POSITIVE,
                0.75,
                2.,
                6.,
                40.5,
                <$ty>::MAX,
                <$ty>::NEG_INFINITY,
                <$ty>::INFINITY,
                <$ty>::NAN,
            ];
            let seeds: [$ty; 10] = [
                -2.,
                -0.,
                0.,
                1.,
                1e-12,
                <$ty>::from_bits(1),
                <$ty>::MAX,
                <$ty>::NEG_INFINITY,
                <$ty>::INFINITY,
                <$ty>::NAN,
            ];
            let same = |actual: $ty, expected: $ty| {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits(), "{actual} != {expected}");
                }
            };
            // Keep the old power control flow independent of the shared recipe.
            let power = |x: $ty, p: $ty, g: $ty| {
                if p == 0. {
                    return 0.;
                }
                if p == 1. {
                    return g;
                }
                if x < 0. && (!p.is_finite() || p != p.trunc()) {
                    return <$ty>::NAN;
                }
                let factor = if x.is_sign_negative() && p.is_finite() && p == p.trunc() {
                    let magnitude = Powf.scalar(-x, p - 1.);
                    if p % 2. == 0. { -magnitude } else { magnitude }
                } else {
                    Powf.scalar(x, p - 1.)
                };
                g * (p * factor)
            };
            if cfg!(feature = "strict-math") {
                for x in points {
                    for g in seeds {
                        same(
                            Erf.backward(x, 99., g),
                            g * (core::$module::consts::FRAC_2_SQRT_PI * $exp(-x * x)),
                        );
                        for alpha in [
                            -2.,
                            0.,
                            0.5,
                            1.,
                            2.,
                            <$ty>::NEG_INFINITY,
                            <$ty>::INFINITY,
                            <$ty>::NAN,
                        ] {
                            same(
                                Elu(alpha).backward(x, 99., g),
                                g * if x >= 0. { 1. } else { alpha * $exp(x) },
                            );
                        }
                        for p in [
                            -3.,
                            -2.,
                            -1.,
                            -0.5,
                            0.,
                            0.5,
                            1.,
                            1.5,
                            2.,
                            3.,
                            4.,
                            5.,
                            <$ty>::EPSILON * 0.125,
                            -4. / <$ty>::EPSILON,
                            4. / <$ty>::EPSILON,
                            <$ty>::NEG_INFINITY,
                            <$ty>::INFINITY,
                            <$ty>::NAN,
                        ] {
                            same(UPowf(p).backward(x, 99., g), power(x, p, g));
                        }
                        for n in [0, 1, 2, 3, 4, 5, 8, 16_777_217, 1 << 31, u32::MAX] {
                            let expected = match n {
                                0 => 0.,
                                1 => g,
                                _ => g * ((n as $ty) * Powi.scalar(x, n - 1)),
                            };
                            same(UPowi(n).backward(x, 99., g), expected);
                        }
                    }
                }
            }
            for x in points.into_iter().chain([-<$ty>::NAN]) {
                same(
                    DerivativeSign.scalar(x),
                    if x.is_sign_negative() { -1. } else { 1. },
                );
            }
        }
    };
}
preservation!(f32_preserves_scalar_contract, f32, f32, libm::expf);
preservation!(f64_preserves_scalar_contract, f64, f64, libm::exp);

#[test]
#[cfg(feature = "strict-math")]
fn elu_seed_identity_keeps_frozen_scalar_values() {
    macro_rules! check {
        ($ty:ty,$exp:path) => {
            for x in [
                -<$ty>::MAX,
                -2.,
                -<$ty>::MIN_POSITIVE,
                -<$ty>::from_bits(1),
                -0.,
                0.,
                <$ty>::from_bits(1),
                <$ty>::MIN_POSITIVE,
                2.,
                <$ty>::MAX,
                <$ty>::NEG_INFINITY,
                <$ty>::INFINITY,
                <$ty>::NAN,
            ] {
                for g in [
                    -2.,
                    -0.,
                    0.,
                    <$ty>::from_bits(1),
                    -<$ty>::from_bits(1),
                    1.,
                    <$ty>::MAX,
                    <$ty>::NEG_INFINITY,
                    <$ty>::INFINITY,
                    <$ty>::NAN,
                ] {
                    for alpha in [
                        -2.,
                        0.,
                        0.5,
                        1.,
                        2.,
                        <$ty>::NEG_INFINITY,
                        <$ty>::INFINITY,
                        <$ty>::NAN,
                    ] {
                        let actual = Elu(alpha).backward(x, 99., g);
                        let expected = g * if x >= 0. { 1. } else { alpha * $exp(x) };
                        if expected.is_nan() {
                            assert!(actual.is_nan());
                        } else {
                            assert_eq!(actual.to_bits(), expected.to_bits());
                        }
                    }
                }
            }
        };
    }
    check!(f32, libm::expf);
    check!(f64, libm::exp);
}

#[test]
fn narrow_first_order_retains_f32_recomputation() {
    macro_rules! check {
        ($ty:ty,$op:expr) => {{
            let op = $op;
            for point in [-2., -0., 0., 0.75, 2.] {
                for g in [-2., 0., 1e-12, 1.] {
                    let x = <$ty>::from_f32(point);
                    let actual: f32 = op.backward(x, <$ty>::from_f32(99.), g);
                    let expected: f32 = op.backward(x.to_f32(), 99., g);
                    if expected.is_nan() {
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    }
                }
            }
        }};
    }
    macro_rules! real {
        ($ty:ty) => {
            check!($ty, Erf);
            for alpha in [-2f32, 0., 0.5, 1., 2.] {
                check!($ty, Elu(alpha));
            }
        };
    }
    macro_rules! power {
        ($ty:ty) => {
            for p in [-3f32, -0.5, 0., 0.5, 1., 2., 3., 4. / f32::EPSILON] {
                check!($ty, UPowf(p));
            }
            for n in [0, 1, 2, 3, 16_777_217, u32::MAX] {
                check!($ty, UPowi(n));
            }
        };
    }
    real!(F16);
    real!(BF16);
    power!(F16);
    power!(BF16);
    power!(F8E4M3FN);
    power!(F8E5M2);
}
