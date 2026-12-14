use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
    ops::*,
};
#[path = "common/activation_backward_reference.rs"]
mod reference;

macro_rules! parity {
    ($name:ident,$ty:ty,$module:ident,$exp:path) => {
        #[test]
        fn $name() {
            let points: [$ty; 29] = [
                -<$ty>::MAX,
                -101.,
                -87.,
                -52.,
                -40.5,
                -32.5,
                -20.,
                -14.5390625,
                -10.7,
                -10.5,
                -8.,
                -1.,
                -<$ty>::MIN_POSITIVE,
                -<$ty>::from_bits(1),
                -0.,
                0.,
                <$ty>::from_bits(1),
                <$ty>::MIN_POSITIVE,
                0.75,
                8.,
                10.,
                20.,
                32.5,
                40.5,
                87.,
                <$ty>::MAX,
                <$ty>::NEG_INFINITY,
                <$ty>::INFINITY,
                <$ty>::NAN,
            ];
            let seeds: [$ty; 11] = [
                -2.,
                -0.,
                0.,
                1.,
                4.,
                1e-12,
                <$ty>::from_bits(1),
                <$ty>::MAX,
                <$ty>::NEG_INFINITY,
                <$ty>::INFINITY,
                <$ty>::NAN,
            ];
            let same = |actual: $ty, expected: $ty, op: &dyn core::fmt::Debug, x: $ty, g: $ty| {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{op:?}, x={x}, g={g}: {actual} != {expected}"
                    );
                }
            };
            // Algebraic recipes do not promise the frozen formula's grouping or
            // signed zeros. Keep exact edge/tail coverage for protected evaluators.
            let ordered = |accurate: bool| {
                cfg!(feature = "strict-math") || (accurate && !clumsy_compute::math::ALGEBRAIC_ON_ACCURATE)
            };
            for x in points {
                for g in seeds {
                    for variant in [SigmoidVariant::Native, SigmoidVariant::Accurate] {
                        if !ordered(variant == SigmoidVariant::Accurate) {
                            continue;
                        }
                        let op = Sigmoid { variant };
                        let y = op.scalar(x);
                        let expected = if variant == SigmoidVariant::Native {
                            g * (1. - y) * y
                        } else {
                            reference::Sigmoid { variant }.backward(x, y, g)
                        };
                        same(op.backward(x, y, g), expected, &op, x, g);
                    }
                    for variant in [SiluVariant::Native, SiluVariant::Accurate] {
                        if !ordered(variant == SiluVariant::Accurate) {
                            continue;
                        }
                        let op = Silu { variant };
                        let expected = if variant == SiluVariant::Native {
                            let s = 1. / (1. + $exp(-x));
                            g * s * (1. + x * (1. - s))
                        } else {
                            reference::Silu { variant }.backward(x, 99., g)
                        };
                        same(op.backward(x, 99., g), expected, &op, x, g);
                    }
                    for variant in [TanhVariant::Native, TanhVariant::Accurate] {
                        if !ordered(variant == TanhVariant::Accurate) {
                            continue;
                        }
                        same(
                            Tanh { variant }.backward(x, 99., g),
                            reference::Tanh { variant }.backward(x, 99., g),
                            &Tanh { variant },
                            x,
                            g,
                        );
                    }
                    for variant in [GeluVariant::Full, GeluVariant::Quick, GeluVariant::Tanh] {
                        if !ordered(matches!(variant, GeluVariant::Full)) {
                            continue;
                        }
                        same(
                            Gelu { variant }.backward(x, 99., g),
                            reference::Gelu { variant }.backward(x, 99., g),
                            &Gelu { variant },
                            x,
                            g,
                        );
                    }
                    if ordered(false) {
                        same(
                            NormCdf.backward(x, 99., g),
                            g * ((0.5 * core::$module::consts::FRAC_2_SQRT_PI * core::$module::consts::FRAC_1_SQRT_2)
                                * $exp((-0.5 * x) * x)),
                            &NormCdf,
                            x,
                            g,
                        );
                    }
                }
            }
        }
    };
}
parity!(f32_matches_pre_recipe_contract, f32, f32, libm::expf);
parity!(f64_matches_pre_recipe_contract, f64, f64, libm::exp);

#[test]
fn exponential_recipe_uses_the_supplied_output() {
    use clumsy_compute::ops::backward::recipe::DerivativeExp as E;
    for op in [E::NativeNegative, E::Accurate, E::Libm, E::Native] {
        assert_eq!(op.backward(-2f32, 7.25, 0.5), 3.625);
        assert_eq!(op.backward(-2f64, 7.25, 0.5), 3.625);
    }
}

#[test]
fn narrow_first_order_retains_f32_seeds_and_recomputation() {
    macro_rules! check {
        ($ty:ty,$op:expr) => {{
            let op = $op;
            let x = <$ty>::from_f32(1.5);
            let g = 1e-12f32;
            let y = op.scalar(x);
            let actual: f32 = op.backward(x, y, g);
            let expected: f32 = op.backward(x.to_f32(), y.to_f32(), g);
            assert_eq!(actual.to_bits(), expected.to_bits());
        }};
    }
    macro_rules! dtype {
        ($ty:ty) => {
            for v in [SigmoidVariant::Native, SigmoidVariant::Accurate] {
                check!($ty, Sigmoid::new(v));
            }
            for v in [SiluVariant::Native, SiluVariant::Accurate] {
                check!($ty, Silu::new(v));
            }
            for v in [TanhVariant::Native, TanhVariant::Accurate] {
                check!($ty, Tanh::new(v));
            }
            for v in [GeluVariant::Full, GeluVariant::Quick, GeluVariant::Tanh] {
                check!($ty, Gelu::new(v));
            }
        };
    }
    dtype!(F16);
    dtype!(BF16);
    dtype!(F8E4M3FN);
    dtype!(F8E5M2);
}
