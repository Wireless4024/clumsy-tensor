//! Preserve the established first-order leaves while admitting graph interpreters.
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
    ops::{
        Cos,
        Log,
        Policy,
        Recip,
        Rsqrt,
        Sin,
        Sqrt,
        UnaryBackward,
        UnaryOp,
    },
};

macro_rules! cases {
    ($name:ident,$ty:ty) => {
        #[test]
        fn $name() {
            let points: [$ty; 16] = [
                -3.5,
                -1.,
                -<$ty>::MIN_POSITIVE,
                -<$ty>::from_bits(1),
                -0.,
                0.,
                <$ty>::from_bits(1),
                <$ty>::MIN_POSITIVE,
                0.25,
                0.75,
                1.25,
                3.5,
                <$ty>::MAX,
                <$ty>::INFINITY,
                <$ty>::NEG_INFINITY,
                <$ty>::NAN,
            ];
            let seeds: [$ty; 9] = [
                -2.,
                -0.,
                0.,
                0.25,
                <$ty>::from_bits(1),
                <$ty>::MAX,
                <$ty>::INFINITY,
                <$ty>::NEG_INFINITY,
                <$ty>::NAN,
            ];
            let same = |actual: $ty, expected: $ty| {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits(), "{actual} != {expected}");
                }
            };
            for x in points {
                for g in seeds {
                    same(Log.backward(x, 99., g), if x < 0. { <$ty>::NAN } else { g / x });
                    same(Sin.backward(x, 99., g), g * Cos.scalar(x));
                    same(Cos.backward(x, 99., g), g * (-Sin.scalar(x)));
                    // Deliberately supplied outputs distinguish saved values from recomputation.
                    for y in [
                        7.25 as $ty,
                        -0.,
                        0.,
                        <$ty>::from_bits(1),
                        <$ty>::MAX,
                        <$ty>::INFINITY,
                        <$ty>::NAN,
                    ] {
                        for policy in [Policy::Full, Policy::Approx] {
                            same(Sqrt(policy).backward(x, y, g), g / (2. * y));
                        }
                        // Strict math halves the seed first. Default arithmetic is written output first and
                        // an optimized build may regroup it, so it may round either way.
                        for policy in [Policy::Full, Policy::Approx] {
                            let actual = Rsqrt(policy).backward(x, y, g);
                            let seed_first = ((-0.5 * g) * y) / x;
                            let output_first = ((y * -0.5) * g) / x;
                            let default_order = !clumsy_compute::math::STRICT_MATH
                                && (actual.to_bits() == output_first.to_bits()
                                    || (actual.is_nan() && output_first.is_nan()));
                            same(actual, if default_order { output_first } else { seed_first });
                        }
                        for policy in [Policy::Full, Policy::Approx] {
                            same(Recip(policy).backward(x, y, g), -(g * y) * y);
                        }
                    }
                }
            }
        }
    };
}
cases!(f32_preserves_scalar_leaves_and_saved_outputs, f32);
cases!(f64_preserves_scalar_leaves_and_saved_outputs, f64);

macro_rules! piecewise {
    ($name:ident,$ty:ty) => {
        #[test]
        fn $name() {
            use clumsy_compute::ops::{
                Abs,
                Ceil,
                Floor,
                Relu,
                Round,
                RoundMode,
                Sign,
            };
            let points: [$ty; 12] = [
                <$ty>::NEG_INFINITY,
                -2.5,
                -1.,
                -<$ty>::from_bits(1),
                -0.,
                0.,
                <$ty>::from_bits(1),
                0.5,
                2.5,
                <$ty>::MAX,
                <$ty>::INFINITY,
                <$ty>::NAN,
            ];
            let seeds: [$ty; 9] = [
                <$ty>::NEG_INFINITY,
                -3.,
                -<$ty>::from_bits(1),
                -0.,
                0.,
                <$ty>::from_bits(1),
                2.,
                <$ty>::INFINITY,
                <$ty>::NAN,
            ];
            let same = |a: $ty, b: $ty| {
                if b.is_nan() {
                    assert!(a.is_nan());
                } else if a == 0. && b == 0. && !cfg!(feature = "strict-math") {
                    // The crate's algebraic arithmetic may drop the sign of a zero once the
                    // optimizer rewrites it; only `strict-math` promises the exact bits.
                } else {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            };
            for x in points {
                for g in seeds {
                    same(
                        Abs.backward(x, 99., g),
                        g * if x > 0. {
                            1.
                        } else if x < 0. {
                            -1.
                        } else {
                            0.
                        },
                    );
                    same(Relu.backward(x, 99., g), if x <= 0. { 0. } else { g });
                    for a in [
                        Sign.backward(x, 99., g),
                        Ceil.backward(x, 99., g),
                        Floor.backward(x, 99., g),
                    ] {
                        same(a, 0.);
                    }
                    for mode in [
                        RoundMode::NearestEven,
                        RoundMode::NearestAway,
                        RoundMode::TowardZero,
                        RoundMode::Up,
                        RoundMode::Down,
                    ] {
                        same(Round(mode).backward(x, 99., g), 0.);
                    }
                }
            }
        }
    };
}
piecewise!(f32_piecewise_matches_aten_derivatives, f32);
piecewise!(f64_piecewise_matches_aten_derivatives, f64);

#[test]
fn narrow_first_order_recomputes_in_f32_with_the_selected_policy() {
    macro_rules! check {
        ($ty:ty,$op:expr) => {{
            let op = $op;
            let x = <$ty>::from_f32(1.5);
            let ignored = <$ty>::from_f32(7.25);
            let g = 1e-12f32;
            let actual: f32 = op.backward(x, ignored, g);
            let x = x.to_f32();
            let expected: f32 = op.backward(x, op.scalar(x), g);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{} {}",
                stringify!($ty),
                stringify!($op)
            );
        }};
    }
    macro_rules! dtype {
        ($ty:ty) => {
            check!($ty, Log);
            check!($ty, Sqrt(Policy::Full));
            check!($ty, Sqrt(Policy::Approx));
            check!($ty, Rsqrt(Policy::Full));
            check!($ty, Rsqrt(Policy::Approx));
            check!($ty, Recip(Policy::Full));
            check!($ty, Recip(Policy::Approx));
        };
    }
    dtype!(F16);
    dtype!(BF16);
    dtype!(F8E4M3FN);
    dtype!(F8E5M2);
}
