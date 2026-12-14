//! Independent positive-real floating Gamma-family references and domain checks.
#[expect(
    clippy::approx_constant,
    reason = "generated MPFR reference values remain independent literal fixtures"
)]
#[path = "common/float_gamma_reference.rs"]
mod reference;
use clumsy_compute::ops::{
    Gamma,
    LogGammaCoefficient,
    Polygamma,
    UnaryBackward,
    UnaryOp,
};

fn close(actual: f64, expected: f64, relative: f64, absolute: f64, label: &str) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "{label}: {actual} != {expected}"
    );
    assert!(
        (actual - expected).abs() <= relative * expected.abs() + absolute,
        "{label}: {actual:e} != {expected:e}, absolute error {:e}",
        (actual - expected).abs()
    );
}

macro_rules! references {
    ($name:ident,$ty:ty,$cases:ident,$relative:expr,$absolute:expr) => {
        #[test]
        fn $name() {
            for case in reference::$cases {
                let x = case.input as $ty;
                assert_eq!(
                    x as f64, case.input,
                    "reference input must be exact in its tested dtype"
                );
                close(Gamma.scalar(x) as f64, case.gamma, $relative, 0., "Gamma");
                close(
                    LogGammaCoefficient(0).scalar(x) as f64,
                    case.log_gamma,
                    $relative,
                    $absolute,
                    "log-Gamma",
                );
                close(
                    LogGammaCoefficient(1).scalar(x) as f64,
                    case.digamma,
                    $relative,
                    $absolute,
                    "log-Gamma C1",
                );
                close(
                    Polygamma(0).scalar(x) as f64,
                    case.digamma,
                    $relative,
                    $absolute,
                    "digamma",
                );
            }
            for case in reference::COEFFICIENTS {
                let x = case.input as $ty;
                // These coefficients are nonzero: a blanket absolute allowance
                // would hide underflow or a lost high-order tail.
                close(
                    LogGammaCoefficient(case.order).scalar(x) as f64,
                    case.coefficient,
                    $relative,
                    0.,
                    "normalized log-Gamma",
                );
                close(
                    Polygamma(case.order - 1).scalar(x) as f64,
                    case.polygamma,
                    $relative,
                    0.,
                    "polygamma",
                );
            }
            for x in [0.125 as $ty, 0.75, 1.5, 9.25] {
                close(
                    Gamma.scalar(x + 1.) as f64,
                    (x * Gamma.scalar(x)) as f64,
                    $relative,
                    0.,
                    "Gamma recurrence",
                );
                close(
                    Polygamma(0).scalar(x + 1.) as f64,
                    (Polygamma(0).scalar(x) + 1. / x) as f64,
                    $relative,
                    $absolute,
                    "digamma recurrence",
                );
            }
            // Supplied y is deliberately not Gamma(x): the VJP must use the saved output.
            let x = 1.5 as $ty;
            let y = 7.25 as $ty;
            let seed = 0.5 as $ty;
            close(
                Gamma.backward(x, y, seed) as f64,
                3.625 * reference::LOG_GAMMA_TAYLOR[1],
                $relative,
                $absolute,
                "Gamma saved-output VJP",
            );
            close(
                LogGammaCoefficient(2).backward(x, 99. as $ty, seed) as f64,
                1.5 * reference::LOG_GAMMA_TAYLOR[3],
                $relative,
                0.,
                "coefficient VJP",
            );
            close(
                Polygamma(2).backward(x, 99. as $ty, seed) as f64,
                12. * reference::LOG_GAMMA_TAYLOR[4],
                $relative,
                0.,
                "polygamma VJP",
            );
        }
    };
}
references!(f32_independent_references, f32, F32_SCALARS, 2e-6, 2e-6);
references!(f64_independent_references, f64, F64_SCALARS, 2e-13, 2e-14);

macro_rules! domains {
    ($name:ident,$ty:ty,$finite_gamma:expr,$overflow_gamma:expr) => {
        #[test]
        fn $name() {
            for x in [0. as $ty, -0., -0.5, <$ty>::NEG_INFINITY, <$ty>::NAN] {
                assert!(Gamma.scalar(x).is_nan());
                for order in [0, 1, 2, 3, 16] {
                    assert!(LogGammaCoefficient(order).scalar(x).is_nan());
                }
                for order in [0, 1, 2, 15] {
                    assert!(Polygamma(order).scalar(x).is_nan());
                }
            }
            let infinity = <$ty>::INFINITY;
            for actual in [
                Gamma.scalar(infinity),
                LogGammaCoefficient(0).scalar(infinity),
                LogGammaCoefficient(1).scalar(infinity),
                Polygamma(0).scalar(infinity),
            ] {
                assert_eq!(actual, infinity);
            }
            for order in [2, 3, 16] {
                let expected: $ty = if order % 2 == 0 { 0. } else { -0. };
                assert_eq!(
                    LogGammaCoefficient(order).scalar(infinity).to_bits(),
                    expected.to_bits()
                );
            }
            for order in [1, 2, 15] {
                let expected: $ty = if order % 2 == 1 { 0. } else { -0. };
                assert_eq!(Polygamma(order).scalar(infinity).to_bits(), expected.to_bits());
            }
            let tiny = <$ty>::from_bits(1);
            assert_eq!(Gamma.scalar(tiny), infinity);
            assert!(LogGammaCoefficient(0).scalar(tiny).is_finite());
            assert_eq!(Polygamma(0).scalar(tiny), -infinity);
            assert_eq!(LogGammaCoefficient(2).scalar(tiny), infinity);
            assert_eq!(LogGammaCoefficient(3).scalar(tiny), -infinity);
            assert!(Gamma.scalar($finite_gamma as $ty).is_finite());
            assert_eq!(Gamma.scalar($overflow_gamma as $ty), infinity);
            for order in [17, u32::MAX] {
                assert!(<LogGammaCoefficient as UnaryOp<$ty>>::validate_config(&LogGammaCoefficient(order)).is_err());
            }
            for order in [16, u32::MAX] {
                assert!(<Polygamma as UnaryOp<$ty>>::validate_config(&Polygamma(order)).is_err());
            }
            assert!(<LogGammaCoefficient as UnaryOp<$ty>>::validate_config(&LogGammaCoefficient(16)).is_ok());
            assert!(<Polygamma as UnaryOp<$ty>>::validate_config(&Polygamma(15)).is_ok());
            assert!(<LogGammaCoefficient as UnaryBackward<$ty>>::validate_backward(&LogGammaCoefficient(16)).is_err());
            assert!(<Polygamma as UnaryBackward<$ty>>::validate_backward(&Polygamma(15)).is_err());
        }
    };
}
domains!(f32_domain_and_order_boundaries, f32, 35, 36);
domains!(f64_domain_and_order_boundaries, f64, 171, 172);

#[test]
fn unnormalized_derivative_survives_normalized_underflow() {
    let x = f64::from_bits((1023 + 72) << 52);
    assert_eq!(LogGammaCoefficient(16).scalar(x), 0.);
    let derivative = Polygamma(15).scalar(x);
    assert!(derivative > 0. && derivative.is_subnormal());
    // This output is subnormal, so its quantization exceeds a normal relative
    // gate. The independent integral enclosure fixes one F64 result; allow 2 ULPs.
    assert!(
        derivative
            .to_bits()
            .abs_diff(reference::POLYGAMMA15_AT_2_POW_72.to_bits())
            <= 2
    );
    assert_eq!(LogGammaCoefficient(16).scalar(1024f32), 0.);
    close(
        Polygamma(15).scalar(1024f32) as f64,
        reference::POLYGAMMA15_AT_1024,
        2e-6,
        0.,
        "F32 direct derivative after normalized underflow",
    );
}
