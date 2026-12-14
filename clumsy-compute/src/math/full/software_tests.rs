//! Compare returned values against the unchanged `libm` dependency, including the
//! neighborhoods whose discarded floating-point exception work was removed.
use super::*;

fn same_f32(name: &str, x: f32, actual: f32, expected: f32) {
    assert!(
        actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan(),
        "{name}({x:?}): {actual:?} != {expected:?}"
    );
}
fn same_f64(name: &str, x: f64, actual: f64, expected: f64) {
    assert!(
        actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan(),
        "{name}({x:?}): {actual:?} != {expected:?}"
    );
}

fn check_single(x: f32) {
    same_f32("log1p", x, log1p_f32(x), libm::log1pf(x));
    same_f32("exp2", x, exp2_f32(x), libm::exp2f(x));
    let (sin, cos) = sincos_f32(x);
    let (reference_sin, reference_cos) = libm::sincosf(x);
    same_f32("sincos.sin", x, sin, reference_sin);
    same_f32("sincos.cos", x, cos, reference_cos);
}

#[test]
fn single_ports_preserve_threshold_neighbors_and_random_values() {
    for pivot in [
        0u32, 1, 0x007fffff, 0x00800000, 0x33000000, 0x33800000, 0x39800000, 0x3ed413d0, 0x3f490fda, 0x3f800000,
        0x4016cbe3, 0x407b53d1, 0x40e231d5, 0x42fc0000, 0x43000000, 0x43160000, 0x4dc90fdb, 0x7f7fffff, 0x7f800000,
        0x7fc01234,
    ] {
        for bits in pivot.saturating_sub(3)..=pivot.saturating_add(3) {
            check_single(f32::from_bits(bits));
            check_single(f32::from_bits(bits | 0x80000000));
        }
    }
    for i in 0..65536 {
        for bits in crate::rng::block(31, 11, i) {
            check_single(f32::from_bits(bits));
        }
    }
}

fn check_double(x: f64, y: f64) {
    same_f64("erf", x, erf_f64(x), libm::erf(x));
    same_f64("erfc", x, erfc_f64(x), libm::erfc(x));
    same_f64("atan2", y, atan2_f64(y, x), libm::atan2(y, x));
    same_f64("gamma", x, gamma_f64(x), libm::tgamma(x));
    assert_eq!(ilogb_f64(x), libm::ilogb(x), "ilogb({x:?})");
}

#[test]
fn double_ports_preserve_special_values_and_random_values() {
    let edges = [
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        0.84375,
        -0.84375,
        1.0,
        -1.0,
        1.25,
        -1.25,
        2.0,
        -2.0,
        6.0,
        -6.0,
        28.0,
        -28.0,
        171.0,
        172.0,
        184.0,
        -184.5,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for &x in &edges {
        for &y in &edges {
            check_double(x, y);
        }
    }
    for i in 0..65536 {
        let words = crate::rng::block(37, 13, i);
        let x = f64::from_bits(crate::rng::join(words[0], words[1]));
        let y = f64::from_bits(crate::rng::join(words[2], words[3]));
        check_double(x, y);
        let x = f32::from_bits(words[0]);
        same_f32("gamma", x, gamma_f32(x), libm::tgammaf(x));
    }
}
