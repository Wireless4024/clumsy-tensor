use clumsy_compute::{
    FloatExpansion,
    FloatExpansion32,
    FloatExpansion64,
    FusedMulAdd,
};

fn parts<const N: usize>(values: &[f64]) -> FloatExpansion64<N> {
    let mut limbs = [0.0; N];
    limbs[..values.len()].copy_from_slice(values);
    FloatExpansion64 { limbs }
}

#[allow(clippy::eq_op)] // Self-subtraction and self-division verify expansion identities.
fn arithmetic<const N: usize>() {
    let one = FloatExpansion64::<N>::from(1.0);
    let zero = FloatExpansion64::<N>::from(0.0);
    let tiny = FloatExpansion64::<N>::from(2.0f64.powi(-100));
    assert_eq!(((one + tiny) - one).limbs, tiny.limbs);
    let raw = parts::<N>(&[tiny.limbs[0], 1.0]);
    assert_eq!(raw.normalized().limbs, (one + tiny).limbs);
    assert_eq!(raw.normalized().normalized().limbs, raw.normalized().limbs);
    assert_eq!((raw - raw).limbs, zero.limbs);
    assert_eq!((raw + parts(&[-1.0, -tiny.limbs[0]])).limbs, zero.limbs);
    assert_eq!((raw / raw).limbs, one.limbs);
    assert_eq!((zero / raw).limbs, zero.limbs);
    assert_eq!((parts::<N>(&[1.0, 1.0]) / parts(&[0.0, 2.0])).limbs, one.limbs);

    let eps = f64::EPSILON;
    let a = FloatExpansion64::<N>::from(1.0 + eps);
    let b = FloatExpansion64::<N>::from(1.0 - eps);
    assert_eq!((a * b).limbs, parts::<N>(&[1.0, -eps * eps]).limbs);
    assert_eq!((raw * zero).limbs, zero.limbs);

    // Exact leading components of 1/3; each subsequent one is 2^-54 smaller.
    let third = one / FloatExpansion64::<N>::from(3.0);
    for (i, limb) in third.limbs.into_iter().enumerate() {
        assert_eq!(limb.to_bits(), 0x3fd5_5555_5555_5555 - ((54 * i as u64) << 52));
    }
}

#[test]
fn prototype_arithmetic_retains_residuals_across_component_counts() {
    arithmetic::<2>();
    arithmetic::<3>();
    arithmetic::<4>();
    arithmetic::<5>();
    arithmetic::<8>();
    arithmetic::<16>();
    arithmetic::<17>();
}

#[test]
fn f32_components_support_arbitrary_counts_and_preserve_residuals() {
    fn check<const N: usize>() {
        let one = FloatExpansion::<f32, N>::from(1.0);
        let tiny = FloatExpansion32::<N>::from(2.0f32.powi(-40));
        let zero = FloatExpansion32::<N>::from(0.0);
        let sum = one + tiny;
        assert_eq!((sum - one).limbs, tiny.limbs);
        let mut raw = sum;
        raw.limbs.swap(0, 1);
        assert_eq!(raw.normalized().limbs, sum.limbs);
        assert_eq!((raw - raw).limbs, zero.limbs);
        assert_eq!((raw / raw).limbs, one.limbs);
        assert_eq!((zero / raw).limbs, zero.limbs);
        assert_eq!((raw * zero).limbs, zero.limbs);
        let a = FloatExpansion32::<N>::from(1.0 + f32::EPSILON);
        let b = FloatExpansion32::<N>::from(1.0 - f32::EPSILON);
        assert_eq!(
            ((a * b) - one).limbs,
            FloatExpansion32::from(-f32::EPSILON * f32::EPSILON).limbs
        );
        assert_eq!(
            (sum / FloatExpansion32::from(2.0)).limbs,
            (sum * FloatExpansion32::from(0.5)).limbs
        );
    }
    check::<2>();
    check::<3>();
    check::<4>();
    check::<5>();
    check::<8>();
    check::<16>();
    check::<17>();
    let one = FloatExpansion32::<1>::from(1.0);
    assert_eq!((one + one).limbs, [2.0]);
    assert_eq!((one - one).limbs, [0.0]);
    assert_eq!((one * one).limbs, [1.0]);
    assert_eq!((one / FloatExpansion32::from(2.0)).limbs, [0.5]);
    let a = FloatExpansion32::<1>::from(1.0 + f32::EPSILON);
    let b = FloatExpansion32::<1>::from(1.0 - f32::EPSILON);
    assert_eq!(
        a.mul_add_full(b, FloatExpansion32::from(-1.0)).limbs,
        [-f32::EPSILON * f32::EPSILON]
    );
}

#[test]
fn one_component_supports_scalar_arithmetic_and_fused_cancellation() {
    let a = FloatExpansion64::<1>::from(3.0);
    let b = FloatExpansion64::<1>::from(2.0);
    assert_eq!(a.normalized().limbs, [3.0]);
    assert_eq!((a + b).limbs, [5.0]);
    assert_eq!((a - b).limbs, [1.0]);
    assert_eq!((a * b).limbs, [6.0]);
    assert_eq!((a / b).limbs, [1.5]);
    let eps = f64::EPSILON;
    let a = FloatExpansion64::<1>::from(1.0 + eps);
    let b = FloatExpansion64::<1>::from(1.0 - eps);
    assert_eq!(a.mul_add_full(b, FloatExpansion64::from(-1.0)).limbs, [-eps * eps]);
}

#[test]
fn normalization_accepts_overlapping_unordered_and_cancelling_limbs() {
    let tiny = 2.0f64.powi(-100);
    let raw = parts::<4>(&[tiny, 1.0, 2.0, -1.0]);
    assert_eq!(raw.normalized().limbs, [2.0, tiny, 0.0, 0.0]);
    assert_eq!((raw / parts(&[2.0, tiny])).limbs, [1.0, 0.0, 0.0, 0.0]);
}

#[cfg(debug_assertions)]
#[test]
fn unsupported_numerical_inputs_are_rejected() {
    let cases: [fn(); 7] = [
        || {
            let _ = FloatExpansion64::<2>::from(f64::INFINITY);
        },
        || {
            let _ = parts::<2>(&[1.0, f64::NAN]) * FloatExpansion64::from(1.0);
        },
        || {
            let _ = FloatExpansion64::<2>::from(1.0) / parts(&[1.0, -1.0]);
        },
        || {
            let x = FloatExpansion64::<2>::from(f64::MAX);
            let _ = x + x;
        },
        || {
            let x = FloatExpansion64::<2>::from(1.0);
            let _ = x.mul_add_full(x, parts(&[f64::NAN]));
        },
        || {
            let _ = FloatExpansion32::<3>::from(f32::NAN);
        },
        || {
            let _ = FloatExpansion32::<3>::from(1.0) / FloatExpansion32::from(0.0);
        },
    ];
    for case in cases {
        assert!(std::panic::catch_unwind(case).is_err());
    }
}

#[test]
fn fused_multiply_add_keeps_the_product_tail_until_after_cancellation() {
    let tiny = 2.0f64.powi(-60);
    let a = parts::<2>(&[1.0, tiny]);
    let c = parts::<2>(&[-1.0, -2.0 * tiny]);
    let expected = [tiny * tiny, 0.0];
    // (1+t)^2 - (1+2t) = t^2; a separate two-limb product loses that third term.
    assert_eq!((a * a + c).limbs, [0.0; 2]);
    assert_eq!(a.mul_add_full(a, c).limbs, expected);
    assert_eq!(a.mul_add_approx(a, c).limbs, expected);
    assert_eq!(a.mul_add(a, c).limbs, expected);
    let tiny = 2.0f32.powi(-30);
    let a = FloatExpansion32 { limbs: [1.0, tiny] };
    let c = FloatExpansion32 {
        limbs: [-1.0, -2.0 * tiny],
    };
    let expected = [tiny * tiny, 0.0];
    assert_eq!((a * a + c).limbs, [0.0; 2]);
    assert_eq!(a.mul_add_full(a, c).limbs, expected);
    assert_eq!(a.mul_add_approx(a, c).limbs, expected);
    assert_eq!(a.mul_add(a, c).limbs, expected);
}
