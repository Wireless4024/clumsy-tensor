use clumsy_compute::{
    BigInteger as Int,
    Interval,
    interval::{
        Dyadic,
        IntervalError,
    },
    ops::{
        Add,
        BinaryOp,
        Div,
        Mul,
        Policy,
        RoundMode,
        Sqrt,
        Sub,
        UnaryOp,
    },
};

#[test]
fn outward_arithmetic_is_shared_by_core_and_clumsy_ops() {
    type I = Interval<4>;
    let a = I::from_bounds(Int::from(-7), Int::from(5), 4);
    let b = I::from_bounds(Int::from(-3), Int::from(2), 4);
    let bounds = |value: I| (i128::from(value.lower()), i128::from(value.upper()));
    assert_eq!(bounds(a + b), (-10, 7));
    assert_eq!(bounds(a - b), (-9, 8));
    assert_eq!(bounds(a * b), (-1, 2));
    assert_eq!(bounds(a.scale(-1)), (-4, 3));
    assert_eq!(Add.scalar(a, b), a + b);
    assert_eq!(Sub.scalar(a, b), a - b);
    assert_eq!(Mul.scalar(a, b), a * b);
    let one = I::integer(1, 32);
    let third = one / I::integer(3, 32);
    assert_eq!(bounds(third), (1431655765, 1431655766));
    assert_eq!(Div::default().scalar(one, I::integer(3, 32)), third);
    for policy in [Policy::Full, Policy::Approx] {
        assert_eq!(Sqrt(policy).scalar(I::integer(4, 32)), I::integer(2, 32));
    }
    let root = I::integer(2, 32).sqrt();
    let lo = i128::from(root.lower());
    let hi = i128::from(root.upper());
    assert!(lo * lo <= 2i128 << 64 && hi * hi >= 2i128 << 64 && hi == lo + 1);
    assert_eq!(
        I::integer(7, 0).rounded(32).unwrap().encoding(32),
        7f32.to_bits() as u64
    );
}

#[test]
fn enclosed_rounding_handles_ties_subnormals_and_negative_residuals() -> Result<(), IntervalError> {
    type I = Interval<256>;
    let one = I::integer(1, 2048);
    let half_ulp = one.scale(-24);
    let tie = one + half_ulp;
    assert_eq!(tie.rounded(32)?.encoding(32), 1f32.to_bits() as u64);
    assert_eq!(
        (one + half_ulp.mul_small(3)).rounded(32)?.encoding(32),
        (1f32.to_bits() + 2) as u64
    );
    assert_eq!(
        tie.rounded_with(32, RoundMode::NearestAway)?.encoding(32),
        (1f32.to_bits() + 1) as u64
    );
    assert_eq!(
        tie.rounded_with(32, RoundMode::Up)?.encoding(32),
        (1f32.to_bits() + 1) as u64
    );
    assert_eq!(
        tie.rounded_with(32, RoundMode::TowardZero)?.encoding(32),
        1f32.to_bits() as u64
    );
    let subnormal = one.scale(-1074);
    assert_eq!(subnormal.rounded(64)?.encoding(64), 1);
    assert_eq!(subnormal.scale(-1).rounded(64)?.mantissa, 0);
    let negative = I::integer(0, 2048) - subnormal;
    assert_eq!(negative.rounded(64)?.encoding(64), (1u64 << 63) | 1);
    assert_eq!(
        negative.scale(-1).rounded_with(64, RoundMode::Down)?.encoding(64),
        (1u64 << 63) | 1
    );
    let root = I::integer(2, 2048).sqrt();
    let value = root.rounded(64)?;
    assert_eq!(value.encoding(64), core::f64::consts::SQRT_2.to_bits());
    assert!(root.subtract_dyadic(value).rounded(64)?.negative);
    assert_eq!(I::dyadic(value, 2048).rounded(64)?, value);
    assert_eq!(root.decimal_coefficient(64, 20)?.to_string(), "141421356237309504880");
    assert_eq!(root.truncate(0)?, Dyadic::new(false, 1, 0));
    Ok(())
}

#[test]
fn invalid_bounds_capacity_and_uncertified_outputs_are_rejected() {
    type I = Interval<1>;
    assert!(std::panic::catch_unwind(|| I::from_bounds(Int::ONE, Int::ZERO, 4)).is_err());
    assert!(std::panic::catch_unwind(|| I::integer(u32::MAX, 0)).is_err());
    assert!(std::panic::catch_unwind(|| I::integer(1, 30) + I::integer(1, 30)).is_err());
    let coarse = I::ratio(1, 3, 16);
    assert_eq!(coarse.rounded(64), Err(IntervalError::InsufficientPrecision));
    assert_eq!(coarse.rounded(16), Err(IntervalError::InvalidFormat));
    assert_eq!(coarse.floor_bits(17), Err(IntervalError::OutOfRange));
    assert!(std::panic::catch_unwind(|| coarse / I::integer(0, 16)).is_err());
    assert!(std::panic::catch_unwind(|| I::from_bounds(Int::NEG_ONE, Int::ZERO, 16).sqrt()).is_err());
}
