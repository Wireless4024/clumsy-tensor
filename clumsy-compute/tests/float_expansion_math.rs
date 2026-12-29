use clumsy_compute::ops::*;
use clumsy_compute::{
    FloatExpansion32,
    FloatExpansion64,
    ParseFloatExpansionError,
};

type E = FloatExpansion64<4>;

#[test]
fn comparisons_rounding_and_random_use_the_sum_not_the_raw_array() {
    let one = E::from(1.0);
    let raw = E {
        limbs: [2.0f64.powi(-100), -1.0, 2.0, 0.0],
    };
    assert!(raw > one);
    assert_eq!(raw, raw.normalized());
    assert_eq!((-raw).abs(), raw);
    assert_eq!((-raw).signum(), -one);
    assert_eq!(raw.floor(), one);
    assert_eq!(raw.ceil(), E::from(2.0));
    assert_eq!((-raw).trunc(), -one);
    assert!(E::from(f64::MAX) > E::from(-f64::MAX));
    assert_eq!(
        E {
            limbs: [f64::NAN, 0.0, 0.0, 0.0]
        }
        .partial_cmp(&one),
        None
    );
    for (input, even, away) in [(2.5, 2.0, 3.0), (3.5, 4.0, 4.0), (-2.5, -2.0, -3.0), (-3.5, -4.0, -4.0)] {
        assert_eq!(Round(RoundMode::NearestEven).scalar(E::from(input)), E::from(even));
        assert_eq!(Round(RoundMode::NearestAway).scalar(E::from(input)), E::from(away));
    }
    let just_below = E {
        limbs: [3.0, -2.0f64.powi(-100), 0.0, 0.0],
    };
    assert_eq!(just_below.floor(), E::from(2.0));
    assert_eq!(just_below.ceil(), E::from(3.0));
    let huge_odd = E {
        limbs: [2.0f64.powi(100), 1.5, 0.0, 0.0],
    };
    assert_eq!(
        huge_odd.round(RoundMode::NearestEven),
        E {
            limbs: [2.0f64.powi(100), 2.0, 0.0, 0.0]
        }
    );
    assert!(E::random(|| 0).is_zero());
    assert_eq!(E::random(|| u64::MAX), one - one.ldexp(-212));
    let narrow = FloatExpansion32::<8>::from(1.0);
    assert_eq!(FloatExpansion32::<8>::random(|| u64::MAX), narrow - narrow.ldexp(-149));
    let mut state = 0x75a1bd3c12674499u64;
    for _ in 0..32 {
        let value = E::random(|| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        });
        assert!(value >= E::from(0.0) && value < one);
        assert_eq!(value.normalized(), value);
    }
}

#[test]
fn nearest_rounding_compares_the_fraction_with_the_exact_midpoint() {
    // For the predecessor of one half, `x - floor(x)` is 0.5 + 2^-54 (F32:
    // 0.5 + 2^-25), one bit more than a single component holds.
    type One = FloatExpansion64<1>;
    let below = One::from(f64::from_bits(0x3fdf_ffff_ffff_ffff));
    let narrow = FloatExpansion32::<1>::from(f32::from_bits(0x3eff_ffff));
    for mode in [RoundMode::NearestEven, RoundMode::NearestAway] {
        assert!(below.round(mode).is_zero());
        assert!((-below).round(mode).is_zero());
        assert!(narrow.round(mode).is_zero());
        assert!((-narrow).round(mode).is_zero());
    }
    assert!(One::from(-0.5).round(RoundMode::NearestEven).is_zero());
    assert_eq!(One::from(-0.5).round(RoundMode::NearestAway), One::from(-1.0));
}

#[test]
fn every_scalar_adapter_shares_the_expansion_owner_and_keeps_operand_types() {
    let x = E::from(0.375);
    macro_rules! check { ($($op:expr => $method:ident),+ $(,)?) => {$(
        assert_eq!($op.scalar(x), x.$method());
    )+}; }
    check!(Abs => abs, Sign => signum, Ceil => ceil, Floor => floor, Trunc => trunc,
        Sqr => sqr, Cube => cube, Cbrt => cbrt,
        Exp => exp, Exp2 => exp2, Expm1 => expm1, Log => ln, Log1p => log1p,
        Log2 => log2, Log10 => log10, Sin => sin, Cos => cos, Tan => tan,
        Asin => asin, Acos => acos, Atan => atan, Sinh => sinh, Cosh => cosh,
        Asinh => asinh, Atanh => atanh);
    assert_eq!(Acosh.scalar(E::from(2.0)), E::from(2.0).acosh());
    for policy in [Policy::Full, Policy::Approx] {
        assert_eq!(Sqrt(policy).scalar(x), x.sqrt());
        assert_eq!(Rsqrt(policy).scalar(x), x.rsqrt());
        assert_eq!(Recip(policy).scalar(x), x.recip());
    }
    for variant in [TanhVariant::Native, TanhVariant::Accurate] {
        assert_eq!(Tanh::new(variant).scalar(x), x.tanh());
    }
    assert_eq!(Powi.scalar(-E::from(1.0), u32::MAX), -E::from(1.0));
    assert_eq!(Pown.scalar(E::from(2.0), -3), E::from(0.125));
    assert_eq!(Pown.scalar(-E::from(1.0), i32::MIN), E::from(1.0));
    assert_eq!(Nroot.scalar(E::from(-8.0), 3), E::from(-8.0).nroot(3));
    assert_eq!(Nroot.scalar(x, u32::MAX), x.nroot(u32::MAX));
    assert_eq!(Powf.scalar(x, x), x.powf(x));
    assert_eq!(Hypot.scalar(E::from(3.0), E::from(4.0)), E::from(5.0));
    assert_eq!(Ldexp.scalar(x, -20), x.ldexp(-20));
    assert_eq!(Atan2.scalar(E::from(1.0), E::from(0.0)), E::frac_pi_2());
    assert_eq!(Atan2::INPUTS, &["y", "x"]);
    assert_eq!(<Atan2 as BinaryOp<E>>::OP, None);
    assert_eq!(<Nroot as BinaryOp<E, u32>>::OP, None);
    let narrow = FloatExpansion32::<3>::from(2.0);
    assert_eq!(Sqrt::default().scalar(narrow), narrow.sqrt());
    assert_eq!(Exp.scalar(narrow), narrow.exp());
    assert_eq!(Nroot.scalar(narrow, 17), narrow.nroot(17));
}

#[test]
fn scaled_extremes_tiny_increments_and_endpoint_domains_are_not_base_fallbacks() {
    let one = E::from(1.0);
    let tiny = E::from(f64::from_bits(1));
    assert_eq!(tiny.sin(), tiny);
    assert_eq!(tiny.expm1(), tiny);
    assert_eq!(tiny.log1p(), tiny);
    assert_eq!(tiny.asinh(), tiny);
    assert_eq!(tiny.atanh(), tiny);
    assert_eq!(tiny.cos(), one);
    assert_eq!(E::from(-0.75).sin(), -E::from(0.75).sin());
    assert_eq!(E::from(-0.75).cos(), E::from(0.75).cos());
    let increment = one.ldexp(-100);
    assert!((one + increment).ln() > E::from(0.0));
    assert!(((one + increment).ln() - increment).abs() < one.ldexp(-199));
    assert!(one - E::from(20.0).tanh() > E::from(0.0));
    let half_max = E::from(f64::MAX / 2.0);
    let norm = half_max.hypot(half_max);
    assert!(norm > half_max && norm < E::from(f64::MAX));
    assert!(E::from(f64::MAX).asinh() < E::from(711.0));
    assert!(E::from(f64::MAX).acosh() < E::from(711.0));
    assert!(E::from(710.0).cosh() < E::from(f64::MAX));
    assert!(E::from(710.0).sinh() < E::from(f64::MAX));
    assert_eq!(one.asin(), E::frac_pi_2());
    assert_eq!((-one).acos(), E::pi());
    assert_eq!(one.acosh(), E::from(0.0));
    assert_eq!(E::from(0.0).sqrt(), E::from(0.0));
    assert_eq!(E::from(0.0).nroot(u32::MAX), E::from(0.0));
    assert_eq!(E::from(0.0).powi(0), one);
    assert_eq!(one.ldexp(-1000).sqrt(), one.ldexp(-500));
    assert_eq!(one.ldexp(-1000).rsqrt(), one.ldexp(500));
    assert!(E::from(0.0).powi(u32::MAX).is_zero());
}

#[test]
fn atan2_keeps_the_side_of_a_coordinate_that_underflows_when_scaled() {
    fn check<const N: usize>() {
        let pi = FloatExpansion64::<N>::pi();
        for (y, x) in [(f64::from_bits(1), 2.0), (1e-200, 1e200)] {
            let y = FloatExpansion64::<N>::from(y);
            let x = FloatExpansion64::<N>::from(x);
            assert_eq!(y.atan2(-x), pi);
            assert_eq!((-y).atan2(-x), -pi);
            assert!(y.atan2(x).is_zero());
            assert!((-y).atan2(x).is_zero());
        }
    }
    check::<1>();
    check::<2>();
    check::<4>();
    let y = FloatExpansion32::<2>::from(f32::from_bits(1));
    let x = FloatExpansion32::<2>::from(-8388608.0);
    assert_eq!(y.atan2(x), FloatExpansion32::pi());
    assert_eq!((-y).atan2(x), -FloatExpansion32::pi());
}

#[test]
fn decimal_conversion_rounds_the_exact_sum_and_roundtrips_sparse_limbs() {
    for value in [
        E::pi(),
        E::e(),
        E::ln_2(),
        E::from(f64::MAX),
        E::from(f64::from_bits(1)),
        E::from(1e-300),
        E {
            limbs: [1e300, -1e-300, 0.0, 0.0],
        },
        E::from(0.0),
    ] {
        let exact = format!("{value:.1100e}");
        assert_eq!(exact.parse::<E>().unwrap(), value, "{exact}");
        let short = value.to_string().parse::<E>().unwrap();
        let allowance = value.abs().ldexp(-205) + E::from(f64::from_bits(2));
        // Default decimal precision is nominal, not a lossless sparse-limb codec.
        assert!((short - value).abs() <= allowance, "{value}");
    }
    for value in [
        FloatExpansion32::<4>::pi(),
        FloatExpansion32::from(f32::MAX),
        FloatExpansion32::from(f32::from_bits(1)),
    ] {
        assert_eq!(format!("{value:.160e}").parse::<FloatExpansion32<4>>().unwrap(), value);
    }
    for (text, value) in [
        (".125", 0.125),
        ("+2.", 2.0),
        ("-125e-3", -0.125),
        ("0e99999999999999999999999", 0.0),
    ] {
        assert_eq!(text.parse::<E>().unwrap(), E::from(value));
    }
    assert_eq!(format!("{:.0}", E::from(2.5)), "2e0");
    assert_eq!(format!("{:.0}", E::from(3.5)), "4e0");
    assert_eq!(format!("{:.0}", E::from(9.5)), "1e1");
    assert_eq!(format!("{:>8.1e}", E::from(2.5)), "   2.5e0");
    assert_eq!(format!("{:+010.1e}", E::from(2.5)), "+00002.5e0");
    for bad in ["", "+", "-", ".", "e1", "1e", "1e+", "1..0", " 1", "1_0", "NaN", "inf"] {
        assert_eq!(bad.parse::<E>(), Err(ParseFloatExpansionError::Syntax), "{bad}");
    }
    assert_eq!(
        "1e99999999999999999999999".parse::<E>(),
        Err(ParseFloatExpansionError::Range)
    );
    assert_eq!("1e-99999999999999999999999".parse::<E>().unwrap(), E::from(0.0));
    assert_eq!(
        "1e39".parse::<FloatExpansion32<2>>(),
        Err(ParseFloatExpansionError::Range)
    );
}

/// Decimal digits of `start * 5^1075`. With a decimal exponent of -1075 that is
/// `start * 2^-1075`, in half units of F64's smallest subnormal.
fn halves_of_the_smallest_subnormal(start: u8) -> String {
    let mut digits = vec![start];
    for _ in 0..1075 {
        let mut carry = 0;
        for digit in &mut digits {
            let product = *digit * 5 + carry;
            *digit = product % 10;
            carry = product / 10;
        }
        if carry != 0 {
            digits.push(carry);
        }
    }
    digits.iter().rev().map(|digit| (b'0' + digit) as char).collect()
}

#[test]
fn decimal_input_decides_every_tie_from_its_exact_digits() {
    type One = FloatExpansion64<1>;
    let subnormal = |count| One::from(f64::from_bits(count));
    let half = halves_of_the_smallest_subnormal(1);
    assert_eq!(half.len(), 752);
    assert!(format!("{half}e-1075").parse::<One>().unwrap().is_zero());
    assert_eq!(format!("{half}1e-1076").parse::<One>().unwrap(), subnormal(1));
    let three_halves = halves_of_the_smallest_subnormal(3);
    assert_eq!(format!("{three_halves}e-1075").parse::<One>().unwrap(), subnormal(2));
    // 309 integer and 1075 fractional digits: the longest tie there is.
    type Wide = FloatExpansion64<16>;
    let large = "1e308".parse::<Wide>().unwrap();
    let tie = format!("1{}.{}{half}", "0".repeat(308), "0".repeat(1075 - half.len()));
    assert_eq!(tie.parse::<Wide>().unwrap(), large);
    assert_eq!(
        format!("{tie}1").parse::<Wide>().unwrap(),
        large + Wide::from(f64::from_bits(1))
    );
    // The widest scratch: as many digits again below the smallest leading digit.
    assert!(
        format!("0.{}e-349", "9".repeat(1500))
            .parse::<Wide>()
            .unwrap()
            .is_zero()
    );
}

#[test]
fn decimal_input_rejects_values_that_normalize_past_the_largest_finite_one() {
    use ParseFloatExpansionError::Range;
    // Just below the midpoint above MAX. One component rounds down to MAX; the
    // remainder of a second one rounds up to half of MAX's last place.
    let text = "3.4028235677973366e38";
    assert_eq!(text.parse::<FloatExpansion32<1>>().unwrap().limbs, [f32::MAX]);
    assert_eq!(text.parse::<FloatExpansion32<2>>(), Err(Range));
    assert_eq!(text.parse::<FloatExpansion32<3>>(), Err(Range));
    let text = "1.7976931348623158079372897140530341e308";
    assert_eq!(text.parse::<FloatExpansion64<1>>().unwrap().limbs, [f64::MAX]);
    assert_eq!(text.parse::<FloatExpansion64<2>>(), Err(Range));
    // F32 values are exact in u128: MAX, half of its last place, and the
    // predecessors that the next components can still hold below a tie.
    let max = ((1u128 << 24) - 1) << 104;
    let below_half = (1u128 << 103) - (1 << 79);
    let below_quarter = (1u128 << 78) - (1 << 54);
    let second = below_half as f32;
    let third = below_quarter as f32;
    let largest = (max + below_half + below_quarter).to_string();
    assert_eq!(
        largest.parse::<FloatExpansion32<2>>().unwrap().limbs,
        [f32::MAX, second]
    );
    assert_eq!(
        largest.parse::<FloatExpansion32<3>>().unwrap().limbs,
        [f32::MAX, second, third]
    );
    // Midway between the second component's two candidates. The tie rounds to
    // even, which is half of MAX's last place.
    let tie = max + below_half + (1 << 78);
    assert_eq!(tie.to_string().parse::<FloatExpansion32<2>>(), Err(Range));
    // One below that tie the second component stays where it is and the third
    // rounds up to half of its last place. Normalizing then carries through
    // the second component into MAX.
    let carried = (tie - 1).to_string();
    assert_eq!(
        carried.parse::<FloatExpansion32<2>>().unwrap().limbs,
        [f32::MAX, second]
    );
    assert_eq!(carried.parse::<FloatExpansion32<3>>(), Err(Range));
    assert_eq!(format!("-{carried}").parse::<FloatExpansion32<3>>(), Err(Range));
}

#[test]
fn finite_exponential_boundary_does_not_use_a_truncated_constant_as_the_cutoff() {
    type One = FloatExpansion64<1>;
    let x = One::from(f64::from_bits(0x4086_2e42_fefa_39ef));
    let a = One::from(f64::from_bits(0x4086_33ce_8fb9_f87d));
    let (s, c) = a.sinh_cosh();
    for value in [x.exp(), x.expm1(), a.sinh(), a.cosh(), s, c, Exp.scalar(x)] {
        assert!(value.limbs[0].is_finite());
        assert!(value.limbs[0] > f64::MAX * 0.99);
    }
}

#[test]
fn invalid_math_domains_terminate_with_and_without_device_assertions() {
    let invalid: [fn() -> E; 5] = [
        || E::from(-1.0).sqrt(),
        || E::from(0.0).rsqrt(),
        || E::from(2.0).nroot(0),
        || E::from(-1.0).ln(),
        || E::from(0.0).atan2(E::from(0.0)),
    ];
    for evaluate in invalid {
        #[cfg(debug_assertions)]
        assert!(std::panic::catch_unwind(evaluate).is_err());
        #[cfg(not(debug_assertions))]
        assert!(evaluate().limbs[0].is_nan());
    }
}
