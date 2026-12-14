//! Port contracts independent of the benchmark's optional Candle checkout.
use clumsy_compute::{
    BF16,
    Cast,
    F8E4M3FN,
    F8E5M2,
    F16,
    Simd128,
    ops::*,
};
const TANH_ACCURATE: Tanh = Tanh::new(TanhVariant::Accurate);
const SILU_ACCURATE: Silu = Silu::new(SiluVariant::Accurate);
const SIGMOID_ACCURATE: Sigmoid = Sigmoid::new(SigmoidVariant::Accurate);

#[test]
fn integer_basic_ops_wrap_and_rounding_is_identity() {
    macro_rules! signed {($($ty:ty),+)=>{$({
        for x in [<$ty>::MIN, -1, 0, 1, <$ty>::MAX] {
            assert_eq!(Neg.scalar(x),x.wrapping_neg());
            assert_eq!(Abs.scalar(x),x.wrapping_abs());
            assert_eq!(Sqr.scalar(x),x.wrapping_mul(x));
            assert_eq!(Relu.scalar(x),if x>0 {x} else {0});
            assert_eq!(Sign.scalar(x),if x>0 {1} else if x<0 {-1} else {0});
            assert_eq!((Ceil.scalar(x),Floor.scalar(x),Round::default().scalar(x)),(x,x,x));
        }
    })+};}
    macro_rules! unsigned {($($ty:ty),+)=>{$({
        for x in [0,1,<$ty>::MAX] {
            assert_eq!(Neg.scalar(x),x.wrapping_neg());assert_eq!(Abs.scalar(x),x);
            assert_eq!(Relu.scalar(x),x);assert_eq!(Sign.scalar(x),<$ty>::from(x!=0));
            assert_eq!((Ceil.scalar(x),Floor.scalar(x),Round::default().scalar(x)),(x,x,x));
        }
    })+};}
    signed!(i8, i16, i32, i64);
    unsigned!(u8, u16, u32, u64);
}

#[test]
fn asin_wide_domain_edges_and_packets() {
    macro_rules! check {
        ($ty:ty) => {{
            for i in -64..=64 {
                let x = i as $ty / 64.;
                let expected = x.asin();
                let actual = Asin.scalar(x);
                assert!(
                    (actual - expected).abs() <= 2. * <$ty>::EPSILON * expected.abs().max(1.),
                    "{x}: {actual} != {expected}"
                );
                for lane in Asin.vector128(Simd128::<$ty>::splat(x)) {
                    assert_eq!(lane.to_bits(), actual.to_bits());
                }
            }
            for x in [0. as $ty, -0., <$ty>::from_bits(1), -<$ty>::from_bits(1)] {
                assert_eq!(Asin.scalar(x).to_bits(), x.to_bits());
            }
            for x in [
                1. as $ty + <$ty>::EPSILON,
                -1. - <$ty>::EPSILON,
                <$ty>::INFINITY,
                <$ty>::NEG_INFINITY,
                <$ty>::NAN,
            ] {
                assert!(Asin.scalar(x).is_nan());
            }
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn rsqrt_policy_preserves_cpu_edges_packets_and_unswitch() {
    macro_rules! check {
        ($ty:ty) => {{
            let values = [
                0. as $ty,
                -0.,
                -1.,
                2.,
                3.,
                7.,
                <$ty>::from_bits(1),
                <$ty>::MIN_POSITIVE,
                <$ty>::MAX,
                <$ty>::INFINITY,
                <$ty>::NEG_INFINITY,
                <$ty>::NAN,
            ];
            for policy in [Policy::Full, Policy::Approx] {
                let op = Rsqrt(policy);
                <Rsqrt as UnaryOp<$ty>>::unswitch(&op, |selected| assert_eq!(selected.0, policy));
                for x in values {
                    let expected = 1.0 / x.sqrt();
                    let actual = op.scalar(x);
                    assert!(actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan());
                    for lane in op.vector128(Simd128::<$ty>::splat(x)) {
                        assert!(lane.to_bits() == actual.to_bits() || lane.is_nan() && actual.is_nan());
                    }
                }
            }
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn ieee_bit_operations_rounding_and_activation_limits() {
    macro_rules! wide {
        ($ty:ty,$bits:ty,$sign:expr,$nan:expr) => {{
            for magnitude in [
                0,
                1,
                (1.0 as $ty).to_bits(),
                <$ty>::INFINITY.to_bits(),
                $nan,
                <$ty>::NAN.to_bits(),
            ] {
                for bits in [magnitude, magnitude | $sign] {
                    let x = <$ty>::from_bits(bits);
                    assert_eq!(Identity.scalar(x).to_bits(), bits);
                    assert_eq!(Neg.scalar(x).to_bits(), bits ^ $sign);
                    assert_eq!(Abs.scalar(x).to_bits(), bits & !$sign);
                }
            }
            for x in [-0.0 as $ty, 0.0] {
                assert_eq!(SILU_ACCURATE.scalar(x).to_bits(), x.to_bits());
                assert_eq!(TANH_ACCURATE.scalar(x).to_bits(), x.to_bits());
                assert_eq!(Sin.scalar(x).to_bits(), x.to_bits());
                assert_eq!(Cos.scalar(x), 1.);
                assert_eq!(SIGMOID_ACCURATE.scalar(x), 0.5);
            }
            let positive = <$ty>::from_bits(1);
            let negative = <$ty>::from_bits($sign | 1);
            assert_eq!(SILU_ACCURATE.scalar(positive).to_bits(), 1);
            assert_eq!(SILU_ACCURATE.scalar(negative).to_bits(), $sign);
            assert_eq!(Ceil.scalar(positive), 1.);
            assert_eq!(Floor.scalar(negative), -1.);
            assert_eq!(Round::default().scalar(2.5 as $ty), 2.);
            assert_eq!(Round::default().scalar(3.5 as $ty), 4.);
            assert_eq!(Round::default().scalar(-2.5 as $ty), -2.);
            assert_eq!(SILU_ACCURATE.scalar(<$ty>::NEG_INFINITY).to_bits(), $sign);
            assert_eq!(SILU_ACCURATE.scalar(<$ty>::INFINITY), <$ty>::INFINITY);
            assert!(Relu.scalar(<$ty>::NAN).is_nan());
            assert_eq!(Relu.scalar(-0. as $ty).to_bits(), $sign);
            assert_eq!(Sign.scalar(<$ty>::NAN).to_bits(), 0);
            assert!(Log.scalar(-1. as $ty).is_nan());
            assert_eq!(Log.scalar(0. as $ty), <$ty>::NEG_INFINITY);
            assert_eq!(Recip::default().scalar(-0. as $ty), <$ty>::NEG_INFINITY);
            for policy in [Policy::Full, Policy::Approx] {
                assert_eq!(Rsqrt(policy).scalar(-0. as $ty), <$ty>::NEG_INFINITY);
            }
        }};
    }
    wide!(f32, u32, 0x8000_0000, 0x7fa1_2345);
    wide!(f64, u64, 0x8000_0000_0000_0000, 0x7ff1_2345_6789_abcd);
}

#[test]
fn narrow_basic_ops_cover_every_encoding_and_special_infinities() {
    macro_rules! dtype {
        ($ty:ty,$bits:ty,$sign:expr,$count:expr) => {{
            for bits in 0..$count {
                let x = <$ty>::from_bits(bits as $bits);
                let value = x.to_f32();
                assert_eq!(Neg.scalar(x).to_bits(), x.to_bits() ^ $sign);
                assert_eq!(Abs.scalar(x).to_bits(), x.to_bits() & !$sign);
                assert_eq!(Identity.scalar(x).to_bits(), x.to_bits());
                assert_eq!(Relu.scalar(x).to_bits(), if value < 0. { 0 } else { x.to_bits() });
                let expected: $ty = (if value > 0. {
                    1f32
                } else if value < 0. {
                    -1.
                } else {
                    0.
                })
                .conv();
                assert_eq!(Sign.scalar(x).to_bits(), expected.to_bits());
                if value.is_finite() {
                    let r = Round::default().scalar(x).to_f32();
                    assert_eq!(r, value.round_ties_even());
                    assert_eq!(Ceil.scalar(x).to_f32(), value.ceil());
                    assert_eq!(Floor.scalar(x).to_f32(), value.floor());
                }
            }
            let x = <$ty>::from_bits(1);
            assert_eq!(SILU_ACCURATE.scalar(x).to_bits(), 1);
        }};
    }
    dtype!(F16, u16, 0x8000, 65536);
    dtype!(BF16, u16, 0x8000, 65536);
    dtype!(F8E4M3FN, u8, 0x80, 256);
    dtype!(F8E5M2, u8, 0x80, 256);
    let positive = F8E5M2::from_bits(0x7c);
    for x in [
        Exp.scalar(positive),
        Log.scalar(positive),
        Sqrt(Policy::Full).scalar(positive),
        SILU_ACCURATE.scalar(positive),
    ] {
        assert_eq!(x.to_bits(), 0x7c);
    }
    assert_eq!(Log.scalar(F8E5M2::from_bits(0)).to_bits(), 0xfc);
    assert_eq!(Recip::default().scalar(F8E5M2::from_bits(0x80)).to_bits(), 0xfc);
    assert_eq!(SILU_ACCURATE.scalar(F8E5M2::from_bits(0xfc)).to_bits(), 0x80);
    assert_eq!(Exp.scalar(F8E5M2::from_bits(0x70)).to_bits(), 0x7b);
}

#[test]
fn fp8_sqrt_direct_rounding_matches_the_original_half_intermediate() {
    macro_rules! check {
        ($ty:ty,$infinity:expr) => {{
            for bits in 0u16..256 {
                let x = <$ty>::from_bits(bits as u8);
                let original: $ty = if $infinity && bits == 0x7c {
                    x
                } else {
                    Sqrt(Policy::Full).scalar(x.conv::<F16>().to_f32()).conv::<F16>().conv()
                };
                let actual = Sqrt(Policy::Full).scalar(x);
                assert!(
                    actual.to_bits() == original.to_bits() || (actual.to_f32().is_nan() && original.to_f32().is_nan())
                );
            }
        }};
    }
    check!(F8E4M3FN, false);
    check!(F8E5M2, true);
}

#[test]
fn full_domain_math_and_packet_order_match_references() {
    fn close(a: f64, b: f64, ulp: u64) {
        assert!(
            (a.is_nan() && b.is_nan()) || a.to_bits().abs_diff(b.to_bits()) <= ulp,
            "{a:e} vs {b:e}"
        );
    }
    for i in 0..32768 {
        let words = clumsy_compute::rng::block(19, 7, i);
        let x = f64::from_bits(clumsy_compute::rng::join(words[0], words[1]));
        close(Sin.scalar(x), libm::sin(x), 2);
        close(Cos.scalar(x), libm::cos(x), 2);
        close(Exp.scalar(x), libm::exp(x), 0);
        close(TANH_ACCURATE.scalar(x), libm::tanh(x), 0);
        close(clumsy_compute::math::expm1_f64(x), libm::expm1(x), 0);
        let x = f32::from_bits(words[2]);
        for (a, b) in [
            (clumsy_compute::math::exp_f32(x), libm::expf(x)),
            (clumsy_compute::math::expm1_f32(x), libm::expm1f(x)),
            (clumsy_compute::math::tanh_f32(x), libm::tanhf(x)),
        ] {
            assert!(
                (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits(),
                "{x:e}: {a:e} vs {b:e}"
            );
        }
        for (a, b) in [(Sin.scalar(x), libm::sinf(x)), (Cos.scalar(x), libm::cosf(x))] {
            assert!(
                (a.is_nan() && b.is_nan()) || a.to_bits().abs_diff(b.to_bits()) <= 2,
                "{x:e}: {a:e} vs {b:e}"
            );
        }
    }
    let input = Simd128::<f32>::from_buffer([-3f32, -0., 0.5, 2.]);
    macro_rules! check {($($op:expr),+)=>{$({
        let expected=input.into_buffer().map(|x|$op.scalar(x));
        assert_eq!($op.vector128(input),expected);
    })+};}
    check!(
        Identity,
        Neg,
        Abs,
        Relu,
        Sign,
        Ceil,
        Floor,
        Round::default(),
        Exp,
        SIGMOID_ACCURATE,
        SILU_ACCURATE,
        TANH_ACCURATE,
        Sin,
        Cos
    );
}

#[test]
fn exp_backward_uses_actual_output_without_zero_seed_shortcut() {
    assert_eq!(Exp.backward(0f32, 3., 2.), 6.);
    assert!(Exp.backward(0f32, f32::INFINITY, 0.).is_nan());
    assert_eq!(Exp.backward(0f32, 1., -0.).to_bits(), (-0f32).to_bits());
    assert_eq!(
        Sub.backward(0f32, 0., 0., f32::from_bits(0x7fa1_2345)).1.to_bits(),
        0xffa1_2345
    );
}

#[test]
fn rounding_modes_keep_ties_signs_and_native_scalar_semantics() {
    let modes = [
        RoundMode::NearestEven,
        RoundMode::NearestAway,
        RoundMode::TowardZero,
        RoundMode::Up,
        RoundMode::Down,
    ];
    assert_eq!(Round::default(), Round(RoundMode::NearestEven));
    macro_rules! check {
        ($ty:ty,$values:expr) => {
            for x in $values {
                for (mode, expected) in
                    modes
                        .into_iter()
                        .zip([x.round_ties_even(), x.round(), x.trunc(), x.ceil(), x.floor()])
                {
                    let op = Round(mode);
                    let actual: $ty = op.scalar(x);
                    assert!(
                        actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan(),
                        "{mode:?}: {x:?}"
                    );
                    let mut calls = 0;
                    let selected = <Round as UnaryOp<$ty>>::unswitch(&op, |selected| {
                        calls += 1;
                        *selected
                    });
                    assert_eq!(calls, 1);
                    assert_eq!(selected, op);
                }
            }
        };
    }
    let mut values = vec![
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7f800001),
        f32::MAX,
        f32::MIN_POSITIVE,
    ];
    for i in -260..=260 {
        let x = i as f32 * 0.5;
        values.extend([x.next_down(), x, x.next_up()]);
    }
    for i in 0..4096 {
        values.push(f32::from_bits(clumsy_compute::rng::block(71, 0, i)[0]));
    }
    check!(f32, values.iter().copied());
    check!(f64, values.iter().map(|&x| f64::from(x)));
    for x in [-0.5f64, 0.5, 2.5, 4503599627370495.5] {
        check!(f64, [x.next_down(), x, x.next_up()]);
    }
    for bits in 0..=u16::MAX {
        let x = F16::from_bits(bits);
        let v = x.to_f32();
        for (mode, expected) in modes
            .into_iter()
            .zip([v.round_ties_even(), v.round(), v.trunc(), v.ceil(), v.floor()])
        {
            let got = Round(mode).scalar(x);
            let want = F16::from_f32(expected);
            assert!(
                got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                "{mode:?}: {bits:04x}"
            );
        }
    }
    for mode in modes {
        assert_eq!(Round(mode).scalar(i64::MIN), i64::MIN);
        assert_eq!(Round(mode).scalar(u64::MAX), u64::MAX);
    }
}

#[test]
fn reciprocal_policies_preserve_cpu_edges_and_configuration() {
    for policy in [Policy::Full, Policy::Approx] {
        let op = Recip(policy);
        let mut calls = 0;
        let selected = <Recip as UnaryOp<f32>>::unswitch(&op, |selected| {
            calls += 1;
            *selected
        });
        assert_eq!(calls, 1);
        assert_eq!(op, selected);
        let values = [
            0, 0x80000000, 1, 0x007fffff, 0x00800000, 0x7e800000, 0x7e800001, 0x7f7fffff, 0x7f800000, 0xff800000,
            0x7f800001,
        ];
        for bits in values {
            let x = f32::from_bits(bits);
            let got = op.scalar(x);
            let expected = 1.0 / x;
            assert!(got.to_bits() == expected.to_bits() || got.is_nan() && expected.is_nan());
        }
        assert_eq!(op.scalar(4.0f64), 0.25);
    }
    #[cfg(feature = "serde")]
    {
        let config: RoundConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(Round::from_config(config).unwrap(), Round::default());
        for mode in [
            RoundMode::NearestEven,
            RoundMode::NearestAway,
            RoundMode::TowardZero,
            RoundMode::Up,
            RoundMode::Down,
        ] {
            let op = Round(mode);
            let json = serde_json::to_string(&op.config()).unwrap();
            assert_eq!(Round::from_config(serde_json::from_str(&json).unwrap()).unwrap(), op);
        }
        assert!(serde_json::from_str::<RoundConfig>(r#"{"mode":"wrong"}"#).is_err());
        assert!(serde_json::from_str::<RoundConfig>(r#"{"mode":"up","typo":0}"#).is_err());
        assert_eq!(
            Recip::from_config(serde_json::from_str("{}").unwrap()).unwrap(),
            Recip(Policy::default())
        );
    }
}

#[test]
fn fp8_round_and_recip_avoid_software_half_roundtrips() {
    macro_rules! check {
        ($ty:ty,$e5:expr) => {
            for bits in 0..=u8::MAX {
                let x = <$ty>::from_bits(bits);
                for mode in [
                    RoundMode::NearestEven,
                    RoundMode::NearestAway,
                    RoundMode::TowardZero,
                    RoundMode::Up,
                    RoundMode::Down,
                ] {
                    let op = Round(mode);
                    let expected: $ty = if $e5 && bits & 0x7f == 0x7c {
                        x
                    } else if clumsy_compute::FP16_NATIVE {
                        op.scalar(x.conv::<F16>()).conv()
                    } else {
                        op.scalar(x.to_f32()).conv()
                    };
                    let got = op.scalar(x);
                    assert!(got.to_bits() == expected.to_bits() || got.is_nan() && expected.is_nan());
                }
                for policy in [Policy::Full, Policy::Approx] {
                    let op = Recip(policy);
                    let expected: $ty = if $e5 && bits & 0x7f == 0 {
                        <$ty>::from_bits(0x7c | (bits & 0x80))
                    } else if clumsy_compute::FP16_NATIVE {
                        op.scalar(x.conv::<F16>()).conv()
                    } else {
                        op.scalar(x.to_f32()).conv()
                    };
                    let got = op.scalar(x);
                    assert!(got.to_bits() == expected.to_bits() || got.is_nan() && expected.is_nan());
                }
            }
        };
    }
    check!(F8E4M3FN, false);
    check!(F8E5M2, true);
}
