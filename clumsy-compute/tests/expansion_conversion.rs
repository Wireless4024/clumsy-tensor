use clumsy_compute::{
    Cast,
    ExpansionCastError,
    FloatExpansion32 as E32,
    FloatExpansion64 as E64,
};

#[test]
fn scalar_rounds_exact_sum_once() {
    assert_eq!(
        E64 {
            limbs: [1.0 + 2f64.powi(-24), 2f64.powi(-54)]
        }
        .conv::<f32>()
        .to_bits(),
        0x3f800001
    );
    assert_eq!(
        E32 {
            limbs: [1.0, 2f32.powi(-24), 2f32.powi(-50), 0.0]
        }
        .conv::<f32>()
        .to_bits(),
        0x3f800001
    );
    assert_eq!(
        E64 {
            limbs: [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX]
        }
        .conv::<f64>()
        .to_bits(),
        0
    );
    assert_eq!(
        E64 {
            limbs: [f64::from_bits(1), -0.0]
        }
        .conv::<f64>()
        .to_bits(),
        1
    );
    assert_eq!(
        E64 {
            limbs: [-f64::from_bits(1), 0.0]
        }
        .conv::<f32>()
        .to_bits(),
        0x80000000
    );
    assert_eq!(
        E64 {
            limbs: [2f64.powi(-150), 0.0]
        }
        .conv::<f32>()
        .to_bits(),
        0
    );
    assert_eq!(
        E64 {
            limbs: [2f64.powi(-150), f64::from_bits(1)]
        }
        .conv::<f32>()
        .to_bits(),
        1
    );
    assert_eq!(
        E64 {
            limbs: [f64::MAX, f64::MAX]
        }
        .conv::<f64>(),
        f64::INFINITY
    );
}

#[test]
fn checked_conversion_reencodes_exact_residual() {
    let value = E64 {
        limbs: [1.0 + 2f64.powi(-30), 0.0],
    }
    .try_conv::<E32<2>>()
    .unwrap();
    assert_eq!(value.limbs, [1.0, 2f32.powi(-30)]);
    // The third limb is 2^-140. `powi` would compute 2^140, which overflows F32, and return its reciprocal +0
    // unless the compiler folds the call.
    let value = E32 {
        limbs: [1.0, 2f32.powi(-70), f32::MIN_POSITIVE / 16384., 0.0],
    }
    .try_conv::<E64<2>>()
    .unwrap();
    assert_eq!(value.limbs, [1.0, 2f64.powi(-70)]);
    let value = E32 {
        limbs: [f32::MAX, f32::from_bits(1)],
    }
    .try_conv::<E32<4>>()
    .unwrap();
    assert_eq!(value.limbs.map(f32::to_bits), [f32::MAX.to_bits(), 1, 0, 0]);
    assert_eq!(f64::MAX.try_conv::<E32<4>>(), Err(ExpansionCastError::Overflow));
    assert_eq!(f32::INFINITY.try_conv::<E64<2>>(), Err(ExpansionCastError::NonFinite));
    assert_eq!(
        E64 {
            limbs: [f64::MAX, f64::MAX]
        }
        .try_conv::<E64<4>>(),
        Err(ExpansionCastError::Overflow)
    );
    assert_eq!(
        E64 {
            limbs: [-f64::from_bits(1), 0.0]
        }
        .try_conv::<E32<2>>()
        .unwrap()
        .limbs
        .map(f32::to_bits),
        [0x80000000, 0]
    );
}

#[test]
fn an_exact_zero_converts_with_the_sign_of_its_leading_limb() {
    const F32_SIGN: u32 = 1 << 31;
    const F64_SIGN: u64 = 1 << 63;
    let embedded = (-0f64).try_conv::<E64<2>>().unwrap();
    assert_eq!(embedded.limbs.map(f64::to_bits), [F64_SIGN, 0]);
    assert_eq!(
        embedded.limbs.map(f64::to_bits),
        E64::<2>::from(-0.).limbs.map(f64::to_bits)
    );
    assert_eq!(embedded.conv::<f64>().to_bits(), F64_SIGN);
    assert_eq!(
        (-0f32).try_conv::<E32<4>>().unwrap().limbs.map(f32::to_bits),
        [F32_SIGN, 0, 0, 0]
    );
    let zeros = E64 { limbs: [-0., -0.] };
    assert_eq!(zeros.conv::<f64>().to_bits(), F64_SIGN);
    assert_eq!(zeros.conv::<f32>().to_bits(), F32_SIGN);
    assert_eq!(
        zeros.try_conv::<E32<4>>().unwrap().limbs.map(f32::to_bits),
        [F32_SIGN, 0, 0, 0]
    );
    // Only the leading limb decides, and cancellation is not a signed zero.
    assert_eq!(E64 { limbs: [0., -0.] }.conv::<f64>().to_bits(), 0);
    assert_eq!(E64 { limbs: [-1., 1.] }.conv::<f64>().to_bits(), 0);
    assert_eq!(E64 { limbs: [1., -1.] }.conv::<f32>().to_bits(), 0);
    assert_eq!(
        E64 {
            limbs: [-0., 1., -1., 0.]
        }
        .conv::<f64>()
        .to_bits(),
        F64_SIGN
    );
    // An exact negative value leaves `+0` trailing limbs.
    assert_eq!(
        (-1f64).try_conv::<E64<2>>().unwrap().limbs.map(f64::to_bits),
        [(-1f64).to_bits(), 0]
    );
}

#[test]
fn scalar_special_classes_and_identity_are_explicit() {
    assert!(
        E32 {
            limbs: [f32::INFINITY, f32::NEG_INFINITY]
        }
        .conv::<f64>()
        .is_nan()
    );
    assert_eq!(
        E64 {
            limbs: [f64::NEG_INFINITY, 0.0]
        }
        .conv::<f32>(),
        f32::NEG_INFINITY
    );
    let raw = E32 {
        limbs: [f32::from_bits(0x7fa00042), -0.0, 4.0, -4.0],
    };
    assert_eq!(
        raw.conv::<E32<4>>().limbs.map(f32::to_bits),
        raw.limbs.map(f32::to_bits)
    );
    assert_eq!(raw.try_conv::<E64<4>>(), Err(ExpansionCastError::NonFinite));
}

#[path = "support/expansion_fixtures.rs"]
mod fixture;
#[test]
fn every_exported_pair_matches_independent_rational_oracle() {
    use clumsy_compute::{
        CastImpl,
        Scalar,
        TryCastImpl,
    };
    use fixture::Value;
    fn scalar<S: Value + CastImpl<D>, D: Value>(case: &fixture::Case, expected: &fixture::Expected) {
        assert_eq!(
            S::decode(&case.bytes).conv::<D>().bytes(),
            expected.bytes,
            "{:?} -> {:?}: {:?}",
            case.dtype,
            expected.dtype,
            case.bytes
        );
    }
    fn checked<S: Value + TryCastImpl<D, Error = ExpansionCastError>, D: Value>(
        case: &fixture::Case,
        expected: &fixture::Expected,
    ) {
        match S::decode(&case.bytes).try_conv::<D>() {
            Ok(value) => {
                assert_eq!(expected.status, 0);
                assert_eq!(
                    value.bytes(),
                    expected.bytes,
                    "{:?} -> {:?}: {:?}",
                    case.dtype,
                    expected.dtype,
                    case.bytes
                );
            }
            Err(error) => assert_eq!(
                error as u8, expected.status,
                "{:?} -> {:?}: {:?}",
                case.dtype, expected.dtype, case.bytes
            ),
        }
    }
    fn verify(case: &fixture::Case, expected: &fixture::Expected) {
        macro_rules! scalar_source {
            ($S:ty) => {
                if case.dtype == <$S>::DTYPE {
                    if expected.dtype == clumsy_compute::DType::F32 {
                        return scalar::<$S, f32>(case, expected);
                    }
                    if expected.dtype == clumsy_compute::DType::F64 {
                        return scalar::<$S, f64>(case, expected);
                    }
                }
            };
        }
        scalar_source!(E32<2>);
        scalar_source!(E32<4>);
        scalar_source!(E64<2>);
        scalar_source!(E64<4>);
        macro_rules! checked_source {($S:ty; $($D:ty),+)=>{$(
            if case.dtype==<$S>::DTYPE && expected.dtype==<$D>::DTYPE {return checked::<$S,$D>(case,expected);}
        )+};}
        checked_source!(f32; E32<2>,E32<4>,E64<2>,E64<4>);
        checked_source!(f64; E32<2>,E32<4>,E64<2>,E64<4>);
        checked_source!(E32<2>; E32<4>,E64<2>,E64<4>);
        checked_source!(E32<4>; E32<2>,E64<2>,E64<4>);
        checked_source!(E64<2>; E32<2>,E32<4>,E64<4>);
        checked_source!(E64<4>; E32<2>,E32<4>,E64<2>);
        panic!("uncovered oracle pair {:?} -> {:?}", case.dtype, expected.dtype);
    }
    let mut conversions = 0;
    for case in fixture::cases() {
        for expected in &case.expected {
            verify(&case, expected);
            conversions += 1;
        }
    }
    assert_eq!(conversions, 2080);
}
