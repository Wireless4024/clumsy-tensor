use clumsy_compute::{
    BF16,
    DType,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
    Scalar,
};

// Independent exponent/significand equation, not the converter's bit assembly.
fn value(code: u16, e: u32, m: u32, bias: i32, finite_nan: bool) -> f32 {
    let sign_bit = 1 << (e + m);
    let magnitude = code & (sign_bit - 1);
    let exponent = magnitude >> m;
    let fraction = magnitude & ((1 << m) - 1);
    if (finite_nan && magnitude == sign_bit - 1) || (!finite_nan && exponent == (1 << e) - 1 && fraction != 0) {
        return f32::NAN;
    }
    let sign = if code & sign_bit == 0 { 1.0 } else { -1.0 };
    if !finite_nan && exponent == (1 << e) - 1 {
        return sign as f32 * f32::INFINITY;
    }
    let absolute = if exponent == 0 {
        f64::from(fraction) * 2.0f64.powi(1 - bias - m as i32)
    } else {
        (1.0 + f64::from(fraction) / f64::from(1 << m)) * 2.0f64.powi(i32::from(exponent) - bias)
    };
    (sign * absolute) as f32
}

macro_rules! exhaustive {
    ($name:ident, $ty:ty, $bits:ty, $e:literal, $m:literal, $bias:literal, $kind:literal) => {
        #[test]
        fn $name() {
            for code in 0..=<$bits>::MAX {
                let x = <$ty>::from_bits(code);
                assert_eq!(x.to_bits(), code);
                let expected = value(code as u16, $e, $m, $bias, $kind);
                if expected.is_nan() {
                    assert!(x.is_nan());
                    assert!(x.to_f32().is_nan());
                    continue;
                }
                assert_eq!(x.to_f32().to_bits(), expected.to_bits(), "code={code:x}");
                assert_eq!(
                    <$ty>::from_f32(expected).to_bits(),
                    code,
                    "F32 roundtrip {code:x}"
                );
                assert_eq!(
                    <$ty>::from_f64(expected as f64).to_bits(),
                    code,
                    "F64 roundtrip {code:x}"
                );
            }
            for code in 0..<$ty>::MAX.to_bits() {
                let a = value(code as u16, $e, $m, $bias, $kind) as f64;
                let b = value(code as u16 + 1, $e, $m, $bias, $kind) as f64;
                let middle = (a + b) * 0.5;
                let even = code + (code & 1);
                for sign in [1.0, -1.0] {
                    let sign_bit = if sign < 0.0 { 1 << ($e + $m) } else { 0 };
                    assert_eq!(
                        <$ty>::from_f64(sign * middle).to_bits(),
                        even | sign_bit,
                        "tie {code:x}"
                    );
                    assert_eq!(
                        <$ty>::from_f64(sign * f64::from_bits(middle.to_bits() - 1)).to_bits(),
                        code | sign_bit
                    );
                    assert_eq!(
                        <$ty>::from_f64(sign * f64::from_bits(middle.to_bits() + 1)).to_bits(),
                        (code + 1) | sign_bit
                    );
                }
                let mid32 = middle as f32;
                assert_eq!(<$ty>::from_f32(mid32).to_bits(), even, "F32 tie {code:x}");
                if mid32 > 0.0 {
                    assert_eq!(
                        <$ty>::from_f32(f32::from_bits(mid32.to_bits() - 1)).to_bits(),
                        code
                    );
                    assert_eq!(
                        <$ty>::from_f32(f32::from_bits(mid32.to_bits() + 1)).to_bits(),
                        code + 1
                    );
                }
            }
        }
    };
}
exhaustive!(binary16_encodings_and_rounding, F16, u16, 5, 10, 15, false);
exhaustive!(bfloat16_encodings_and_rounding, BF16, u16, 8, 7, 127, false);
exhaustive!(e4m3fn_encodings_and_rounding, F8E4M3FN, u8, 4, 3, 7, true);
exhaustive!(e5m2_encodings_and_rounding, F8E5M2, u8, 5, 2, 15, false);

#[test]
fn bfloat16_f32_negative_ties_overflow_and_nan_class() {
    for (input, expected) in [
        (0x8000_8000, 0x8000),
        (0x8000_8001, 0x8001),
        (0x8001_8000, 0x8002),
        (0x807f_8000, 0x8080),
        (0x7f7f_7fff, 0x7f7f),
        (0x7f7f_8000, 0x7f80),
        (0xff7f_8000, 0xff80),
        (0x7f80_0000, 0x7f80),
        (0xff80_0000, 0xff80),
    ] {
        assert_eq!(BF16::from_f32(f32::from_bits(input)).to_bits(), expected, "{input:x}");
    }
    for input in [0x7f80_0001, 0xff80_0001, 0x7fff_ffff, 0xffff_ffff] {
        assert!(BF16::from_f32(f32::from_bits(input)).is_nan());
    }
}

#[test]
fn exceptional_values_and_overflow_are_explicit() {
    assert_eq!(F16::MAX.to_f32(), 65504.0);
    assert_eq!(F8E4M3FN::MAX.to_f32(), 448.0);
    assert_eq!(F8E5M2::MAX.to_f32(), 57344.0);
    assert_eq!(F16::from_f32(65520.0).to_f32(), f32::INFINITY);
    assert_eq!(F16::from_f32_saturating(65520.0), F16::MAX);
    assert_eq!(F16::from_f32_saturating(f32::NEG_INFINITY), F16::MIN);
    assert!(F16::from_f32_saturating(f32::NAN).is_nan());
    assert_eq!(F8E4M3FN::from_f32(464.0), F8E4M3FN::MAX);
    assert!(F8E4M3FN::from_f32(465.0).is_nan());
    assert!(F8E5M2::from_f32(61440.0).is_infinite());
    assert_eq!(F8E4M3FN::from_f32(-0.0).to_bits(), 0x80);
    assert_eq!(F16::from_bits(0x8000), F16::ZERO);
    assert_ne!(F16::NAN, F16::NAN);
    assert_eq!(F16::NAN.partial_cmp(&F16::ZERO), None);
}

#[test]
fn fp4_all_codes_and_midpoints_without_implicit_packing() {
    let expected = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for code in 0u8..16 {
        let x = F4E2M1FN::from_bits(code);
        let value = if code < 8 {
            expected[code as usize]
        } else {
            -expected[(code - 8) as usize]
        };
        assert_eq!(x.to_f32().to_bits(), value.to_bits());
        assert_eq!(x.to_f16().to_f32().to_bits(), value.to_bits());
        assert_eq!(F4E2M1FN::from_f32(value).to_bits(), code);
        assert_eq!(F4E2M1FN::from_f64(value as f64).to_bits(), code);
        assert_eq!(F4E2M1FN::from_bits(code | 0xf0).to_bits(), code);
    }
    for i in 0..7 {
        let middle = f64::from(expected[i] + expected[i + 1]) * 0.5;
        assert_eq!(F4E2M1FN::from_f64(middle).to_bits(), (i + (i & 1)) as u8);
        assert_eq!(
            F4E2M1FN::from_f64(f64::from_bits(middle.to_bits() - 1)).to_bits(),
            i as u8
        );
        assert_eq!(
            F4E2M1FN::from_f64(f64::from_bits(middle.to_bits() + 1)).to_bits(),
            i as u8 + 1
        );
    }
    assert_eq!(F4E2M1FN::from_f32(f32::NAN), F4E2M1FN::MAX);
    assert_eq!(F4E2M1FN::from_f32(f32::INFINITY), F4E2M1FN::MAX);
    assert_eq!(F4E2M1FN::from_f32(f32::NEG_INFINITY), F4E2M1FN::MIN);
}

#[test]
fn exponent_scales_keep_checked_and_cuda_saturating_conversions_distinct() {
    for code in 0u8..255 {
        let x = F8E8M0FNU::from_bits(code);
        assert_eq!(x.to_f64(), 2.0f64.powi(i32::from(code) - 127));
        assert_eq!(F8E8M0FNU::from_f32_round_up(x.to_f32()).unwrap().to_bits(), code);
        assert_eq!(F8E8M0FNU::from_f64_saturating(-x.to_f64()).to_bits(), code);
        if code < 254 {
            let above = f32::from_bits(x.to_f32().to_bits() + 1);
            assert_eq!(F8E8M0FNU::from_f32_round_up(above).unwrap().to_bits(), code + 1);
            let above64 = f64::from_bits(x.to_f64().to_bits() + 1);
            assert_eq!(F8E8M0FNU::from_f64_saturating(above64).to_bits(), code + 1);
        }
    }
    for invalid in [0.0, -0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert!(F8E8M0FNU::from_f32_round_up(invalid).is_err());
    }
    for zero in [0.0, -0.0, f32::from_bits(1)] {
        assert_eq!(F8E8M0FNU::from_f32_saturating(zero), F8E8M0FNU::MIN_POSITIVE);
    }
    for inf in [f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(F8E8M0FNU::from_f32_saturating(inf), F8E8M0FNU::MAX);
    }
    assert_eq!(F8E8M0FNU::from_f32_saturating(-1.25).to_f32(), 2.0);
    assert!(F8E8M0FNU::from_f32_saturating(f32::NAN).is_nan());
    assert_ne!(F8E8M0FNU::NAN, F8E8M0FNU::NAN);
}

#[test]
fn physical_scalar_size_and_encoding_width_are_distinct() {
    fn check<T: Scalar>(dtype: DType, bytes: usize, bits: u64) {
        assert_eq!(T::DTYPE, dtype);
        assert_eq!(size_of::<T>(), bytes);
        assert_eq!(dtype.size_in_bytes(), bytes);
        assert_eq!(dtype.bit_width(), bits);
    }
    check::<F16>(DType::F16, 2, 16);
    check::<BF16>(DType::BF16, 2, 16);
    check::<F8E4M3FN>(DType::F8E4M3FN, 1, 8);
    check::<F8E5M2>(DType::F8E5M2, 1, 8);
    check::<F8E8M0FNU>(DType::F8E8M0FNU, 1, 8);
    check::<F4E2M1FN>(DType::F4E2M1FN, 1, 4);
    for n in 0..100 {
        assert_eq!(DType::F4E2M1FN.storage_bytes(n), Some(n));
    }
    assert_eq!(DType::F4E2M1FN.storage_bytes(usize::MAX), Some(usize::MAX));
    assert_eq!(DType::F16.storage_bytes(usize::MAX), None);
    assert_eq!(DType::F16.storage_bytes(3), Some(6));
}
