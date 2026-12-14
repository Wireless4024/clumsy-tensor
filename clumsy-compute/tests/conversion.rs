#![feature(const_trait_impl)]
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
    FiniteFloat,
    Float,
    FloatBits,
    FloatConstants,
    IeeeFloat,
    Scalar,
    ScalarBits,
};

#[test]
fn target_profile_matches_the_compiled_host_half_arithmetic_policy() {
    // Read rustc's actual source cfgs independently of the build script's environment.
    let features = [
        (cfg!(all(target_arch = "aarch64", target_feature = "fp16")), "fp16"),
        (
            cfg!(all(target_arch = "x86_64", target_feature = "avx512fp16")),
            "avx512fp16",
        ),
        (cfg!(all(target_arch = "riscv64", target_feature = "zfh")), "zfh"),
    ]
    .into_iter()
    .filter_map(|(enabled, name)| enabled.then_some(name))
    .collect::<Vec<_>>()
    .join(",");
    let profile = clumsy_rustflags::TargetProfile::from_rustflags(std::env::consts::ARCH, "", &features, false);
    assert_eq!(clumsy_compute::FP16_NATIVE, profile.capabilities().half_arithmetic());
}

#[test]
fn const_representation_and_capability_constants_are_real_values() {
    const fn bits<T: [const] ScalarBits>(x: T::Bits) -> T {
        T::from_bits(x)
    }
    const fn nan<T: [const] FloatBits>(x: T) -> bool {
        x.is_nan()
    }
    const H: F16 = bits::<F16>(0x3c00);
    const N: bool = nan::<F16>(F16::NAN);
    assert_eq!(H, F16::ONE);
    const {
        assert!(N);
    }
    fn ordinary<T: Float>() -> T {
        T::NAN
    }
    fn finite<T: FiniteFloat>() -> T {
        T::ZERO
    }
    assert!(ordinary::<F16>().is_nan());
    assert!(ordinary::<F8E4M3FN>().is_nan());
    assert_eq!(finite::<F4E2M1FN>().to_bits(), 0);
    assert_eq!(<F16 as IeeeFloat>::INFINITY.to_bits(), 0x7c00);
    assert_eq!(<BF16 as FloatConstants>::ONE.to_bits(), 0x3f80);
    assert_eq!(<F4E2M1FN as FloatConstants>::EPSILON.to_f32(), 0.5);
    let scale = bits::<F8E8M0FNU>(0);
    assert_eq!(scale.to_f32(), f32::from_bits(0x0040_0000));
}

#[test]
fn all_supported_conversion_pairs_typecheck_without_blanket_promotion() {
    fn pair<A: Scalar + CastImpl<B>, B: Scalar>() {}
    macro_rules! targets {
        ($s:ty) => {{
            pair::<$s, u8>();
            pair::<$s, i8>();
            pair::<$s, u16>();
            pair::<$s, i16>();
            pair::<$s, u32>();
            pair::<$s, i32>();
            pair::<$s, u64>();
            pair::<$s, i64>();
            pair::<$s, f32>();
            pair::<$s, f64>();
            pair::<$s, F16>();
            pair::<$s, BF16>();
            pair::<$s, F8E4M3FN>();
            pair::<$s, F8E5M2>();
            pair::<$s, F4E2M1FN>();
        }};
    }
    targets!(u8);
    targets!(i8);
    targets!(u16);
    targets!(i16);
    targets!(u32);
    targets!(i32);
    targets!(u64);
    targets!(i64);
    targets!(f32);
    targets!(f64);
    targets!(F16);
    targets!(BF16);
    targets!(F8E4M3FN);
    targets!(F8E5M2);
    targets!(F4E2M1FN);
    pair::<f32, F8E8M0FNU>();
    pair::<f64, F8E8M0FNU>();
    pair::<F16, F8E8M0FNU>();
    pair::<BF16, F8E8M0FNU>();
    pair::<F8E8M0FNU, f32>();
    pair::<F8E8M0FNU, f64>();
    pair::<F8E8M0FNU, F8E8M0FNU>();
}

#[test]
fn cast_policy_and_identity_are_explicit() {
    for bits in 0..=u16::MAX {
        let h = F16::from_bits(bits);
        let identity: F16 = h.conv();
        assert_eq!(identity.to_bits(), bits);
        let e4: F8E4M3FN = h.conv();
        let e5: F8E5M2 = h.conv();
        let b: BF16 = h.conv();
        if !h.is_nan() {
            assert_eq!(e4.to_bits(), F8E4M3FN::from_f32_saturating(h.to_f32()).to_bits());
            assert_eq!(e5.to_bits(), F8E5M2::from_f32_saturating(h.to_f32()).to_bits());
            assert_eq!(b.to_bits(), BF16::from_f32(h.to_f32()).to_bits());
        } else {
            assert!(e4.is_nan() && e5.is_nan() && b.is_nan());
        }
    }
    for bits in 0..=u8::MAX {
        let a = F8E4M3FN::from_bits(bits);
        let b = F8E5M2::from_bits(bits);
        let h: F16 = a.conv();
        let j: F16 = b.conv();
        if a.is_nan() {
            assert!(h.is_nan());
        } else {
            assert_eq!(h.to_f32().to_bits(), a.to_f32().to_bits());
        }
        if b.is_nan() {
            assert!(j.is_nan());
        } else {
            assert_eq!(j.to_f32().to_bits(), b.to_f32().to_bits());
        }
    }
    assert_eq!(f32::NAN.conv::<i32>(), 0);
    assert_eq!(f64::INFINITY.conv::<u64>(), u64::MAX);
    assert_eq!(i64::MIN.conv::<u8>(), 0);
    assert_eq!(1000.0f32.conv::<F8E4M3FN>(), F8E4M3FN::MAX);
    assert_eq!(f32::NAN.conv::<F4E2M1FN>(), F4E2M1FN::MAX);
}

#[test]
fn integer_rounding_avoids_an_intermediate_float_tie() {
    // Nearby integer pairs in BF16's range: compare exact integer distances to
    // the two decoded endpoints, not a second implementation of its bit shifts.
    for code in 0x4380u16..0x5f7f {
        let lo = BF16::from_bits(code).to_f64() as u128;
        let hi = BF16::from_bits(code + 1).to_f64() as u128;
        if hi <= lo || hi > u64::MAX as u128 {
            continue;
        }
        let mid = (lo + hi) / 2;
        for value in [mid.saturating_sub(1), mid, mid + 1] {
            if value > u64::MAX as u128 {
                continue;
            }
            let dl = value.abs_diff(lo);
            let dh = value.abs_diff(hi);
            let expected = if dl < dh {
                code
            } else if dh < dl {
                code + 1
            } else {
                code + (code & 1)
            };
            assert_eq!(
                (value as u64).conv::<BF16>().to_bits(),
                expected,
                "code={code:x} value={value}"
            );
            // Sources of 32 bits and below convert through F32; the same ties hold.
            if let Ok(word) = u32::try_from(value) {
                assert_eq!(word.conv::<BF16>().to_bits(), expected, "u32 value={value}");
            }
            if let Ok(word) = i32::try_from(value) {
                assert_eq!(word.conv::<BF16>().to_bits(), expected, "i32 value={value}");
                assert_eq!(
                    (-word).conv::<BF16>().to_bits(),
                    expected | 0x8000,
                    "i32 value=-{value}"
                );
            }
        }
    }
    for value in i16::MIN..=i16::MAX {
        let wide = i64::from(value);
        assert_eq!(value.conv::<F16>().to_bits(), wide.conv::<F16>().to_bits());
        assert_eq!(value.conv::<BF16>().to_bits(), wide.conv::<BF16>().to_bits());
        let (byte, unsigned) = (value as i8, value as u16);
        assert_eq!(byte.conv::<F16>().to_bits(), i64::from(byte).conv::<F16>().to_bits());
        assert_eq!(byte.conv::<BF16>().to_bits(), i64::from(byte).conv::<BF16>().to_bits());
        assert_eq!(
            unsigned.conv::<F16>().to_bits(),
            u64::from(unsigned).conv::<F16>().to_bits()
        );
        assert_eq!(
            unsigned.conv::<BF16>().to_bits(),
            u64::from(unsigned).conv::<BF16>().to_bits()
        );
        let small = value as u8;
        assert_eq!(small.conv::<F16>().to_bits(), u64::from(small).conv::<F16>().to_bits());
        assert_eq!(
            small.conv::<BF16>().to_bits(),
            u64::from(small).conv::<BF16>().to_bits()
        );
    }
    for value in -65536i64..65536 {
        assert_eq!(value.conv::<F16>().to_bits(), F16::from_f64(value as f64).to_bits());
        assert_eq!(
            value.conv::<F8E4M3FN>().to_bits(),
            F8E4M3FN::from_f64_saturating(value as f64).to_bits()
        );
    }
    assert_eq!(u64::MAX.conv::<BF16>().to_bits(), 0x5f80); // 2^64
    assert_eq!(i64::MIN.conv::<BF16>().to_bits(), 0xdf00); // -2^63
}

/// The finite code whose magnitude is nearest to `value`; `magnitudes[code]` is in units of
/// `2^-shift`. A tie takes the even code, and a value past the last magnitude takes the last code.
fn nearest_finite_code(value: u64, shift: u32, magnitudes: &[u64]) -> u8 {
    let scaled = (value as u128) << shift;
    let above = magnitudes.partition_point(|&magnitude| magnitude as u128 <= scaled);
    if above == magnitudes.len() {
        return (above - 1) as u8;
    }
    let below = above - 1;
    let (down, up) = (scaled - magnitudes[below] as u128, magnitudes[above] as u128 - scaled);
    if down < up || (down == up && below % 2 == 0) {
        below as u8
    } else {
        above as u8
    }
}

#[test]
fn integer_casts_to_e5m2_and_fp4_take_the_nearest_finite_code() {
    // Magnitudes written from the format definitions, not from the encoders:
    // E5M2 in units of 2^-16 by exponent and two-bit mantissa, FP4 in halves.
    let e5m2: Vec<u64> = (0..=0x7bu64)
        .map(|code| match (code >> 2, code & 3) {
            (0, mantissa) => mantissa,
            (exponent, mantissa) => (4 + mantissa) << (exponent - 1),
        })
        .collect();
    let fp4 = [0u64, 1, 2, 3, 4, 6, 8, 12];
    for (code, &magnitude) in e5m2.iter().enumerate() {
        assert_eq!(F8E5M2::from_bits(code as u8).to_f64() * 65536., magnitude as f64);
    }
    for (code, &magnitude) in fp4.iter().enumerate() {
        assert_eq!(F4E2M1FN::from_bits(code as u8).to_f64() * 2., magnitude as f64);
    }
    // The range passes E5M2's largest finite value, 57,344, and 61,440, where
    // rounding without saturation would overflow.
    macro_rules! sources {
        ($($source:ty),+) => {$(
            let values = (-70_000i64..=70_000)
                .filter_map(|value| <$source>::try_from(value).ok())
                .chain([<$source>::MIN, <$source>::MAX]);
            for value in values {
                let negative = u8::from((value as i128) < 0);
                let magnitude = (value as i128).unsigned_abs() as u64;
                assert_eq!(
                    value.conv::<F8E5M2>().to_bits(),
                    nearest_finite_code(magnitude, 16, &e5m2) | (negative << 7),
                    "{} {value} to F8E5M2",
                    stringify!($source)
                );
                assert_eq!(
                    value.conv::<F4E2M1FN>().to_bits(),
                    nearest_finite_code(magnitude, 1, &fp4) | (negative << 3),
                    "{} {value} to F4E2M1FN",
                    stringify!($source)
                );
            }
        )+};
    }
    sources!(u8, u16, u32, u64, i8, i16, i32, i64);
}

#[test]
fn ordinary_half_casts_round_the_original_input() {
    let mid = 1.0f64 + 1.0 / 2048.0; // halfway between F16 0x3c00 and 0x3c01
    let above = f64::from_bits(mid.to_bits() + 1);
    for (x, bits) in [(mid, 0x3c00), (above, 0x3c01), (-mid, 0xbc00), (-above, 0xbc01)] {
        assert_eq!(F16::from_f64(core::hint::black_box(x)).to_bits(), bits);
    }
    assert_eq!(F16::from_f32(core::hint::black_box(above as f32)).to_bits(), 0x3c00);
}

#[test]
fn host_half_casts_retain_f32_product_rounding() {
    // The exact product is 1 + 2^-11 + 2^-24. F32 first rounds to the
    // even half midpoint; a single rounding of the exact product would differ.
    let a = core::hint::black_box(f32::from_bits(0x3f80_0800));
    for (value, expected) in [(a * a, 0x3c00), (-a * a, 0xbc00)] {
        assert_eq!(F16::from_f32(value).to_bits(), expected);
    }
    assert_eq!(F16::from_f64(f64::from(a) * f64::from(a)).to_bits(), 0x3c01);
}
