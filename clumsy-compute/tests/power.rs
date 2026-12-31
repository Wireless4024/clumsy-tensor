use clumsy_compute::{
    BF16,
    Cast,
    Contiguous,
    F8E4M3FN,
    F8E5M2,
    F16,
    RawTensor,
    Simd128,
    ops::{
        BinaryOp,
        Cube,
        Powf,
        Powi,
        Sqr,
        UnaryOp,
    },
};

#[test]
fn integer_square_cube_wrap_with_an_independent_wider_bit_oracle() {
    macro_rules! integer {
        ($ty:ty) => {{
            let mask = (1u128 << (<$ty>::BITS)) - 1;
            for value in [0, 1, 2, 3, <$ty>::MIN, <$ty>::MAX, <$ty>::MAX / 2] {
                let bits = value as u128 & mask;
                let square = bits.wrapping_mul(bits) & mask;
                let cube = square.wrapping_mul(bits) & mask;
                assert_eq!(Sqr.scalar(value) as u128 & mask, square);
                assert_eq!(Cube.scalar(value) as u128 & mask, cube);
            }
        }};
    }
    integer!(u8);
    integer!(i8);
    integer!(u16);
    integer!(i16);
    integer!(u32);
    integer!(i32);
    integer!(u64);
    integer!(i64);
}

#[test]
fn cube_uses_algebraic_wide_and_stored_narrow_products() {
    #[cfg(feature = "strict-math")]
    for bits in [
        0, 0x80000000, 1, 0x80000001, 0x3f800000, 0xbf800000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000,
        0x7fc12345,
    ] {
        let x = f32::from_bits(bits);
        let actual = Cube.scalar(x);
        let want = (x * x) * x;
        assert!(actual.to_bits() == want.to_bits() || actual.is_nan() && want.is_nan());
    }
    #[cfg(feature = "strict-math")]
    assert_eq!(Cube.scalar(-0.0f32).to_bits(), (-0.0f32).to_bits());
    #[cfg(feature = "strict-math")]
    assert_eq!(Sqr.scalar(-0.0f32).to_bits(), 0);
    for x in [-8.0f32, -2.0, -0.5, 0.0, 0.5, 2.0, 8.0] {
        assert_eq!(Cube.scalar(x), x * x * x);
        assert_eq!(Sqr.scalar(x), x * x);
    }
    macro_rules! narrow {
        ($ty:ty,$count:expr) => {{
            for bits in 0u32..$count {
                let x = <$ty>::from_bits(bits as _);
                let want = (x * x) * x;
                let got = Cube.scalar(x);
                assert!(got.to_bits() == want.to_bits() || got.to_f32().is_nan() && want.to_f32().is_nan());
            }
        }};
    }
    narrow!(F16, 65536);
    narrow!(BF16, 65536);
    narrow!(F8E4M3FN, 256);
    narrow!(F8E5M2, 256);
}

#[test]
fn powf_retains_reference_exponent_types_and_special_values() {
    let bases = [
        -2.0f32,
        -1.0,
        -0.0,
        0.0,
        0.5,
        1.0,
        2.0,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let exponents = [
        -3.0f32,
        -0.5,
        -0.0,
        0.0,
        0.3333,
        0.5,
        1.0,
        3.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for x in bases {
        for n in exponents {
            let want = libm::powf(x, n);
            let actual = Powf.scalar(x, n);
            assert!(actual.to_bits() == want.to_bits() || actual.is_nan() && want.is_nan());
            let raw = libm::exp2f(libm::log2f(x) * n);
            let actual = Powf.approx(x, n);
            assert!(actual.to_bits() == raw.to_bits() || actual.is_nan() && raw.is_nan());
        }
    }
    assert_eq!(Powf.scalar(1.0 + f64::EPSILON, 1.0f64), 1.0 + f64::EPSILON);
    assert_eq!(Powf.scalar(-2.0f64, 3.0f64), -8.0);
    assert!(Powf.approx(-2.0f32, 3.0f32).is_nan());
    assert_eq!(
        Powf.scalar(F16::from_f32(4.0), 0.5f32).to_bits(),
        F16::from_f32(2.0).to_bits()
    );
    assert_eq!(Powf.scalar(F8E5M2::from_bits(0x80), -3.0f32).to_bits(), 0xfc);
    assert_eq!(Powf.scalar(F8E5M2::from_bits(0x7b), 2.0f32).to_bits(), 0x7b);
    assert_eq!(Powf.scalar(F8E5M2::from_bits(0x7c), 2.0f32).to_bits(), 0x7c);
    assert_eq!(Powf.vector128(Simd128::splat(4.0f32), Simd128::splat(0.5f32)), [2.0; 4]);
}

#[test]
fn powi_never_converts_or_sign_reinterprets_its_u32_exponent() {
    let exponents = [
        0u32,
        1,
        2,
        3,
        31,
        32,
        63,
        64,
        16_777_216,
        16_777_217,
        2_147_483_648,
        2_147_483_649,
        u32::MAX,
    ];
    for n in exponents {
        let sign = if n & 1 == 0 { 1.0f32 } else { -1.0 };
        assert_eq!(Powi.scalar(-1.0f32, n), sign);
        assert_eq!(Powi.scalar(-1.0f64, n), f64::from(sign));
        assert_eq!(Powi.scalar(F16::from_f32(-1.0), n).to_f32(), sign);
        assert_eq!(Powi.scalar(BF16::from_f32(-1.0), n).to_f32(), sign);
        assert_eq!(Powi.scalar(F8E4M3FN::from_f32(-1.0), n).to_f32(), sign);
        assert_eq!(Powi.scalar(F8E5M2::from_f32(-1.0), n).to_f32(), sign);
        if n != 0 {
            #[cfg(feature = "strict-math")]
            assert_eq!(
                Powi.scalar(-0.0f32, n).to_bits(),
                if n & 1 == 0 { 0 } else { 0x80000000 }
            );
            assert_eq!(Powi.scalar(-0.0f32, n), 0.0);
            assert_eq!(
                Powi.scalar(f32::NEG_INFINITY, n),
                if n & 1 == 0 { f32::INFINITY } else { f32::NEG_INFINITY }
            );
        }
    }
    for x in [0.0f32, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(Powi.scalar(x, 0u32), 1.0);
    }
    assert_eq!(Powi.scalar(F8E5M2::from_bits(0x7c), 3u32).to_bits(), 0x7c);
    assert_eq!(Powi.scalar(F8E5M2::from_bits(0xfc), 2u32).to_bits(), 0x7c);
    assert_eq!(Powi.scalar(F8E5M2::from_bits(0x7f), 0u32).to_f32(), 1.0);
}

#[test]
fn powi_preserves_working_precision_and_strict_product_order() {
    let mut state = 0x319e9a73u32;
    for _ in 0..10000 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = f32::from_bits(0x3f000000 | (state & 0x7fffff));
        #[cfg(feature = "strict-math")]
        {
            let a = x * x;
            let b = a * x;
            assert_eq!(Powi.scalar(x, 3u32).to_bits(), b.to_bits());
            assert_eq!(Powi.scalar(x, 5u32).to_bits(), ((a * a) * x).to_bits());
            assert_eq!(Powi.scalar(x, 6u32).to_bits(), (b * b).to_bits());
        }
        for n in [0u32, 1, 2, 3, 5, 6, 17, 31] {
            let p = Powi.scalar(x, n);
            let reference = (f64::from(x)).powi(n as i32);
            assert!((f64::from(p) - reference).abs() <= reference.abs() * 32.0 * f64::from(f32::EPSILON));
        }
    }
    // Both functions are intentional: Cube rounds each stored F16 product,
    // whereas Powi works in F32 until its final conversion.
    let mut different = false;
    for bits in 0x3400..0x4400 {
        let x = F16::from_bits(bits);
        let want = F16::from_f32(Powi.scalar(x.to_f32(), 3u32));
        assert_eq!(Powi.scalar(x, 3u32).to_bits(), want.to_bits());
        different |= Cube.scalar(x).to_bits() != want.to_bits();
    }
    assert!(different);
}

#[test]
fn decimal_powi_rounds_each_left_to_right_product() {
    use clumsy_compute::BigDecimal;

    // For p = 2k digits let t = 10^-k, so t² is 1/10 ulp at one.
    // (1+t)² and then (1+t)³ drop their quadratic terms. Squaring
    // (1+3t) then adds 9/10 ulp, which rounds to one ulp. Rounding
    // (1+t)^6 once would add two ulps; six sequential factors add none.
    macro_rules! check {
        ($n:literal, $k:literal) => {{
            let zeros = "0".repeat($k - 1);
            let x = format!("1.{zeros}1").parse::<BigDecimal<$n>>().unwrap();
            let expected = format!("1.{zeros}6{}1", "0".repeat($k - 2))
                .parse::<BigDecimal<$n>>()
                .unwrap();
            assert_eq!(Powi.scalar(x, 6u32), expected);
            let once = format!("1.{zeros}6{}2", "0".repeat($k - 2))
                .parse::<BigDecimal<$n>>()
                .unwrap();
            assert_eq!(Powf.scalar(x, "6".parse::<BigDecimal<$n>>().unwrap()), once);
        }};
    }
    check!(3, 14);
    check!(15, 72);
}

#[test]
fn uniform_exponents_and_polynomials_map_packet_lanes_and_tails() {
    for n in 0..97 {
        let values: Vec<F16> = (0..n).map(|i| ((i % 7 + 1) as f32 * 0.25).conv()).collect();
        let mut storage = vec![F16::from_bits(0x3555); n + 2];
        let input = RawTensor::from_raw_parts(values.as_ptr(), Contiguous::new(n));
        let output = RawTensor::from_raw_parts_mut(unsafe { storage.as_mut_ptr().add(1) }, Contiguous::new(n));
        for kind in 0..4 {
            let op = |x: F16| match kind {
                0 => Sqr.scalar(x),
                1 => Cube.scalar(x),
                2 => Powf.scalar(x, 0.5f32),
                _ => Powi.scalar(x, 3u32),
            };
            unsafe {
                input.map(&output, &op);
            }
            for (x, y) in values.iter().zip(&storage[1..n + 1]) {
                assert_eq!(y.to_bits(), op(*x).to_bits());
            }
            assert_eq!(storage[0].to_bits(), 0x3555);
            assert_eq!(storage[n + 1].to_bits(), 0x3555);
        }
    }
}
