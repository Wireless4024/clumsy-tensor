use clumsy_compute::{
    BF16,
    BF16x2,
    Cast,
    CastImpl,
    DType,
    F4E2M1FN,
    F4E2M1FNx2,
    F4E2M1FNx4,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E4M3FNx4,
    F8E5M2,
    F8E5M2x2,
    F8E5M2x4,
    F16,
    F16x2,
    FloatBits,
    FloatConstants,
    Packed,
};

fn same<T: FloatBits>(actual: T, expected: T)
where
    T::Bits: PartialEq + core::fmt::Debug,
{
    if expected.is_nan() {
        assert!(actual.is_nan());
    } else {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}
macro_rules! check_cast {
    ($source:expr => $($target:ty),+ $(,)?) => {{
        let source = $source;
        $(let actual = source.conv::<$target>().lanes();
        let expected = source.lanes().map(|x| x.conv());
        for (a, e) in actual.into_iter().zip(expected) { same(a, e); })+
    }};
}

#[test]
fn exact_layout_const_packing_and_scalar_storage_are_distinct() {
    macro_rules! layout { ($($ty:ty => $bits:ty),+) => { $(
        assert_eq!(size_of::<$ty>(), size_of::<$bits>());
        assert_eq!(align_of::<$ty>(), align_of::<$bits>());
        assert_eq!(<$ty>::default().to_bits(), 0);
    )+ }; }
    layout!(F16x2 => u32, BF16x2 => u32, F8E4M3FNx2 => u16, F8E5M2x2 => u16,
        F8E4M3FNx4 => u32, F8E5M2x4 => u32, F4E2M1FNx2 => u8, F4E2M1FNx4 => u16);
    const H: F16x2 = F16x2::from_lanes([F16::ONE, F16::NEG_ZERO]);
    const B: BF16x2 = BF16x2::from_lanes([BF16::ONE, BF16::from_bits(0x8000)]);
    const E: F8E4M3FNx4 = F8E4M3FNx4::from_lanes([
        F8E4M3FN::from_bits(1),
        F8E4M3FN::from_bits(0x7f),
        F8E4M3FN::from_bits(0x80),
        F8E4M3FN::from_bits(0xfe),
    ]);
    const Q: F4E2M1FNx4 = F4E2M1FNx4::from_lanes([
        F4E2M1FN::from_bits(2),
        F4E2M1FN::from_bits(8),
        F4E2M1FN::from_bits(7),
        F4E2M1FN::from_bits(15),
    ]);
    const SPLAT: F16x2 = F16x2::splat(F16::from_bits(0x7d01));
    const LANES: [F16; 2] = H.lanes();
    assert_eq!(H.to_bits(), 0x8000_3c00);
    assert_eq!(B.to_bits(), 0x8000_3f80);
    assert_eq!(E.to_bits(), 0xfe80_7f01);
    assert_eq!(Q.to_bits(), 0xf782);
    assert_eq!(SPLAT.to_bits(), 0x7d01_7d01);
    assert_eq!(LANES.map(F16::to_bits), [0x3c00, 0x8000]);
    assert_eq!(size_of::<[F4E2M1FN; 2]>(), 2);
    assert_eq!(size_of::<F4E2M1FNx2>(), 1);
    assert_eq!(DType::F4E2M1FN.storage_bytes(3), Some(3));
}

#[test]
fn every_fp4_word_round_trips_and_unpacks_canonical_scalars() {
    for bits in 0..=u16::MAX {
        let quad = F4E2M1FNx4::from_bits(bits);
        assert_eq!(
            quad.lanes().map(F4E2M1FN::to_bits),
            [
                bits as u8 & 15,
                (bits >> 4) as u8 & 15,
                (bits >> 8) as u8 & 15,
                (bits >> 12) as u8
            ]
        );
        assert_eq!(F4E2M1FNx4::from_lanes(quad.lanes()).to_bits(), bits);
        assert_eq!(quad.conv::<F4E2M1FNx4>().to_bits(), bits);
        assert_eq!(quad.conv::<[F4E2M1FN; 4]>().conv::<F4E2M1FNx4>().to_bits(), bits);
        check_cast!(quad => F8E4M3FNx4, F8E5M2x4);
        let h = quad.conv::<[F16; 4]>();
        for (a, e) in h.into_iter().zip(quad.lanes()) {
            same(a, e.conv::<F16>());
        }
    }
    for bits in 0..=u8::MAX {
        let pair = F4E2M1FNx2::from_bits(bits);
        assert_eq!(pair.lanes().map(F4E2M1FN::to_bits), [bits & 15, bits >> 4]);
        assert_eq!(pair.conv::<[F4E2M1FN; 2]>().conv::<F4E2M1FNx2>().to_bits(), bits);
        check_cast!(pair => F16x2, BF16x2, F8E4M3FNx2, F8E5M2x2);
    }
}

#[test]
fn every_fp8_pair_preserves_bits_and_matches_scalar_conversions() {
    for bits in 0..=u16::MAX {
        macro_rules! check { ($packed:ty, $scalar:ty) => {{
            let value = <$packed>::from_bits(bits);
            assert_eq!(value.lanes().map(<$scalar>::to_bits), [bits as u8, (bits >> 8) as u8]);
            assert_eq!(<$packed>::from_lanes(value.lanes()).to_bits(), bits);
            assert_eq!(value.conv::<$packed>().to_bits(), bits);
            assert_eq!(value.conv::<[$scalar; 2]>().conv::<$packed>().to_bits(), bits);
            check_cast!(value => F16x2, BF16x2, F4E2M1FNx2);
            let floats = value.conv::<[f32; 2]>();
            let doubles = value.conv::<[f64; 2]>();
            for i in 0..2 {
                same(floats[i], value.lanes()[i].conv::<f32>());
                same(doubles[i], value.lanes()[i].conv::<f64>());
            }
        }}; }
        check!(F8E4M3FNx2, F8E4M3FN);
        check!(F8E5M2x2, F8E5M2);
        check_cast!(F8E4M3FNx2::from_bits(bits) => F8E5M2x2);
        check_cast!(F8E5M2x2::from_bits(bits) => F8E4M3FNx2);
    }
}

#[test]
fn every_half_encoding_in_both_lanes_matches_scalar_conversions() {
    for low in 0..=u16::MAX {
        let high = low.wrapping_mul(40503).wrapping_add(7);
        let bits = u32::from(low) | (u32::from(high) << 16);
        macro_rules! check { ($packed:ty, $scalar:ty) => {{
            let value = <$packed>::from_bits(bits);
            assert_eq!(value.lanes().map(<$scalar>::to_bits), [low, high]);
            assert_eq!(value.conv::<[$scalar; 2]>().conv::<$packed>().to_bits(), bits);
            assert_eq!(value.conv::<$packed>().to_bits(), bits);
            check_cast!(value => F8E4M3FNx2, F8E5M2x2, F4E2M1FNx2);
            for (a, e) in value.conv::<[f32; 2]>().into_iter().zip(value.lanes()) { same(a, e.conv::<f32>()); }
            for (a, e) in value.conv::<[f64; 2]>().into_iter().zip(value.lanes()) { same(a, e.conv::<f64>()); }
        }}; }
        check!(F16x2, F16);
        check!(BF16x2, BF16);
        check_cast!(F16x2::from_bits(bits) => BF16x2);
        check_cast!(BF16x2::from_bits(bits) => F16x2);
    }
}

#[test]
fn quads_preserve_both_pairs_and_all_four_lane_positions() {
    for low in 0..=u16::MAX {
        let high = low.wrapping_mul(40503).wrapping_add(7);
        let bits = u32::from(low) | (u32::from(high) << 16);
        macro_rules! check {
            ($packed:ty, $base:ty) => {{
                let value = <$packed>::from_bits(bits);
                assert_eq!(value.lanes().map(<$base>::to_bits), bits.to_le_bytes());
                assert_eq!(value.conv::<[$base; 4]>().conv::<$packed>().to_bits(), bits);
                assert_eq!(value.conv::<$packed>().to_bits(), bits);
                let h = value.conv::<[F16; 4]>();
                let f = value.conv::<[f32; 4]>();
                let d = value.conv::<[f64; 4]>();
                for i in 0..4 {
                    same(h[i], value.lanes()[i].conv::<F16>());
                    same(f[i], value.lanes()[i].conv::<f32>());
                    same(d[i], value.lanes()[i].conv::<f64>());
                }
            }};
        }
        check!(F8E4M3FNx4, F8E4M3FN);
        check!(F8E5M2x4, F8E5M2);
        check_cast!(F8E4M3FNx4::from_bits(bits) => F8E5M2x4, F4E2M1FNx4);
        check_cast!(F8E5M2x4::from_bits(bits) => F8E4M3FNx4, F4E2M1FNx4);
        let halfs = [
            F16::from_bits(low),
            F16::from_bits(high),
            F16::from_bits(!low),
            F16::from_bits(!high),
        ];
        macro_rules! from_half {
            ($packed:ty) => {{
                let actual = halfs.conv::<$packed>().lanes();
                let expected = halfs.map(|h| h.conv());
                for (a, e) in actual.into_iter().zip(expected) {
                    same(a, e);
                }
            }};
        }
        from_half!(F8E4M3FNx4);
        from_half!(F8E5M2x4);
        from_half!(F4E2M1FNx4);
    }
}

#[test]
fn floating_arrays_keep_scalar_rounding_including_direct_f64_ties() {
    fn check(f: [f32; 4], d: [f64; 4]) {
        macro_rules! pair {
            ($packed:ty) => {{
                let a = [f[0], f[1]].conv::<$packed>().lanes();
                let b = [d[0], d[1]].conv::<$packed>().lanes();
                for i in 0..2 {
                    same(a[i], f[i].conv());
                    same(b[i], d[i].conv());
                }
            }};
        }
        pair!(F16x2);
        pair!(BF16x2);
        pair!(F8E4M3FNx2);
        pair!(F8E5M2x2);
        pair!(F4E2M1FNx2);
        macro_rules! quad {
            ($packed:ty) => {{
                let a = f.conv::<$packed>().lanes();
                let b = d.conv::<$packed>().lanes();
                for i in 0..4 {
                    same(a[i], f[i].conv());
                    same(b[i], d[i].conv());
                }
            }};
        }
        quad!(F8E4M3FNx4);
        quad!(F8E5M2x4);
        quad!(F4E2M1FNx4);
    }
    for d in [
        0.0f64,
        -0.0,
        0.25,
        0.75,
        1.00048828125,
        1.00390625,
        1.0625,
        1.125,
        5.0,
        448.0,
        57344.0,
        65520.0,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        let values = [
            d,
            f64::from_bits(d.to_bits().wrapping_add(1)),
            f64::from_bits(d.to_bits().wrapping_sub(1)),
            -d,
        ];
        check(values.map(|x| x as f32), values);
    }
    let mut seed = 0x3141_5926_5358_9793u64;
    for _ in 0..10000 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let d = [seed, seed.rotate_left(17), !seed, seed.rotate_right(9)].map(f64::from_bits);
        let f = [seed as u32, (seed >> 32) as u32, !(seed as u32), !(seed >> 32) as u32].map(f32::from_bits);
        check(f, d);
    }
}

#[test]
fn shared_helpers_visit_each_lane_once_in_order() {
    fn check<P: Packed>(value: P)
    where
        P::Bits: PartialEq + core::fmt::Debug,
    {
        let mut count = 0;
        let mapped = value.map_lanes(|lane| {
            count += 1;
            lane
        });
        assert_eq!(count, P::LANES);
        assert_eq!(mapped.to_bits(), value.to_bits());
        let mut count = 0;
        let mapped = value.map_lanes2(value, |a, _| {
            count += 1;
            a
        });
        assert_eq!(count, P::LANES);
        assert_eq!(mapped.to_bits(), value.to_bits());
        assert_eq!(P::from_bits(value.to_bits()).to_bits(), value.to_bits());
    }
    check(F16x2::from_bits(0x7d01_8000));
    check(BF16x2::from_bits(0x7f81_8000));
    check(F8E4M3FNx2::from_bits(0xff80));
    check(F8E5M2x2::from_bits(0xfd80));
    check(F8E4M3FNx4::from_bits(0x807f_01ff));
    check(F8E5M2x4::from_bits(0xfd7c_0080));
    check(F4E2M1FNx2::from_bits(0x8f));
    check(F4E2M1FNx4::from_bits(0xabcd));
    let mut seen = [0; 4];
    let mut i = 0;
    let value = F8E5M2x4::from_bits(0x0403_0201).map_lanes(|x| {
        seen[i] = x.to_bits();
        i += 1;
        F8E5M2::from_bits(x.to_bits() + 1)
    });
    assert_eq!(seen, [1, 2, 3, 4]);
    assert_eq!(value.to_bits(), 0x0504_0302);
    assert_eq!(<F4E2M1FNx4 as Packed>::splat(F4E2M1FN::from_bits(10)).to_bits(), 0xaaaa);
}

#[test]
fn explicit_same_count_conversion_matrix_typechecks() {
    fn pair<S: CastImpl<T>, T>() {}
    macro_rules! pairs { ($($ty:ty),+) => { $(pairs!(@one $ty; F16x2, BF16x2, F8E4M3FNx2, F8E5M2x2, F4E2M1FNx2);)+ };
        (@one $s:ty; $($t:ty),+) => { $(pair::<$s, $t>();)+ }; }
    pairs!(F16x2, BF16x2, F8E4M3FNx2, F8E5M2x2, F4E2M1FNx2);
    pairs!(@one F8E4M3FNx4; F8E4M3FNx4, F8E5M2x4, F4E2M1FNx4);
    pairs!(@one F8E5M2x4; F8E4M3FNx4, F8E5M2x4, F4E2M1FNx4);
    pairs!(@one F4E2M1FNx4; F8E4M3FNx4, F8E5M2x4, F4E2M1FNx4);
}
