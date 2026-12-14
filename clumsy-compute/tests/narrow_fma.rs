//! Independent integer half-FMA oracle; no production conversion in its rounding.
use clumsy_compute::{
    BF16,
    BF16x2,
    Cast,
    Contiguous,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E4M3FNx4,
    F8E5M2,
    F8E5M2x2,
    F8E5M2x4,
    F16,
    F16x2,
    FusedMulAdd,
    RawTensor,
    Simd128,
    Simd256,
    Simd512,
    memory::Global,
    ops::{
        self,
        BinaryOp,
        Policy,
        TernaryOp,
    },
};

#[path = "common/narrow_reference.rs"]
mod reference;
use reference::*;

// Explicit leaves stay independent of the build-configured mul_add default.
fn approx_half(a: u16, b: u16, c: u16) -> u16 {
    half_fma_reference(a, b, c, !clumsy_compute::FP16_NATIVE)
}
fn configured_half(a: u16, b: u16, c: u16) -> u16 {
    clumsy_compute::clumsy_config_select! {
        ["clumsy.fp16.fma.policy", "clumsy.math.fma.policy", "clumsy.math.policy"];
        #[default] Full=>{exact_half(a,b,c)}, Approx=>{approx_half(a,b,c)},
    }
}
fn configured_fp8_native() -> bool {
    clumsy_compute::clumsy_config_select! {
        ["clumsy.fp8.fma.policy", "clumsy.math.fma.policy", "clumsy.math.policy"];
        #[default] Full=>{false}, Approx=>{clumsy_compute::FP16_NATIVE},
    }
}
fn operation<T: FusedMulAdd>(a: T, b: T, c: T) -> T {
    match ops::Fma::default().0 {
        Policy::Full => a.mul_add_full(b, c),
        Policy::Approx => a.mul_add_approx(b, c),
    }
}
fn explicit_half(a: u16, b: u16, c: u16) {
    let x = F16::from_bits(a);
    let y = F16::from_bits(b);
    let z = F16::from_bits(c);
    same16(x.mul_add_full(y, z).to_bits(), exact_half(a, b, c));
    same16(x.mul_add_approx(y, z).to_bits(), approx_half(a, b, c));
}
fn next(seed: &mut u64) -> u16 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed as u16
}
fn bf_round(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return 0x7fc0;
    }
    ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
}
fn bf_value(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}
fn bf_same(a: u16, b: u16) {
    assert!(
        a == b || a & 0x7fff > 0x7f80 && b & 0x7fff > 0x7f80,
        "bf16 {a:04x} != {b:04x}"
    );
}

#[test]
fn half_fma_policy_edges_all_input_encodings_and_random_triples() {
    let edge = [
        0, 0x8000, 1, 0x8001, 0x3ff, 0x400, 0x3bff, 0x3c00, 0x3c01, 0x3e00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00,
        0x7c01,
    ];
    for &a in &edge {
        for &b in &edge {
            for &c in &edge {
                same16(
                    F16::from_bits(a)
                        .mul_add(F16::from_bits(b), F16::from_bits(c))
                        .to_bits(),
                    configured_half(a, b, c),
                );
                explicit_half(a, b, c);
            }
        }
    }
    let mut state = 0xcafef00dd15ea5e5u64;
    for i in 0..400_000u32 {
        let a = if i <= 65535 { i as u16 } else { next(&mut state) };
        let b = next(&mut state);
        let c = next(&mut state);
        same16(
            F16::from_bits(a)
                .mul_add(F16::from_bits(b), F16::from_bits(c))
                .to_bits(),
            configured_half(a, b, c),
        );
        explicit_half(a, b, c);
    }
    // Keep both the exact and the explicitly permitted approximate outcomes pinned.
    let a = F16::from_bits(0x3c01);
    let b = F16::from_bits(0x3e00);
    let c = F16::from_bits(0x8001);
    assert_eq!(exact_half(a.to_bits(), b.to_bits(), c.to_bits()), 0x3e01);
    assert_eq!(half_fma_reference(a.to_bits(), b.to_bits(), c.to_bits(), true), 0x3e02);
    assert_eq!(
        a.mul_add(b, c).to_bits(),
        configured_half(a.to_bits(), b.to_bits(), c.to_bits())
    );
    assert_eq!(a.mul_add_full(b, c).to_bits(), 0x3e01);
    assert_eq!(
        a.mul_add_approx(b, c).to_bits(),
        if clumsy_compute::FP16_NATIVE { 0x3e01 } else { 0x3e02 }
    );
    assert_eq!(
        F16::from_f32(a.to_f32().mul_add(b.to_f32(), c.to_f32())).to_bits(),
        0x3e02
    );
}

#[test]
fn explicit_half_fma_modes_stay_fused_and_pin_cpu_packet_tails() {
    // A separately rounded half multiplication would lose this cancellation.
    let a = F16::from_bits(0x3c01);
    let b = F16::from_bits(0x3bfe);
    let c = F16::from_bits(0xbc00);
    assert_eq!(a.mul_add_full(b, c).to_bits(), 0x8010);
    assert_eq!(a.mul_add_approx(b, c).to_bits(), 0x8010);
    assert_eq!((a * b + c).to_bits(), 0);
    for (a, b, c) in [
        (0x3c01, 0x3e00, 0x8001),
        (0xbc01, 0x3e00, 0x0001),
        (0x8000, 0x3c00, 0x8000),
    ] {
        let modes = [
            (F16::mul_add_full as fn(F16, F16, F16) -> F16, exact_half(a, b, c)),
            (
                F16::mul_add_approx as fn(F16, F16, F16) -> F16,
                half_fma_reference(a, b, c, !clumsy_compute::FP16_NATIVE),
            ),
        ];
        for (op, expected) in modes {
            for n in 0..97 {
                let aa = vec![F16::from_bits(a); n];
                let bb = vec![F16::from_bits(b); n];
                let cc = vec![F16::from_bits(c); n];
                let guard = F16::from_bits(0x3555);
                let mut d = vec![guard; n + 2];
                unsafe {
                    let layout = Contiguous::new(n);
                    RawTensor::new(Global::from(&aa[..]), layout).map3(
                        &RawTensor::new(Global::from(&bb[..]), layout),
                        &RawTensor::new(Global::from(&cc[..]), layout),
                        &RawTensor::new(Global::from(&mut d[1..]), layout),
                        &op,
                    );
                }
                assert_eq!(d[0].to_bits(), guard.to_bits());
                assert_eq!(d[n + 1].to_bits(), guard.to_bits());
                assert!(d[1..n + 1].iter().all(|v| v.to_bits() == expected));
            }
        }
    }
}

#[test]
fn half_policy_propagates_through_pairs_packets_and_contiguous_tails() {
    let triples = [
        (0x3c01, 0x3e00, 0x8001),
        (0x520b, 0x00e9, 0x2ff6),
        (0xbc01, 0x3e00, 0x0001),
        (0x8000, 0x3c00, 0x8000),
        (1, 0x3800, 0),
    ];
    for (a, b, c) in triples {
        let expected = exact_half(a, b, c);
        let approx = approx_half(a, b, c);
        let selected = configured_half(a, b, c);
        let operation_expected = match ops::Fma::default().0 {
            Policy::Full => expected,
            Policy::Approx => approx,
        };
        let a = F16::from_bits(a);
        let b = F16::from_bits(b);
        let c = F16::from_bits(c);
        let pa = F16x2::from_lanes([a, c]);
        let pb = F16x2::from_lanes([b, a]);
        let pc = F16x2::from_lanes([c, b]);
        let pair_expected = [expected, exact_half(c.to_bits(), a.to_bits(), b.to_bits())];
        let pair_approx = [approx, approx_half(c.to_bits(), a.to_bits(), b.to_bits())];
        let pair_selected = [selected, configured_half(c.to_bits(), a.to_bits(), b.to_bits())];
        assert_eq!(pa.mul_add(pb, pc).lanes().map(F16::to_bits), pair_selected);
        assert_eq!(pa.mul_add_full(pb, pc).lanes().map(F16::to_bits), pair_expected);
        assert_eq!(pa.mul_add_approx(pb, pc).lanes().map(F16::to_bits), pair_approx);
        macro_rules! packet {
            ($p:ident,$method:ident) => {{
                let x = $p::splat(a);
                let y = $p::splat(b);
                let z = $p::splat(c);
                assert!(
                    x.mul_add(y, z)
                        .into_buffer()
                        .iter()
                        .all(|v| v.to_bits() == selected)
                );
                assert!(
                    x.mul_add_full(y, z)
                        .into_buffer()
                        .iter()
                        .all(|v| v.to_bits() == expected)
                );
                assert!(
                    ops::Fma::default()
                        .$method(x, y, z)
                        .iter()
                        .all(|v| v.to_bits() == operation_expected)
                );
                assert!(
                    ops::Fma(Policy::Full)
                        .$method(x, y, z)
                        .iter()
                        .all(|v| v.to_bits() == expected)
                );
                assert!(
                    ops::Fma(Policy::Approx)
                        .$method(x, y, z)
                        .iter()
                        .all(|v| v.to_bits() == approx)
                );
                let x = $p::splat(pa);
                let y = $p::splat(pb);
                let z = $p::splat(pc);
                assert!(
                    x.mul_add(y, z)
                        .into_buffer()
                        .iter()
                        .all(|v| v.lanes().map(F16::to_bits) == pair_selected)
                );
                assert!(
                    x.mul_add_full(y, z)
                        .into_buffer()
                        .iter()
                        .all(|v| v.lanes().map(F16::to_bits) == pair_expected)
                );
                assert!(
                    ops::Fma(Policy::Approx)
                        .$method(x, y, z)
                        .iter()
                        .all(|v| v.lanes().map(F16::to_bits) == pair_approx)
                );
            }};
        }
        packet!(Simd128, vector128);
        packet!(Simd256, vector256);
        packet!(Simd512, vector512);
        for n in 0..97 {
            let aa = vec![a; n];
            let bb = vec![b; n];
            let cc = vec![c; n];
            let guard = F16::from_bits(0x3555);
            let mut d = vec![guard; n + 2];
            unsafe {
                let layout = Contiguous::new(n);
                RawTensor::new(Global::from(&aa[..]), layout).map3(
                    &RawTensor::new(Global::from(&bb[..]), layout),
                    &RawTensor::new(Global::from(&cc[..]), layout),
                    &RawTensor::new(Global::from(&mut d[1..]), layout),
                    &ops::Fma::default(),
                );
            }
            assert_eq!(d[0].to_bits(), guard.to_bits());
            assert_eq!(d[n + 1].to_bits(), guard.to_bits());
            assert!(d[1..n + 1].iter().all(|v| v.to_bits() == operation_expected));
            unsafe {
                let layout = Contiguous::new(n);
                RawTensor::new(Global::from(&aa[..]), layout).map3(
                    &RawTensor::new(Global::from(&bb[..]), layout),
                    &RawTensor::new(Global::from(&cc[..]), layout),
                    &RawTensor::new(Global::from(&mut d[1..]), layout),
                    &ops::Fma(Policy::Approx),
                );
            }
            assert_eq!(d[0].to_bits(), guard.to_bits());
            assert_eq!(d[n + 1].to_bits(), guard.to_bits());
            assert!(d[1..n + 1].iter().all(|v| v.to_bits() == approx));
        }
    }
}
#[test]
fn bf16_is_f32_working_on_every_target_not_native_bf16_rounding() {
    let mut state = 0x1122334455667788;
    for i in 0..200_000u32 {
        let a = if i <= 65535 { i as u16 } else { next(&mut state) };
        let b = next(&mut state);
        let c = next(&mut state);
        bf_same(
            BF16::from_bits(a)
                .mul_add(BF16::from_bits(b), BF16::from_bits(c))
                .to_bits(),
            bf_round(bf_value(a).mul_add(bf_value(b), bf_value(c))),
        );
    }
    // LLVM issue #131531: true BF16 rounding is 7f23; chosen F32-working result is 7f22.
    assert_eq!(
        BF16::from_bits(0x7f20)
            .mul_add(BF16::from_bits(0x3f82), BF16::from_bits(1))
            .to_bits(),
        0x7f22
    );
}
#[test]
fn half_binary_arithmetic_uses_the_same_rounding_as_exact_half_identities() {
    let mut state = 0x219876543abcdef0;
    for i in 0..200_000u32 {
        let a = if i <= 65535 { i as u16 } else { next(&mut state) };
        let b = next(&mut state);
        let x = F16::from_bits(a);
        let y = F16::from_bits(b);
        same16((x + y).to_bits(), exact_half(a, 0x3c00, b));
        same16((x - y).to_bits(), exact_half(b, 0xbc00, a));
        same16((x * y).to_bits(), exact_half(a, b, 0x8000));
        same16((x / y).to_bits(), F16::from_f64(x.to_f64() / y.to_f64()).to_bits());
    }
}
#[test]
fn fp8_scalar_and_packed_fma_follow_native_or_f32_working_precision() {
    let native = configured_fp8_native();
    macro_rules! check {
        ($ty:ty,$pair:ty,$quad:ty,$e4:literal) => {{
            let mut state = 0x3141592653589793;
            for i in 0..65536u32 {
                let a = (i >> 8) as u8;
                let b = i as u8;
                let c = next(&mut state) as u8;
                let expected = fp8_fma(a, b, c, $e4, native);
                let aa = <$ty>::from_bits(a);
                let bb = <$ty>::from_bits(b);
                let cc = <$ty>::from_bits(c);
                same8(aa.mul_add(bb, cc).to_bits(), expected, $e4);
                let pa = <$pair>::from_lanes([aa, cc]);
                let pb = <$pair>::from_lanes([bb, aa]);
                let pc = <$pair>::from_lanes([cc, bb]);
                let p = pa.mul_add(pb, pc).lanes();
                same8(p[0].to_bits(), expected, $e4);
                same8(p[1].to_bits(), fp8_fma(c, a, b, $e4, native), $e4);
                let qa = <$quad>::from_lanes([aa, bb, cc, aa]);
                let qb = <$quad>::from_lanes([bb, cc, aa, cc]);
                let qc = <$quad>::from_lanes([cc, aa, bb, bb]);
                for (j, r) in qa.mul_add(qb, qc).lanes().iter().enumerate() {
                    same8(
                        r.to_bits(),
                        qa.lanes()[j].mul_add(qb.lanes()[j], qc.lanes()[j]).to_bits(),
                        $e4,
                    );
                }
                same8(aa.mul_add_full(bb, cc).to_bits(), fp8_fma(a, b, c, $e4, false), $e4);
                let p = pa.mul_add_full(pb, pc).lanes();
                same8(p[0].to_bits(), fp8_fma(a, b, c, $e4, false), $e4);
                same8(p[1].to_bits(), fp8_fma(c, a, b, $e4, false), $e4);
                for (j, r) in qa.mul_add_full(qb, qc).lanes().iter().enumerate() {
                    same8(
                        r.to_bits(),
                        fp8_fma(
                            qa.lanes()[j].to_bits(),
                            qb.lanes()[j].to_bits(),
                            qc.lanes()[j].to_bits(),
                            $e4,
                            false,
                        ),
                        $e4,
                    );
                }
                let approx = |a: u8, b: u8, c: u8| fp8_fma(a, b, c, $e4, clumsy_compute::FP16_NATIVE);
                same8(aa.mul_add_approx(bb, cc).to_bits(), approx(a, b, c), $e4);
                let p = pa.mul_add_approx(pb, pc).lanes();
                same8(p[0].to_bits(), approx(a, b, c), $e4);
                same8(p[1].to_bits(), approx(c, a, b), $e4);
                for (j, r) in qa.mul_add_approx(qb, qc).lanes().iter().enumerate() {
                    same8(
                        r.to_bits(),
                        qa.lanes()[j].mul_add_approx(qb.lanes()[j], qc.lanes()[j]).to_bits(),
                        $e4,
                    );
                }
            }
        }};
    }
    check!(F8E4M3FN, F8E4M3FNx2, F8E4M3FNx4, true);
    check!(F8E5M2, F8E5M2x2, F8E5M2x4, false);
    assert_eq!(
        F8E5M2::from_bits(124)
            .mul_add(F8E5M2::from_bits(60), F8E5M2::from_bits(0))
            .to_bits(),
        123
    );
}
#[test]
fn arithmetic_signs_pairs_and_packets_keep_element_rules() {
    macro_rules! check {
        ($base:ty,$pair:ty,$bits:ty,$n:expr) => {{
            for i in 0..1024u32 {
                let a = <$base>::from_f32((i % 23) as f32 - 11.0);
                let b = <$base>::from_f32((i % 7 + 1) as f32);
                let c = <$base>::from_f32(-0.5);
                let pa = <$pair>::splat(a);
                let pb = <$pair>::splat(b);
                let pc = <$pair>::splat(c);
                for (got, want) in [
                    (pa + pb, a + b),
                    (pa - pb, a - b),
                    (pa * pb, a * b),
                    (pa / pb, a / b),
                    (-pa, -a),
                    (pa.abs(), a.abs()),
                    (pa.mul_add(pb, pc), a.mul_add(b, c)),
                ] {
                    assert!(got.lanes().iter().all(|x| x.to_bits() == want.to_bits()));
                }
                let x = Simd128::splat(pa);
                let y = Simd128::splat(pb);
                let z = Simd128::splat(pc);
                assert_eq!(
                    ops::Fma::default().vector128(x, y, z).map(<$pair>::to_bits),
                    [operation(pa, pb, pc).to_bits(); 16 / size_of::<$pair>()]
                );
                assert_eq!(
                    x.mul_add(y, z).into_buffer().map(<$pair>::to_bits),
                    [pa.mul_add(pb, pc).to_bits(); 16 / size_of::<$pair>()]
                );
            }
            for code in 0..=$n {
                let x = <$base>::from_bits(code as $bits);
                assert_eq!((-x).to_bits(), x.to_bits() ^ (1 << (<$bits>::BITS - 1)));
                assert_eq!(x.abs().to_bits(), x.to_bits() & !(1 << (<$bits>::BITS - 1)));
            }
        }};
    }
    check!(F16, F16x2, u16, 65535);
    check!(BF16, BF16x2, u16, 65535);
    check!(F8E4M3FN, F8E4M3FNx2, u8, 255);
    check!(F8E5M2, F8E5M2x2, u8, 255);
}
#[test]
fn narrow_cpu_cascade_supports_every_tail_and_exact_output_extent() {
    macro_rules! run {
        ($ty:ty) => {{
            for n in 0..97 {
                let a: Vec<$ty> = (0..n).map(|i| ((i % 11) as f32 - 5.0).conv()).collect();
                let b: Vec<$ty> = (0..n).map(|i| ((i % 7) as f32 + 1.0).conv()).collect();
                let c: Vec<$ty> = (0..n).map(|_| (-0.5f32).conv()).collect();
                let guard = <$ty>::from_bits(0x55);
                let mut d = vec![guard; n + 2];
                unsafe {
                    let layout = Contiguous::new(n);
                    RawTensor::new(Global::from(&a[..]), layout).map3(
                        &RawTensor::new(Global::from(&b[..]), layout),
                        &RawTensor::new(Global::from(&c[..]), layout),
                        &RawTensor::new(Global::from(&mut d[1..]), layout),
                        &ops::Fma::default(),
                    );
                }
                assert_eq!(d[0].to_bits(), guard.to_bits());
                assert_eq!(d[n + 1].to_bits(), guard.to_bits());
                for i in 0..n {
                    assert_eq!(d[i + 1].to_bits(), operation(a[i], b[i], c[i]).to_bits());
                }
            }
            let a = Simd512::splat(<$ty>::from_f32(1.5));
            let b = Simd512::splat(<$ty>::from_f32(2.0));
            assert!(
                <ops::Add as BinaryOp<$ty>>::vector512(&ops::Add, a, b)
                    .iter()
                    .all(|x| x.to_f32() == 3.5)
            );
            let a = Simd256::splat(<$ty>::from_f32(1.5));
            let b = Simd256::splat(<$ty>::from_f32(2.0));
            assert!(ops::Fma::default().vector256(a, b, a).iter().all(|x| {
                x.to_bits() == operation(<$ty>::from_f32(1.5), <$ty>::from_f32(2.0), <$ty>::from_f32(1.5)).to_bits()
            }));
        }};
    }
    run!(F16);
    run!(BF16);
    run!(F8E4M3FN);
    run!(F8E5M2);
}

#[test]
fn fp8_scalar_products_match_the_selected_working_format_exhaustively() {
    use clumsy_compute::{
        Cast,
        F8E4M3FN,
        F8E5M2,
        F16,
    };
    macro_rules! check {
        ($ty:ty) => {{
            for a in 0..=255u8 {
                for b in 0..=255u8 {
                    let (a, b) = (<$ty>::from_bits(a), <$ty>::from_bits(b));
                    let reference = if clumsy_compute::FP16_NATIVE {
                        a.conv::<F16>()
                            .mul_add_full(b.conv(), F16::from_bits(0x8000))
                            .conv::<$ty>()
                    } else {
                        <$ty>::from_f32_saturating((f64::from(a.to_f32()) * f64::from(b.to_f32())) as f32)
                    };
                    let actual = a * b;
                    assert!(
                        actual.to_bits() == reference.to_bits()
                            || (actual.to_f32().is_nan() && reference.to_f32().is_nan()),
                        "{}: {a:?} * {b:?}: {actual:?} vs {reference:?}",
                        stringify!($ty)
                    );
                }
            }
        }};
    }
    check!(F8E4M3FN);
    check!(F8E5M2);
}

#[test]
fn fp8_fma_discriminates_unnecessary_half_rounding() {
    macro_rules! check {
        ($ty:ty,$pair:ty,$quad:ty,$a:expr,$b:expr,$c:expr,$full:expr,$half:expr) => {{
            let a = <$ty>::from_f32($a);
            let b = <$ty>::from_f32($b);
            let c = <$ty>::from_bits($c);
            let selected = if configured_fp8_native() { $half } else { $full };
            let approx = if clumsy_compute::FP16_NATIVE { $half } else { $full };
            assert_eq!(a.mul_add(b, c).to_f32(), selected);
            assert_eq!(a.mul_add_full(b, c).to_f32(), $full);
            assert_eq!(a.mul_add_approx(b, c).to_f32(), approx);
            macro_rules! packet {
                ($p:ident,$method:ident) => {{
                    let x = $p::splat(a);
                    let y = $p::splat(b);
                    let z = $p::splat(c);
                    assert!(
                        x.mul_add(y, z)
                            .into_buffer()
                            .iter()
                            .all(|v| v.to_f32() == selected)
                    );
                    assert!(
                        ops::Fma(Policy::Full)
                            .$method(x, y, z)
                            .iter()
                            .all(|v| v.to_f32() == $full)
                    );
                    assert!(
                        ops::Fma(Policy::Approx)
                            .$method(x, y, z)
                            .iter()
                            .all(|v| v.to_f32() == approx)
                    );
                    let x = $p::splat(<$pair>::splat(a));
                    let y = $p::splat(<$pair>::splat(b));
                    let z = $p::splat(<$pair>::splat(c));
                    assert!(
                        x.mul_add(y, z)
                            .into_buffer()
                            .iter()
                            .all(|v| v.lanes().iter().all(|v| v.to_f32() == selected))
                    );
                    let x = $p::splat(<$quad>::splat(a));
                    let y = $p::splat(<$quad>::splat(b));
                    let z = $p::splat(<$quad>::splat(c));
                    assert!(
                        x.mul_add(y, z)
                            .into_buffer()
                            .iter()
                            .all(|v| v.lanes().iter().all(|v| v.to_f32() == selected))
                    );
                }};
            }
            packet!(Simd128, vector128);
            packet!(Simd256, vector256);
            packet!(Simd512, vector512);
        }};
    }
    check!(F8E4M3FN, F8E4M3FNx2, F8E4M3FNx4, 4.5, 12.0, 0x81, 52.0, 56.0);
    check!(F8E5M2, F8E5M2x2, F8E5M2x4, 1.5, 1.5, 1, 2.5, 2.0);
}
