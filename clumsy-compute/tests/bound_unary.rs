//! RHS-bound operations delegate arithmetic; parameters never become tensors.
use clumsy_compute::ops::{
    Add,
    BinaryOp,
    BindRhs,
    Powf,
    UAdd,
    UDiv,
    UMul,
    UPowf,
    UPowi,
    USub,
    UnaryBackward,
    UnaryOp,
};

#[test]
fn bound_parameters_are_right_operands() {
    assert_eq!(UAdd(3.0f32).scalar(2.0), 5.0);
    assert_eq!(USub(3.0f32).scalar(2.0), -1.0);
    assert_eq!(UMul(3.0f32).scalar(2.0), 6.0);
    assert_eq!(UDiv(4.0f32).scalar(2.0), 0.5);
    assert_eq!(UPowf(3.0f32).scalar(-2.0), -8.0);
    assert_eq!(UPowi(3u32).scalar(-2.0f32), -8.0);
    assert_eq!(UPowf(3.0f32).backward(-2.0, -8.0, 1.0), 12.0);
}

#[test]
fn typed_binding_proves_the_input_pair_and_unary_output() {
    fn apply<L: Copy, R: Copy + 'static, Op: BindRhs<L, R>>(x: L, rhs: R) -> <Op as BinaryOp<L, R>>::Output {
        Op::bind_rhs(rhs).scalar(x)
    }
    assert_eq!(apply::<f32, f32, Add>(2., 3.), 5.);
    assert_eq!(apply::<f32, f32, Powf>(4., 0.5), 2.);
    assert_eq!(apply::<f64, f64, Powf>(4., 0.5), 2.);
    macro_rules! narrow {
        ($ty:ty) => {{
            assert_eq!(apply::<$ty, f32, Powf>(<$ty>::from_f32(4.), 0.5).to_f32(), 2.);
        }};
    }
    narrow!(clumsy_compute::F16);
    narrow!(clumsy_compute::BF16);
    narrow!(clumsy_compute::F8E4M3FN);
    narrow!(clumsy_compute::F8E5M2);
}

#[test]
fn scalar_and_cpu_packet_widths_preserve_typed_parameters() {
    use clumsy_compute::ops::{
        Add,
        BinaryOp,
        Div,
        Mul,
        Powf,
        Sub,
    };
    use clumsy_compute::{
        BF16,
        Cast,
        F8E4M3FN,
        F8E5M2,
        F16,
        Simd128,
        Simd256,
        Simd512,
    };
    macro_rules! check {
        ($ty:ty) => {{
            let x = 2.0f32.conv::<$ty>();
            let rhs = 0.75f32.conv::<$ty>();
            macro_rules! op {
                ($bound:ident,$binary:ident) => {{
                    let op = $bound(rhs);
                    assert_eq!(op.scalar(x), <$binary>::default().scalar(x, rhs));
                    assert_eq!(
                        op.vector128(Simd128::splat(x)),
                        <$binary as BinaryOp<$ty>>::vector128(
                            &<$binary>::default(),
                            Simd128::splat(x),
                            Simd128::splat(rhs)
                        )
                    );
                    assert_eq!(
                        op.vector256(Simd256::splat(x)),
                        <$binary as BinaryOp<$ty>>::vector256(
                            &<$binary>::default(),
                            Simd256::splat(x),
                            Simd256::splat(rhs)
                        )
                    );
                    assert_eq!(
                        op.vector512(Simd512::splat(x)),
                        <$binary as BinaryOp<$ty>>::vector512(
                            &<$binary>::default(),
                            Simd512::splat(x),
                            Simd512::splat(rhs)
                        )
                    );
                }};
            }
            op!(UAdd, Add);
            op!(USub, Sub);
            op!(UMul, Mul);
            op!(UDiv, Div);
        }};
    }
    check!(f32);
    check!(f64);
    check!(F16);
    check!(BF16);
    check!(F8E4M3FN);
    check!(F8E5M2);
    let x = F16::from_f32(1.5);
    let exponent = 1.0001f32;
    assert_eq!(UPowf(exponent).scalar(x), Powf.scalar(x, exponent));
    assert_eq!(
        UPowf(exponent).vector128(Simd128::splat(x)),
        [Powf.scalar(x, exponent); 8]
    );
    assert!(Powf.approx(-2.0f32, 3.0).is_nan());
    assert_eq!(UPowf(3.0f32).scalar(-2.0), -8.0);
}

#[test]
fn f64_division_policy_is_consistent_across_cpu_packet_widths() {
    use clumsy_compute::{
        Simd128,
        Simd256,
        Simd512,
        ops::{
            Div,
            NumericalPolicy,
        },
    };
    for rhs in [
        1.25f64,
        0.75,
        -3.0,
        0.0,
        -0.0,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
    ] {
        let op = UDiv(std::hint::black_box(rhs));
        for x in [
            0.0f64,
            -0.0,
            1.0,
            -1.0,
            0.3,
            -0.3,
            7.0,
            -7.0,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            let x = std::hint::black_box(x);
            let expected = if NumericalPolicy::default().prefer_torch() {
                x * (1.0 / rhs)
            } else {
                x / rhs
            };
            for got in [op.scalar(x)]
                .into_iter()
                .chain(op.vector128(Simd128::splat(x)))
                .chain(op.vector256(Simd256::splat(x)))
                .chain(op.vector512(Simd512::splat(x)))
            {
                if expected.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), expected.to_bits(), "rhs={rhs:?} x={x:?}");
                }
            }
            let divided = Div::default().scalar(x, rhs);
            if (x / rhs).is_nan() {
                assert!(divided.is_nan());
            } else {
                assert_eq!(divided.to_bits(), (x / rhs).to_bits());
            }
        }
    }
}

#[test]
fn unary_custom_output_types_are_preserved() {
    struct Diagnostic;
    impl UnaryOp<u32> for Diagnostic {
        type Output = u64;
        fn scalar(&self, x: u32) -> u64 {
            1000 + u64::from(x)
        }
    }
    assert_eq!(Diagnostic.scalar(2), 1002);
    #[derive(Clone, Copy)]
    struct Wide(u32);
    impl core::ops::Add for Wide {
        type Output = u64;
        fn add(self, rhs: Self) -> u64 {
            u64::from(self.0) + u64::from(rhs.0)
        }
    }
    assert_eq!(UAdd(Wide(u32::MAX)).scalar(Wide(u32::MAX)), 2 * u64::from(u32::MAX));
    let bound = <Add as BindRhs<Wide>>::bind_rhs(Wide(u32::MAX));
    let output: u64 = bound.scalar(Wide(u32::MAX));
    assert_eq!(output, 2 * u64::from(u32::MAX));
}

#[test]
fn local_backward_matches_f64_finite_differences_on_the_real_domain() {
    fn check<O: UnaryBackward<f64, Output = f64, InputGrad = f64, OutputGrad = f64>>(op: O, x: f64) {
        let step = 1e-5 * x.abs().max(1.0);
        let seed = -1.25;
        let numeric = seed * (op.scalar(x + step) - op.scalar(x - step)) / (2.0 * step);
        let actual = op.backward(x, op.scalar(x), seed);
        assert!(
            (actual - numeric).abs() < 2e-7 * (1.0 + numeric.abs()),
            "x={x}, backward={actual}, numeric={numeric}"
        );
    }
    for x in [0.2, 0.7, 1.0, 2.5, 4.0] {
        check(UAdd(0.75), x);
        check(USub(0.75), x);
        check(UMul(0.75), x);
        check(UDiv(0.75), x);
        for p in [-3.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.25] {
            check(UPowf(p), x);
        }
        for p in [0, 1, 2, 3, 8] {
            check(UPowi(p), x);
        }
    }
    for x in [-3.0, -1.25, -0.25] {
        for p in [-3.0, 2.0, 3.0, 4.0] {
            check(UPowf(p), x);
        }
    }
}

#[test]
fn power_edges_preserve_structure_parity_and_nonfinite_arithmetic() {
    for x in [0.0f32, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(UPowf(0.0f32).backward(x, 1.0, f32::NAN).to_bits(), 0);
        assert_eq!(UPowi(0).backward(x, 1.0, f32::INFINITY).to_bits(), 0);
        let seed = f32::from_bits(0xffc01234);
        assert_eq!(UPowf(1.0f32).backward(x, x, seed).to_bits(), seed.to_bits());
        assert_eq!(UPowi(1).backward(x, x, seed).to_bits(), seed.to_bits());
    }
    assert_eq!(UPowf(2.0f32).backward(0.0, 0.0, 1.0), 0.0);
    assert_eq!(UPowf(0.5f32).backward(0.0, 0.0, 1.0), f32::INFINITY);
    assert!(UPowf(0.5f32).backward(0.0, 0.0, 0.0).is_nan());
    assert!(UPowf(0.5f32).backward(-2.0, f32::NAN, 1.0).is_nan());
    // Subtracting one erases these exponents; domain must use the ORIGINAL p.
    let tiny32 = f32::EPSILON * 0.125;
    let tiny64 = f64::EPSILON * 0.125;
    assert_eq!(tiny32 - 1.0, -1.0);
    assert_eq!(tiny64 - 1.0, -1.0);
    assert!(UPowf(tiny32).scalar(-2.0).is_nan());
    assert!(UPowf(tiny32).backward(-2.0, f32::NAN, 1.0).is_nan());
    assert!(UPowf(tiny64).scalar(-2.0).is_nan());
    assert!(UPowf(tiny64).backward(-2.0, f64::NAN, 1.0).is_nan());
    assert_eq!(UPowf(3.0f32).backward(-2.0, -8.0, 1.0), 12.0);
    for p in [16_777_217u32, 2_147_483_649, u32::MAX] {
        assert_eq!(UPowi(p).backward(-1.0f32, -1.0, 1.0), p as f32);
        assert_eq!(UPowi(p).backward(-1.0f64, -1.0, 1.0), f64::from(p));
    }
    assert_eq!(
        UPowi(u32::MAX - 1).backward(-1.0f32, 1.0, 1.0),
        -((u32::MAX - 1) as f32)
    );
    assert_eq!(UPowf(33_554_432.0f32).backward(-1.0, 1.0, 1.0), -33_554_432.0);
    assert_eq!(
        UPowf(18_014_398_509_481_984.0f64).backward(-1.0, 1.0, 1.0),
        -18_014_398_509_481_984.0
    );
    assert!(UDiv(0.0f32).backward(2.0, f32::INFINITY, 0.0).is_nan());
    assert_eq!(
        UDiv(1e38f32).backward(1.0, 0.0, 1.0).to_bits(),
        (1.0f32 / 1e38).to_bits()
    );
}

#[test]
fn narrow_gradients_stay_f32_and_never_round_into_the_primal_dtype() {
    use clumsy_compute::{
        BF16,
        Cast,
        F8E4M3FN,
        F8E5M2,
        F16,
    };
    macro_rules! check {
        ($ty:ty) => {{
            let x = 2.0f32.conv::<$ty>();
            let c = 3.0f32.conv::<$ty>();
            let seed = 1e-12f32;
            assert_eq!(UAdd(c).backward(x, c, seed), seed);
            assert_eq!(USub(c).backward(x, c, seed), seed);
            assert_eq!(UMul(c).backward(x, c, seed), seed * 3.0);
            assert_eq!(UDiv(c).backward(x, c, seed), seed / 3.0);
            assert_eq!(UPowf(3.0f32).backward(x, c, seed), seed * 12.0);
            assert_eq!(UPowi(3).backward(x, c, seed), seed * 12.0);
        }};
    }
    check!(F16);
    check!(BF16);
    check!(F8E4M3FN);
    check!(F8E5M2);
}
