use clumsy_compute::ops::{
    Add,
    BinaryBackward,
    BinaryOp,
    Div,
    Fma,
    Mul,
    Neg,
    Sub,
    TernaryBackward,
    TernaryOp,
    UnaryBackward,
};

fn finite_difference<Op: BinaryOp<f64, Output = f64>>(op: &Op, a: f64, b: f64, seed: f64) -> (f64, f64) {
    let h = 1e-5;
    (
        seed * (op.scalar(a + h, b) - op.scalar(a - h, b)) / (2. * h),
        seed * (op.scalar(a, b + h) - op.scalar(a, b - h)) / (2. * h),
    )
}
fn check<Op: BinaryBackward<f64, Output = f64, InputGrad = f64, OutputGrad = f64>>(op: &Op) {
    for a in [-2.5, -0.25, 0., 0.125, 3.75] {
        for b in [-3.0, -0.5, 0.25, 2.] {
            for seed in [-2., 0., 0.75, 1.] {
                let actual = op.backward(a, b, op.scalar(a, b), seed);
                let expected = finite_difference(op, a, b, seed);
                assert!((actual.0 - expected.0).abs() < 1e-7, "lhs {actual:?} != {expected:?}");
                assert!((actual.1 - expected.1).abs() < 1e-6, "rhs {actual:?} != {expected:?}");
            }
        }
    }
}

#[test]
fn arithmetic_rules_match_independent_f64_finite_differences() {
    check(&Add);
    check(&Sub);
    check(&Mul);
    check(&Div::default());
}

#[test]
fn all_builtin_real_rules_have_executable_examples() {
    assert_eq!(Add.backward(2f32, 3., 5., 4.), (4., 4.));
    assert_eq!(Sub.backward(2f32, 3., -1., 4.), (4., -4.));
    assert_eq!(Mul.backward(2f32, 3., 6., 4.), (12., 8.));
    assert_eq!(Div::default().backward(6f32, 3., 2., 4.), (4. / 3., -24. / 9.));
    assert_eq!(Neg.backward(2f32, -2., 4.), -4.);
    assert_eq!(
        Fma::default().backward(2f32, 3., 5., Fma::default().scalar(2., 3., 5.), 4.),
        (12., 8., 4.)
    );
    assert_eq!(Neg.backward(2f64, -2., 4.), -4.);
    assert_eq!(
        Fma::default().backward(2f64, 3., 5., Fma::default().scalar(2., 3., 5.), 4.),
        (12., 8., 4.)
    );
}

#[test]
fn zeros_and_nonfinite_values_do_not_take_a_zero_shortcut() {
    for bits in [0u32, 0x80000000, 0x7fc12345, 0xffc12345] {
        let g = f32::from_bits(bits);
        let (a, b) = Add.backward(1f32, 2., 3., g);
        assert_eq!((a.to_bits(), b.to_bits()), (bits, bits));
        let (a, b) = Sub.backward(1f32, 2., -1., g);
        assert_eq!((a.to_bits(), b.to_bits()), (bits, bits ^ 0x80000000));
    }
    assert!(Mul.backward(2f32, f32::INFINITY, f32::INFINITY, 0.).0.is_nan());
    assert!(Div::default().backward(0f64, 0., f64::NAN, 0.).0.is_nan());
    assert_eq!(
        Fma::default().backward(2f32, 3., f32::NAN, f32::NAN, -0.).2.to_bits(),
        (-0f32).to_bits()
    );
}

fn same_f32(actual: f32, expected: f32) {
    if expected.is_nan() {
        assert!(actual.is_nan());
    } else {
        assert_eq!(actual.to_bits(), expected.to_bits(), "{actual} != {expected}");
    }
}

fn narrow_case<T: Copy>(a: T, b: T, decoded_a: f32, decoded_b: f32)
where
    Add: BinaryBackward<T, InputGrad = f32, OutputGrad = f32>,
    Sub: BinaryBackward<T, InputGrad = f32, OutputGrad = f32>,
    Mul: BinaryBackward<T, InputGrad = f32, OutputGrad = f32>,
    Div: BinaryBackward<T, InputGrad = f32, OutputGrad = f32>,
    Neg: UnaryBackward<T, InputGrad = f32, OutputGrad = f32>,
    Fma: TernaryBackward<T, InputGrad = f32, OutputGrad = f32>,
{
    use clumsy_compute::ops::UnaryOp;
    for g in [0f32, -0., 1e-12, 0.3, f32::INFINITY, f32::from_bits(0xffc12345)] {
        let (da, db) = Add.backward(a, b, Add.scalar(a, b), g);
        assert_eq!((da.to_bits(), db.to_bits()), (g.to_bits(), g.to_bits()));
        let (da, db) = Sub.backward(a, b, Sub.scalar(a, b), g);
        assert_eq!((da.to_bits(), db.to_bits()), (g.to_bits(), g.to_bits() ^ 0x80000000));
        // Evaluate each specified F32 operation independently through F64, with
        // explicit intermediate F32 rounding for Division's two quotients.
        let lhs_product = (f64::from(g) * f64::from(decoded_b)) as f32;
        let rhs_product = (f64::from(g) * f64::from(decoded_a)) as f32;
        let (da, db) = Mul.backward(a, b, Mul.scalar(a, b), g);
        same_f32(da, lhs_product);
        same_f32(db, rhs_product);
        let quotient = (f64::from(decoded_a) / f64::from(decoded_b)) as f32;
        let partial = (f64::from(quotient) / f64::from(decoded_b)) as f32;
        let (da, db) = Div::default().backward(a, b, Div::default().scalar(a, b), g);
        same_f32(da, (f64::from(g) / f64::from(decoded_b)) as f32);
        same_f32(db, -((f64::from(g) * f64::from(partial)) as f32));
        same_f32(Neg.backward(a, Neg.scalar(a), g), -g);
        let (da, db, dc) = Fma::default().backward(a, b, a, Fma::default().scalar(a, b, a), g);
        same_f32(da, lhs_product);
        same_f32(db, rhs_product);
        assert_eq!(dc.to_bits(), g.to_bits());
    }
}

#[test]
fn every_narrow_encoding_accepts_and_returns_f32_gradients() {
    use clumsy_compute::{
        BF16,
        F8E4M3FN,
        F8E5M2,
        F16,
    };
    for bits in 0..=u16::MAX {
        let a = F16::from_bits(bits);
        let b = F16::from_f32(1.5);
        narrow_case(a, b, a.to_f32(), b.to_f32());
        let a = BF16::from_bits(bits);
        let b = BF16::from_f32(1.5);
        narrow_case(a, b, a.to_f32(), b.to_f32());
    }
    for bits in 0..=u8::MAX {
        let a = F8E4M3FN::from_bits(bits);
        let b = F8E4M3FN::from_f32(1.5);
        narrow_case(a, b, a.to_f32(), b.to_f32());
        let a = F8E5M2::from_bits(bits);
        let b = F8E5M2::from_f32(1.5);
        narrow_case(a, b, a.to_f32(), b.to_f32());
    }
}

#[test]
fn narrow_forward_overflow_does_not_erase_arithmetic_gradients() {
    use clumsy_compute::{
        F8E4M3FN,
        F16,
    };
    let a = F16::from_f32(65504.);
    let b = F16::from_f32(2.);
    assert!(Mul.scalar(a, b).to_f32().is_infinite());
    assert_eq!(Mul.backward(a, b, Mul.scalar(a, b), 1.), (2f32, 65504.));
    let a = F8E4M3FN::from_f32(448.);
    let b = F8E4M3FN::from_f32(2.);
    assert_eq!(Mul.backward(a, b, Mul.scalar(a, b), 1e-12), (2e-12f32, 448. * 1e-12));
}
