use clumsy_compute::{
    BF16,
    BF16x2,
    Cast,
    Contiguous,
    Division,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E4M3FNx4,
    F8E5M2,
    F8E5M2x2,
    F8E5M2x4,
    F16,
    F16x2,
    RawTensor,
    Simd128,
    Simd256,
    Simd512,
    ops::{
        Binary,
        BinaryBackward,
        BinaryOp,
        Div,
        Policy,
        Rounding,
    },
};
#[path = "common/division_policy_kernels.rs"]
mod policy_kernels;

#[test]
fn shared_native_policy_fixtures_preserve_values_and_output_guards_on_cpu() {
    #[repr(align(64))]
    struct Aligned<T>([T; 96]);
    macro_rules! dtype {
        ($ty:ty,$scalar:ident,$packet:ident,$map:ident) => {{
            let a = Aligned([3f32.conv::<$ty>(); 96]);
            let b = Aligned([2f32.conv::<$ty>(); 96]);
            let mut output = Aligned([9f32.conv::<$ty>(); 96]);
            for (entry, count) in [
                (
                    policy_kernels::$scalar as unsafe extern "C" fn(*const $ty, *const $ty, *mut $ty),
                    4,
                ),
                (
                    policy_kernels::$packet as unsafe extern "C" fn(*const $ty, *const $ty, *mut $ty),
                    4 * 16 / size_of::<$ty>(),
                ),
            ] {
                output.0.fill(9f32.conv());
                unsafe {
                    entry(a.0.as_ptr(), b.0.as_ptr(), output.0.as_mut_ptr());
                }
                for value in &output.0[..count] {
                    assert_eq!(value.to_bits(), 1.5f32.conv::<$ty>().to_bits());
                }
                for value in &output.0[count..] {
                    assert_eq!(value.to_bits(), 9f32.conv::<$ty>().to_bits());
                }
            }
            output.0.fill(9f32.conv());
            unsafe {
                policy_kernels::$map(a.0.as_ptr(), b.0.as_ptr(), output.0.as_mut_ptr(), 17);
            }
            for value in &output.0[..17] {
                assert_eq!(value.to_bits(), 1.5f32.conv::<$ty>().to_bits());
            }
            for value in &output.0[17..] {
                assert_eq!(value.to_bits(), 9f32.conv::<$ty>().to_bits());
            }
        }};
    }
    dtype!(f32, scalar_f32, packet_f32, map_standard_f32);
    dtype!(F16, scalar_f16, packet_f16, map_standard_f16);
    dtype!(BF16, scalar_bf16, packet_bf16, map_standard_bf16);
}

#[test]
fn explicit_cpu_division_and_default_keep_ieee_working_results() {
    let values = [
        0.,
        -0.,
        1.,
        -1.,
        3.,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7f800001),
    ];
    for a in values {
        for b in values {
            let expected = a / b;
            for actual in [
                a.div_full(b),
                a.div_approx(b),
                Div::default().scalar(a, b),
                Div(Policy::Full, Rounding::Default).scalar(a, b),
                Div(Policy::Approx, Rounding::Default).scalar(a, b),
            ] {
                assert!(actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan());
            }
        }
    }
    let mut state = 0x5aab_cd93_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..100_000 {
        let a = f64::from_bits(next());
        let b = f64::from_bits(next());
        let expected = a / b;
        for actual in [a.div_full(b), a.div_approx(b), Div::default().scalar(a, b)] {
            assert!(actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan());
        }
    }
}

#[test]
fn narrow_modes_keep_the_previous_conversion_order_and_full_ignores_fast() {
    macro_rules! dtype {
        ($ty:ty,$working:ty,$encodings:expr) => {{
            for bits in 0u32..$encodings {
                let a = <$ty>::from_bits(bits as _);
                for rhs in [bits.wrapping_mul(357).wrapping_add(123), 0, 1, 0x3fff, 0x7f7f, 0xffff] {
                    let b = <$ty>::from_bits(rhs as _);
                    // Independent previous formula, not the new division trait.
                    let x = a.conv::<$working>();
                    let y = b.conv::<$working>();
                    let want = (x / y).conv::<$ty>();
                    for got in [a.div_full(b), a.div_approx(b), a / b] {
                        assert!(
                            got.to_bits() == want.to_bits() || got.to_f32().is_nan() && want.to_f32().is_nan(),
                            "{} a={bits:x} b={rhs:x}: {got:?} != {want:?}",
                            stringify!($ty)
                        );
                    }
                }
            }
        }};
    }
    dtype!(F16, f32, 65536);
    dtype!(BF16, f32, 65536);
    dtype!(F8E4M3FN, F16, 256);
    dtype!(F8E5M2, F16, 256);
}

#[test]
fn packed_and_simd_division_preserve_lanes_and_explicit_modes() {
    macro_rules! packed {
        ($ty:ty) => {{
            let a = <$ty>::from_lanes(core::array::from_fn(|i| ((i + 3) as f32).conv()));
            let b = <$ty>::from_lanes(core::array::from_fn(|i| ((i + 2) as f32).conv()));
            for got in [a / b, a.div_full(b), a.div_approx(b)] {
                for ((got, x), y) in got.lanes().iter().zip(a.lanes().iter()).zip(b.lanes().iter()) {
                    assert_eq!(got.to_bits(), x.div_full(*y).to_bits());
                }
            }
        }};
    }
    packed!(F16x2);
    packed!(BF16x2);
    packed!(F8E4M3FNx2);
    packed!(F8E5M2x2);
    packed!(F8E4M3FNx4);
    packed!(F8E5M2x4);
    macro_rules! packet {
        ($ty:ty,$p:ident) => {{
            let a = $p::<$ty>::splat(3.0f32.conv());
            let b = $p::<$ty>::splat(2.0f32.conv());
            for got in [a / b, a.div_full(b), a.div_approx(b)] {
                assert!(got.into_buffer().iter().all(|x| (*x).conv::<f32>() == 1.5));
            }
        }};
    }
    macro_rules! widths {
        ($ty:ty) => {
            packet!($ty, Simd128);
            packet!($ty, Simd256);
            packet!($ty, Simd512);
        };
    }
    widths!(f32);
    widths!(f64);
    widths!(F16);
    widths!(BF16);
    widths!(F8E4M3FN);
    widths!(F8E5M2);
}

#[test]
fn one_operation_identity_keeps_the_analytical_backward_rule() {
    assert_eq!(<Div as BinaryOp<f32>>::OP, Some(Binary::Div));
    assert_eq!(Div::default().backward(6f32, 2., 3., 4.), (2., -6.));
    assert_eq!(
        Div::default().backward(F16::from_f32(6.), F16::from_f32(2.), F16::from_f32(3.), 4f32),
        (2., -6.)
    );
    assert_eq!(3.0f32.div_full(2.0), 1.5);
    assert_eq!(3.0f32.div_approx(2.0), 1.5);
}

/// The cases that separate the divisor gradient's evaluation orders, with the
/// bits PyTorch 2.13.0 returns for them on CPU and CUDA. In the last one the
/// quotient is out of range, so the gradient is too.
#[test]
fn divisor_gradient_divides_twice_before_it_multiplies() {
    for (lhs, rhs, grad, expected) in [
        (1e-20f32, 1e-23, 1., 0xeaa5_6fa5u32),
        (1e38, 1e20, 1., 0xbc23_d709),
        (3., 2., 1., 0xbf40_0000),
        (1e38, 1e-10, 1e-30, 0xff80_0000),
    ] {
        let (_, divisor) = Div::default().backward(lhs, rhs, lhs / rhs, grad);
        assert_eq!(divisor.to_bits(), expected, "{lhs:e} / {rhs:e}");
    }
}

#[test]
fn division_ignores_rounding_for_non_integer_dtypes() {
    #[derive(Clone, Copy)]
    struct Value(u32);
    impl core::ops::Div for Value {
        type Output = u64;
        fn div(self, rhs: Self) -> u64 {
            u64::from(self.0) / u64::from(rhs.0)
        }
    }
    assert_eq!(Div::default().scalar(Value(17), Value(2)), 8u64);
    assert_eq!(Div::default().scalar(17u32, 2), 8);
    assert_eq!((Simd128::splat(17u32) / Simd128::splat(2)).into_buffer(), [8; 4]);
    for policy in [Policy::Full, Policy::Approx] {
        for rounding in [Rounding::Default, Rounding::Ceil, Rounding::Floor] {
            let op = Div(policy, rounding);
            assert_eq!(op.scalar(Value(17), Value(2)), 8u64);
            assert_eq!(op.scalar(3f32, 2.), 1.5);
            assert_eq!(op.scalar(3f64, 2.), 1.5);
            assert_eq!(
                op.scalar(F16::from_f32(3.), F16::from_f32(2.)).to_bits(),
                F16::from_f32(1.5).to_bits()
            );
            assert_eq!(
                op.scalar(Simd128::splat(3f32), Simd128::splat(2.)).into_buffer(),
                [1.5; 4]
            );
            assert_eq!(
                BinaryOp::<f32, f32>::vector128(&op, Simd128::splat(3f32), Simd128::splat(2.)),
                [1.5; 4]
            );
            assert_eq!(op.backward(3f32, 2., 1.5, 1.), (0.5, -0.75));
        }
    }
}

#[test]
fn floating_unswitch_preserves_configuration_without_affecting_arithmetic() {
    for policy in [Policy::Full, Policy::Approx] {
        for rounding in [Rounding::Default, Rounding::Ceil, Rounding::Floor] {
            let op = Div(policy, rounding);
            macro_rules! dtype {
                ($ty:ty,$a:expr,$b:expr,$bits:expr) => {{
                    let mut calls = 0;
                    let selected = <Div as BinaryOp<$ty>>::unswitch(&op, |selected| {
                        calls += 1;
                        *selected
                    });
                    assert_eq!(calls, 1);
                    assert_eq!(selected, op);
                    let evaluate = || <Div as BinaryOp<$ty>>::unswitch(&op, |selected| selected.scalar($a, $b));
                    let bits = $bits;
                    assert_eq!(
                        bits(evaluate()),
                        bits(Div(policy, Rounding::Default).scalar($a, $b))
                    );
                }};
            }
            dtype!(f32, 3f32, 2f32, f32::to_bits);
            dtype!(f64, 3f64, 2f64, f64::to_bits);
            dtype!(
                Simd128<f64>,
                Simd128::splat(3f64),
                Simd128::splat(2f64),
                |value: Simd128<f64>| value.into_buffer().map(f64::to_bits)
            );
        }
    }
}

#[test]
fn integer_rounding_survives_unswitch_packets_and_scalar_tails() {
    use clumsy_compute::memory::Global;
    let cases = [
        (7, 3, 2, 3, 2),
        (-7, 3, -2, -2, -3),
        (7, -3, -2, -2, -3),
        (-7, -3, 2, 3, 2),
        (6, 3, 2, 2, 2),
        (0, -3, 0, 0, 0),
        (i32::MIN, 1, i32::MIN, i32::MIN, i32::MIN),
    ];
    let lhs: [i32; 19] = core::array::from_fn(|i| cases[i % cases.len()].0);
    let rhs: [i32; 19] = core::array::from_fn(|i| cases[i % cases.len()].1);
    for policy in [Policy::Full, Policy::Approx] {
        for rounding in [Rounding::Default, Rounding::Ceil, Rounding::Floor] {
            let op = Div(policy, rounding);
            let expected: [i32; 19] = core::array::from_fn(|i| {
                let (_, _, native, ceil, floor) = cases[i % cases.len()];
                match rounding {
                    Rounding::Default => native,
                    Rounding::Ceil => ceil,
                    Rounding::Floor => floor,
                }
            });
            <Div as BinaryOp<i32>>::unswitch(&op, |selected| {
                assert_eq!(*selected, op);
                for i in 0..lhs.len() {
                    assert_eq!(selected.scalar(lhs[i], rhs[i]), expected[i]);
                }
            });
            let mut output = [0i32; 19];
            unsafe {
                let layout = Contiguous::new(lhs.len());
                RawTensor::new(Global::from(&lhs), layout).map2(
                    &RawTensor::new(Global::from(&rhs), layout),
                    &RawTensor::new(Global::from(&mut output), layout),
                    &op,
                );
            }
            assert_eq!(output, expected);
            assert_eq!(op.scalar(7u32, 3), if rounding == Rounding::Ceil { 3 } else { 2 });
        }
    }
}
