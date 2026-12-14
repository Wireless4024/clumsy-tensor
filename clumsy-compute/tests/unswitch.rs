//! Traversal specialization is optional, calls once, and preserves configuration.
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
    Simd128,
    ops::*,
};

#[test]
fn default_accepts_a_move_only_callback_and_returns_its_result() {
    struct NoEvaluation;
    impl UnaryOp<u32> for NoEvaluation {
        type Output = u64;
        fn scalar(&self, _: u32) -> u64 {
            panic!("unswitch must not evaluate values")
        }
    }
    let mut calls = 0;
    let owned = String::from("once");
    let result: Result<String, u32> = NoEvaluation.unswitch(|_| {
        calls += 1;
        Ok(owned)
    });
    assert_eq!(result.unwrap(), "once");
    assert_eq!(calls, 1);
    assert_eq!(NoEvaluation.unswitch(|_| Err::<(), _>(17)), Err(17));
}

#[test]
fn gelu_specialization_preserves_every_configuration_and_dtype() {
    for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
        let configured = Gelu::new(variant);
        macro_rules! dtype {
            ($ty:ty,$x:expr) => {{
                let x: $ty = $x;
                let expected = configured.scalar(x);
                let mut calls = 0;
                let actual = <Gelu as UnaryOp<$ty>>::unswitch(&configured, |selected| {
                    calls += 1;
                    assert_eq!(*selected, configured);
                    assert!(
                        selected
                            .vector128(Simd128::splat(x))
                            .as_ref()
                            .iter()
                            .all(|v| v.to_bits() == expected.to_bits())
                    );
                    selected.scalar(x)
                });
                assert_eq!(calls, 1);
                assert_eq!(actual.to_bits(), expected.to_bits());
            }};
        }
        dtype!(f32, -1.25);
        dtype!(f64, -1.25);
        dtype!(F16, F16::from_f32(-1.25));
        dtype!(BF16, BF16::from_f32(-1.25));
        dtype!(F8E4M3FN, F8E4M3FN::from_f32(-1.25));
        dtype!(F8E5M2, F8E5M2::from_f32(-1.25));
    }
}

#[test]
fn downstream_operation_can_override_without_a_new_dispatch_trait() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Custom {
        negate: bool,
        bias: f32,
    }
    impl UnaryOp<f32> for Custom {
        type Output = f32;
        fn scalar(&self, x: f32) -> f32 {
            (if self.negate { -x } else { x }) + self.bias
        }
        fn unswitch<R>(&self, run: impl FnOnce(&Self) -> R) -> R {
            if self.negate {
                run(&Self {
                    negate: true,
                    bias: self.bias,
                })
            } else {
                run(&Self {
                    negate: false,
                    bias: self.bias,
                })
            }
        }
    }
    fn visit<O: UnaryOp<f32, Output = f32>>(op: &O, values: &[f32]) -> Vec<f32> {
        op.unswitch(|selected| values.iter().map(|&x| selected.scalar(x)).collect())
    }
    for negate in [false, true] {
        let op = Custom { negate, bias: 0.75 };
        let input = [-2., -0., 0., 3.];
        assert_eq!(visit(&op, &input), input.map(|x| op.scalar(x)));
    }
    let closure = |x: f32| x + 3.0;
    assert_eq!(visit(&closure, &[1., 2.]), [4., 5.]);
}

#[test]
fn callback_unwinding_does_not_retry_or_mutate_the_operation() {
    let op = Gelu::new(GeluVariant::Full);
    let mut calls = 0;
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        <Gelu as UnaryOp<f32>>::unswitch(&op, |selected| {
            calls += 1;
            assert_eq!(*selected, op);
            panic!("callback failure")
        })
    }));
    assert!(failed.is_err());
    assert_eq!(calls, 1);
    assert_eq!(op.variant, GeluVariant::Full);
}

#[test]
fn default_keeps_borrowed_noncopy_operation_and_captured_state() {
    struct Stateful(String);
    impl UnaryOp<u32> for Stateful {
        type Output = u64;
        fn scalar(&self, x: u32) -> u64 {
            u64::from(x) + self.0.len() as u64
        }
    }
    let op = Stateful(String::from("borrowed"));
    let owned = Box::new(7u32);
    assert_eq!(op.unswitch(|selected| selected.scalar(*owned)), 15);
    assert_eq!(op.0, "borrowed");
}

#[test]
fn other_activation_specializations_preserve_configuration_and_call_once() {
    macro_rules! check {
        ($ty:ty,$op:expr) => {{
            let configured = $op;
            for value in [-8.0f32, -1.25, -0.0, 0.0, 1.0, 8.0] {
                let x: $ty = clumsy_compute::Cast::conv(value);
                let expected = configured.scalar(x);
                let mut calls = 0;
                let owned = String::from("once");
                let (actual, result) = <_ as UnaryOp<$ty>>::unswitch(&configured, |selected| {
                    calls += 1;
                    assert_eq!(*selected, configured);
                    assert!(
                        selected
                            .vector128(Simd128::splat(x))
                            .as_ref()
                            .iter()
                            .all(|v| v.to_bits() == expected.to_bits())
                    );
                    (selected.scalar(x), owned)
                });
                assert_eq!(calls, 1);
                assert_eq!(result, "once");
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }};
    }
    macro_rules! dtype {
        ($ty:ty) => {{
            for variant in [SigmoidVariant::Native, SigmoidVariant::Accurate] {
                check!($ty, Sigmoid::new(variant));
            }
            for variant in [SiluVariant::Native, SiluVariant::Accurate] {
                check!($ty, Silu::new(variant));
            }
            for variant in [TanhVariant::Native, TanhVariant::Accurate] {
                check!($ty, Tanh::new(variant));
            }
        }};
    }
    dtype!(f32);
    dtype!(f64);
    dtype!(F16);
    dtype!(BF16);
    dtype!(F8E4M3FN);
    dtype!(F8E5M2);
}

#[test]
fn identity_rounding_and_f64_reciprocal_keep_configuration_and_move_only_callbacks() {
    fn check<T: Copy, O: UnaryOp<T> + PartialEq + core::fmt::Debug>(op: O) {
        let mut calls = 0;
        let owned = String::from("selected");
        let result = op.unswitch(|selected| {
            calls += 1;
            assert_eq!(*selected, op);
            owned
        });
        assert_eq!(calls, 1);
        assert_eq!(result, "selected");
    }
    for mode in [
        RoundMode::NearestEven,
        RoundMode::NearestAway,
        RoundMode::TowardZero,
        RoundMode::Up,
        RoundMode::Down,
    ] {
        check::<u32, _>(Round(mode));
    }
    for policy in [Policy::Full, Policy::Approx] {
        check::<f64, _>(Recip(policy));
    }
}
