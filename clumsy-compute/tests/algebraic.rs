use clumsy_compute::{
    F16,
    F16x2,
    algebraic,
};
use std::cell::RefCell;

#[algebraic]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0;
    for i in 0..a.len().min(b.len()) {
        sum += a[i] * b[i];
    }
    sum
}

#[algebraic]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..a.len().min(b.len()) {
        sum += a[i] * b[i];
    }
    sum
}

#[test]
fn dot_preserves_literal_inference_and_slice_bounds() {
    assert_eq!(dot_f32(&[], &[]), 0.0);
    assert_eq!(dot_f64(&[], &[1.0]), 0.0);
    assert_eq!(dot_f32(&[1.0, 2.0, 99.0], &[3.0, 4.0]), 11.0);
    assert_eq!(dot_f64(&[1.0, 2.0], &[3.0, 4.0, 99.0]), 11.0);
    assert_eq!(dot_f32(&[1.0, -2.0, 4.0], &[3.0, 4.0, 2.0]), 3.0);
    assert_eq!(dot_f64(&[1.0, -2.0, 4.0], &[3.0, 4.0, 2.0]), 3.0);
}

macro_rules! numeric_ops {
    ($name:ident, $ty:ty) => {
        #[algebraic]
        fn $name(a: $ty, b: $ty) -> [$ty; 9] {
            let mut value = a;
            value += b;
            value -= b;
            value *= b;
            value /= b;
            value %= b;
            [
                a + b,
                &a - b,
                a * &b,
                &a / &b,
                a % b,
                value,
                &a + &b,
                &a * b,
                a / &b,
            ]
        }
    };
}
numeric_ops!(ops_f32, f32);
numeric_ops!(ops_f64, f64);
numeric_ops!(ops_i32, i32);
numeric_ops!(ops_usize, usize);

#[algebraic]
fn literals(a: f32, b: f64, i: i32) -> (f32, f64, i32) {
    (a + 1f32 + 2.0, b + 1f64 + 2.0, i + (2 * 3) - 1)
}

#[algebraic]
#[deny(unused_parens)]
fn grouped(a: f32, b: f32) -> f32 {
    (a + b) * (a - b) + a / (b + 1.0)
}

struct Scalar(f64);
impl Scalar {
    #[algebraic]
    fn scale(&mut self, factor: f64) -> f64 {
        self.0 *= factor;
        self.0
    }
}

#[test]
fn packed_half_binary_operators_preserve_lanes_and_intermediate_rounding() {
    #[algebraic]
    fn ops(a: F16x2, b: &F16x2) -> [F16x2; 5] {
        [a + *b, &a - b, a * b, &a / *b, (a + *b) - a]
    }

    let a = F16x2::from_lanes([1024.0, -6.0].map(F16::from_f32));
    let b = F16x2::from_lanes([0.5, 2.0].map(F16::from_f32));
    // 1024 + 0.5 rounds to 1024 in the low half before the final subtraction.
    assert_eq!(
        ops(a, &b).map(|pair| pair.lanes().map(F16::to_f32)),
        [
            [1024.0, -4.0],
            [1023.5, -8.0],
            [512.0, -12.0],
            [2048.0, -3.0],
            [0.0, 2.0]
        ]
    );
}

#[test]
fn primitive_values_references_assignments_and_methods() {
    assert_eq!(ops_f32(8.0, 2.0), [10.0, 6.0, 16.0, 4.0, 0.0, 0.0, 10.0, 16.0, 4.0]);
    assert_eq!(ops_f64(8.0, 2.0), [10.0, 6.0, 16.0, 4.0, 0.0, 0.0, 10.0, 16.0, 4.0]);
    assert_eq!(ops_i32(8, 2), [10, 6, 16, 4, 0, 0, 10, 16, 4]);
    assert_eq!(ops_usize(8, 2), [10, 6, 16, 4, 0, 0, 10, 16, 4]);
    assert_eq!(literals(1.0, 1.0, 1), (4.0, 4.0, 6));
    assert_eq!(grouped(3.0, 1.0), 9.5);
    assert_eq!(Scalar(4.0).scale(2.0), 8.0);
}

#[cfg(debug_assertions)]
#[test]
fn integer_overflow_remains_checked() {
    #[algebraic]
    fn add(a: u8, b: u8) -> u8 {
        a + b
    }
    #[algebraic]
    fn add_assign(mut a: u8, b: u8) -> u8 {
        a += b;
        a
    }
    assert!(std::panic::catch_unwind(|| add(255, std::hint::black_box(1))).is_err());
    assert!(std::panic::catch_unwind(|| add_assign(255, std::hint::black_box(1))).is_err());
}

#[test]
#[algebraic]
fn operands_are_evaluated_once_in_primitive_order() {
    let events = RefCell::new(Vec::new());
    let mut values = [1.0f32];
    values[{
        events.borrow_mut().push("lhs");
        0
    }] += {
        events.borrow_mut().push("rhs");
        values[0] = 4.0;
        2.0
    };
    assert_eq!(values, [6.0]);
    assert_eq!(*events.borrow(), ["rhs", "lhs"]);

    events.borrow_mut().clear();
    let result = {
        events.borrow_mut().push("lhs");
        2.0f32
    } * {
        events.borrow_mut().push("rhs");
        3.0f32
    };
    assert_eq!(result, 6.0);
    assert_eq!(*events.borrow(), ["lhs", "rhs"]);

    // The RHS borrow guard must remain alive while the destination is evaluated.
    let held = RefCell::new(3.0f32);
    values[{
        assert!(held.try_borrow_mut().is_err());
        0
    }] += *held.borrow();
    assert_eq!(values, [9.0]);
    assert!(held.try_borrow_mut().is_ok());

    // Keep the assignment in statement position, even without an inner semicolon.
    let (): () = if true {
        values[0] += 1.0
    };
    assert_eq!(values, [10.0]);
}

macro_rules! opaque_add {
    ($a:expr, $b:expr) => {
        $a + $b
    };
}
macro_rules! grouped_receiver {
    ($expr:expr) => {
        #[algebraic]
        fn absolute() -> f32 {
            $expr.abs()
        }
    };
}
grouped_receiver!(-2.0f32);

#[algebraic]
fn scoped(a: f32) -> (f32, String, [u8; 3], usize) {
    fn nested() -> String {
        String::from("nested") + " item"
    }
    fn constant_argument<const N: usize>() -> usize {
        N
    }
    let closure = |b: f32| a * b + 1.0;
    let size = const { 1 + 2 };
    let array: [u8; 1 + 2] = [1; 1 + 2];
    let text = opaque_add!(nested(), " and macro");
    (closure(2.0), text, array, size + constant_argument::<{ 1 + 2 }>())
}

#[test]
fn closures_are_rewritten_but_items_constants_and_macro_arguments_are_opaque() {
    assert_eq!(absolute(), 2.0);
    assert_eq!(scoped(3.0), (7.0, "nested item and macro".into(), [1, 1, 1], 6));
}
