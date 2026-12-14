//! Operator forwarding mirrors the stored element, not the raw SIMD words.
//! <https://doc.rust-lang.org/reference/expressions/operator-expr.html>
use clumsy_compute::{
    Simd128,
    Simd256,
    Simd512,
    VectorElement,
};
use core::{
    fmt::Debug,
    hint::black_box,
    ops::*,
};
use std::{
    cell::Cell,
    panic::{
        AssertUnwindSafe,
        catch_unwind,
    },
};

#[test]
fn integers_forward_all_binary_operators_and_not_at_every_width() {
    macro_rules! check {
        ($packet:ident, $ty:ty, $n:expr) => {{
            for trial in 0..64usize {
                let a: [$ty; $n] = core::array::from_fn(|i| ((trial + i * 3) % 9 + 8) as $ty);
                let b: [$ty; $n] = core::array::from_fn(|i| ((trial * 5 + i * 7) % 7 + 1) as $ty);
                let shifts: [$ty; $n] = core::array::from_fn(|i| ((trial + i) % <$ty>::BITS as usize) as $ty);
                let x = $packet::<$ty>::from_buffer(a);
                let y = $packet::<$ty>::from_buffer(b);
                let s = $packet::<$ty>::from_buffer(shifts);
                assert_eq!((x + y).into_buffer(), core::array::from_fn(|i| a[i] + b[i]));
                assert_eq!((x - y).into_buffer(), core::array::from_fn(|i| a[i] - b[i]));
                assert_eq!((x * y).into_buffer(), core::array::from_fn(|i| a[i] * b[i]));
                assert_eq!((x / y).into_buffer(), core::array::from_fn(|i| a[i] / b[i]));
                assert_eq!((x % y).into_buffer(), core::array::from_fn(|i| a[i] % b[i]));
                assert_eq!((x | y).into_buffer(), core::array::from_fn(|i| a[i] | b[i]));
                assert_eq!((x & y).into_buffer(), core::array::from_fn(|i| a[i] & b[i]));
                assert_eq!((x ^ y).into_buffer(), core::array::from_fn(|i| a[i] ^ b[i]));
                assert_eq!((x << s).into_buffer(), core::array::from_fn(|i| a[i] << shifts[i]));
                assert_eq!((x >> s).into_buffer(), core::array::from_fn(|i| a[i] >> shifts[i]));
                assert_eq!((!x).into_buffer(), a.map(|v| !v));
            }
        }};
    }
    macro_rules! types { ($($ty:ty),+) => { $(
        check!(Simd128, $ty, 16/size_of::<$ty>());
        check!(Simd256, $ty, 32/size_of::<$ty>());
        check!(Simd512, $ty, 64/size_of::<$ty>());
    )+ }; }
    types!(u8, i8, u16, i16, u32, i32, u64, i64);
}

#[test]
fn signed_negation_division_remainder_and_right_shift_match_elements() {
    macro_rules! check {
        ($packet:ident, $ty:ty, $n:expr) => {{
            let a: [$ty; $n] = core::array::from_fn(|i| -((i % 31 + 1) as $ty));
            let b: [$ty; $n] = core::array::from_fn(|i| (i % 7 + 1) as $ty);
            let x = $packet::<$ty>::from_buffer(a);
            let y = $packet::<$ty>::from_buffer(b);
            assert_eq!((-x).into_buffer(), a.map(|v| -v));
            assert_eq!((x / y).into_buffer(), core::array::from_fn(|i| a[i] / b[i]));
            assert_eq!((x % y).into_buffer(), core::array::from_fn(|i| a[i] % b[i]));
            assert_eq!((x >> y).into_buffer(), core::array::from_fn(|i| a[i] >> b[i]));
        }};
    }
    macro_rules! types { ($($ty:ty),+) => { $(
        check!(Simd128, $ty, 16/size_of::<$ty>());
        check!(Simd256, $ty, 32/size_of::<$ty>());
        check!(Simd512, $ty, 64/size_of::<$ty>());
    )+ }; }
    types!(i8, i16, i32, i64);
}

fn same_outcome<T: Copy + Eq + Debug, B: AsRef<[T]>>(scalar: impl FnOnce() -> T, packet: impl FnOnce() -> B) {
    let scalar = catch_unwind(AssertUnwindSafe(scalar));
    let packet = catch_unwind(AssertUnwindSafe(packet));
    assert_eq!(
        scalar.is_err(),
        packet.is_err(),
        "panic outcome must match the element operator"
    );
    if let (Ok(expected), Ok(got)) = (scalar, packet) {
        assert!(
            got.as_ref().iter().all(|value| *value == expected),
            "expected {expected:?}"
        );
    }
}

#[test]
fn overflow_zero_divisors_and_invalid_shifts_follow_the_compiled_scalar_policy() {
    macro_rules! pair { ($packet:ident, $ty:ty, $a:expr, $b:expr, $op:tt) => {{
        let a = black_box($a); let b = black_box($b);
        same_outcome(|| a $op b,
            || ($packet::<$ty>::splat(a) $op $packet::<$ty>::splat(b)).into_buffer());
    }}; }
    macro_rules! check { ($packet:ident, $ty:ty) => {{
        pair!($packet, $ty, <$ty>::MAX, 1 as $ty, +);
        pair!($packet, $ty, <$ty>::MIN, 1 as $ty, -);
        pair!($packet, $ty, <$ty>::MAX, 2 as $ty, *);
        pair!($packet, $ty, 1 as $ty, 0 as $ty, /);
        pair!($packet, $ty, 1 as $ty, 0 as $ty, %);
        pair!($packet, $ty, 1 as $ty, <$ty>::BITS as $ty, <<);
        pair!($packet, $ty, 1 as $ty, <$ty>::BITS as $ty, >>);
    }}; }
    macro_rules! types { ($($ty:ty),+) => { $(
        check!(Simd128, $ty); check!(Simd256, $ty); check!(Simd512, $ty);
    )+ }; }
    types!(u8, i8, u16, i16, u32, i32, u64, i64);
    macro_rules! signed { ($packet:ident, $ty:ty) => {{
        pair!($packet, $ty, <$ty>::MIN, -1 as $ty, /);
        pair!($packet, $ty, <$ty>::MIN, -1 as $ty, %);
        pair!($packet, $ty, 1 as $ty, -1 as $ty, <<);
        pair!($packet, $ty, 1 as $ty, -1 as $ty, >>);
        let a = black_box(<$ty>::MIN);
        same_outcome(|| -a, || (-$packet::<$ty>::splat(a)).into_buffer());
    }}; }
    macro_rules! signed_types { ($($ty:ty),+) => { $(
        signed!(Simd128, $ty); signed!(Simd256, $ty); signed!(Simd512, $ty);
    )+ }; }
    signed_types!(i8, i16, i32, i64);
}

#[test]
fn floating_remainder_and_negation_preserve_the_existing_scalar_rules() {
    macro_rules! check {
        ($packet:ident, $ty:ty, $n:expr, $values:expr) => {{
            let values: &[$ty] = &$values;
            for trial in 0..values.len() {
                let a: [$ty; $n] = core::array::from_fn(|i| values[(trial + i) % values.len()]);
                let b: [$ty; $n] = core::array::from_fn(|i| values[(trial * 3 + i + 1) % values.len()]);
                let x = $packet::<$ty>::from_buffer(a);
                let y = $packet::<$ty>::from_buffer(b);
                for (got, expected) in [
                    ((x % y).into_buffer(), core::array::from_fn(|i| a[i] % b[i])),
                    ((-x).into_buffer(), a.map(|v| -v)),
                ] {
                    for (got, expected) in got.into_iter().zip(expected) {
                        assert!(got.to_bits() == expected.to_bits() || (got.is_nan() && expected.is_nan()));
                    }
                }
            }
        }};
    }
    macro_rules! widths {
        ($ty:ty, $values:expr) => {
            check!(Simd128, $ty, 16 / size_of::<$ty>(), $values);
            check!(Simd256, $ty, 32 / size_of::<$ty>(), $values);
            check!(Simd512, $ty, 64 / size_of::<$ty>(), $values);
        };
    }
    widths!(
        f32,
        [
            0.0,
            -0.0,
            1.0,
            -1.5,
            7.0,
            f32::from_bits(1),
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7f80_0001)
        ]
    );
    widths!(
        f64,
        [
            0.0,
            -0.0,
            1.0,
            -1.5,
            7.0,
            f64::from_bits(1),
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff0_0000_0000_0001)
        ]
    );
}

thread_local! {
    static NEXT: Cell<u32> = const { Cell::new(0) };
    static OPERATOR: Cell<u32> = const { Cell::new(0) };
}
#[derive(Clone, Copy)]
#[repr(transparent)]
struct Code(u32);
macro_rules! code_element {
    ($bytes:literal) => {
        // Transparent u32 and its exact array: no padding, pointers or invalid bits.
        unsafe impl VectorElement<$bytes> for Code {
            const VALUES: usize = $bytes / 4;
            const LOGICAL_ELEMENTS: usize = $bytes / 4;
            type Buffer = [Code; $bytes / 4];
            type Mapped<U: Copy> = [U; $bytes / 4];
            #[inline(always)]
            fn mapped<U: Copy>(f: impl FnMut(usize) -> U) -> Self::Mapped<U> {
                core::array::from_fn(f)
            }
            #[inline(always)]
            fn gather(f: impl FnMut(usize) -> Self) -> Self::Buffer {
                core::array::from_fn(f)
            }
            fn splat_buffer(value: Self) -> Self::Buffer {
                [value; $bytes / 4]
            }
        }
    };
}
code_element!(16);
code_element!(32);
code_element!(64);
fn visit(operator: u32, a: u32, b: Option<u32>) {
    OPERATOR.with(|expected| assert_eq!(operator, expected.get()));
    NEXT.with(|next| {
        let index = next.get();
        assert_eq!(a, 20 + index);
        if let Some(b) = b {
            assert_eq!(b, 1 + index);
        }
        next.set(index + 1);
    });
}
macro_rules! code_ops { ($($op:ident::$method:ident => $id:literal),+ $(,)?) => { $(
    impl $op for Code {
        type Output = Self;
        fn $method(self, rhs: Self) -> Self {
            visit($id, self.0, Some(rhs.0)); Code(self.0+rhs.0+100*$id)
        }
    }
)+ }; }
code_ops!(Add::add=>1, Sub::sub=>2, Mul::mul=>3, Div::div=>4, Rem::rem=>5,
    BitOr::bitor=>6, BitAnd::bitand=>7, BitXor::bitxor=>8, Shl::shl=>9, Shr::shr=>10);
impl Not for Code {
    type Output = Self;
    fn not(self) -> Self {
        visit(11, self.0, None);
        Code(self.0 + 1100)
    }
}
impl Neg for Code {
    type Output = Self;
    fn neg(self) -> Self {
        visit(12, self.0, None);
        Code(self.0 + 1200)
    }
}

#[test]
fn every_operator_calls_the_downstream_implementation_once_per_stored_value_in_order() {
    macro_rules! check {
        ($packet:ident, $n:literal) => {{
            let x = $packet::<Code>::from_buffer(core::array::from_fn(|i| Code(20 + i as u32)));
            let y = $packet::<Code>::from_buffer(core::array::from_fn(|i| Code(1 + i as u32)));
            for id in 1..=12 {
                NEXT.with(|n| n.set(0));
                OPERATOR.with(|n| n.set(id));
                let result = match id {
                    1 => x + y,
                    2 => x - y,
                    3 => x * y,
                    4 => x / y,
                    5 => x % y,
                    6 => x | y,
                    7 => x & y,
                    8 => x ^ y,
                    9 => x << y,
                    10 => x >> y,
                    11 => !x,
                    _ => -x,
                };
                assert_eq!(NEXT.with(Cell::get), $n);
                let expected =
                    core::array::from_fn(|i| 20 + i as u32 + 100 * id + if id <= 10 { 1 + i as u32 } else { 0 });
                assert_eq!(result.into_buffer().map(|v| v.0), expected);
            }
        }};
    }
    check!(Simd128, 4);
    check!(Simd256, 8);
    check!(Simd512, 16);
}

#[test]
fn an_add_only_downstream_type_does_not_need_the_other_operator_traits() {
    #[derive(Clone, Copy)]
    #[repr(transparent)]
    struct SaturatingCode(u32);
    // Transparent u32 with an exact four-element array.
    unsafe impl VectorElement<16> for SaturatingCode {
        const VALUES: usize = 4;
        const LOGICAL_ELEMENTS: usize = 4;
        type Buffer = [Self; 4];
        type Mapped<U: Copy> = [U; 4];
        #[inline(always)]
        fn mapped<U: Copy>(f: impl FnMut(usize) -> U) -> Self::Mapped<U> {
            core::array::from_fn(f)
        }
        #[inline(always)]
        fn gather(f: impl FnMut(usize) -> Self) -> Self::Buffer {
            core::array::from_fn(f)
        }
        fn splat_buffer(value: Self) -> Self::Buffer {
            [value; 4]
        }
    }
    impl Add for SaturatingCode {
        type Output = Self;
        fn add(self, rhs: Self) -> Self {
            Self(self.0.saturating_add(rhs.0))
        }
    }
    let x = Simd128::splat(SaturatingCode(u32::MAX));
    assert_eq!(
        (x + Simd128::splat(SaturatingCode(1))).into_buffer().map(|v| v.0),
        [u32::MAX; 4]
    );
}
