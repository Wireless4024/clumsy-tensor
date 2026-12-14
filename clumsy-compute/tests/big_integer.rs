#![feature(int_roundings)]

#[cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::{
    BigInteger,
    UBigInteger,
    big_integer::{
        UnsignedView,
        add_into,
        compare,
        mul_word_into,
        sub_into,
    },
    memory::Global,
    subgroup::{
        SubgroupValue,
        SubgroupWidth,
        Width,
    },
};
#[cfg(feature = "alloc")]
use stack_memory::Buffer;

#[test]
fn scalar_ordering_and_clumsy_comparisons_use_the_complete_integer() {
    use clumsy_compute::ops::{
        BinaryOp,
        Equal,
        Greater,
        GreaterEqual,
        Less,
        LessEqual,
        NotEqual,
    };
    fn check<T: Copy + Ord>(a: T, b: T) {
        assert_eq!(Equal.scalar(a, b), u8::from(a == b));
        assert_eq!(NotEqual.scalar(a, b), u8::from(a != b));
        assert_eq!(Less.scalar(a, b), u8::from(a < b));
        assert_eq!(LessEqual.scalar(a, b), u8::from(a <= b));
        assert_eq!(Greater.scalar(a, b), u8::from(a > b));
        assert_eq!(GreaterEqual.scalar(a, b), u8::from(a >= b));
    }
    for a in [i128::MIN, -1, 0, 1, i128::MAX] {
        for b in [i128::MIN, -1, 0, 1, i128::MAX] {
            let left = BigInteger::<7>::from(a);
            let right = BigInteger::<7>::from(b);
            assert_eq!(left.cmp(&right), a.cmp(&b));
            check(left, right);
        }
    }
    let high = UBigInteger::<129>::ONE << 4096u32;
    assert!(high > UBigInteger::from(u128::MAX));
    check(high, high - UBigInteger::ONE);
    assert!(BigInteger::<129>::MIN < BigInteger::from(i128::MIN));
    {
        use clumsy_compute::BigDecimal;
        let one = BigDecimal::<2>::ONE;
        check(one, BigDecimal::from_parts(BigInteger::from(10u8), 1));
    }
}

#[test]
fn integer_square_root_and_bit_length_cover_boundaries_and_wide_values() {
    use clumsy_compute::ops::{
        Policy,
        Sqrt,
        UnaryOp,
    };
    for value in [0u128, 1, 2, 3, 4, 8, 9, 15, 16, 17, u64::MAX as u128, u128::MAX] {
        let wide = UBigInteger::<4>::from(value);
        assert_eq!(wide.bits(), u64::from(128 - value.leading_zeros()));
        assert_eq!(u128::from(wide.isqrt()), value.isqrt());
        for policy in [Policy::Full, Policy::Approx] {
            assert_eq!(Sqrt(policy).scalar(wide), wide.isqrt());
        }
    }
    let root = (UBigInteger::<129>::ONE << 2015u32) + UBigInteger::from(123u8);
    let square = root * root;
    assert_eq!((square - UBigInteger::ONE).isqrt(), root - UBigInteger::ONE);
    assert_eq!(square.isqrt(), root);
    assert_eq!((square + root).isqrt(), root);
    assert_eq!(UBigInteger::<1>::MAX.isqrt(), UBigInteger::from(u16::MAX));
}

#[test]
fn associated_constants_have_exact_full_width_bit_patterns() {
    macro_rules! check {
        ($n:literal) => {{
            type Unsigned = UBigInteger<$n>;
            type Signed = BigInteger<$n>;
            const VALUES: [(Unsigned, Signed, u32); 4] = [
                (Unsigned::ZERO, Signed::ZERO, 0),
                (Unsigned::ONE, Signed::ONE, 1),
                (Unsigned::TWO, Signed::TWO, 2),
                (Unsigned::TEN, Signed::TEN, 10),
            ];
            for (unsigned, signed, low) in VALUES {
                let mut expected = [0; $n];
                expected[0] = low;
                assert_eq!(unsigned.limbs, expected);
                assert_eq!(signed.limbs, expected);
            }
            const UNSIGNED_BOUNDS: [Unsigned; 2] = [Unsigned::MIN, Unsigned::MAX];
            const SIGNED_BOUNDS: [Signed; 3] = [Signed::NEG_ONE, Signed::MIN, Signed::MAX];
            assert_eq!(UNSIGNED_BOUNDS[0].limbs, [0; $n]);
            assert_eq!(UNSIGNED_BOUNDS[1].limbs, [u32::MAX; $n]);
            assert_eq!(SIGNED_BOUNDS[0].limbs, [u32::MAX; $n]);
            let mut min = [0; $n];
            min[$n - 1] = 0x80000000;
            let mut max = [u32::MAX; $n];
            max[$n - 1] = 0x7fffffff;
            assert_eq!(SIGNED_BOUNDS[1].limbs, min);
            assert_eq!(SIGNED_BOUNDS[2].limbs, max);
        }};
    }
    check!(1);
    check!(4);
    check!(7);
}

fn uniform<const LANES: usize>(value: SubgroupValue<u32, LANES>) -> u32
where
    Width<LANES>: SubgroupWidth,
{
    let mut result = 0;
    unsafe {
        value.write_lane(&raw mut result, 0);
    }
    value.for_each(|_, lane| assert_eq!(lane, result));
    result
}

fn oracle(a: &[u32], b: &[u32], subtract: bool) -> (Vec<u32>, u32) {
    let mut bit = 0i64;
    let mut output = Vec::new();
    for (&a, &b) in a.iter().zip(b) {
        let value = if subtract {
            a as i64 - b as i64 - bit
        } else {
            a as i64 + b as i64 + bit
        };
        output.push(value as u32);
        bit = if subtract { i64::from(value < 0) } else { value >> 32 };
    }
    (output, bit as u32)
}

fn check<const LANES: usize>(a: &[u32], b: &[u32])
where
    Width<LANES>: SubgroupWidth,
{
    let mut destination = vec![0xdeadbeef; a.len() + 2];
    let lhs = UnsignedView::new(a.as_ptr(), a.len());
    let rhs = UnsignedView::new(Global::from(b), b.len());
    let output = UnsignedView::new(destination.as_mut_ptr().wrapping_add(1), a.len());
    for subtract in [false, true] {
        let flag = unsafe {
            if subtract {
                sub_into::<LANES>(&lhs, &rhs, &output)
            } else {
                add_into::<LANES>(&lhs, &rhs, &output)
            }
        };
        let (expected, bit) = oracle(a, b, subtract);
        assert_eq!(uniform(flag), bit, "lanes={LANES} limbs={} sub={subtract}", a.len());
        assert_eq!(&destination[1..=a.len()], expected, "lanes={LANES} sub={subtract}");
        assert_eq!(destination[0], 0xdeadbeef);
        assert_eq!(destination[a.len() + 1], 0xdeadbeef);
    }
    let order = a.iter().rev().cmp(b.iter().rev());
    unsafe { compare::<LANES>(&lhs, &rhs) }.for_each(|_, result| assert_eq!(result, order));
}

#[test]
fn propagation_and_random_values_cross_chunks_subgroups_and_large_tiles() {
    let mut seed = 0x13bca459u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for n in [1, 2, 3, 4, 5, 31, 32, 33, 127, 128, 129, 255, 256, 257, 2048, 2051] {
        let zeros = vec![0; n];
        let ones = vec![u32::MAX; n];
        let mut unit = vec![0; n];
        unit[0] = 1;
        for (a, b) in [(&ones, &unit), (&zeros, &unit), (&ones, &ones), (&zeros, &zeros)] {
            check::<32>(a, b);
            check::<64>(a, b);
        }
        for _ in 0..4 {
            let a: Vec<_> = (0..n).map(|_| random()).collect();
            let b: Vec<_> = (0..n).map(|_| random()).collect();
            check::<32>(&a, &b);
            check::<64>(&a, &b);
        }
    }
}

#[test]
fn four_limb_results_agree_with_native_u128() {
    use clumsy_compute::ops::{
        Add,
        BinaryOp,
        Div,
        Policy,
        Rounding,
        Sub,
    };
    fn words(value: u128) -> [u32; 4] {
        core::array::from_fn(|i| (value >> (32 * i)) as u32)
    }
    let divisor = (1u128 << 63) + u32::MAX as u128;
    // Force two quotient-estimate decrements and clamping to one full quotient limb.
    for a in [
        0,
        1,
        u32::MAX as u128,
        1 << 64,
        1 << 95,
        1 << 127,
        u128::MAX,
        ((1u128 << 32) - 2) * divisor - 1,
        (divisor << 32) - 1,
    ] {
        for b in [
            0,
            1,
            u32::MAX as u128,
            divisor,
            (1 << 64) - 1,
            (1 << 64) + 1,
            (1 << 95) + 1,
            (1 << 127) + 1,
            u128::MAX,
        ] {
            let a_words = UBigInteger { limbs: words(a) };
            let b_words = UBigInteger { limbs: words(b) };
            assert_eq!(u128::from(a_words + b_words), a.wrapping_add(b));
            assert_eq!(u128::from(a_words - b_words), a.wrapping_sub(b));
            assert_eq!(u128::from(Add.scalar(a_words, b_words)), a.wrapping_add(b));
            assert_eq!(u128::from(Sub.scalar(a_words, b_words)), a.wrapping_sub(b));
            assert_eq!(u128::from(a_words * b_words), a.wrapping_mul(b));
            assert_eq!(u128::from(a_words & b_words), a & b);
            assert_eq!(u128::from(a_words | b_words), a | b);
            assert_eq!(u128::from(a_words ^ b_words), a ^ b);
            assert_eq!(u128::from(!a_words), !a);
            #[allow(clippy::manual_checked_ops)]
            // Primitive quotient/remainder operations are the independent oracle.
            if b != 0 {
                let (quotient, remainder) = a_words.div_rem(b_words);
                assert_eq!((u128::from(quotient), u128::from(remainder)), (a / b, a % b));
                assert_eq!(u128::from(a_words / b_words), a / b);
                assert_eq!(u128::from(a_words % b_words), a % b);
                assert_eq!(u128::from(a_words.div_ceil(b_words)), a.div_ceil(b));
                assert_eq!(u128::from(a_words.div_floor(b_words)), a / b);
                for policy in [Policy::Full, Policy::Approx] {
                    assert_eq!(
                        u128::from(Div(policy, Rounding::Ceil).scalar(a_words, b_words)),
                        a.div_ceil(b)
                    );
                    assert_eq!(u128::from(Div(policy, Rounding::Floor).scalar(a_words, b_words)), a / b);
                }
            }
            let mut output = UBigInteger::<4>::ZERO;
            let lhs = UnsignedView::new(a_words.limbs.as_ptr(), 4);
            let rhs = UnsignedView::new(b_words.limbs.as_ptr(), 4);
            let out = UnsignedView::new(output.limbs.as_mut_ptr(), 4);
            let carry = uniform(unsafe { add_into::<32>(&lhs, &rhs, &out) });
            assert_eq!((u128::from(output), carry != 0), a.overflowing_add(b));
            let borrow = uniform(unsafe { sub_into::<64>(&lhs, &rhs, &out) });
            assert_eq!((u128::from(output), borrow != 0), a.overflowing_sub(b));
        }
    }
}

#[test]
fn signed_scalar_operations_agree_with_native_wrapping_integers() {
    use clumsy_compute::ops::{
        BinaryOp,
        Div,
        Policy,
        Rounding,
    };
    macro_rules! check {
        ($native:ty, $n:literal) => {{
            let words = |value: $native| BigInteger::<$n> {
                limbs: core::array::from_fn(|i| ((value as u128) >> (32 * i)) as u32),
            };
            let cases = [
                <$native>::MIN,
                <$native>::MIN + 1,
                <$native>::MIN / 2,
                -7,
                -1,
                0,
                1,
                7,
                <$native>::MAX / 2,
                <$native>::MAX,
            ];
            for a in cases {
                let lhs = words(a);
                assert_eq!((-lhs).limbs, words(a.wrapping_neg()).limbs);
                assert_eq!((!lhs).limbs, words(!a).limbs);
                for b in cases {
                    let rhs = words(b);
                    assert_eq!((lhs + rhs).limbs, words(a.wrapping_add(b)).limbs);
                    assert_eq!((lhs - rhs).limbs, words(a.wrapping_sub(b)).limbs);
                    assert_eq!((lhs * rhs).limbs, words(a.wrapping_mul(b)).limbs);
                    assert_eq!((lhs & rhs).limbs, words(a & b).limbs);
                    assert_eq!((lhs | rhs).limbs, words(a | b).limbs);
                    assert_eq!((lhs ^ rhs).limbs, words(a ^ b).limbs);
                    if b != 0 {
                        let (quotient, remainder) = lhs.div_rem(rhs);
                        assert_eq!(quotient.limbs, words(a.wrapping_div(b)).limbs);
                        assert_eq!(remainder.limbs, words(a.wrapping_rem(b)).limbs);
                        assert_eq!((lhs / rhs).limbs, quotient.limbs);
                        assert_eq!((lhs % rhs).limbs, remainder.limbs);
                        let ceil = if b == -1 { a.wrapping_neg() } else { a.div_ceil(b) };
                        let floor = if b == -1 { a.wrapping_neg() } else { a.div_floor(b) };
                        assert_eq!(lhs.div_ceil(rhs).limbs, words(ceil).limbs);
                        assert_eq!(lhs.div_floor(rhs).limbs, words(floor).limbs);
                        for policy in [Policy::Full, Policy::Approx] {
                            assert_eq!(Div(policy, Rounding::Ceil).scalar(lhs, rhs).limbs, words(ceil).limbs);
                            assert_eq!(Div(policy, Rounding::Floor).scalar(lhs, rhs).limbs, words(floor).limbs);
                        }
                    }
                }
            }
        }};
    }
    check!(i32, 1);
    check!(i64, 2);
    check!(i128, 4);
}

// Bit-at-a-time reference arithmetic is independent of limb products and
// normalized quotient estimation. The extra remainder word prevents truncation.
fn product_oracle(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut result = vec![0; a.len()];
    let mut shifted = a.to_vec();
    for bit in 0..b.len() * 32 {
        if (b[bit / 32] >> (bit % 32)) & 1 != 0 {
            result = oracle(&result, &shifted, false).0;
        }
        let mut carry = 0;
        for word in &mut shifted {
            let next = *word >> 31;
            *word = (*word << 1) | carry;
            carry = next;
        }
    }
    result
}

fn check_mul_word<const LANES: usize>(a: &[u32], width: usize, multiplier: u32)
where
    Width<LANES>: SubgroupWidth,
{
    let mut extended = a.to_vec();
    extended.resize(width + 1, 0);
    // Independent bitwise shift/add oracle, including the full high word.
    let expected = product_oracle(&extended, &[multiplier]);
    let saved = a.to_vec();
    let mut output = vec![0xdeadbeef; width + 2];
    let lhs = UnsignedView::new(Global::from(a.as_ptr()), a.len()).zero_extend(width);
    let out = UnsignedView::new(unsafe { output.as_mut_ptr().add(1) }, width);
    let high = unsafe { uniform(mul_word_into::<LANES>(&lhs, multiplier, &out)) };
    assert_eq!(
        &output[1..=width],
        &expected[..width],
        "width={width} lanes={LANES} m={multiplier}"
    );
    assert_eq!(high, expected[width], "high width={width} lanes={LANES} m={multiplier}");
    assert_eq!((output[0], output[width + 1]), (0xdeadbeef, 0xdeadbeef));
    assert_eq!(a, saved);
}

#[test]
fn cooperative_word_product_matches_bitwise_oracle_and_preserves_virtual_tail() {
    let mut seed = 0x39a6b7cdu32;
    for width in [1, 2, 3, 4, 5, 31, 32, 33, 127, 128, 129, 132, 255, 256, 257, 2048, 2051] {
        for pattern in 0..5 {
            let a: Vec<u32> = (0..width)
                .map(|i| match pattern {
                    0 => 0,
                    1 => u32::MAX,
                    2 => {
                        if i == 0 {
                            u32::MAX
                        } else {
                            0xaaaaaaaa
                        }
                    }
                    3 => {
                        if i == 126 {
                            u32::MAX
                        } else if i == 127 {
                            0xaaaaaaaa
                        } else {
                            0
                        }
                    }
                    _ => {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        seed
                    }
                })
                .collect();
            for multiplier in [0, 1, 2, 3, 10, 1_000_000_000, u32::MAX] {
                check_mul_word::<32>(&a, width, multiplier);
                check_mul_word::<64>(&a, width, multiplier);
            }
        }
        for multiplier in [3, u32::MAX] {
            check_mul_word::<32>(&[u32::MAX], width, multiplier);
            check_mul_word::<64>(&[u32::MAX], width, multiplier);
        }
    }
}

fn division_oracle(a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut quotient = vec![0; a.len()];
    let mut remainder = vec![0; a.len() + 1];
    let mut divisor = b.to_vec();
    divisor.push(0);
    for bit in (0..a.len() * 32).rev() {
        let mut carry = (a[bit / 32] >> (bit % 32)) & 1;
        for word in &mut remainder {
            let next = *word >> 31;
            *word = (*word << 1) | carry;
            carry = next;
        }
        if remainder.iter().rev().cmp(divisor.iter().rev()) != core::cmp::Ordering::Less {
            remainder = oracle(&remainder, &divisor, true).0;
            quotient[bit / 32] |= 1 << (bit % 32);
        }
    }
    remainder.pop();
    (quotient, remainder)
}

fn signed_division_oracle(a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let zero = vec![0; a.len()];
    let negative = a.last().unwrap() >> 31 != 0;
    let divisor_negative = b.last().unwrap() >> 31 != 0;
    let a = if negative { oracle(&zero, a, true).0 } else { a.to_vec() };
    let b = if divisor_negative {
        oracle(&zero, b, true).0
    } else {
        b.to_vec()
    };
    let (quotient, remainder) = division_oracle(&a, &b);
    (
        if negative != divisor_negative {
            oracle(&zero, &quotient, true).0
        } else {
            quotient
        },
        if negative {
            oracle(&zero, &remainder, true).0
        } else {
            remainder
        },
    )
}

#[test]
fn wide_products_and_division_agree_with_independent_bitwise_oracles() {
    fn check<const N: usize>() {
        let mut seed = 0x13bca459u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for (case, (left, right)) in [(N, 1), (N, 2), (N, N / 2), (N, N), (N / 2, N), (N - 1, N / 2)]
            .into_iter()
            .enumerate()
        {
            let a = UBigInteger::<N> {
                limbs: core::array::from_fn(|i| if i < left { random() } else { 0 }),
            };
            let mut b = UBigInteger::<N> {
                limbs: core::array::from_fn(|i| if i < right { random() } else { 0 }),
            };
            b.limbs[right - 1] = [0x80000000, 0x40000000, 1][case % 3];
            let product = product_oracle(&a.limbs, &b.limbs);
            assert_eq!((a * b).limbs.as_slice(), product, "N={N} case={case}");
            let (expected_q, expected_r) = division_oracle(&a.limbs, &b.limbs);
            let (quotient, remainder) = a.div_rem(b);
            assert_eq!(quotient.limbs.as_slice(), expected_q, "quotient N={N} case={case}");
            assert_eq!(remainder.limbs.as_slice(), expected_r, "remainder N={N} case={case}");
            assert_eq!((quotient * b + remainder).limbs, a.limbs);
            let a = BigInteger { limbs: a.limbs };
            let b = BigInteger { limbs: b.limbs };
            assert_eq!((a * b).limbs.as_slice(), product, "signed product N={N} case={case}");
            let (expected_q, expected_r) = signed_division_oracle(&a.limbs, &b.limbs);
            let (quotient, remainder) = a.div_rem(b);
            assert_eq!(
                quotient.limbs.as_slice(),
                expected_q,
                "signed quotient N={N} case={case}"
            );
            assert_eq!(
                remainder.limbs.as_slice(),
                expected_r,
                "signed remainder N={N} case={case}"
            );
            assert_eq!((quotient * b + remainder).limbs, a.limbs);
        }
        let min = BigInteger::<N>::MIN;
        assert_eq!((-min).limbs, min.limbs);
        let (quotient, remainder) = min.div_rem(BigInteger::NEG_ONE);
        assert_eq!(quotient.limbs, min.limbs);
        assert_eq!(remainder.limbs, [0; N]);
        let (quotient, remainder) = min.div_rem(min);
        assert_eq!(quotient.limbs, core::array::from_fn(|i| u32::from(i == 0)));
        assert_eq!(remainder.limbs, [0; N]);
    }
    check::<3>();
    check::<5>();
    check::<17>();
    check::<33>();
    check::<129>();
    let max = UBigInteger::<2051>::MAX;
    let unit = UBigInteger::ONE;
    assert_eq!((max * unit).limbs, max.limbs);
    let (quotient, remainder) = max.div_rem(unit);
    assert_eq!(quotient.limbs, max.limbs);
    assert_eq!(remainder.limbs, [0; 2051]);
}

#[test]
fn rounded_division_supports_4096_limbs() {
    type Unsigned = UBigInteger<4096>;
    assert_eq!(Unsigned::MAX.div_ceil(Unsigned::TWO), Unsigned::ONE << 131071u32);
    assert_eq!(Unsigned::MAX.div_floor(Unsigned::TWO), Unsigned::MAX >> 1u32);
    type Signed = BigInteger<4096>;
    let quotient = Signed::ONE << 100000u32;
    let value = quotient * Signed::TEN + Signed::ONE;
    assert_eq!(value.div_ceil(Signed::TEN), quotient + Signed::ONE);
    assert_eq!((-value).div_floor(Signed::TEN), -quotient - Signed::ONE);
    assert_eq!(value.div_floor(-Signed::TEN), -quotient - Signed::ONE);
    assert_eq!((-value).div_ceil(-Signed::TEN), quotient + Signed::ONE);
}

#[test]
fn division_by_zero_panics_with_or_without_device_assertions() {
    use clumsy_compute::ops::{
        BinaryOp,
        Div,
        Policy,
        Rounding,
    };
    let zero = UBigInteger::<3>::ZERO;
    for value in [zero, UBigInteger::ONE] {
        assert!(std::panic::catch_unwind(|| value.div_rem(zero)).is_err());
        assert!(std::panic::catch_unwind(|| value / zero).is_err());
        assert!(std::panic::catch_unwind(|| value % zero).is_err());
        assert!(std::panic::catch_unwind(|| value.div_ceil(zero)).is_err());
        assert!(std::panic::catch_unwind(|| value.div_floor(zero)).is_err());
        assert!(std::panic::catch_unwind(|| Div(Policy::Full, Rounding::Ceil).scalar(value, zero)).is_err());
        assert!(std::panic::catch_unwind(|| Div(Policy::Full, Rounding::Floor).scalar(value, zero)).is_err());
    }
    let zero = BigInteger::<3>::ZERO;
    for value in [zero, BigInteger::ONE, BigInteger::NEG_ONE] {
        assert!(std::panic::catch_unwind(|| value.div_rem(zero)).is_err());
        assert!(std::panic::catch_unwind(|| value / zero).is_err());
        assert!(std::panic::catch_unwind(|| value % zero).is_err());
        assert!(std::panic::catch_unwind(|| value.div_ceil(zero)).is_err());
        assert!(std::panic::catch_unwind(|| value.div_floor(zero)).is_err());
        assert!(std::panic::catch_unwind(|| Div(Policy::Full, Rounding::Ceil).scalar(value, zero)).is_err());
        assert!(std::panic::catch_unwind(|| Div(Policy::Full, Rounding::Floor).scalar(value, zero)).is_err());
    }
}

#[test]
fn logical_and_arithmetic_shifts_handle_word_boundaries_and_wide_counts() {
    fn check<const N: usize>() {
        let mut value = UBigInteger::<N> {
            limbs: core::array::from_fn(|i| 0x89abcdefu32.rotate_left(i as u32)),
        };
        let width = (N * 32) as u64;
        for sign in [0, 1 << 31] {
            value.limbs[N - 1] = (value.limbs[N - 1] & 0x7fffffff) | sign;
            let signed = BigInteger { limbs: value.limbs };
            for count in [
                0,
                1,
                7,
                31,
                32,
                33,
                width - 1,
                width,
                width + 1,
                u32::MAX as u64,
                1 << 32,
                u64::MAX,
            ] {
                let mut left = [0; N];
                let mut right = [0; N];
                if count < width {
                    let count = count as usize;
                    for bit in 0..N * 32 {
                        let set = (value.limbs[bit / 32] >> (bit % 32)) & 1;
                        if bit + count < N * 32 {
                            left[(bit + count) / 32] |= set << ((bit + count) % 32);
                        }
                        if bit >= count {
                            right[(bit - count) / 32] |= set << ((bit - count) % 32);
                        }
                    }
                }
                let mut signed_right = right;
                if sign != 0 {
                    for bit in (width - count.min(width)) as usize..N * 32 {
                        signed_right[bit / 32] |= 1 << (bit % 32);
                    }
                }
                assert_eq!((value << count).limbs, left, "left N={N} count={count}");
                assert_eq!((value >> count).limbs, right, "right N={N} count={count}");
                assert_eq!((signed << count).limbs, left, "signed left N={N} count={count}");
                assert_eq!(
                    (signed >> count).limbs,
                    signed_right,
                    "signed right N={N} count={count}"
                );
                if let Ok(count) = u32::try_from(count) {
                    assert_eq!((value << count).limbs, left);
                    assert_eq!((value >> count).limbs, right);
                    assert_eq!((signed << count).limbs, left);
                    assert_eq!((signed >> count).limbs, signed_right);
                }
            }
        }
    }
    check::<1>();
    check::<3>();
    check::<4>();
    check::<33>();
}

#[test]
fn unsigned_conversions_zero_extend_or_truncate_like_unsigned_casts() {
    assert_eq!(u128::from(UBigInteger { limbs: [u32::MAX] }), u32::MAX as u128);
    assert_eq!(
        u128::from(UBigInteger {
            limbs: [0x89abcdef, 0x01234567]
        }),
        0x01234567_89abcdef
    );
    assert_eq!(u128::from(UBigInteger { limbs: [0, 0, 1] }), 1u128 << 64);
    assert_eq!(u128::from(UBigInteger { limbs: [u32::MAX; 4] }), u128::MAX);
    let value = UBigInteger {
        limbs: [0x89abcdef, 0x01234567, 0xfedcba98, 0x76543210, 1, 0],
    };
    let truncated: u128 = value.into();
    assert_eq!(truncated, 0x76543210_fedcba98_01234567_89abcdef);
    #[allow(clippy::unnecessary_fallible_conversions)] // Verify the blanket TryFrom API as well as From.
    fn check_input<const N: usize, T: Copy>(input: T, native: u128)
    where
        UBigInteger<N>: From<T>,
    {
        let expected = [
            native as u32,
            (native >> 32) as u32,
            (native >> 64) as u32,
            (native >> 96) as u32,
            0,
            0,
        ];
        let value = UBigInteger::<N>::from(input);
        assert_eq!(value.limbs.as_slice(), &expected[..N]);
        let via_try = UBigInteger::<N>::try_from(input).unwrap();
        assert_eq!(via_try.limbs, value.limbs);
    }
    macro_rules! check {
        ($($target:ty),+ $(,)?) => {
            $(
                let narrowed: $target = value.into();
                assert_eq!(narrowed, truncated as $target);
                let via_try: Result<$target, _> = value.try_into();
                assert_eq!(via_try, Ok(narrowed));
                assert_eq!(<$target>::from(UBigInteger { limbs: [0x1234] }), 0x1234u128 as $target);
                for input in [0, 1, <$target>::MAX, truncated as $target] {
                    check_input::<1, _>(input, input as u128);
                    check_input::<2, _>(input, input as u128);
                    check_input::<3, _>(input, input as u128);
                    check_input::<4, _>(input, input as u128);
                    check_input::<6, _>(input, input as u128);
                }
            )+
        };
    }
    check!(u8, u16, u32, u64, u128, usize);
}

#[test]
fn signed_conversions_sign_extend_or_truncate_like_primitive_casts() {
    #[allow(clippy::unnecessary_fallible_conversions)] // Verify the blanket TryFrom API as well as From.
    fn check_input<const N: usize, T: Copy>(input: T, bits: u128, negative: bool)
    where
        BigInteger<N>: From<T>,
    {
        let expected = core::array::from_fn(|i| {
            if i < 4 {
                (bits >> (32 * i)) as u32
            } else if negative {
                u32::MAX
            } else {
                0
            }
        });
        let value = BigInteger::<N>::from(input);
        assert_eq!(value.limbs, expected);
        let via_try = BigInteger::<N>::try_from(input).unwrap();
        assert_eq!(via_try.limbs, expected);
    }
    macro_rules! check_inputs {
        ($signed:expr; $($native:ty),+ $(,)?) => {
            $(
                for input in [0, 1, <$native>::MIN, <$native>::MAX, -1i8 as $native,
                    0x87654321_fedcba98_01234567_89abcdefu128 as $native] {
                    let bits = input as u128;
                    let negative = $signed && bits >> 127 != 0;
                    check_input::<1, _>(input, bits, negative);
                    check_input::<2, _>(input, bits, negative);
                    check_input::<3, _>(input, bits, negative);
                    check_input::<4, _>(input, bits, negative);
                    check_input::<6, _>(input, bits, negative);
                }
            )+
        };
    }
    check_inputs!(true; i8, i16, i32, i64, i128, isize);
    check_inputs!(false; u8, u16, u32, u64, u128, usize);
    fn check_output<const N: usize>(value: BigInteger<N>, native: i128) {
        macro_rules! check {
            ($($target:ty),+ $(,)?) => {
                $(
                    let converted: $target = value.into();
                    assert_eq!(converted, native as $target);
                    let via_try: Result<$target, _> = value.try_into();
                    assert_eq!(via_try, Ok(converted));
                )+
            };
        }
        check!(i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);
    }
    check_output(BigInteger { limbs: [1] }, 1);
    check_output(BigInteger { limbs: [u32::MAX] }, -1);
    check_output(BigInteger { limbs: [1 << 31] }, i32::MIN as i128);
    check_output(
        BigInteger {
            limbs: [0x01234567, 0x89abcdef],
        },
        0x89abcdef_01234567u64 as i64 as i128,
    );
    check_output(BigInteger { limbs: [0, 0, 1 << 31] }, -(1i128 << 95));
    check_output(
        BigInteger {
            limbs: [0, 0, 0, 1 << 31],
        },
        i128::MIN,
    );
    check_output(BigInteger { limbs: [u32::MAX; 4] }, -1);
    check_output(
        BigInteger {
            limbs: [7, 0, 0, 0, 0, 1 << 31],
        },
        7,
    );
    check_output(
        BigInteger {
            limbs: [u32::MAX, u32::MAX, u32::MAX, u32::MAX, 0, 0],
        },
        -1,
    );
    check_output(BigInteger { limbs: [u32::MAX; 6] }, -1);
}

#[test]
fn decimal_display_matches_native_integers_and_formatting_flags() {
    fn check(value: impl core::fmt::Display, native: impl core::fmt::Display) {
        macro_rules! formats {
            ($($spec:literal),+ $(,)?) => {
                $(assert_eq!(format!($spec, value), format!($spec, native), "format {}", $spec);)+
            };
        }
        formats!(
            "{}", "{:+}", "{:1}", "{:64}", "{:_<64}", "{:é^64}", "{:0>64}", "{:064}", "{:+064}", "{:<064}", "{:#}",
            "{:.0}", "{:.8}"
        );
    }
    for value in [
        0u128,
        1,
        9,
        10,
        999_999_999,
        1_000_000_000,
        1_000_000_001,
        999_999_999_999_999_999,
        1_000_000_000_000_000_000,
        1_000_000_000_000_000_001,
        u32::MAX as u128,
        u64::MAX as u128,
        u128::MAX,
    ] {
        check(UBigInteger::<1>::from(value), value as u32);
        check(UBigInteger::<2>::from(value), value as u64);
        check(UBigInteger::<4>::from(value), value);
        check(UBigInteger::<6>::from(value), value);
    }
    for value in [
        i128::MIN,
        i64::MIN as i128,
        i32::MIN as i128,
        -1_000_000_000_000_000_001,
        -1_000_000_001,
        -1_000_000_000,
        -999_999_999,
        -1,
        0,
        1,
        1_000_000_001,
        i128::MAX,
    ] {
        check(BigInteger::<1>::from(value), value as i32);
        check(BigInteger::<2>::from(value), value as i64);
        check(BigInteger::<4>::from(value), value);
        check(BigInteger::<6>::from(value), value);
    }
    assert_eq!(
        format!("{:?}", UBigInteger::<2>::from(1u8)),
        "UBigInteger { limbs: [1, 0] }"
    );
    assert_eq!(
        format!("{:?}", BigInteger::<1>::from(-1i8)),
        "BigInteger { limbs: [4294967295] }"
    );
}

#[test]
fn decimal_display_preserves_wide_values_and_signed_extremes() {
    // Independent base-ten doubling/addition, without bigint division or native casts.
    fn decimal(limbs: &[u32]) -> String {
        let mut digits = vec![0u8];
        for &limb in limbs.iter().rev() {
            for bit in (0..32).rev() {
                let mut carry = ((limb >> bit) & 1) as u8;
                for digit in &mut digits {
                    let value = *digit * 2 + carry;
                    *digit = value % 10;
                    carry = value / 10;
                }
                if carry != 0 {
                    digits.push(carry);
                }
            }
        }
        digits.iter().rev().map(|&digit| (b'0' + digit) as char).collect()
    }
    fn check<const N: usize>() {
        let min = core::array::from_fn(|i| if i == N - 1 { 1 << 31 } else { 0 });
        let max = core::array::from_fn(|i| if i == N - 1 { 0x7fffffff } else { u32::MAX });
        let pattern = core::array::from_fn(|i| 0x89abcdefu32.rotate_left(i as u32));
        for limbs in [[0; N], [u32::MAX; N], min, max, pattern] {
            assert_eq!(format!("{}", UBigInteger { limbs }), decimal(&limbs), "unsigned N={N}");
            let negative = limbs[N - 1] >> 31 != 0;
            let magnitude = if negative {
                oracle(&[0; N], &limbs, true).0
            } else {
                limbs.to_vec()
            };
            let mut expected = decimal(&magnitude);
            if negative {
                expected.insert(0, '-');
            }
            assert_eq!(format!("{}", BigInteger { limbs }), expected, "signed N={N}");
            assert_eq!(expected.parse(), Ok(BigInteger { limbs }), "signed N={N}");
        }
    }
    check::<1>();
    check::<3>();
    check::<5>();
    check::<17>();
    check::<129>();
}

#[test]
fn compute_ops_forward_bigint_arithmetic_and_typed_shifts() {
    use clumsy_compute::ops::{
        Add,
        Binary,
        BinaryOp,
        BitAnd,
        BitOr,
        BitXor,
        Div,
        Mul,
        Neg,
        Not,
        Shl,
        Shr,
        Sub,
        UnaryOp,
    };
    macro_rules! check {
        ($big:ident; $($rhs:ty),+ $(,)?) => {{
            let a = $big { limbs: [0x89abcdef, 0x01234567, 0xfedcba98] };
            let b = $big { limbs: [7, 1, 0] };
            assert_eq!(Add.scalar(a, b).limbs, (a + b).limbs);
            assert_eq!(Sub.scalar(a, b).limbs, (a - b).limbs);
            assert_eq!(Mul.scalar(a, b).limbs, (a * b).limbs);
            assert_eq!(Div::default().scalar(a, b).limbs, (a / b).limbs);
            assert_eq!(BitAnd.scalar(a, b).limbs, (a & b).limbs);
            assert_eq!(BitOr.scalar(a, b).limbs, (a | b).limbs);
            assert_eq!(BitXor.scalar(a, b).limbs, (a ^ b).limbs);
            assert_eq!(Not.scalar(a).limbs, (!a).limbs);
            $(
                assert_eq!(<Shl as BinaryOp<$big<3>, $rhs>>::OP, Some(Binary::Shl));
                assert_eq!(<Shr as BinaryOp<$big<3>, $rhs>>::OP, Some(Binary::Shr));
                for count in [0u64, 31, 32, 95, 96, u32::MAX as u64, 1 << 32, u64::MAX] {
                    if count <= <$rhs>::MAX as u64 {
                        let count = count as $rhs;
                        let left: $big<3> = Shl.scalar(a, count);
                        let right: $big<3> = Shr.scalar(a, count);
                        assert_eq!(left.limbs, (a << count).limbs);
                        assert_eq!(right.limbs, (a >> count).limbs);
                    }
                }
            )+
        }};
    }
    check!(UBigInteger; u32, u64);
    check!(BigInteger; u32, u64);
    let value = BigInteger::<3>::from(-7i8);
    assert_eq!(Neg.scalar(value).limbs, (-value).limbs);
}

#[test]
fn scalar_operators_wrap_across_arbitrary_fixed_widths() {
    fn check<const N: usize>() {
        let zero = UBigInteger::<N>::ZERO;
        let max = UBigInteger::MAX;
        let unit = UBigInteger::ONE;
        let mut seed = 0x13bca459u32;
        let mut random = || UBigInteger {
            limbs: core::array::from_fn(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed
            }),
        };
        for (a, b) in [
            (zero, unit),
            (max, unit),
            (max, max),
            (zero, zero),
            (random(), random()),
        ] {
            assert_eq!((a + b).limbs.as_slice(), oracle(&a.limbs, &b.limbs, false).0);
            assert_eq!((a - b).limbs.as_slice(), oracle(&a.limbs, &b.limbs, true).0);
        }
    }
    check::<1>();
    check::<33>();
    check::<129>();
    check::<2051>();
}

#[test]
fn virtual_extension_and_truncation_preserve_unsigned_values_without_padding() {
    let short = [u32::MAX, 5, 0xabcdef01];
    let lhs = UnsignedView::new(short.as_ptr(), 3).truncate(1).zero_extend(129);
    let rhs_storage = [1u32];
    let rhs = UnsignedView::new(rhs_storage.as_ptr(), 1).zero_extend(129);
    let mut output = [0xdeadbeef; 129];
    let out = UnsignedView::new(output.as_mut_ptr(), output.len());
    assert_eq!(lhs.limbs(), 129);
    assert_eq!(uniform(unsafe { add_into::<64>(&lhs, &rhs, &out) }), 0);
    assert_eq!(output[0], 0);
    assert_eq!(output[1], 1);
    assert!(output[2..].iter().all(|&v| v == 0));
    let original = UnsignedView::new(short.as_ptr(), 3).zero_extend(129).truncate(2);
    let expected = [u32::MAX, 5];
    unsafe { compare::<32>(&original, &UnsignedView::new(expected.as_ptr(), 2)) }
        .for_each(|_, order| assert_eq!(order, core::cmp::Ordering::Equal));
}

#[cfg(feature = "alloc")]
#[test]
fn stack_handles_and_native_storage_share_the_arithmetic() {
    use clumsy_compute::memory::Memory;
    let mut lhs_storage = Buffer::<u32, 1>::new();
    let lhs = lhs_storage.memory();
    unsafe {
        lhs.store(u32::MAX);
    }
    let lhs = UnsignedView::new(lhs, 1).zero_extend(257);
    let rhs_storage = [1u32];
    let rhs = UnsignedView::new(rhs_storage.as_ptr(), 1).zero_extend(257);
    let mut storage_storage = Buffer::<u32, 257>::new();
    let storage = storage_storage.memory();
    let output = UnsignedView::new(storage, 257);
    assert_eq!(uniform(unsafe { add_into::<32>(&lhs, &rhs, &output) }), 0);
    for i in 0..257 {
        assert_eq!(unsafe { storage.get(i) }, u32::from(i == 1));
    }
}

#[cfg(debug_assertions)]
#[test]
fn invalid_view_widths_have_device_assert_diagnostics() {
    let pointer = core::ptr::null::<u32>();
    assert!(std::panic::catch_unwind(|| UnsignedView::new(pointer, 0)).is_err());
    assert!(std::panic::catch_unwind(|| UnsignedView::new(pointer, 1).truncate(2)).is_err());
    assert!(std::panic::catch_unwind(|| UnsignedView::new(pointer, 2).zero_extend(1)).is_err());
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "device assertion failed in big_integer::add_sub")]
fn mismatched_widths_are_rejected_before_access() {
    let pointer = core::ptr::null::<u32>();
    let output = core::ptr::null_mut::<u32>();
    unsafe {
        let _ = add_into::<32>(
            &UnsignedView::new(pointer, 1),
            &UnsignedView::new(pointer, 2),
            &UnsignedView::new(output, 1),
        );
    }
}
