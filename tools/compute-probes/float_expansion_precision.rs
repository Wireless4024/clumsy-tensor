//! Emit exact input/output bit patterns for tests/check_float_expansion.py.
//! Seeded moderate-scale inputs are a precision probe, not a rounding proof.
use clumsy_compute::{
    Cast,
    CastImpl,
    ExpansionBase,
    FloatExpansion,
    FusedMulAdd,
};

fn parts<T: ExpansionBase, const N: usize>(values: &[T]) -> FloatExpansion<T, N> {
    let mut value = FloatExpansion::<T, N>::from(T::ZERO);
    for &component in values {
        value = value + FloatExpansion::from(component);
    }
    value
}
fn random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}
fn sample<T: ExpansionBase, const N: usize>(state: &mut u64, precision: i32) -> FloatExpansion<T, N>
where
    f64: CastImpl<T>,
{
    let exponent = (random(state) % 21) as i32 - 10;
    let sign = if random(state) & 1 == 0 { 1.0 } else { -1.0 };
    FloatExpansion {
        limbs: core::array::from_fn(|i| {
            let mantissa = f64::from_bits((1022u64 << 52) | (random(state) & ((1u64 << 52) - 1)));
            (sign * mantissa * 2.0f64.powi(exponent - precision * i as i32)).conv()
        }),
    }
    .normalized()
}
fn bits<T: ExpansionBase>(values: &[T]) -> String
where
    T::Bits: std::fmt::LowerHex,
{
    values
        .iter()
        .map(|x| format!("{:0width$x}", x.to_bits(), width = size_of::<T>() * 2))
        .collect::<Vec<_>>()
        .join(",")
}
fn exercise<T: ExpansionBase, const N: usize>(
    label: &str,
    a: FloatExpansion<T, N>,
    b: FloatExpansion<T, N>,
    c: FloatExpansion<T, N>,
) where
    T::Bits: std::fmt::LowerHex,
{
    for (op, result) in [
        ("add", a + b),
        ("sub", a - b),
        ("mul", a * b),
        ("div", a / b),
        ("fma", a.mul_add_full(b, c)),
    ] {
        println!(
            "{:?}\t{N}\t{label}\t{op}\t{}\t{}\t{}\t{}",
            T::DTYPE,
            bits(&a.limbs),
            bits(&b.limbs),
            bits(&c.limbs),
            bits(&result.limbs)
        );
    }
}
fn run<T: ExpansionBase, const N: usize>(precision: i32)
where
    f64: CastImpl<T>,
    T::Bits: std::fmt::LowerHex,
{
    let mut state = 0x15a7_9841_2520_fab3 ^ N as u64;
    let mut addend_state = !state;
    for case in 0..96 {
        exercise(
            &format!("random-{case}"),
            sample::<T, N>(&mut state, precision),
            sample::<T, N>(&mut state, precision),
            sample::<T, N>(&mut addend_state, precision),
        );
    }
    let minus_one = FloatExpansion::<T, N>::from(T::NEG_ONE);
    exercise::<T, N>("one-third", parts(&[T::ONE]), parts(&[3.0f64.conv()]), minus_one);
    exercise::<T, N>(
        "tiny-increment",
        parts(&[T::ONE, 2.0f64.powi(-2 * precision + 6).conv()]),
        parts(&[T::ONE]),
        minus_one,
    );
    let a = sample::<T, N>(&mut state, precision);
    exercise("equal", a, a, minus_one);
    exercise(
        "opposite",
        a,
        FloatExpansion {
            limbs: a.limbs.map(|x| -x),
        },
        parts(&[T::ONE]),
    );
    let mut b = a;
    b.limbs[N - 1] = b.limbs[N - 1] * 0.5f64.conv::<T>();
    exercise("low-limb-cancellation", a, b.normalized(), minus_one);
}
fn main() {
    macro_rules! run { ($base:ty; $($n:literal),+) => { $(run::<$base, $n>(<$base>::MANTISSA_DIGITS as i32);)+ }; }
    // F32's exponent range cannot sustain a 24*N-bit floor at the larger counts.
    run!(f32; 1, 2, 3, 4, 5);
    run!(f64; 1, 2, 3, 4, 5, 8, 16, 17);
}
