#![cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DType,
    DecimalError,
    DecimalScratch,
    FusedMulAdd,
    MathContext,
    RegisteredDecimal,
    RoundingMode,
    memory::{
        Access,
        Global,
        Memory,
        MemoryCapabilities,
        MemoryInfo,
        MemoryValue,
        OrdinaryAccess,
        ReadWrite,
        Writable,
    },
    ops::{
        Add,
        Affine,
        BinaryOp,
        Fma,
        Mul,
        Policy,
        Sub,
        TernaryBackward,
        TernaryOp,
        UnaryOp,
    },
};
use core::{
    alloc::Layout,
    mem::MaybeUninit,
};
use stack_memory::Buffer;
#[expect(
    dead_code,
    reason = "scratch arithmetic uses the shared cases without their comparison field"
)]
#[path = "support/big_decimal_fixtures.rs"]
mod fixtures;

struct Opaque<T, A: Access = ReadWrite>(Global<T, A>);
impl<T, A: Access> Copy for Opaque<T, A> {}
impl<T, A: Access> Clone for Opaque<T, A> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, A: Access> MemoryInfo for Opaque<T, A> {
    fn capabilities(&self) -> MemoryCapabilities {
        MemoryCapabilities::NONE
    }
    fn is_aligned_by(&self, bytes: usize) -> bool {
        self.0.is_aligned_by(bytes)
    }
    fn dtype(&self) -> Option<DType> {
        self.0.dtype()
    }
    fn element_layout(&self) -> Layout {
        self.0.element_layout()
    }
}
impl<T, A: Access> Memory<T> for Opaque<T, A> {
    const CAPABILITIES: MemoryCapabilities = MemoryCapabilities::NONE;
    type Access = A;
    type Rebind<U> = Opaque<U, A>;
    type ReadOnly = Opaque<T, A::ReadOnly>;
    type ReadWrite = Opaque<T, ReadWrite>;
    fn read_only(self) -> Self::ReadOnly {
        Opaque(self.0.read_only())
    }
    unsafe fn read_write(self) -> Self::ReadWrite
    where
        A: OrdinaryAccess,
    {
        Opaque(unsafe { self.0.read_write() })
    }
    fn as_ptr(&self) -> *const T {
        panic!("decimal arithmetic escaped Memory IO")
    }
    fn offset_elements(self, n: usize) -> Self {
        Self(self.0.offset_elements(n))
    }
    unsafe fn offset_bytes(self, n: usize) -> Self {
        Self(unsafe { self.0.offset_bytes(n) })
    }
    fn cast<U>(self) -> Self::Rebind<U> {
        Opaque(self.0.cast())
    }
    unsafe fn load_aligned<V: MemoryValue>(&self) -> V {
        assert!(size_of::<V>() <= 4, "whole-value load");
        unsafe { self.0.load_aligned() }
    }
    unsafe fn store_aligned<V: MemoryValue>(&self, v: V)
    where
        A: Writable,
    {
        assert!(size_of::<V>() <= 4, "whole-value store");
        unsafe {
            self.0.store_aligned(v);
        }
    }
}
fn guarded<T>(owner: &mut Buffer<T, 3>) -> Opaque<T> {
    let memory = owner.memory();
    let bytes = memory.cast::<u8>();
    for i in 0..size_of::<T>() {
        unsafe {
            bytes.set(i, 0xa5u8);
            bytes.set(2 * size_of::<T>() + i, 0x5au8);
        }
    }
    Opaque(memory.offset_elements(1))
}
fn guards<T>(owner: &mut Buffer<T, 3>) {
    let bytes = owner.memory().cast::<u8>();
    for at in 0..size_of::<T>() {
        unsafe {
            assert_eq!(bytes.get(at), 0xa5);
            assert_eq!(bytes.get(2 * size_of::<T>() + at), 0x5a);
        }
    }
}
fn write<const N: usize>(memory: &Opaque<BigDecimal<N>>, value: BigDecimal<N>) {
    let words = memory.cast::<u32>();
    for (at, word) in value
        .coefficient()
        .limbs
        .into_iter()
        .chain([value.scale() as u32])
        .enumerate()
    {
        unsafe {
            words.set(at, word);
        }
    }
}
fn parts<const N: usize>(memory: &Opaque<BigDecimal<N>>, value: BigDecimal<N>) {
    let words = memory.cast::<u32>();
    for (at, word) in value
        .coefficient()
        .limbs
        .into_iter()
        .chain([value.scale() as u32])
        .enumerate()
    {
        assert_eq!(unsafe { words.get(at) }, word, "word {at}");
    }
}
fn default_entries<const N: usize>()
where
    BigDecimal<N>: RegisteredDecimal,
{
    let mut a_owner = Buffer::<_, 3>::new();
    let a = guarded(&mut a_owner);
    let mut b_owner = Buffer::<_, 3>::new();
    let b = guarded(&mut b_owner);
    let mut out_owner = Buffer::<_, 3>::new();
    let out = guarded(&mut out_owner);
    let mut scratch_owner = Buffer::<DecimalScratch<N>, 3>::new();
    let scratch = guarded(&mut scratch_owner);
    let cases = fixtures::cases::<N>();
    for case in cases.iter().chain(cases.iter().rev()) {
        write(&a, case.a);
        write(&b, case.b);
        for op in 0..3 {
            unsafe {
                match op {
                    0 => Add.scalar_into(a.read_only(), b.read_only(), out, scratch),
                    1 => Sub.scalar_into(a.read_only(), b.read_only(), out, scratch),
                    _ => Mul.scalar_into(a.read_only(), b.read_only(), out, scratch),
                }
                parts(&out, case.expected[op]);
                let value = match op {
                    0 => Add.scalar_with_scratch(case.a, case.b, scratch),
                    1 => Sub.scalar_with_scratch(case.a, case.b, scratch),
                    _ => Mul.scalar_with_scratch(case.a, case.b, scratch),
                };
                fixtures::assert_parts(value, case.expected[op]);
            }
        }
        unsafe {
            Mul.scalar_into(a.read_only(), a.read_only(), out, scratch);
        }
        parts(&out, case.expected[6]);
        parts(&a, case.a);
        parts(&b, case.b);
    }
    // Reuse the dirty banks with an aliased read: (1+u)*(1-u)-1 = -u².
    let p = BigDecimal::<N>::max_precision() as i32;
    let ten_p = (0..p).fold(BigInteger::<N>::ONE, |n, _| n * BigInteger::TEN);
    let x = BigDecimal::from_parts(ten_p + BigInteger::ONE, p);
    let y = BigDecimal::from_parts(ten_p - BigInteger::ONE, p);
    let z = BigDecimal::NEG_ONE;
    let expected = BigDecimal::from_parts(-BigInteger::ONE, 2 * p);
    write(&a, x);
    write(&b, y);
    let op = Fma(Policy::Approx);
    unsafe {
        op.scalar_into(a.read_only(), b.read_only(), &raw const z, out, scratch);
        parts(&out, expected);
        Affine { mul: y, add: z }.scalar_into(a.read_only(), out, scratch);
        parts(&out, expected);
        op.scalar_into(a.read_only(), b.read_only(), b.read_only(), out, scratch);
        parts(&out, BigDecimal::TWO); // 2 - u - u² rounds to two.
    }
    guards(&mut a_owner);
    guards(&mut b_owner);
    guards(&mut out_owner);
    guards(&mut scratch_owner);
}
#[test]
fn decimal_markers_use_only_limb_io_and_reuse_uninitialized_then_dirty_workspace() {
    default_entries::<3>();
    default_entries::<15>();
}

#[test]
fn decimal_fma_aligns_before_checking_scale_and_rounding_ties() {
    fn check<const N: usize>()
    where
        BigDecimal<N>: RegisteredDecimal,
        Fma: TernaryBackward<
                BigDecimal<N>,
                Output = BigDecimal<N>,
                InputGrad = BigDecimal<N>,
                OutputGrad = BigDecimal<N>,
            >,
    {
        let p = BigDecimal::<N>::max_precision() as i32;
        let ten_p = (0..p).fold(BigInteger::<N>::ONE, |n, _| n * BigInteger::TEN);
        let one = BigDecimal::<N>::ONE;
        let zero = BigDecimal::<N>::ZERO;
        let tiny = BigDecimal::from_parts(BigInteger::ONE, i32::MAX);
        let tie = BigDecimal::from_parts(ten_p + BigInteger::from(5), p);
        let next = BigDecimal::from_parts(ten_p + BigInteger::TEN, p);
        let below = BigDecimal::from_parts(ten_p - BigInteger::ONE, p);
        // A remote nonzero tail breaks an exact half-even tie in either
        // operand, even when the product scale exceeds the stored range.
        assert_eq!(tie.mul_add_full(one, zero), one);
        assert_eq!(tie.mul_add_full(one, tiny), next);
        assert_eq!(tie.mul_add_full(one, -tiny), one);
        assert_eq!(tiny.mul_add_approx(tiny, tie), next);
        assert_eq!((-tiny).mul_add_full(tiny, tie), one);
        assert_eq!(zero.mul_add_full(tiny, tie), one);
        // The low term has twice the stored digit count. Despite the large
        // scale gap it contributes one full ulp just below the decade.
        let unit = BigDecimal::from_parts(ten_p, p);
        assert_eq!(unit.mul_add_full(BigDecimal::from_parts(-ten_p, 2 * p), one), below);
        // At the scale floor the product alone would require p+1 digits.
        // The exact cancellation leaves a single unit at that scale.
        let high = BigDecimal::from_parts(ten_p / BigInteger::TEN, i32::MIN);
        let decade = BigDecimal::from_parts(BigInteger::ONE, -1);
        let offset = BigDecimal::from_parts(BigInteger::ONE - ten_p, i32::MIN);
        let result = high.mul_add_full(decade, offset);
        assert_eq!(result, BigDecimal::from_parts(BigInteger::ONE, i32::MIN));
        assert_eq!(Fma::default().backward(one, below, zero, below, one), (below, one, one));
    }
    check::<3>();
    check::<15>();
}

fn cooperative_references<const N: usize, const LANES: usize>()
where
    clumsy_compute::subgroup::Width<LANES>: clumsy_compute::subgroup::SubgroupWidth,
{
    let mut a_owner = Buffer::<_, 3>::new();
    let a = guarded(&mut a_owner);
    let mut b_owner = Buffer::<_, 3>::new();
    let b = guarded(&mut b_owner);
    let mut out_owner = Buffer::<_, 3>::new();
    let out = guarded(&mut out_owner);
    let mut scratch_owner = Buffer::<DecimalScratch<N, 4>, 3>::new();
    let scratch = guarded(&mut scratch_owner);
    let context = BigDecimal::<N>::default_context();
    for case in fixtures::cases::<N>() {
        write(&a, case.a);
        write(&b, case.b);
        for op in 0..3 {
            unsafe {
                match op {
                    0 => BigDecimal::add_with_context_cooperative_into::<LANES, 4, _>(a, b, out, scratch, &context),
                    1 => BigDecimal::sub_with_context_cooperative_into::<LANES, 4, _>(a, b, out, scratch, &context),
                    _ => BigDecimal::mul_with_context_cooperative_into::<LANES, 4, _>(a, b, out, scratch, &context),
                }
            }
            .unwrap();
            parts(&out, case.expected[op]);
        }
        parts(&a, case.a);
        parts(&b, case.b);
    }
    guards(&mut a_owner);
    guards(&mut b_owner);
    guards(&mut out_owner);
    guards(&mut scratch_owner);
}
#[test]
fn cooperative_family_matches_independent_fixtures_through_opaque_memory() {
    cooperative_references::<3, 32>();
    cooperative_references::<15, 32>();
    cooperative_references::<3, 64>();
    cooperative_references::<15, 64>();
}

fn discard_chunk_boundaries<const N: usize>() {
    let modes = [
        RoundingMode::HalfEven,
        RoundingMode::HalfUp,
        RoundingMode::HalfDown,
        RoundingMode::TowardZero,
        RoundingMode::AwayFromZero,
        RoundingMode::TowardPositive,
        RoundingMode::TowardNegative,
        RoundingMode::Unnecessary,
    ];
    let mut scratch = MaybeUninit::<DecimalScratch<N, 4>>::uninit();
    let sentinel = BigDecimal::<N>::from_parts(BigInteger::from(314), 9);
    let one = BigDecimal::<N>::ONE;
    for places in [1u32, 8, 9, 10, 17, 18, 19, 26, 27, 28] {
        let unit = 10i128.pow(places);
        for quotient in [12i128, 13, 99] {
            for tail in [0, 1, unit / 2 - 1, unit / 2, unit / 2 + 1, unit - 1] {
                for sign in [-1i128, 1] {
                    if N == 3 && quotient * unit + tail >= 1i128 << 95 {
                        continue;
                    }
                    let input =
                        BigDecimal::<N>::from_parts(BigInteger::from(sign * (quotient * unit + tail)), places as i32);
                    for rounding in modes {
                        let increment = tail != 0
                            && match rounding {
                                RoundingMode::HalfEven => 2 * tail > unit || (2 * tail == unit && quotient % 2 != 0),
                                RoundingMode::HalfUp => 2 * tail >= unit,
                                RoundingMode::HalfDown => 2 * tail > unit,
                                RoundingMode::TowardZero | RoundingMode::Unnecessary => false,
                                RoundingMode::AwayFromZero => true,
                                RoundingMode::TowardPositive => sign > 0,
                                RoundingMode::TowardNegative => sign < 0,
                            };
                        let expected = if rounding == RoundingMode::Unnecessary && tail != 0 {
                            Err(DecimalError::Inexact)
                        } else {
                            Ok(BigDecimal::<N>::from_parts(
                                BigInteger::from(sign * (quotient + increment as i128)),
                                0,
                            ))
                        };
                        let context = MathContext::new(2, rounding).unwrap();
                        for path in 0..4 {
                            let mut output = sentinel;
                            let result = unsafe {
                                match path {
                                    0 => BigDecimal::rescale_into::<4, _>(
                                        &raw const input,
                                        0,
                                        rounding,
                                        &raw mut output,
                                        scratch.as_mut_ptr(),
                                    ),
                                    1 => BigDecimal::rescale_cooperative_into::<32, 4, _>(
                                        &raw const input,
                                        0,
                                        rounding,
                                        &raw mut output,
                                        scratch.as_mut_ptr(),
                                    ),
                                    2 => BigDecimal::mul_with_context_into::<4, _>(
                                        &raw const input,
                                        &raw const one,
                                        &raw mut output,
                                        scratch.as_mut_ptr(),
                                        &context,
                                    ),
                                    _ => BigDecimal::mul_with_context_cooperative_into::<32, 4, _>(
                                        &raw const input,
                                        &raw const one,
                                        &raw mut output,
                                        scratch.as_mut_ptr(),
                                        &context,
                                    ),
                                }
                            };
                            assert_eq!(
                                result,
                                expected.map(|_| ()),
                                "places={places} tail={tail} sign={sign} path={path}"
                            );
                            let mut want = expected.unwrap_or(sentinel);
                            if path >= 2 && expected.is_ok() && quotient + increment as i128 == 100 {
                                want = BigDecimal::from_parts(BigInteger::from(sign), -2);
                            }
                            assert_eq!(output.coefficient(), want.coefficient());
                            assert_eq!(output.scale(), want.scale());
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn decimal_discard_chunk_boundaries_preserve_guard_sticky_and_sign() {
    discard_chunk_boundaries::<3>();
    discard_chunk_boundaries::<15>();
}

fn cooperative_edges<const N: usize, S: clumsy_compute::DecimalScale, const LANES: usize>(scales: &[S])
where
    clumsy_compute::subgroup::Width<LANES>: clumsy_compute::subgroup::SubgroupWidth,
{
    let mut scratch = MaybeUninit::<DecimalScratch<N, 124>>::uninit();
    let sentinel = BigDecimal::<N, S>::from_parts(BigInteger::from(314), scales[0]);
    let modes = [
        RoundingMode::HalfEven,
        RoundingMode::HalfUp,
        RoundingMode::HalfDown,
        RoundingMode::TowardZero,
        RoundingMode::AwayFromZero,
        RoundingMode::TowardPositive,
        RoundingMode::TowardNegative,
        RoundingMode::Unnecessary,
    ];
    let mut seed = 0x6c34ab19u32;
    let mut integers = vec![
        BigInteger::ZERO,
        BigInteger::ONE,
        -BigInteger::ONE,
        BigInteger::MAX,
        BigInteger::MIN,
        BigInteger::from(125),
        BigInteger::from(-135),
        BigInteger::from(999995),
    ];
    for _ in 0..4 {
        let mut value = BigInteger::<N>::ZERO;
        for word in &mut value.limbs {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *word = seed;
        }
        integers.push(value);
    }
    for (index, &coefficient) in integers.iter().enumerate() {
        let a = BigDecimal::<N, S>::from_parts(coefficient, scales[index % scales.len()]);
        let b = BigDecimal::<N, S>::from_parts(
            integers[(index + 5) % integers.len()],
            scales[(index + 2) % scales.len()],
        );
        for rounding in modes {
            let context = MathContext::new(BigDecimal::<N, S>::max_precision().min(7), rounding).unwrap();
            for exact in [false, true] {
                for op in 0..3 {
                    let expected = match (op, exact) {
                        (0, true) => a.exact_add(b),
                        (1, true) => a.exact_sub(b),
                        (2, true) => a.exact_mul(b),
                        (0, false) => a.add_with_context(b, &context),
                        (1, false) => a.sub_with_context(b, &context),
                        _ => a.mul_with_context(b, &context),
                    };
                    let mut output = sentinel;
                    let result = unsafe {
                        match (op, exact) {
                            (0, true) => BigDecimal::exact_add_cooperative_into::<LANES, 124, _>(
                                &raw const a,
                                &raw const b,
                                &raw mut output,
                                scratch.as_mut_ptr(),
                            ),
                            (1, true) => BigDecimal::exact_sub_cooperative_into::<LANES, 124, _>(
                                &raw const a,
                                &raw const b,
                                &raw mut output,
                                scratch.as_mut_ptr(),
                            ),
                            (2, true) => BigDecimal::exact_mul_cooperative_into::<LANES, 124, _>(
                                &raw const a,
                                &raw const b,
                                &raw mut output,
                                scratch.as_mut_ptr(),
                            ),
                            (0, false) => BigDecimal::add_with_context_cooperative_into::<LANES, 124, _>(
                                &raw const a,
                                &raw const b,
                                &raw mut output,
                                scratch.as_mut_ptr(),
                                &context,
                            ),
                            (1, false) => BigDecimal::sub_with_context_cooperative_into::<LANES, 124, _>(
                                &raw const a,
                                &raw const b,
                                &raw mut output,
                                scratch.as_mut_ptr(),
                                &context,
                            ),
                            _ => BigDecimal::mul_with_context_cooperative_into::<LANES, 124, _>(
                                &raw const a,
                                &raw const b,
                                &raw mut output,
                                scratch.as_mut_ptr(),
                                &context,
                            ),
                        }
                    };
                    assert_eq!(
                        result,
                        expected.map(|_| ()),
                        "N={N} lanes={LANES} op={op} exact={exact}"
                    );
                    let expected = expected.unwrap_or(sentinel);
                    assert_eq!(output.coefficient(), expected.coefficient());
                    assert_eq!(output.scale(), expected.scale());
                }
            }
            for &scale in scales {
                let expected = a.rescale(scale, rounding);
                let mut output = sentinel;
                let result = unsafe {
                    BigDecimal::rescale_cooperative_into::<LANES, 124, _>(
                        &raw const a,
                        scale,
                        rounding,
                        &raw mut output,
                        scratch.as_mut_ptr(),
                    )
                };
                assert_eq!(result, expected.map(|_| ()));
                let want = expected.unwrap_or(sentinel);
                assert_eq!(output.coefficient(), want.coefficient());
                assert_eq!(output.scale(), want.scale());
                output = sentinel;
                let scalar = unsafe {
                    BigDecimal::rescale_into::<124, _>(
                        &raw const a,
                        scale,
                        rounding,
                        &raw mut output,
                        scratch.as_mut_ptr(),
                    )
                };
                assert_eq!(scalar, result);
                assert_eq!(output.coefficient(), want.coefficient());
                assert_eq!(output.scale(), want.scale());
            }
        }
    }
}
#[test]
fn cooperative_family_preserves_rounding_errors_extreme_scales_and_scientific_work_width() {
    cooperative_edges::<3, i32, 32>(&[0, 1, -9, 10, i32::MIN, i32::MAX]);
    cooperative_edges::<15, i32, 64>(&[0, 1, -9, 10, i32::MIN, i32::MAX]);
    cooperative_edges::<33, i64, 32>(&[0, 1, -9, 10, i64::MIN, i64::MAX]);
    cooperative_edges::<33, i64, 64>(&[0, 1, -9, 10, i64::MIN, i64::MAX]);
}

#[test]
fn cooperative_product_crosses_its_four_words_per_lane_tile_boundary() {
    fn check<const N: usize, const LANES: usize>()
    where
        clumsy_compute::subgroup::Width<LANES>: clumsy_compute::subgroup::SubgroupWidth,
    {
        let mut scratch = MaybeUninit::<DecimalScratch<N>>::uninit();
        let context = BigDecimal::<N>::default_context();
        let mut state = 0x9e37_79b9u32;
        for sign in [false, true] {
            let mut left = BigInteger::<N>::ZERO;
            let mut right = left;
            for index in 0..N {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                left.limbs[index] = state;
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                right.limbs[index] = state;
            }
            left.limbs[N - 1] &= 0x7fff_ffff;
            right.limbs[N - 1] &= 0x7fff_ffff;
            let left = BigDecimal::from_parts(if sign { -left } else { left }, 7);
            let right = BigDecimal::from_parts(right, -9);
            let expected = left.mul_with_context(right, &context).unwrap();
            let mut output = BigDecimal::ZERO;
            unsafe {
                BigDecimal::mul_with_context_cooperative_into::<LANES, 0, _>(
                    &raw const left,
                    &raw const right,
                    &raw mut output,
                    scratch.as_mut_ptr(),
                    &context,
                )
                .unwrap();
            }
            assert_eq!(output.coefficient(), expected.coefficient());
            assert_eq!(output.scale(), expected.scale());
        }
    }
    check::<65, 32>();
    check::<129, 64>();
}

fn padded<const N: usize, const PAD: usize>() {
    let mut a_owner = Buffer::<_, 3>::new();
    let a = guarded(&mut a_owner);
    let mut b_owner = Buffer::<_, 3>::new();
    let b = guarded(&mut b_owner);
    let mut out_owner = Buffer::<_, 3>::new();
    let out = guarded(&mut out_owner);
    let mut scratch_owner = Buffer::<DecimalScratch<N, PAD>, 3>::new();
    let scratch = guarded(&mut scratch_owner);
    let bytes = scratch.0.cast::<u8>();
    for at in 0..size_of::<DecimalScratch<N, PAD>>() {
        unsafe {
            bytes.set(at, 0x73u8);
        }
    }
    let context = BigDecimal::<N>::default_context();
    for case in fixtures::cases::<N>() {
        write(&a, case.a);
        write(&b, case.b);
        for op in 0..3 {
            unsafe {
                match op {
                    0 => BigDecimal::add_with_context_into(a, b, out, scratch, &context),
                    1 => BigDecimal::sub_with_context_into(a, b, out, scratch, &context),
                    _ => BigDecimal::mul_with_context_into(a, b, out, scratch, &context),
                }
            }
            .unwrap();
            parts(&out, case.expected[op]);
        }
        parts(&a, case.a);
        parts(&b, case.b);
    }
    let words = scratch.0.cast::<u32>();
    for bank in 0..3 {
        for at in 4 * N..DecimalScratch::<N, PAD>::BANK_LIMBS {
            assert_eq!(
                unsafe { words.get(bank * DecimalScratch::<N, PAD>::BANK_LIMBS + at) },
                0
            );
        }
    }
    guards(&mut a_owner);
    guards(&mut b_owner);
    guards(&mut out_owner);
    guards(&mut scratch_owner);
}
#[test]
fn physical_bank_padding_preserves_precision_and_all_reference_results() {
    assert_eq!(DecimalScratch::<3>::BYTES, 144);
    assert_eq!(DecimalScratch::<15>::BYTES, 720);
    padded::<3, 1>(); // Includes implicit repr alignment padding as well.
    padded::<3, { DecimalScratch::<3>::padding_for(128) }>();
    padded::<15, { DecimalScratch::<15>::padding_for(128) }>();
}
#[test]
fn padded_132_word_workspace_keeps_the_33_word_coefficient_boundary() {
    type D = BigDecimal<33>;
    type S = DecimalScratch<33, { DecimalScratch::<33>::padding_for(128) }>;
    assert_eq!(S::LOGICAL_LIMBS, 132);
    assert_eq!(S::BANK_LIMBS, 256);
    let mut a_owner = Buffer::<_, 3>::new();
    let a = guarded(&mut a_owner);
    let mut b_owner = Buffer::<_, 3>::new();
    let b = guarded(&mut b_owner);
    let mut out_owner = Buffer::<_, 3>::new();
    let out = guarded(&mut out_owner);
    let mut scratch_owner = Buffer::<S, 3>::new();
    let scratch = guarded(&mut scratch_owner);
    let mut coefficient = BigInteger::<33>::ZERO;
    coefficient.limbs[32] = 1;
    let left = D::from_parts(coefficient, 7);
    let right = D::from_parts(BigInteger::from(3i32), -7);
    coefficient.limbs[32] = 3;
    let expected = D::from_parts(coefficient, 0);
    write(&a, left);
    write(&b, right);
    unsafe {
        D::exact_mul_into(a, b, out, scratch).unwrap();
    }
    parts(&out, expected);
    parts(&a, left);
    parts(&b, right);
    guards(&mut a_owner);
    guards(&mut b_owner);
    guards(&mut out_owner);
    guards(&mut scratch_owner);
}
#[test]
fn direct_errors_leave_output_unchanged_and_i64_scale_needs_no_struct_transport() {
    type D = BigDecimal<1>;
    let mut a_owner = Buffer::<_, 3>::new();
    let a = guarded(&mut a_owner);
    let mut b_owner = Buffer::<_, 3>::new();
    let b = guarded(&mut b_owner);
    let mut out_owner = Buffer::<_, 3>::new();
    let out = guarded(&mut out_owner);
    let mut scratch_owner = Buffer::<DecimalScratch<1>, 3>::new();
    let scratch = guarded(&mut scratch_owner);
    let saved = D::from_parts(BigInteger::from(314i32), 2);
    write(&out, saved);
    write(&a, D::from(BigInteger::MIN));
    write(&b, D::NEG_ONE);
    assert_eq!(
        unsafe { D::exact_mul_into(a, b, out, scratch) },
        Err(DecimalError::CoefficientOverflow)
    );
    parts(&out, saved);
    write(&a, D::from_parts(BigInteger::from(125i32), 2));
    write(&b, D::ONE);
    for (context, error) in [
        (
            MathContext::new(2, RoundingMode::Unnecessary).unwrap(),
            DecimalError::Inexact,
        ),
        (
            MathContext::new(10, RoundingMode::HalfEven).unwrap(),
            DecimalError::InvalidPrecision,
        ),
    ] {
        assert_eq!(
            unsafe { D::mul_with_context_into(a, b, out, scratch, &context,) },
            Err(error)
        );
        parts(&out, saved);
    }
    guards(&mut a_owner);
    guards(&mut b_owner);
    guards(&mut out_owner);
    guards(&mut scratch_owner);
    type WideScale = BigDecimal<1, i64>;
    let left = WideScale::from_parts(BigInteger::from(-125i32), i64::MAX - 3);
    let right = WideScale::from_parts(BigInteger::from(2i32), 1);
    let mut destination = MaybeUninit::<WideScale>::uninit();
    let mut workspace = MaybeUninit::<DecimalScratch<1>>::uninit();
    unsafe {
        WideScale::exact_mul_into(
            &raw const left,
            &raw const right,
            destination.as_mut_ptr(),
            workspace.as_mut_ptr(),
        )
        .unwrap();
        let value = destination.assume_init();
        assert_eq!(value.coefficient(), BigInteger::from(-25i32));
        assert_eq!(value.scale(), i64::MAX - 3);
    }
}
