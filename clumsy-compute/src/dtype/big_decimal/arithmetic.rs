//! Memory-owned decimal arithmetic. Stored coefficients keep their compact width.
use super::{
    ArithmeticMode,
    BigDecimal,
    DecimalError,
    DecimalScale,
    MathContext,
    RegisteredDecimal,
    RoundingMode,
    Scale,
};
use crate::memory::{
    Memory,
    ReadWrite,
    RelativeOffset,
    Writable,
};
use crate::ops::{
    Affine,
    Fma,
    Policy,
    TernaryOp,
    UnaryOp,
};
use core::{
    cmp::Ordering,
    mem::{
        MaybeUninit,
        offset_of,
        size_of,
    },
};

#[repr(C, align(16))]
struct Bank<const N: usize, const PAD: usize> {
    limbs: [[u32; N]; 4],
    padding: [u32; PAD],
}

/// Three reusable arithmetic banks, each with 4*N logical U32 limbs.
/// PAD adds physical words to each bank without changing coefficient capacity,
/// precision or overflow. Each bank starts at a 16-byte-aligned address; its
/// actual stride includes any additional alignment padding. No initialized
/// value is required: use MaybeUninit or a caller-owned Memory allocation.
#[repr(C)]
pub struct DecimalScratch<const N: usize, const PAD: usize = 0> {
    banks: [Bank<N, PAD>; 3],
}
impl<const N: usize, const PAD: usize> DecimalScratch<N, PAD> {
    pub const LOGICAL_LIMBS: usize = 4 * N;
    pub const BANK_LIMBS: usize = size_of::<Bank<N, PAD>>() / size_of::<u32>();
    pub const BYTES: usize = size_of::<Self>();
    /// Additional words needed to round one logical bank to a power-of-two
    /// limb multiple. Padding is optional; masked cooperative tails need none.
    pub const fn padding_for(limbs: usize) -> usize {
        assert!(limbs.is_power_of_two());
        (limbs - Self::LOGICAL_LIMBS % limbs) % limbs
    }
}

#[derive(Clone)]
pub(super) struct Words<M> {
    memory: M,
    len: usize,
}
// Fixed small banks allow native scalar replacement. Dynamic extents and
// chunk machinery are reserved for banks larger than sixteen U32 words.
const FIXED_BANK_LIMBS: usize = 16;
// Keep limb traversals rolled to limit replicated arithmetic and scratch IO.
impl<M: Memory<u32, Access = ReadWrite>> Words<M> {
    pub(super) fn new(memory: M, len: usize) -> Self {
        Self { memory, len }
    }
    #[inline(always)]
    unsafe fn get(&self, at: usize) -> u32 {
        unsafe { self.memory.get(at) }
    }
    #[inline(always)]
    unsafe fn put(&self, at: usize, value: u32) {
        unsafe {
            self.memory.set(at, value);
        }
    }
    #[inline(always)]
    unsafe fn clear(&self) {
        #[rustc_unroll(never)]
        for at in 0..self.len {
            unsafe {
                self.put(at, 0);
            }
        }
    }
    #[inline(always)]
    unsafe fn copy_from(&self, other: &Self) {
        #[rustc_unroll(never)]
        for at in 0..self.len {
            unsafe {
                self.put(at, other.get(at));
            }
        }
    }
    #[inline(always)]
    unsafe fn significant(&self) -> usize {
        #[rustc_unroll(never)]
        for at in (0..self.len).rev() {
            if unsafe { self.get(at) } != 0 {
                return at + 1;
            }
        }
        0
    }
    #[inline(always)]
    unsafe fn is_zero(&self) -> bool {
        #[rustc_unroll(never)]
        for at in 0..self.len {
            if unsafe { self.get(at) } != 0 {
                return false;
            }
        }
        true
    }
    #[inline(always)]
    unsafe fn cmp(&self, other: &Self) -> Ordering {
        #[rustc_unroll(never)]
        for at in (0..self.len).rev() {
            let order = unsafe { self.get(at).cmp(&other.get(at)) };
            if order != Ordering::Equal {
                return order;
            }
        }
        Ordering::Equal
    }
    #[inline(never)]
    unsafe fn add_sub<const SUB: bool>(&self, other: &Self) -> bool {
        let mut bit = false;
        #[rustc_unroll(never)]
        for at in 0..self.len {
            unsafe {
                let (value, first) = if SUB {
                    self.get(at).overflowing_sub(other.get(at))
                } else {
                    self.get(at).overflowing_add(other.get(at))
                };
                let (value, second) = if SUB {
                    value.overflowing_sub(bit as u32)
                } else {
                    value.overflowing_add(bit as u32)
                };
                self.put(at, value);
                bit = first | second;
            }
        }
        bit
    }
    #[inline(always)]
    pub(super) unsafe fn one<const SUB: bool>(&self) -> bool {
        #[rustc_unroll(never)]
        for at in 0..self.len {
            unsafe {
                let (value, bit) = if SUB {
                    self.get(at).overflowing_sub(1)
                } else {
                    self.get(at).overflowing_add(1)
                };
                self.put(at, value);
                if !bit {
                    return false;
                }
            }
        }
        true
    }
    #[inline(always)]
    unsafe fn mul_small(&self, multiplier: u32) -> u32 {
        unsafe { self.mul_add_small(multiplier, 0) }
    }
    #[inline(never)]
    unsafe fn mul_add_small(&self, multiplier: u32, addend: u32) -> u32 {
        let mut carry = addend as u64;
        #[rustc_unroll(never)]
        for at in 0..self.len {
            unsafe {
                let product = self.get(at) as u64 * multiplier as u64 + carry;
                self.put(at, product as u32);
                carry = product >> 32;
            }
        }
        carry as u32
    }
    #[inline(never)]
    unsafe fn div_small(&self, divisor: u32) -> u32 {
        let mut remainder = 0u64;
        #[rustc_unroll(never)]
        for at in (0..self.len).rev() {
            unsafe {
                let pair = (remainder << 32) | self.get(at) as u64;
                self.put(at, (pair / divisor as u64) as u32);
                remainder = pair % divisor as u64;
            }
        }
        remainder as u32
    }
    #[inline(always)]
    unsafe fn digits_consuming(&self) -> usize {
        let bounded = self.len > FIXED_BANK_LIMBS;
        let mut count = 0;
        let mut value = Self::new(
            self.memory,
            if bounded {
                unsafe { self.significant() }
            } else {
                self.len
            },
        );
        #[rustc_unroll(never)]
        loop {
            let mut chunk = unsafe { value.div_small(1_000_000_000) };
            // Division only shrinks the active extent; omitted high words are
            // already zero and remain zero in the caller-owned probe bank.
            let zero = if bounded {
                value.len = unsafe { value.significant() };
                value.len == 0
            } else {
                unsafe { value.is_zero() }
            };
            if zero {
                count += 1;
                #[rustc_unroll(never)]
                while chunk >= 10 {
                    chunk /= 10;
                    count += 1;
                }
                return count;
            }
            count += 9;
        }
    }
    #[inline(always)]
    unsafe fn digits(&self, probe: &Self) -> usize {
        unsafe {
            probe.copy_from(self);
            probe.digits_consuming()
        }
    }
    #[inline(always)]
    unsafe fn mul_pow10(&self, mut count: usize) -> Result<(), DecimalError> {
        #[rustc_unroll(never)]
        while count != 0 {
            let step = count.min(9);
            if unsafe { self.mul_small(10u32.pow(step as u32)) } != 0 {
                return Err(DecimalError::CoefficientOverflow);
            }
            count -= step;
        }
        Ok(())
    }
    #[inline(always)]
    unsafe fn discard(
        &self,
        mut places: usize,
        negative: bool,
        mode: RoundingMode,
        mut sticky: bool,
    ) -> Result<(), DecimalError> {
        if places == 0 {
            assert!(!sticky, "a fractional tail requires a guard digit");
            return Ok(());
        }
        // Low chunks only contribute sticky. Keep one through nine final
        // digits so the following loop extracts the guard digit.
        #[rustc_unroll(never)]
        while self.len > FIXED_BANK_LIMBS && places > 9 {
            sticky |= unsafe { self.div_small(1_000_000_000) } != 0;
            places -= 9;
        }
        let mut leading = 0;
        #[rustc_unroll(never)]
        for _ in 0..places {
            sticky |= leading != 0;
            leading = unsafe { self.div_small(10) };
        }
        if leading == 0 && !sticky {
            return Ok(());
        }
        let half = leading
            .cmp(&5)
            .then_with(|| if sticky { Ordering::Greater } else { Ordering::Equal });
        let increment = match mode {
            RoundingMode::Unnecessary => return Err(DecimalError::Inexact),
            RoundingMode::TowardZero => false,
            RoundingMode::AwayFromZero => true,
            RoundingMode::TowardPositive => !negative,
            RoundingMode::TowardNegative => negative,
            RoundingMode::HalfUp => half != Ordering::Less,
            RoundingMode::HalfDown => half == Ordering::Greater,
            RoundingMode::HalfEven => {
                half == Ordering::Greater || (half == Ordering::Equal && unsafe { self.get(0) } & 1 != 0)
            }
        };
        if increment {
            assert!(!unsafe { self.one::<false>() }, "decimal guard capacity");
        }
        Ok(())
    }
}

#[inline(always)]
fn capacity<const N: usize>() -> usize {
    BigDecimal::<N>::coefficient_digits()
}

#[inline(always)]
unsafe fn decode<const N: usize, S: DecimalScale, M: Memory<u32, Access = ReadWrite>>(
    input: impl Memory<BigDecimal<N, S>>,
    output: &Words<M>,
) -> (bool, S) {
    let scale = unsafe {
        input
            .cast::<S>()
            .get(RelativeOffset::Bytes(offset_of!(BigDecimal<N,S>,scale)))
    };
    let source = input.cast::<u32>();
    let negative = unsafe { source.get(N - 1) } >> 31 != 0;
    unsafe {
        output.clear();
    }
    let mut carry = negative;
    #[rustc_unroll(never)]
    for at in 0..N {
        unsafe {
            let word = source.get(at);
            let word = if negative {
                let (word, next) = (!word).overflowing_add(carry as u32);
                carry = next;
                word
            } else {
                word
            };
            output.put(at, word);
        }
    }
    (negative, scale)
}

#[inline(never)]
unsafe fn multiply<M: Memory<u32, Access = ReadWrite>>(lhs: &Words<M>, rhs: &Words<M>, output: &Words<M>) {
    unsafe {
        output.clear();
    }
    let left = unsafe { lhs.significant() }.min(output.len);
    let right = unsafe { rhs.significant() };
    #[rustc_unroll(never)]
    for i in 0..left {
        let mut carry = 0u64;
        #[rustc_unroll(never)]
        for j in 0..right.min(output.len - i) {
            unsafe {
                let value = lhs.get(i) as u64 * rhs.get(j) as u64 + output.get(i + j) as u64 + carry;
                output.put(i + j, value as u32);
                carry = value >> 32;
            }
        }
        if right < output.len - i {
            unsafe {
                output.put(i + right, carry as u32);
            }
        }
    }
}

#[inline(always)]
unsafe fn fits<const N: usize, M: Memory<u32, Access = ReadWrite>>(magnitude: &Words<M>, negative: bool) -> bool {
    let high = unsafe { magnitude.get(N - 1) };
    let mut fits = high < 0x8000_0000 || (negative && high == 0x8000_0000);
    #[rustc_unroll(never)]
    for at in N..magnitude.len {
        fits &= unsafe { magnitude.get(at) } == 0;
    }
    if high == 0x8000_0000 {
        #[rustc_unroll(never)]
        for at in 0..N - 1 {
            fits &= unsafe { magnitude.get(at) } == 0;
        }
    }
    fits
}

#[inline(always)]
pub(super) unsafe fn build_into<const N: usize, S: DecimalScale, A: Writable, M: Memory<u32, Access = ReadWrite>>(
    magnitude: &Words<M>,
    negative: bool,
    scale: S,
    output: impl Memory<BigDecimal<N, S>, Access = A>,
) -> Result<(), DecimalError> {
    if !unsafe { fits::<N, _>(magnitude, negative) } {
        return Err(DecimalError::CoefficientOverflow);
    }
    let destination = output.cast::<u32>();
    let mut carry = negative;
    #[rustc_unroll(never)]
    for at in 0..N {
        unsafe {
            let word = magnitude.get(at);
            let word = if negative {
                let (word, next) = (!word).overflowing_add(carry as u32);
                carry = next;
                word
            } else {
                word
            };
            destination.set(at, word);
        }
    }
    unsafe {
        output
            .cast::<S>()
            .set(RelativeOffset::Bytes(offset_of!(BigDecimal<N,S>,scale)), scale);
    }
    Ok(())
}

#[inline(never)]
pub(super) unsafe fn finish_into<const N: usize, S: DecimalScale, A: Writable, M: Memory<u32, Access = ReadWrite>>(
    magnitude: Words<M>,
    probe: Words<M>,
    negative: bool,
    mut scale: Scale<S>,
    mode: ArithmeticMode,
    sticky: bool,
    output: impl Memory<BigDecimal<N, S>, Access = A>,
) -> Result<(), DecimalError> {
    match mode {
        ArithmeticMode::Exact => assert!(!sticky, "exact decimal cannot discard a tail"),
        ArithmeticMode::Context(precision, rounding) => unsafe {
            let dropped = magnitude.digits(&probe).saturating_sub(precision);
            magnitude.discard(dropped, negative, rounding, sticky)?;
            scale = scale.offset(dropped, true);
            if magnitude.digits(&probe) > precision {
                assert_eq!(magnitude.div_small(10), 0);
                scale = scale.offset(1, true);
            }
        },
    }
    if unsafe { magnitude.is_zero() } {
        return unsafe { build_into::<N, S, A, _>(&magnitude, false, S::ZERO, output) };
    }
    #[rustc_unroll(never)]
    loop {
        unsafe {
            let remainder = magnitude.div_small(10);
            if remainder != 0 {
                // Restore M=10*(M/10)+M%10 in place. This cannot exceed the
                // original magnitude and keeps bank addresses fixed without copies.
                assert_eq!(magnitude.mul_add_small(10, remainder), 0);
                break;
            }
            scale = scale.offset(1, true);
        }
    }
    let minimum = Scale::new(S::MIN);
    if scale < minimum {
        unsafe {
            let places = minimum.distance(scale).ok_or(DecimalError::ScaleOverflow)?;
            if places > capacity::<N>() {
                return Err(DecimalError::ScaleOverflow);
            }
            if !fits::<N, _>(&magnitude, negative) {
                return Err(DecimalError::CoefficientOverflow);
            }
            // The coefficient fits without the zeros that reach the scale
            // floor, so failing to hold them is a scale failure.
            magnitude.mul_pow10(places).map_err(DecimalError::below_scale_floor)?;
            if matches!(mode,ArithmeticMode::Context(p,_) if magnitude.digits(&probe)>p)
                || !fits::<N, _>(&magnitude, negative)
            {
                return Err(DecimalError::ScaleOverflow);
            }
            scale = minimum;
        }
    }
    unsafe { build_into::<N, S, A, _>(&magnitude, negative, scale.finish()?, output) }
}

#[inline(always)]
pub(super) unsafe fn sign<const N: usize, S: DecimalScale>(input: impl Memory<BigDecimal<N, S>>) -> Ordering {
    let words = input.cast::<u32>();
    if unsafe { words.get(N - 1) } >> 31 != 0 {
        return Ordering::Less;
    }
    #[rustc_unroll(never)]
    for at in 0..N {
        if unsafe { words.get(at) } != 0 {
            return Ordering::Greater;
        }
    }
    Ordering::Equal
}

/// Three disjoint U32 banks for comparison and endpoint certification. Inputs
/// and destinations must be disjoint from the banks; all accesses are field-wise.
/// For an N-limb endpoint, 2*N+1 words per bank hold its coefficient followed by
/// max_precision()+3 decimal places, including the inward epsilon and carry.
pub(super) struct RoundingScratch<M> {
    banks: [Words<M>; 3],
}
impl<M: Memory<u32, Access = ReadWrite>> RoundingScratch<M> {
    pub(super) fn new(memory: M, len: usize) -> Self {
        Self {
            banks: core::array::from_fn(|at| Words::new(memory.offset_elements(at * len), len)),
        }
    }
    #[inline(never)]
    pub(super) unsafe fn compare<const N: usize, S: DecimalScale>(
        &self,
        lhs: impl Memory<BigDecimal<N, S>>,
        rhs: impl Memory<BigDecimal<N, S>>,
    ) -> Ordering {
        let [left, right, probe] = &self.banks;
        let (left_negative, left_scale) = unsafe { decode::<N, S, _>(lhs, left) };
        let (right_negative, right_scale) = unsafe { decode::<N, S, _>(rhs, right) };
        let left_zero = unsafe { left.is_zero() };
        let right_zero = unsafe { right.is_zero() };
        if left_zero || right_zero {
            let sign = |zero, negative| {
                if zero {
                    0
                } else if negative {
                    -1
                } else {
                    1
                }
            };
            return sign(left_zero, left_negative).cmp(&sign(right_zero, right_negative));
        }
        if left_negative != right_negative {
            return right_negative.cmp(&left_negative);
        }
        let left_digits = unsafe { left.digits(probe) };
        let right_digits = unsafe { right.digits(probe) };
        let left_exponent = Scale::new(S::ZERO).sub(left_scale).offset(left_digits, false);
        let right_exponent = Scale::new(S::ZERO).sub(right_scale).offset(right_digits, false);
        let order = left_exponent.cmp(&right_exponent).then_with(|| unsafe {
            if left_digits < right_digits {
                left.mul_pow10(right_digits - left_digits).expect("comparison capacity");
            } else {
                right
                    .mul_pow10(left_digits - right_digits)
                    .expect("comparison capacity");
            }
            left.cmp(right)
        });
        if left_negative { order.reverse() } else { order }
    }
    #[inline(never)]
    pub(super) unsafe fn round<const N: usize>(
        &self,
        input: impl Memory<BigDecimal<N, i64>>,
        inward: Option<bool>,
        context: &MathContext,
        output: impl Memory<BigDecimal<N, i64>, Access = ReadWrite>,
    ) -> Result<(), DecimalError> {
        let mode = BigDecimal::<N, i64>::context_mode(context)?;
        let [magnitude, _, probe] = &self.banks;
        let (mut negative, mut scale) = unsafe { decode::<N, i64, _>(input, magnitude) };
        if let Some(lower) = inward {
            // The exact finite epsilon used by elementary::inward_round, without
            // constructing a decimal or invoking general binary arithmetic.
            let places = BigDecimal::<N, i64>::max_precision() as usize + 3;
            scale = scale.checked_add(places as i64).ok_or(DecimalError::ScaleOverflow)?;
            if unsafe { magnitude.is_zero() } {
                negative = !lower;
                unsafe {
                    magnitude.put(0, 1);
                }
            } else {
                unsafe {
                    magnitude.mul_pow10(places)?;
                    let overflow = if negative == lower {
                        magnitude.one::<true>()
                    } else {
                        magnitude.one::<false>()
                    };
                    assert!(!overflow, "inward rounding capacity");
                }
            }
        }
        unsafe {
            finish_into::<N, i64, ReadWrite, _>(
                magnitude.clone(),
                probe.clone(),
                negative,
                Scale::new(scale),
                mode,
                false,
                output,
            )
        }
    }
    #[inline(never)]
    pub(super) unsafe fn narrow_then_round_into<const N: usize, const A: usize>(
        &self,
        input: impl Memory<BigDecimal<A, i64>>,
        context: &MathContext,
        output: impl Memory<BigDecimal<N>, Access = ReadWrite>,
    ) -> Result<(), DecimalError> {
        const {
            assert!(N > 0 && A >= N);
        }
        let [magnitude, _, probe] = &self.banks;
        let (negative, mut scale) = unsafe { decode::<A, i64, _>(input, magnitude) };
        if scale < i64::from(i32::MIN) {
            if !unsafe { magnitude.is_zero() } {
                // A coefficient that fits here and not after the zeros below
                // is outside the scale range, not too wide.
                if !unsafe { fits::<N, _>(magnitude, negative) } {
                    return Err(DecimalError::CoefficientOverflow);
                }
                let places = Scale::new(i64::from(i32::MIN))
                    .distance(Scale::new(scale))
                    .ok_or(DecimalError::ScaleOverflow)?;
                if places > capacity::<A>() {
                    return Err(DecimalError::ScaleOverflow);
                }
                unsafe {
                    magnitude.mul_pow10(places).map_err(DecimalError::below_scale_floor)?;
                }
                if !unsafe { fits::<N, _>(magnitude, negative) } {
                    return Err(DecimalError::ScaleOverflow);
                }
            }
            scale = i64::from(i32::MIN);
        }
        let scale = i32::try_from(scale).map_err(|_| DecimalError::ScaleOverflow)?;
        // Preserve the narrowing precondition: the coefficient must fit before
        // context rounding, not merely after discarded digits make it smaller.
        if !unsafe { fits::<N, _>(magnitude, negative) } {
            return Err(DecimalError::CoefficientOverflow);
        }
        unsafe {
            finish_into::<N, i32, ReadWrite, _>(
                magnitude.clone(),
                probe.clone(),
                negative,
                Scale::new(scale),
                BigDecimal::<N>::context_mode(context)?,
                false,
                output,
            )
        }
    }
}

#[inline(always)]
pub(super) unsafe fn rescale_finish_into<
    const N: usize,
    S: DecimalScale,
    A: Writable,
    M: Memory<u32, Access = ReadWrite>,
>(
    magnitude: Words<M>,
    probe: Words<M>,
    negative: bool,
    places: Option<usize>,
    scale: S,
    rounding: RoundingMode,
    output: impl Memory<BigDecimal<N, S>, Access = A>,
) -> Result<(), DecimalError> {
    if places != Some(0) {
        unsafe {
            if places.is_none_or(|places| places > magnitude.digits(&probe)) {
                let sticky = !magnitude.is_zero();
                magnitude.clear();
                magnitude.discard(1, negative, rounding, sticky)?;
            } else {
                magnitude.discard(places.unwrap(), negative, rounding, false)?;
            }
        }
    }
    unsafe { build_into::<N, S, A, _>(&magnitude, negative, scale, output) }
}

impl<const N: usize, S: DecimalScale> BigDecimal<N, S> {
    /// Field-wise rescaling with reusable caller-owned banks. The requested
    /// scale is preserved, including for zero; errors leave output unchanged.
    /// # Safety
    /// The [`Self::exact_add_into`] memory/workspace contract applies to this unary call.
    #[inline(always)]
    pub unsafe fn rescale_into<const PAD: usize, A: Writable>(
        input: impl Memory<Self>,
        scale: S,
        rounding: RoundingMode,
        output: impl Memory<Self, Access = A>,
        scratch: impl Memory<DecimalScratch<N, PAD>, Access = ReadWrite>,
    ) -> Result<(), DecimalError> {
        let memory = scratch.cast::<u32>();
        let stride = DecimalScratch::<N, PAD>::BANK_LIMBS;
        #[rustc_unroll(never)]
        for at in 0..3 * stride {
            unsafe {
                memory.set(at, 0u32);
            }
        }
        let magnitude = Words::new(memory, 4 * N);
        let probe = Words::new(memory.offset_elements(stride), 4 * N);
        let (negative, old) = unsafe { decode::<N, S, _>(input, &magnitude) };
        let old = Scale::new(old);
        let new = Scale::new(scale);
        if unsafe { magnitude.is_zero() } {
            return unsafe { build_into::<N, S, A, _>(&magnitude, false, scale, output) };
        }
        if new > old {
            let places = new.distance(old).ok_or(DecimalError::CoefficientOverflow)?;
            if places > capacity::<N>() {
                return Err(DecimalError::CoefficientOverflow);
            }
            unsafe {
                magnitude.mul_pow10(places)?;
            }
        }
        unsafe {
            rescale_finish_into::<N, S, A, _>(
                magnitude,
                probe,
                negative,
                if new < old { old.distance(new) } else { Some(0) },
                scale,
                rounding,
                output,
            )
        }
    }
}

// OP: 0 add, 1 subtract, 2 multiply. Configuration is fixed before limb loops.
#[inline(never)]
unsafe fn binary<const OP: usize, const N: usize, S: DecimalScale, const PAD: usize, A: Writable>(
    lhs: impl Memory<BigDecimal<N, S>>,
    rhs: impl Memory<BigDecimal<N, S>>,
    output: impl Memory<BigDecimal<N, S>, Access = A>,
    scratch: impl Memory<DecimalScratch<N, PAD>, Access = ReadWrite>,
    mode: Option<ArithmeticMode>,
) -> Result<(), DecimalError> {
    const {
        assert!(OP <= 2);
    }
    let memory = scratch.cast::<u32>();
    let stride = DecimalScratch::<N, PAD>::BANK_LIMBS;
    // Padding is initialized even on reuse; it is never part of numerical width.
    #[rustc_unroll(never)]
    for bank in 0..3 {
        #[rustc_unroll(never)]
        for at in 4 * N..stride {
            unsafe {
                memory.set(bank * stride + at, 0u32);
            }
        }
    }
    let bank = |at| Words::new(memory.offset_elements(at * stride), 4 * N);
    let left = bank(0);
    let right = bank(1);
    let probe = bank(2);
    let capacity = capacity::<N>();
    let mode = mode.unwrap_or(ArithmeticMode::Context(
        (capacity - 1).min(u32::MAX as usize),
        RoundingMode::HalfEven,
    ));
    if matches!(mode,ArithmeticMode::Context(p,_) if p==0 || p>=capacity) {
        return Err(DecimalError::InvalidPrecision);
    }
    let (left_negative, a_scale) = unsafe { decode::<N, S, _>(lhs, &left) };
    let (right_negative, b_scale) = unsafe { decode::<N, S, _>(rhs, &right) };
    if OP == 2 {
        unsafe {
            multiply(&Words::new(left.memory, N), &Words::new(right.memory, N), &probe);
            return finish_into::<N, S, A, _>(
                probe,
                left,
                left_negative != right_negative,
                Scale::new(a_scale).add(b_scale),
                mode,
                false,
                output,
            );
        }
    }
    unsafe {
        sum_into(
            (left, left_negative, Scale::new(a_scale)),
            (right, right_negative ^ (OP == 1), Scale::new(b_scale)),
            probe,
            mode,
            output,
        )
    }
}

// The two magnitudes and the probe own distinct 4*N-word banks. At most
// one term is a full product; neither term has been rounded or normalized.
#[inline(never)]
unsafe fn sum_into<const N: usize, S: DecimalScale, A: Writable, M: Memory<u32, Access = ReadWrite>>(
    (mut left, mut left_negative, mut left_scale): (Words<M>, bool, Scale<S>),
    (mut right, mut right_negative, mut right_scale): (Words<M>, bool, Scale<S>),
    probe: Words<M>,
    mode: ArithmeticMode,
    output: impl Memory<BigDecimal<N, S>, Access = A>,
) -> Result<(), DecimalError> {
    if unsafe { left.is_zero() } {
        return unsafe { finish_into::<N, S, A, _>(right, probe, right_negative, right_scale, mode, false, output) };
    }
    if unsafe { right.is_zero() } {
        return unsafe { finish_into::<N, S, A, _>(left, probe, left_negative, left_scale, mode, false, output) };
    }
    if left_scale > right_scale {
        core::mem::swap(&mut left, &mut right);
        core::mem::swap(&mut left_negative, &mut right_negative);
        core::mem::swap(&mut left_scale, &mut right_scale);
    }
    let gap = right_scale.distance(left_scale);
    // Keep one guard place even if subtraction borrows across a power of
    // ten. Beyond it only the direction and presence of the tail matter.
    // Otherwise exact alignment fits: for B = 2^(32*N-1), L*R <= B^3,
    // 10^(capacity-1) <= B and 10^digits(R) <= 10R. Thus L*10^gap
    // is at most 10 B^4, leaving room for R in the 16 B^4 bank.
    let capacity = capacity::<N>();
    if gap.is_none_or(|gap| gap > capacity && gap - capacity >= unsafe { right.digits(&probe) }) {
        if matches!(mode, ArithmeticMode::Exact) {
            return Err(DecimalError::CoefficientOverflow);
        }
        unsafe {
            left.mul_pow10(capacity)?;
            if left_negative != right_negative {
                assert!(!left.one::<true>());
            }
            return finish_into::<N, S, A, _>(
                left,
                probe,
                left_negative,
                left_scale.offset(capacity, false),
                mode,
                true,
                output,
            );
        }
    }
    unsafe {
        left.mul_pow10(gap.unwrap())?;
        if left_negative == right_negative {
            assert!(!left.add_sub::<false>(&right), "decimal sum capacity");
        } else if left.cmp(&right) != Ordering::Less {
            left.add_sub::<true>(&right);
        } else {
            right.add_sub::<true>(&left);
            left = right;
            left_negative = right_negative;
        }
        finish_into::<N, S, A, _>(left, probe, left_negative, right_scale, mode, false, output)
    }
}

impl<const N: usize> crate::FusedMulAdd for BigDecimal<N>
where
    Self: RegisteredDecimal,
{
    #[inline(always)]
    fn mul_add_full(self, multiplier: Self, addend: Self) -> Self {
        Fma(Policy::Full).scalar_from_into(self, multiplier, addend)
    }
}

impl<const N: usize> TernaryOp<BigDecimal<N>> for Fma
where
    BigDecimal<N>: RegisteredDecimal,
{
    type Scratch = DecimalScratch<N>;

    #[inline(always)]
    unsafe fn scalar_with_scratch<M: Memory<Self::Scratch, Access = ReadWrite>>(
        &self,
        lhs: BigDecimal<N>,
        multiplier: BigDecimal<N>,
        addend: BigDecimal<N>,
        scratch: M,
    ) -> Self::Output {
        unsafe { self.scalar_from_into_with_scratch(lhs, multiplier, addend, scratch) }
    }

    #[inline(never)]
    unsafe fn scalar_into<A: Writable>(
        &self,
        lhs: impl Memory<BigDecimal<N>>,
        multiplier: impl Memory<BigDecimal<N>>,
        addend: impl Memory<BigDecimal<N>>,
        output: impl Memory<Self::Output, Access = A>,
        scratch: impl Memory<Self::Scratch, Access = ReadWrite>,
    ) {
        // Full and Approx both keep the exact product. Reuse the two
        // multiplicand banks for the addend and the rounding probe.
        let memory = scratch.cast::<u32>();
        let stride = DecimalScratch::<N>::BANK_LIMBS;
        let a = Words::new(memory, N);
        let b = Words::new(memory.offset_elements(stride), N);
        let product = Words::new(memory.offset_elements(2 * stride), 4 * N);
        unsafe {
            let (an, sa) = decode(lhs, &a);
            let (bn, sb) = decode(multiplier, &b);
            multiply(&a, &b, &product);
            let c = Words::new(a.memory, 4 * N);
            let (cn, sc) = decode(addend, &c);
            sum_into(
                (product, an != bn, Scale::new(sa).add(sb)),
                (c, cn, Scale::new(sc)),
                Words::new(b.memory, 4 * N),
                BigDecimal::<N>::default_mode(),
                output,
            )
            .expect("decimal fused multiply-add failed");
        }
    }
}

impl<const N: usize> UnaryOp<BigDecimal<N>> for Affine<BigDecimal<N>>
where
    BigDecimal<N>: RegisteredDecimal,
{
    type Output = BigDecimal<N>;
    type Scratch = DecimalScratch<N>;

    #[inline(always)]
    fn scalar(&self, value: BigDecimal<N>) -> Self::Output {
        self.scalar_from_into(value)
    }

    #[inline(always)]
    unsafe fn scalar_with_scratch<M: Memory<Self::Scratch, Access = ReadWrite>>(
        &self,
        value: BigDecimal<N>,
        scratch: M,
    ) -> Self::Output {
        unsafe { self.scalar_from_into_with_scratch(value, scratch) }
    }

    #[inline(always)]
    unsafe fn scalar_into<A: Writable>(
        &self,
        value: impl Memory<BigDecimal<N>>,
        output: impl Memory<Self::Output, Access = A>,
        scratch: impl Memory<Self::Scratch, Access = ReadWrite>,
    ) {
        unsafe { Fma(Policy::Full).scalar_into(value, &raw const self.mul, &raw const self.add, output, scratch) }
    }
}

#[inline(always)]
pub(super) fn value<const OP: usize, const N: usize, S: DecimalScale>(
    lhs: BigDecimal<N, S>,
    rhs: BigDecimal<N, S>,
    mode: Option<ArithmeticMode>,
) -> Result<BigDecimal<N, S>, DecimalError> {
    let mut output = MaybeUninit::uninit();
    let mut scratch = MaybeUninit::<DecimalScratch<N>>::uninit();
    unsafe {
        binary::<OP, N, S, 0, ReadWrite>(
            &raw const lhs,
            &raw const rhs,
            output.as_mut_ptr(),
            scratch.as_mut_ptr(),
            mode,
        )?;
        Ok(output.assume_init())
    }
}

macro_rules! entry {
    ($op:literal,$marker:ident,$exact:ident,$context:ident,$default:ident,$error:literal) => {
        impl<const N: usize, S: DecimalScale> BigDecimal<N, S> {
            /// Exact field-wise arithmetic with caller-owned temporary storage.
            /// # Safety
            /// Inputs cover initialized decimals; output covers writable Self storage.
            /// Scratch covers one aligned DecimalScratch<N,PAD>, may be uninitialized
            /// or dirty, and is exclusive to this evaluation. Output and scratch are
            /// disjoint from inputs and each other. Inputs may overlap each other.
            /// Memory address-space and field-transfer alignment rules apply. Errors
            /// leave output unchanged; success initializes coefficient and scale.
            /// No collective participation or synchronization is implied.
            #[inline(always)]
            pub unsafe fn $exact<const PAD: usize, A: Writable>(
                lhs: impl Memory<Self>,
                rhs: impl Memory<Self>,
                output: impl Memory<Self, Access = A>,
                scratch: impl Memory<DecimalScratch<N, PAD>, Access = ReadWrite>,
            ) -> Result<(), DecimalError> {
                unsafe { binary::<$op, N, S, PAD, A>(lhs, rhs, output, scratch, Some(ArithmeticMode::Exact)) }
            }
            /// Context arithmetic through Memory, rounding the exact result once.
            /// # Safety
            /// The [`Self::exact_add_into`] memory/workspace contract applies.
            #[inline(always)]
            pub unsafe fn $context<const PAD: usize, A: Writable>(
                lhs: impl Memory<Self>,
                rhs: impl Memory<Self>,
                output: impl Memory<Self, Access = A>,
                scratch: impl Memory<DecimalScratch<N, PAD>, Access = ReadWrite>,
                context: &MathContext,
            ) -> Result<(), DecimalError> {
                unsafe {
                    binary::<$op, N, S, PAD, A>(
                        lhs,
                        rhs,
                        output,
                        scratch,
                        Some(ArithmeticMode::Context(
                            context.precision() as usize,
                            context.rounding(),
                        )),
                    )
                }
            }
            #[inline(always)]
            pub(crate) unsafe fn $default<A: Writable>(
                lhs: impl Memory<Self>,
                rhs: impl Memory<Self>,
                output: impl Memory<Self, Access = A>,
                scratch: impl Memory<DecimalScratch<N>, Access = ReadWrite>,
            ) -> Result<(), DecimalError> {
                unsafe { binary::<$op, N, S, 0, A>(lhs, rhs, output, scratch, None) }
            }
        }
        impl<const N: usize> crate::ops::BinaryOp<BigDecimal<N>> for crate::ops::$marker {
            type Scratch = DecimalScratch<N>;
            #[inline(always)]
            fn scalar(&self, lhs: BigDecimal<N>, rhs: BigDecimal<N>) -> Self::Output {
                <Self as crate::ops::BinaryOp<BigDecimal<N>>>::scalar_from_into(self, lhs, rhs)
            }
            #[inline(always)]
            unsafe fn scalar_with_scratch<M: Memory<Self::Scratch, Access = ReadWrite>>(
                &self,
                lhs: BigDecimal<N>,
                rhs: BigDecimal<N>,
                scratch: M,
            ) -> Self::Output {
                unsafe {
                    <Self as crate::ops::BinaryOp<BigDecimal<N>>>::scalar_from_into_with_scratch(
                        self, lhs, rhs, scratch,
                    )
                }
            }
            #[inline(always)]
            unsafe fn scalar_into<A: Writable>(
                &self,
                lhs: impl Memory<BigDecimal<N>>,
                rhs: impl Memory<BigDecimal<N>>,
                output: impl Memory<Self::Output, Access = A>,
                scratch: impl Memory<Self::Scratch, Access = ReadWrite>,
            ) {
                unsafe {
                    BigDecimal::<N>::$default(lhs, rhs, output, scratch).expect($error);
                }
            }
        }
    };
}
entry!(
    0,
    Add,
    exact_add_into,
    add_with_context_into,
    default_add_into,
    "decimal addition failed"
);
entry!(
    1,
    Sub,
    exact_sub_into,
    sub_with_context_into,
    default_sub_into,
    "decimal subtraction failed"
);
entry!(
    2,
    Mul,
    exact_mul_into,
    mul_with_context_into,
    default_mul_into,
    "decimal multiplication failed"
);
