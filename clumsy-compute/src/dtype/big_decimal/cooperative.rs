//! Full-group decimal arithmetic over a three-bank workspace.
//! Limb setup, alignment and arithmetic are cooperative. Decimal rounding and
//! normalization run once on lane zero after publication; status is broadcast to the group.
use super::arithmetic::{
    self,
    Words,
};
use super::{
    ArithmeticMode,
    BigDecimal,
    DecimalError,
    DecimalScale,
    DecimalScratch,
    MathContext,
    RoundingMode,
    Scale,
};
use crate::{
    big_integer::{
        UnsignedView,
        add_into,
        compare,
        mul_word_into,
        sub_into,
    },
    memory::{
        Memory,
        ReadWrite,
        RelativeOffset,
        Writable,
    },
    subgroup::{
        SubgroupValue,
        SubgroupWidth,
        Width,
    },
};
use core::{
    cmp::Ordering,
    mem::offset_of,
};

#[inline(always)]
fn uniform<T: Copy, const LANES: usize>(value: SubgroupValue<T, LANES>, mut result: T) -> T
where
    Width<LANES>: SubgroupWidth,
{
    // Internal callers prove full participation and a replicated value.
    value.for_each(
        #[inline(always)]
        |_, value| result = value,
    );
    result
}
#[inline(always)]
unsafe fn publish<const LANES: usize>()
where
    Width<LANES>: SubgroupWidth,
{
    unsafe {
        SubgroupValue::<_, LANES>::full_mask().sync();
    }
}
#[inline(always)]
unsafe fn first<const LANES: usize>(memory: impl Memory<u32>, len: usize) -> usize
where
    Width<LANES>: SubgroupWidth,
{
    let mut base = 0;
    while base < len {
        let values = SubgroupValue::<_, LANES>::from_fn(
            #[inline(always)]
            |lane| {
                let at = base + lane as usize;
                at < len && unsafe { memory.get(at) } != 0
            },
        );
        let bits = unsafe { values.ballot(SubgroupValue::full_mask()) };
        let bits = Width::<LANES>::mask_bits(uniform(bits, Width::<LANES>::mask_from_bits(0)));
        if bits != 0 {
            return base + bits.trailing_zeros() as usize;
        }
        base += LANES;
    }
    len
}
#[inline(always)]
unsafe fn clear<const LANES: usize>(memory: impl Memory<u32, Access = ReadWrite>, len: usize)
where
    Width<LANES>: SubgroupWidth,
{
    SubgroupValue::<u32, LANES>::lanes().for_each(
        #[inline(always)]
        |lane, _| {
            let mut at = lane as usize;
            while at < len {
                unsafe {
                    memory.set(at, 0u32);
                }
                at += LANES;
            }
        },
    );
    unsafe {
        publish::<LANES>();
    }
}
#[inline(always)]
unsafe fn decode<const N: usize, S: DecimalScale, const LANES: usize>(
    input: impl Memory<BigDecimal<N, S>>,
    output: impl Memory<u32, Access = ReadWrite>,
) -> (bool, S)
where
    Width<LANES>: SubgroupWidth,
{
    let scale = unsafe {
        input
            .cast::<S>()
            .get(RelativeOffset::Bytes(offset_of!(BigDecimal<N,S>,scale)))
    };
    let source = input.cast::<u32>();
    let negative = unsafe { source.get(N - 1) } >> 31 != 0;
    let first = if negative {
        unsafe { first::<LANES>(source, N) }
    } else {
        0
    };
    SubgroupValue::<u32, LANES>::lanes().for_each(
        #[inline(always)]
        |lane, _| {
            let mut at = lane as usize;
            while at < N {
                unsafe {
                    let value = source.get(at);
                    output.set(
                        at,
                        if !negative || at < first {
                            value
                        } else if at == first {
                            value.wrapping_neg()
                        } else {
                            !value
                        },
                    );
                }
                at += LANES;
            }
        },
    );
    unsafe {
        publish::<LANES>();
    }
    (negative, scale)
}
#[inline(always)]
unsafe fn owner<const LANES: usize>(f: impl Fn() -> Result<(), DecimalError>) -> Result<(), DecimalError>
where
    Width<LANES>: SubgroupWidth,
{
    unsafe {
        publish::<LANES>();
    }
    let status = SubgroupValue::<_, LANES>::from_fn(
        #[inline(always)]
        |lane| {
            if lane == 0 {
                match f() {
                    Ok(()) => 0,
                    Err(error) => u32::from(error.code()),
                }
            } else {
                0
            }
        },
    );
    let mut code = 0;
    // Only lane zero contributes; four ballots broadcast the small error enum
    // without payload shuffles or status words in numerical storage/padding.
    for bit in 0..DecimalError::STATUS_BITS {
        let mask = unsafe {
            status
                .map(
                    #[inline(always)]
                    |value| value & (1 << bit) != 0,
                )
                .ballot(SubgroupValue::full_mask())
        };
        if Width::<LANES>::mask_bits(uniform(mask, Width::<LANES>::mask_from_bits(0))) & 1 != 0 {
            code |= 1 << bit;
        }
    }
    unsafe {
        publish::<LANES>();
    }
    if code == 0 {
        Ok(())
    } else {
        Err(DecimalError::from_code(code).expect("unknown cooperative decimal status"))
    }
}
#[inline(always)]
unsafe fn power<const N: usize, const LANES: usize, M: Memory<u32, Access = ReadWrite>>(
    memory: &M,
    stride: usize,
    bank: &mut usize,
    free: &mut usize,
    mut places: usize,
) -> Result<(), DecimalError>
where
    Width<LANES>: SubgroupWidth,
{
    while places != 0 {
        let step = places.min(9);
        let carry = unsafe {
            mul_word_into::<LANES>(
                &UnsignedView::new(memory.offset_elements(*bank * stride).read_only(), 4 * N),
                10u32.pow(step as u32),
                &UnsignedView::new(memory.offset_elements(*free * stride), 4 * N),
            )
        };
        unsafe {
            publish::<LANES>();
        }
        if uniform(carry, 0) != 0 {
            return Err(DecimalError::CoefficientOverflow);
        }
        core::mem::swap(bank, free);
        places -= step;
    }
    Ok(())
}
#[inline(always)]
unsafe fn product<const N: usize, const LANES: usize>(memory: impl Memory<u32, Access = ReadWrite>, stride: usize)
where
    Width<LANES>: SubgroupWidth,
{
    // Inputs occupy only bank0[..N] and bank1[..N]. Fragment carries live in
    // bank0[N..3N]; provisional product in bank2[..2N]. Both were zeroed.
    let lhs = memory;
    let rhs = memory.offset_elements(stride);
    let low = memory.offset_elements(2 * stride);
    let high = memory.offset_elements(N);
    let mut base = 0;
    while base < 2 * N {
        SubgroupValue::<u32, LANES>::lanes().for_each(
            #[inline(always)]
            |lane, _| {
                let start = base + lane as usize * 4;
                let mut carry = 0u128;
                for offset in 0..4 {
                    let column = start + offset;
                    if column < 2 * N {
                        for i in column.saturating_sub(N - 1)..=column.min(N - 1) {
                            unsafe {
                                carry += (lhs.get(i) as u64 * rhs.get(column - i) as u64) as u128;
                            }
                        }
                        unsafe {
                            low.set(column, carry as u32);
                        }
                        carry >>= 32;
                    }
                }
                // K products per column imply carry <= K*(2^32-1), so at most
                // three U32 words suffice on supported 32/64-bit usize targets.
                for offset in 0..3 {
                    let at = start + 4 + offset;
                    if at < 2 * N {
                        unsafe {
                            high.set(at, carry as u32);
                        }
                        carry >>= 32;
                    }
                }
            },
        );
        base += 4 * LANES;
    }
    unsafe {
        publish::<LANES>();
    }
    // The right input is now dead; reuse its bank as the exact complete product.
    let carry = unsafe {
        add_into::<LANES>(
            &UnsignedView::new(low.read_only(), 2 * N),
            &UnsignedView::new(high.read_only(), 2 * N),
            &UnsignedView::new(rhs, 2 * N),
        )
    };
    assert_eq!(uniform(carry, 0), 0, "complete decimal product capacity");
    unsafe {
        publish::<LANES>();
    }
}

#[inline(always)]
unsafe fn binary<const OP: usize, const N: usize, S: DecimalScale, const LANES: usize, const PAD: usize, A: Writable>(
    lhs: impl Memory<BigDecimal<N, S>>,
    rhs: impl Memory<BigDecimal<N, S>>,
    output: impl Memory<BigDecimal<N, S>, Access = A>,
    scratch: impl Memory<DecimalScratch<N, PAD>, Access = ReadWrite>,
    mode: ArithmeticMode,
) -> Result<(), DecimalError>
where
    Width<LANES>: SubgroupWidth,
{
    const {
        assert!(OP <= 2 && N > 0);
    }
    let capacity = BigDecimal::<N>::coefficient_digits();
    if matches!(mode,ArithmeticMode::Context(p,_) if p==0 || p>=capacity) {
        return Err(DecimalError::InvalidPrecision);
    }
    let stride = DecimalScratch::<N, PAD>::BANK_LIMBS;
    let memory = scratch.cast::<u32>();
    unsafe {
        clear::<LANES>(memory, 3 * stride);
    }
    let bank = |index| memory.offset_elements(index * stride);
    let (mut negative, a_scale) = unsafe { decode::<N, S, LANES>(lhs, bank(0)) };
    let (mut right_negative, b_scale) = unsafe { decode::<N, S, LANES>(rhs, bank(1)) };
    let finish = #[inline(always)]
    |magnitude, probe, negative, scale, sticky, decrement| unsafe {
        owner::<LANES>(
            #[inline(always)]
            || {
                let value = Words::new(bank(magnitude), 4 * N);
                if decrement {
                    assert!(!value.one::<true>());
                }
                arithmetic::finish_into::<N, S, A, _>(
                    value,
                    Words::new(bank(probe), 4 * N),
                    negative,
                    scale,
                    mode,
                    sticky,
                    output,
                )
            },
        )
    };
    if OP == 2 {
        unsafe {
            product::<N, LANES>(memory, stride);
        }
        return finish(
            1,
            2,
            negative != right_negative,
            Scale::new(a_scale).add(b_scale),
            false,
            false,
        );
    }
    right_negative ^= OP == 1;
    let mut left = 0;
    let mut right = 1;
    let mut free = 2;
    let mut scale = Scale::new(a_scale);
    let mut right_scale = Scale::new(b_scale);
    if unsafe { first::<LANES>(bank(left).read_only(), N) } == N {
        return finish(right, free, right_negative, right_scale, false, false);
    }
    if unsafe { first::<LANES>(bank(right).read_only(), N) } == N {
        return finish(left, free, negative, scale, false, false);
    }
    if scale > right_scale {
        core::mem::swap(&mut left, &mut right);
        core::mem::swap(&mut negative, &mut right_negative);
        core::mem::swap(&mut scale, &mut right_scale);
    }
    let gap = right_scale.distance(scale);
    if gap.is_none_or(|gap| gap > 2 * capacity + 2) {
        if matches!(mode, ArithmeticMode::Exact) {
            return Err(DecimalError::CoefficientOverflow);
        }
        unsafe {
            power::<N, LANES, _>(&memory, stride, &mut left, &mut free, capacity + 2)?;
        }
        return finish(
            left,
            free,
            negative,
            scale.offset(capacity + 2, false),
            true,
            negative != right_negative,
        );
    }
    unsafe {
        power::<N, LANES, _>(&memory, stride, &mut left, &mut free, gap.unwrap())?;
    }
    let a = UnsignedView::new(bank(left).read_only(), 4 * N);
    let b = UnsignedView::new(bank(right).read_only(), 4 * N);
    let destination = UnsignedView::new(bank(free), 4 * N);
    if negative == right_negative {
        assert_eq!(uniform(unsafe { add_into::<LANES>(&a, &b, &destination) }, 0), 0);
    } else if uniform(unsafe { compare::<LANES>(&a, &b) }, Ordering::Equal) != Ordering::Less {
        let _ = unsafe { sub_into::<LANES>(&a, &b, &destination) };
    } else {
        let _ = unsafe { sub_into::<LANES>(&b, &a, &destination) };
        negative = right_negative;
    }
    finish(free, left, negative, right_scale, false, false)
}

macro_rules! entry {
    ($op:literal,$exact:ident,$context:ident) => {
        impl<const N: usize, S: DecimalScale> BigDecimal<N, S> {
            /// Exact cooperative field-wise arithmetic with the three-bank workspace.
            /// # Safety
            /// The [`Self::exact_add_into`] memory/non-overlap contract applies. One complete
            /// matching native group calls convergently with common views/configuration;
            /// CPU calls once for the whole logical group. Status is uniform and stores
            /// are published on return. Inputs may alias each other. Output is unchanged
            /// on error. Scratch may be dirty; physical padding does not widen arithmetic.
            /// Rounding/normalization runs once on lane zero after cooperative arithmetic.
            #[inline(always)]
            pub unsafe fn $exact<const LANES: usize, const PAD: usize, A: Writable>(
                lhs: impl Memory<Self>,
                rhs: impl Memory<Self>,
                output: impl Memory<Self, Access = A>,
                scratch: impl Memory<DecimalScratch<N, PAD>, Access = ReadWrite>,
            ) -> Result<(), DecimalError>
            where
                Width<LANES>: SubgroupWidth,
            {
                unsafe { binary::<$op, N, S, LANES, PAD, A>(lhs, rhs, output, scratch, ArithmeticMode::Exact) }
            }
            /// Cooperative arithmetic rounded once to the supplied context.
            /// # Safety
            /// The corresponding exact_*_cooperative_into contract applies.
            #[inline(always)]
            pub unsafe fn $context<const LANES: usize, const PAD: usize, A: Writable>(
                lhs: impl Memory<Self>,
                rhs: impl Memory<Self>,
                output: impl Memory<Self, Access = A>,
                scratch: impl Memory<DecimalScratch<N, PAD>, Access = ReadWrite>,
                context: &MathContext,
            ) -> Result<(), DecimalError>
            where
                Width<LANES>: SubgroupWidth,
            {
                unsafe {
                    binary::<$op, N, S, LANES, PAD, A>(
                        lhs,
                        rhs,
                        output,
                        scratch,
                        ArithmeticMode::Context(context.precision() as usize, context.rounding()),
                    )
                }
            }
        }
    };
}
entry!(0, exact_add_cooperative_into, add_with_context_cooperative_into);
entry!(1, exact_sub_cooperative_into, sub_with_context_cooperative_into);
entry!(2, exact_mul_cooperative_into, mul_with_context_cooperative_into);

impl<const N: usize, S: DecimalScale> BigDecimal<N, S> {
    /// Cooperative rescaling preserves the requested scale, including for zero.
    /// # Safety
    /// The cooperative arithmetic contract applies, with one input and uniform
    /// target scale/rounding. Scale reduction and rounding run on one owner.
    #[inline(always)]
    pub unsafe fn rescale_cooperative_into<const LANES: usize, const PAD: usize, A: Writable>(
        input: impl Memory<Self>,
        scale: S,
        rounding: RoundingMode,
        output: impl Memory<Self, Access = A>,
        scratch: impl Memory<DecimalScratch<N, PAD>, Access = ReadWrite>,
    ) -> Result<(), DecimalError>
    where
        Width<LANES>: SubgroupWidth,
    {
        let stride = DecimalScratch::<N, PAD>::BANK_LIMBS;
        let memory = scratch.cast::<u32>();
        unsafe {
            clear::<LANES>(memory, 3 * stride);
        }
        let (negative, old) = unsafe { decode::<N, S, LANES>(input, memory) };
        let zero = unsafe { first::<LANES>(memory.read_only(), N) } == N;
        let old = Scale::new(old);
        let new = Scale::new(scale);
        let mut magnitude = 0;
        let mut probe = 1;
        if !zero && new > old {
            let places = new.distance(old).ok_or(DecimalError::CoefficientOverflow)?;
            if places > Self::coefficient_digits() {
                return Err(DecimalError::CoefficientOverflow);
            }
            unsafe {
                power::<N, LANES, _>(&memory, stride, &mut magnitude, &mut probe, places)?;
            }
        }
        unsafe {
            owner::<LANES>(
                #[inline(always)]
                || {
                    arithmetic::rescale_finish_into::<N, S, A, _>(
                        Words::new(memory.offset_elements(magnitude * stride), 4 * N),
                        Words::new(memory.offset_elements(probe * stride), 4 * N),
                        negative,
                        if !zero && new < old { old.distance(new) } else { Some(0) },
                        scale,
                        rounding,
                        output,
                    )
                },
            )
        }
    }
}
