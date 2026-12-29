//! Joint coefficient evaluation. Euler-Maclaurin terms and their exponential
//! prefixes follow the same Johansson equations as the scalar special owner.
//! Each requested coefficient retains its own remainder and rounding decision.
use super::super::arithmetic::{
    RoundingScratch,
    sign,
};
use super::*;
use crate::memory::{
    Memory,
    ReadWrite,
};
use core::mem::{
    offset_of,
    size_of,
};

/// One coefficient's caller-owned special-function working storage. A is the
/// working coefficient width, not the result width. Registered DECIMAL128 and
/// DECIMAL512 use A=15 and A=33 respectively. Allocate end+1 entries, including
/// unrequested lower orders needed by polynomial recurrences. Decimal transfers
/// read and write coefficient/scale fields separately; certification reuses dead
/// fields as raw arithmetic banks, initializing each word before reading it.
#[repr(C)]
pub struct DecimalCoefficientScratch<const A: usize> {
    values: [Bounds<A>; 5],
    done: u64,
}
const SUM: usize = 0;
const RISING: usize = 1;
const EXPONENTIAL: usize = 2;
const INTEGRAL: usize = 3;
const RESULT: usize = 4;
struct Workspace<const A: usize, M> {
    memory: M,
}
impl<const A: usize, M: Memory<DecimalCoefficientScratch<A>, Access = ReadWrite>> Workspace<A, M> {
    fn entry(&self, n: usize) -> M {
        self.memory.offset_elements(n)
    }
    fn slot(&self, n: usize, slot: usize) -> M::Rebind<Bounds<A>> {
        unsafe {
            self.entry(n)
                .offset_bytes(offset_of!(DecimalCoefficientScratch<A>, values))
                .cast::<Bounds<A>>()
                .offset_elements(slot)
        }
    }
    fn endpoint(&self, n: usize, slot: usize, upper: bool) -> impl Memory<Work<A>, Access = ReadWrite> {
        unsafe {
            self.slot(n, slot)
                .offset_bytes(if upper {
                    offset_of!(Bounds<A>, hi)
                } else {
                    offset_of!(Bounds<A>, lo)
                })
                .cast()
        }
    }
    fn rounding(&self, n: usize) -> RoundingScratch<impl Memory<u32, Access = ReadWrite>> {
        // These three adjacent bounds are dead after enclosure evaluation. Use
        // raw U32 banks, not DecimalScratch (which is larger and 16-byte aligned).
        const {
            assert!(3 * (2 * A + 1) * size_of::<u32>() <= 3 * size_of::<Bounds<A>>());
        }
        RoundingScratch::new(self.slot(n, RISING).cast::<u32>(), 2 * A + 1)
    }
    fn staged<const N: usize>(&self, n: usize) -> impl Memory<BigDecimal<N>, Access = ReadWrite> {
        const {
            assert!(size_of::<BigDecimal<N>>() <= size_of::<Bounds<A>>());
        }
        self.slot(n, RESULT).cast()
    }
    fn get(&self, n: usize, slot: usize) -> Bounds<A> {
        fn load<const A: usize>(m: impl Memory<Work<A>>) -> Work<A> {
            unsafe {
                Work::from_parts(
                    m.offset_bytes(offset_of!(Work<A>, coefficient))
                        .cast::<BigInteger<A>>()
                        .load(),
                    m.offset_bytes(offset_of!(Work<A>, scale)).cast::<i64>().load(),
                )
            }
        }
        let m = self.slot(n, slot);
        unsafe {
            Bounds {
                lo: load(m.offset_bytes(offset_of!(Bounds<A>, lo)).cast()),
                hi: load(m.offset_bytes(offset_of!(Bounds<A>, hi)).cast()),
            }
        }
    }
    fn set(&self, n: usize, slot: usize, value: Bounds<A>) {
        fn store<const A: usize>(m: impl Memory<Work<A>, Access = ReadWrite>, value: Work<A>) {
            unsafe {
                m.offset_bytes(offset_of!(Work<A>, coefficient))
                    .cast::<BigInteger<A>>()
                    .store(value.coefficient);
                m.offset_bytes(offset_of!(Work<A>, scale))
                    .cast::<i64>()
                    .store(value.scale);
            }
        }
        let m = self.slot(n, slot);
        unsafe {
            store(m.offset_bytes(offset_of!(Bounds<A>, lo)).cast(), value.lo);
            store(m.offset_bytes(offset_of!(Bounds<A>, hi)).cast(), value.hi);
        }
    }
    fn done(&self, n: usize) -> bool {
        unsafe {
            self.entry(n)
                .offset_bytes(offset_of!(DecimalCoefficientScratch<A>, done))
                .cast::<u64>()
                .load::<u64>()
                != 0
        }
    }
    fn finish(&self, n: usize, value: Bounds<A>) {
        self.set(n, RESULT, value);
        unsafe {
            self.entry(n)
                .offset_bytes(offset_of!(DecimalCoefficientScratch<A>, done))
                .cast::<u64>()
                .store(1u64);
        }
    }
    fn clear(&self, end: usize) {
        #[rustc_unroll(never)]
        for n in 0..=end {
            #[rustc_unroll(never)]
            for slot in 0..5 {
                #[rustc_unroll(never)]
                for upper in [false, true] {
                    let m = self.endpoint(n, slot, upper);
                    #[rustc_unroll(never)]
                    for at in 0..A {
                        unsafe {
                            m.cast::<u32>().set(at, 0u32);
                        }
                    }
                    unsafe {
                        m.offset_bytes(offset_of!(Work<A>, scale)).cast::<i64>().store(0i64);
                    }
                }
            }
            unsafe {
                self.entry(n)
                    .offset_bytes(offset_of!(DecimalCoefficientScratch<A>, done))
                    .cast::<u64>()
                    .store(0u64);
            }
        }
    }
}

#[inline(never)]
fn log_gamma_prefix<const A: usize, M: Memory<DecimalCoefficientScratch<A>, Access = ReadWrite>>(
    x: Work<A>,
    first: usize,
    end: usize,
    d: &Directed,
    coefficients: &mut impl Coefficients<A>,
    w: &Workspace<A, M>,
) -> Result<(), DecimalError> {
    let one = Bounds::int(1);
    let half = Bounds::point(Work::from_parts(BigInteger::from(5), 1));
    let exact_zero = x == Work::ONE || x == Work::TWO;
    if first == 0 && exact_zero {
        w.finish(0, Bounds::int(0));
    }
    let mut logarithms = LogarithmCache::new(d);
    let mut y = Bounds::point(x);
    let target = integer::<A>(i64::from(d.down.precision() + end as u32) / 2 + 24);
    #[rustc_unroll(never)]
    while y.lo < target {
        if first == 0 && !exact_zero {
            w.set(0, RISING, w.get(0, RISING).add(y.log(&mut logarithms)?, d)?);
        }
        let inverse = one.div(y, d)?;
        let mut power = one;
        #[rustc_unroll(never)]
        for n in 1..=end {
            power = power.mul(inverse, d)?;
            if n >= first {
                let term = power.div(Bounds::int(n as i64), d)?;
                let term = if n & 1 == 0 { term.neg()? } else { term };
                w.set(n, RISING, w.get(n, RISING).add(term, d)?);
            }
        }
        y = y.add(one, d)?;
    }
    let inverse = one.div(y, d)?;
    let square = inverse.mul(inverse, d)?;
    if first == 0 && !exact_zero {
        let tau = Bounds {
            lo: Work::tau(&d.down)?,
            hi: Work::tau(&d.up)?,
        };
        w.set(
            0,
            SUM,
            y.sub(half, d)?
                .mul(y.log(&mut logarithms)?, d)?
                .sub(y, d)?
                .add(tau.log(&mut logarithms)?.mul(half, d)?, d)?,
        );
    }
    if first <= 1 && end >= 1 {
        w.set(1, SUM, y.log(&mut logarithms)?.sub(inverse.mul(half, d)?, d)?);
    }
    let mut previous = inverse;
    #[rustc_unroll(never)]
    for n in 2..=end {
        let power = previous.mul(inverse, d)?;
        if n >= first {
            let sum = previous
                .div(Bounds::int((n * (n - 1)) as i64), d)?
                .add(power.div(Bounds::int(2 * n as i64), d)?, d)?;
            w.set(n, SUM, if n & 1 != 0 { sum.neg()? } else { sum });
        }
        previous = power;
    }
    let mut power = inverse;
    let mut factor = one;
    #[rustc_unroll(never)]
    for k in 1..=coefficients.capacity() {
        let mut term = coefficients.get(k, d)?.mul(factor, d)?.mul(power, d)?;
        let mut complete = true;
        #[rustc_unroll(never)]
        for n in 0..=end {
            if n >= first && !w.done(n) {
                let error = term.magnitude()?;
                let sum = w.get(n, SUM);
                let corrected = sum.sub(w.get(n, RISING), d)?;
                if stirling_stops(corrected, error, d)? {
                    w.finish(n, corrected.widen(error, d)?);
                } else {
                    w.set(n, SUM, sum.add(term, d)?);
                    complete = false;
                }
            }
            if n < end {
                term = term
                    .mul(inverse, d)?
                    .mul(Bounds::int((2 * k + n - 1) as i64), d)?
                    .div(Bounds::int(n as i64 + 1), d)?
                    .neg()?;
            }
        }
        if complete {
            return Ok(());
        }
        power = power.mul(square, d)?;
        factor = factor
            .mul(Bounds::int(2 * k as i64 - 1), d)?
            .mul(Bounds::int(2 * k as i64), d)?;
    }
    Err(DecimalError::RoundingUncertain)
}

#[inline(never)]
fn zeta_prefix<const A: usize, M: Memory<DecimalCoefficientScratch<A>, Access = ReadWrite>>(
    s: Work<A>,
    first: usize,
    end: usize,
    deflated: bool,
    d: &Directed,
    coefficients: &mut impl Coefficients<A>,
    w: &Workspace<A, M>,
) -> Result<(), DecimalError> {
    if end == 0
        && let Some(value) = zeta_without_series(s, deflated, d)?
    {
        w.finish(0, value);
        return Ok(());
    }
    let q = i64::from(d.down.precision() + end as u32) + 24;
    let divisor = Bounds::int(q);
    let one = Bounds::int(1);
    let mut logarithms = LogarithmCache::new(d);
    let logq = logarithms.logarithm(integer(q))?;
    let negative_log = logq.neg()?;
    let base = logq.mul(Bounds::point(s), d)?.neg()?.exp(d)?;
    let delta = Bounds::point(s).sub(one, d)?;
    let mut exponential = base;
    let mut raw_integral = if deflated {
        Bounds::int(0)
    } else {
        base.mul(divisor, d)?.div(delta, d)?
    };
    let mut pole_moment = negative_log;
    #[rustc_unroll(never)]
    for n in 0..=end {
        w.set(n, EXPONENTIAL, exponential);
        if n >= first {
            let integral = if !deflated {
                raw_integral
            } else if s == Work::ONE {
                pole_moment.div(Bounds::int(n as i64 + 1), d)?
            } else {
                deflated_integral(delta, logq, n as u32, d)?
            };
            w.set(n, SUM, integral.add(exponential.div(Bounds::int(2), d)?, d)?);
        }
        if n < end {
            exponential = exponential.mul(negative_log, d)?.div(Bounds::int(n as i64 + 1), d)?;
            if !deflated {
                raw_integral = exponential.mul(divisor, d)?.sub(raw_integral, d)?.div(delta, d)?;
            }
            pole_moment = pole_moment.mul(negative_log, d)?.div(Bounds::int(n as i64 + 1), d)?;
        }
    }
    #[rustc_unroll(never)]
    for k in 1..q {
        let logarithm = logarithms.logarithm(integer(k))?;
        let negative = logarithm.neg()?;
        let mut term = logarithm.mul(Bounds::point(s), d)?.neg()?.exp(d)?;
        #[rustc_unroll(never)]
        for n in 0..=end {
            if n >= first {
                w.set(n, SUM, w.get(n, SUM).add(term, d)?);
            }
            if n < end {
                term = term.mul(negative, d)?.div(Bounds::int(n as i64 + 1), d)?;
            }
        }
    }
    w.set(0, RISING, one);
    if first == 0 && s == Work::ZERO {
        w.finish(
            0,
            Bounds::point(Work::from_parts(BigInteger::from(if deflated { 5 } else { -5 }), 1)),
        );
    }
    #[rustc_unroll(never)]
    for k in 1..=coefficients.capacity() {
        let bernoulli = coefficients.get(k, d)?;
        #[rustc_unroll(never)]
        for r in [2 * k - 2, 2 * k - 1] {
            let factor = Bounds::point(s).add(Bounds::int(r as i64), d)?;
            #[rustc_unroll(never)]
            for n in (0..=end.min(r + 1)).rev() {
                let previous = if n == 0 { Bounds::int(0) } else { w.get(n - 1, RISING) };
                w.set(
                    n,
                    RISING,
                    w.get(n, RISING).mul(factor, d)?.add(previous, d)?.div(divisor, d)?,
                );
            }
            if r & 1 == 0 {
                for n in first..=end {
                    if !w.done(n) {
                        let mut term = Bounds::int(0);
                        for j in 0..=n {
                            term = term.add(w.get(n - j, RISING).mul(w.get(j, EXPONENTIAL), d)?, d)?;
                        }
                        let correction = bernoulli.mul(term, d)?;
                        let sum = w.get(n, SUM);
                        if n == 0 && acceptable(sum, correction.magnitude()?, d)? {
                            w.finish(
                                n,
                                zeta_limits(sum.widen(correction.magnitude()?, d)?, s, n, deflated, d)?,
                            );
                        } else {
                            w.set(n, SUM, sum.add(correction, d)?);
                        }
                    }
                }
            }
        }
        let b = Bounds::point(s).add(Bounds::int(2 * k as i64 - 1), d)?;
        let mut logpower = one;
        let mut integral = one.div(b, d)?;
        w.set(0, INTEGRAL, integral);
        for n in 1..=end {
            logpower = logpower.mul(logq, d)?.div(Bounds::int(n as i64), d)?;
            integral = logpower.add(integral, d)?.div(b, d)?;
            w.set(n, INTEGRAL, integral);
        }
        let mut complete = true;
        #[rustc_unroll(never)]
        for n in first..=end {
            if !w.done(n) {
                let mut error = w.get(n, RISING).mul(w.get(0, INTEGRAL), d)?.hi;
                for j in 1..=n {
                    error = error.add_with_context(w.get(n - j, RISING).mul(w.get(j, INTEGRAL), d)?.hi, &d.up)?;
                }
                error = error
                    .mul_with_context(bernoulli.magnitude()?, &d.up)?
                    .mul_with_context(base.hi, &d.up)?
                    .mul_with_context(integer(q), &d.up)?;
                let sum = w.get(n, SUM);
                if acceptable(sum, error, d)? {
                    w.finish(n, zeta_limits(sum.widen(error, d)?, s, n, deflated, d)?);
                } else {
                    complete = false;
                }
            }
        }
        if complete {
            return Ok(());
        }
    }
    Err(DecimalError::RoundingUncertain)
}

#[inline(never)]
unsafe fn evaluate_prefix<const N: usize, const A: usize>(
    input: BigDecimal<N>,
    first: u32,
    end: u32,
    deflated: Option<bool>,
    context: &MathContext,
    output: impl Memory<BigDecimal<N>, Access = ReadWrite>,
    stride: usize,
    scratch: impl Memory<DecimalCoefficientScratch<A>, Access = ReadWrite>,
) -> Result<(), DecimalError> {
    if first > end || end > MAX_SPECIAL_ORDER {
        return Err(DecimalError::InvalidOrder);
    }
    if context.precision() > BigDecimal::<N>::max_precision() {
        return Err(DecimalError::InvalidPrecision);
    }
    let first = first as usize;
    let end = end as usize;
    let w = Workspace { memory: scratch };
    let input_sign = unsafe { sign(&raw const input) };
    if input_sign.is_lt() || (deflated.is_none() && input_sign.is_eq()) {
        return Err(DecimalError::Domain);
    }
    let one = unsafe {
        w.rounding(0)
            .compare(&raw const input, &BigDecimal::<N>::ONE as *const _)
            .is_eq()
    };
    if deflated == Some(false) && one {
        return Err(DecimalError::DivisionByZero);
    }
    let exact_zero = if deflated.is_none() {
        one || unsafe {
            w.rounding(0)
                .compare(&raw const input, &BigDecimal::<N>::TWO as *const _)
                .is_eq()
        }
    } else {
        input_sign.is_eq()
    };
    super::super::certify::with_precision(context, Work::<A>::max_precision(), 20, |precision| {
        let d = Directed::new(precision)?;
        let mut coefficients = Cached;
        <Cached as Coefficients<A>>::prepare(&mut coefficients, precision)?;
        w.clear(end);
        let bounds = if let Some(deflated) = deflated {
            zeta_prefix(input.widen::<A>(), first, end, deflated, &d, &mut coefficients, &w)
        } else {
            log_gamma_prefix(input.widen::<A>(), first, end, &d, &mut coefficients, &w)
        };
        match bounds {
            Ok(()) => {
                let mut complete = true;
                #[rustc_unroll(never)]
                for n in first..=end {
                    let rounding = w.rounding(n);
                    let lower = w.endpoint(n, RESULT, false);
                    let upper = w.endpoint(n, RESULT, true);
                    let lo = w.endpoint(n, SUM, false);
                    let hi = w.endpoint(n, SUM, true);
                    let exact = n == 0 && exact_zero;
                    let rounded = if exact {
                        unsafe {
                            rounding.round(lower, None, context, lo)?;
                        }
                        true
                    } else {
                        if context.rounding() == RoundingMode::Unnecessary {
                            let nearest = MathContext::new(context.precision(), RoundingMode::HalfEven)?;
                            unsafe {
                                rounding.round(lower, None, &nearest, lo)?;
                                rounding.round(upper, None, &nearest, hi)?;
                                if rounding.compare(lo, hi).is_eq()
                                    && (rounding.compare(lo, lower).is_lt() || rounding.compare(lo, upper).is_gt())
                                {
                                    return Err(DecimalError::Inexact);
                                }
                            }
                            false
                        } else {
                            unsafe {
                                if sign(lower).is_gt() || sign(upper).is_lt() {
                                    rounding.round(lower, Some(true), context, lo)?;
                                    rounding.round(upper, Some(false), context, hi)?;
                                    rounding.compare(lo, hi).is_eq()
                                } else {
                                    false
                                }
                            }
                        }
                    };
                    // Original endpoints remain live until certification succeeds.
                    // Stage the native-width fields here; publication cannot fail.
                    if rounded {
                        unsafe {
                            rounding.narrow_then_round_into::<N, A>(lo, context, w.staged::<N>(n))?;
                        }
                    } else {
                        complete = false;
                    }
                }
                if complete {
                    #[rustc_unroll(never)]
                    for n in first..=end {
                        let value = w.staged::<N>(n);
                        let destination = output.offset_elements((n - first) * stride);
                        #[rustc_unroll(never)]
                        for at in 0..N {
                            unsafe {
                                destination.cast::<u32>().set(at, value.cast::<u32>().get(at));
                            }
                        }
                        unsafe {
                            destination
                                .offset_bytes(offset_of!(BigDecimal<N>, scale))
                                .cast::<i32>()
                                .store(
                                    value
                                        .offset_bytes(offset_of!(BigDecimal<N>, scale))
                                        .cast::<i32>()
                                        .load::<i32>(),
                                );
                        }
                    }
                    return Ok(Some(()));
                }
            }
            Err(DecimalError::RoundingUncertain) => {}
            Err(error) => return Err(error),
        }
        Ok(None)
    })
}

macro_rules! registered {
    ($n:literal, $_e:literal, $_c:literal, $a:literal, $_tag:ident) => {
        impl BigDecimal<$n> {
            /// Joint normalized log-Gamma coefficients first..=end, with independently
            /// certified context rounding. No output is written on returned errors.
            /// # Safety
            /// Scratch covers end+1 exclusive aligned DecimalCoefficientScratch<$a>
            /// entries and may be dirty/uninitialized. Output covers end-first+1 values
            /// spaced by nonzero stride, disjoint from scratch. All offsets fit usize;
            /// Memory field alignment rules apply. No collective participation is needed.
            pub unsafe fn log_gamma_coefficients_into(
                self,
                first: u32,
                end: u32,
                context: &MathContext,
                output: impl Memory<Self, Access = ReadWrite>,
                stride: usize,
                scratch: impl Memory<DecimalCoefficientScratch<$a>, Access = ReadWrite>,
            ) -> Result<(), DecimalError> {
                unsafe { evaluate_prefix::<$n, $a>(self, first, end, None, context, output, stride, scratch) }
            }
            /// Joint normalized zeta coefficients; deflated includes the regular pole.
            /// # Safety
            /// The log_gamma_coefficients_into output/scratch/stride contract applies.
            pub unsafe fn zeta_coefficients_into(
                self,
                first: u32,
                end: u32,
                deflated: bool,
                context: &MathContext,
                output: impl Memory<Self, Access = ReadWrite>,
                stride: usize,
                scratch: impl Memory<DecimalCoefficientScratch<$a>, Access = ReadWrite>,
            ) -> Result<(), DecimalError> {
                unsafe { evaluate_prefix::<$n, $a>(self, first, end, Some(deflated), context, output, stride, scratch) }
            }
        }
    };
}
crate::registered_decimal_widths!(registered);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scratch_certification_matches_value_path() {
        fn check<const N: usize, const A: usize>() {
            let mut storage = core::mem::MaybeUninit::<DecimalCoefficientScratch<A>>::uninit();
            unsafe {
                core::ptr::write_bytes(
                    storage.as_mut_ptr().cast::<u8>(),
                    0xa5,
                    size_of::<DecimalCoefficientScratch<A>>(),
                );
            }
            let w = Workspace {
                memory: storage.as_mut_ptr(),
            };
            w.clear(0);
            let values = [
                Work::<A>::ZERO,
                Work::from_parts(BigInteger::from(1250), 3),
                Work::from_parts(BigInteger::from(-1250), 3),
                Work::from_parts(BigInteger::MAX, 0),
                Work::from_parts(BigInteger::MIN, 0),
                Work::from_parts(BigInteger::ONE, i64::MAX),
                Work::from_parts(BigInteger::ONE, i64::MIN),
                Work::from_parts(BigInteger::ONE, i64::from(i32::MIN) - 1),
                Work::from_parts(BigInteger::ONE, i64::from(i32::MAX) + 1),
            ];
            for mode in [
                RoundingMode::HalfEven,
                RoundingMode::HalfUp,
                RoundingMode::HalfDown,
                RoundingMode::TowardZero,
                RoundingMode::AwayFromZero,
                RoundingMode::TowardPositive,
                RoundingMode::TowardNegative,
                RoundingMode::Unnecessary,
            ] {
                let context = MathContext::new(2, mode).unwrap();
                for value in values {
                    for inward in [None, Some(true), Some(false)] {
                        w.set(0, RESULT, Bounds::point(value));
                        let expected = if let Some(lower) = inward {
                            inward_round(value, lower, &context)
                        } else {
                            value.round(&context)
                        };
                        let actual = unsafe {
                            w.rounding(0).round(
                                w.endpoint(0, RESULT, false),
                                inward,
                                &context,
                                w.endpoint(0, SUM, false),
                            )
                        };
                        assert_eq!(
                            actual,
                            expected.map(|_| ()),
                            "width={A}, value={value:?}, mode={mode:?}, inward={inward:?}"
                        );
                        if let Ok(expected) = expected {
                            let actual = w.get(0, SUM).lo;
                            assert_eq!(
                                (actual.coefficient(), actual.scale()),
                                (expected.coefficient(), expected.scale())
                            );
                            let expected = expected.narrow_then_round::<N>(&context);
                            unsafe {
                                w.staged::<N>(0).store(BigDecimal::<N>::TWO);
                                let actual = w.rounding(0).narrow_then_round_into::<N, A>(
                                    w.endpoint(0, SUM, false),
                                    &context,
                                    w.staged::<N>(0),
                                );
                                assert_eq!(actual, expected.map(|_| ()));
                                let actual = w.staged::<N>(0).load::<BigDecimal<N>>();
                                let expected = expected.unwrap_or(BigDecimal::<N>::TWO);
                                assert_eq!(
                                    (actual.coefficient(), actual.scale()),
                                    (expected.coefficient(), expected.scale())
                                );
                            }
                        }
                    }
                }
            }
        }
        check::<3, 15>();
        check::<15, 33>();
    }
}
