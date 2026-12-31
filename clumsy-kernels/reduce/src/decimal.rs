//! Finite decimal extrema and sums over logical reduction buckets.
//! Sums use an explicitly wider coefficient accumulator.
//! Accumulation rounds half-even at its context; output rounds once to its own context.
//! This finite guard precision does not promise an exact sum for arbitrary scales.
use crate::arguments::{
    ReduceArgs,
    RowArgs,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::{
    BigDecimal,
    Contiguous,
    RawTensor,
    memory::{
        Global,
        Memory,
    },
};

type Decimal<const N: usize> = BigDecimal<N>;
type Wide<const A: usize> = BigDecimal<A>;

#[clumsy_compute::kernel(plan)]
pub fn plan<const N: usize, O>(
    args: &ReduceArgs<Decimal<N>, O>,
    _: &(),
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(args.len, 128, 1, context)
}

#[clumsy_compute::kernel(plan)]
pub fn row_max_plan<const N: usize>(
    args: &RowArgs<Decimal<N>>,
    _: &(),
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(if args.cols == 0 { 0 } else { args.rows }, 128, 1, context)
}

/// Finite decimal row maxima, seeded from data rather than an IEEE infinity.
/// # Safety
/// Source covers rows*cols dense values and the disjoint output covers rows values.
#[inline(always)]
pub unsafe fn row_max<const N: usize>(args: &RowArgs<Decimal<N>>) {
    let (rows, cols) = (args.rows as usize, args.cols as usize);
    if rows == 0 || cols == 0 {
        return;
    }
    RawTensor::new(args.output, Contiguous::new(rows)).generate(
        #[inline(always)]
        |row| {
            let source = args.source.offset_elements(row * cols);
            let mut maximum = source.load::<Decimal<N>>();
            for column in 1..cols {
                maximum = maximum.max(source.get(column));
            }
            maximum
        },
    );
}

#[inline(always)]
unsafe fn widen<const N: usize, const A: usize>(source: impl Memory<Decimal<N>>) -> Wide<A> {
    let (coefficient, scale) = BigDecimal::<N>::load_widened_parts::<A>(source);
    Wide::<A>::from_parts(coefficient, scale)
}

#[inline(always)]
fn finish<const N: usize, const A: usize>(sum: Wide<A>) -> Decimal<N> {
    let wide = BigDecimal::<A, i64>::from_parts(sum.coefficient(), i64::from(sum.scale()));
    wide.round_then_narrow::<N>().expect("decimal sum result out of range")
}

/// # Safety
/// The same initialized, disjoint storage and checked metadata as sum::map.
/// Each scalar worker owns a complete output bucket; no lane collectives.
#[inline(always)]
pub unsafe fn map<const N: usize, const A: usize>(args: &ReduceArgs<Decimal<N>>) {
    if args.len == 0 {
        return;
    }
    let output = RawTensor::new(args.output, Contiguous::new(args.len as usize));
    if args.reduced_len == 0 {
        output.fill(Decimal::<N>::ZERO);
        return;
    }
    output.generate(
        #[inline(always)]
        |index| {
            let mut sum = Wide::<A>::ZERO;
            for source in bucket(args, index) {
                sum += widen::<N, A>(source);
            }
            finish::<N, A>(sum)
        },
    );
}

// PreparedReduce groups retained axes before reduced axes. Decode the base
// once per output and walk its inputs in logical order, including stride zero.
unsafe fn bucket<T, O>(args: &ReduceArgs<T, O>, index: usize) -> impl Iterator<Item = Global<T>> + '_ {
    let rank = args.rank as usize;
    let kept = args.kept_rank as usize;
    let offset = move |mut index: usize, axes: core::ops::Range<usize>| {
        let mut at = 0;
        for axis in axes.rev() {
            let dim = core::num::NonZeroUsize::new_unchecked(args.axes.get(axis) as usize).get();
            at += (index % dim) * args.axes.get(rank + axis) as usize;
            index /= dim;
        }
        at
    };
    let base = offset(index, 0..kept);
    (0..args.reduced_len as usize).map(move |i| args.source.offset_elements(base + offset(i, kept..rank)))
}

// Seed from data, not an infinity. Only strict improvements replace the
// winner, so the first logical index wins even for equal values of different scales.
unsafe fn winner<const N: usize, O>(
    args: &ReduceArgs<Decimal<N>, O>,
    index: usize,
    maximum: bool,
) -> (usize, Decimal<N>) {
    bucket(args, index)
        .map(|p| p.load::<Decimal<N>>())
        .enumerate()
        .reduce(|best, next| {
            let better = if maximum { next.1 > best.1 } else { next.1 < best.1 };
            if better { next } else { best }
        })
        .expect("decimal extrema require a nonempty bucket")
}

/// # Safety
/// As for `map`, with nonempty buckets whenever there is an output.
pub(crate) unsafe fn values<const N: usize>(args: &ReduceArgs<Decimal<N>>, maximum: bool) {
    RawTensor::new(args.output, Contiguous::new(args.len as usize)).generate(|i| winner(args, i, maximum).1);
}

/// # Safety
/// As for `map`, with `len` disjoint U32 outputs and `reduced_len` fitting U32.
pub(crate) unsafe fn indices<const N: usize>(args: &ReduceArgs<Decimal<N>, u32>, maximum: bool) {
    let output = RawTensor::new(args.output, Contiguous::new(args.len as usize));
    if args.reduced_len == 0 {
        output.fill(0);
    } else {
        output.generate(|i| winner(args, i, maximum).0 as u32);
    }
}
