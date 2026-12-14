//! Finite decimal row maxima and sums, shared by all owners.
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
    memory::Memory,
};

type Decimal<const N: usize> = BigDecimal<N>;
type Wide<const A: usize> = BigDecimal<A>;

#[clumsy_compute::kernel(plan)]
pub fn plan<const N: usize>(
    args: &ReduceArgs<Decimal<N>>,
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
    let rank = args.rank as usize;
    let kept = args.kept_rank as usize;
    output.generate(
        #[inline(always)]
        |mut index| {
            let mut base = 0;
            for axis in (0..kept).rev() {
                let dim = core::num::NonZeroUsize::new_unchecked(args.axes.get(axis) as usize).get();
                base += (index % dim) * args.axes.get(rank + axis) as usize;
                index /= dim;
            }
            let mut sum = Wide::<A>::ZERO;
            for element in 0..args.reduced_len as usize {
                let mut index = element;
                let mut at = base;
                for axis in (kept..rank).rev() {
                    let dim = core::num::NonZeroUsize::new_unchecked(args.axes.get(axis) as usize).get();
                    at += (index % dim) * args.axes.get(rank + axis) as usize;
                    index /= dim;
                }
                sum += widen::<N, A>(args.source.offset_elements(at));
            }
            finish::<N, A>(sum)
        },
    );
}
