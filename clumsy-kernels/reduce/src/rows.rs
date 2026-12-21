//! Dense row softmax and normalization, with one shared one-pass Welford LayerNorm algorithm.
#[cfg(clumsy_host)]
use crate::arguments::NormArgs;
use crate::arguments::NormArgsView;
#[cfg(clumsy_host)]
use crate::arguments::RowArgs;
use crate::arguments::RowArgsView;
#[cfg(clumsy_host)]
use crate::row_execution;
use crate::row_execution::{
    Row,
    Value,
    each_row,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    PlanResult,
};
use clumsy_compute::{
    Cast,
    CastImpl,
    FusedMulAdd,
    IeeeFloat,
    memory::{
        Memory,
        MemoryValue,
    },
    ops::{
        Policy,
        Rsqrt,
        UnaryOp,
    },
    subgroup::ShuffleValue,
};
use core::ops::{
    Add,
    Div,
    Mul,
    Sub,
};
pub(crate) mod layer;
mod moments;
pub(crate) mod rms;
pub(crate) mod softmax;
#[cfg(clumsy_host)]
pub use layer::host_as as layernorm_as;
pub use softmax::Element as SoftmaxElement;

#[clumsy_compute::kernel(plan)]
pub fn row_plan<T>(args: &RowArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    softmax::stream_plan(args, &(), context)
}
#[clumsy_compute::kernel(plan)]
pub fn norm_plan<T, A>(args: &NormArgs<T, A>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    row_execution::plan(args.rows, context)
}

/// # Safety
/// Source/output cover rows*cols disjoint elements; launches satisfy row_plan.
/// CPU/CUDA/HIP execute ATen's vectorized streamed workgroup algorithm.
#[inline(always)]
pub unsafe fn softmax<T: SoftmaxElement + clumsy_compute::VectorElement<16>>(args: &impl RowArgsView<T>) {
    softmax::stream_forward(args);
}

/// # Safety
/// Source/output cover rows*cols disjoint elements; launches satisfy row_plan.
#[inline(always)]
pub(crate) unsafe fn maximum<T: IeeeFloat + MemoryValue + ShuffleValue + PartialOrd>(
    row: &Row,
    source: impl Memory<T>,
) -> Value<T> {
    row.reduce(
        Value::splat(()),
        T::NEG_INFINITY,
        #[inline(always)]
        |column, _| {
            let value = source.get(column);
            if value > T::NEG_INFINITY {
                value
            } else {
                T::NEG_INFINITY
            }
        },
        #[inline(always)]
        |a, b| if b > a { b } else { a },
    )
}

/// Shared forward/backward statistics: mean and reciprocal standard deviation.
/// LayerNorm uses one-pass Welford; RMS uses uncentered squares. Physical partitions may
/// differ between row and workgroup execution, while their recurrence is shared.
#[inline(always)]
pub(crate) unsafe fn statistics<T>(
    row: &Row,
    load: impl Fn(usize) -> T,
    cols: usize,
    eps: T,
    layer: bool,
) -> Value<(T, T)>
where
    T: IeeeFloat
        + PartialEq
        + MemoryValue
        + ShuffleValue
        + FusedMulAdd
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>,
    f64: CastImpl<T>,
    Rsqrt: UnaryOp<T, Output = T>,
{
    if layer {
        return moments::moments(row, load, cols).map(
            #[inline(always)]
            |(mean, variance)| (mean, Rsqrt(Policy::Full).scalar(variance + eps)),
        );
    }
    let count = (cols as f64).conv::<T>();
    let squares = row.reduce(
        Value::splat(()),
        T::ZERO,
        #[inline(always)]
        |column, _| {
            let value = load(column);
            value * value
        },
        #[inline(always)]
        |a, b| a + b,
    );
    squares.map(
        #[inline(always)]
        |squares| (T::ZERO, Rsqrt(Policy::Full).scalar(squares / count + eps)),
    )
}

/// # Safety
/// Source and output each cover `rows * cols` dense elements and are disjoint;
/// `weight` and `bias` cover `cols` elements. GPU launches satisfy norm_plan's
/// complete row-subgroup contract.
/// Output is `(x - mean) * rsqrt(variance + eps) * weight + bias`.
#[inline(always)]
pub unsafe fn layernorm<T>(args: &impl NormArgsView<T>)
where
    T: IeeeFloat
        + PartialEq
        + MemoryValue
        + ShuffleValue
        + FusedMulAdd
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>,
    f64: CastImpl<T>,
    Rsqrt: UnaryOp<T, Output = T>,
{
    normalize(args);
}

/// # Safety
/// Source and output each cover `rows * cols` dense elements and are disjoint;
/// `weight` covers `cols` elements; `bias` is not read. CUDA/HIP launches satisfy
/// rms::rms_plan. The shader uses one logical subgroup per workgroup.
/// Output is `x * rsqrt(mean(x * x) + eps) * weight`.
/// Working values use A; normalized values round to T before the affine multiply.
#[inline(always)]
pub unsafe fn rmsnorm<T, A>(args: &impl NormArgsView<T, A>)
where
    T: MemoryValue + clumsy_compute::VectorElement<16> + CastImpl<A>,
    A: IeeeFloat + MemoryValue + ShuffleValue + CastImpl<T> + Add<Output = A> + Mul<Output = A> + Div<Output = A>,
    f64: CastImpl<A>,
    Rsqrt: UnaryOp<A, Output = A>,
{
    if rms::rms_workgroup::<A>(args.cols()) {
        rms::rmsnorm::<_, _, false>(
            args.source(),
            args.weight(),
            args.output(),
            args.rows(),
            args.cols(),
            args.eps(),
        );
        return;
    }
    let (rows, cols) = (args.rows() as usize, args.cols() as usize);
    if rows == 0 || cols == 0 {
        return;
    }
    each_row(
        rows,
        cols,
        #[inline(always)]
        || {
            #[inline(always)]
            move |index, row| {
                let source = args.source().offset_elements(index * cols);
                let output = args.output().offset_elements(index * cols);
                let squares = row.reduce(
                    Value::splat(()),
                    A::ZERO,
                    #[inline(always)]
                    |column, _| {
                        let value = source.get(column).conv::<A>();
                        value * value
                    },
                    #[inline(always)]
                    |a, b| a + b,
                );
                let inverse = squares.map(
                    #[inline(always)]
                    |sum| Rsqrt(Policy::Full).scalar(sum / (cols as f64).conv::<A>() + args.eps()),
                );
                row.for_each(
                    inverse,
                    #[inline(always)]
                    |column, inverse| {
                        let normalized = (source.get(column).conv::<A>() * inverse).conv::<T>();
                        let weight = args.weight().get(column).conv::<A>();
                        output.set(column, (normalized.conv::<A>() * weight).conv::<T>());
                    },
                );
            }
        },
    );
}

#[inline(always)]
unsafe fn normalize<T>(args: &impl NormArgsView<T>)
where
    T: IeeeFloat
        + PartialEq
        + MemoryValue
        + ShuffleValue
        + FusedMulAdd
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>,
    f64: CastImpl<T>,
    Rsqrt: UnaryOp<T, Output = T>,
{
    let (rows, cols) = (args.rows() as usize, args.cols() as usize);
    if rows == 0 || cols == 0 {
        return;
    }
    each_row(
        rows,
        cols,
        #[inline(always)]
        || {
            #[inline(always)]
            move |index, row| {
                let source = args.source().offset_elements(index * cols);
                let output = args.output().offset_elements(index * cols);
                let stats = statistics(
                    &row,
                    #[inline(always)]
                    |column| source.get(column),
                    cols,
                    args.eps(),
                    true,
                );
                row.for_each(
                    stats,
                    #[inline(always)]
                    |column, (mean, inverse_std)| {
                        let value = source.get(column);
                        let centred = value - mean;
                        let normalized = centred * inverse_std;
                        let weight = args.weight().get(column);
                        let value = normalized.mul_add_full(weight, args.bias().get(column));
                        output.set(column, value);
                    },
                );
            }
        },
    );
}
