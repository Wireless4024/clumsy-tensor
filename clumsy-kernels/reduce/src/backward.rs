//! Row statistics and vector-Jacobian products for normalization, plus column
//! reductions for parameter gradients.
use crate::arguments::Kernel;
#[cfg(clumsy_host)]
use crate::row_execution;
use crate::row_execution::{
    Value,
    each_row,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    PlanResult,
};
use clumsy_compute::{
    Cast,
    CastImpl,
    FusedMulAdd,
    IeeeFloat,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    ops::{
        Rsqrt,
        UnaryOp,
        backward::row::{
            self,
            ScalarAlgebra,
        },
    },
    subgroup::ShuffleValue,
};
use core::ops::{
    Add,
    Div,
    Mul,
    Sub,
};
pub mod bf16;
pub mod extrema;
pub mod norm_weight;

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct SoftmaxGradArgs<T> {
    pub values: Global<T>,
    pub grad: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
}
/// Output is `[rows, 2]`: row mean (zero for RMS) and reciprocal stddev.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct NormStatsArgs<T, S = T> {
    pub source: Global<S>,
    pub output: Global<T, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
    pub eps: T,
}
/// Input-gradient output is `[rows, cols]`; parameter-gradient output is `[cols]`.
/// Parameter gradients do not read weight. All inputs are dense and immutable.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct NormGradArgs<T> {
    pub source: Global<T>,
    pub weight: Global<T>,
    pub grad: Global<T>,
    pub stats: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
}
pub trait RowBackwardKernel: clumsy_compute::Scalar + crate::arguments::sealed::Reduce {
    const SOFTMAX_BACKWARD: Kernel<SoftmaxGradArgs<Self>>;
    const RMS_STATS: Kernel<NormStatsArgs<Self>>;
    const LAYER_INPUT: Kernel<NormGradArgs<Self>>;
    const RMS_INPUT: Kernel<NormGradArgs<Self>>;
    const NORM_WEIGHT: Kernel<NormGradArgs<Self>>;
}
#[clumsy_compute::kernel(plan)]
fn admit_softmax<T>(a: &SoftmaxGradArgs<T>) -> Result<u64, LaunchError> {
    row_execution::admit(a.rows, a.cols)
}
#[clumsy_compute::kernel(plan)]
fn admit_stats<T, S>(a: &NormStatsArgs<T, S>) -> Result<u64, LaunchError> {
    row_execution::admit(a.rows, a.cols)
}
#[clumsy_compute::kernel(plan)]
fn admit_input<T>(a: &NormGradArgs<T>) -> Result<u64, LaunchError> {
    row_execution::admit(a.rows, a.cols)
}
#[clumsy_compute::kernel(plan)]
fn admit_weight<T>(a: &NormGradArgs<T>) -> Result<u64, LaunchError> {
    row_execution::admit(a.cols, a.rows)
}
#[clumsy_compute::kernel(plan)]
pub fn softmax_plan<T>(a: &SoftmaxGradArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    row_execution::plan(a.rows, context)
}
#[clumsy_compute::kernel(plan)]
pub fn stats_plan<T, S>(a: &NormStatsArgs<T, S>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    row_execution::plan(a.rows, context)
}
#[clumsy_compute::kernel(plan)]
pub fn input_plan<T>(a: &NormGradArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    row_execution::plan(a.rows, context)
}
#[clumsy_compute::kernel(plan)]
pub fn weight_plan<T>(a: &NormGradArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    row_execution::plan(a.cols, context)
}
/// # Safety
/// Values, grad and output cover rows*cols valid elements; output is disjoint.
/// GPU callers use softmax_plan's complete-subgroup launch geometry.
#[inline(always)]
pub unsafe fn softmax<T>(a: &impl SoftmaxGradArgsView<T>)
where
    T: IeeeFloat + MemoryValue + ShuffleValue + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
    Rsqrt: UnaryOp<T, Output = T>,
{
    let cols = a.cols() as usize;
    if cols == 0 {
        return;
    }
    each_row(
        a.rows() as usize,
        cols,
        #[inline(always)]
        || {
            #[inline(always)]
            move |index, row| {
                let at = index * cols;
                let sum = row.reduce(
                    Value::splat(()),
                    T::ZERO,
                    #[inline(always)]
                    |j, _| a.values().get(at + j) * a.grad().get(at + j),
                    #[inline(always)]
                    |a, b| a + b,
                );
                row.for_each(
                    sum,
                    #[inline(always)]
                    |j, sum| {
                        a.output().set(
                            at + j,
                            row::scalar(row::softmax(
                                &ScalarAlgebra::<T>::new(),
                                &a.values().get(at + j),
                                &a.grad().get(at + j),
                                &sum,
                            )),
                        );
                    },
                );
            }
        },
    );
}
/// # Safety
/// Source covers rows*cols, output covers 2*rows disjoint elements. cols is
/// nonzero for a nonempty row. Statistics use forward's recurrence with the
/// row owner's physical partition; rounding can differ from a workgroup forward.
/// GPU callers use stats_plan's complete-subgroup launch geometry.
#[inline(always)]
pub unsafe fn stats<T, S>(a: &impl NormStatsArgsView<T, S>, layer: bool)
where
    S: MemoryValue + CastImpl<T>,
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
    let cols = a.cols() as usize;
    if cols == 0 {
        return;
    }
    each_row(
        a.rows() as usize,
        cols,
        #[inline(always)]
        || {
            #[inline(always)]
            move |index, row| {
                let stats = crate::rows::statistics(
                    &row,
                    #[inline(always)]
                    |column| a.source().get(index * cols + column).conv::<T>(),
                    cols,
                    a.eps(),
                    layer,
                );
                stats
                    .map(
                        #[inline(always)]
                        |(mean, _)| mean,
                    )
                    .write_lane(a.output().offset_elements(2 * index), 0);
                stats
                    .map(
                        #[inline(always)]
                        |(_, inverse_std)| inverse_std,
                    )
                    .write_lane(a.output().offset_elements(2 * index + 1), 0);
            }
        },
    );
}
/// # Safety
/// Dense source/grad/output cover rows*cols, weight covers cols, stats covers
/// 2*rows from stats(). Output is disjoint; no input is modified.
/// GPU callers use input_plan's complete-subgroup launch geometry.
#[inline(always)]
pub unsafe fn input<T>(a: &impl NormGradArgsView<T>, layer: bool)
where
    T: IeeeFloat + MemoryValue + ShuffleValue + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
    f64: CastImpl<T>,
    Rsqrt: UnaryOp<T, Output = T>,
{
    let cols = a.cols() as usize;
    if cols == 0 {
        return;
    }
    let count = (cols as f64).conv::<T>();
    each_row(
        a.rows() as usize,
        cols,
        #[inline(always)]
        || {
            #[inline(always)]
            move |index, row| {
                let at = index * cols;
                let mean = a.stats().get(2 * index);
                let inverse_std = a.stats().get(2 * index + 1);
                let partial = row.fold(
                    Value::splat(()),
                    (T::ZERO, T::ZERO),
                    #[inline(always)]
                    |(sum, dot), j, _| {
                        let dxhat = a.grad().get(at + j) * a.weight().get(j);
                        let xhat = row::scalar(row::normalized(
                            &ScalarAlgebra::<T>::new(),
                            &a.source().get(at + j),
                            &mean,
                            &inverse_std,
                        ));
                        (if layer { sum + dxhat } else { sum }, dot + dxhat * xhat)
                    },
                );
                let sum = if layer {
                    row.combine(
                        partial.map(
                            #[inline(always)]
                            |p| p.0,
                        ),
                        #[inline(always)]
                        |a, b| a + b,
                    )
                } else {
                    Value::splat(T::ZERO)
                };
                let dot = row.combine(
                    partial.map(
                        #[inline(always)]
                        |p| p.1,
                    ),
                    #[inline(always)]
                    |a, b| a + b,
                );
                let projections = sum.zip(
                    dot,
                    #[inline(always)]
                    |sum, dot| (sum / count, dot / count),
                );
                row.for_each(
                    projections,
                    #[inline(always)]
                    |j, (average, projection)| {
                        let dxhat = a.grad().get(at + j) * a.weight().get(j);
                        let xhat = row::scalar(row::normalized(
                            &ScalarAlgebra::<T>::new(),
                            &a.source().get(at + j),
                            &mean,
                            &inverse_std,
                        ));
                        a.output().set(
                            at + j,
                            row::scalar(row::norm_input(
                                &ScalarAlgebra::<T>::new(),
                                &dxhat,
                                &average,
                                &xhat,
                                &projection,
                                &inverse_std,
                            )),
                        );
                    },
                );
            }
        },
    );
}
/// # Safety
/// Dense source/grad cover rows*cols, stats covers 2*rows; output covers cols
/// disjoint values. Weight is not read. Empty rows write positive-zero gradients.
/// GPU callers use weight_plan's complete-subgroup launch geometry.
#[inline(always)]
pub unsafe fn weight<T>(a: &impl NormGradArgsView<T>)
where
    T: IeeeFloat + MemoryValue + ShuffleValue + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
    Rsqrt: UnaryOp<T, Output = T>,
{
    if cfg!(any(clumsy_cuda, clumsy_hip)) {
        return norm_weight::tiled(a);
    }
    let cols = a.cols() as usize;
    each_row(
        cols,
        a.rows() as usize,
        #[inline(always)]
        || {
            #[inline(always)]
            move |j, extent| {
                let sum = extent.reduce(
                    Value::splat(()),
                    T::ZERO,
                    #[inline(always)]
                    |index, _| {
                        let mean = a.stats().get(2 * index);
                        let inverse_std = a.stats().get(2 * index + 1);
                        let xhat = row::scalar(row::normalized(
                            &ScalarAlgebra::<T>::new(),
                            &a.source().get(index * cols + j),
                            &mean,
                            &inverse_std,
                        ));
                        a.grad().get(index * cols + j) * xhat
                    },
                    #[inline(always)]
                    |a, b| a + b,
                );
                sum.write_lane(a.output().offset_elements(j), 0);
            }
        },
    );
}

macro_rules! softmax_exports {
    ($($name:ident=>$ty:ty),+)=>{paste::paste! {$(
        #[clumsy_compute::kernel(launch=softmax_plan, admit=admit_softmax, shader_workgroup=[32,1,1])]
        /// # Safety
        /// See softmax's dense VJP contract.
        pub unsafe fn [<clumsy_softmax_backward_ $name>](a:SoftmaxGradArgs<$ty>) {softmax(&a);}
    )+}};
}
softmax_exports!(f32=>f32,f64=>f64);

macro_rules! exports {
    ($($name:ident=>$ty:ty),+)=>{paste::paste! {$(
        #[clumsy_compute::kernel(launch=stats_plan, admit=admit_stats, shader_workgroup=[32,1,1])]
        /// # Safety
        /// See stats's disjoint row-statistics contract.
        pub unsafe fn [<clumsy_rmsnorm_stats_ $name>](a:NormStatsArgs<$ty>) {stats(&a,false);}
        #[clumsy_compute::kernel(launch=input_plan, admit=admit_input, shader_workgroup=[32,1,1])]
        /// # Safety
        /// See input's dense input-gradient contract.
        pub unsafe fn [<clumsy_layernorm_backward_ $name>](a:NormGradArgs<$ty>) {input(&a,true);}
        #[clumsy_compute::kernel(launch=input_plan, admit=admit_input, shader_workgroup=[32,1,1])]
        /// # Safety
        /// See input's dense input-gradient contract.
        pub unsafe fn [<clumsy_rmsnorm_backward_ $name>](a:NormGradArgs<$ty>) {input(&a,false);}
        #[clumsy_compute::kernel(launch=weight_plan, admit=admit_weight, shader_workgroup=[32,1,1])]
        /// # Safety
        /// See weight's column-gradient contract.
        pub unsafe fn [<clumsy_norm_weight_backward_ $name>](a:NormGradArgs<$ty>) {weight(&a);}
        impl RowBackwardKernel for $ty {
            const SOFTMAX_BACKWARD:Kernel<SoftmaxGradArgs<Self>>=[<clumsy_softmax_backward_ $name>]::TYPED;
            const RMS_STATS:Kernel<NormStatsArgs<Self>>=[<clumsy_rmsnorm_stats_ $name>]::TYPED;
            const LAYER_INPUT:Kernel<NormGradArgs<Self>>=[<clumsy_layernorm_backward_ $name>]::TYPED;
            const RMS_INPUT:Kernel<NormGradArgs<Self>>=[<clumsy_rmsnorm_backward_ $name>]::TYPED;
            const NORM_WEIGHT:Kernel<NormGradArgs<Self>>=[<clumsy_norm_weight_backward_ $name>]::TYPED;
        }
    )+}};
}
exports!(f32=>f32,f64=>f64);
