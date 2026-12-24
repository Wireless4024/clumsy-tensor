//! Unweighted class-index loss over dense rows. The index maximum is ignored.
//! Uses shifted log-sum-exp; invalid raw labels never dereference logits.
//! <https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html>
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
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    IeeeFloat,
    Scalar,
    VectorElement,
    execution,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    ops::{
        Exp,
        Log,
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

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ClassArgs<I> {
    pub labels: Global<I>,
    pub output: Global<u64, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
}
/// logits: rows*cols, labels: rows, grad: rows in backward only. Forward output
/// covers rows; backward output covers rows*cols. All output storage is disjoint.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct CrossEntropyArgs<T, I> {
    pub logits: Global<T>,
    pub labels: Global<I>,
    pub grad: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
}
pub trait ClassIndex: Scalar + MemoryValue {
    fn masked(self) -> bool;
    fn class(self, cols: u64) -> Option<usize>;
}
pub trait ClassKernel: ClassIndex {
    const VALIDATE: Kernel<ClassArgs<Self>>;
}
pub trait CrossEntropyKernel<I: ClassIndex>: Scalar {
    const FORWARD: Kernel<CrossEntropyArgs<Self, I>>;
    const BACKWARD: Kernel<CrossEntropyArgs<Self, I>>;
}
macro_rules! indices {($($ty:ty),+)=>{$(impl ClassIndex for $ty {
    #[inline(always)] fn masked(self)->bool {self==<$ty>::MAX}
    #[inline(always)] fn class(self,cols:u64)->Option<usize> {if !self.masked() && (self as u64)<cols {Some(self as usize)} else {None}}
})+};}
indices!(u8, u16, u32);
impl ClassIndex for clumsy_compute::U24 {
    #[inline(always)]
    fn masked(self) -> bool {
        self.get() == Self::MAX
    }
    #[inline(always)]
    fn class(self, cols: u64) -> Option<usize> {
        if !self.masked() && (self.get() as u64) < cols {
            Some(self.get() as usize)
        } else {
            None
        }
    }
}
impl ClassIndex for i64 {
    #[inline(always)]
    fn masked(self) -> bool {
        self == Self::MAX
    }
    #[inline(always)]
    fn class(self, cols: u64) -> Option<usize> {
        if !self.masked() && self >= 0 && (self as u64) < cols {
            Some(self as usize)
        } else {
            None
        }
    }
}
#[clumsy_compute::kernel(plan)]
fn admit_validation<I>(a: &ClassArgs<I>) -> Result<u64, LaunchError> {
    // One invocation publishes the status even when there are no labels.
    if a.rows > i32::MAX as u64 {
        return Err(LaunchError::InvalidWork("too many class labels"));
    }
    Ok(1)
}
#[clumsy_compute::kernel(plan)]
fn admit_loss<T, I>(a: &CrossEntropyArgs<T, I>) -> Result<u64, LaunchError> {
    row_execution::admit(a.rows, a.cols)
}
#[clumsy_compute::kernel(plan)]
pub fn validate_plan<I>(_: &ClassArgs<I>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(1, 1, 1, context)
}
const BACKWARD_WORKGROUP_SIZE: usize = 1024;
// Leave short scans on their subgroup tree; a wide row gives every workgroup worker
// at least sixteen columns across which to amortize the two shared reductions.
const BACKWARD_WORKGROUP_MIN_COLS: u64 = 16 * BACKWARD_WORKGROUP_SIZE as u64;
#[inline(always)]
fn workgroup_backward_enabled<T>(cols: u64) -> bool {
    size_of::<T>() == 4 && cols >= BACKWARD_WORKGROUP_MIN_COLS
}
#[clumsy_compute::kernel(plan)]
pub fn backward_plan<T, I>(a: &CrossEntropyArgs<T, I>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    use clumsy_compute::launch::{
        LaunchConfig,
        LaunchDecision,
    };
    if !workgroup_backward_enabled::<T>(a.cols) {
        return row_execution::plan(a.rows, context);
    }
    if a.rows == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let gpu = context.gpu;
    gpu.lanes()?;
    let workgroup_size = BACKWARD_WORKGROUP_SIZE as u32;
    let config = LaunchConfig {
        workgroup_count: [a.rows.min(u64::from(gpu.max_grid(0, workgroup_size))) as u32, 1, 1],
        workgroup_size: [workgroup_size, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: a.rows,
    }))
}
const WORKGROUP_MIN_COLS: u64 = 4096;
#[inline(always)]
fn workgroup_size_for<T>(cols: u64) -> usize {
    if size_of::<T>() == 4 && cols > 4096 { 1024 } else { 256 }
}
#[clumsy_compute::kernel(plan)]
pub fn forward_plan<T, I>(a: &CrossEntropyArgs<T, I>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let g = context.gpu;
    use clumsy_compute::launch::{
        LaunchConfig,
        LaunchDecision,
    };
    if a.cols < WORKGROUP_MIN_COLS {
        return row_execution::plan(a.rows, context);
    }
    if a.rows == 0 {
        return Ok(LaunchDecision::Skip);
    }
    g.lanes()?;
    let workgroup_size = workgroup_size_for::<T>(a.cols) as u32;
    let grid = a.rows.min(u64::from(g.max_grid(0, workgroup_size)));
    let config = LaunchConfig {
        workgroup_count: [grid as u32, 1, 1],
        workgroup_size: [workgroup_size, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: a.rows,
    }))
}
/// # Safety
/// labels covers rows; output covers one disjoint U64. Zero means valid, otherwise
/// the first invalid logical row plus one. No device assertion or host payload copy.
#[inline(always)]
pub unsafe fn validate<I: ClassIndex>(a: &impl ClassArgsView<I>) {
    if execution::global_id_x() != 0 {
        return;
    }
    let mut invalid = clumsy_compute::KernelStatus::<u64>::SUCCESS;
    for row in 0..a.rows() as usize {
        let label = a.labels().get(row);
        if !label.masked() && label.class(a.cols()).is_none() {
            invalid = clumsy_compute::KernelStatus::invalid_position(row as u64);
            break;
        }
    }
    invalid.publish(&a.output());
}
/// # Safety
/// Dense immutable logits/labels and disjoint per-row output satisfy the packet
/// extents. grad is unused. Raw bad labels produce NaN; safe callers validate.
/// CPU executes the same wide workgroup algorithm as CUDA/HIP's forward_plan.
/// A shader has one fixed 32-lane workgroup, so the subgroup tree owns every
/// row regardless of width, in both forward and backward.
#[inline(always)]
pub unsafe fn forward<T, I>(a: &impl CrossEntropyArgsView<T, I>)
where
    I: ClassIndex,
    T: IeeeFloat + MemoryValue + ShuffleValue + VectorElement<16> + PartialOrd + Add<Output = T> + Sub<Output = T>,
    Exp: UnaryOp<T, Output = T>,
    Log: UnaryOp<T, Output = T>,
{
    if !cfg!(clumsy_spirv) && a.cols() >= WORKGROUP_MIN_COLS {
        if workgroup_size_for::<T>(a.cols()) == 1024 {
            workgroup_forward::<T, I, 1024>(a);
        } else {
            workgroup_forward::<T, I, 256>(a);
        }
        return;
    }
    let cols = a.cols() as usize;
    each_row(
        a.rows() as usize,
        cols,
        #[inline(always)]
        || {
            #[inline(always)]
            move |index, row| {
                let label = a.labels().get(index);
                let value = if let Some(target) = label.class(a.cols()) {
                    let x = a.logits().offset_elements(index * cols);
                    let maximum = crate::rows::maximum(&row, x);
                    let sum = row.reduce(
                        maximum,
                        T::ZERO,
                        #[inline(always)]
                        |j, maximum| Exp.scalar(x.get(j) - maximum),
                        #[inline(always)]
                        |a, b| a + b,
                    );
                    maximum.zip(
                        sum,
                        #[inline(always)]
                        |maximum, sum| (maximum - x.get(target)) + Log.scalar(sum),
                    )
                } else {
                    Value::splat(if label.masked() { T::ZERO } else { T::NAN })
                };
                value.write_lane(a.output().offset_elements(index), 0);
            }
        },
    );
}
#[inline(always)]
unsafe fn workgroup_forward<T, I, const WIDTH: usize>(a: &impl CrossEntropyArgsView<T, I>)
where
    I: ClassIndex,
    T: IeeeFloat + MemoryValue + ShuffleValue + VectorElement<16> + PartialOrd + Add<Output = T> + Sub<Output = T>,
    Exp: UnaryOp<T, Output = T>,
    Log: UnaryOp<T, Output = T>,
{
    use crate::row_execution::phased::{
        Workgroup,
        each_strided_workgroup,
        reduce,
    };
    use clumsy_compute::{
        Simd128,
        memory::MemoryInfo,
    };
    let cols = a.cols() as usize;
    // Every row origin and its complete packets must retain 16-byte alignment.
    let packet = size_of::<T>() == 4 && cols.is_multiple_of(4) && a.logits().is_aligned_by(16);
    each_strided_workgroup(
        a.rows() as usize,
        #[inline(always)]
        |row| {
            // The immutable row label makes this branch uniform across the whole workgroup.
            let mut workers = Workgroup::<_, WIDTH>::new((T::NEG_INFINITY, T::ZERO));
            let label = a.labels().get(row);
            if let Some(target) = label.class(a.cols()) {
                let source = a.logits().offset_elements(row * cols);
                workers.phase::<WIDTH>(
                    #[inline(always)]
                    |work_item, (maximum, _)| {
                        let work_item = work_item.index as usize;
                        if packet {
                            let mut col = work_item * 4;
                            while col < cols {
                                let values = source.offset_elements(col).load::<Simd128<T>>().into_buffer();
                                for &value in values.as_ref() {
                                    if value > *maximum {
                                        *maximum = value;
                                    }
                                }
                                col += WIDTH * 4;
                            }
                        } else {
                            let mut col = work_item;
                            while col < cols {
                                let value = source.get(col);
                                if value > *maximum {
                                    *maximum = value;
                                }
                                col += WIDTH;
                            }
                        }
                    },
                );
                reduce(
                    &mut workers,
                    WIDTH,
                    T::NEG_INFINITY,
                    |(maximum, _)| *maximum,
                    #[inline(always)]
                    |a, b| if b > a { b } else { a },
                    |(maximum, _), value| *maximum = value,
                );
                workers.phase::<WIDTH>(
                    #[inline(always)]
                    |work_item, (maximum, sum)| {
                        let work_item = work_item.index as usize;
                        if packet {
                            let mut col = work_item * 4;
                            while col < cols {
                                let values = source.offset_elements(col).load::<Simd128<T>>().into_buffer();
                                for &value in values.as_ref() {
                                    *sum = *sum + Exp.scalar(value - *maximum);
                                }
                                col += WIDTH * 4;
                            }
                        } else {
                            let mut col = work_item;
                            while col < cols {
                                *sum = *sum + Exp.scalar(source.get(col) - *maximum);
                                col += WIDTH;
                            }
                        }
                    },
                );
                reduce(
                    &mut workers,
                    WIDTH,
                    T::ZERO,
                    |(_, sum)| *sum,
                    #[inline(always)]
                    |a, b| a + b,
                    |(_, sum), value| *sum = value,
                );
                workers.phase::<WIDTH>(
                    #[inline(always)]
                    |work_item, (maximum, sum)| {
                        if work_item.index == 0 {
                            let value = (*maximum - source.get(target)) + Log.scalar(*sum);
                            a.output().set(row, value);
                        }
                    },
                );
            } else {
                workers.phase::<WIDTH>(
                    #[inline(always)]
                    |work_item, _| {
                        if work_item.index == 0 {
                            a.output().set(row, if label.masked() { T::ZERO } else { T::NAN });
                        }
                    },
                );
            }
        },
    );
}
/// # Safety
/// Dense inputs satisfy packet extents; grad is one cotangent per row. Output
/// covers rows*cols disjoint elements. No label gradient or batch reduction.
/// CUDA/HIP callers use backward_plan. Wide F32 rows share their three scalar scans
/// across a workgroup; other rows retain the subgroup tree. CPU evaluates the same
/// selected partition and reduction grouping. The scalar expression and
/// exponential policy are unchanged by the ownership choice.
#[inline(always)]
pub unsafe fn backward<T, I>(a: &impl CrossEntropyArgsView<T, I>)
where
    I: ClassIndex,
    T: IeeeFloat
        + MemoryValue
        + ShuffleValue
        + PartialOrd
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>,
    Exp: UnaryOp<T, Output = T>,
{
    if !cfg!(clumsy_spirv) && workgroup_backward_enabled::<T>(a.cols()) {
        workgroup_backward::<T, I, BACKWARD_WORKGROUP_SIZE>(a);
        return;
    }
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
                let x = a.logits().offset_elements(index * cols);
                let out = a.output().offset_elements(index * cols);
                let label = a.labels().get(index);
                if let Some(target) = label.class(a.cols()) {
                    let maximum = crate::rows::maximum(&row, x);
                    let sum = row.reduce(
                        maximum,
                        T::ZERO,
                        #[inline(always)]
                        |j, maximum| Exp.scalar(x.get(j) - maximum),
                        #[inline(always)]
                        |a, b| a + b,
                    );
                    let grad = a.grad().get(index);
                    row.for_each(
                        maximum.zip(
                            sum,
                            #[inline(always)]
                            |m, s| (m, s),
                        ),
                        #[inline(always)]
                        |j, (maximum, sum)| {
                            let p = Exp.scalar(x.get(j) - maximum) / sum;
                            out.set(j, (p - if j == target { T::ONE } else { T::ZERO }) * grad);
                        },
                    );
                } else {
                    row.for_each(
                        Value::splat(()),
                        #[inline(always)]
                        |j, _| out.set(j, if label.masked() { T::ZERO } else { T::NAN }),
                    );
                }
            }
        },
    );
}
#[inline(always)]
unsafe fn workgroup_backward<T, I, const WIDTH: usize>(a: &impl CrossEntropyArgsView<T, I>)
where
    I: ClassIndex,
    T: IeeeFloat
        + MemoryValue
        + ShuffleValue
        + PartialOrd
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>,
    Exp: UnaryOp<T, Output = T>,
{
    use crate::row_execution::phased::{
        Workgroup,
        each_strided_workgroup,
        reduce,
    };
    let cols = a.cols() as usize;
    each_strided_workgroup(
        a.rows() as usize,
        #[inline(always)]
        |row| {
            let mut workers = Workgroup::<_, WIDTH>::new((T::NEG_INFINITY, T::ZERO));
            let label = a.labels().get(row);
            let output = a.output().offset_elements(row * cols);
            // Immutable row labels make this branch uniform across the workgroup.
            if let Some(target) = label.class(a.cols()) {
                let source = a.logits().offset_elements(row * cols);
                workers.phase::<WIDTH>(
                    #[inline(always)]
                    |work_item, (maximum, _)| {
                        let mut col = work_item.index as usize;
                        while col < cols {
                            let value = source.get(col);
                            if value > *maximum {
                                *maximum = value;
                            }
                            col += WIDTH;
                        }
                    },
                );
                reduce(
                    &mut workers,
                    WIDTH,
                    T::NEG_INFINITY,
                    |(maximum, _)| *maximum,
                    #[inline(always)]
                    |a, b| if b > a { b } else { a },
                    |(maximum, _), value| *maximum = value,
                );
                workers.phase::<WIDTH>(
                    #[inline(always)]
                    |work_item, (maximum, sum)| {
                        let mut col = work_item.index as usize;
                        while col < cols {
                            *sum = *sum + Exp.scalar(source.get(col) - *maximum);
                            col += WIDTH;
                        }
                    },
                );
                reduce(
                    &mut workers,
                    WIDTH,
                    T::ZERO,
                    |(_, sum)| *sum,
                    #[inline(always)]
                    |a, b| a + b,
                    |(_, sum), value| *sum = value,
                );
                let grad = a.grad().get(row);
                workers.phase::<WIDTH>(
                    #[inline(always)]
                    |work_item, (maximum, sum)| {
                        let mut col = work_item.index as usize;
                        while col < cols {
                            let probability = Exp.scalar(source.get(col) - *maximum) / *sum;
                            output.set(col, (probability - if col == target { T::ONE } else { T::ZERO }) * grad);
                            col += WIDTH;
                        }
                    },
                );
            } else {
                workers.phase::<WIDTH>(
                    #[inline(always)]
                    |work_item, _| {
                        let value = if label.masked() { T::ZERO } else { T::NAN };
                        let mut col = work_item.index as usize;
                        while col < cols {
                            output.set(col, value);
                            col += WIDTH;
                        }
                    },
                );
            }
        },
    );
}
macro_rules! exports {
    ($($name:ident=>$ty:ty),+)=>{paste::paste! {$(
        #[clumsy_compute::kernel(launch=validate_plan, admit=admit_validation, shader_workgroup=[1,1,1])]
        /// # Safety
        /// See validate's dense class-index/status contract.
        pub unsafe fn [<clumsy_class_validate_ $name>](a:ClassArgs<$ty>) {validate(&a);}
        impl ClassKernel for $ty {const VALIDATE:Kernel<ClassArgs<Self>>=[<clumsy_class_validate_ $name>]::TYPED;}
        values!($name,$ty,f32,f32);
        values!($name,$ty,f64,f64);
    )+}};
}
macro_rules! values {
    ($index:ident,$I:ty,$value:ident,$T:ty)=>{paste::paste! {
        #[clumsy_compute::kernel(launch=forward_plan, admit=admit_loss, shader_workgroup=[32,1,1])]
        /// # Safety
        /// See forward's dense logits/labels contract.
        pub unsafe fn [<clumsy_cross_entropy_ $index _ $value>](a:CrossEntropyArgs<$T,$I>) {forward(&a);}
        #[clumsy_compute::kernel(launch=backward_plan, admit=admit_loss, shader_workgroup=[32,1,1])]
        /// # Safety
        /// See backward's dense per-row cotangent contract.
        pub unsafe fn [<clumsy_cross_entropy_backward_ $index _ $value>](a:CrossEntropyArgs<$T,$I>) {backward(&a);}
        impl CrossEntropyKernel<$I> for $T {
            const FORWARD:Kernel<CrossEntropyArgs<Self,$I>>=[<clumsy_cross_entropy_ $index _ $value>]::TYPED;
            const BACKWARD:Kernel<CrossEntropyArgs<Self,$I>>=[<clumsy_cross_entropy_backward_ $index _ $value>]::TYPED;
        }
    }};
}
exports!(u8=>u8,u16=>u16,u32=>u32,i64=>i64);
exports!(u24=>clumsy_compute::U24);
