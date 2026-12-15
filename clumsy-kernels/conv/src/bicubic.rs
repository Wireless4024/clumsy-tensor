//! One separable antialiased cubic axis, shared by CPU/CUDA/HIP.
//! Coefficients and sparse transpose rows are prepared before payload execution.
//! ATen/Pillow numerical ancestry is recorded in THIRD_PARTY_NOTICES.md.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Contiguous,
    FusedMulAdd,
    RawTensor,
    element::{
        Dense4,
        Strides4,
    },
    launch::LaunchError,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
};

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct BicubicArgs<T, C> {
    pub source: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub offsets: Global<u64>,
    pub indices: Global<u64>,
    pub coefficients: Global<C>,
    pub len: u64,
    pub dims: [u64; 4],
    pub source_strides: [u64; 4],
    pub axis: u32,
    pub precision: u32,
}

pub trait BicubicValue: MemoryValue {
    type Coefficient: MemoryValue;
    type Accumulator: Copy;
    fn first(value: Self, weight: Self::Coefficient, precision: u32) -> Self::Accumulator;
    fn add(sum: Self::Accumulator, value: Self, weight: Self::Coefficient) -> Self::Accumulator;
    fn finish(sum: Self::Accumulator, precision: u32) -> Self;
    fn zero() -> Self;
}

macro_rules! floating {($($ty:ty),+) => {$ (
    impl BicubicValue for $ty {
        type Coefficient = Self;
        type Accumulator = Self;
        #[inline(always)] fn first(value: Self, weight: Self, _: u32) -> Self { value * weight }
        #[inline(always)] fn add(sum: Self, value: Self, weight: Self) -> Self {
            value.mul_add_full(weight, sum)
        }
        #[inline(always)] fn finish(sum: Self, _: u32) -> Self { sum }
        #[inline(always)] fn zero() -> Self { 0. }
    }
)+};}
floating!(f32, f64);
impl BicubicValue for u8 {
    type Coefficient = i16;
    type Accumulator = i32;
    #[inline(always)]
    fn first(value: Self, weight: i16, precision: u32) -> i32 {
        (1 << (precision - 1)) + i32::from(value) * i32::from(weight)
    }
    #[inline(always)]
    fn add(sum: i32, value: Self, weight: i16) -> i32 {
        sum + i32::from(value) * i32::from(weight)
    }
    #[inline(always)]
    fn finish(sum: i32, precision: u32) -> Self {
        (sum >> precision).clamp(0, 255) as u8
    }
    #[inline(always)]
    fn zero() -> Self {
        0
    }
}
/// Validate scalar metadata and return the logical work count.
pub fn axis_admit<T, C>(args: &BicubicArgs<T, C>) -> Result<u64, LaunchError> {
    if !(2..=3).contains(&args.axis) || args.precision > 22 {
        return Err(LaunchError::InvalidWork(
            "invalid bicubic axis or coefficient precision",
        ));
    }
    if args.len > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    if args.len != 0 && args.dims.contains(&0) {
        return Err(LaunchError::InvalidWork(
            "nonempty bicubic output needs positive extents",
        ));
    }
    Ok(args.len)
}
#[clumsy_compute::kernel(plan)]
pub fn axis_plan<T, C>(args: &BicubicArgs<T, C>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(axis_admit(args)?, context)
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`axis`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn axis_dispatch_checked<T: BicubicValue>(args: BicubicArgs<T, T::Coefficient>) -> Result<(), LaunchError>
where
    BicubicArgs<T, T::Coefficient>: clumsy_compute::Entry,
{
    crate::admission::dispatch(
        args,
        <BicubicArgs<T, T::Coefficient> as clumsy_compute::Entry>::KERNEL,
        axis_admit,
    )
}

/// # Safety
/// Axis is spatial (2 or 3), the output dimensions multiply to len and all offsets/indices fit usize.
/// Offsets contain dims[axis]+1 monotone values, delimiting initialized indices
/// and coefficients. Every selected index addresses the corresponding source
/// axis; other dimensions agree with source. Actual source strides include no
/// negative strides and their maximum address is readable. The output contains
/// len exclusive, initialized-after-write elements, disjoint from all inputs.
/// U8 coefficients have precision in 1..=22 and every row's absolute weighted
/// sum plus rounding bias fits I32. Floating precision is zero. Retain all
/// owners and access guards through submission/completion as Memory requires.
#[inline(always)]
pub unsafe fn axis<T: BicubicValue>(args: &impl BicubicArgsView<T, T::Coefficient>) {
    if args.len() == 0 || !(2..=3).contains(&args.axis()) {
        return;
    }
    let dims = args.dims();
    let dense = Dense4::new_unchecked([dims[1] as usize, dims[2] as usize, dims[3] as usize]);
    let strides = Strides4::new(args.source_strides().map(|s| s as usize));
    let selected = args.axis() as usize;
    RawTensor::new(args.output(), Contiguous::new(args.len() as usize)).generate(
        #[inline(always)]
        |index| {
            let mut coordinate = dense.unravel(index);
            let row = coordinate[selected];
            coordinate[selected] = 0;
            let base = strides.offset(coordinate);
            let start = args.offsets().get(row) as usize;
            let end = args.offsets().get(row + 1) as usize;
            if start == end {
                return T::zero();
            }
            let read = |tap: usize| {
                args.source()
                    .get(base + args.indices().get(tap) as usize * strides.get(selected))
            };
            let mut sum = T::first(read(start), args.coefficients().get(start), args.precision());
            for tap in start + 1..end {
                sum = T::add(sum, read(tap), args.coefficients().get(tap));
            }
            T::finish(sum, args.precision())
        },
    );
}
macro_rules! exports {($($name:ident => ($ty:ty, $coefficient:ty)),+) => {paste::paste! {$ (
    #[clumsy_compute::kernel(launch=axis_plan, admit=axis_admit, entry = ())]
    /// # Safety
    /// Arguments satisfy bicubic::axis's prepared sparse-row and memory contract.
    pub unsafe fn [<clumsy_resize_bicubic_axis_ $name>](args: BicubicArgs<$ty, $coefficient>) { axis(&args); }

)+
    #[cfg(test)]
    pub(crate) fn capabilities(rows: &mut std::vec::Vec<crate::capabilities::Row>) {
        $(
        rows.push(crate::capabilities::entry([<clumsy_resize_bicubic_axis_ $name>]::TYPED));
        )+
    }
}};}
exports!(f32 => (f32, f32), f64 => (f64, f64), u8 => (u8, i16));
