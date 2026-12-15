//! Patch copies and overlap sums. One output owner per job, with no scatter atomics.
use crate::arguments::ConvValue;
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Contiguous,
    RawTensor,
    element::{
        Dense4,
        Strides4,
        window::Axis,
    },
    launch::LaunchError,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
};

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ColumnsArgs<T> {
    pub source: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub channels: u64,
    pub image_size: [u64; 2],
    pub grid: [u64; 2],
    pub kernel: [u64; 2],
    pub stride: [u64; 2],
    pub dilation: [u64; 2],
    pub padding_before: [u64; 2],
    pub source_strides: [u64; 4],
}
/// Reuse convolution's accumulation type and final conversion, without multiplying
/// patch values by an artificial unit weight. Fold visits taps in logical order.
pub trait ColumnValue: ConvValue {
    fn add(sum: Self::Accumulator, value: Self) -> Self::Accumulator;
}
macro_rules! ordinary {($($ty:ty),+) => {$(impl ColumnValue for $ty {#[inline(always)] fn add(sum:Self,value:Self)->Self {sum+value}})+};}
ordinary!(f32, f64);
macro_rules! integers {($($ty:ty),+) => {$(impl ColumnValue for $ty {#[inline(always)] fn add(sum:Self,value:Self)->Self {sum.wrapping_add(value)}})+};}
integers!(u8, u16, u32, i64);
macro_rules! narrow {($($ty:ty),+) => {$(impl ColumnValue for $ty {#[inline(always)] fn add(sum:f32,value:Self)->f32 {sum+value.to_f32()}})+};}
narrow!(clumsy_compute::F16, clumsy_compute::BF16);
/// Select patch extraction for a columns packet.
pub struct Unfold;
/// Select overlap accumulation for a columns packet.
pub struct Fold;
fn check<T>(args: &ColumnsArgs<T>) -> Result<(), LaunchError> {
    if !crate::admission::valid_window(args.kernel, args.stride, args.dilation) {
        return Err(LaunchError::InvalidWork(
            "patch kernels, strides and dilations must be positive",
        ));
    }
    args.kernel[0]
        .checked_mul(args.kernel[1])
        .ok_or(LaunchError::ArithmeticOverflow)?;
    args.grid[0]
        .checked_mul(args.grid[1])
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if args.len > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    Ok(())
}
/// Validate scalar metadata and return the logical work count.
pub fn unfold_admit<T>(args: &ColumnsArgs<T>) -> Result<u64, LaunchError> {
    check(args)?;
    if args.len != 0 && (args.channels == 0 || args.grid.contains(&0)) {
        return Err(LaunchError::InvalidWork("nonempty columns need channels and windows"));
    }
    Ok(args.len)
}
#[clumsy_compute::kernel(plan)]
pub fn unfold_plan<T>(args: &ColumnsArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(unfold_admit(args)?, context)
}
/// Validate scalar metadata and return the logical work count.
pub fn fold_admit<T>(args: &ColumnsArgs<T>) -> Result<u64, LaunchError> {
    check(args)?;
    if args.len != 0 && (args.channels == 0 || args.image_size.contains(&0)) {
        return Err(LaunchError::InvalidWork(
            "nonempty fold needs channels and image extents",
        ));
    }
    Ok(args.len)
}
#[clumsy_compute::kernel(plan)]
pub fn fold_plan<T>(args: &ColumnsArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(fold_admit(args)?, context)
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`unfold`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn unfold_dispatch_checked<T: ColumnValue>(args: ColumnsArgs<T>) -> Result<(), LaunchError>
where
    ColumnsArgs<T>: clumsy_compute::Entry<Unfold>,
{
    crate::admission::dispatch(
        args,
        <ColumnsArgs<T> as clumsy_compute::Entry<Unfold>>::KERNEL,
        unfold_admit,
    )
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`fold`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn fold_dispatch_checked<T: ColumnValue>(args: ColumnsArgs<T>) -> Result<(), LaunchError>
where
    ColumnsArgs<T>: clumsy_compute::Entry<Fold>,
{
    crate::admission::dispatch(
        args,
        <ColumnsArgs<T> as clumsy_compute::Entry<Fold>>::KERNEL,
        fold_admit,
    )
}

/// # Safety
/// PreparedColumns::unfold1d/unfold2d checked extents, coordinates and strides hold
/// and fit usize. Source is readable at selected NCHW addresses, with its origin
/// already applied. Output is disjoint/exclusive and writable for len=N*C*KH*KW*GH*GW
/// values, arranged `[N,C*KH*KW,GH*GW]`. GPU addresses have T's scalar alignment; CPU
/// Memory may be unaligned. Retain allocations/native owners through completion
/// and access guards through submission. GPU Y/Z axes are one. Empty output
/// accesses no pointer; structurally padded samples write positive zero.
#[inline(always)]
pub unsafe fn unfold<T: ColumnValue>(args: &impl ColumnsArgsView<T>) {
    if args.len() == 0 {
        return;
    }
    let out = RawTensor::new(args.output(), Contiguous::new(args.len() as usize));
    let image = args.image_size();
    if image.contains(&0) {
        out.fill(T::finish(T::zero()));
        return;
    }
    let grid = args.grid();
    let kernel = args.kernel();
    let ss = Strides4::new(args.source_strides().map(|s| s as usize));
    let stride = args.stride();
    let dilation = args.dilation();
    let pad = args.padding_before();
    let axes = core::array::from_fn::<_, 2, _>(|a| {
        Axis::new_unchecked(stride[a] as usize, dilation[a] as usize, pad[a] as usize)
    });
    let windows = (grid[0] * grid[1]) as usize;
    let kw = core::num::NonZeroUsize::new_unchecked(kernel[1] as usize).get();
    let area = (kernel[0] * kernel[1]) as usize;
    let gw = core::num::NonZeroUsize::new_unchecked(grid[1] as usize).get();
    let dense = Dense4::new_unchecked([args.channels() as usize, area, windows]);
    out.generate(
        #[inline(always)]
        |index| {
            let [b, c, tap, window] = dense.unravel(index);
            let (Some(y), Some(x)) = (
                axes[0].source_of(window / gw, tap / kw, image[0] as usize),
                axes[1].source_of(window % gw, tap % kw, image[1] as usize),
            ) else {
                return T::finish(T::zero());
            };
            args.source().get(ss.offset([b, c, y, x]))
        },
    );
}
/// # Safety
/// PreparedColumns::fold1d/fold2d's checked shape, grid and coordinate contract
/// holds and fits usize. Source `[N,C*KH*KW,GH*GW]` uses the first three source_strides;
/// output is exclusive/disjoint and writable for len=N*C*H*W dense values. Origins,
/// scalar GPU alignment and allocation/owner/guard lifetimes match unfold's contract.
/// GPU Y/Z axes are one. Empty output reads nothing; zero windows initialize all
/// nonempty outputs to positive zero. Overlaps sum, without averaging or atomics.
#[inline(always)]
pub unsafe fn fold<T: ColumnValue>(args: &impl ColumnsArgsView<T>) {
    if args.len() == 0 {
        return;
    }
    let out = RawTensor::new(args.output(), Contiguous::new(args.len() as usize));
    let grid = args.grid();
    if grid.contains(&0) {
        out.fill(T::finish(T::zero()));
        return;
    }
    let image = args.image_size();
    let k = args.kernel();
    let ss = Strides4::new(args.source_strides().map(|s| s as usize));
    let stride = args.stride();
    let dilation = args.dilation();
    let pad = args.padding_before();
    let axes = core::array::from_fn::<_, 2, _>(|a| {
        Axis::new_unchecked(stride[a] as usize, dilation[a] as usize, pad[a] as usize)
    });
    let dense = Dense4::new_unchecked([args.channels() as usize, image[0] as usize, image[1] as usize]);
    let area = (k[0] * k[1]) as usize;
    out.generate(
        #[inline(always)]
        |index| {
            let [b, c, y, x] = dense.unravel(index);
            let mut sum = T::zero();
            for ky in 0..k[0] as usize {
                let Some(gy) = axes[0].output_of(y, ky, grid[0] as usize) else {
                    continue;
                };
                for kx in 0..k[1] as usize {
                    let Some(gx) = axes[1].output_of(x, kx, grid[1] as usize) else {
                        continue;
                    };
                    let source = ss.offset([b, c * area + ky * k[1] as usize + kx, gy * grid[1] as usize + gx, 0]);
                    sum = T::add(sum, args.source().get(source));
                }
            }
            T::finish(sum)
        },
    );
}
macro_rules! exports {($($name:ident=>$ty:ty),+) => {paste::paste! {$(
    #[clumsy_compute::kernel(launch=unfold_plan, admit=unfold_admit, entry = Unfold)]
    /// # Safety
    /// Arguments satisfy columns::unfold's layout, alignment and lifetime contract.
    pub unsafe fn [<clumsy_im2col_ $name>](args:ColumnsArgs<$ty>) {unfold(&args);}
    #[clumsy_compute::kernel(launch=fold_plan, admit=fold_admit, entry = Fold)]
    /// # Safety
    /// Arguments satisfy columns::fold's shape, alignment and lifetime contract.
    pub unsafe fn [<clumsy_col2im_ $name>](args:ColumnsArgs<$ty>) {fold(&args);}

)+
    #[cfg(test)]
    pub(crate) fn capabilities(rows: &mut std::vec::Vec<crate::capabilities::Row>) {
        $(
        rows.push(crate::capabilities::entry([<clumsy_im2col_ $name>]::TYPED));
        rows.push(crate::capabilities::entry([<clumsy_col2im_ $name>]::TYPED));
        )+
    }
}};}
exports!(f32=>f32,f64=>f64,f16=>clumsy_compute::F16,bf16=>clumsy_compute::BF16,u8=>u8,u16=>u16,u32=>u32,i64=>i64);
