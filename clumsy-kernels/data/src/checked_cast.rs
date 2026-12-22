//! One-pass fallible conversion into fully initialized values and status bytes.
//! Status 0 succeeds; 1 is nonfinite input; 2 is leading-component overflow.
use crate::arguments::Kernel;
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::{
    Cast,
    Contiguous,
    Layout,
    RawTensor,
    TryCastImpl,
    element::packet::Axes,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
};

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct CheckedCastArgs<T, U> {
    pub source: Global<T>,
    pub output: Global<U, ReadWrite>,
    pub status: Global<u8, ReadWrite>,
    pub len: u64,
    pub layout: Axes<2, 0>,
}
impl<T, U> CheckedCastArgs<T, U> {
    pub fn new(source: *const T, output: *mut U, status: *mut u8, len: usize, axes: *const u64, rank: usize) -> Self {
        Self {
            source: Global::new(source),
            output: Global::new_mut(output),
            status: Global::new_mut(status),
            len: len as u64,
            layout: Axes::external(Global::new(axes), rank),
        }
    }
}
pub trait CheckedCastKernel<U: MemoryValue>: MemoryValue {
    const KERNEL: Kernel<CheckedCastArgs<Self, U>>;
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T, U>(
    args: &CheckedCastArgs<T, U>,
    _: &(),
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(args.len, 256, 4, context)
}
#[inline(always)]
unsafe fn generate<T: MemoryValue + TryCastImpl<U>, U: MemoryValue>(
    args: &CheckedCastArgs<T, U>,
    layout: impl Layout,
    zero: U,
) where
    T::Error: Into<u8>,
{
    let input = RawTensor::new(args.source, layout);
    RawTensor::new(args.output, Contiguous::new(args.len as usize)).generate(
        #[inline(always)]
        |i| {
            let (value, status) = match input.read(i).try_conv::<U>() {
                Ok(value) => (value, 0),
                Err(error) => (zero, error.into()),
            };
            args.status.set(i, status);
            value
        },
    );
}
/// # Safety
/// Source/layout cover len readable values. Output/status cover len exclusive,
/// disjoint writable elements; neither may alias the source or metadata.
#[inline(always)]
pub unsafe fn map<T: MemoryValue + TryCastImpl<U>, U: MemoryValue>(args: &CheckedCastArgs<T, U>, zero: U)
where
    T::Error: Into<u8>,
{
    if args.len == 0 {
        return;
    }
    let len = args.len as usize;
    if args.layout.rank() == 0 {
        generate(args, Contiguous::new(len), zero);
    } else {
        let [dims, strides] = args.layout.external_planes();
        generate(args, (len, dims, strides), zero);
    }
}
#[cfg(not(clumsy_spirv))]
macro_rules! entries {
    ($($s:ident : $S:ty => [$($d:ident : $D:ty),+ $(,)?]);+ $(;)?) => { paste::paste! { $($(
        #[clumsy_compute::kernel(launch = crate::checked_cast::plan)]
        /// # Safety
        /// checked_cast::map's disjoint source, output, status and layout contract.
        pub unsafe fn [<clumsy_checked_cast_ $s _ $d>](args: CheckedCastArgs<$S, $D>) { map(&args, <$D>::from(0.0)); }
        impl CheckedCastKernel<$D> for $S {
            const KERNEL: Kernel<CheckedCastArgs<Self, $D>> = [<clumsy_checked_cast_ $s _ $d>]::TYPED;
        }
    )+)+ } };
}
#[cfg(not(clumsy_spirv))]
crate::checked_cast_pairs!(entries);

#[cfg(feature = "bigdecimal")]
macro_rules! decimal_entries {
    ($tag:ident,$limbs:literal;$($symbol:ident=>$source:ty),+) => {$(paste::paste! {
        #[clumsy_compute::kernel(launch = crate::checked_cast::plan)]
        /// # Safety
        /// checked_cast::map's initialized, disjoint storage and metadata contract.
        pub unsafe fn [<clumsy_checked_cast_ $symbol _ $tag>](args:CheckedCastArgs<$source,clumsy_compute::BigDecimal<$limbs>>) {
            map(&args,clumsy_compute::BigDecimal::<$limbs>::ZERO);
        }
        impl CheckedCastKernel<clumsy_compute::BigDecimal<$limbs>> for $source {
            const KERNEL:Kernel<CheckedCastArgs<Self,clumsy_compute::BigDecimal<$limbs>>>=[<clumsy_checked_cast_ $symbol _ $tag>]::TYPED;
        }
    })+};
}
#[cfg(feature = "bigdecimal")]
#[cfg(clumsy_host)]
decimal_entries!(decimal128,3;f32=>f32,f64=>f64);
#[cfg(feature = "bigdecimal")]
#[cfg(clumsy_host)]
decimal_entries!(decimal512,15;f32=>f32,f64=>f64);
