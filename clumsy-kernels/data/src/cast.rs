//! Dtype conversions as strided-to-dense maps over compute's `Cast` pairs.
//! `cast_pairs!` is the single table behind the entries, the Tensor dispatch and
//! the hardware fixture: every conversion compute defines, as
//! `source => [destinations]`, named `clumsy_cast_<source>_<destination>`.
use crate::arguments::{
    CopyLayout,
    Kernel,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::{
    Cast,
    CastImpl,
    Contiguous,
    RawTensor,
    element::packet::Axes,
    memory::{
        Global,
        MemoryValue,
        ReadWrite,
    },
};

/// Dense output of a source with the same logical shape; `layout` is rank zero for a
/// contiguous source, otherwise external dimensions followed by source strides.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct CastArgs<T, U, L> {
    pub source: Global<T>,
    pub output: Global<U, ReadWrite>,
    pub len: u64,
    pub layout: L,
}
impl<T, U> CastArgs<T, U, Axes<2, 0>> {
    pub fn new(source: *const T, output: *mut U, len: usize) -> Self {
        Self {
            source: Global::new(source),
            output: Global::new_mut(output),
            len: len as u64,
            layout: Axes::flat(),
        }
    }
    /// External metadata: `rank` dimensions followed by `rank` source strides.
    /// Rank zero keeps the flat packet of a contiguous source.
    pub fn with_strides(mut self, axes: *const u64, rank: usize) -> Self {
        self.layout = if rank == 0 {
            Axes::flat()
        } else {
            Axes::external(Global::new(axes), rank)
        };
        self
    }
}
/// The compiled entry converting `Self` into `U`.
pub trait CastKernel<U: MemoryValue>: MemoryValue {
    const KERNEL: Kernel<CastArgs<Self, U, Axes<2, 0>>>;
}

/// Metadata-only predicate: one job per converted element. It never
/// dereferences external axes.
#[clumsy_compute::kernel(plan)]
pub fn admit<T, U, L>(args: &CastArgs<T, U, L>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(args.len)
}

/// Metadata-only policy over the admitted jobs.
#[clumsy_compute::kernel(plan)]
pub fn plan<T, U, L>(
    args: &CastArgs<T, U, L>,
    _: &(),
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(admit(args)?, 256, 4, context)
}

/// # Safety
/// clumsy_compute::data::copy's source, destination, layout and alias contracts apply.
#[inline(always)]
pub unsafe fn map<T: MemoryValue + CastImpl<U>, U: MemoryValue>(args: &impl CastArgsView<T, U, Axes<2, 0>>) {
    if args.len() == 0 {
        return;
    }
    let len = args.len() as usize;
    let output = RawTensor::new(args.output(), Contiguous::new(len));
    let layout = args.layout();
    if layout.rank() == 0 {
        RawTensor::new(args.source(), Contiguous::new(len)).map_scalar(
            &output,
            #[inline(always)]
            |value: T| value.conv::<U>(),
        );
    } else {
        let [dims, strides] = layout.axes(len);
        RawTensor::new(args.source(), (len, dims, strides)).map_scalar(
            &output,
            #[inline(always)]
            |value: T| value.conv::<U>(),
        );
    }
}

macro_rules! entry {
    ($s:ident, $S:ty, $d:ident, $D:ty) => { paste::paste! {
        #[clumsy_compute::kernel(launch = crate::cast::plan, admit = crate::cast::admit)]
        /// # Safety
        /// cast::map's source, destination, layout and alias contract.
        pub unsafe fn [<clumsy_cast_ $s _ $d>](args: CastArgs<$S, $D, Axes<2, 0>>) { map(&args); }
        impl CastKernel<$D> for $S { const KERNEL: Kernel<CastArgs<Self, $D, Axes<2, 0>>> = [<clumsy_cast_ $s _ $d>]::TYPED; }
    } };
}
macro_rules! entries {
    ($($s:ident : $S:ty => [$($d:ident : $D:ty),+ $(,)?]);+ $(;)?) => { $($(entry!($s, $S, $d, $D);)+)+ };
}
crate::cast_pairs!(entries);

#[cfg(not(clumsy_spirv))]
crate::expansion_scalar_pairs!(entries);

#[cfg(feature = "bigdecimal")]
#[cfg(clumsy_host)]
entry!(decimal512, clumsy_compute::BigDecimal<15>, f32, f32);
#[cfg(feature = "bigdecimal")]
#[cfg(clumsy_host)]
entry!(decimal128, clumsy_compute::BigDecimal<3>, f32, f32);
#[cfg(feature = "bigdecimal")]
#[cfg(clumsy_host)]
entry!(decimal512, clumsy_compute::BigDecimal<15>, f64, f64);
#[cfg(feature = "bigdecimal")]
#[cfg(clumsy_host)]
entry!(decimal128, clumsy_compute::BigDecimal<3>, f64, f64);
