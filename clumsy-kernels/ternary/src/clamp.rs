//! Elementwise clamp with three independently broadcast tensor operands.
pub mod backward;
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    TypedKernel,
    element::packet::Axes,
    memory::{
        Global,
        MemoryValue,
        ReadWrite,
    },
};

/// Input pointers include their origins. Rank zero is dense. Non-flat inline axes
/// describe exactly `len` elements with prepared count and input-span proofs;
/// otherwise external axes contain
/// dimensions followed by input, lower and upper element strides.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ClampArgs<T: Copy> {
    pub input: Global<T>,
    pub min: Global<T>,
    pub max: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub axes: Axes<6>,
    pub len: u64,
}
pub trait ClampKernel: MemoryValue {
    const KERNEL: TypedKernel<ClampArgs<Self>>;
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T: Copy>(args: &ClampArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(args.len, 256, 4, context)
}
/// The shader reads flat or prepared inline axes; it has no external metadata binding.
#[clumsy_compute::kernel(plan)]
pub(crate) fn admit<T: Copy>(args: &ClampArgs<T>) -> Result<u64, LaunchError> {
    if !args.axes.is_contiguous() && !args.axes.has_narrow_dividers() {
        return Err(LaunchError::InvalidWork(
            "tensor clamp shader requires flat or prepared axes",
        ));
    }
    Ok(args.len)
}
// A device build compiles only the entries its features select, so without
// the clamp kernel nothing there calls this.
#[cfg(any(
    clumsy_host,
    not(feature = "selected-kernels"),
    feature = "all-kernels",
    feature = "kernel-clamp-tensor"
))]
#[inline(always)]
unsafe fn map<T: MemoryValue + PartialOrd>(args: &impl ClampArgsView<T>, is_nan: impl Fn(T) -> bool) {
    use clumsy_compute::{
        Contiguous,
        RawTensor,
        element::prepared_offsets,
        memory::Memory,
    };
    let len = args.len() as usize;
    if len == 0 {
        return;
    }
    let value = |[i, j, k]: [usize; 3]| {
        let x = args.input().get(i);
        let lo = args.min().get(j);
        let hi = args.max().get(k);
        if is_nan(lo) {
            return lo;
        }
        if is_nan(hi) {
            return hi;
        }
        let lower = if x < lo { lo } else { x };
        if lower > hi { hi } else { lower }
    };
    let axes = args.axes();
    if axes.has_narrow_dividers() {
        let rank = axes.rank();
        let planes = axes.inline_planes();
        RawTensor::new(args.output(), Contiguous::new(len)).generate(
            #[inline(always)]
            |at| {
                value(prepared_offsets::<3, 0, usize>(
                    at as u32,
                    rank,
                    #[inline(always)]
                    |axis| planes[0][axis],
                    [&planes[4], &planes[5]],
                    #[inline(always)]
                    |axis| {
                        [
                            planes[1][axis] as usize,
                            planes[2][axis] as usize,
                            planes[3][axis] as usize,
                        ]
                    },
                ))
            },
        );
    } else {
        crate::ternary::generate(args.output(), axes, len, value);
    }
}
macro_rules! entries {($is_nan:expr; $($tag:ident => $ty:ty),+) => {$(paste::paste! {
    #[clumsy_compute::kernel(launch=plan,admit=admit,selection=[<clumsy_clamp_tensor_ $tag>])]
    /// # Safety
    /// The three inputs and axes cover all projected offsets. The disjoint output
    /// covers `len` elements. All buffers remain valid through execution.
    /// Non-flat inline axes describe exactly `len` elements with prepared count
    /// and input-span proofs; otherwise non-flat axes are external. Count and
    /// storage offsets fit usize; nonempty dimensions are nonzero.
    pub unsafe fn [<clumsy_clamp_tensor_ $tag>](args:ClampArgs<$ty>) { map(&args, $is_nan); }
    impl ClampKernel for $ty { const KERNEL: TypedKernel<ClampArgs<Self>> = [<clumsy_clamp_tensor_ $tag>]::TYPED; }
})+};}
entries!(clumsy_compute::FloatBits::is_nan; bf16 => clumsy_compute::BF16, f16 => clumsy_compute::F16, f32 => f32, f64 => f64);
#[cfg(feature = "bigdecimal")]
entries!(|_| false; decimal128 => clumsy_compute::BigDecimal<3>, decimal512 => clumsy_compute::BigDecimal<15>);
