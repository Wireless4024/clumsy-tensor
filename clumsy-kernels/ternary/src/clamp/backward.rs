//! First-order tensor-clamp contributions with destination-typed publication.
pub mod transpose;
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    Contiguous,
    RawTensor,
    TypedKernel,
    element::packet::Axes,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    raw_tensor::{
        InlineSchedule,
        MapWork,
    },
    work::LazyWork,
};

/// Four independently strided sources share one logical shape. Axes planes are
/// dimensions, seed, input, lower and upper strides. Source pointers include
/// their origins; the dense destination is disjoint from sources and metadata.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Args<S, G, D> {
    pub seed: Global<G>,
    pub input: Global<S>,
    pub min: Global<S>,
    pub max: Global<S>,
    pub output: Global<D, ReadWrite>,
    pub len: u64,
    pub axes: Axes<7>,
    /// Zero overwrites; one adds to initialized destination storage.
    pub mode: u32,
    /// Zero selects the input derivative, one the lower bound, two the upper.
    pub parent: u32,
}
impl<S, G, D> Copy for Args<S, G, D> {}
impl<S, G, D> Clone for Args<S, G, D> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S, G, D> Args<S, G, D> {
    /// Index of the contiguous, prepared-inline or wide-strided typed entry.
    pub fn entry(&self) -> usize {
        if self.axes.is_contiguous() {
            0
        } else if self.axes.has_narrow_dividers() {
            1
        } else {
            2
        }
    }
}

/// Predicates use the saved operands' working precision. The selected seed or
/// literal positive zero becomes Self before any destination addition.
pub trait ClampBackwardKernel<S: MemoryValue, G: MemoryValue>: MemoryValue {
    const KERNELS: [TypedKernel<Args<S, G, Self>, MapWork>; 3];
    const ZERO: Self;
    fn selected<const PARENT: u8>(input: S, min: S, max: S) -> bool;
    fn contribution(seed: G) -> Self;
    fn add(old: Self, contribution: Self) -> Self;
}

#[clumsy_compute::kernel(plan)]
fn validate<S, G, D>(args: &Args<S, G, D>, work: &MapWork) -> Result<(), LaunchError> {
    if args.len != work.elements() {
        return Err(LaunchError::InvalidWork(
            "clamp backward work count differs from arguments",
        ));
    }
    if args.mode > 1 {
        return Err(LaunchError::InvalidWork("clamp backward write mode must be 0 or 1"));
    }
    if args.parent > 2 {
        return Err(LaunchError::InvalidWork("clamp backward parent must be 0, 1 or 2"));
    }
    Ok(())
}

#[clumsy_compute::kernel(plan)]
pub fn admit_contiguous<S, G, D>(args: &Args<S, G, D>) -> Result<u64, LaunchError> {
    validate(args, &MapWork::scalar(args.len))?;
    if args.len != 0 && !args.axes.is_contiguous() {
        return Err(LaunchError::InvalidWork("contiguous entry requires contiguous sources"));
    }
    Ok(args.len)
}

#[clumsy_compute::kernel(plan)]
pub fn admit_inline_strided<S, G, D>(args: &Args<S, G, D>) -> Result<u64, LaunchError> {
    validate(args, &MapWork::scalar(args.len))?;
    if args.len != 0 && !args.axes.has_narrow_dividers() {
        return Err(LaunchError::InvalidWork(
            "inline-strided entry requires prepared bounded axes",
        ));
    }
    Ok(args.len)
}

#[clumsy_compute::kernel(plan)]
pub fn plan_contiguous<S, G, D>(args: &Args<S, G, D>, work: &MapWork, context: &LaunchContext<'_>) -> PlanResult {
    validate(args, work)?;
    context.linear(admit_contiguous(args)?, 256, 4)
}

#[clumsy_compute::kernel(plan)]
pub fn plan_inline_strided<S, G, D>(args: &Args<S, G, D>, work: &MapWork, context: &LaunchContext<'_>) -> PlanResult {
    validate(args, work)?;
    clumsy_compute::raw_tensor::plan_inline_strided(admit_inline_strided(args)?, InlineSchedule::Tiles2, 4, context)
}

#[clumsy_compute::kernel(plan)]
pub fn plan_strided<S, G, D>(args: &Args<S, G, D>, work: &MapWork, context: &LaunchContext<'_>) -> PlanResult {
    validate(args, work)?;
    clumsy_compute::raw_tensor::plan_strided(args.len, args.axes.rank(), context)
}

/// Evaluate one requested clamp derivative and publish a dense contribution.
///
/// # Safety
/// Sources and metadata cover every projected offset and remain readable.
/// Output covers len exclusive writable D values and aliases no source or
/// metadata. Sources may overlap each other. Add requires initialized output;
/// Overwrite never reads it. Mode is 0 or 1, parent is 0, 1 or 2, and address
/// arithmetic fits the processor. The native entry uses its declared geometry;
/// a CPU caller owns one launch share. Empty work accesses no storage.
#[inline(always)]
pub unsafe fn map<S: MemoryValue, G: MemoryValue, D: ClampBackwardKernel<S, G>>(args: &Args<S, G, D>) {
    match args.entry() {
        0 => unsafe { map_role::<S, G, D, 0>(args) },
        1 => unsafe { map_role::<S, G, D, 1>(args) },
        _ => unsafe { map_role::<S, G, D, 2>(args) },
    }
}

#[inline(always)]
unsafe fn map_role<S: MemoryValue, G: MemoryValue, D: ClampBackwardKernel<S, G>, const ROLE: u8>(args: &Args<S, G, D>) {
    if args.len == 0 {
        return;
    }
    clumsy_compute::device_assert!(args.mode <= 1, "clamp_backward_mode");
    clumsy_compute::device_assert!(args.parent <= 2, "clamp_backward_parent");
    match args.parent {
        0 => unsafe { write_mode::<S, G, D, ROLE, 0>(args) },
        1 => unsafe { write_mode::<S, G, D, ROLE, 1>(args) },
        _ => unsafe { write_mode::<S, G, D, ROLE, 2>(args) },
    }
}

#[inline(always)]
unsafe fn write_mode<S: MemoryValue, G: MemoryValue, D: ClampBackwardKernel<S, G>, const ROLE: u8, const PARENT: u8>(
    args: &Args<S, G, D>,
) {
    if args.mode == 0 {
        unsafe { traverse::<S, G, D, ROLE, PARENT, false>(args) };
    } else {
        unsafe { traverse::<S, G, D, ROLE, PARENT, true>(args) };
    }
}

#[inline(always)]
unsafe fn traverse<
    S: MemoryValue,
    G: MemoryValue,
    D: ClampBackwardKernel<S, G>,
    const ROLE: u8,
    const PARENT: u8,
    const ADD: bool,
>(
    args: &Args<S, G, D>,
) {
    let output = RawTensor::new(args.output, Contiguous::new(args.len as usize));
    if ROLE == 0 {
        output.generate_into(
            #[inline(always)]
            |index, destination| publish::<S, G, D, PARENT, ADD>(args, [index; 4], destination),
        );
    } else if ROLE == 1 {
        let rank = args.axes.rank();
        let axes = args.axes.inline_planes();
        output
            .generate_inline_strided_into::<4, 0, u32>(
                (args.len as usize, (rank, &axes[0]), (rank, &axes[1])),
                #[inline(always)]
                |axis| [axes[1][axis], axes[2][axis], axes[3][axis], axes[4][axis]],
                [&axes[5], &axes[6]],
                InlineSchedule::Tiles2,
                #[inline(always)]
                |offsets, destination| {
                    publish::<S, G, D, PARENT, ADD>(args, offsets.map(|offset| offset as usize), destination)
                },
            )
            .execute();
    } else {
        output.generate_into(
            #[inline(always)]
            |index, destination| {
                publish::<S, G, D, PARENT, ADD>(args, args.axes.offsets::<4>(index, args.len as usize), destination)
            },
        );
    }
}

#[inline(always)]
unsafe fn publish<S: MemoryValue, G: MemoryValue, D: ClampBackwardKernel<S, G>, const PARENT: u8, const ADD: bool>(
    args: &Args<S, G, D>,
    [seed, input, min, max]: [usize; 4],
    destination: Global<D, ReadWrite>,
) {
    let selected = D::selected::<PARENT>(args.input.get(input), args.min.get(min), args.max.get(max));
    let contribution = if selected {
        D::contribution(args.seed.get(seed))
    } else {
        D::ZERO
    };
    // Even a rejected branch publishes +0. Skipping Add for it would preserve
    // an old -0 where the materialized contribution changes its sign.
    let value = if ADD {
        D::add(destination.get(0), contribution)
    } else {
        contribution
    };
    destination.store(value);
}

#[inline(always)]
fn selected<W: PartialOrd, const PARENT: u8>(input: W, min: W, max: W) -> bool {
    if PARENT == 0 {
        input >= min && input <= max
    } else if PARENT == 1 {
        input < min && min < max
    } else {
        input > max || max < min
    }
}

macro_rules! entries {
    ($saved:ty, $grad:ty, $destination:ty, $name:ident, $selection:ident, $zero:expr,
     $x:ident, $lo:ident, $hi:ident => $operands:expr, $g:ident => $value:expr) => {paste::paste! {
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=plan_contiguous,admit=admit_contiguous,work=MapWork,selection=$selection)]
        /// # Safety
        /// Clamp backward's storage and contiguous four-source mapping contract.
        pub unsafe fn [<$name _contiguous>](args: Args<$saved, $grad, $destination>) {
            unsafe { map_role::<$saved, $grad, $destination, 0>(&args); }
        }
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=plan_inline_strided,admit=admit_inline_strided,work=MapWork,selection=$selection,
            shader_exclude="Tiles2 requires an exact uncapped grid")]
        /// # Safety
        /// Clamp backward's storage contract and prepared count/all-source span proofs.
        pub unsafe fn [<$name _inline_strided>](args: Args<$saved, $grad, $destination>) {
            unsafe { map_role::<$saved, $grad, $destination, 1>(&args); }
        }
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=plan_strided,work=MapWork,selection=$selection)]
        /// # Safety
        /// Clamp backward's storage contract with valid full-width axes.
        pub unsafe fn [<$name _strided>](args: Args<$saved, $grad, $destination>) {
            unsafe { map_role::<$saved, $grad, $destination, 2>(&args); }
        }
        impl ClampBackwardKernel<$saved, $grad> for $destination {
            const KERNELS: [TypedKernel<Args<$saved, $grad, Self>, MapWork>; 3] = [
                [<$name _contiguous>]::TYPED, [<$name _inline_strided>]::TYPED, [<$name _strided>]::TYPED,
            ];
            const ZERO: Self = $zero;
            #[inline(always)]
            fn selected<const PARENT: u8>($x: $saved, $lo: $saved, $hi: $saved) -> bool {
                let (input, min, max) = $operands;
                selected::<_, PARENT>(input, min, max)
            }
            #[inline(always)]
            fn contribution($g: $grad) -> Self { $value }
            #[inline(always)]
            fn add(old: Self, contribution: Self) -> Self { core::ops::Add::add(old, contribution) }
        }
    }};
}

entries!(f32, f32, f32, clumsy_clamp_tensor_backward_f32, clumsy_clamp_tensor_f32, 0.,
    x, lo, hi => (x, lo, hi), g => g);
entries!(f64, f64, f64, clumsy_clamp_tensor_backward_f64, clumsy_clamp_tensor_f64, 0.,
    x, lo, hi => (x, lo, hi), g => g);
entries!(BF16, BF16, BF16, clumsy_clamp_tensor_backward_bf16, clumsy_clamp_tensor_bf16, BF16::from_bits(0),
    x, lo, hi => (x.to_f32(), lo.to_f32(), hi.to_f32()), g => BF16::from_f32(g.to_f32()));
entries!(BF16, f32, f32, clumsy_clamp_tensor_backward_bf16_f32, clumsy_clamp_tensor_bf16, 0.,
    x, lo, hi => (x.to_f32(), lo.to_f32(), hi.to_f32()), g => g);
entries!(BF16, f32, BF16, clumsy_clamp_tensor_backward_bf16_f32_bf16, clumsy_clamp_tensor_bf16, BF16::from_bits(0),
    x, lo, hi => (x.to_f32(), lo.to_f32(), hi.to_f32()), g => BF16::from_f32(g));

#[cfg(all(test, feature = "alloc", clumsy_host))]
mod tests;
