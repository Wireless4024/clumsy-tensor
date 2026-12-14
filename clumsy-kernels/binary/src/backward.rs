//! First-order arithmetic contributions written into a dense gradient slot.
pub mod division;
pub mod transpose;
use crate::{
    BinaryArgs,
    mapping::BinaryMapping,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    Contiguous,
    Layout,
    RawTensor,
    TypedKernel,
    memory::{
        Memory,
        MemoryValue,
    },
    raw_tensor::{
        InlineSchedule,
        MapWork,
    },
    work::LazyWork,
};

/// Saved operand S, incoming cotangent G, and destination Self have independent
/// storage types. The contribution rounds to Self before destination addition.
pub trait MulBackwardKernel<S: MemoryValue, G: MemoryValue>: MemoryValue {
    const KERNELS: [TypedKernel<BinaryArgs<G, Self, u32, S>, MapWork>; 3];
    fn product(grad: G, other: S) -> Self;
    fn add(old: Self, contribution: Self) -> Self;
}

#[clumsy_compute::kernel(plan)]
fn validate<S, G, D>(args: &BinaryArgs<G, D, u32, S>, work: &MapWork) -> Result<(), LaunchError> {
    crate::binary::count(args, work)?;
    if args.parameter > 1 {
        return Err(LaunchError::InvalidWork(
            "multiplication backward write mode must be 0 or 1",
        ));
    }
    Ok(())
}

#[clumsy_compute::kernel(plan)]
pub fn admit_contiguous<S, G, D>(args: &BinaryArgs<G, D, u32, S>) -> Result<u64, LaunchError> {
    validate(args, &MapWork::scalar(args.len))?;
    crate::binary::admit_contiguous(args)
}

#[clumsy_compute::kernel(plan)]
pub fn admit_inline_strided<S, G, D>(args: &BinaryArgs<G, D, u32, S>) -> Result<u64, LaunchError> {
    validate(args, &MapWork::scalar(args.len))?;
    crate::binary::admit_inline_strided(args)
}

#[clumsy_compute::kernel(plan)]
pub fn plan_contiguous<S, G, D>(
    args: &BinaryArgs<G, D, u32, S>,
    work: &MapWork,
    context: &LaunchContext<'_>,
) -> PlanResult {
    validate(args, work)?;
    crate::binary::admit_contiguous(args)?;
    context.linear(args.len, 256, 4)
}

#[clumsy_compute::kernel(plan)]
pub fn plan_inline_strided<S, G, D>(
    args: &BinaryArgs<G, D, u32, S>,
    work: &MapWork,
    context: &LaunchContext<'_>,
) -> PlanResult {
    validate(args, work)?;
    crate::binary::admit_inline_strided(args)?;
    clumsy_compute::raw_tensor::plan_inline_strided(args.len, InlineSchedule::Tiles2, 4, context)
}

#[clumsy_compute::kernel(plan)]
pub fn plan_strided<S, G, D>(
    args: &BinaryArgs<G, D, u32, S>,
    work: &MapWork,
    context: &LaunchContext<'_>,
) -> PlanResult {
    validate(args, work)?;
    clumsy_compute::raw_tensor::plan_strided(args.len, args.rank(), context)
}

/// Multiply the seed by its saved opposite operand, then publish one ordered
/// contribution. Parameter 0 overwrites; parameter 1 adds to initialized storage.
///
/// # Safety
/// Each source view and its metadata are readable for the logical domain. The
/// dense output spans len exclusively writable D values, disjoint from sources
/// and metadata; Add also requires initialized output. Read sources may overlap.
/// Counts, offsets and address arithmetic fit the executing processor. Parameter
/// is 0 or 1. The selected native role's geometry, or one CPU caller per launch
/// share, visits every destination exactly once. Empty work touches no storage.
#[inline(always)]
pub unsafe fn map<S: MemoryValue, G: MemoryValue, D: MulBackwardKernel<S, G>>(args: &BinaryArgs<G, D, u32, S>) {
    match args.entry() {
        crate::BinaryEntry::Contiguous => unsafe { map_role::<S, G, D, 0>(args) },
        crate::BinaryEntry::InlineStrided => unsafe { map_role::<S, G, D, 1>(args) },
        crate::BinaryEntry::Strided => unsafe { map_role::<S, G, D, 2>(args) },
    }
}

#[inline(always)]
unsafe fn map_role<S: MemoryValue, G: MemoryValue, D: MulBackwardKernel<S, G>, const ROLE: u8>(
    args: &BinaryArgs<G, D, u32, S>,
) {
    if args.len == 0 {
        return;
    }
    clumsy_compute::device_assert!(args.parameter <= 1, "mul_backward_mode");
    if args.parameter == 0 {
        unsafe { traverse::<S, G, D, ROLE, false>(args) };
    } else {
        unsafe { traverse::<S, G, D, ROLE, true>(args) };
    }
}

#[inline(always)]
unsafe fn traverse<S: MemoryValue, G: MemoryValue, D: MulBackwardKernel<S, G>, const ROLE: u8, const ADD: bool>(
    args: &BinaryArgs<G, D, u32, S>,
) {
    let output = RawTensor::new(args.output, Contiguous::new(args.len as usize));
    if ROLE == 0 {
        output.generate_into(
            #[inline(always)]
            |index, destination| {
                let product = D::product(args.lhs.get(index), args.rhs.get(index));
                let value = if ADD {
                    D::add(destination.get(0), product)
                } else {
                    product
                };
                destination.store(value);
            },
        );
    } else if ROLE == 1 {
        let (rank, axes) = args.prepared_axes();
        let seed = (args.len as usize, (rank, &axes[0]), (rank, &axes[1]));
        let saved = (args.len as usize, (rank, &axes[0]), (rank, &axes[2]));
        output
            .generate_inline_strided_into::<2, 0, usize>(
                seed,
                #[inline(always)]
                |axis| [seed.stride_unchecked(axis), saved.stride_unchecked(axis)],
                [&axes[3], &axes[4]],
                InlineSchedule::Tiles2,
                #[inline(always)]
                |[seed_offset, saved_offset], destination| {
                    let product = D::product(args.lhs.get(seed_offset), args.rhs.get(saved_offset));
                    let value = if ADD {
                        D::add(destination.get(0), product)
                    } else {
                        product
                    };
                    destination.store(value);
                },
            )
            .execute();
    } else {
        output.generate_into(
            #[inline(always)]
            |index, destination| {
                let [seed_offset, saved_offset] = args.axes.offsets::<2>(index, args.len as usize);
                let product = D::product(args.lhs.get(seed_offset), args.rhs.get(saved_offset));
                let value = if ADD {
                    D::add(destination.get(0), product)
                } else {
                    product
                };
                destination.store(value);
            },
        );
    }
}

macro_rules! entries {
    ($saved:ty, $grad:ty, $destination:ty, $name:ident, $selection:ident, $g:ident, $s:ident => $product:expr) => {paste::paste! {
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=plan_contiguous,admit=admit_contiguous,work=MapWork,selection=$selection)]
        /// # Safety
        /// Multiplication backward's storage, mode and contiguous mapping contract.
        pub unsafe fn [<$name _contiguous>](args: BinaryArgs<$grad, $destination, u32, $saved>) {
            unsafe { map_role::<$saved, $grad, $destination, 0>(&args); }
        }
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=plan_inline_strided,admit=admit_inline_strided,work=MapWork,selection=$selection,
            shader_exclude="Tiles2 requires an exact uncapped grid")]
        /// # Safety
        /// Multiplication backward's storage contract with prepared inline axes.
        pub unsafe fn [<$name _inline_strided>](args: BinaryArgs<$grad, $destination, u32, $saved>) {
            unsafe { map_role::<$saved, $grad, $destination, 1>(&args); }
        }
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=plan_strided,work=MapWork,selection=$selection)]
        /// # Safety
        /// Multiplication backward's storage contract with valid full-width axes.
        pub unsafe fn [<$name _strided>](args: BinaryArgs<$grad, $destination, u32, $saved>) {
            unsafe { map_role::<$saved, $grad, $destination, 2>(&args); }
        }
        impl MulBackwardKernel<$saved, $grad> for $destination {
            const KERNELS: [TypedKernel<BinaryArgs<$grad, Self, u32, $saved>, MapWork>; 3] = [
                [<$name _contiguous>]::TYPED,
                [<$name _inline_strided>]::TYPED,
                [<$name _strided>]::TYPED,
            ];
            #[inline(always)]
            fn product($g: $grad, $s: $saved) -> Self {
                $product
            }
            #[inline(always)]
            fn add(old: Self, contribution: Self) -> Self {
                #[cfg(clumsy_host)]
                { core::ops::Add::add(old, contribution) }
                #[cfg(not(clumsy_host))]
                { clumsy_compute::ops::BinaryOp::scalar(&clumsy_compute::ops::Add, old, contribution) }
            }
        }
    }};
}

// Ordinary Mul preserves the former materialized-product rounding boundary.
// Algebraic Mul followed by algebraic Add could contract into a different FMA.
entries!(f32, f32, f32, clumsy_mul_backward_f32, clumsy_mul_f32, g, s => core::ops::Mul::mul(g, s));
entries!(f64, f64, f64, clumsy_mul_backward_f64, clumsy_mul_f64, g, s => core::ops::Mul::mul(g, s));
entries!(BF16, BF16, BF16, clumsy_mul_backward_bf16, clumsy_mul_bf16, g, s => core::ops::Mul::mul(g, s));
entries!(BF16, f32, f32, clumsy_mul_backward_bf16_f32, clumsy_mul_bf16, g, s => core::ops::Mul::mul(g, s.to_f32()));
entries!(BF16, f32, BF16, clumsy_mul_backward_bf16_f32_bf16, clumsy_mul_bf16, g, s => BF16::from_f32(core::ops::Mul::mul(g, s.to_f32())));
