//! Ordered elementwise accumulation into an initialized dense destination.
pub mod transpose;
use crate::{
    BinaryArgs,
    mapping::BinaryMapping,
};
use clumsy_compute::{
    Contiguous,
    Layout,
    RawTensor,
    TypedKernel,
    memory::{
        Memory,
        MemoryValue,
    },
    ops::{
        Add,
        BinaryOp,
    },
    raw_tensor::{
        InlineSchedule,
        MapWork,
    },
    work::LazyWork,
};

/// Separate from ordinary binary mapping: the old destination is an operand.
pub trait AccumulateKernel: MemoryValue {
    const KERNELS: [TypedKernel<BinaryArgs<Self, Self, Add>, MapWork>; 3];
}

/// Add each source value to its initialized destination using configured Add.
/// `lhs` is unused and need not point to storage.
///
/// # Safety
/// The output spans `len` initialized, exclusively writable elements. The source
/// is either disjoint readable storage, or the exact identity mapping of that
/// output. Other overlapping mappings are forbidden. Every source offset and
/// metadata address is valid; one CPU caller per launch share or the selected
/// native role's geometry visits each destination once.
#[inline(always)]
pub unsafe fn map<T: MemoryValue>(args: &BinaryArgs<T, T, Add>)
where
    Add: BinaryOp<T, Output = T>,
{
    match args.entry() {
        crate::BinaryEntry::Contiguous => unsafe { map_role::<T, 0>(args) },
        crate::BinaryEntry::InlineStrided => unsafe { map_role::<T, 1>(args) },
        crate::BinaryEntry::Strided => unsafe { map_role::<T, 2>(args) },
    }
}

#[inline(always)]
unsafe fn map_role<T: MemoryValue, const ROLE: u8>(args: &BinaryArgs<T, T, Add>)
where
    Add: BinaryOp<T, Output = T>,
{
    if args.len == 0 {
        return;
    }
    let output = RawTensor::new(args.output, Contiguous::new(args.len as usize));
    if ROLE == 0 {
        output.generate_into(
            #[inline(always)]
            |index, destination| {
                let value = args.parameter.scalar(destination.get(0), args.rhs.get(index));
                destination.store(value);
            },
        );
    } else if ROLE == 1 {
        let (rank, axes) = args.prepared_axes();
        let domain = (args.len as usize, (rank, &axes[0]), (rank, &axes[2]));
        output
            .generate_inline_strided_into::<1, 0, usize>(
                domain,
                #[inline(always)]
                |axis| [domain.stride_unchecked(axis)],
                [&axes[3], &axes[4]],
                InlineSchedule::Tiles2,
                #[inline(always)]
                |[source_offset], destination| {
                    let value = args.parameter.scalar(destination.get(0), args.rhs.get(source_offset));
                    destination.store(value);
                },
            )
            .execute();
    } else {
        output.generate_into(
            #[inline(always)]
            |index, destination| {
                let source_offset = args.axes.offsets::<2>(index, args.len as usize)[1];
                let value = args.parameter.scalar(destination.get(0), args.rhs.get(source_offset));
                destination.store(value);
            },
        );
    }
}

macro_rules! entries {
    ($ty:ty, $name:ident, $selection:ident) => {paste::paste! {
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=crate::binary::plan_contiguous,admit=crate::binary::admit_contiguous,work=MapWork,selection=$selection)]
        /// # Safety
        /// Accumulation's initialized output and identity-or-disjoint source contract.
        pub unsafe fn [<$name _contiguous>](args: BinaryArgs<$ty, $ty, Add>) {
            unsafe { map_role::<$ty, 0>(&args); }
        }
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=crate::binary::plan_inline_strided,admit=crate::binary::admit_inline_strided,work=MapWork,selection=$selection,
            shader_exclude="Tiles2 requires an exact uncapped grid")]
        /// # Safety
        /// Accumulation's storage contract and prepared inline indexing geometry.
        pub unsafe fn [<$name _inline_strided>](args: BinaryArgs<$ty, $ty, Add>) {
            unsafe { map_role::<$ty, 1>(&args); }
        }
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=crate::binary::plan_strided,work=MapWork,selection=$selection)]
        /// # Safety
        /// Accumulation's storage contract with valid full-width source metadata.
        pub unsafe fn [<$name _strided>](args: BinaryArgs<$ty, $ty, Add>) {
            unsafe { map_role::<$ty, 2>(&args); }
        }
        impl AccumulateKernel for $ty {
            const KERNELS: [TypedKernel<BinaryArgs<Self, Self, Add>, MapWork>; 3] = [
                [<$name _contiguous>]::TYPED,
                [<$name _inline_strided>]::TYPED,
                [<$name _strided>]::TYPED,
            ];
        }
    }};
}
entries!(clumsy_compute::BF16, clumsy_add_assign_bf16, clumsy_add_bf16);
entries!(f32, clumsy_add_assign_f32, clumsy_add_f32);
entries!(f64, clumsy_add_assign_f64, clumsy_add_f64);
