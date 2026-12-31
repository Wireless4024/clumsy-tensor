//! Concrete reduction entries; unsupported dtypes have no implicit conversion.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
use crate::arguments::InlineAxes;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
use crate::arguments::RmsNormArgs;
use crate::arguments::{
    ExtremeKernel,
    Kernel,
    NormArgs,
    ReduceArgs,
    ReduceKernel,
    RowArgs,
    RowKernel,
    sealed,
};
use crate::{
    arguments::{
        ColumnSumArgs,
        ExtremeArgs,
        FullSumArgs,
        LayerNormArgs,
    },
    column_sum,
    full_sum,
};
use crate::{
    extremes,
    rows,
    sum,
};

macro_rules! entries {
    ($($symbol:ident => $ty:ty),+ $(,)?) => { paste::paste! { $(
        #[clumsy_compute::kernel(launch = sum::plan, admit = sum::admit, shader_workgroup = [32, 1, 1])]
        /// # Safety
        /// Arguments satisfy sum::map's full extent, layout and alias contract.
        pub unsafe fn [<clumsy_sum_to_ $symbol>](args: ReduceArgs<$ty>) { sum::map(&args); }
        #[clumsy_compute::kernel(launch = full_sum::plan, shader_workgroup = [full_sum::MAX_WORK_ITEMS as u32, 1, 1])]
        /// # Safety
        /// Arguments satisfy full_sum::map's extent, layout and participation contract.
        pub unsafe fn [<clumsy_sum_all_ $symbol>](args: FullSumArgs<$ty>) { full_sum::map(&args); }
        // A native device reads its axes from the table, so its image has no use for this entry.
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        #[clumsy_compute::kernel(admit = full_sum::admit_inline, shader_workgroup = [full_sum::MAX_WORK_ITEMS as u32, 1, 1])]
        /// # Safety
        /// Arguments satisfy full_sum::map's extent, layout and participation contract.
        pub unsafe fn [<clumsy_sum_all_ $symbol _inline>](args: FullSumArgs<$ty, InlineAxes>) { full_sum::map(&args); }
        #[clumsy_compute::kernel(launch = column_sum::plan, shader_workgroup = [512, 1, 1])]
        /// # Safety
        /// Arguments satisfy column_sum::map's extent, layout and participation contract.
        pub unsafe fn [<clumsy_sum_columns_ $symbol>](args: ColumnSumArgs<$ty>) { column_sum::map(&args); }
        #[clumsy_compute::kernel(launch = rows::row_plan, admit = rows::softmax::admit_stream, shader_workgroup = [1024, 1, 1])]
        /// # Safety
        /// Arguments satisfy rows::softmax's dense-row and alias contract.
        pub unsafe fn [<clumsy_softmax_ $symbol>](args: RowArgs<$ty>) { rows::softmax(&args); }
        #[clumsy_compute::kernel(launch = rows::rms::rms_plan, admit = rows::rms::admit_rows, shader_workgroup = [32, 1, 1])]
        /// # Safety
        /// Arguments satisfy rows::rmsnorm's dense-row, parameter and alias contract.
        pub unsafe fn [<clumsy_rmsnorm_ $symbol>](args: NormArgs<$ty>) { rows::rmsnorm(&args); }
        #[clumsy_compute::kernel(launch = rows::layer::moments_plan, admit = rows::layer::admit::<$ty, 512>, shader_workgroup = [512, 1, 1])]
        /// # Safety
        /// Workgroup-owned moments initialize rows mean/rstd elements.
        pub unsafe fn [<clumsy_layernorm_moments_ $symbol>](args:LayerNormArgs<$ty>) { rows::layer::moments(&args); }
        #[clumsy_compute::kernel(launch = rows::layer::affine_plan, admit = rows::layer::admit::<$ty, 256>, shader_workgroup = [256, 1, 1])]
        /// # Safety
        /// Workgroup-owned affine reads moments initialized by the preceding phase.
        pub unsafe fn [<clumsy_layernorm_affine_ $symbol>](args:LayerNormArgs<$ty>) { rows::layer::affine(&args); }
        impl sealed::Reduce for $ty {}
        impl ReduceKernel for $ty {
            const KERNEL: Kernel<ReduceArgs<Self>> = [<clumsy_sum_to_ $symbol>]::TYPED;
            const FULL_SUM: Kernel<FullSumArgs<Self>> = [<clumsy_sum_all_ $symbol>]::TYPED;
            #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
            const FULL_SUM_INLINE: Kernel<FullSumArgs<Self, InlineAxes>> = [<clumsy_sum_all_ $symbol _inline>]::TYPED;
            const COLUMN_SUM: Kernel<ColumnSumArgs<Self>> = [<clumsy_sum_columns_ $symbol>]::TYPED;
        }
    )+ } };
}
entries!(f32 => f32, f64 => f64);
macro_rules! square_sum_entries {
    ($($symbol:ident => $ty:ty),+ $(,)?) => {paste::paste! { $(
        #[clumsy_compute::kernel(launch = crate::sum_squares::plan, shader_workgroup = [full_sum::MAX_WORK_ITEMS as u32, 1, 1])]
        /// # Safety
        /// Arguments satisfy sum_squares::map's data, pass and participation contract.
        pub unsafe fn [<clumsy_sum_squares_f64_ $symbol>](args: crate::arguments::SumSquaresF64Args<$ty>) {
            crate::sum_squares::map(&args);
        }
        impl crate::arguments::SumSquaresF64Kernel for $ty {
            const SUM_SQUARES_F64: Kernel<crate::arguments::SumSquaresF64Args<Self>> = [<clumsy_sum_squares_f64_ $symbol>]::TYPED;
        }
    )+}};
}
square_sum_entries!(f32 => f32, bf16 => clumsy_compute::BF16);
#[clumsy_compute::kernel(launch = rows::rms::rms_plan, admit = rows::rms::admit_rows, shader_workgroup = [32, 1, 1])]
/// # Safety
/// Arguments satisfy rows::rmsnorm's dense-row, parameter and alias contract.
pub unsafe fn clumsy_rmsnorm_bf16(args: NormArgs<clumsy_compute::BF16, f32>) {
    rows::rmsnorm(&args);
}
// A native device runs the workgroup form through the entry above, so its image has no use for this one.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
#[clumsy_compute::kernel(admit = rows::rms::admit, shader_workgroup = [rows::rms::SHADER_ROW_INVOCATIONS as u32, 1, 1])]
/// # Safety
/// Arguments satisfy rows::rmsnorm's dense-row, parameter and alias contract,
/// and rows::rms::admit takes them: this entry holds the workgroup form alone,
/// which the native rule selects for rows of at least that width.
pub unsafe fn clumsy_rmsnorm_bf16_workgroup(args: RmsNormArgs<clumsy_compute::BF16, f32>) {
    rows::rms::rmsnorm::<_, _, false>(args.source, args.weight, args.output, args.rows, args.cols, args.eps);
}
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
#[clumsy_compute::kernel(admit = rows::rms::admit, shader_workgroup = [rows::rms::SHADER_ROW_INVOCATIONS as u32, 1, 1])]
/// BF16 storage, F32 normalization and unit-offset scaling, one final rounding.
/// # Safety
/// The dense, disjoint row and weight extents must satisfy `rows::rms::rmsnorm`
/// and the workgroup admission predicate.
pub unsafe fn clumsy_rmsnorm_unit_offset_bf16_workgroup(args: RmsNormArgs<clumsy_compute::BF16, f32>) {
    rows::rms::rmsnorm::<_, _, true>(args.source, args.weight, args.output, args.rows, args.cols, args.eps);
}
// A native device runs the workgroup form through its `clumsy_rmsnorm_f32` entry, so its image has no use for this one.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
#[clumsy_compute::kernel(admit = rows::rms::admit, shader_workgroup = [rows::rms::SHADER_ROW_INVOCATIONS as u32, 1, 1])]
/// # Safety
/// Arguments satisfy rows::rmsnorm's dense-row, parameter and alias contract,
/// and rows::rms::admit takes them: this entry holds the workgroup form alone,
/// which the native rule selects for rows of at least that width.
pub unsafe fn clumsy_rmsnorm_f32_workgroup(args: RmsNormArgs<f32>) {
    rows::rms::rmsnorm::<_, _, false>(args.source, args.weight, args.output, args.rows, args.cols, args.eps);
}
macro_rules! extreme_entries {
    ($symbol:ident,$ty:ty,$($vector:literal),+) => {paste::paste! { $(
        #[clumsy_compute::kernel(launch = extremes::aten::value_plan::<$ty,$vector>, admit = extremes::aten::admit::<$ty,$vector>, shader_workgroup = [512 / $vector, 1, 1])]
        /// # Safety
        /// Arguments satisfy extremes::aten::values for this output vector width.
        pub unsafe fn [<clumsy_extreme_min_v $vector _ $symbol>](args:ExtremeArgs<$ty>) {extremes::aten::values::<$ty,$vector,false>(&args);}
        #[clumsy_compute::kernel(launch = extremes::aten::value_plan::<$ty,$vector>, admit = extremes::aten::admit::<$ty,$vector>, shader_workgroup = [512 / $vector, 1, 1])]
        /// # Safety
        /// Arguments satisfy extremes::aten::values for this output vector width.
        pub unsafe fn [<clumsy_extreme_max_v $vector _ $symbol>](args:ExtremeArgs<$ty>) {extremes::aten::values::<$ty,$vector,true>(&args);}
        #[clumsy_compute::kernel(launch = extremes::aten::index_plan::<$ty,$vector>, admit = extremes::aten::admit::<$ty,$vector>, shader_workgroup = [512 / $vector, 1, 1])]
        /// # Safety
        /// Arguments satisfy extremes::aten::indices for this output vector width.
        pub unsafe fn [<clumsy_extreme_argmin_v $vector _ $symbol>](args:ExtremeArgs<$ty>) {extremes::aten::indices::<$ty,$vector,false,false>(&args);}
        #[clumsy_compute::kernel(launch = extremes::aten::index_plan::<$ty,$vector>, admit = extremes::aten::admit::<$ty,$vector>, shader_workgroup = [512 / $vector, 1, 1])]
        /// # Safety
        /// Arguments satisfy extremes::aten::indices for this output vector width.
        pub unsafe fn [<clumsy_extreme_argmax_v $vector _ $symbol>](args:ExtremeArgs<$ty>) {extremes::aten::indices::<$ty,$vector,true,false>(&args);}
        #[clumsy_compute::kernel(launch = extremes::aten::index_plan::<$ty,$vector>, admit = extremes::aten::admit::<$ty,$vector>, shader_workgroup = [512 / $vector, 1, 1])]
        /// # Safety
        /// Arguments satisfy extremes::aten::indices for this output vector width.
        pub unsafe fn [<clumsy_extreme_argmin_strict_v $vector _ $symbol>](args:ExtremeArgs<$ty>) {extremes::aten::indices::<$ty,$vector,false,true>(&args);}
        #[clumsy_compute::kernel(launch = extremes::aten::index_plan::<$ty,$vector>, admit = extremes::aten::admit::<$ty,$vector>, shader_workgroup = [512 / $vector, 1, 1])]
        /// # Safety
        /// Arguments satisfy extremes::aten::indices for this output vector width.
        pub unsafe fn [<clumsy_extreme_argmax_strict_v $vector _ $symbol>](args:ExtremeArgs<$ty>) {extremes::aten::indices::<$ty,$vector,true,true>(&args);}
    )+
        #[clumsy_compute::kernel(launch = extremes::aten::simple_index_plan::<$ty>, shader_workgroup = [1024, 1, 1])]
        /// # Safety
        /// Arguments satisfy extremes::aten::simple_indices.
        pub unsafe fn [<clumsy_extreme_argmin_simple_ $symbol>](args:ExtremeArgs<$ty>) {extremes::aten::simple_indices::<$ty,false,false>(&args);}
        #[clumsy_compute::kernel(launch = extremes::aten::simple_index_plan::<$ty>, shader_workgroup = [1024, 1, 1])]
        /// # Safety
        /// Arguments satisfy extremes::aten::simple_indices.
        pub unsafe fn [<clumsy_extreme_argmax_simple_ $symbol>](args:ExtremeArgs<$ty>) {extremes::aten::simple_indices::<$ty,true,false>(&args);}
        #[clumsy_compute::kernel(launch = extremes::aten::simple_index_plan::<$ty>, shader_workgroup = [1024, 1, 1])]
        /// # Safety
        /// Arguments satisfy extremes::aten::simple_indices.
        pub unsafe fn [<clumsy_extreme_argmin_simple_strict_ $symbol>](args:ExtremeArgs<$ty>) {extremes::aten::simple_indices::<$ty,false,true>(&args);}
        #[clumsy_compute::kernel(launch = extremes::aten::simple_index_plan::<$ty>, shader_workgroup = [1024, 1, 1])]
        /// # Safety
        /// Arguments satisfy extremes::aten::simple_indices.
        pub unsafe fn [<clumsy_extreme_argmax_simple_strict_ $symbol>](args:ExtremeArgs<$ty>) {extremes::aten::simple_indices::<$ty,true,true>(&args);}
    }};
}
extreme_entries!(f32, f32, 1, 2, 4);
extreme_entries!(f64, f64, 1, 2, 4);
extreme_entries!(bf16, clumsy_compute::BF16, 1, 2, 4);
impl sealed::Reduce for clumsy_compute::BF16 {}
macro_rules! softmax_entries {
    ($symbol:ident,$ty:ty,$($log:literal),+) => {paste::paste! { $(
        #[clumsy_compute::kernel(launch = rows::softmax::plan::<$ty,$log>, admit = rows::softmax::admit_persistent::<$ty,$log>, shader_workgroup = [128, 1, 1])]
        /// # Safety
        /// The dense row packet and launch satisfy the persistent softmax plan.
        pub unsafe fn [<clumsy_softmax_subgroup_ $log _ $symbol>](args:RowArgs<$ty>) {
            const WIDTH:usize=if (1<<$log)<clumsy_compute::subgroup::DEFAULT_LANES {1<<$log}else{clumsy_compute::subgroup::DEFAULT_LANES};
            rows::softmax::forward::<$ty,{WIDTH as u32},{(1<<$log)/WIDTH},{if $log<=7 {2}else{1}}>(&args);
        }
    )+}};
}
macro_rules! softmax_register_entries {
    ($symbol:ident,$ty:ty,$($regs:literal),+) => {paste::paste! { $(
        #[clumsy_compute::kernel(launch = rows::softmax::register_plan::<$ty,$regs>, admit = rows::softmax::admit_register::<$ty,$regs>, shader_workgroup = [1024, 1, 1])]
        /// # Safety
        /// The dense row packet and launch satisfy the register softmax plan.
        pub unsafe fn [<clumsy_softmax_reg_ $regs _ $symbol>](args:RowArgs<$ty>) {
            rows::softmax::register_forward::<$ty,$regs>(&args);
        }
    )+}};
}
#[clumsy_compute::kernel(launch = rows::layer::vector_plan, admit = rows::layer::admit_vector, shader_workgroup = [rows::layer::VECTOR_WORKGROUP_SIZE, 1, 1])]
/// # Safety
/// F32 rows and all four operand addresses satisfy the vector dispatch predicate.
/// Mean/rstd each cover rows disjoint elements, including on prepared replay.
pub unsafe fn clumsy_layernorm_vector_f32(args: LayerNormArgs<f32>) {
    rows::layer::vector(&args);
}

// Typed kernel traits are host-side catalogue handles.
macro_rules! extreme_catalogue {
    ($symbol:ident,$ty:ty) => {
        paste::paste! {
            impl ExtremeKernel for $ty {
                const EXTREMA: &'static [Kernel<ExtremeArgs<Self>>] = &[
                    [<clumsy_extreme_min_v1_ $symbol>]::TYPED,
                    [<clumsy_extreme_min_v2_ $symbol>]::TYPED,
                    [<clumsy_extreme_min_v4_ $symbol>]::TYPED,
                    [<clumsy_extreme_max_v1_ $symbol>]::TYPED,
                    [<clumsy_extreme_max_v2_ $symbol>]::TYPED,
                    [<clumsy_extreme_max_v4_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmin_v1_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmin_v2_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmin_v4_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmin_simple_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmin_strict_v1_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmin_strict_v2_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmin_strict_v4_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmin_simple_strict_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmax_v1_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmax_v2_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmax_v4_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmax_simple_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmax_strict_v1_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmax_strict_v2_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmax_strict_v4_ $symbol>]::TYPED,
                    [<clumsy_extreme_argmax_simple_strict_ $symbol>]::TYPED,
                ];
            }
            const _: () = assert!(<$ty as ExtremeKernel>::EXTREMA.len() == crate::arguments::ExtremeEntry::COUNT);
        }
    };
}
extreme_catalogue!(bf16, clumsy_compute::BF16);
macro_rules! extended {
    ($symbol:ident => $ty:ty, $vector:expr, $vector_host:expr, [$($log:literal),+], [$($regs:literal),+]) => { paste::paste! {
        softmax_entries!($symbol, $ty, $($log),+);
        softmax_register_entries!($symbol, $ty, $($regs),+);
        extreme_catalogue!($symbol,$ty);
        impl RowKernel for $ty {
            const SOFTMAX: Kernel<RowArgs<Self>> = [<clumsy_softmax_ $symbol>]::TYPED;
            const SOFTMAX_SUBGROUP:&'static [Kernel<RowArgs<Self>>]=&[
                $([<clumsy_softmax_subgroup_ $log _ $symbol>]::TYPED),+
            ];
            const SOFTMAX_REG:&'static [Kernel<RowArgs<Self>>]=&[
                $([<clumsy_softmax_reg_ $regs _ $symbol>]::TYPED),+
            ];
            const RMSNORM: Kernel<NormArgs<Self>> = [<clumsy_rmsnorm_ $symbol>]::TYPED;
            const LAYERNORM_VECTOR:Option<Kernel<LayerNormArgs<Self>>> = $vector;
            #[cfg(clumsy_host)]
            unsafe fn layernorm_vector_host(args: &LayerNormArgs<Self>, workgroup_size: u32) {
                ($vector_host)(args, workgroup_size)
            }
            const LAYERNORM_MOMENTS:Kernel<LayerNormArgs<Self>> = [<clumsy_layernorm_moments_ $symbol>]::TYPED;
            const LAYERNORM_AFFINE:Kernel<LayerNormArgs<Self>> = [<clumsy_layernorm_affine_ $symbol>]::TYPED;
        }
        const _: () = crate::arguments::SoftmaxRoute::assert_tables::<$ty>(&[$($log),+], &[$($regs),+]);
    } };
}
extended!(f32 => f32, Some(clumsy_layernorm_vector_f32::TYPED), rows::layer::vector_as, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [3, 4, 5, 6, 7, 8, 9]);
extended!(f64 => f64, None, rows::layer::no_vector, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [2, 3, 4, 5, 6, 7, 8, 9]);

#[cfg(all(feature = "bigdecimal", not(any(clumsy_cuda, clumsy_hip))))]
macro_rules! decimal_entries {
    ($($symbol:ident => $n:literal, $wide:literal);+ $(;)?) => { paste::paste! { $(
        #[clumsy_compute::kernel(launch = crate::decimal::plan, shader_exclude = "BigDecimal is host-only")]
        /// # Safety
        /// Arguments satisfy decimal::map's checked metadata, extent and disjointness contract.
        pub unsafe fn [<clumsy_sum_to_ $symbol>](args: ReduceArgs<clumsy_compute::BigDecimal<$n>>) {
            crate::decimal::map::<$n, $wide>(&args);
        }
        #[clumsy_compute::kernel(launch = crate::decimal::row_max_plan, shader_exclude = "BigDecimal is host-only")]
        /// # Safety
        /// Arguments satisfy decimal::row_max's dense source and disjoint row-output contract.
        pub unsafe fn [<clumsy_row_max_ $symbol>](args: RowArgs<clumsy_compute::BigDecimal<$n>>) {
            crate::decimal::row_max(&args);
        }
        #[clumsy_compute::kernel(launch = crate::decimal::plan, shader_exclude = "BigDecimal is host-only")]
        /// # Safety
        /// As for decimal::map, with nonempty buckets whenever there is an output.
        pub unsafe fn [<clumsy_min_to_ $symbol>](args: ReduceArgs<clumsy_compute::BigDecimal<$n>>) {
            crate::decimal::values(&args, false);
        }
        #[clumsy_compute::kernel(launch = crate::decimal::plan, shader_exclude = "BigDecimal is host-only")]
        /// # Safety
        /// As for decimal::map, with nonempty buckets whenever there is an output.
        pub unsafe fn [<clumsy_max_to_ $symbol>](args: ReduceArgs<clumsy_compute::BigDecimal<$n>>) {
            crate::decimal::values(&args, true);
        }
        #[clumsy_compute::kernel(launch = crate::decimal::plan, shader_exclude = "BigDecimal is host-only")]
        /// # Safety
        /// As for decimal::map, with `len` disjoint U32 outputs and `reduced_len` fitting U32.
        pub unsafe fn [<clumsy_argmin_ $symbol>](args: ReduceArgs<clumsy_compute::BigDecimal<$n>, u32>) {
            crate::decimal::indices(&args, false);
        }
        #[clumsy_compute::kernel(launch = crate::decimal::plan, shader_exclude = "BigDecimal is host-only")]
        /// # Safety
        /// As for decimal::map, with `len` disjoint U32 outputs and `reduced_len` fitting U32.
        pub unsafe fn [<clumsy_argmax_ $symbol>](args: ReduceArgs<clumsy_compute::BigDecimal<$n>, u32>) {
            crate::decimal::indices(&args, true);
        }
    )+ } };
}
#[cfg(all(feature = "bigdecimal", not(any(clumsy_cuda, clumsy_hip))))]
decimal_entries!(decimal128 => 3, 6; decimal512 => 15, 30);
