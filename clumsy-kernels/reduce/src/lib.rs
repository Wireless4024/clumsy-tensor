//! Reference reductions, extremes and row normalisations with one shared CPU/device numerical path.
#![no_std]
#![feature(loop_hints, stmt_expr_attributes)]
#![cfg_attr(clumsy_cuda, feature(abi_ptx, asm_experimental_arch))]
#![cfg_attr(clumsy_hip, feature(abi_gpu_kernel))]
#![cfg_attr(clumsy_hip, allow(improper_gpu_kernel_arg))]

clumsy_compute::device_runtime!();

pub mod arguments;
pub mod backward;
pub mod column_sum;
pub mod cross_entropy;
#[cfg(feature = "bigdecimal")]
pub mod decimal;
pub mod exports;
pub mod extremes;
pub mod full_sum;
pub mod rms_vector;
mod row_execution;
pub mod rows;
pub mod scan;
pub mod sum;
pub mod sum_squares;
mod tree;

cfg_if::cfg_if! {
    if #[cfg(all(feature = "alloc", not(any(clumsy_cuda, clumsy_hip))))] {
        extern crate alloc;
        mod prepare;
        pub use prepare::{PreparedReduce, ReduceError, FullSumPlan, FullSumInlinePlan, SumSquaresF64Plan, ColumnSumPlan, LayerNormPlan, ExtremePlan, ExtremeError};
    }
}
