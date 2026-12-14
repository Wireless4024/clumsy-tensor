//! Binary kernel arguments, preparation and shared CPU/device execution.
#![no_std]
#![cfg_attr(clumsy_cuda, feature(abi_ptx))]
#![cfg_attr(clumsy_hip, feature(abi_gpu_kernel))]
// The HIP artifact validator checks every exported aggregate in native metadata.
#![cfg_attr(clumsy_hip, allow(improper_gpu_kernel_arg))]

// This family artifact owns AMD device termination; compute remains a library.
clumsy_compute::device_runtime!();

pub mod accumulate;
pub mod backward;
mod binary;
pub mod mapping;
pub use binary::*;
pub mod arguments;
pub use arguments::{
    BINARY_TUNING_SLOTS,
    BinaryArgs,
    BinaryEntry,
    BinaryKernel,
};
pub mod exports;
#[cfg(clumsy_host)]
mod recipe;
#[cfg(clumsy_host)]
pub use recipe::{
    BinaryLaunchWork,
    BinaryRecipe,
    RecipeKernel,
};
#[cfg(all(feature = "alloc", clumsy_host))]
extern crate alloc;
#[cfg(all(feature = "alloc", clumsy_host))]
mod prepare;
#[cfg(all(feature = "alloc", clumsy_host))]
pub use prepare::{
    PrepareError,
    Prepared,
    Traversal,
    prepare,
};
