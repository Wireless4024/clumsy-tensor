//! Unary kernel arguments, preparation and shared CPU/device execution.
#![no_std]
#![cfg_attr(clumsy_cuda, feature(abi_ptx))]
#![cfg_attr(clumsy_hip, feature(abi_gpu_kernel))]
// The HIP artifact validator checks every exported aggregate in native metadata.
#![cfg_attr(clumsy_hip, allow(improper_gpu_kernel_arg))]

// This family artifact owns AMD device termination; compute remains a library.
clumsy_compute::device_runtime!();

mod entry;
pub mod mapping;
pub use entry::Entry;
mod unary;
pub use unary::*;
pub mod backward;
mod backward_exports;
pub mod exports;
#[cfg(feature = "bigdecimal")]
pub mod special_prefix;
mod unary_exports;
#[cfg(all(feature = "alloc", clumsy_host))]
extern crate alloc;
