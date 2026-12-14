//! Flat F32 optimizer kernels, sharing CPU/device numerical primitives.
#![no_std]
#![cfg_attr(clumsy_cuda, feature(abi_ptx, asm_experimental_arch))]
#![cfg_attr(clumsy_hip, feature(abi_gpu_kernel))]
#![cfg_attr(clumsy_hip, allow(improper_gpu_kernel_arg))]

clumsy_compute::device_runtime!();
#[cfg(test)]
extern crate std;
#[cfg(test)]
mod capabilities;

pub mod adamw;
pub mod arguments;
pub mod bnb8;
mod config;
pub mod exports;
mod scalar;
pub use config::{
    InvalidOptimizer,
    OptimizerScalar,
    SgdConfig,
    TypedAdamWCoefficients,
};
pub use scalar::{
    AdamWCoefficients,
    AdamWConfig,
    InvalidAdamW,
};
