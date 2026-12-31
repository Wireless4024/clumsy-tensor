//! Attention, dense products, rotary, spectral and triangular kernels with shared CPU/device arithmetic.
#![no_std]
#![feature(adt_const_params)]
#![allow(incomplete_features)]
#![cfg_attr(clumsy_cuda, feature(abi_ptx, asm_experimental_arch, loop_hints))]
#![cfg_attr(clumsy_hip, feature(abi_gpu_kernel, asm_experimental_arch, loop_hints))]
#![cfg_attr(clumsy_spirv, feature(loop_hints))]
#![cfg_attr(clumsy_hip, allow(improper_gpu_kernel_arg))]

clumsy_compute::device_runtime!();

// Caller-owned CPU arrays retain the packet alignment of GPU shared storage.
#[cfg(clumsy_host)]
#[repr(C, align(16))]
pub(crate) struct Aligned<T>(pub T);

pub mod arguments;
pub mod cache;
#[cfg(not(clumsy_spirv))]
pub mod flash;
pub mod gemm;
pub mod rotary;
pub mod spectral;
#[cfg(any(clumsy_host, clumsy_spirv))]
pub mod stream;
pub mod triangular;

cfg_if::cfg_if! {
    if #[cfg(all(feature = "alloc", not(any(clumsy_cuda, clumsy_hip))))] {
        extern crate alloc;
        mod prepare;
        pub use prepare::{MatmulTraversal, PreparedMatmul, PrepareError};
    }
}
