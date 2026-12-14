//! Reference matrix kernels with one shared CPU/device numerical path.
#![no_std]
#![feature(adt_const_params)]
#![allow(incomplete_features)]
#![feature(stmt_expr_attributes)]
#![cfg_attr(clumsy_cuda, feature(abi_ptx, asm_experimental_arch, loop_hints))]
#![cfg_attr(clumsy_hip, feature(abi_gpu_kernel, asm_experimental_arch, loop_hints))]
#![cfg_attr(clumsy_hip, allow(improper_gpu_kernel_arg))]

clumsy_compute::device_runtime!(capabilities = matmul::mma::IMAGE_CAPABILITIES);

// Caller-owned CPU arrays retain the packet alignment of GPU shared storage.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
#[repr(C, align(16))]
pub(crate) struct Aligned<T>(pub T);

pub mod arguments;
pub mod exports;
pub mod fp8;
pub mod matmul;
pub mod paged;
pub mod quantized;
pub mod rotary;
pub mod spectral;
pub mod triangular;

cfg_if::cfg_if! {
    if #[cfg(all(feature = "alloc", not(any(clumsy_cuda, clumsy_hip))))] {
        extern crate alloc;
        mod prepare;
        pub use prepare::{MatmulTraversal, PreparedMatmul, PrepareError};
    }
}
