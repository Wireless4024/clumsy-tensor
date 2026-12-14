//! Kernel entries for fill, copy, random sampling, dropout, casts, block codecs, sorting and scans.
#![no_std]
#![feature(stmt_expr_attributes)]
#![cfg_attr(clumsy_cuda, feature(abi_ptx))]
#![cfg_attr(clumsy_hip, feature(abi_gpu_kernel))]
#![cfg_attr(clumsy_hip, allow(improper_gpu_kernel_arg))]

clumsy_compute::device_runtime!();

mod cast_pairs;
mod expansion_pairs;

pub mod arguments;
pub mod block_codec;
pub mod cast;
pub mod checked_cast;
pub mod copy;
pub mod dropout;
pub mod exports;
pub mod fill;
pub mod rng;
pub mod row_sort;
#[cfg(any(clumsy_cuda, clumsy_hip, feature = "alloc"))]
pub mod sort;
// Native pointers in the packet are not logical shader resource bindings.
#[cfg(not(clumsy_spirv))]
pub mod upload_many;

cfg_if::cfg_if! {
    if #[cfg(all(feature = "alloc", clumsy_host))] {
        extern crate alloc;
        mod prepare;
        pub use prepare::PreparedCopy;
    }
}
