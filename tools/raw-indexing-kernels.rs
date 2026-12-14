//! Compile the same controls exercised by the CPU tests, without LTO.
#![no_std]
#![allow(unsafe_op_in_unsafe_fn)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx))]
#[path = "../clumsy-compute/tests/common/raw_indexing_kernels.rs"]
mod kernels;
