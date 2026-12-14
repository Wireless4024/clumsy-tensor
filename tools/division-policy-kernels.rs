//! Compile the same policy fixtures used by compute's CPU tests.
#![no_std]
#![allow(unsafe_op_in_unsafe_fn)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx))]
#[path = "../clumsy-compute/tests/common/division_policy_kernels.rs"]
mod kernels;
