//! Transformer-specific kernel entry points and checked argument preparation.
//!
//! The caller owns the tensors, model state and host GPU runtime.
#![no_std]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx))]
#![cfg_attr(target_arch = "amdgpu", feature(abi_gpu_kernel))]
#![cfg_attr(target_arch = "amdgpu", allow(improper_gpu_kernel_arg))]

clumsy_compute::device_runtime!();

pub mod delta_conv;
pub mod delta_gates;
pub mod delta_norm;
pub mod delta_qkv;
pub mod gated_delta;
