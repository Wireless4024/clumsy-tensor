//! GGML block codecs, packed products, and their launch planners.
#![no_std]
#![cfg_attr(feature = "ggml", feature(stmt_expr_attributes))]
#![cfg_attr(all(feature = "ggml", not(clumsy_cuda)), feature(adt_const_params))]
#![cfg_attr(feature = "ggml", allow(incomplete_features))]
#![cfg_attr(all(feature = "ggml", clumsy_cuda), feature(abi_ptx, asm_experimental_arch))]
#![cfg_attr(all(feature = "ggml", clumsy_hip), feature(abi_gpu_kernel, asm_experimental_arch))]
#![cfg_attr(clumsy_hip, allow(improper_gpu_kernel_arg))]

#[cfg(feature = "ggml")]
clumsy_compute::device_runtime!(
    capabilities = clumsy_compute::image::Capabilities {
        dense: clumsy_compute::image::DenseMma::NONE,
        mmq: clumsy_compute::nn::quantized::ggml::I8_MMQ,
    }
);
#[cfg(not(feature = "ggml"))]
clumsy_compute::device_runtime!();

#[cfg(feature = "ggml")]
pub mod block_codec;
#[cfg(feature = "ggml")]
mod packed;
#[cfg(feature = "ggml")]
pub use packed::*;
