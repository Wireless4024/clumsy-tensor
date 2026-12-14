//! Device entries for the non-tensor compute showcases, grouped by showcase.
//! Every device target compiles all of them: the artifact is one module, `misc`, and
//! the host crate's features select which pipelines use it. The scan and sort
//! bodies are `clumsy_compute::{scan, sort}`: the zstd frame kernel fuses the
//! sort phases and the BPE kernels use the scan's work item helpers. The device
//! entries here match the data family's, whose host descriptors clumsy-misc
//! dispatches.
#![no_std]
#![cfg_attr(clumsy_cuda, feature(abi_ptx))]
#![cfg_attr(clumsy_hip, feature(abi_gpu_kernel))]
#![cfg_attr(clumsy_hip, allow(improper_gpu_kernel_arg))]

clumsy_compute::device_runtime!();

pub mod bpe;
pub mod clock;
pub mod lz;
pub mod scan;
pub mod sort;
pub mod zstd;
