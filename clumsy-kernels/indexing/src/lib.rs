//! Checked indexing: independent output positions for reads, with 16-byte
//! copies for aligned slices. CPU/CUDA/HIP scatter selects the greatest source
//! position in block-shared storage, then writes its value or the untouched base.
//! Oversized/resource-limited scatter retains serial axis lanes.
//! Additive paths use shared lists or serial lanes; large row-major floating
//! scatter-add uses a base-copy phase followed by atomic addition on CPU/CUDA/HIP.
//! SPIR-V binds the external axis planes as read-only storage. Updates use
//! serial axis lanes, not cooperative scratch or phased floating-point atomics.
#![no_std]
#![cfg_attr(clumsy_cuda, feature(abi_ptx))]
#![cfg_attr(clumsy_hip, feature(abi_gpu_kernel))]
#![cfg_attr(clumsy_hip, allow(improper_gpu_kernel_arg))]

clumsy_compute::device_runtime!();
pub mod arguments;
pub mod backward;
pub mod exports;
mod grouping;
pub mod operations;
mod update_execution;
#[cfg(all(feature = "alloc", not(any(clumsy_cuda, clumsy_hip))))]
extern crate alloc;
#[cfg(all(feature = "alloc", not(any(clumsy_cuda, clumsy_hip))))]
mod prepare;
#[cfg(all(feature = "alloc", not(any(clumsy_cuda, clumsy_hip))))]
pub use prepare::{
    IndexError,
    PreparedIndex,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexOp {
    IndexSelect,
    Gather,
    Scatter,
    ScatterAdd,
    IndexAdd,
}
impl IndexOp {
    pub fn updates(self) -> bool {
        matches!(self, Self::Scatter | Self::ScatterAdd | Self::IndexAdd)
    }
    pub fn vector_indices(self) -> bool {
        matches!(self, Self::IndexSelect | Self::IndexAdd)
    }
}
