//! Reusable dense GEMM compute algorithms. The kernel family owns launch policy,
//! descriptors and exported names; compute owns full-tile arithmetic/staging.
//! Like other compute algorithms, all unsafe entrypoints assume caller-validated
//! buffer extents, nonaliasing, workgroup configuration and aligned tile domains.
use crate::memory::Writable;

/// Read ahead on tiled global-to-scratch transfers, independent of the math mode or layout.
const COPY_PREFETCH: crate::memory::L2Prefetch = crate::memory::L2Prefetch::B128;

/// The storage-independent matrix view consumed by a GEMM worker. A concrete
/// NN kernel argument supplies its fields, but no kernel ABI is required here.
#[allow(
    clippy::len_without_is_empty,
    reason = "kernel matrix descriptor, not a collection API"
)]
pub trait Dense<T> {
    /// Logical M/N/K coordinates, independent of storage lengths and strides.
    type Dim: Copy;
    type LhsMemory: crate::memory::Memory<T>;
    type RhsMemory: crate::memory::Memory<T>;
    type OutputMemory: crate::memory::Memory<T, Access: Writable>;
    type AxesMemory: crate::memory::Memory<u64>;
    fn lhs(&self) -> Self::LhsMemory;
    fn rhs(&self) -> Self::RhsMemory;
    fn output(&self) -> Self::OutputMemory;
    fn len(&self) -> u64;
    fn m(&self) -> Self::Dim;
    fn n(&self) -> Self::Dim;
    fn k(&self) -> Self::Dim;
    fn lhs_strides(&self) -> [u64; 2];
    fn rhs_strides(&self) -> [u64; 2];
    fn axes(&self) -> Self::AxesMemory;
    fn batch_rank(&self) -> u64;
    /// Element offsets of matrix `batch` in the two operands, counting
    /// matrices in the flattened batch order with the last axis fastest. A
    /// packet that keeps its batch axes anywhere but in `axes` answers from
    /// where it keeps them.
    ///
    /// # Safety
    /// `batch` is in range and the packet's batch metadata is readable and
    /// describes both operands.
    #[inline(always)]
    unsafe fn batch_offsets(&self, batch: usize) -> (usize, usize) {
        unsafe { super::batch_offsets(self.axes(), self.batch_rank() as usize, batch) }
    }
}

pub mod geometry;
pub use geometry::{
    AluElement,
    AluGemm,
    MmaGemm,
};
mod dispatch;
pub use dispatch::{
    Alu,
    GemmConfig,
    GemmDispatch,
    GemmInvocation,
    GemmRequirements,
    GemmWork,
    Mma,
    Shape,
};
pub mod alu;
pub mod arithmetic;
pub mod bias;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub mod cooperative;
pub mod decimal;
pub mod direct;
pub mod fallback;
pub mod fragment;
pub mod fused;
pub mod mma;
pub mod overlap;
pub mod reference;
pub mod splitk;

#[cfg(all(test, feature = "alloc"))]
mod tests;
