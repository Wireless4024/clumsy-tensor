//! Shared launch packet for decoded and packed weight products.
use crate::memory::{
    Global,
    ReadWrite,
};

/// Logical RHS offsets/strides count decoded scalars, not blocks or bytes.
/// The RHS address always points at the start of its complete block allocation.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct QuantizedMatmulArgs<T> {
    pub lhs: Global<T>,
    pub rhs: Global<u8>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub lhs_strides: [u64; 2],
    pub rhs_strides: [u64; 2],
    pub axes: Global<u64>,
    pub batch_rank: u64,
    pub rhs_offset: u64,
}
impl<T> QuantizedMatmulArgs<T> {
    /// Reuse dense shape/broadcast preparation without giving encoded storage
    /// a fictitious scalar pointer. The dense RHS address is ignored.
    pub fn new(
        args: impl crate::nn::gemm::Dense<
            T,
            Dim = u64,
            LhsMemory = Global<T>,
            OutputMemory = Global<T, ReadWrite>,
            AxesMemory = Global<u64>,
        >,
        rhs: *const u8,
        rhs_offset: usize,
    ) -> Self {
        Self {
            lhs: args.lhs(),
            rhs: Global::new(rhs),
            output: args.output(),
            len: args.len(),
            m: args.m(),
            n: args.n(),
            k: args.k(),
            lhs_strides: args.lhs_strides(),
            rhs_strides: args.rhs_strides(),
            axes: args.axes(),
            batch_rank: args.batch_rank(),
            rhs_offset: rhs_offset as u64,
        }
    }
    pub fn with_metadata(mut self, axes: *const u64) -> Self {
        self.axes = Global::new(axes);
        self
    }
}
