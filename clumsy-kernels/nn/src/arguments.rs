//! By-value matrix ABI shared by host and native entries.
use clumsy_compute::memory::{
    Global,
    ReadWrite,
};

/// Sources are already offset to their logical origins. External metadata is
/// batch dimensions, lhs batch strides, then rhs batch strides, all in elements.
/// Matrix strides preserve transposes, padding and read-only broadcast views.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct MatmulArgs<T> {
    pub lhs: Global<T>,
    pub rhs: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub lhs_strides: [u64; 2],
    pub rhs_strides: [u64; 2],
    pub axes: Global<u64>,
    pub batch_rank: u64,
}
impl<T> MatmulArgs<T> {
    pub fn with_metadata(mut self, axes: *const u64) -> Self {
        self.axes = Global::new(axes);
        self
    }
}

/// NN's host and native ABI exposes raw Global memory handles.
impl<T> clumsy_compute::nn::Dense<T> for MatmulArgs<T> {
    type Dim = u64;
    type LhsMemory = Global<T>;
    type RhsMemory = Global<T>;
    type OutputMemory = Global<T, ReadWrite>;
    type AxesMemory = Global<u64>;
    fn lhs(&self) -> Self::LhsMemory {
        self.lhs
    }
    fn rhs(&self) -> Self::RhsMemory {
        self.rhs
    }
    fn output(&self) -> Self::OutputMemory {
        self.output
    }
    fn len(&self) -> u64 {
        self.len
    }
    fn m(&self) -> u64 {
        self.m
    }
    fn n(&self) -> u64 {
        self.n
    }
    fn k(&self) -> u64 {
        self.k
    }
    fn lhs_strides(&self) -> [u64; 2] {
        self.lhs_strides
    }
    fn rhs_strides(&self) -> [u64; 2] {
        self.rhs_strides
    }
    fn axes(&self) -> Self::AxesMemory {
        self.axes
    }
    fn batch_rank(&self) -> u64 {
        self.batch_rank
    }
}
