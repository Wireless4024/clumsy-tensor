use crate::IndexOp;
use clumsy_compute::{
    TypedKernel,
    element::packet::BoundAxes,
    memory::{
        Global,
        MemoryValue,
        ReadWrite,
    },
};

/// All pointers include their view's start offset. `axes` holds `rank` output
/// dimensions, source strides, index strides, then base strides, in elements.
/// Vector indices use zero non-axis strides. Output is contiguous and disjoint.
/// Read metadata may coalesce non-axis dimensions without changing flat output
/// order. A nonzero `read_slice` is the final, non-axis dimension: source stride
/// one and index stride zero. Zero selects scalar addressing. Updates ignore it.
/// `update_phase` is zero for a complete invocation. Scatter-add may use phase 1
/// to copy the base, then phase 2 to atomically accumulate the source. Both
/// phases use the same output in order, on one stream for native devices.
/// Phased packets use the atomic entry and require F32/F64, rank two, axis zero
/// and U32 logical extents; ordinary entries require phase zero.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct IndexArgs<I, T> {
    pub source: Global<T>,
    pub indices: Global<I>,
    pub base: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub axes: BoundAxes<4>,
    pub axis: u64,
    pub left: u64,
    pub source_dim: u64,
    pub output_dim: u64,
    pub right: u64,
    pub read_slice: u64,
    pub update_phase: u64,
}
impl<I, T> IndexArgs<I, T> {
    pub fn with_metadata(mut self, axes: *const u64) -> Self {
        self.axes = self.axes.with_metadata(Global::new(axes));
        self
    }
}
pub(crate) const VALIDATION_CHUNK: usize = 1024;

/// Number of independently initialized status words written by validation.
/// Empty input still writes one success word.
pub fn validation_status_count(len: usize) -> usize {
    len.div_ceil(VALIDATION_CHUNK).max(1)
}

/// Each logical chunk writes zero or its first invalid global position + 1.
/// `output` covers `validation_status_count(len)` words. The minimum nonzero
/// word identifies the first error; all zero words mean success.
/// `axes` is the indices' dimensions followed by their strides, in elements.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ValidateArgs<I> {
    pub indices: Global<I>,
    pub output: Global<u64, ReadWrite>,
    pub axes: BoundAxes<2>,
    pub len: u64,
    pub bound: u64,
}
impl<I> ValidateArgs<I> {
    pub fn new(indices: *const I, output: *mut u64, axes: *const u64, rank: usize, len: usize, bound: usize) -> Self {
        Self {
            indices: Global::new(indices),
            output: Global::new_mut(output),
            axes: BoundAxes::external(Global::new(axes), rank),
            len: len as u64,
            bound: bound as u64,
        }
    }
}
/// The integer maximum is a masked-out index, as in the reference Candle fork.
/// Every other index must be nonnegative and strictly below the axis extent.
pub trait IndexElement: MemoryValue {
    fn masked(self) -> bool;
    fn valid(self, bound: u64) -> bool;
    fn position(self) -> usize;
}
macro_rules! indices {($($ty:ty),+) => {$(impl IndexElement for $ty {
    #[inline(always)] fn masked(self)->bool {self==<$ty>::MAX}
    #[inline(always)] fn valid(self,bound:u64)->bool {(self as u64)<bound}
    #[inline(always)] fn position(self)->usize {self as usize}
})+};}
indices!(u8, u16, u32);
impl IndexElement for clumsy_compute::U24 {
    #[inline(always)]
    fn masked(self) -> bool {
        self.get() == Self::MAX
    }
    #[inline(always)]
    fn valid(self, bound: u64) -> bool {
        (self.get() as u64) < bound
    }
    #[inline(always)]
    fn position(self) -> usize {
        self.get() as usize
    }
}
impl IndexElement for i64 {
    #[inline(always)]
    fn masked(self) -> bool {
        self == Self::MAX
    }
    #[inline(always)]
    fn valid(self, bound: u64) -> bool {
        self >= 0 && (self as u64) < bound
    }
    #[inline(always)]
    fn position(self) -> usize {
        self as usize
    }
}
pub trait IndexValue: MemoryValue {
    fn zero() -> Self;
    fn add(self, value: Self) -> Self;
}
macro_rules! integers {($($ty:ty),+) => {$(impl IndexValue for $ty {
    #[inline(always)] fn zero()->Self {0}
    #[inline(always)] fn add(self,value:Self)->Self {self.wrapping_add(value)}
})+};}
integers!(u8, u16, u32, i64);
macro_rules! floats {($($ty:ty),+) => {$(impl IndexValue for $ty {
    #[inline(always)] fn zero()->Self {0.}
    #[inline(always)] fn add(self,value:Self)->Self {self+value}
})+};}
floats!(f32, f64);
macro_rules! narrow {($($ty:ty),+) => {$(impl IndexValue for $ty {
    #[inline(always)] fn zero()->Self {Self::from_bits(0)}
    #[inline(always)] fn add(self,value:Self)->Self {Self::from_f32(self.to_f32()+value.to_f32())}
})+};}
narrow!(clumsy_compute::F16, clumsy_compute::BF16);
pub trait ValidateKernel: IndexElement {
    const VALIDATE: TypedKernel<ValidateArgs<Self>>;
}
pub trait IndexKernel<T: IndexValue>: ValidateKernel {
    fn kernel(operation: IndexOp) -> TypedKernel<IndexArgs<Self, T>>;
    fn atomic_scatter_add() -> Option<TypedKernel<IndexArgs<Self, T>>> {
        None
    }
}
