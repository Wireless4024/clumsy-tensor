//! Argument projections for unary native and descriptor-backed packets.
pub use clumsy_compute::element::MappingAxes;
use clumsy_compute::memory::{
    Memory,
    Writable,
};

pub trait UnaryMapping<T, P, U = T>: MappingAxes<2> {
    type Input: Memory<T>;
    type Output: Memory<U, Access: Writable>;
    fn input(&self) -> Self::Input;
    fn output(&self) -> Self::Output;
    /// Proven signed-32-bit count/offsets: dimensions, strides, multipliers, shifts.
    fn prepared_axes(&self) -> Option<(usize, &[[u32; crate::arguments::INLINE_AXIS_CAP]; 4])> {
        None
    }
}
