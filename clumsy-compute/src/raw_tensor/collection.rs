//! Shared metadata expanded into typed tensor views, not a device wire format.
use super::RawTensor;
use crate::{
    Contiguous,
    Layout,
    element::Axes,
    memory::Memory,
};

/// Per-tensor strides within a collection's shared domain. Axes retain their
/// concrete representation; `()` denotes a flat, contiguous output or input.
pub trait TensorStrides<D: Axes>: Copy {
    type Layout: Layout;
    fn layout(self, numel: usize, dimensions: D) -> Self::Layout;
}
impl<D: Axes, S: Axes> TensorStrides<D> for S {
    type Layout = (usize, D, S);
    #[inline(always)]
    fn layout(self, numel: usize, dimensions: D) -> Self::Layout {
        (numel, dimensions, self)
    }
}
impl<D: Axes> TensorStrides<D> for () {
    type Layout = Contiguous;
    #[inline(always)]
    fn layout(self, numel: usize, _dimensions: D) -> Contiguous {
        Contiguous::new(numel)
    }
}

/// Nonowning memory handles and independent strides sharing one count and shape.
///
/// `tensors` is a tuple of `(memory, strides)` pairs. Unlike a homogeneous array,
/// it preserves each element type, access permission and descriptor binding.
/// `get()` expands one, two or three pairs into a tuple of ordinary `RawTensor`
/// views. Expansion copies axes and memory handles, without reading tensor
/// data. Axes may be owned or borrowed; borrowed metadata must outlive the views.
/// `()` produces `Contiguous(numel)`, the flat output expected by mapping APIs;
/// explicit strides retain the shared dimensions and rank.
///
/// ```
/// use clumsy_compute::{RawTensorCollection, memory::Global};
/// let input = [2u32, 3, 5]; let mut output = [0u64; 3];
/// let collection = RawTensorCollection::new(3, [3],
///     ((Global::new(input.as_ptr()), [1]), (Global::new_mut(output.as_mut_ptr()), ())));
/// let (source, destination) = collection.get();
/// unsafe { source.map_scalar(&destination, u64::from); }
/// assert_eq!(output, [2, 3, 5]);
/// ```
///
/// Construction does not validate count/shape agreement, strides or storage.
/// The usual `RawTensor` unsafe access contracts apply to the expanded views.
/// Transport adapters select inline or external metadata before construction;
/// no metadata-mode branch is added to traversal. This is not a wire ABI.
pub struct RawTensorCollection<D: Axes, Tensors> {
    numel: usize,
    dimensions: D,
    tensors: Tensors,
}
impl<D: Axes, Tensors> RawTensorCollection<D, Tensors> {
    #[inline(always)]
    pub const fn new(numel: usize, dimensions: D, tensors: Tensors) -> Self {
        Self {
            numel,
            dimensions,
            tensors,
        }
    }
}

macro_rules! collection {
    ($($index:tt: $T:ident, $M:ident, $S:ident),+) => {
        impl<D: Axes, $($M, $S: TensorStrides<D>),+> RawTensorCollection<D, ($(($M, $S),)+)> {
            /// Expand the shared domain without erasing any memory-handle type.
            #[inline(always)]
            pub fn get<$($T),+>(&self) -> ($(RawTensor<$T, $S::Layout, $M>,)+)
            where $($M: Memory<$T>),+ {
                ($(RawTensor::new(self.tensors.$index.0,
                    self.tensors.$index.1.layout(self.numel, self.dimensions)),)+)
            }
        }
    };
}
collection!(0: T0, M0, S0);
collection!(0: T0, M0, S0, 1: T1, M1, S1);
collection!(0: T0, M0, S0, 1: T1, M1, S1, 2: T2, M2, S2);
