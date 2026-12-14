//! Ordered Tensor slots shared by operation authoring, capture and NN outputs.
use crate::Tensor;

/// Visit every Tensor output in stable order, retaining repeated handles as
/// separate slots. Immutable and mutable visits must enumerate the same slots
/// in the same order. Custom result structs delegate to their Tensor fields.
/// This is traversal, not a promise of contiguous storage or owned reconstruction.
/// Deliberately not implemented for Future; constructing a future is not execution.
pub trait TensorOutputs {
    fn visit(&self, visitor: &mut dyn FnMut(&Tensor));
    fn visit_mut(&mut self, visitor: &mut dyn FnMut(&mut Tensor));
}
impl TensorOutputs for Tensor {
    fn visit(&self, visitor: &mut dyn FnMut(&Tensor)) {
        visitor(self);
    }
    fn visit_mut(&mut self, visitor: &mut dyn FnMut(&mut Tensor)) {
        visitor(self);
    }
}
impl<T: TensorOutputs> TensorOutputs for Vec<T> {
    fn visit(&self, visitor: &mut dyn FnMut(&Tensor)) {
        for value in self {
            value.visit(visitor);
        }
    }
    fn visit_mut(&mut self, visitor: &mut dyn FnMut(&mut Tensor)) {
        for value in self {
            value.visit_mut(visitor);
        }
    }
}
impl<T: TensorOutputs, const N: usize> TensorOutputs for [T; N] {
    fn visit(&self, visitor: &mut dyn FnMut(&Tensor)) {
        for value in self {
            value.visit(visitor);
        }
    }
    fn visit_mut(&mut self, visitor: &mut dyn FnMut(&mut Tensor)) {
        for value in self {
            value.visit_mut(visitor);
        }
    }
}
impl<A: TensorOutputs, B: TensorOutputs> TensorOutputs for (A, B) {
    fn visit(&self, visitor: &mut dyn FnMut(&Tensor)) {
        self.0.visit(visitor);
        self.1.visit(visitor);
    }
    fn visit_mut(&mut self, visitor: &mut dyn FnMut(&mut Tensor)) {
        self.0.visit_mut(visitor);
        self.1.visit_mut(visitor);
    }
}
