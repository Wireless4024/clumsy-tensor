//! CONV transport: the checked host geometry and numerical entry of every
//! convolution, pooling, column and resize argument packet.
use crate::{
    Result,
    Tensor,
    storage::Allocation,
};
use clumsy_compute::TypedKernel;

/// Callers supply Prepared* geometry (or its matching first-order adjoint).
/// Native admission happens even for empty output. No native input is copied to
/// the host; storage guards and the module owner retain resources for submission.
pub(crate) fn launch<A>(
    inputs: &[&Tensor],
    bytes: usize,
    kernel: TypedKernel<A>,
    operation: &'static str,
    bind: impl Fn(&[usize], usize) -> A,
) -> Result<Allocation> {
    super::family::launch(
        super::family::Family::Conv,
        inputs,
        bytes,
        &[],
        kernel,
        operation,
        |p, out, _| bind(p, out),
    )
}
