//! Opt-in BF16 autocast for ordinary dense projections.
use crate::DType;
use core::future::Future;

clumsy_runtime::task_local! { static BF16_PROJECTIONS: (); }

/// Poll the forward and loss with BF16 autocast for dense `matmul` with or without bias
/// and ordinary `clumsy_nn::Linear`. Call backward outside this scope.
/// Only F32/BF16 operands are eligible. Casts are tracked Tensor operations;
/// they do not replace stored parameters or change a leaf's gradient dtype.
/// Explicit GEMM modes, packed weights and other operations keep their own policies.
pub fn autocast_bf16<F: Future>(work: F) -> impl Future<Output = F::Output> {
    BF16_PROJECTIONS.scope((), work)
}

/// Whether an ordinary **dense** projection of these dtypes uses BF16 in this
/// task. Module placement checks can decide eligibility from weight metadata
/// before materializing the weights. Packed/explicit-policy paths must bypass it.
pub fn casts_dense_projection(lhs: DType, rhs: DType, bias: Option<DType>) -> bool {
    let eligible = |dtype| matches!(dtype, DType::F32 | DType::BF16);
    BF16_PROJECTIONS.try_with(|_| ()).is_some() && eligible(lhs) && eligible(rhs) && bias.is_none_or(eligible)
}
