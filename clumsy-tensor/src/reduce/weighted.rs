//! Weighted sums that carry their weight.

use crate::{
    Result,
    Tensor,
};

/// Weighted sum over the contracted axes with the weight it carries: `(Σ w·x, Σ w)`.
///
/// `weights` has the input's shape. The pair is a mean that has not been divided yet: adding two
/// pairs part by part and then dividing gives the mean over both. Each part is a
/// [`sum_to_shape`](super::sum_to_shape), with that sum's element types and derivative rules.
pub async fn weighted_sum_to_shape(
    input: &Tensor,
    weights: &Tensor,
    dims: impl crate::Axes,
) -> Result<(Tensor, Tensor)> {
    if !input.layout().dims().eq(weights.layout().dims()) {
        anyhow::bail!(
            "weighted_sum_to_shape: weights of shape {:?} do not match the input's {:?}",
            weights.layout().dims().collect::<Vec<_>>(),
            input.layout().dims().collect::<Vec<_>>()
        );
    }
    let sum = super::sum_to_shape(&input.mul(weights).await?, dims).await?;
    let weight = super::sum_to_shape(weights, dims).await?;
    Ok((sum, weight))
}

/// Weighted mean over the contracted axes: `Σ w·x / Σ w`.
///
/// With every weight equal to one this is [`mean_to_shape`](super::mean_to_shape). The quotient
/// is not guarded: a total weight of zero divides by zero.
pub async fn weighted_mean_to_shape(input: &Tensor, weights: &Tensor, dims: impl crate::Axes) -> Result<Tensor> {
    let (sum, weight) = weighted_sum_to_shape(input, weights, dims).await?;
    sum.div(&weight).await
}
