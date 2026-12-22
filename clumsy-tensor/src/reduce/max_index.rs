//! Maximum along one axis together with the index it selected.

use super::{
    Extremum,
    extreme_index_on_owner,
};
use crate::{
    Dim,
    Result,
    Tensor,
};

/// Maximum along `axis` and the U32 index it was taken from, both retaining `axis` with extent one.
///
/// On equal values the lowest index wins, whatever the strict-math setting, and a NaN is selected
/// over other values (see [`extreme_index_on_owner`]). The value is gathered at that index, so its
/// derivative goes to the selected element alone, where [`max_to_shape`](super::max_to_shape)
/// shares it among equal winners. The index is untracked. Element types and derivative modes are
/// those of [`Tensor::gather`] for the values [`extreme_index_on_owner`] accepts. An empty axis has no
/// element to select and is refused.
pub async fn max_with_index(input: &Tensor, axis: impl Dim) -> Result<(Tensor, Tensor)> {
    let axis = axis.to_index(input.layout(), "max_with_index")?;
    if input.layout().dim(axis) == 0 {
        anyhow::bail!("max_with_index: axis {axis} is empty");
    }
    let indices = extreme_index_on_owner(input, axis, Extremum::Max, true).await?;
    let values = input.gather(&indices, axis).await?;
    Ok((values, indices))
}
