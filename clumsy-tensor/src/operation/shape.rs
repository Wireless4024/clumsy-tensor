//! Reference-shaped views, splitting and packing. [`split`] and [`chunk`]
//! share storage; [`cat`], [`stack`] and [`gather_rows`] pack independent values.
pub use crate::data::{
    composition::{
        TensorSlice,
        cat,
    },
    rows::gather_rows,
};
use crate::{
    Dim,
    Result,
    Tensor,
    TensorError,
    capture::ShapeRule,
    dims::insertion_axis,
};
use anyhow::{
    Context,
    ensure,
};

/// Reshape to another Tensor's logical shape without reading its values.
/// The source must be contiguous with the same number of elements. Only the
/// source contributes numerical values and gradients. During capture the
/// reference must already be an input/state boundary or a recorded result;
/// its shape relationship is retained separately from numerical inputs.
pub fn reshape_like(input: &Tensor, reference: &Tensor) -> Result<Tensor> {
    input.reshape_with_shape(&reference.shape(), &[reference], || ShapeRule::ReshapeLike {
        reference: 0,
    })
}

/// Replace `axis` with the inclusive `start..=end` shape range from a
/// reference Tensor. Its product must equal the source axis extent, and the
/// source must be contiguous. Reference values and gradients are unused.
/// During capture the reference must already be an input/state boundary or
/// a recorded result, so analysis can retain the shape dependency.
///
/// ```
/// use clumsy_tensor::{Tensor, operation::shape::unflatten_like};
/// let x = Tensor::from_slice(&[0f32; 24], &[2, 3, 4])?;
/// let flat = x.flatten(0, 1)?;
/// assert_eq!(unflatten_like(&flat, 0, &x, 0, 1)?.shape(), [2, 3, 4]);
/// # Ok::<(), clumsy_tensor::Error>(())
/// ```
pub fn unflatten_like(
    input: &Tensor,
    axis: impl Dim,
    reference: &Tensor,
    start: impl Dim,
    end: impl Dim,
) -> Result<Tensor> {
    let axis = axis.to_index(input.layout(), "unflatten_like")?;
    let start = start.to_index(reference.layout(), "unflatten_like")?;
    let end = end.to_index(reference.layout(), "unflatten_like")?;
    ensure!(
        start <= end,
        "unflatten_like start axis {start} is after end axis {end}"
    );
    let extent = reference
        .layout()
        .dims()
        .skip(start)
        .take(end - start + 1)
        .try_fold(1usize, |extent, dim| extent.checked_mul(dim))
        .ok_or(TensorError::StorageBounds)?;
    ensure!(
        extent == input.layout().dim(axis),
        "unflatten_like reference dimensions do not match the source axis extent"
    );
    let mut dims = input.shape();
    dims.splice(axis..=axis, reference.layout().dims().skip(start).take(end - start + 1));
    input.reshape_with_shape(&dims, &[reference], || ShapeRule::UnflattenLike {
        axis,
        reference: 0,
        start,
        end,
    })
}

/// Broadcast to another Tensor's logical shape without reading its values.
/// Broadcasting and gradients use the ordinary [`Tensor::broadcast_as`]
/// contract. During capture the reference must already be an input/state
/// boundary or a recorded result; it is only a shape dependency.
pub fn broadcast_like(input: &Tensor, reference: &Tensor) -> Result<Tensor> {
    input.broadcast_with_shape(&reference.shape(), &[reference], || ShapeRule::BroadcastLike {
        reference: 0,
    })
}

/// Join equally shaped inputs along a new axis, which may equal the rank;
/// `-1` appends. Each input is unsqueezed, then [`cat`] packs them,
/// so dtype, owner, derivative and capture behavior are cat's.
///
/// ```
/// use clumsy_tensor::{Tensor, operation::shape::stack};
/// # clumsy_runtime::block_on(async {
/// let a = Tensor::from_slice(&[1.0f32, 2.0], &[2])?;
/// let b = Tensor::from_slice(&[3.0f32, 4.0], &[2])?;
/// let rows = stack(&[&a, &b], 0).await?;
/// assert_eq!(rows.shape(), [2, 2]);
/// let columns = stack(&[a, b], -1).await?;
/// assert_eq!(columns.as_slice::<f32>()?, &[1.0, 3.0, 2.0, 4.0]);
/// # Ok::<(), clumsy_tensor::Error>(())
/// # })?;
/// # Ok::<(), clumsy_tensor::Error>(())
/// ```
pub async fn stack(inputs: impl TensorSlice, axis: impl Dim) -> Result<Tensor> {
    let first = inputs.get(0).context("stack needs at least one input")?;
    let axis = insertion_axis(first.layout(), axis, "stack")?;
    let mut expanded = Vec::with_capacity(inputs.len());
    for input in inputs.tensors() {
        expanded.push(input.unsqueeze(axis)?);
    }
    cat(&expanded, axis).await.context("stack")
}

/// Split one axis into views of at most `size` elements each; the last view
/// may be shorter. An empty axis yields one empty view.
pub fn split(input: &Tensor, size: usize, axis: impl Dim) -> Result<Box<[Tensor]>> {
    let axis = axis.to_index(input.layout(), "split")?;
    ensure!(size > 0, "split size must be positive");
    let extent = input.layout().dim(axis);
    let mut pieces = Vec::with_capacity(extent.div_ceil(size).max(1));
    let mut start = 0;
    while start < extent {
        let length = size.min(extent - start);
        pieces.push(input.narrow(axis, start, length)?);
        start += length;
    }
    if pieces.is_empty() {
        pieces.push(input.narrow(axis, 0, 0)?);
    }
    Ok(pieces.into_boxed_slice())
}

/// Split one axis into up to `chunks` views of equal size, with the last
/// view shorter when the extent does not divide evenly; fewer views are
/// returned when the extent is smaller than `chunks`. An empty axis yields
/// one empty view.
///
/// ```
/// use clumsy_tensor::{Tensor, operation::shape::{chunk, split}};
/// let x = Tensor::from_slice(&[1u32, 2, 3, 4, 5], &[5])?;
/// let parts = chunk(&x, 2, 0)?;
/// assert_eq!(parts.len(), 2);
/// assert_eq!(parts[1].as_slice::<u32>()?, &[4, 5]);
/// assert_eq!(split(&x, 2, 0)?.len(), 3);
/// # Ok::<(), clumsy_tensor::Error>(())
/// ```
pub fn chunk(input: &Tensor, chunks: usize, axis: impl Dim) -> Result<Box<[Tensor]>> {
    ensure!(chunks > 0, "chunk count must be positive");
    let axis = axis.to_index(input.layout(), "chunk")?;
    let extent = input.layout().dim(axis);
    split(input, extent.div_ceil(chunks).max(1), axis)
}
