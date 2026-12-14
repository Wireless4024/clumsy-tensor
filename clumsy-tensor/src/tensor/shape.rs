//! Shape conveniences composed from the existing view, permute, narrow and cat
//! paths. Nothing here reads values; only `stack` allocates numerical storage,
//! through concatenation. Non-contiguous reshape-like views keep their strides,
//! record the ordinary reshape derivative rule, and are rejected inside capture.
use super::{
    Result,
    Tensor,
    TensorError,
};
use crate::{
    Dim,
    DynLayout,
    LayoutError,
    capture::ShapeRule,
};
use anyhow::{
    Context,
    ensure,
};

/// Resolve an axis that may equal the rank (append), as `unsqueeze` and `stack`
/// accept. Negative axes count back from the output rank, so `-1` appends.
fn insertion_axis(layout: &DynLayout, axis: impl Dim, op: &'static str) -> Result<usize> {
    let probe = vec![1usize; layout.rank() + 1];
    let probe = DynLayout::contiguous(&probe).map_err(TensorError::from)?;
    axis.to_index(&probe, op)
}

impl Tensor {
    /// Logical dimensions, outermost first. The layout stores dimensions in a
    /// compact form, so this allocates one vector; iterate `layout().dims()` to
    /// avoid the allocation.
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    /// assert_eq!(x.shape(), [2, 3]);
    /// assert_eq!(x.rank(), 2);
    /// assert_eq!(x.dim(-1)?, 3);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn shape(&self) -> Vec<usize> {
        self.layout().dims().collect()
    }
    /// Number of logical axes; a scalar has rank zero.
    #[inline]
    pub fn rank(&self) -> usize {
        self.layout().rank()
    }
    /// Extent of one axis. Negative axes count back from the rank.
    pub fn dim(&self, axis: impl Dim) -> Result<usize> {
        let axis = axis.to_index(self.layout(), "dim")?;
        Ok(self.layout().dim(axis))
    }

    /// Swap two axes as a shared view; this is [`Self::permute`] with the other
    /// axes in place, so derivative and capture behavior are permute's.
    pub fn transpose(&self, first: impl Dim, second: impl Dim) -> Result<Self> {
        let first = first.to_index(self.layout(), "transpose")?;
        let second = second.to_index(self.layout(), "transpose")?;
        if first == second {
            return Ok(self.clone());
        }
        let mut axes = (0..self.rank()).collect::<Vec<_>>();
        axes.swap(first, second);
        self.permute(axes)
    }
    /// Swap the last two axes; ranks below two are errors.
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    /// let t = x.t()?;
    /// assert_eq!(t.shape(), [3, 2]);
    /// assert_eq!(t.get::<f32>(&[2, 1])?, 6.0);
    /// assert!(x.shares_storage(&t));
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn t(&self) -> Result<Self> {
        let rank = self.rank();
        if rank < 2 {
            return Err(crate::Error::new(TensorError::Layout(LayoutError::AxisOutOfBounds))
                .context(format!("t requires rank at least two, got {rank}")));
        }
        self.transpose(rank - 2, rank - 1)
    }

    /// Insert a size-one axis at `axis`, which may equal the rank; `-1` appends.
    /// Contiguous inputs reshape; other layouts keep their strides as a view.
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3])?;
    /// assert_eq!(x.unsqueeze(0)?.shape(), [1, 3]);
    /// assert_eq!(x.unsqueeze(-1)?.shape(), [3, 1]);
    /// assert_eq!(x.unsqueeze(1)?.squeeze(1)?.shape(), [3]);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn unsqueeze(&self, axis: impl Dim) -> Result<Self> {
        let axis = insertion_axis(self.layout(), axis, "unsqueeze")?;
        let mut dims = self.shape();
        dims.insert(axis, 1);
        if self.layout().is_contiguous() {
            return self.reshape_with_shape(&dims, &[], || ShapeRule::Unsqueeze { axis });
        }
        let mut strides = self.layout().strides().collect::<Vec<_>>();
        let stride = if axis < self.rank() {
            dims[axis + 1]
                .checked_mul(strides[axis])
                .ok_or(TensorError::StorageBounds)?
        } else {
            1
        };
        strides.insert(axis, stride);
        self.strided_view(dims, strides, "unsqueeze of a non-contiguous view")
    }
    /// Remove `axis` when its extent is one; other extents return the same view.
    pub fn squeeze(&self, axis: impl Dim) -> Result<Self> {
        let axis = axis.to_index(self.layout(), "squeeze")?;
        if self.layout().dim(axis) != 1 {
            return self.capture_shape_alias(|| ShapeRule::Squeeze { axis });
        }
        let mut dims = self.shape();
        dims.remove(axis);
        if self.layout().is_contiguous() {
            return self.reshape_with_shape(&dims, &[], || ShapeRule::Squeeze { axis });
        }
        let mut strides = self.layout().strides().collect::<Vec<_>>();
        strides.remove(axis);
        self.strided_view(dims, strides, "squeeze of a non-contiguous view")
    }
    /// Remove every size-one axis.
    pub fn squeeze_all(&self) -> Result<Self> {
        if !self.layout().dims().any(|dim| dim == 1) {
            return self.capture_shape_alias(|| ShapeRule::SqueezeAll);
        }
        let (dims, strides): (Vec<_>, Vec<_>) = self
            .layout()
            .dims()
            .zip(self.layout().strides())
            .filter(|&(dim, _)| dim != 1)
            .unzip();
        if self.layout().is_contiguous() {
            return self.reshape_with_shape(&dims, &[], || ShapeRule::SqueezeAll);
        }
        self.strided_view(dims, strides, "squeeze of a non-contiguous view")
    }
    /// Merge the axes `start..=end` into one. Contiguous inputs reshape; other
    /// layouts merge only axes that are adjacent in memory and otherwise fail
    /// with `IncompatibleReshape`, so call [`Self::contiguous`] first.
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// let x = Tensor::from_slice(&[0u32; 24], &[2, 3, 4])?;
    /// assert_eq!(x.flatten(1, 2)?.shape(), [2, 12]);
    /// assert_eq!(x.flatten_all()?.shape(), [24]);
    /// assert!(x.permute(&[2, 1, 0])?.flatten(0, 1).is_err());
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn flatten(&self, start: impl Dim, end: impl Dim) -> Result<Self> {
        let start = start.to_index(self.layout(), "flatten")?;
        let end = end.to_index(self.layout(), "flatten")?;
        if start > end {
            return Err(crate::Error::new(TensorError::Layout(LayoutError::AxisOutOfBounds))
                .context(format!("flatten: start axis {start} is after end axis {end}")));
        }
        if start == end {
            return Ok(self.clone());
        }
        let dims = self.shape();
        let merged = dims[start..=end]
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or(TensorError::StorageBounds)?;
        let mut output_dims = dims[..start].to_vec();
        output_dims.push(merged);
        output_dims.extend_from_slice(&dims[end + 1..]);
        if self.layout().is_contiguous() {
            return self.reshape_with_shape(&output_dims, &[], || ShapeRule::Flatten { start, end });
        }
        let strides = self.layout().strides().collect::<Vec<_>>();
        // The merged axes must form one strided run. Size-one axes and empty
        // domains impose no constraint on their strides.
        let mut run_stride = strides[end];
        if self.numel() != 0 {
            let mut next: Option<usize> = None;
            for axis in (start..=end).rev() {
                if dims[axis] == 1 {
                    continue;
                }
                match next {
                    None => run_stride = strides[axis],
                    Some(inner) => {
                        let expected = dims[inner]
                            .checked_mul(strides[inner])
                            .ok_or(TensorError::StorageBounds)?;
                        if strides[axis] != expected {
                            return Err(crate::Error::new(TensorError::Layout(LayoutError::IncompatibleReshape))
                                .context(format!(
                                    "flatten: axes {start}..={end} are not adjacent in memory; call contiguous() first"
                                )));
                        }
                    }
                }
                next = Some(axis);
            }
        }
        let mut output_strides = strides[..start].to_vec();
        output_strides.push(run_stride);
        output_strides.extend_from_slice(&strides[end + 1..]);
        self.strided_view(output_dims, output_strides, "flatten of a non-contiguous view")
    }
    /// Merge every axis into one; a scalar becomes a one-element vector.
    pub fn flatten_all(&self) -> Result<Self> {
        match self.rank() {
            0 => self.unsqueeze(0),
            1 => Ok(self.clone()),
            rank => self.flatten(0, rank - 1),
        }
    }
    /// Reshape to another Tensor's logical shape without reading its values.
    /// The source must be contiguous with the same number of elements. Only the
    /// source contributes numerical values and gradients. During capture the
    /// reference must already be an input/state boundary or a recorded result;
    /// its shape relationship is retained separately from numerical inputs.
    pub fn reshape_like(&self, reference: &Tensor) -> Result<Self> {
        self.reshape_with_shape(&reference.shape(), &[reference], || ShapeRule::ReshapeLike {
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
    /// use clumsy_tensor::Tensor;
    /// let x = Tensor::from_slice(&[0f32; 24], &[2, 3, 4])?;
    /// let flat = x.flatten(0, 1)?;
    /// assert_eq!(flat.unflatten_like(0, &x, 0, 1)?.shape(), [2, 3, 4]);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn unflatten_like(&self, axis: impl Dim, reference: &Tensor, start: impl Dim, end: impl Dim) -> Result<Self> {
        let axis = axis.to_index(self.layout(), "unflatten_like")?;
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
            extent == self.layout().dim(axis),
            "unflatten_like reference dimensions do not match the source axis extent"
        );
        let mut dims = self.shape();
        dims.splice(axis..=axis, reference.layout().dims().skip(start).take(end - start + 1));
        self.reshape_with_shape(&dims, &[reference], || ShapeRule::UnflattenLike {
            axis,
            reference: 0,
            start,
            end,
        })
    }
    /// Broadcast to another Tensor's logical shape without reading its values.
    /// Broadcasting and gradients use the ordinary [`Self::broadcast_as`]
    /// contract. During capture the reference must already be an input/state
    /// boundary or a recorded result; it is only a shape dependency.
    pub fn broadcast_like(&self, reference: &Tensor) -> Result<Self> {
        self.broadcast_with_shape(&reference.shape(), &[reference], || ShapeRule::BroadcastLike {
            reference: 0,
        })
    }
    // Even a skipped squeeze makes a shape-dependent decision. Give capture an
    // explicit alias node so analysis can guard that decision across rebindings.
    // Ordinary execution retains the original handle without metadata work.
    fn capture_shape_alias(&self, shape: impl FnOnce() -> ShapeRule) -> Result<Self> {
        if !crate::capture::is_active() {
            return Ok(self.clone());
        }
        let output = self.capture_fresh_alias();
        crate::capture::view("clumsy.identity", || serde_json::json!({}), self, &output, shape)?;
        Ok(output)
    }
    /// A strided view with reshape semantics: the same values in a new logical
    /// shape without reading or copying them.
    fn strided_view(&self, dims: Vec<usize>, strides: Vec<usize>, action: &'static str) -> Result<Self> {
        crate::reject_capture(action)?;
        let layout = DynLayout::strided(&dims, &strides).map_err(TensorError::from)?;
        let output = self.view_unrecorded(layout, self.start_offset())?;
        let output = if crate::autograd::recording() && self.requires_grad() {
            crate::autograd::builtin::shape(output, self, crate::autograd::builtin::Shape::Reshape)?
        } else {
            output
        };
        Ok(output)
    }

    /// Join equally shaped inputs along a new axis, which may equal the rank;
    /// `-1` appends. Each input is unsqueezed, then [`Self::cat`] packs them,
    /// so dtype, owner, derivative and capture behavior are cat's.
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// # clumsy_runtime::block_on(async {
    /// let a = Tensor::from_slice(&[1.0f32, 2.0], &[2])?;
    /// let b = Tensor::from_slice(&[3.0f32, 4.0], &[2])?;
    /// let rows = Tensor::stack(&[&a, &b], 0).await?;
    /// assert_eq!(rows.shape(), [2, 2]);
    /// let columns = Tensor::stack(&[&a, &b], -1).await?;
    /// assert_eq!(columns.as_slice::<f32>()?, &[1.0, 3.0, 2.0, 4.0]);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub async fn stack(inputs: &[&Self], axis: impl Dim) -> Result<Self> {
        let first = *inputs.first().context("stack needs at least one input")?;
        let axis = insertion_axis(first.layout(), axis, "stack")?;
        let mut expanded = Vec::with_capacity(inputs.len());
        for input in inputs {
            expanded.push(input.unsqueeze(axis)?);
        }
        Self::cat(&expanded.iter().collect::<Vec<_>>(), axis)
            .await
            .context("stack")
    }
    /// Split one axis into views of at most `size` elements each; the last view
    /// may be shorter. An empty axis yields one empty view.
    pub fn split(&self, size: usize, axis: impl Dim) -> Result<Vec<Self>> {
        let axis = axis.to_index(self.layout(), "split")?;
        ensure!(size > 0, "split size must be positive");
        let extent = self.layout().dim(axis);
        let mut pieces = Vec::with_capacity(extent.div_ceil(size).max(1));
        let mut start = 0;
        while start < extent {
            let length = size.min(extent - start);
            pieces.push(self.narrow(axis, start, length)?);
            start += length;
        }
        if pieces.is_empty() {
            pieces.push(self.narrow(axis, 0, 0)?);
        }
        Ok(pieces)
    }
    /// Split one axis into up to `chunks` views of equal size, with the last
    /// view shorter when the extent does not divide evenly; fewer views are
    /// returned when the extent is smaller than `chunks`.
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// let x = Tensor::from_slice(&[1u32, 2, 3, 4, 5], &[5])?;
    /// let parts = x.chunk(2, 0)?;
    /// assert_eq!(parts.len(), 2);
    /// assert_eq!(parts[1].as_slice::<u32>()?, &[4, 5]);
    /// assert_eq!(x.split(2, 0)?.len(), 3);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn chunk(&self, chunks: usize, axis: impl Dim) -> Result<Vec<Self>> {
        ensure!(chunks > 0, "chunk count must be positive");
        let axis = axis.to_index(self.layout(), "chunk")?;
        let extent = self.layout().dim(axis);
        if extent == 0 {
            return Ok(vec![self.narrow(axis, 0, 0)?]);
        }
        self.split(extent.div_ceil(chunks), axis)
    }
}
