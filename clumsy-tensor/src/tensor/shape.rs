//! Checked metadata and shared view transformations. Non-contiguous
//! reshape-like views retain strides, record the ordinary reshape derivative
//! rule and are rejected inside capture.
use super::{
    Result,
    Tensor,
    TensorError,
};
use crate::dims::insertion_axis;
use crate::{
    Dim,
    DynLayout,
    LayoutError,
    capture::ShapeRule,
};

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
    /// Use `transpose(-2, -1)` for the last two axes (requires rank at least two).
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    /// let t = x.transpose(-2, -1)?;
    /// assert_eq!(t.shape(), [3, 2]);
    /// assert_eq!(t.get::<f32>(&[2, 1])?, 6.0);
    /// assert!(x.shares_storage(&t));
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn transpose(&self, first: impl Dim, second: impl Dim) -> Result<Self> {
        let first = first.to_index(self.layout(), "transpose")?;
        let second = second.to_index(self.layout(), "transpose")?;
        if first == second {
            return Ok(self.clone());
        }
        let mut axes = (0..self.rank()).collect::<crate::ShapeVec>();
        axes.swap(first, second);
        self.permute(axes.as_slice())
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
        let mut dims = self.layout().dims().collect::<crate::ShapeVec>();
        dims.insert(axis, 1);
        if self.layout().is_contiguous() {
            return self.reshape_with_shape(dims.as_slice(), &[], || ShapeRule::Unsqueeze { axis });
        }
        let mut strides = self.layout().strides().collect::<crate::ShapeVec>();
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
        let mut dims = self.layout().dims().collect::<crate::ShapeVec>();
        dims.remove(axis);
        if self.layout().is_contiguous() {
            return self.reshape_with_shape(dims.as_slice(), &[], || ShapeRule::Squeeze { axis });
        }
        let mut strides = self.layout().strides().collect::<crate::ShapeVec>();
        strides.remove(axis);
        self.strided_view(dims, strides, "squeeze of a non-contiguous view")
    }
    /// Remove every size-one axis.
    pub fn squeeze_all(&self) -> Result<Self> {
        if !self.layout().dims().any(|dim| dim == 1) {
            return self.capture_shape_alias(|| ShapeRule::SqueezeAll);
        }
        let (dims, strides): (crate::ShapeVec, crate::ShapeVec) = self
            .layout()
            .dims()
            .zip(self.layout().strides())
            .filter(|&(dim, _)| dim != 1)
            .unzip();
        if self.layout().is_contiguous() {
            return self.reshape_with_shape(dims.as_slice(), &[], || ShapeRule::SqueezeAll);
        }
        self.strided_view(dims, strides, "squeeze of a non-contiguous view")
    }
    /// Merge `start..=end` into one axis. Use `flatten(0, -1)` for every axis;
    /// a scalar is treated as a length-one vector for axis selection and output.
    /// Contiguous inputs reshape; other layouts merge only axes that
    /// are adjacent in memory and otherwise fail
    /// with `IncompatibleReshape`, so call [`Self::contiguous`] first.
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// let x = Tensor::from_slice(&[0u32; 24], &[2, 3, 4])?;
    /// assert_eq!(x.flatten(1, 2)?.shape(), [2, 12]);
    /// assert_eq!(x.flatten(0, -1)?.shape(), [24]);
    /// assert!(x.permute(&[2, 1, 0])?.flatten(0, 1).is_err());
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn flatten(&self, start: impl Dim, end: impl Dim) -> Result<Self> {
        if self.rank() == 0 {
            let vector = DynLayout::contiguous(&[1]).map_err(TensorError::from)?;
            start.to_index(&vector, "flatten")?;
            end.to_index(&vector, "flatten")?;
            return self.unsqueeze(0);
        }
        let start = start.to_index(self.layout(), "flatten")?;
        let end = end.to_index(self.layout(), "flatten")?;
        if start > end {
            return Err(crate::Error::new(TensorError::Layout(LayoutError::AxisOutOfBounds))
                .context(format!("flatten: start axis {start} is after end axis {end}")));
        }
        if start == end {
            return Ok(self.clone());
        }
        let dims = self.layout().dims().collect::<crate::ShapeVec>();
        let merged = dims[start..=end]
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or(TensorError::StorageBounds)?;
        let mut output_dims = crate::ShapeVec::from_slice(&dims[..start]);
        output_dims.push(merged);
        output_dims.extend_from_slice(&dims[end + 1..]);
        if self.layout().is_contiguous() {
            return self.reshape_with_shape(output_dims.as_slice(), &[], || ShapeRule::Flatten { start, end });
        }
        let strides = self.layout().strides().collect::<crate::ShapeVec>();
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
        let mut output_strides = crate::ShapeVec::from_slice(&strides[..start]);
        output_strides.push(run_stride);
        output_strides.extend_from_slice(&strides[end + 1..]);
        self.strided_view(output_dims, output_strides, "flatten of a non-contiguous view")
    }
    // Even a skipped squeeze makes a shape-dependent decision. Give capture an
    // explicit alias node so analysis can guard that decision across rebindings.
    // Ordinary execution retains the original handle without metadata work.
    fn capture_shape_alias(&self, shape: impl FnOnce() -> ShapeRule) -> Result<Self> {
        if !crate::capture::is_active() {
            return Ok(self.clone());
        }
        let output = self.capture_fresh_alias();
        crate::capture::record(
            || crate::capture::builtin::Identity {}.describe(shape()),
            &[self],
            &[],
            &output,
        )?;
        Ok(output)
    }
    /// A strided view with reshape semantics: the same values in a new logical
    /// shape without reading or copying them.
    fn strided_view(&self, dims: crate::ShapeVec, strides: crate::ShapeVec, action: &'static str) -> Result<Self> {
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
}
