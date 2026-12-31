//! Checked metadata-only dense bitcasts. Numerical conversion lives in cast.rs.
use super::{
    Tensor,
    TensorError,
};
use crate::storage::Allocation;
use crate::{
    DType,
    DynLayout,
    LayoutError,
    Result,
    Storage,
};

// Explicitly reviewed all-bit-pattern representations. MemoryValue alone does
// not grant this permission (padded FP4 is the counterexample). Expansion limbs
// are public primitive arrays; normalization/finite arithmetic is not implied.
pub(crate) fn alignment(dtype: DType) -> Option<usize> {
    match dtype {
        DType::U8 | DType::I8 | DType::F8E4M3FN | DType::F8E5M2 | DType::F8E8M0FNU => Some(1),
        DType::U16 | DType::I16 | DType::F16 | DType::BF16 => Some(align_of::<u16>()),
        DType::U32 | DType::I32 | DType::F32 => Some(align_of::<u32>()),
        DType::U64 | DType::I64 | DType::F64 => Some(align_of::<u64>()),
        DType::C64 | DType::FloatExpansion32 { .. } => Some(align_of::<f32>()),
        DType::C128 | DType::FloatExpansion64 { .. } => Some(align_of::<f64>()),
        // Coefficient limbs and signed scales admit every bit pattern.
        DType::DECIMAL128 | DType::DECIMAL512 | DType::CDECIMAL128 | DType::CDECIMAL512 => Some(align_of::<u32>()),
        _ => None,
    }
}

pub(super) fn validate_alignment(storage: &Storage, dtype: DType, offset: usize, empty: bool) -> Result<()> {
    let alignment = alignment(dtype).ok_or(TensorError::Reinterpret {
        from: storage.dtype(),
        to: dtype,
        reason: "destination representation is not supported for arbitrary bit patterns",
    })?;
    if empty {
        return Ok(());
    }
    let bytes = dtype.storage_bytes(offset).ok_or(TensorError::StorageBounds)?;
    // Alignment checks inspect metadata/address only, never the leased bytes.
    // Value access through the resulting alias still checks its range permission.
    let allocation = storage.read_unchecked_ranges()?;
    let aligned = match &*allocation {
        // The actual stable address may exceed its allocation's guaranteed
        // alignment. Never change that original Layout used by the owner on Drop.
        Allocation::Cpu(value) => value.as_ptr().wrapping_add(bytes).addr().is_multiple_of(alignment),
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => storage.alignment() >= alignment && bytes.is_multiple_of(alignment),
    };
    if !aligned {
        return Err(TensorError::Reinterpret {
            from: storage.dtype(),
            to: dtype,
            reason: "view address is not aligned for the destination dtype",
        }
        .into());
    }
    Ok(())
}

impl Tensor {
    /// View the same native-order bits as another dtype, without copying,
    /// converting numbers, normalizing expansion limbs, or launching a kernel.
    /// Use [`Self::to_dtype`] for numerical conversion.
    ///
    /// Equal element widths preserve shape and strides. When widths differ the
    /// input must be contiguous, and only the last axis is resized by its byte
    /// extent. Rank is preserved, including a resulting length-one axis. A
    /// rank-zero scalar is treated as `[1]` when its width changes. Each row must
    /// contain a whole number of destination elements; `[7] U8 -> F32` fails.
    /// Use [`Self::reinterpret_with_shape`] to specify a different rank or a
    /// separate component axis.
    ///
    /// The byte offset must be representable in destination elements and the
    /// address aligned for that dtype. Integer/floating primitives except padded
    /// FP4, registered real and complex decimals, C64/C128 and nonzero
    /// FloatExpansion32/64 limb counts are admitted targets.
    /// Encoded quantized storage is not a dense bitcast source. Bitcasts use
    /// native byte order; [`crate::bytes::to_le_bytes`] is a separate byte encoding.
    ///
    /// A dtype change rejects tracked inputs, including inside `no_grad`; call
    /// [`Self::detach`] explicitly. No bitcast derivative or straight-through
    /// estimator is inferred. Same-dtype identity retains its history. Dtype
    /// changes during forward capture are currently unsupported.
    ///
    /// ```
    /// use clumsy_tensor::{DType, Tensor};
    /// use core::num::NonZeroU32;
    /// let input = Tensor::from_slice(&[1f32, 0.25, 0.0625, 0.015625], &[4])?;
    /// let expansion = input.reinterpret(DType::FloatExpansion32 { limbs: NonZeroU32::new(4).unwrap() })?;
    /// let words = expansion.reinterpret(DType::U64)?;
    /// let bytes = words.reinterpret(DType::U8)?;
    /// assert!(expansion.layout().dims().eq([1]));
    /// assert!(words.layout().dims().eq([2]));
    /// assert!(bytes.layout().dims().eq([16]));
    /// assert!(bytes.shares_storage(&input));
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn reinterpret(&self, dtype: DType) -> Result<Self> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        let (source_width, target_width) = self.reinterpret_widths(dtype)?;
        let layout = if source_width == target_width {
            self.layout().clone()
        } else {
            if !self.layout().is_contiguous() {
                return Err(self.reinterpret_error(
                    dtype,
                    "changing element width requires contiguous input; call contiguous() first",
                ));
            }
            let mut dims = self.layout().dims().collect::<crate::ShapeVec>();
            if dims.is_empty() {
                dims.push(1);
            }
            let last = dims.last_mut().expect("scalar promoted to one axis");
            let bytes = last
                .checked_mul(source_width)
                .ok_or(TensorError::Layout(LayoutError::ArithmeticOverflow))?;
            if !bytes.is_multiple_of(target_width) {
                return Err(self.reinterpret_error(
                    dtype,
                    "last-axis byte extent is not divisible by the destination element width",
                ));
            }
            *last = bytes / target_width;
            DynLayout::contiguous(dims.as_slice()).map_err(TensorError::from)?
        };
        self.reinterpret_view(dtype, layout, source_width, target_width)
    }

    /// Bitcast a contiguous view into an explicit shape with exactly the same
    /// logical byte extent. For example FE32x4 `[m,n]` can expose F32 `[m,n,4]`,
    /// and F32 `[m,n,4]` can group back into FE32x4 `[m,n]` without copying.
    /// Alignment, representation, offset, capture, and gradient restrictions are
    /// the same as [`Self::reinterpret`]. A same-dtype request uses the ordinary
    /// differentiable [`Self::reshape`].
    pub fn reinterpret_with_shape(&self, dtype: DType, dims: &[usize]) -> Result<Self> {
        if dtype == self.dtype() {
            return self.reshape(dims);
        }
        let (source_width, target_width) = self.reinterpret_widths(dtype)?;
        if !self.layout().is_contiguous() {
            return Err(self.reinterpret_error(
                dtype,
                "an explicit bitcast shape requires contiguous input; call contiguous() first",
            ));
        }
        let layout = DynLayout::contiguous(dims).map_err(TensorError::from)?;
        let source_bytes = self
            .numel()
            .checked_mul(source_width)
            .ok_or(TensorError::Layout(LayoutError::ArithmeticOverflow))?;
        let target_bytes = layout
            .numel()
            .checked_mul(target_width)
            .ok_or(TensorError::Layout(LayoutError::ArithmeticOverflow))?;
        if source_bytes != target_bytes {
            return Err(self.reinterpret_error(dtype, "explicit shape must preserve the exact logical byte extent"));
        }
        self.reinterpret_view(dtype, layout, source_width, target_width)
    }

    /// Group a final `[real, imaginary]` axis of F32, F64, Decimal128 or
    /// Decimal512 values without copying. Components must be adjacent;
    /// the origin and every used outer stride must be whole pairs. Like
    /// [`Self::reinterpret`], this rejects tracked inputs and forward capture.
    pub fn view_as_complex(&self) -> Result<Self> {
        let dtype = match self.dtype() {
            DType::F32 => DType::C64,
            DType::F64 => DType::C128,
            DType::DECIMAL128 => DType::CDECIMAL128,
            DType::DECIMAL512 => DType::CDECIMAL512,
            dtype => {
                return Err(TensorError::UnsupportedOperation {
                    operation: "view_as_complex",
                    dtype,
                }
                .into());
            }
        };
        let (source, target) = self.reinterpret_widths(dtype)?;
        let mut dims = self.layout().dims().collect::<crate::ShapeVec>();
        // Empty contiguous layouts have zero strides and no pairs to split.
        let empty = self.is_empty();
        if dims.pop() != Some(2) || (!empty && self.layout().stride(dims.len()) != 1) {
            return Err(self.reinterpret_error(dtype, "complex values need a final axis of two adjacent components"));
        }
        let mut strides = crate::ShapeVec::new();
        for (&dim, stride) in dims.iter().zip(self.layout().strides()) {
            if !empty && dim > 1 && !stride.is_multiple_of(2) {
                return Err(self.reinterpret_error(dtype, "complex outer strides must span whole pairs"));
            }
            strides.push(stride / 2);
        }
        self.reinterpret_view(dtype, DynLayout::strided(&dims, &strides)?, source, target)
    }

    /// Expose the real and imaginary components as a final size-two axis.
    /// This is a strided alias, not a conversion that drops the imaginary part.
    pub fn view_as_real(&self) -> Result<Self> {
        self.complex_components(None)
    }

    /// Real component of a complex tensor, sharing its storage.
    pub fn real(&self) -> Result<Self> {
        self.complex_components(Some(0))
    }

    /// Imaginary component of a complex tensor, sharing its storage.
    pub fn imag(&self) -> Result<Self> {
        self.complex_components(Some(1))
    }

    fn complex_components(&self, component: Option<usize>) -> Result<Self> {
        let dtype = self
            .dtype()
            .complex_component()
            .ok_or(TensorError::UnsupportedOperation {
                operation: "view_as_real",
                dtype: self.dtype(),
            })?;
        self.reinterpret_widths(dtype)?;
        self.component_view(dtype, 2, component)
    }

    // Private copy adapter: expose every raw limb, including for strided views.
    // The caller owns graph/capture policy; this view is never published as an op.
    pub(crate) fn composite_components(&self) -> Result<(Self, usize)> {
        let (dtype, limbs) = match self.dtype() {
            DType::C64 => (DType::U32, 2),
            DType::C128 => (DType::U64, 2),
            DType::FloatExpansion32 { limbs } => (DType::U32, limbs.get() as usize),
            DType::FloatExpansion64 { limbs } => (DType::U64, limbs.get() as usize),
            dtype @ (DType::BigDecimal { .. } | DType::ComplexDecimal { .. }) => (
                DType::U32,
                dtype.storage_bytes(1).ok_or(TensorError::StorageBounds)? / size_of::<u32>(),
            ),
            dtype => {
                return Err(TensorError::UnsupportedOperation {
                    operation: "composite components",
                    dtype,
                }
                .into());
            }
        };
        self.storage().require_dense("composite components")?;
        Ok((self.component_view(dtype, limbs, None)?, limbs))
    }

    // A single component keeps the original rank and needs no intermediate
    // pair layout. An empty view keeps its valid origin even for the imaginary part.
    fn component_view(&self, dtype: DType, limbs: usize, component: Option<usize>) -> Result<Self> {
        let mut dims = self.layout().dims().collect::<crate::ShapeVec>();
        let empty = self.layout().is_empty();
        // Unused strides cannot affect an address and need not be representable
        // after scaling (singleton/empty layouts may legitimately use usize::MAX).
        let mut strides = self
            .layout()
            .dims()
            .zip(self.layout().strides())
            .map(|(dim, stride)| {
                if empty || dim == 1 {
                    Ok(0)
                } else {
                    stride
                        .checked_mul(limbs)
                        .ok_or(TensorError::Layout(LayoutError::ArithmeticOverflow))
                }
            })
            .collect::<core::result::Result<crate::ShapeVec, _>>()?;
        if component.is_none() {
            dims.push(limbs);
            strides.push(1);
        }
        let layout = DynLayout::strided(&dims, &strides)?;
        let shift = if empty { 0 } else { component.unwrap_or(0) };
        let offset = self
            .start_offset()
            .checked_mul(limbs)
            .and_then(|offset| offset.checked_add(shift))
            .ok_or(TensorError::StorageBounds)?;
        Self::validate(self.storage(), &layout, offset, dtype)?;
        validate_alignment(self.storage(), dtype, offset, layout.is_empty())?;
        Ok(Self::new(self.0.storage.clone(), layout, offset, Some(dtype)))
    }

    fn reinterpret_error(&self, dtype: DType, reason: &'static str) -> crate::Error {
        TensorError::Reinterpret {
            from: self.dtype(),
            to: dtype,
            reason,
        }
        .into()
    }
    fn reinterpret_widths(&self, dtype: DType) -> Result<(usize, usize)> {
        crate::capture::reject("dtype reinterpretation inside forward capture")?;
        self.storage().require_dense("reinterpret")?;
        if self.requires_grad() {
            return Err(TensorError::BackwardNotSupported {
                operation: "reinterpret",
            }
            .into());
        }
        let target_width = dtype.storage_bytes(1).ok_or_else(|| {
            self.reinterpret_error(
                dtype,
                "destination dtype must have a nonzero, representable element width",
            )
        })?;
        if alignment(dtype).is_none() {
            return Err(self.reinterpret_error(
                dtype,
                "destination representation is not supported for arbitrary bit patterns",
            ));
        }
        Ok((self.dtype().size_in_bytes(), target_width))
    }
    fn reinterpret_view(
        &self,
        dtype: DType,
        layout: DynLayout,
        source_width: usize,
        target_width: usize,
    ) -> Result<Self> {
        let byte_offset = self
            .start_offset()
            .checked_mul(source_width)
            .ok_or(TensorError::StorageBounds)?;
        if !byte_offset.is_multiple_of(target_width) {
            return Err(self.reinterpret_error(dtype, "byte offset is not divisible by the destination element width"));
        }
        let offset = byte_offset / target_width;
        Self::validate(self.storage(), &layout, offset, dtype)?;
        validate_alignment(self.storage(), dtype, offset, layout.is_empty())?;
        Ok(Self::new(self.0.storage.clone(), layout, offset, Some(dtype)))
    }
}
