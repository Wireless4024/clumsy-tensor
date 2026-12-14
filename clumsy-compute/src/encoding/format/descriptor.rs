use super::*;

/// Physical metadata for a registered codec. A catalog grid describes a policy;
/// a descriptor obtained from an archive format retains its physical matrix.
#[derive(Clone, Copy, Debug)]
pub struct FormatDescriptor {
    pub name: &'static str,
    pub block_values: usize,
    pub block_bytes: usize,
    pub header_bytes: usize,
    pub block_alignment: usize,
    pub header_alignment: usize,
    pub(super) family: FormatFamily,
    extent: Extent,
}

#[derive(Clone, Copy, Debug)]
enum Extent {
    Blocks {
        format: QuantizedFormat,
        encode: bool,
        size: fn(&[usize]) -> Result<usize, BlockError>,
    },
    Policy(Fp8Grid),
    Matrix(Fp8BlockLayout),
}

impl FormatDescriptor {
    const fn new<B: IndexedDecode<f32>>(name: &'static str, family: FormatFamily, extent: Extent) -> Self {
        Self {
            name,
            family,
            extent,
            block_values: B::VALUES_PER_BLOCK,
            block_bytes: size_of::<B>(),
            header_bytes: B::HEADER_BYTES,
            block_alignment: align_of::<B>(),
            header_alignment: align_of::<B::Parameter>(),
        }
    }

    pub(super) const fn fixed<B: QuantizedBlock>(name: &'static str, family: FormatFamily, encode: bool) -> Self {
        Self::new::<B>(
            name,
            family,
            Extent::Blocks {
                format: B::FORMAT,
                encode,
                size: B::bytes_for_shape,
            },
        )
    }

    pub(super) const fn grid<B: IndexedDecode<f32>>(name: &'static str, family: FormatFamily, policy: Fp8Grid) -> Self {
        Self::new::<B>(name, family, Extent::Policy(policy))
    }

    pub(super) const fn with_layout(mut self, layout: Fp8BlockLayout) -> Self {
        self.extent = Extent::Matrix(layout);
        self
    }

    /// A codec capability, not a promise that a particular backend or CLI can encode it.
    pub const fn supports_encode(&self) -> bool {
        match self.extent {
            Extent::Blocks { encode, .. } => encode,
            Extent::Policy(grid) => grid.supports_encode(),
            Extent::Matrix(layout) => layout.grid.supports_encode(),
        }
    }

    /// Decode precision supported by this codec, independent of matrix dimensions
    /// and the consuming crate's feature or device availability.
    pub const fn supports_decode(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
    }

    /// Whether the physical representation follows a GGML block layout.
    pub const fn is_ggml(&self) -> bool {
        matches!(self.family, FormatFamily::Ggml)
    }

    /// Fixed formats can be used directly; indexed formats also need physical dimensions.
    pub const fn fixed_format(&self) -> Option<QuantizedFormat> {
        match self.extent {
            Extent::Blocks { format, .. } => Some(format),
            _ => None,
        }
    }

    /// Grid policies share a wire name but need not share an encoder.
    pub const fn grid_policy(&self) -> Option<Fp8Grid> {
        match self.extent {
            Extent::Blocks { .. } => None,
            Extent::Policy(grid) => Some(grid),
            Extent::Matrix(layout) => Some(layout.grid),
        }
    }

    /// Exact storage for this shape. For an unbound grid policy, supply the
    /// physical `[rows, columns]`; for an existing matrix its header determines
    /// the extent even if the logical tensor has been reshaped.
    pub fn bytes_for_shape(&self, dims: &[usize]) -> Result<usize, BlockError> {
        match self.extent {
            Extent::Blocks { size, .. } => size(dims),
            Extent::Policy(grid) => {
                let &[rows, columns] = dims else {
                    return Err(BlockError::Length);
                };
                Fp8BlockLayout::new(rows, columns, grid)?.byte_len()
            }
            Extent::Matrix(layout) => layout.bytes_for_shape(dims),
        }
    }
}
