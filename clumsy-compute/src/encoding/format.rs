//! The single catalog of physical quantization identities and block geometry.
//! Tensor and NN consume this metadata; they do not reimplement byte counts.
use super::{
    Block,
    BlockError,
    Decode,
    IndexedDecode,
};
use super::{
    BlockScaledF8E4M3FN,
    Fp8BlockLayout,
    Fp8Grid,
    ScaledF8E4M3FN,
    ScaledF8E5M2,
};
use super::{
    IQ1_M,
    IQ1_S,
    IQ2_S,
    IQ2_XS,
    IQ2_XXS,
    IQ3_S,
    IQ3_XXS,
    IQ4_XS,
    Q2_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_0,
};
use crate::{
    DType,
    memory::MemoryValue,
};
use core::mem::{
    align_of,
    size_of,
};

mod descriptor;
pub use descriptor::FormatDescriptor;

pub(super) fn shape_values(dims: &[usize]) -> Result<usize, BlockError> {
    dims.iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d).ok_or(BlockError::Overflow))
}

fn channel_row(dims: &[usize]) -> Option<usize> {
    match dims {
        &[_, channels, 1] | &[_, channels, 1, 1] => Some(channels),
        _ => None,
    }
}

pub trait QuantizedBlock: Block + Decode<f32> + MemoryValue {
    const FORMAT: QuantizedFormat;
    /// Exact extent of complete fixed blocks. Native pointwise kernels store
    /// channel rows, not rows along their trailing singleton spatial dimension.
    fn bytes_for_shape(dims: &[usize]) -> Result<usize, BlockError> {
        let values = shape_values(dims)?;
        let block = <Self as IndexedDecode<f32>>::VALUES_PER_BLOCK;
        if block == 0 {
            return Err(BlockError::Length);
        }
        if values != 0 {
            let row = channel_row(dims)
                .or_else(|| dims.last().copied())
                .ok_or(BlockError::Length)?;
            if !row.is_multiple_of(block) {
                return Err(BlockError::RowLength {
                    format: Self::FORMAT.name(),
                    block,
                    row,
                });
            }
        }
        if values > isize::MAX as usize {
            return Err(BlockError::Overflow);
        }
        super::validate_layout::<Self>()?;
        (values / block)
            .checked_mul(size_of::<Self>())
            .and_then(|n| n.checked_add(Self::HEADER_BYTES))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(BlockError::Overflow)
    }
    fn values_for_bytes(bytes: usize) -> Result<usize, BlockError> {
        super::validate_layout::<Self>()?;
        let payload = bytes.checked_sub(Self::HEADER_BYTES).ok_or(BlockError::Length)?;
        if !payload.is_multiple_of(size_of::<Self>()) {
            return Err(BlockError::Length);
        }
        (payload / size_of::<Self>())
            .checked_mul(<Self as IndexedDecode<f32>>::VALUES_PER_BLOCK)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(BlockError::Overflow)
    }
    /// Validate an entire stream of this concrete physical block type.
    /// Geometry is common; each Block owns the interpretation of its contents.
    fn validate_bytes(bytes: &[u8]) -> Result<usize, BlockError> {
        if !cfg!(target_endian = "little") {
            return Err(BlockError::UnsupportedEndianness);
        }
        let values = Self::values_for_bytes(bytes.len())?;
        let header = Self::HEADER_BYTES;
        Self::validate_header(&bytes[..header])?;
        Self::validate_payload(&bytes[header..])?;
        Ok(values)
    }
    /// Validate serialized shared metadata once; never interpret header bytes
    /// as payload blocks. Default is for headerless GGML and S8 codecs.
    fn validate_header(_header: &[u8]) -> Result<(), BlockError> {
        Ok(())
    }
    /// Receives PAYLOAD bytes only, a whole number of physical blocks.
    /// File import may call this on a contiguous, block-aligned fragment.
    fn validate_payload(bytes: &[u8]) -> Result<(), BlockError>;
}

fn validate_fixed_fragment<B: QuantizedBlock>(offset: usize, bytes: &[u8]) -> Result<(), BlockError> {
    offset.checked_add(bytes.len()).ok_or(BlockError::Overflow)?;
    let payload = if offset == 0 {
        let (header, payload) = bytes.split_at_checked(B::HEADER_BYTES).ok_or(BlockError::HeaderSize)?;
        B::validate_header(header)?;
        payload
    } else {
        let position = offset.checked_sub(B::HEADER_BYTES).ok_or(BlockError::HeaderSize)?;
        if !position.is_multiple_of(size_of::<B>()) {
            return Err(BlockError::PayloadAlignment);
        }
        bytes
    };
    if !payload.len().is_multiple_of(size_of::<B>()) {
        return Err(BlockError::Length);
    }
    B::validate_payload(payload)
}

#[derive(Clone, Copy, Debug)]
enum FormatFamily {
    Ggml,
    Fp8,
}

// Identity, physical block geometry and direct dispatch do not depend on the layout value.
macro_rules! format_identities {($($variant:ident $(($layout:ty))? => $block:ident, $name:literal [$family:ident, $stem:ident, $direct:tt $(, $reason:literal)?]),+ $(,)?)=>{
    #[derive(Clone,Copy,Debug,Eq,PartialEq)]
    #[cfg_attr(feature="serde",derive(serde::Serialize,serde::Deserialize))]
    #[non_exhaustive]
    #[allow(non_camel_case_types)]
    pub enum QuantizedFormat {$ (
        #[cfg_attr(feature="serde",serde(rename=$name))]
        $variant $(($layout))?,
    )+
    }
    /// Register F32, F16 and BF16 block kernels in the image that owns `marker`.
    /// Every format in the family exports decoders; only direct encoders get
    /// `clumsy_quantize_*` entries. Grid encoding has a different packet.
    #[macro_export]
    macro_rules! register_block_codecs {
        ($image:ident, $marker:ty) => {
            $crate::encoding::codec::__register_block_codecs! {
                $crate, $marker, $image; $($family $stem $block $direct $($reason)?;)+
            }
        };
        ($image:ident, $marker:ty, custom = $entries:tt) => {
            $crate::encoding::codec::__register_block_codecs! {
                $crate, $marker, $image, $entries; $($family $stem $block $direct $($reason)?;)+
            }
        };
    }
    /// Dispatch a format to `visit!(Ggml | Fp8, BlockType)`; the visitor supplies
    /// the result and decides whether its crate supports the family.
    /// `with_quantized_block!(format, decode, visit, fallback)` includes the indexed
    /// FP8 grid. `direct_encode` selects only fixed blocks with source encoders:
    /// a grid requires a separate encoder with its layout. An unhandled format
    /// evaluates `fallback`. The format expression is evaluated once.
    #[macro_export]
    macro_rules! with_quantized_block {
        (@select $f:ident, $b:ident, false, direct_encode, $visit:ident, $fallback:expr) => { $fallback };
        (@select $f:ident, $b:ident, true, direct_encode, $visit:ident, $fallback:expr) => { $visit!($f, $crate::encoding::$b) };
        (@select $f:ident, $b:ident, $enc:tt, decode, $visit:ident, $fallback:expr) => { $visit!($f, $crate::encoding::$b) };
        ($format:expr, $mode:ident, $visit:ident, $fallback:expr) => {
            match $format {
                $($crate::encoding::QuantizedFormat::$variant {..} =>
                    $crate::with_quantized_block!(@select $family, $block, $direct, $mode, $visit, $fallback),)+
                _ => $fallback,
            }
        };
    }
};}

macro_rules! catalog {(
    $($variant:ident => $block:ident, $name:literal [$family:ident, $stem:ident, encode = $encode:tt $(, shader_encode_exclude = $reason:literal)?]),+;
    indexed $grid:ident($layout:ty) => $code:ident, $wire:literal [$grid_family:ident, $grid_stem:ident; $($policy:ident),+] $(,)?
) => {
    format_identities!(
        $($variant => $block, $name [$family, $stem, $encode $(, $reason)?],)+
        $grid($layout) => $code, $wire [$grid_family, $grid_stem, false],
    );
    $(impl $block {
        pub const DESCRIPTOR: FormatDescriptor = FormatDescriptor::fixed::<Self>($name, FormatFamily::$family, $encode);
    })+
    impl $code {
        const fn grid_descriptor(grid: Fp8Grid) -> FormatDescriptor {
            FormatDescriptor::grid::<Self>($wire, FormatFamily::$grid_family, grid)
        }
    }
    impl Fp8Grid {
        pub const ALL: &[Self] = &[$(Self::$policy),+];
    }
    impl QuantizedFormat {
        /// All registered fixed codecs and grid policies, independent of tensor dimensions.
        pub const ALL: &[FormatDescriptor] = &[$($block::DESCRIPTOR,)+ $($code::grid_descriptor(Fp8Grid::$policy)),+];

        pub const fn descriptor(self) -> FormatDescriptor {
            match self {
                $(Self::$variant => $block::DESCRIPTOR,)+
                Self::$grid(layout) => $code::grid_descriptor(layout.grid).with_layout(layout),
            }
        }
        /// Look up a fixed-block codec by its short or serialized name. Indexed
        /// formats need explicit grid geometry and cannot be selected by name alone.
        pub fn from_block_name(name: &str) -> Option<Self> {
            match name {
                $(stringify!($stem) | $name => Some(Self::$variant),)+
                _ => None,
            }
        }
        pub fn values_for_bytes(self,bytes:usize)->Result<usize,BlockError> {
            match self { $(Self::$variant=><$block as QuantizedBlock>::values_for_bytes(bytes),)+
                Self::$grid(layout)=>layout.values_for_bytes(bytes) }
        }
        /// Runtime dispatch uses the same per-Block validator as static callers.
        pub fn validate_bytes(self,bytes:&[u8])->Result<usize,BlockError> {
            match self { $(Self::$variant=><$block as QuantizedBlock>::validate_bytes(bytes),)+Self::$grid(layout)=>layout.validate_bytes(bytes)}
        }
        /// Validate the one shared header, independently of payload fragments.
        pub fn validate_header_bytes(self,bytes:&[u8])->Result<(),BlockError> {
            if bytes.len()!=self.header_bytes() {return Err(BlockError::HeaderSize);}
            match self { $(Self::$variant=><$block as QuantizedBlock>::validate_header(bytes),)+Self::$grid(layout)=>layout.validate_header(bytes)}
        }
        /// Validate bytes at an offset from the start of encoded storage, including its header.
        /// Fixed formats require the whole header at offset zero and whole payload blocks;
        /// the caller checks the total extent. Indexed layouts validate each region in place.
        pub fn validate_fragment(self, offset: usize, bytes: &[u8]) -> Result<(), BlockError> {
            match self {
                $(Self::$variant => validate_fixed_fragment::<$block>(offset, bytes),)+
                Self::$grid(layout) => layout.validate_fragment(offset, bytes),
            }
        }
    }
};}
catalog!(
    Q8_0 => Q8_0, "ggml.q8_0.v1" [Ggml, q8_0, encode = true],
    IQ1_S => IQ1_S, "ggml.iq1_s.v1" [Ggml, iq1_s, encode = false],
    IQ1_M => IQ1_M, "ggml.iq1_m.v1" [Ggml, iq1_m, encode = false],
    IQ2_XXS => IQ2_XXS, "ggml.iq2_xxs.v1" [Ggml, iq2_xxs, encode = false],
    IQ2_XS => IQ2_XS, "ggml.iq2_xs.v1" [Ggml, iq2_xs, encode = false],
    IQ2_S => IQ2_S, "ggml.iq2_s.v1" [Ggml, iq2_s, encode = false],
    IQ3_XXS => IQ3_XXS, "ggml.iq3_xxs.v1" [Ggml, iq3_xxs, encode = false],
    IQ3_S => IQ3_S, "ggml.iq3_s.v1" [Ggml, iq3_s, encode = false],
    IQ4_XS => IQ4_XS, "ggml.iq4_xs.v1" [Ggml, iq4_xs, encode = true, shader_encode_exclude = "IQ4 fit requires private byte arrays"],
    Q2_K => Q2_K, "ggml.q2_k.v1" [Ggml, q2_k, encode = false],
    Q4_K => Q4_K, "ggml.q4_k.v1" [Ggml, q4_k, encode = true, shader_encode_exclude = "affine K fit requires private byte arrays"],
    Q5_K => Q5_K, "ggml.q5_k.v1" [Ggml, q5_k, encode = true, shader_encode_exclude = "affine K fit requires private byte arrays"],
    Q6_K => Q6_K, "ggml.q6_k.v1" [Ggml, q6_k, encode = true, shader_encode_exclude = "Q6 fit requires private byte arrays"],
    ScaledF8E4M3FN => ScaledF8E4M3FN, "fp8.e4m3fn.tensor-f32.v1" [Fp8, scaled_f8e4m3fn, encode = true],
    ScaledF8E5M2 => ScaledF8E5M2, "fp8.e5m2.tensor-f32.v1" [Fp8, scaled_f8e5m2, encode = true];
    indexed BlockScaledF8E4M3FN(Fp8BlockLayout) => BlockScaledF8E4M3FN, "fp8.e4m3fn.block-f32.v1" [Fp8, block_scaled_f8e4m3fn; Cell128, Row128, Row32, FullRow],
);

impl QuantizedFormat {
    pub const fn name(self) -> &'static str {
        self.descriptor().name
    }
    pub const fn block_values(self) -> usize {
        self.descriptor().block_values
    }
    pub const fn block_bytes(self) -> usize {
        self.descriptor().block_bytes
    }
    pub const fn header_bytes(self) -> usize {
        self.descriptor().header_bytes
    }
    pub const fn block_alignment(self) -> usize {
        self.descriptor().block_alignment
    }
    pub const fn header_alignment(self) -> usize {
        self.descriptor().header_alignment
    }
    pub const fn supports_encode(self) -> bool {
        self.descriptor().supports_encode()
    }
    pub fn bytes_for_shape(self, dims: &[usize]) -> Result<usize, BlockError> {
        self.descriptor().bytes_for_shape(dims)
    }
    pub const fn storage_alignment(self) -> usize {
        let d = self.descriptor();
        if d.block_alignment > d.header_alignment {
            d.block_alignment
        } else {
            d.header_alignment
        }
    }
    /// Default numerical interpretation is independent of the encoding.
    pub const fn value_dtype(self) -> DType {
        DType::F32
    }
    pub const fn supports_decode(self, dtype: DType) -> bool {
        self.descriptor().supports_decode(dtype)
    }
    /// Whether a logical view spans a contiguous sequence of complete payload
    /// blocks. `start_offset` is in logical values, not bytes. Formats with a
    /// shared header can impose additional restrictions when exporting a view.
    #[cfg(feature = "alloc")]
    pub fn is_whole_block_view(self, layout: &crate::DynLayout, start_offset: usize) -> bool {
        let block = self.block_values();
        layout.is_contiguous() && start_offset.is_multiple_of(block) && layout.numel().is_multiple_of(block)
    }

    /// Native block storage treats a unit-width OIW or unit-spatial OIHW kernel as
    /// `[out, in]` channel rows without changing its logical shape. The row
    /// length still has to pass the block-alignment check in `bytes_for_shape`.
    pub fn pointwise_channel_row(self, dims: &[usize]) -> Option<usize> {
        channel_row(dims).filter(|&n| !matches!(self, Self::BlockScaledF8E4M3FN(grid) if n != grid.columns as usize))
    }

    /// Validate channel rows for a contiguous decoded view. Unlike an archive
    /// extent, a view may use a subset of the rows described by the grid header.
    pub fn validate_pointwise_rows(self, dims: &[usize], start: usize) -> Result<(), BlockError> {
        let channels = self.pointwise_channel_row(dims).ok_or(BlockError::Length)?;
        if let Self::BlockScaledF8E4M3FN(grid) = self {
            let len = dims[0].checked_mul(channels).ok_or(BlockError::Overflow)?;
            if (channels != 0 && !start.is_multiple_of(channels))
                || start.checked_add(len).ok_or(BlockError::Overflow)? > grid.values()?
            {
                return Err(BlockError::Length);
            }
        } else {
            self.bytes_for_shape(dims)?;
        }
        Ok(())
    }

    /// Whether the physical representation follows a GGML block layout.
    pub const fn is_ggml(self) -> bool {
        self.descriptor().is_ggml()
    }
}
