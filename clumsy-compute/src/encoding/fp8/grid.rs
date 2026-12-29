//! Shape-aware E4M3FN payload and F32 decode scales in one allocation.
//! The fixed header describes the original matrix, independently of logical views.
use super::super::BlockError;

pub const FP8_GRID_HEADER_BYTES: usize = 32;

/// Scale sharing within the original, row-major matrix, independent of tensor views.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fp8Grid {
    /// One weight scale per 128×128 cell.
    Cell128,
    /// One activation scale per 128 consecutive columns in a row.
    Row128,
    /// Imported MXFP8 weights: one scale per 32 consecutive columns, decode only.
    Row32,
    /// One activation scale per complete physical row, regardless of its length.
    FullRow,
}

impl Fp8Grid {
    /// Whether the grid encoder fits scales for this grouping.
    pub const fn supports_encode(self) -> bool {
        let (rows, columns) = self.groups();
        encodes(rows, columns)
    }
    /// Numeric group fields in the archive and native ABI. Zero means the full row.
    pub const fn groups(self) -> (u32, u32) {
        match self {
            Self::Cell128 => (128, 128),
            Self::Row128 => (1, 128),
            Self::Row32 => (1, 32),
            Self::FullRow => (1, 0),
        }
    }
}

/// Original physical matrix shape and scale-sharing policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(into = "wire::Layout", try_from = "wire::Layout"))]
pub struct Fp8BlockLayout {
    pub rows: u32,
    pub columns: u32,
    pub grid: Fp8Grid,
}

#[cfg(feature = "serde")]
mod wire {
    use super::{
        Fp8BlockLayout,
        Fp8Grid,
    };

    #[derive(serde::Serialize, serde::Deserialize)]
    #[serde(rename = "Fp8BlockLayout", deny_unknown_fields)]
    pub(super) struct Layout {
        rows: u32,
        columns: u32,
        row_group: u32,
        #[serde(default = "default_column_group", skip_serializing_if = "is_default_column_group")]
        column_group: u32,
    }
    const fn default_column_group() -> u32 {
        128
    }
    fn is_default_column_group(value: &u32) -> bool {
        *value == default_column_group()
    }

    impl From<Fp8BlockLayout> for Layout {
        fn from(layout: Fp8BlockLayout) -> Self {
            let (row_group, column_group) = layout.grid.groups();
            Self {
                rows: layout.rows,
                columns: layout.columns,
                row_group,
                column_group,
            }
        }
    }
    impl TryFrom<Layout> for Fp8BlockLayout {
        type Error = &'static str;
        fn try_from(layout: Layout) -> Result<Self, Self::Error> {
            let grid = Fp8Grid::ALL
                .iter()
                .copied()
                .find(|g| g.groups() == (layout.row_group, layout.column_group))
                .ok_or("unsupported FP8 grid grouping")?;
            Ok(Self {
                rows: layout.rows,
                columns: layout.columns,
                grid,
            })
        }
    }
}

impl Fp8BlockLayout {
    pub fn new(rows: usize, columns: usize, grid: Fp8Grid) -> Result<Self, BlockError> {
        let layout = Self {
            rows: rows.try_into().map_err(|_| BlockError::Overflow)?,
            columns: columns.try_into().map_err(|_| BlockError::Overflow)?,
            grid,
        };
        layout.byte_len()?;
        Ok(layout)
    }
    /// An archive shape may reshape the complete physical matrix but cannot
    /// shorten it: its header and scale table still describe the original matrix.
    pub fn bytes_for_shape(self, dims: &[usize]) -> Result<usize, BlockError> {
        if super::super::format::shape_values(dims)? != self.values()? {
            return Err(BlockError::Length);
        }
        self.byte_len()
    }
    pub(crate) fn values_for_bytes(self, bytes: usize) -> Result<usize, BlockError> {
        if bytes != self.byte_len()? {
            return Err(BlockError::Length);
        }
        self.values()
    }
    pub fn values(self) -> Result<usize, BlockError> {
        (self.rows as usize)
            .checked_mul(self.columns as usize)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(BlockError::Overflow)
    }
    pub fn scale_count(self) -> Result<usize, BlockError> {
        self.values()?;
        let (row_group, column_group) = self.grid.groups();
        let grid_columns = if self.grid == Fp8Grid::FullRow {
            usize::from(self.columns != 0)
        } else {
            (self.columns as usize).div_ceil(column_group as usize)
        };
        (self.rows as usize)
            .div_ceil(row_group as usize)
            .checked_mul(grid_columns)
            .ok_or(BlockError::Overflow)
    }
    pub fn scale_offset(self) -> Result<usize, BlockError> {
        self.values()?
            .checked_add(FP8_GRID_HEADER_BYTES + 15)
            .map(|n| n & !15)
            .ok_or(BlockError::Overflow)
    }
    pub fn byte_len(self) -> Result<usize, BlockError> {
        self.scale_count()?
            .checked_mul(4)
            .and_then(|n| n.checked_add(self.scale_offset().ok()?))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(BlockError::Overflow)
    }
    pub fn header(self) -> Result<[u8; FP8_GRID_HEADER_BYTES], BlockError> {
        let mut bytes = [0u8; FP8_GRID_HEADER_BYTES];
        let (row_group, column_group) = self.grid.groups();
        bytes[..4].copy_from_slice(&self.rows.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.columns.to_le_bytes());
        bytes[8..12].copy_from_slice(&row_group.to_le_bytes());
        bytes[12..16].copy_from_slice(&column_group.to_le_bytes());
        bytes[16..24].copy_from_slice(&(self.scale_offset()? as u64).to_le_bytes());
        Ok(bytes)
    }
    pub fn validate_header(self, bytes: &[u8]) -> Result<(), BlockError> {
        let header = self.header()?;
        if bytes.len() != header.len() {
            return Err(BlockError::HeaderSize);
        }
        if bytes != header {
            return Err(BlockError::HeaderMismatch);
        }
        Ok(())
    }
    /// Validate an absolute byte fragment. Scale fragments must contain complete
    /// F32 values; streaming owners choose four-byte-aligned boundaries.
    pub fn validate_fragment(self, offset: usize, bytes: &[u8]) -> Result<(), BlockError> {
        let end = offset.checked_add(bytes.len()).ok_or(BlockError::Overflow)?;
        if end > self.byte_len()? {
            return Err(BlockError::Length);
        }
        if offset < FP8_GRID_HEADER_BYTES {
            let header = self.header()?;
            let n = (FP8_GRID_HEADER_BYTES - offset).min(bytes.len());
            if bytes[..n] != header[offset..offset + n] {
                return Err(BlockError::HeaderMismatch);
            }
        }
        let payload_end = FP8_GRID_HEADER_BYTES + self.values()?;
        let scales = self.scale_offset()?;
        let padding_start = offset.max(payload_end);
        let padding_end = end.min(scales);
        if padding_start < padding_end
            && bytes[padding_start - offset..padding_end - offset]
                .iter()
                .any(|&b| b != 0)
        {
            return Err(BlockError::NonZeroPadding);
        }
        let start = offset.max(scales);
        if start < end {
            if !(start - scales).is_multiple_of(4) {
                return Err(BlockError::PayloadAlignment);
            }
            if !(end - start).is_multiple_of(4) {
                return Err(BlockError::Length);
            }
            for &cell in bytes[start - offset..].as_chunks::<4>().0 {
                let scale = f32::from_le_bytes(cell);
                if !scale.is_finite() || scale < 0. || (scale == 0. && self.grid != Fp8Grid::FullRow) {
                    return Err(BlockError::Scale);
                }
            }
        }
        Ok(())
    }
    pub fn validate_bytes(self, bytes: &[u8]) -> Result<usize, BlockError> {
        if !cfg!(target_endian = "little") {
            return Err(BlockError::UnsupportedEndianness);
        }
        if bytes.len() != self.byte_len()? {
            return Err(BlockError::Length);
        }
        self.validate_fragment(0, bytes)?;
        self.values()
    }
}

/// Cell geometries [`encode_grid`] fits scales for: 128x128 and 1x128 cells,
/// and one scale per complete row.
#[inline(always)]
const fn encodes(row_group: u32, column_group: u32) -> bool {
    matches!((row_group, column_group), (1 | 128, 128) | (1, 0))
}

/// The aligned native header. Serialized fields are little-endian, with all
/// reserved bytes zero. The scale offset is relative to this header's origin.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Fp8BlockHeader {
    pub rows: u32,
    pub columns: u32,
    pub row_group: u32,
    pub column_group: u32,
    pub scale_offset: u64,
    pub reserved: [u32; 2],
}
unsafe impl crate::memory::MemoryValue for Fp8BlockHeader {}

/// Physical code type. Decoding requires the whole allocation's origin;
/// this deliberately does not implement the standalone block-local Decode API.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct BlockScaledF8E4M3FN(pub crate::F8E4M3FN);
unsafe impl crate::memory::MemoryValue for BlockScaledF8E4M3FN {}
impl super::super::Block for BlockScaledF8E4M3FN {
    type Parameter = Fp8BlockHeader;
    const HEADER_BYTES: usize = FP8_GRID_HEADER_BYTES;
}

macro_rules! indexed_decoders {($($ty:ty),+)=>{$(
impl super::super::IndexedDecode<$ty> for BlockScaledF8E4M3FN {
    type Prepared = f32;
    const VALUES_PER_BLOCK: usize = 1;
    #[inline(always)]
    unsafe fn prepare_group_at(
        _: &impl crate::memory::Memory<Self>,
        parameters: &impl crate::memory::Memory<Self::Parameter>,
        block: usize,
        _: usize,
    ) -> f32 {
        use crate::memory::Memory;
        let header = unsafe { parameters.get(0) };
        let columns = header.columns as usize;
        // An in-bounds physical block belongs to a nonempty, validated matrix.
        // Zero-column matrices have no blocks on which prepare_group_at may run.
        #[cfg(clumsy_spirv)]
        unsafe { core::hint::assert_unchecked(columns != 0) };
        let cell = if header.column_group == 0 {
            block / columns
        } else {
            let shift = if header.column_group == 32 { 5 } else { 7 };
            let width = 1usize << shift;
            if header.row_group == 1 && columns & (width - 1) == 0 {
                // A physical row of complete cells needs no padding in the scale grid.
                block >> shift
            } else {
                let row = block / columns;
                let scale_row = if header.row_group == 128 { row >> 7 } else { row };
                let scale_columns = 1 + ((columns - 1) >> shift);
                scale_row * scale_columns + ((block % columns) >> shift)
            }
        };
        unsafe { parameters.cast::<f32>().get(header.scale_offset as usize / 4 + cell) }
    }
    #[inline(always)]
    unsafe fn read_indexed(
        source: &impl crate::memory::Memory<Self>,
        _: &impl crate::memory::Memory<Self::Parameter>,
        scale: &Self::Prepared,
        index: usize,
    ) -> $ty {
        use crate::Cast;
        super::decode_value(unsafe { source.get(index) }.0.conv::<f32>(), *scale).conv::<$ty>()
    }
}
)+};}
indexed_decoders!(f32, crate::F16, crate::BF16);

/// Match HF's SM89 conversion of a finite normalized activation: truncate to
/// F16, then round to E4M3FN. Correcting an overshooting nearest-even half by one
/// magnitude step gives exact round-toward-zero, including half subnormals.
#[inline(always)]
fn full_row_code(value: f32) -> crate::F8E4M3FN {
    let half = crate::F16::from_f32(value);
    let bits = half.to_bits();
    let magnitude = (bits & 0x7fff) - u16::from(half.to_f32().abs() > value.abs());
    let truncated = crate::F16::from_bits((bits & 0x8000) | magnitude);
    crate::F8E4M3FN::from_f32_saturating(truncated.to_f32())
}

/// Fit one F32 scale per original grid cell and encode its payload in two passes.
/// Weights multiply by `(1 / amax) * 448` and store its reciprocal; activations divide by
/// amax/448, and so does a weight cell whose multiplier is not finite. Outside
/// full rows, a nonzero peak whose scale is zero reports status bit 2. K128 zero
/// groups use scale one.
/// Full-row activations retain the fitted scale, including zero, divide by
/// max(scale, 1e-12), and truncate through F16 before E4M3FN nearest-even
/// conversion. Both policies retain signed zero.
/// Imported 1x32 weight layouts are rejected with status bit 4 before any output
/// is written; they require an external MXFP8 quantizer.
/// # Safety
/// The validated header describes disjoint initialized source and writable output
/// regions. Scales covers the complete grid; status is an initialized atomic U32.
/// Groups equals the header's grid size. Native launches are one-dimensional
/// with complete subgroups. All work items participate with the same arguments.
/// The caller publishes output only after reading a zero status.
#[inline(always)]
pub unsafe fn encode_grid<X: crate::memory::MemoryValue + crate::CastImpl<f32>>(
    source: &impl crate::memory::Memory<X>,
    parameters: &impl crate::memory::Memory<Fp8BlockHeader>,
    output: &impl crate::memory::Memory<BlockScaledF8E4M3FN, Access: crate::memory::Writable>,
    scales: &impl crate::memory::Memory<f32, Access: crate::memory::Writable>,
    status: &impl crate::memory::Memory<u32, Access: crate::memory::Writable>,
    groups: usize,
) {
    use crate::KernelStatus;
    if groups == 0 {
        return;
    }
    let header = parameters.get(0);
    if !encodes(header.row_group, header.column_group) {
        KernelStatus::from_raw(4u32).accumulate(status);
        return;
    }
    if header.column_group == 0 {
        encode_geometry::<X, true, 1>(source, header, output, scales, status, groups);
        return;
    }
    // One 128-worker block per cell lets every subgroup share both passes.
    // A shader workgroup holds only one logical subgroup.
    #[cfg(not(clumsy_spirv))]
    if header.row_group == 128
        && header.rows >= 128
        && (cfg!(clumsy_host)
            || (crate::execution::workgroup_size_x() == 128 && crate::execution::num_workgroups_x() as usize == groups))
    {
        const TEAM: usize = 128 / crate::subgroup::DEFAULT_LANES;
        encode_geometry::<X, false, TEAM>(source, header, output, scales, status, groups);
        return;
    }
    encode_geometry::<X, false, 1>(source, header, output, scales, status, groups);
}

#[inline(always)]
unsafe fn encode_geometry<
    X: crate::memory::MemoryValue + crate::CastImpl<f32>,
    const FULL_ROWS: bool,
    const TEAM: usize,
>(
    source: &impl crate::memory::Memory<X>,
    header: Fp8BlockHeader,
    output: &impl crate::memory::Memory<BlockScaledF8E4M3FN, Access: crate::memory::Writable>,
    scales: &impl crate::memory::Memory<f32, Access: crate::memory::Writable>,
    status: &impl crate::memory::Memory<u32, Access: crate::memory::Writable>,
    groups: usize,
) {
    use crate::{
        Cast,
        KernelStatus,
    };
    let columns = header.columns as usize;
    // A validated nonempty grid has positive columns; encode_grid already
    // returns for zero groups. The shader cannot retain a panic path for a
    // division whose validity is part of the raw caller's safety contract.
    #[cfg(clumsy_spirv)]
    unsafe {
        core::hint::assert_unchecked(columns != 0)
    };
    let row_group = header.row_group as usize;
    let full_rows = FULL_ROWS;
    let column_group = if full_rows { columns } else { 128 };
    let grid_columns = if full_rows { 1 } else { columns.div_ceil(128) };
    #[cfg(not(clumsy_spirv))]
    use crate::memory::Memory;
    #[cfg(clumsy_host)]
    let mut peaks = [0f32; TEAM];
    #[cfg(clumsy_host)]
    let shared_peaks = crate::memory::Global::new_mut(peaks.as_mut_ptr());
    crate::row::each_row(groups * TEAM, row_group * column_group, || {
        move |job, row| {
            let (cell, part) = (job / TEAM, job % TEAM);
            let first_row = cell / grid_columns * row_group;
            let live = if !FULL_ROWS && row_group == 128 {
                // Bottom cells keep the column pitch but omit nonexistent rows.
                (header.rows as usize - first_row).min(row_group) * 128
            } else {
                column_group
            };
            // Each live Cell128 row contributes 128 slots, divisible by the
            // team size even when the last cell has just one row.
            let stripe = live / TEAM;
            let row = row.prefix(stripe);
            let first_column = cell % grid_columns * column_group;
            // `live` already clips the bottom. Only the rightmost partial
            // column group needs a per-element mask in either pass.
            let remaining = columns - first_column;
            let base = first_row * columns + first_column;
            let encode = #[inline(always)]
            |mask: bool| {
                let physical = |piece: usize, position: usize| {
                    if FULL_ROWS {
                        return Some(base + position);
                    }
                    // At most 128 × 128 slots per cell. Only the physical
                    // offset into the matrix needs the full address width.
                    let slot = (piece * stripe + position) as u32;
                    let column = (slot % 128) as usize;
                    if mask && column >= remaining {
                        None
                    } else {
                        Some(base + (slot / 128) as usize * columns + column)
                    }
                };
                let reduce = |piece| {
                    row.reduce(
                        crate::row::Value::splat(()),
                        0f32,
                        #[inline(always)]
                        |position, _| match physical(piece, position) {
                            Some(index) => {
                                let value = source.get(index).conv::<f32>();
                                if value.is_finite() { value.abs() } else { f32::INFINITY }
                            }
                            None => 0.,
                        },
                        #[inline(always)]
                        |a, b| a.max(b),
                    )
                };
                // Only nonnegative magnitudes and +infinity reach max, so combining
                // stripe peaks changes neither rounding nor invalid-value status.
                #[cfg(not(clumsy_spirv))]
                let peak = if TEAM > 1 {
                    #[cfg(any(clumsy_cuda, clumsy_hip))]
                    crate::shared_memory!(shared_peaks: [f32; TEAM]);
                    let publish = |i| reduce(i).write_lane(shared_peaks.offset_elements(i), 0);
                    #[cfg(any(clumsy_cuda, clumsy_hip))]
                    publish(part);
                    // The CPU visits subgroups serially. Finish the whole cell's
                    // first pass before the first subgroup writes its payload.
                    #[cfg(clumsy_host)]
                    if part == 0 {
                        for i in 0..TEAM {
                            publish(i);
                        }
                    }
                    // One cell per workgroup: the slots are never reused on device.
                    crate::workgroup::shared_barrier();
                    let mut peak = shared_peaks.get(0);
                    for i in 1..TEAM {
                        peak = peak.max(shared_peaks.get(i));
                    }
                    crate::row::Value::splat(peak)
                } else {
                    reduce(part)
                };
                #[cfg(clumsy_spirv)]
                let peak = reduce(part);
                let fitted = peak.map(
                    #[inline(always)]
                    |peak| {
                        // HF's scalar / Tensor is reciprocal followed by multiply.
                        // Direct division can select a different E4M3FN tie, so a
                        // weight cell divides only where that multiplier leaves
                        // F32: a peak under about 448 / f32::MAX.
                        let multiplier = if peak == 0. {
                            1.
                        } else {
                            super::scale_div(1., peak) * 448.
                        };
                        let multiplies = row_group == 128 && multiplier.is_finite();
                        let scale = if peak == 0. {
                            if full_rows { 0. } else { 1. }
                        } else if multiplies {
                            super::scale_div(1., multiplier)
                        } else {
                            super::scale_div(peak, 448.)
                        };
                        // Fitted scales are nonnegative. Test the bit range so a shader
                        // comparison cannot flush a valid subnormal scale to zero.
                        let bits = scale.to_bits();
                        let error = if !peak.is_finite() {
                            1
                        } else if bits >= f32::INFINITY.to_bits() || (!full_rows && bits == 0) {
                            2
                        } else {
                            0
                        };
                        (scale, multiplier, multiplies, error)
                    },
                );
                fitted.for_each(
                    #[inline(always)]
                    |lane, (scale, _, _, error)| {
                        if part == 0 && lane == 0 {
                            scales.set(cell, scale);
                            if error != 0 {
                                KernelStatus::from_raw(error).accumulate(status);
                            }
                        }
                    },
                );
                row.for_each(
                    fitted,
                    #[inline(always)]
                    |position, (scale, multiplier, multiplies, error)| {
                        if let Some(index) = physical(part, position) {
                            let value = source.get(index).conv::<f32>();
                            let scaled = if multiplies {
                                value * multiplier
                            } else {
                                super::scale_div(value, if full_rows { scale.max(1e-12) } else { scale })
                            };
                            let code = if error == 0 {
                                if full_rows {
                                    full_row_code(scaled)
                                } else {
                                    crate::F8E4M3FN::from_f32_saturating(scaled)
                                }
                            } else {
                                crate::F8E4M3FN::from_bits(0)
                            };
                            output.set(index, BlockScaledF8E4M3FN(code));
                        }
                    },
                );
            };
            if !FULL_ROWS && remaining < 128 {
                encode(true);
            } else {
                encode(false);
            }
        }
    });
}
