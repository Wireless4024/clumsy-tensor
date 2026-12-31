//! Scales belong to original payload coordinates, not to the logical view.
#[cfg(clumsy_host)]
use super::super::{
    Backend,
    Gpu,
    MemoryValue,
};
use super::{
    GemmArgs,
    Layout,
    Registers,
    SMALL,
};
use clumsy_compute::{
    DType,
    Scalar,
    encoding::Fp8Grid,
    memory::{
        Global,
        Memory,
    },
    nn::tile::{
        Atom,
        PanelPosition,
        Reduction,
        Tile,
    },
};
#[cfg(clumsy_host)]
use clumsy_compute::{
    Entry,
    TypedKernel,
};

const DEPTH: usize = 32;
const GROUP: usize = Fp8Grid::Row128.groups().1 as usize;

pub(super) const fn layout(side: usize, bt: bool, hip: bool) -> Layout {
    #[cfg(clumsy_host)]
    if side == super::direct::SIDE {
        return Layout {
            panels: super::direct::PANELS,
            width: super::direct::WIDTH,
            full: false,
        };
    }
    // CPU exercises the CUDA pipeline and the HIP-only 128×128 schedule.
    let mut tile = super::layout::<f32>(side, side, !hip && side != super::TALL, bt);
    if (!bt && side == SMALL) || (tile.full && tile.panels.stages > 2) {
        // The compact worker may widen one K32 panel to half. Full CUDA
        // tiles have two live F32 sums; a third K64 slot spills into local memory.
        tile.panels.stages = 2;
    }
    tile
}

/// `values` points at the first F32 decode scale, not at a view-relative
/// scale. Use `columns = 0` for a single tensorwide scale. Otherwise supply
/// the original physical row width and the view's starting element offset
/// from the original payload base (excluding any header).
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Fp8Scales {
    pub values: Global<f32>,
    pub offset: u64,
    pub columns: u32,
}

#[cfg(clumsy_host)]
impl Fp8Scales {
    /// Bind the first logical code, but keep the scale table relative to the
    /// complete encoded allocation. `offset` counts codes after the header.
    pub fn operand<T>(
        base: *const u8,
        format: clumsy_compute::encoding::QuantizedFormat,
        offset: usize,
    ) -> Result<(*const T, Self), clumsy_compute::encoding::BlockError> {
        use clumsy_compute::encoding::{
            BlockError,
            QuantizedFormat,
        };
        let (columns, scales) = match format {
            QuantizedFormat::BlockScaledF8E4M3FN(layout) => (layout.columns, layout.scale_offset()?),
            QuantizedFormat::ScaledF8E4M3FN | QuantizedFormat::ScaledF8E5M2 => (0, 0),
            _ => return Err(BlockError::UnsupportedLayout),
        };
        let codes = base.wrapping_add(format.header_bytes()).wrapping_add(offset).cast();
        Ok((
            codes,
            Self {
                values: Global::new(base.wrapping_add(scales).cast()),
                offset: offset as u64,
                columns,
            },
        ))
    }
}

/// Both [`GemmArgs`] inputs already point to the first logical code. E4M3FN
/// and E5M2 support two tensorwide scales. E4M3FN also supports:
/// - a complete-row activation scale and a tensorwide weight scale;
/// - Row128 activation scales paired with Cell128 weight scales.
///
/// A grid operand has contiguous K within each physical row (transposed B).
/// Its batch strides preserve whole physical rows, including broadcasts. For
/// K128 grids each view starts on a group boundary within its original row.
/// Meet [`super::super::product`]'s storage contract for one plane. Scales are
/// readable for every addressed cell, finite and positive (full-row scales
/// may be zero); physical offsets fit `usize`. Empty outputs and K=0 need
/// neither scales, codes nor batch metadata.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct ScaledFp8Args<T, D> {
    pub gemm: GemmArgs<T, T, D>,
    pub lhs: Fp8Scales,
    pub rhs: Fp8Scales,
}

#[clumsy_compute::kernel(plan)]
fn eligible<T: MemoryValue, D>(matrix: &GemmArgs<T, T, D>, tile: &Layout, bt: bool) -> bool {
    if tile.panels.rows == super::direct::SIDE && matrix.m > super::LARGE as u32 {
        return false;
    }
    if bt && matrix.rhs_strides[0] != 1 {
        return false;
    }
    if tile.full {
        super::super::full_panels(matrix, tile.panels)
    } else {
        super::super::packed_panels(matrix, tile.panels)
    }
}

/// The registered dense output and code format determine the set of
/// possible workers. GPU selection further requires the actual image exports.
#[cfg(clumsy_host)]
pub trait ScaledFp8: Entry {
    const CPU: ScaledFp8Image<Self>;
}

/// Available scaled entries for a single pair of input and output types.
#[cfg(clumsy_host)]
#[derive(Clone, Copy)]
pub struct ScaledFp8Image<A> {
    pub(super) hip: bool,
    pub(super) bt_large: Option<TypedKernel<A>>,
    pub(super) bt: Option<TypedKernel<A>>,
    pub(super) square: Option<TypedKernel<A>>,
    pub(super) direct: Option<TypedKernel<A>>,
    pub(super) short: Option<TypedKernel<A>>,
    pub(super) masked: Option<TypedKernel<A>>,
}

#[cfg(clumsy_host)]
impl<A: ScaledFp8> ScaledFp8Image<A> {
    pub fn from_exports<E>(gpu: &Gpu, mut exported: impl FnMut(&str) -> Result<bool, E>) -> Result<Self, E> {
        let mut tiles = A::CPU;
        tiles.hip = gpu.backend == Backend::Hip;
        for entry in [
            &mut tiles.bt_large,
            &mut tiles.bt,
            &mut tiles.square,
            &mut tiles.direct,
            &mut tiles.short,
            &mut tiles.masked,
        ] {
            if let Some(kernel) = entry
                && !exported(kernel.name())?
            {
                *entry = None;
            }
        }
        Ok(tiles)
    }
}

#[cfg(clumsy_host)]
impl<T: MemoryValue, D: MemoryValue> ScaledFp8Args<T, D>
where
    Self: ScaledFp8,
{
    /// Pass `None` on CPU or the selected NN module's `ScaledFp8Image<Self>`.
    /// Select after binding the view pointers so packet alignment is known.
    pub fn select(&self, image: Option<&ScaledFp8Image<Self>>) -> Option<TypedKernel<Self>> {
        let tiles = image.copied().unwrap_or(Self::CPU);
        let fits = |side, bt| eligible(&self.gemm, &layout(side, bt, tiles.hip), bt);
        // Direct waves reread B for each 16 rows. A second pair of waves
        // needs a longer K to amortize this, and loses with per-block scales.
        // At 64 rows a full staged tile is a better alternative on short K.
        let rows = self.gemm.m as usize;
        let direct = tiles.direct.filter(|_| {
            let min_k = match rows {
                ..=SMALL => 512,
                super::LARGE => 4096,
                _ => 1024,
            };
            (rows <= SMALL || self.rhs.columns == 0) && self.gemm.k >= min_k && fits(super::direct::SIDE, true)
        });
        // Quadrupling the output per group pays for itself only if the
        // resulting grid still has enough jobs. CPU emulates one at a time.
        let large = image.is_none() || self.gemm.len >= super::super::MIN_TILES * super::TALL.pow(2) as u64;
        direct
            .or_else(|| tiles.bt_large.filter(|_| large && fits(super::TALL, true)))
            .or_else(|| tiles.bt.filter(|_| fits(super::LARGE, true)))
            .or_else(|| tiles.square.filter(|_| fits(super::LARGE, false)))
            .or_else(|| tiles.short.filter(|_| fits(SMALL, true)))
            .or(tiles.masked)
    }
}

#[clumsy_compute::kernel(plan)]
pub(super) fn admit<T: Scalar + MemoryValue, D, const SIDE: usize, const BT: bool>(
    args: &ScaledFp8Args<T, D>,
) -> Result<u64, clumsy_compute::launch::LaunchError> {
    check(args, &layout(SIDE, BT, false), BT)
}

#[clumsy_compute::kernel(plan)]
fn check<T: Scalar + MemoryValue, D>(
    args: &ScaledFp8Args<T, D>,
    tile: &Layout,
    bt: bool,
) -> Result<u64, clumsy_compute::launch::LaunchError> {
    use clumsy_compute::launch::LaunchError;
    let matrix = &args.gemm;
    let jobs = super::super::jobs(matrix, tile.panels)?;
    if jobs != 0 && (bt || tile.full) && !eligible(matrix, tile, bt) {
        return Err(LaunchError::InvalidWork("packed scaled FP8 requires aligned panels"));
    }
    if matrix.len > (isize::MAX as u64) / size_of::<D>() as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    if jobs == 0 || matrix.k == 0 {
        return Ok(jobs);
    }
    let grouped = args.rhs.columns != 0;
    if grouped && args.lhs.columns == 0 {
        return Err(LaunchError::InvalidWork("Cell128 weights require Row128 activations"));
    }
    for (scale, [row, k]) in [
        (args.lhs, matrix.lhs_strides),
        (args.rhs, [matrix.rhs_strides[1], matrix.rhs_strides[0]]),
    ] {
        if scale.columns == 0 {
            continue;
        }
        let start = scale.offset % u64::from(scale.columns);
        if T::DTYPE != DType::F8E4M3FN
            || row != scale.columns
            || k != 1
            || start + u64::from(matrix.k) > u64::from(scale.columns)
            || (grouped && !start.is_multiple_of(GROUP as u64))
        {
            return Err(LaunchError::InvalidWork("invalid scaled E4M3FN grid or K origin"));
        }
    }
    Ok(jobs)
}

#[clumsy_compute::kernel(plan)]
pub(super) fn plan<T: Scalar + MemoryValue, D, const SIDE: usize, const BT: bool>(
    args: &ScaledFp8Args<T, D>,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    let tile = layout(SIDE, BT, context.gpu.backend == Backend::Hip);
    let jobs = check(args, &tile, BT)?;
    if SIDE == super::direct::SIDE {
        return super::direct::launch(jobs, context);
    }
    if jobs != 0 {
        super::super::native_lanes(context.gpu)?;
    }
    super::super::plan_tile::<T>(jobs, tile.panels, tile.width, context)
}

impl Fp8Scales {
    // Decode the physical origin once per fragment, not once per cell. A
    // zero scale pitch broadcasts the tensorwide multiplier to every row.
    #[inline(always)]
    fn indices<T: Scalar, const ROWS: usize>(
        self,
        batch: usize,
        row: u32,
        k: usize,
        grouped: bool,
    ) -> impl Fn(u32) -> usize {
        let (start, pitch, group) = if T::DTYPE != DType::F8E4M3FN || self.columns == 0 {
            (0, 0, 0)
        } else {
            let columns = self.columns as usize;
            let first = self.offset as usize + batch;
            let physical_row = first / columns + row as usize;
            if grouped {
                (physical_row, columns.div_ceil(GROUP), (first % columns + k) / GROUP)
            } else {
                (physical_row, 1, 0)
            }
        };
        move |delta| ((start + delta as usize) / ROWS) * pitch + group
    }
}

#[derive(Clone, Copy)]
pub struct Sum<const R: usize, const C: usize> {
    raw: [[[f32; 8]; C]; R],
    pub(super) total: [[[f32; 8]; C]; R],
}

// SAFETY: every lane consumes the partial once, before checking the group or
// the cell mask. Each lane then updates only its own accumulator cells.
unsafe impl<T: Scalar, D, Op: Atom<Acc = [f32; 8]>, const R: usize, const C: usize, const PANEL_K: usize>
    Reduction<Registers<Op, R, C>, PANEL_K> for ScaledFp8Args<T, D>
{
    const DOT_K: usize = DEPTH;
    type State = Sum<R, C>;

    #[inline(always)]
    fn zero() -> Sum<R, C> {
        Sum {
            raw: [[[0.; 8]; C]; R],
            total: [[[0.; 8]; C]; R],
        }
    }

    #[inline(always)]
    unsafe fn partial(&self, sum: &mut Sum<R, C>, at: PanelPosition, dot: impl FnOnce(&mut [[[f32; 8]; C]; R])) {
        // Do not feed the previous partial to a matrix instruction: its
        // internal precision can be lower than the F32 outer accumulation.
        let mut partial = [[[0.; 8]; C]; R];
        dot(&mut partial);
        let partial = partial.as_flattened().as_flattened();
        let raw = sum.raw.as_flattened_mut().as_flattened_mut();
        let total = sum.total.as_flattened_mut().as_flattened_mut();
        let grouped = matches!(T::DTYPE, DType::F8E4M3FN) && self.rhs.columns != 0;
        let finish = at.last || grouped && (at.k + DEPTH).is_multiple_of(GROUP);
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
        for i in 0..8 * R * C {
            raw[i] += partial[i];
        }
        if !finish {
            return;
        }
        let pos = at.output;
        let left = self.lhs.indices::<T, 1>(at.batch_offsets[0], pos.row, at.k, grouped);
        let right = self.rhs.indices::<T, 128>(at.batch_offsets[1], pos.col, at.k, grouped);
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
        for i in 0..8 * R * C {
            let (r, c) = Registers::<Op, R, C>::cell(pos.item, i);
            if r < pos.rows && c < pos.cols {
                let lhs = unsafe { self.lhs.values.get(left(r)) };
                let rhs = unsafe { self.rhs.values.get(right(c)) };
                // Combining the scales first can overflow even when the
                // ordered F32 product is finite.
                let value = (raw[i] * lhs) * rhs;
                total[i] = if grouped { total[i] + value } else { value };
            }
            raw[i] = 0.;
        }
    }
}
