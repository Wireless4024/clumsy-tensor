//! Dense matrix product over strided views.
//!
//! In [`product`] a workgroup owns one tile of an output or partial sum.
//! Both operands are staged a K panel at a time through their strides, so
//! row-major, transposed, padded and element-strided views take the same
//! path. The element type enters through `clumsy_compute::nn::tile`: a stage
//! on the way into shared memory, a register tile, a reduction across panels
//! and an epilogue before the single store. Select the entry on the host, before function
//! lookup: register allocation and occupancy belong to the entire kernel,
//! even when a branch is uniform across the grid.
#[cfg(all(clumsy_host, feature = "bigdecimal"))]
mod decimal;
mod epilogue;
#[cfg(not(clumsy_spirv))]
mod fp8;
#[cfg(clumsy_host)]
pub mod menu;
#[cfg(any(
    clumsy_host,
    clumsy_cuda_cap = "mma_m16n8k16_bf16_f32",
    clumsy_cuda_cap = "mma_m16n8k16_f16_f32",
    clumsy_gfx12_wave32_wmma
))]
pub mod packed;
#[cfg(any(
    clumsy_host,
    clumsy_cuda_cap = "mma_m16n8k16_f16_f16",
    clumsy_cuda_cap = "mma_m16n8k8_tf32"
))]
pub mod reduced;
#[cfg(any(clumsy_host, clumsy_spirv))]
mod shader_vector;
#[cfg(not(clumsy_spirv))]
pub mod vector;

use clumsy_compute::F16;
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    Backend,
    Gpu,
};
#[cfg(clumsy_host)]
use clumsy_compute::nn::tile::last_offset;
use clumsy_compute::{
    BF16,
    execution,
    memory::{
        AsyncCopyTarget,
        CpAsync,
        Global,
        LaunchShared,
        Memory,
        MemoryInfo,
        MemoryValue,
        ReadWrite,
    },
    nn::tile::{
        Accumulate,
        Epilogue,
        Fma,
        Fragment,
        Identity,
        Panel,
        PanelLayout,
        PanelPosition,
        Position,
        Reduction,
        Registers,
        Stage,
        Tile,
    },
    workgroup::Workgroup,
};
#[cfg(all(clumsy_host, feature = "bigdecimal"))]
pub use decimal::*;
#[cfg(not(clumsy_spirv))]
pub use epilogue::Bf16Args;
use epilogue::Packet;
#[cfg(not(clumsy_spirv))]
pub use fp8::*;
#[cfg(any(clumsy_host, clumsy_spirv))]
pub use shader_vector::clumsy_gemv_shader_bf16;

const SMALL: usize = 32;
const LARGE: usize = 64;
#[cfg(not(clumsy_spirv))]
const TALL: usize = 2 * LARGE;
const WIDE: usize = 4 * LARGE;
// Two half-warps read consecutive B columns and broadcast two A rows
// 16 banks apart. Two pairs fit a dual-address LDS read on HIP;
// CUDA reads a full 16-byte packet on the larger tile.
const B_PACK: usize = if cfg!(clumsy_hip) { 2 } else { 4 };
type Alu = Registers<Fma<f32, 2, 16, B_PACK>, 8, { 4 / B_PACK }>;
type SmallAlu = Registers<Fma<f32, 2, 16, 2>, 4, 1>;
const WORKGROUP_SIZE: usize = 128;
// Four 128-thread blocks share 65,536 registers on CUDA: 128 per lane.
#[cfg(any(clumsy_cuda, clumsy_hip))]
const MIN_BLOCKS: usize = 4;
// On gfx12 wave32 each block contributes one wave per SIMD in WGP mode.
// Ask for 12 to budget at most 128 VGPRs. LDS can limit actual residency.
#[cfg(any(clumsy_cuda, clumsy_hip))]
const BOUNDED_BLOCKS: usize = if cfg!(clumsy_gfx12_wave32_wmma) { 12 } else { MIN_BLOCKS };
#[cfg(clumsy_host)]
const MIN_TILES: u64 = 64;

/// The worker and the host must agree on both the panel bounds and the
/// storage for them. CPU exercises the CUDA pipeline; HIP and shaders stage
/// synchronously. Raw FP8 counts depth in bytes, including on widening images.
#[derive(Clone, Copy)]
struct Panels {
    rows: usize,
    cols: usize,
    depth: usize,
    stages: usize,
}

impl Panels {
    const fn new(rows: usize, cols: usize, pipelined: bool) -> Self {
        Self {
            rows,
            cols,
            depth: if pipelined && cols == WIDE { 32 } else { 16 },
            stages: if pipelined { 2 } else { 1 },
        }
    }

    #[cfg(clumsy_host)]
    fn native(rows: usize, cols: usize, gpu: Option<&Gpu>) -> Self {
        Self::new(rows, cols, gpu.is_none_or(|gpu| gpu.backend == Backend::Cuda))
    }

    #[cfg(clumsy_host)]
    fn tiles(self, m: u32, n: u32) -> u64 {
        u64::from(m.div_ceil(self.rows as u32)) * u64::from(n.div_ceil(self.cols as u32))
    }

    const fn elements(self) -> usize {
        self.stages * (self.rows + self.cols) * self.depth
    }
}

/// Dense sources are already offset to their logical origins. Encoded weight
/// stages keep the allocation base and carry the view offset separately.
/// `output` is a dense row-major `[batches, m, n]` of `len` elements. Strides are in
/// logical elements and express transposes, padding and stepped views. `axes` holds
/// three `batch_rank`-word planes: batch dimensions, then lhs and rhs batch
/// strides in logical elements; a zero stride broadcasts that operand.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct GemmArgs<A, B = A, D = A> {
    pub lhs: Global<A>,
    pub rhs: Global<B>,
    pub output: Global<D, ReadWrite>,
    pub axes: Global<u64>,
    pub len: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub batch_rank: u32,
    pub lhs_strides: [u32; 2],
    pub rhs_strides: [u32; 2],
}

// A pitch that fits one tile can wrap in a taller A or deeper B panel.
#[clumsy_compute::kernel(plan)]
fn panel_offsets_fit<A, B, D>(args: &GemmArgs<A, B, D>, panels: Panels) -> bool {
    // No panel is addressed on either side of an empty output, even
    // when only one input has a zero dimension.
    if args.len == 0 {
        return true;
    }
    let depth = args.k.min(panels.depth as u32);
    last_offset(args.m.min(panels.rows as u32), depth, args.lhs_strides) <= u64::from(u32::MAX)
        && last_offset(depth, args.n.min(panels.cols as u32), args.rhs_strides) <= u64::from(u32::MAX)
}

#[clumsy_compute::kernel(plan)]
fn batches<A, B, D>(args: &GemmArgs<A, B, D>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    use clumsy_compute::launch::LaunchError;
    let matrix = u64::from(args.m) * u64::from(args.n);
    if args.len == 0 {
        return Ok(0);
    }
    if matrix == 0 || !args.len.is_multiple_of(matrix) {
        return Err(LaunchError::InvalidWork(
            "output length is not a whole number of matrices",
        ));
    }
    Ok(args.len / matrix)
}

/// One job per output tile per batch. Offsets inside a staged panel are
/// 32-bit; only panel origins are pointer-width.
#[clumsy_compute::kernel(plan)]
fn jobs<A, B, D>(args: &GemmArgs<A, B, D>, panels: Panels) -> Result<u64, clumsy_compute::launch::LaunchError> {
    use clumsy_compute::launch::LaunchError;
    let batches = batches(args)?;
    if !panel_offsets_fit(args, panels) {
        return Err(LaunchError::InvalidWork("matrix strides exceed a 32-bit panel"));
    }
    batches
        .checked_mul(panels.tiles(args.m, args.n))
        .ok_or(LaunchError::ArithmeticOverflow)
}
#[clumsy_compute::kernel(plan)]
fn plan_tile<T>(
    jobs: u64,
    panels: Panels,
    width: usize,
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::{
        LaunchDecision,
        LaunchError,
        LaunchPlan,
    };
    if jobs == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let width = width as u32;
    let work = jobs
        .checked_mul(u64::from(width))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let workgroups = jobs.min(u64::from(context.gpu.max_grid(0, width))) as u32;
    let shared = LaunchShared::<T>::first(panels.elements()).end();
    LaunchPlan::fixed_workgroup(work, workgroups, width, shared, context)
}
#[clumsy_compute::kernel(plan)]
fn admit_tile<T, D, const M: usize, const N: usize, const WIDTH: usize>(
    args: &GemmArgs<T, T, D>,
) -> Result<u64, clumsy_compute::launch::LaunchError> {
    use clumsy_compute::launch::LaunchError;
    let jobs = jobs(args, Panels::new(M, N, false))?;
    if jobs != 0 && shader_pairs::<D>(M, N) && (!args.n.is_multiple_of(2) || !args.output.is_aligned_by(4)) {
        return Err(LaunchError::InvalidWork(
            "cooperative BF16 output requires word-aligned rows",
        ));
    }
    if jobs != 0
        && (args.len > i32::MAX as u64
            || last_offset(args.m, args.k, args.lhs_strides) >= i32::MAX as u64
            || last_offset(args.k, args.n, args.rhs_strides) >= i32::MAX as u64)
    {
        return Err(LaunchError::InvalidWork(
            "shader product requires fewer than 2^31 values per matrix buffer",
        ));
    }
    jobs.checked_mul(WIDTH as u64).ok_or(LaunchError::ArithmeticOverflow)
}

// General squares share K16 panels. Promote only if the wider panel's
// offsets fit: the smaller tile can start a new panel at a large stride.
#[clumsy_compute::kernel(plan)]
fn promote_square<T, D>(args: &GemmArgs<T, T, D>, side: usize, min_tiles: u64) -> bool {
    args.len >= min_tiles * (side * side) as u64 && panel_offsets_fit(args, Panels::new(side, side, false))
}

/// F64 throughout, including the cooperative reduction under `Fast`.
/// On small grids, quarter the tile area to expose more independent blocks.
#[clumsy_compute::kernel(plan)]
pub fn select_f64(args: &GemmArgs<f64>, gpu: Option<&Gpu>) -> clumsy_compute::TypedKernel<GemmArgs<f64>> {
    if vector::preferred(args, gpu) {
        vector::clumsy_gemv_f64::TYPED
    } else if promote_square(args, SMALL, MIN_TILES) {
        clumsy_gemm_f64_32x32::TYPED
    } else {
        clumsy_gemm_f64_16x16::TYPED
    }
}

/// TF32 is optional even on capable cards: check the loaded NN image.
#[cfg(clumsy_host)]
#[derive(Clone, Copy)]
pub struct F32Image {
    pub gpu: Gpu,
    pub tf32: bool,
    /// Complete packet-staged TF32 family in addition to the masked entry.
    pub packed_tf32: bool,
}

/// Request TF32 input rounding only with `reduced_precision`. CPU emulates
/// the matrix step. If the image lacks TF32, retain full F32 precision.
#[clumsy_compute::kernel(plan)]
pub fn select_f32(
    args: &GemmArgs<f32>,
    op: clumsy_compute::nn::Gemm,
    image: Option<&F32Image>,
) -> clumsy_compute::TypedKernel<GemmArgs<f32>> {
    if op.reduced_precision && image.is_none_or(|i| i.tf32) {
        if image.is_none_or(|i| i.packed_tf32) {
            reduced::tf32(args, image.map(|i| &i.gpu))
        } else {
            clumsy_gemm_tf32_32x32::TYPED
        }
    } else if vector::preferred(args, image.map(|i| &i.gpu)) {
        vector::clumsy_gemv_f32::TYPED
    } else {
        select_f32_tiled(args)
    }
}

/// Select a tiled F32 product, including for SPIR-V. Accumulate in ascending
/// K order regardless of numerical policy; an empty contraction writes +0.
#[clumsy_compute::kernel(plan)]
pub fn select_f32_tiled(args: &GemmArgs<f32>) -> clumsy_compute::TypedKernel<GemmArgs<f32>> {
    if promote_square(args, LARGE, MIN_TILES) {
        clumsy_gemm_f32_64x64::TYPED
    } else {
        clumsy_gemm_f32_32x32::TYPED
    }
}

#[clumsy_compute::kernel(plan)]
fn plan_square<P: Packet, const M: usize, const N: usize, const WIDTH: usize>(
    packet: &P,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    let panels = Panels::native(M, N, Some(context.gpu));
    plan_tile::<P::Input>(jobs(packet.matrix(), panels)?, panels, WIDTH, context)
}

// Whole K panels and tile strides preserve packet alignment. Check both
// views once so the register-heavy entries need no copy or store masks.
#[clumsy_compute::kernel(plan)]
fn full_panels<T: MemoryValue, D>(args: &GemmArgs<T, T, D>, panels: Panels) -> bool {
    args.m.is_multiple_of(panels.rows as u32) && packed_panels(args, panels)
}

// The masked short-row worker can pad A. It still needs whole K and N
// panels to make use of the same packet transfers as a full tile.
#[clumsy_compute::kernel(plan)]
fn packed_panels<T: MemoryValue, D>(args: &GemmArgs<T, T, D>, panels: Panels) -> bool {
    let [k, n] = args.rhs_strides;
    let rhs = if size_of::<T>() == 1 && k == 1 { [n, k] } else { [k, n] };
    args.n.is_multiple_of(panels.cols as u32) && packed_inputs(args, panels, rhs, 16)
}

// Supply B's strides in copy order (pitch, contiguous axis). The bounds
// check still uses its logical K × N shape and strides.
#[clumsy_compute::kernel(plan)]
fn packed_inputs<T: MemoryValue, D>(args: &GemmArgs<T, T, D>, panels: Panels, rhs: [u32; 2], rhs_bytes: u32) -> bool {
    args.k.is_multiple_of(panels.depth as u32) && packet_layout(args, panels, rhs, rhs_bytes)
}

#[clumsy_compute::kernel(plan)]
fn packet_layout<T: MemoryValue, D>(args: &GemmArgs<T, T, D>, panels: Panels, rhs: [u32; 2], rhs_bytes: u32) -> bool {
    let aligned =
        |[pitch, step]: [u32; 2], bytes: u32| step == 1 && pitch.is_multiple_of(bytes / size_of::<T>() as u32);
    args.batch_rank == 0
        && args.len == u64::from(args.m) * u64::from(args.n)
        && args.k != 0
        && aligned(args.lhs_strides, 16)
        && aligned(rhs, rhs_bytes)
        && panel_offsets_fit(args, panels)
        && args.lhs.is_aligned_by(16)
        && args.rhs.is_aligned_by(16)
}

// Count one slot per SM per pass, including unused slots in the last pass.
#[clumsy_compute::kernel(plan)]
fn well_filled(groups: u64, sms: u64) -> bool {
    sms != 0 && 6 * groups >= 5 * groups.next_multiple_of(sms)
}

// Doubling the height of a 64² tile halves the B traffic but also the
// grid. Keep the square until 128×64 fills most of two passes: a few
// groups spilling into a second pass still pay for all K.
#[cfg(clumsy_host)]
fn prefer_tall_over_square(len: u64, units: u64) -> bool {
    let groups = len / (TALL * LARGE) as u64;
    2 * groups >= 3 * units
}

#[clumsy_compute::kernel(plan)]
fn prefer_wide<T, D>(args: &GemmArgs<T, T, D>, gpu: Option<&Gpu>) -> bool {
    let Some(gpu) = gpu.filter(|gpu| gpu.backend == Backend::Cuda) else {
        // Synchronous WMMA recovers the cost of the larger stores sooner.
        return args.k >= 64;
    };
    // The 128×256 half and 256×128 FP8 tiles have the same output area.
    let tiles = args.len / (TALL * WIDE) as u64;
    args.k >= 768 && well_filled(tiles, u64::from(gpu.compute_unit_count))
}

/// Facts for 16-bit selection from a loaded NN image. With `clumsy-kernels`,
/// use `modules.image_fact::<HalfImage>(&NN)` rather than deducing exports
/// from the card: the driver can load code built for an older target.
#[cfg(clumsy_host)]
#[derive(Clone, Copy)]
pub struct HalfImage {
    pub gpu: Gpu,
    /// Each flag corresponds to one 128×256 export, by input and output.
    pub wide_bf16_f32: bool,
    pub wide_f16_f32: bool,
    pub wide_bf16: bool,
    pub wide_f16: bool,
    /// Packet-staged direct products with 16-bit storage and F32 sums.
    pub packed_bf16: bool,
    pub packed_f16: bool,
    /// Direct BF16 to F32 squares with K-contiguous B.
    pub packed_bf16_f32: bool,
    /// Complete packet-staged F16 family with half sums.
    pub packed_acc16: bool,
    /// General BF16 partition worker and matching finish, by output type.
    pub split_bf16: bool,
    pub split_bf16_f32: bool,
    /// Packed partition worker, in addition to the general path.
    pub split_packed_bf16_f32: bool,
    /// The image exports this build's [`split::BT_PARTS`] worker.
    pub split_bt: bool,
    /// Word copies across incomplete K partitions and odd right edges.
    pub split_edges: bool,
    /// A single wave owns a complete 16×16 partition tile.
    pub split_wave: bool,
}

#[cfg(clumsy_host)]
#[derive(Clone, Copy)]
enum HalfTile {
    Vector,
    Small,
    Large,
    Tall,
    Wide,
}

#[clumsy_compute::kernel(plan)]
fn half_tile<D>(args: &GemmArgs<BF16, BF16, D>, gpu: Option<&Gpu>, wide: bool) -> HalfTile {
    if vector::preferred(args, gpu) {
        return HalfTile::Vector;
    }
    matrix_tile(args, gpu, wide, false)
}

#[clumsy_compute::kernel(plan)]
fn matrix_tile<T: MemoryValue, D>(args: &GemmArgs<T, T, D>, gpu: Option<&Gpu>, wide: bool, fast_f16: bool) -> HalfTile {
    // Count physical CUs, not HIP's paired scheduling units. A smaller
    // grid is still legal; trade reuse for parallelism in the selector only.
    let min_tiles = gpu
        .filter(|gpu| gpu.backend == Backend::Hip && gpu.compute_unit_count != 0)
        .map_or(MIN_TILES, |gpu| u64::from(gpu.compute_unit_count));
    let enough = |area| args.len >= min_tiles * area as u64;
    let full_width = || match gpu {
        Some(gpu) if fast_f16 && args.k >= 768 => f16_wide_grid(args.len, gpu),
        _ => enough(TALL * WIDE) && prefer_wide(args, gpu),
    };
    // Short products cannot amortize the deeper packet pipeline. Take
    // unmasked 128×64 even at the threshold for masked 64×64.
    let tall_area = if fast_f16 && args.k <= 256 {
        LARGE * LARGE
    } else {
        TALL * LARGE
    };
    if wide && full_width() && full_panels(args, Panels::native(TALL, WIDE, gpu)) {
        HalfTile::Wide
    } else if enough(tall_area) && full_panels(args, Panels::native(TALL, LARGE, gpu)) {
        HalfTile::Tall
    } else if promote_square(args, LARGE, min_tiles) {
        HalfTile::Large
    } else {
        HalfTile::Small
    }
}

#[cfg(clumsy_host)]
fn fast_half<'a, T, D>(args: &GemmArgs<T, T, D>, gpu: Option<&'a Gpu>) -> Option<&'a Gpu> {
    use clumsy_compute::ops::NumericalPolicy;

    gpu.filter(|g| {
        matches!(NumericalPolicy::default(), NumericalPolicy::Fast)
            && g.compute_unit_count != 0
            && args.batch_rank == 0
            && args.lhs_strides[1] == 1
            && matches!(args.rhs_strides, [1, _] | [_, 1])
    })
}

// Four tall blocks cover one wide block's output. On CUDA, halving the
// input traffic pays at three quarters of a pass, but a thin second pass
// costs another full K loop. Allow it once the excess represents at least
// a third of an SM grid of tall blocks. HIP uses a synchronous K16 loop.
#[cfg(clumsy_host)]
fn f16_wide_grid(len: u64, gpu: &Gpu) -> bool {
    let units = u64::from(gpu.compute_unit_count);
    let groups = len / (TALL * WIDE) as u64;
    match gpu.backend {
        Backend::Cuda => (4 * groups >= 3 * units && groups <= units) || 12 * groups >= 13 * units,
        Backend::Hip => 6 * groups >= 5 * units,
    }
}

// Rank general K16 workers only when no packet copy won. In that case
// even half a grid of unmasked 128×64 blocks can beat masked 64×64.
#[cfg(clumsy_host)]
fn general_f16<D>(args: &GemmArgs<F16, F16, D>, tile: HalfTile, fast_gpu: Option<&Gpu>) -> HalfTile {
    let Some(gpu) = fast_gpu.filter(|_| matches!(tile, HalfTile::Large)) else {
        return tile;
    };
    if full_panels(args, Panels::native(TALL, LARGE, Some(gpu))) {
        return HalfTile::Tall;
    }
    let units = u64::from(gpu.compute_unit_count);
    let grid = units * (LARGE * LARGE) as u64;
    if args.len >= 2 * grid || args.k < 128 {
        return tile;
    }
    // Four times as many jobs help when the last column tile needs
    // gathers or K ends mid-panel. HIP splits small copies between waves;
    // on CUDA both gathers can overlap in a 32×32 block.
    let nn = args.rhs_strides[1] == 1;
    let tail = !args.k.is_multiple_of(16);
    let edge = !args.n.is_multiple_of(LARGE as u32);
    let whole_strip = edge && args.n.is_multiple_of(SMALL as u32);
    let small = if gpu.backend == Backend::Hip {
        // A complete 32-column strip removes the right mask. Otherwise
        // count the edge blocks too: they can already fill two CU grids.
        let jobs = Panels::native(LARGE, LARGE, Some(gpu)).tiles(args.m, args.n);
        nn && (whole_strip || ((tail || edge) && jobs <= 2 * units))
    } else {
        let aligned_a = args.lhs.is_aligned_by(16) && args.lhs_strides[0].is_multiple_of(8);
        let pitch_b = if nn { args.rhs_strides[0] } else { args.rhs_strides[1] };
        let aligned_b = args.rhs.is_aligned_by(16) && pitch_b.is_multiple_of(8);
        (tail && args.len < grid)
            || (!aligned_a && !aligned_b && (nn || tail))
            || (nn && ((!aligned_a && edge) || (aligned_b && whole_strip)))
    };
    if small { HalfTile::Small } else { tile }
}

// A small CUDA grid normally wants 32², but its K64 copies can leave a
// whole K32 panel behind. Try 64² for the packet path only: the general
// tile still benefits from having up to four times as many jobs.
#[cfg(clumsy_host)]
fn cuda_packet_fallback<T>(args: &GemmArgs<T>, tile: HalfTile, fast: Option<&Gpu>, prefer_words: bool) -> bool {
    let Some(gpu) = fast.filter(|g| g.backend == Backend::Cuda && matches!(tile, HalfTile::Small)) else {
        return false;
    };
    let bt = args.rhs_strides[0] == 1;
    let small = packed::panels(true, bt, SMALL, SMALL);
    if args.k < small.depth as u32 || args.k.is_multiple_of(small.depth as u32) {
        return false;
    }
    // A complete 32-column strip can still need a gather on a short
    // row-major product. BF16 prefers packet pairs over that gather.
    bt || prefer_words
        || args.k >= 256
        || !args.n.is_multiple_of(SMALL as u32)
        || args.m.min(args.n) <= SMALL as u32
        || small.tiles(args.m, args.n) >= 2 * u64::from(gpu.compute_unit_count)
}

// Native 16-bit tiles and vector reductions use independent 32-lane units.
// A HIP wave64 image runs two per wave; CUDA has only 32-lane warps.
#[clumsy_compute::kernel(plan)]
fn native_lanes(gpu: &Gpu) -> Result<u32, clumsy_compute::launch::LaunchError> {
    let lanes = gpu.lanes()?.get();
    if gpu.backend == Backend::Cuda && lanes != 32 {
        return Err(clumsy_compute::launch::LaunchError::InvalidGeometry(
            "CUDA requires 32 lanes",
        ));
    }
    Ok(lanes)
}

#[clumsy_compute::kernel(plan)]
fn plan_matrix<P: Packet, const M: usize, const N: usize, const WIDTH: usize>(
    packet: &P,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::LaunchError;
    let args = packet.matrix();
    let panels = Panels::native(M, N, Some(context.gpu));
    let jobs = jobs(args, panels)?
        .checked_mul(u64::from(packet.parts()))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if jobs != 0 && M == TALL && !full_panels(args, panels) {
        return Err(LaunchError::InvalidWork(
            "unmasked tile requires complete aligned 16-bit panels",
        ));
    }
    if jobs != 0 {
        native_lanes(context.gpu)?;
    }
    plan_tile::<P::Input>(jobs, panels, WIDTH, context)
}

// SAFETY: the slot holds completed, padded panels in the atom's layout.
// All items of a unit must participate with the same position and extent.
#[inline(always)]
unsafe fn consume<At: Tile, const PANEL_K: usize, const TILE_N: usize, const UNMASKED: bool>(
    acc: &mut At::Acc,
    (item, row, col): (u32, usize, usize),
    (a_panel, b_panel): (impl Memory<At::A>, impl Memory<At::B>),
    start: usize,
    [rows, cols, depth]: [usize; 3],
) {
    if UNMASKED || row < rows && col < cols {
        let mut advance = |step: usize| {
            let first = start + step * At::K;
            // SAFETY: the edge predicate is uniform across the unit.
            // The atom reads only its part of the padded panels.
            unsafe {
                At::step::<PANEL_K, TILE_N>(item, acc, a_panel, b_panel, row * PANEL_K + first, first * TILE_N + col);
            }
        };
        // A one-step panel always consumes its padding. For smaller
        // steps, expose a full panel for wider shared loads unless the
        // atom opts out. Keep HIP's loop rolled to limit VGPR usage.
        if At::K == PANEL_K || (cfg!(any(clumsy_cuda, clumsy_host)) && At::UNROLL_K && depth == PANEL_K) {
            #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
            for step in 0..PANEL_K / At::K {
                advance(step);
            }
        } else {
            // NVIDIA's Vulkan driver can drop a term when unrolling
            // the variable-depth reduction. Expand the fixed panel
            // before SPIR-V lowering, keeping the exact K tail.
            #[cfg(clumsy_spirv)]
            #[rustc_unroll(full)]
            for step in 0..PANEL_K / At::K {
                if step * At::K < depth {
                    advance(step);
                }
            }
            #[cfg(not(clumsy_spirv))]
            {
                // An explicit induction keeps adjacent K addresses a
                // constant distance apart for HIP's wider LDS reads.
                let mut step = 0;
                // Keep one loop body for tails and for widening steps.
                #[cfg_attr(clumsy_cuda, rustc_unroll(never))]
                while step < depth.div_ceil(At::K) {
                    advance(step);
                    step += 1;
                }
            }
        }
    }
}

/// The tiled product of `At` over `TILE_M`×`TILE_N` output tiles, `PANEL_K`
/// staged terms at a time, by a workgroup of `WIDTH`. For each of the
/// `SLOTS` disjoint stages, `a_panel` holds `TILE_M`×`PANEL_K` staged
/// values in `At::A_LAYOUT` and `b_panel` `PANEL_K`×`TILE_N` in `At::B_LAYOUT`.
/// Empty output touches no pointer; an empty contraction stores the epilogue
/// of a zero accumulator.
/// # Safety
/// For nonempty output, the stages and reduction can read every addressed element,
/// including any associated scales. `output` is exclusive, disjoint from the
/// inputs and covers `parts` planes of `len` elements. `parts` is one unless
/// a masked tile produces partial sums. Then every partition owns at least
/// one K panel. For nonzero K, `axes` covers its three planes with positive
/// dimensions whose product is `len / (m * n)`. All offsets fit
/// `usize`. Devices and `PACKED` entries also require panel-relative
/// offsets to fit `u32`; masked CPU entries can gather wider views.
/// Launch `WIDTH` workers on X with unit Y/Z. A fixed-width shader may
/// have additional invocations that only join the barriers.
/// The panels must be disjoint workgroup memory, never global scratch on
/// a device. Respect the tile's row alignment, participation and lane layout
/// for every contiguous group of `At::ITEMS`. The epilogue may not alias
/// the destination or either panel. The workgroup's async copy domain must
/// be idle on entry and exclusive to this worker.
/// For nonempty output, `PACKED` requires one unbatched matrix, positive K,
/// and `Stage::fill`'s packet contract on both inputs. K panels must be
/// complete unless `SB::MASK_EDGES`: then the product partitions by tile
/// steps and gathers any short final panel outside the packet loop.
/// A has unit K stride. B has unit column stride except for transposed
/// FP8, `Columns16Xor4` and `Columns16Xor8` (unit K stride). Only TF32
/// and 16-bit B support short N panels. `FULL` also requires complete M and N tiles.
#[inline(always)]
pub unsafe fn product<
    At,
    SA,
    SB,
    R,
    E,
    D,
    const TILE_M: usize,
    const TILE_N: usize,
    const PANEL_K: usize,
    const WIDTH: usize,
    const SLOTS: usize,
    const PACKED: bool,
    const FULL: bool,
>(
    args: GemmArgs<SA::Source, SB::Source, D>,
    parts: u32,
    a_panel: impl Memory<At::A, Access = ReadWrite> + AsyncCopyTarget<Global<At::A>>,
    b_panel: impl Memory<At::B, Access = ReadWrite> + AsyncCopyTarget<Global<At::B>>,
    (stage_a, stage_b): (SA, SB),
    reduction: R,
    epilogue: E,
) where
    D: MemoryValue,
    At: Tile,
    SA: Stage<Staged = At::A>,
    SB: Stage<Staged = At::B>,
    R: Reduction<At, PANEL_K>,
    E: Epilogue<R::State>,
    E::Output: Fragment<D>,
{
    const {
        assert!(TILE_M > 0 && TILE_N > 0 && PANEL_K > 0);
        assert!(!FULL || PACKED);
        assert!(!PACKED || FULL || At::A_LAYOUT.row_group() == 1);
        assert!(TILE_M.is_multiple_of(At::M) && TILE_N.is_multiple_of(At::N));
        assert!(R::DOT_K > 0 && PANEL_K.is_multiple_of(R::DOT_K) && R::DOT_K.is_multiple_of(At::K));
        assert!(TILE_M.is_multiple_of(At::A_LAYOUT.row_group()));
        assert!(PANEL_K.is_multiple_of(At::B_LAYOUT.row_group()));
        assert!(TILE_M / At::M * (TILE_N / At::N) * At::ITEMS == WIDTH);
        assert!(<E::Output as Fragment<D>>::CELLS * At::ITEMS == At::M * At::N);
    }
    let (m, n, k) = (args.m as usize, args.n as usize, args.k as usize);
    if args.len == 0 || m == 0 || n == 0 {
        return;
    }
    // Express the base alignment to the shader lowering, before any
    // tile or batch displacement. Host admission checks it too.
    #[cfg(clumsy_spirv)]
    if shader_pairs::<D>(TILE_M, TILE_N) && !args.output.is_aligned_by(4) {
        return;
    }
    // SAFETY: nonempty output requires positive matrix and tile dimensions.
    // The job loop only runs when both jobs and parts are nonzero.
    // Saying so leaves no division trap for a shader to carry.
    let nonzero = |value: usize| unsafe { core::num::NonZeroUsize::new_unchecked(value) }.get();
    let column_tiles = nonzero(n.div_ceil(TILE_N));
    let tiles = nonzero(m.div_ceil(TILE_M) * column_tiles);
    // An interleaved split covers a single packed matrix. Keep direct
    // products on their flat job loop, without carrying split coordinates.
    let interleaved = PACKED && parts > 1 && parts.is_power_of_two();
    let jobs = if interleaved {
        tiles
    } else {
        args.len as usize / nonzero(m * n) * tiles
    };
    let masked = PACKED && SB::MASK_EDGES;
    let step = if masked { At::K } else { PANEL_K };
    let steps = k.div_ceil(step);
    let [lhs_row, lhs_k] = args.lhs_strides;
    let [rhs_k, rhs_col] = args.rhs_strides;
    // The unit a work-item belongs to, its place in it and the unit's first
    // row and column in the tile.
    let unit = |index: u32| {
        let unit = index as usize / At::ITEMS;
        let across = TILE_N / At::N;
        (index % At::ITEMS as u32, unit / across * At::M, unit % across * At::N)
    };
    let mut producers = Workgroup::<(), WIDTH>::new(());
    let mut workers = Workgroup::<R::State, WIDTH>::new(R::zero());
    let mut job = execution::workgroup_id_x() as usize;
    let stride = execution::num_workgroups_x() as usize;
    while job < jobs * parts as usize {
        // Each K partition writes a full plane of batches. Keep the original
        // batch coordinates for input broadcasting, even for a capped grid.
        let (plane, within, first_step, step_count) = if parts == 1 {
            (0, job, 0, steps)
        } else {
            // Put the plane in the low job bits so one shift and mask
            // decode both the tile index and the distribution of K steps.
            let (plane, within, base, extra) = if interleaved {
                let mask = parts as usize - 1;
                let shift = parts.trailing_zeros();
                (job & mask, job >> shift, steps >> shift, steps & mask)
            } else {
                let parts = nonzero(parts as usize);
                (job / nonzero(jobs), job % nonzero(jobs), steps / parts, steps % parts)
            };
            let first = plane * base + plane.min(extra);
            (plane, within, first, base + usize::from(plane < extra))
        };
        // A packed copy can cover several K steps, but a longer copy must
        // never move a step into the next plane. Leave at most one short
        // panel per partition for a synchronous gather after the pipeline.
        let start_k = first_step * step;
        let (count, tail) = if masked {
            let terms = (k - start_k).min(step_count * step);
            (terms / PANEL_K, terms % PANEL_K)
        } else {
            (step_count, 0)
        };
        let (batch, tile) = if PACKED {
            (0, within)
        } else {
            (within / tiles, within % tiles)
        };
        let first_row = tile / column_tiles * TILE_M;
        let first_col = tile % column_tiles * TILE_N;
        let rows = if FULL { TILE_M } else { (m - first_row).min(TILE_M) };
        let cols = if FULL || (PACKED && size_of::<At::B>() == 1) {
            TILE_N
        } else {
            (n - first_col).min(TILE_N)
        };
        let (lhs_k, rhs_k, rhs_col) = if !PACKED {
            (lhs_k, rhs_k, rhs_col)
        } else if matches!(At::B_LAYOUT, PanelLayout::Columns16Xor4 | PanelLayout::Columns16Xor8) {
            (1, 1, rhs_col)
        } else {
            (1, rhs_k, if size_of::<At::B>() == 1 { rhs_col } else { 1 })
        };
        let (lhs_batch, rhs_batch) = if PACKED || k == 0 {
            (0, 0)
        } else {
            unsafe { clumsy_compute::nn::batch_offsets(args.axes, args.batch_rank as usize, batch) }
        };
        let lhs = lhs_batch + first_row * lhs_row as usize;
        let rhs = rhs_batch + first_col * rhs_col as usize;
        workers.phase_linear(
            #[inline(always)]
            |_, acc| *acc = R::zero(),
        );
        let panels = |slot: usize| {
            (
                a_panel.offset_elements(slot * TILE_M * PANEL_K),
                b_panel.offset_elements(slot * PANEL_K * TILE_N),
            )
        };
        let bounds = |panel: usize| {
            // Only panels with first < k are scheduled. Widen before applying strides.
            let first = (start_k + panel * PANEL_K) as u32;
            (
                first as usize,
                if PACKED {
                    PANEL_K
                } else {
                    ((args.k - first) as usize).min(PANEL_K)
                },
                panel + 1 == count && tail == 0,
            )
        };
        let a_source = |first_k: usize, depth: usize| Panel {
            source: args.lhs,
            origin: lhs + first_k * lhs_k as usize,
            strides: [lhs_row, lhs_k],
            valid: [rows as u32, depth as u32],
            layout: At::A_LAYOUT,
        };
        let b_source = |first_k: usize, depth: usize| Panel {
            source: args.rhs,
            origin: rhs + first_k * rhs_k as usize,
            strides: [rhs_k, rhs_col],
            valid: [depth as u32, cols as u32],
            layout: At::B_LAYOUT,
        };
        let position = |(item, row, col): (u32, usize, usize)| Position {
            batch,
            row: (first_row + row) as u32,
            col: (first_col + col) as u32,
            // A full tile contains every unit. Keep these bounds constant so
            // a reduction need not mask each lane's scale loads separately.
            rows: if FULL {
                At::M
            } else {
                rows.saturating_sub(row).min(At::M)
            } as u32,
            cols: if FULL {
                At::N
            } else {
                cols.saturating_sub(col).min(At::N)
            } as u32,
            item,
        };
        // Together the small 16-bit panels are one packet per lane. HIP assigns
        // whole waves to each. CUDA can keep both half-packets in registers.
        const HALF: usize = WORKGROUP_SIZE / 2;
        let small = const {
            WIDTH == WORKGROUP_SIZE
                && TILE_M * PANEL_K * size_of::<At::A>() == HALF * 16
                && PANEL_K * TILE_N * size_of::<At::B>() == HALF * 16
        };
        let split = small && cfg!(clumsy_hip);
        // When each lane owns one A packet, keep it in registers until
        // the same lane has issued its B reads.
        let overlap = (small && cfg!(any(clumsy_cuda, clumsy_host)))
            || (PACKED
                && matches!(At::B_LAYOUT, PanelLayout::RowPairs | PanelLayout::Columns16Xor8)
                && TILE_M * PANEL_K * size_of::<At::A>() == WIDTH * 16);
        // SAFETY: both schedules publish completed panels and fence all readers
        // before a slot can be overwritten, including across jobs.
        unsafe {
            let accumulate = |index, state: &mut R::State, (k, depth, last): (usize, usize, bool), slot| {
                let unit = unit(index);
                // Copy depth does not change the reduction tree. Keep the
                // original panel pitch even when a dot starts partway into it.
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for part in 0..PANEL_K / R::DOT_K {
                    let start = part * R::DOT_K;
                    if start < depth {
                        let terms = R::DOT_K.min(depth - start);
                        let at = PanelPosition {
                            output: position(unit),
                            batch_offsets: [lhs_batch, rhs_batch],
                            k: k + start,
                            last: last && start + terms == depth,
                        };
                        reduction.partial(state, at, |acc| {
                            consume::<At, PANEL_K, TILE_N, PACKED>(acc, unit, panels(slot), start, [rows, cols, terms]);
                        });
                    }
                }
            };
            // Stepping by whole packets preserves alignment, and a tail can
            // only shrink the valid rectangle. If neither operand can use a
            // packet now, every panel can use the same synchronous gather.
            let (first, depth, _) = bounds(0);
            if overlap
                && SLOTS == 2
                && !PACKED
                && size_of::<At::A>() == 2
                && size_of::<At::B>() == 2
                && PANEL_K.is_multiple_of(8)
                && count != 0
                && !a_source(first, depth).supports_packets::<TILE_M, PANEL_K, WIDTH>(&a_panel)
                && !b_source(first, depth).supports_packets::<PANEL_K, TILE_N, WIDTH>(&b_panel)
            {
                for panel in 0..count {
                    let write = panel % 2;
                    let (a_panel, b_panel) = panels(write);
                    let (first, depth, _) = bounds(panel);
                    let a = a_source(first, depth);
                    let b = b_source(first, depth);
                    workers.phase_linear(
                        #[inline(always)]
                        |index, acc| {
                            // Read the previous slot while both gathers are in flight.
                            // Even a unit with no output must still fill the next slot.
                            let mut previous = || {
                                if panel != 0 {
                                    accumulate(index, acc, bounds(panel - 1), write ^ 1);
                                }
                            };
                            a.strided::<_, TILE_M, PANEL_K, WIDTH>(index, stage_a, a_panel, || {
                                b.strided::<_, PANEL_K, TILE_N, WIDTH>(index, stage_b, b_panel, &mut previous);
                            });
                        },
                    );
                    // Publish this slot and retire the other in one barrier.
                    clumsy_compute::workgroup::shared_barrier();
                }
                let last = count - 1;
                workers.phase_linear(|index, acc| accumulate(index, acc, bounds(last), last % 2));
                clumsy_compute::workgroup::shared_barrier();
            } else {
                CpAsync::staged_shared::<SLOTS, PACKED>(
                    count,
                    #[inline(always)]
                    |panel, slot| {
                        let (a_panel, b_panel) = panels(slot);
                        let (first_k, depth, _) = bounds(panel);
                        producers.phase_linear(
                            #[inline(always)]
                            |index, _| {
                                // Build each descriptor just before its fill. Keeping both live
                                // makes HIP defer a shared B read until mid-reduction on F32.
                                let a = a_source(first_k, depth);
                                if !overlap && !split {
                                    stage_a.fill::<TILE_M, PANEL_K, WIDTH, PACKED>(index, a, a_panel, || {});
                                } else if split && index < HALF as u32 {
                                    stage_a.fill::<TILE_M, PANEL_K, HALF, PACKED>(index, a, a_panel, || {});
                                }
                                let b = b_source(first_k, depth);
                                if overlap {
                                    stage_a.fill::<TILE_M, PANEL_K, WIDTH, PACKED>(index, a, a_panel, || {
                                        stage_b.fill::<PANEL_K, TILE_N, WIDTH, PACKED>(index, b, b_panel, || {});
                                    });
                                } else if !split {
                                    stage_b.fill::<PANEL_K, TILE_N, WIDTH, PACKED>(index, b, b_panel, || {});
                                } else if index >= HALF as u32 {
                                    stage_b.fill::<PANEL_K, TILE_N, HALF, PACKED>(
                                        index - HALF as u32,
                                        b,
                                        b_panel,
                                        || {},
                                    );
                                }
                            },
                        );
                    },
                    #[inline(always)]
                    |panel, slot| {
                        workers.phase_linear(
                            #[inline(always)]
                            |index, acc| accumulate(index, acc, bounds(panel), slot),
                        );
                    },
                );
                if tail != 0 {
                    let (left, right) = panels(0);
                    let first = start_k + count * PANEL_K;
                    producers.phase_linear(|index, _| {
                        a_source(first, tail).strided::<_, TILE_M, PANEL_K, WIDTH>(index, stage_a, left, || {});
                        b_source(first, tail).strided::<_, PANEL_K, TILE_N, WIDTH>(index, stage_b, right, || {});
                    });
                    clumsy_compute::workgroup::shared_barrier();
                    workers.phase_linear(|index, acc| accumulate(index, acc, (first, tail, true), 0));
                    clumsy_compute::workgroup::shared_barrier();
                }
            }
        }
        epilogue.prepare(&mut workers);
        let output = args
            .output
            .offset_elements(plane * args.len as usize + batch * m * n + first_col);
        workers.phase_linear(
            #[inline(always)]
            |index, acc| {
                let (item, row, col) = unit(index);
                let at = position((item, row, col));
                let stored = epilogue.apply(*acc, at);
                #[cfg(clumsy_spirv)]
                if shader_pairs::<D>(TILE_M, TILE_N) {
                    // The cooperative tile returns four adjacent columns per
                    // invocation. Own complete words: masked half stores need
                    // device-scope atomics under the Vulkan memory model.
                    let store_pair = |cell| {
                        let (r, c) = At::cell(item, cell);
                        let c = col + c as usize;
                        if r < at.rows && c < cols {
                            let values = [stored.get(cell), stored.get(cell + 1)];
                            let offset =
                                plane * args.len as usize + (batch * m + (at.row + r) as usize) * n + first_col + c;
                            // SAFETY: admission requires even N and aligned output;
                            // each pair is two consecutive BF16 cells in the row.
                            unsafe {
                                args.output
                                    .cast::<u32>()
                                    .set(offset / 2, core::mem::transmute_copy(&values))
                            };
                        }
                    };
                    store_pair(0);
                    store_pair(2);
                    return;
                }
                // The CUDA MMA fragment owns adjacent columns in pairs. Sending
                // each half separately visits the same global sectors twice.
                // A view may start one element into its allocation even on a full tile.
                let cells = <E::Output as Fragment<D>>::CELLS;
                if FULL
                    && matches!(size_of::<D>(), 1 | 2 | 4)
                    && cells.is_multiple_of(2)
                    && n.is_multiple_of(2)
                    && output.is_aligned_by(size_of::<[D; 2]>())
                {
                    // Check the fragment once so the hot path doesn't branch per pair.
                    let mut paired = true;
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                    for pair in 0..cells / 2 {
                        let (r, c) = At::cell(item, pair * 2);
                        let (s, d) = At::cell(item, pair * 2 + 1);
                        paired &= (col + c as usize).is_multiple_of(2) && r == s && c + 1 == d;
                    }
                    if paired {
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                        for pair in 0..cells / 2 {
                            let cell = pair * 2;
                            let (r, c) = At::cell(item, cell);
                            let offset = (at.row + r) as usize * n + col + c as usize;
                            let values = [stored.get(cell), stored.get(cell + 1)];
                            // SAFETY: two consecutive padding-free elements, aligned
                            // to the width of the pair, in a single unmasked row.
                            unsafe {
                                let dst = output.offset_elements(offset);
                                if size_of::<D>() == 1 {
                                    dst.store_aligned(core::mem::transmute_copy::<_, u16>(&values));
                                } else if size_of::<D>() == 2 {
                                    dst.store_aligned(core::mem::transmute_copy::<_, u32>(&values));
                                } else {
                                    dst.store_aligned(core::mem::transmute_copy::<_, u64>(&values));
                                }
                            }
                        }
                        return;
                    }
                }
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for cell in 0..<E::Output as Fragment<D>>::CELLS {
                    let (r, c) = At::cell(item, cell);
                    // The cursor already includes the tile's first column. Keep rows
                    // unit-relative so unrolled columns can share one row address.
                    let c = col + c as usize;
                    if FULL || r < at.rows && c < cols {
                        // The row guard makes this u32 sum exact. Widen for the pitch.
                        let matrix_row = at.row + r;
                        unsafe { output.set(matrix_row as usize * n + c, stored.get(cell)) };
                    }
                }
            },
        );
        job += stride;
    }
}

#[inline(always)]
fn b_panel_start<const ROWS: usize, const STEP: usize, const DEPTH: usize>() -> usize {
    #[cfg(clumsy_hip)]
    if STEP < DEPTH {
        // LLVM folds the fixed B displacement into LDS reads, then adds it
        // back inside the K loop when it won't fit a paired read's offsets.
        // Keep the row count in a uniform register, retaining panel alignment.
        const { assert!(ROWS <= u32::MAX as usize) };
        let mut rows = ROWS as u32;
        // SAFETY: the comment emits no instruction. The tied register retains
        // the same constant for every lane and no memory or stack is touched.
        unsafe {
            core::arch::asm!("; B panel start: {rows}", rows = inout(sgpr32) rows, options(pure, nomem, nostack));
        }
        return rows as usize * DEPTH;
    }
    ROWS * DEPTH
}

// Bind the launch geometry, panel storage and worker to the same constants.
macro_rules! tile_kernel {
    ($name:ident, $packet:ty, $tile:ty, $sum:ty; $rows:ident, $cols:ident, $width:expr, full = $full:literal
        $(, launch = $plan:ident, blocks = $blocks:expr)? $(, shader = $items:expr)?) => {
        /// Fixed output tile with a single final store.
        /// # Safety
        /// As [`product`], including the packet's bias, if present. Use the selected entry
        /// and, on devices, its launch plan or shader admission. Unmasked
        /// entries require complete tiles and aligned packets even on CPU.
        #[clumsy_compute::kernel(
            $(launch = $plan::<$packet, $rows, $cols, { $width }>, max_threads = $width, min_blocks = $blocks,)?
            $(admit = admit_tile::<<$packet as Packet>::Input, <$packet as Packet>::Output, $rows, $cols, { $items }>, shader_workgroup = [$items as u32, 1, 1],)?
        )]
        pub unsafe fn $name(packet: $packet) {
            const PANELS: Panels = Panels::new($rows, $cols, cfg!(any(clumsy_host, clumsy_cuda)));
            const DEPTH: usize = PANELS.depth;
            const STAGES: usize = PANELS.stages;
            const SIZE: usize = PANELS.elements();
            let stage = Identity::default();
            // SAFETY: the launch supplies disjoint, packet-aligned panel
            // pairs. The entry contract covers the worker's remaining bounds.
            unsafe {
                LaunchShared::<<$packet as Packet>::Input>::first(SIZE).with_scratch::<SIZE>(
                    #[inline(always)]
                    |a| {
                        let b = a.offset_elements(b_panel_start::<{ STAGES * $rows }, { <$tile as Tile>::K }, DEPTH>());
                        product::<$tile, _, _, _, _, _, $rows, $cols, DEPTH, { $width }, STAGES, $full, $full>(
                            *Packet::matrix(&packet), Packet::parts(&packet), a, b, (stage, stage), Accumulate,
                            epilogue::Finish::<$sum>::epilogue::<$tile>(packet),
                        );
                    },
                );
            }
        }
    };
}

tile_kernel!(clumsy_gemm_f32_32x32, GemmArgs<f32>, SmallAlu, f32;
    SMALL, SMALL, WORKGROUP_SIZE, full = false, launch = plan_square, blocks = BOUNDED_BLOCKS, shader = WORKGROUP_SIZE);
tile_kernel!(clumsy_gemm_f32_64x64, GemmArgs<f32>, Alu, f32;
    LARGE, LARGE, WORKGROUP_SIZE, full = false, launch = plan_square, blocks = BOUNDED_BLOCKS, shader = WORKGROUP_SIZE);

#[cfg(not(clumsy_spirv))]
const NARROW: usize = 16;
#[cfg(not(clumsy_spirv))]
tile_kernel!(clumsy_gemm_f64_16x16, GemmArgs<f64>, Registers<Fma<f64, 2, 8, 2>, 1, 1>, f64;
    NARROW, NARROW, WORKGROUP_SIZE, full = false, launch = plan_square, blocks = BOUNDED_BLOCKS);

#[cfg(not(clumsy_spirv))]
tile_kernel!(clumsy_gemm_f64_32x32, GemmArgs<f64>, Registers<Fma<f64, 2, 16, 2>, 4, 1>, f64;
    SMALL, SMALL, WORKGROUP_SIZE, full = false, launch = plan_square, blocks = BOUNDED_BLOCKS);

#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k8_tf32"))]
tile_kernel!(clumsy_gemm_tf32_32x32, GemmArgs<f32>, Registers<clumsy_compute::nn::tile::mma::Mma<f32>, 1, 1>, f32;
    SMALL, SMALL, WORKGROUP_SIZE, full = false, launch = plan_matrix, blocks = BOUNDED_BLOCKS);

#[cfg(not(clumsy_spirv))]
cfg_if::cfg_if! {
    if #[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_f16_f16", clumsy_gfx12_wave32_wmma))] {
        type F16AccStep = clumsy_compute::nn::tile::mma::Mma<F16, F16>;
    } else {
        type F16AccStep = Fma<F16, 16, 2, 8>;
    }
}
#[cfg(not(clumsy_spirv))]
tile_kernel!(clumsy_gemm_f16_acc16_32x32, GemmArgs<F16>, Registers<F16AccStep, 1, 1>, F16;
    SMALL, SMALL, WORKGROUP_SIZE, full = false, launch = plan_matrix, blocks = BOUNDED_BLOCKS);

// The same capability selects the register step and admits the wide export.
#[cfg(not(clumsy_spirv))]
macro_rules! half_kernels {
    ($ty:ident, $cuda:literal; $($name:ident: $packet:ty),+) => {
        paste::paste! {
            cfg_if::cfg_if! {
                if #[cfg(any(clumsy_host, clumsy_cuda_cap = $cuda, clumsy_gfx12_wave32_wmma))] {
                    pub(crate) type [<$ty Step>] = clumsy_compute::nn::tile::mma::Mma<$ty>;
                    // Eight 64×64 units keep 128 accumulators per lane before operands.
                    // Allow a single resident block and omit this tile on widening images.
                    $(tile_kernel!([<clumsy_gemm_ $name _128x256>], $packet, Registers<[<$ty Step>], 4, 4>, f32;
                        TALL, WIDE, 256, full = true, launch = plan_matrix, blocks = 1);)+
                } else {
                    // Same 16×16 output and 32 lanes, advancing K by one.
                    pub(crate) type [<$ty Step>] = Fma<f32, 16, 2, 8, $ty>;
                }
            }
            $(tile_kernel!([<clumsy_gemm_ $name _32x32>], $packet, Registers<[<$ty Step>], 1, 1>, f32;
                SMALL, SMALL, WORKGROUP_SIZE, full = false, launch = plan_matrix, blocks = BOUNDED_BLOCKS);
            // The masked 64×64 half tiles spill to scratch under the tighter gfx12 bound.
            tile_kernel!([<clumsy_gemm_ $name _64x64>], $packet, Registers<[<$ty Step>], 2, 2>, f32;
                LARGE, LARGE, WORKGROUP_SIZE, full = false, launch = plan_matrix, blocks = MIN_BLOCKS);
            tile_kernel!([<clumsy_gemm_ $name _128x64>], $packet, Registers<[<$ty Step>], 4, 2>, f32;
                TALL, LARGE, WORKGROUP_SIZE, full = true, launch = plan_matrix, blocks = BOUNDED_BLOCKS);

            #[cfg(clumsy_host)]
            impl HalfTile {
                fn $name(self) -> clumsy_compute::TypedKernel<$packet> {
                    match self {
                        HalfTile::Vector => vector::[<clumsy_gemv_ $name>]::TYPED,
                        HalfTile::Small => [<clumsy_gemm_ $name _32x32>]::TYPED,
                        HalfTile::Large => [<clumsy_gemm_ $name _64x64>]::TYPED,
                        HalfTile::Tall => [<clumsy_gemm_ $name _128x64>]::TYPED,
                        HalfTile::Wide => [<clumsy_gemm_ $name _128x256>]::TYPED,
                    }
                }
            })+
        }
    };
}

#[cfg(not(clumsy_spirv))]
half_kernels!(BF16, "mma_m16n8k16_bf16_f32"; bf16_f32: GemmArgs<BF16, BF16, f32>, bf16: Bf16Args);
#[cfg(not(clumsy_spirv))]
half_kernels!(F16, "mma_m16n8k16_f16_f32"; f16_f32: GemmArgs<F16, F16, f32>, f16: GemmArgs<F16>);

/// Choose a CPU/CUDA/HIP entry with F32 accumulation. Pass `None`
/// on CPU or the loaded image's facts and actual addresses on GPU.
#[cfg(clumsy_host)]
pub fn select_f16_f32(
    args: &GemmArgs<F16, F16, f32>,
    image: Option<&HalfImage>,
) -> clumsy_compute::TypedKernel<GemmArgs<F16, F16, f32>> {
    let gpu = image.map(|i| &i.gpu);
    if vector::preferred_f16(args, gpu, vector::F16Copy::General) {
        HalfTile::Vector.f16_f32()
    } else {
        let fast = fast_half(args, gpu);
        let tile = matrix_tile(args, gpu, image.is_none_or(|i| i.wide_f16_f32), fast.is_some());
        general_f16(args, tile, fast).f16_f32()
    }
}

/// F16 output. Reduced accumulation must keep half sums between steps,
/// including on images without a native F16 matrix instruction.
#[clumsy_compute::kernel(plan)]
pub fn select_f16(
    args: &GemmArgs<F16>,
    op: clumsy_compute::nn::Gemm,
    image: Option<&HalfImage>,
) -> clumsy_compute::TypedKernel<GemmArgs<F16>> {
    if op.reduced_accumulator_precision {
        if image.is_none_or(|i| i.packed_acc16) {
            reduced::f16_acc16(args, image.map(|i| &i.gpu))
        } else {
            clumsy_gemm_f16_acc16_32x32::TYPED
        }
    } else {
        let gpu = image.map(|i| &i.gpu);
        let fast = fast_half(args, gpu);
        let tile = matrix_tile(args, gpu, image.is_none_or(|i| i.wide_f16), fast.is_some());
        let one_grid = fast.is_some_and(|g| g.backend == Backend::Hip && args.k >= 768 && f16_wide_grid(args.len, g));
        let fallback = cuda_packet_fallback(args, tile, fast, false);
        let packet_tile = if fallback { HalfTile::Large } else { tile };
        let packed = packed::f16(args, image, packet_tile, if one_grid { 1 } else { 2 });
        let copies = match packed {
            None => vector::F16Copy::General,
            Some(_) if fallback => vector::F16Copy::CudaK32,
            Some(_) => vector::F16Copy::Packed,
        };
        if vector::preferred_f16(args, gpu, copies) {
            HalfTile::Vector.f16()
        } else {
            packed.unwrap_or_else(|| general_f16(args, tile, fast).f16())
        }
    }
}

#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k16_bf16_f32", clumsy_gfx12_wave32_wmma))]
pub mod split;
#[cfg(clumsy_host)]
pub use split::{
    Bf16Plan,
    select_bf16,
    select_bf16_f32,
};

// A single 16×16 step occupies one shader workgroup or one emulated CPU warp.
#[cfg(any(clumsy_host, clumsy_spirv))]
type ShaderStep = clumsy_compute::nn::tile::mma::Mma<BF16>;
#[cfg(clumsy_host)]
type Cooperative = Registers<ShaderStep, 1, 1>;
#[cfg(clumsy_spirv)]
type Cooperative = ShaderStep;
#[cfg(any(clumsy_host, clumsy_spirv))]
const COOP: usize = ShaderStep::SHADER_SIDE;
// Only the cooperative shader uses a single 16×16 step; the portable
// products have larger register tiles and accept arbitrary output views.
#[cfg(any(clumsy_host, clumsy_spirv))]
const fn shader_pairs<D>(m: usize, n: usize) -> bool {
    m == COOP && n == COOP && size_of::<D>() == size_of::<BF16>()
}
#[cfg(any(clumsy_host, clumsy_spirv))]
tile_kernel!(clumsy_gemm_bf16_f32_16x16, GemmArgs<BF16, BF16, f32>, Cooperative, f32;
    COOP, COOP, Cooperative::ITEMS, full = false, shader = ShaderStep::SHADER_ITEMS);

// Tensor products return the operand dtype. Reuse the F32 register tile
// and convert only on store, also on devices without cooperative matrices.
#[cfg(any(clumsy_host, clumsy_spirv))]
type Portable<T> = Registers<Fma<f32, 2, 16, 2, T>, 4, 1>;
#[cfg(any(clumsy_host, clumsy_spirv))]
tile_kernel!(clumsy_gemm_shader_bf16, GemmArgs<BF16>, Portable<BF16>, f32;
    SMALL, SMALL, WORKGROUP_SIZE, full = false, shader = WORKGROUP_SIZE);
#[cfg(any(clumsy_host, clumsy_spirv))]
tile_kernel!(clumsy_gemm_shader_bf16_coop, GemmArgs<BF16>, Cooperative, f32;
    COOP, COOP, Cooperative::ITEMS, full = false, shader = ShaderStep::SHADER_ITEMS);
#[cfg(any(clumsy_host, clumsy_spirv))]
tile_kernel!(clumsy_gemm_shader_f16, GemmArgs<F16>, Portable<F16>, f32;
    SMALL, SMALL, WORKGROUP_SIZE, full = false, shader = WORKGROUP_SIZE);
#[cfg(any(clumsy_host, clumsy_spirv))]
tile_kernel!(clumsy_gemm_shader_e4m3fn, GemmArgs<clumsy_compute::F8E4M3FN>, Portable<clumsy_compute::F8E4M3FN>, f32;
    SMALL, SMALL, WORKGROUP_SIZE, full = false, shader = WORKGROUP_SIZE);
#[cfg(any(clumsy_host, clumsy_spirv))]
tile_kernel!(clumsy_gemm_shader_e5m2, GemmArgs<clumsy_compute::F8E5M2>, Portable<clumsy_compute::F8E5M2>, f32;
    SMALL, SMALL, WORKGROUP_SIZE, full = false, shader = WORKGROUP_SIZE);
