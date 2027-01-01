//! Raw and scaled pairs of FP8 operands, or dense activations with FP8 weights.
#[cfg(any(
    clumsy_host,
    clumsy_gfx12_wave32_wmma,
    clumsy_cuda_cap = "mma_m16n8k32_fp8_f32",
    clumsy_cuda_cap = "mma_m16n8k32_fp8_f16"
))]
use super::LARGE;
use super::{
    GemmArgs,
    LaunchShared,
    Memory,
    Panels,
    Registers,
    SMALL,
    TALL,
    Tile,
    WIDE,
    WORKGROUP_SIZE,
    product,
};
use clumsy_compute::{
    Cast,
    F8E4M3FN,
    F8E5M2,
    F16,
};

#[cfg(any(clumsy_host, clumsy_gfx12_wave32_wmma))]
mod direct;
mod scaled;
#[cfg(any(clumsy_host, clumsy_gfx12_wave32_wmma))]
mod short;
mod weight;
pub use scaled::{
    Fp8Scales,
    ScaledFp8Args,
};
#[cfg(clumsy_host)]
pub use scaled::{
    ScaledFp8,
    ScaledFp8Image,
};
pub use weight::*;

struct Layout {
    panels: Panels,
    width: usize,
    full: bool,
}

// The compact symbol can stage K32 bytes or K16 halves. Plan for the larger
// offset span. CUDA amortizes two steps per barrier on the wider tiles, except
// where K32 lets two groups keep their packed half sums resident together.
// With only a few warps per SM the next K32 panel arrives too late.
// For BT both operands can copy asynchronously, two K64 panels ahead.
const fn layout<A>(rows: usize, cols: usize, pipelined: bool, bt_only: bool) -> Layout {
    let lookahead = pipelined && bt_only;
    let deep = lookahead || pipelined && cols == TALL && (rows == TALL || size_of::<A>() == 4);
    let eight_warps = rows == WIDE || (!pipelined && cols == TALL);
    Layout {
        // The compact and short-row CUDA tiles both mask the last row group.
        full: rows != SMALL,
        panels: Panels {
            rows,
            cols,
            depth: if deep { 64 } else { 32 },
            stages: if lookahead {
                3
            } else if pipelined && rows != SMALL {
                2
            } else {
                1
            },
        },
        width: if eight_warps { 256 } else { WORKGROUP_SIZE },
    }
}

#[clumsy_compute::kernel(plan)]
fn short_panels<T: super::MemoryValue>(args: &GemmArgs<T>, panels: Panels) -> bool {
    args.m <= panels.rows as u32 && super::packed_panels(args, panels)
}

#[clumsy_compute::kernel(plan)]
fn validate_panels<T: super::MemoryValue>(
    args: &GemmArgs<T>,
    tile: &Layout,
    bt_only: bool,
) -> Result<(), clumsy_compute::launch::LaunchError> {
    use clumsy_compute::launch::LaunchError;
    if bt_only && !tile.full && !short_panels(args, tile.panels) {
        return Err(LaunchError::InvalidWork(
            "short FP8 BT tile requires one tile row and complete aligned N and K panels",
        ));
    }
    if bt_only && args.rhs_strides[0] != 1 {
        return Err(LaunchError::InvalidWork("FP8 BT tile requires unit K stride in B"));
    }
    if tile.full && !super::full_panels(args, tile.panels) {
        return Err(LaunchError::InvalidWork(
            "unmasked tile requires complete aligned FP8 panels",
        ));
    }
    Ok(())
}

#[clumsy_compute::kernel(plan)]
fn plan<T: super::MemoryValue, A, const M: usize, const N: usize, const BT_ONLY: bool>(
    args: &GemmArgs<T>,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    let tile = layout::<A>(M, N, context.gpu.backend == super::Backend::Cuda, BT_ONLY);
    let jobs = super::jobs(args, tile.panels)?;
    if jobs != 0 {
        validate_panels(args, &tile, BT_ONLY)?;
        super::native_lanes(context.gpu)?;
    }
    super::plan_tile::<T>(jobs, tile.panels, tile.width, context)
}

/// Exports for one combination of FP8 format and accumulator precision.
#[cfg(clumsy_host)]
#[derive(Clone, Copy, Default)]
pub struct Fp8Tiles {
    pub vector: bool,
    pub masked: bool,
    pub nn_short: bool,
    pub bt_direct: bool,
    pub bt_short: bool,
    pub bt_square: bool,
    pub bt_tall: bool,
    pub square: bool,
    pub tall: bool,
    /// The `_bt_128x128` export prefers transposed B but supports either order.
    pub bt: bool,
    pub largest: bool,
}

// Filter once by the same panel contracts as the entry plans. CPU can
// emulate every schedule and gather the masked tile with wider offsets.
#[cfg(clumsy_host)]
fn eligible<T: super::MemoryValue, A>(args: &GemmArgs<T>, image: Option<(&super::Gpu, Fp8Tiles)>) -> Fp8Tiles {
    let pipelined = image.is_none_or(|(gpu, _)| gpu.backend == super::Backend::Cuda);
    let tile = |m, n, bt_only| layout::<A>(m, n, pipelined, bt_only);
    let fits = |m, n, bt_only| validate_panels(args, &tile(m, n, bt_only), bt_only).is_ok();
    let exports = image.map(|(_, t)| t);
    Fp8Tiles {
        masked: exports.is_none_or(|t| t.masked && super::panel_offsets_fit(args, tile(SMALL, SMALL, false).panels)),
        nn_short: exports.is_none_or(|t| t.nn_short) && short::eligible(args),
        bt_direct: exports.is_none_or(|t| t.bt_direct) && direct::eligible(args),
        bt_short: exports.is_none_or(|t| t.bt_short) && fits(SMALL, LARGE, true),
        bt_square: exports.is_none_or(|t| t.bt_square) && fits(LARGE, LARGE, true),
        bt_tall: exports.is_none_or(|t| t.bt_tall) && fits(TALL, LARGE, true),
        square: exports.is_none_or(|t| t.square) && fits(LARGE, LARGE, false),
        tall: exports.is_none_or(|t| t.tall) && fits(TALL, LARGE, false),
        bt: exports.is_none_or(|t| t.bt) && fits(TALL, TALL, false),
        largest: exports.is_none_or(|t| t.largest) && fits(WIDE, TALL, false),
        vector: exports.is_none_or(|t| t.vector) && super::vector::candidate(args).is_some(),
    }
}

// Fast GEMV re-reads B for every row. Budget logical vector groups per
// compute unit against the copies and matrix steps available for this sum.
// The 64² export signals native FP8 even when this shape can't use it.
// Missing exports affect ranking, never the eligibility of another tile.
#[cfg(clumsy_host)]
fn prefer_vector<T: super::MemoryValue, A>(
    args: &GemmArgs<T>,
    image: Option<(&super::Gpu, Fp8Tiles)>,
    tiles: Fp8Tiles,
    units: u64,
) -> bool {
    use super::vector;

    let Some((gpu, exports)) = image.filter(|_| tiles.masked && vector::single_matrix(args)) else {
        return vector::preferred(args, image.map(|(gpu, _)| gpu));
    };
    let v = vector::Layout::new(args);
    let columns = v.columns::<T>();
    let hip = gpu.backend == super::Backend::Hip;
    let k = u64::from(args.k);
    let [bk, bn] = args.rhs_strides;
    // The masked worker can copy complete K packets even at a BT edge.
    // For NN, a partial column tile gathers B instead.
    let packets = exports.square
        && super::packet_layout(
            args,
            layout::<A>(SMALL, SMALL, false, false).panels,
            [bk.max(bn), 1],
            16,
        );
    let limit = if columns > 1 {
        // Once even a single tile row supplies four groups per unit, the
        // strips' short transactions across different B rows get expensive.
        if u64::from(args.n) > 4 * SMALL as u64 * units {
            return false;
        }
        if packets && args.n.is_multiple_of(SMALL as u32) {
            if hip && k < 256 && args.m > 1 {
                return false;
            }
            4
        } else if hip && !exports.square {
            // Widening stages twice as many panels and converts each byte.
            if k < 256 { 20 } else { 32 }
        } else if packets || (exports.square && k < 256) {
            8
        } else {
            12
        }
    } else if !hip && (tiles.bt_short || tiles.bt_square) {
        // The three-slot CUDA pipeline overlaps two K64 copies with math.
        (4 + k / 384).min(16)
    } else if hip && tiles.bt_direct {
        // A direct wave needs neither shared staging nor a barrier.
        (k / 1024).min(4)
    } else if hip && tiles.bt_square {
        // The BT-only worker issues both K32 loads before waiting. It
        // pulls further ahead when both pitches preserve 64-byte spacing.
        let regular = (args.lhs_strides[0] | bn).is_multiple_of(64);
        (4 + k / 64).min(if regular { 16 } else { 32 })
    } else if tiles.square || hip && packets {
        // General CUDA K32 has less lookahead than the BT pipeline.
        (4 + k / 32).min(32)
    } else if packets {
        (8 + k / 32).min(64)
    } else if !exports.square && !hip {
        (8 + k / 16).min(48)
    } else if gpu.subgroup_size == 64 {
        // Two independent 32-lane reductions share a wave.
        (k / 16).min(96)
    } else {
        // Against a gather, four bytes per lane can sustain twice as many
        // groups. A single misaligned pitch or origin loses that advantage.
        let scalar = if !exports.square {
            (8 + k / 16).min(96)
        } else if hip {
            (4 + k / 24).min(48)
        } else {
            (4 + k / 16).min(64)
        };
        if v.packed_k(args) { 2 * scalar } else { scalar }
    };
    v.jobs(1, columns) <= limit * units
}

/// Actual NN image exports. An image can use FP8 instructions for one
/// accumulator and require widening for the other on the very same GPU.
#[cfg(clumsy_host)]
#[derive(Clone, Copy)]
pub struct Fp8Image {
    pub gpu: super::Gpu,
    pub e4m3fn_acc32: Fp8Tiles,
    pub e4m3fn_acc16: Fp8Tiles,
    pub e5m2_acc32: Fp8Tiles,
    pub e5m2_acc16: Fp8Tiles,
}

#[cfg(clumsy_host)]
impl Fp8Image {
    /// Query the actual symbols once, independently for each accumulator.
    pub fn from_exports<E>(gpu: super::Gpu, mut exported: impl FnMut(&str) -> Result<bool, E>) -> Result<Self, E> {
        macro_rules! tiles {
            ($suffix:ident) => {
                paste::paste! {
                    Fp8Tiles {
                        vector: exported(super::vector::[<clumsy_gemv_ $suffix>]::TYPED.name())?,
                        masked: exported([<clumsy_gemm_ $suffix _32x32>]::TYPED.name())?,
                        nn_short: exported([<clumsy_gemm_ $suffix _nn_32x32>]::TYPED.name())?,
                        bt_direct: exported([<clumsy_gemm_ $suffix _bt_16x16>]::TYPED.name())?,
                        bt_short: exported([<clumsy_gemm_ $suffix _bt_32x64>]::TYPED.name())?,
                        bt_square: exported([<clumsy_gemm_ $suffix _bt_64x64>]::TYPED.name())?,
                        bt_tall: exported([<clumsy_gemm_ $suffix _bt_128x64>]::TYPED.name())?,
                        square: exported([<clumsy_gemm_ $suffix _64x64>]::TYPED.name())?,
                        tall: exported([<clumsy_gemm_ $suffix _128x64>]::TYPED.name())?,
                        bt: exported([<clumsy_gemm_ $suffix _bt_128x128>]::TYPED.name())?,
                        largest: exported([<clumsy_gemm_ $suffix _256x128>]::TYPED.name())?,
                    }
                }
            };
        }
        Ok(Self {
            gpu,
            e4m3fn_acc32: tiles!(f8e4m3fn_acc32),
            e4m3fn_acc16: tiles!(f8e4m3fn_acc16),
            e5m2_acc32: tiles!(f8e5m2_acc32),
            e5m2_acc16: tiles!(f8e5m2_acc16),
        })
    }
}

// Convert once on the way into shared memory, not at every use in the
// register tile. Both FP8 formats fit F16; dense half inputs fit F32.
#[derive(Clone, Copy, Default)]
struct Widen<T, D>(core::marker::PhantomData<(T, D)>);

// SAFETY: the default gather covers the panel and pads it with positive zero.
unsafe impl<
    T: super::MemoryValue + clumsy_compute::CastImpl<D>,
    D: super::MemoryValue + clumsy_compute::ArithmeticIdentity,
> super::Stage for Widen<T, D>
{
    type Source = T;
    type Staged = D;
    const PAD: D = D::ZERO;

    #[inline(always)]
    unsafe fn load(self, source: impl Memory<T>, origin: usize, offset: u32) -> D {
        unsafe { source.offset_elements(origin).get(offset as usize) }.conv()
    }
}

// Work in the same adjacent pairs as the CUDA accumulator and output store.
#[derive(Clone, Copy)]
struct Output<A, T>(A, core::marker::PhantomData<T>);

// Raw and scaled entries use the same arithmetic for a given image.
macro_rules! arithmetic {
    // Once staged as halves, use the ordinary F16 product's device step.
    (widened f32) => {
        super::F16Step
    };
    (widened F16) => {
        super::F16AccStep
    };
    ($ty:ty, $acc:ident, $packed:meta, $bt:tt) => {
        cfg_if::cfg_if! {
            if #[cfg($packed)] {
                type Step = clumsy_compute::nn::tile::mma::Mma<$ty, $acc, $bt>;
                type Load = super::Identity<$ty>;
            } else {
                type Load = Widen<$ty, F16>;
                #[cfg(not(clumsy_host))]
                type Step = arithmetic!(widened $acc);
                #[cfg(clumsy_host)]
                type Step = super::Fma<$acc, 16, 2, 8, F16>;
            }
        }
    };
}

macro_rules! entry {
    ($name:ident, $ty:ty, $acc:ident, $packed:meta; $m:expr, $n:expr, bt_only = $bt:literal, $registers:expr) => {
        /// Round and saturate only the final result to FP8.
        /// # Safety
        /// As for [`product`]. Use the selected entry and its plan with the
        /// matching FP8 format. Except for the compact 32×32, require a
        /// single product with aligned packet views and complete K and N
        /// panels, even on CPU. BT-only entries require unit K stride in B.
        /// The 32×64 entry masks one tile row; larger tiles require full rows.
        #[clumsy_compute::kernel(launch = plan::<$ty, $acc, $m, $n, $bt>, max_threads = layout::<$acc>($m, $n, !cfg!(clumsy_hip), $bt).width, target_registers_per_thread = $registers)]
        pub unsafe fn $name(args: GemmArgs<$ty>) {
            // Keep the register transpose out of the whole reduction, not
            // just out of the hot arm of a branch in each panel copy.
            let args = if $bt { GemmArgs { rhs_strides: [1, args.rhs_strides[1]], ..args } } else { args };
            arithmetic!($ty, $acc, $packed, $bt);
            const LAYOUT: Layout = layout::<$acc>($m, $n, !cfg!(clumsy_hip), $bt);
            const FULL: bool = LAYOUT.full;
            const PACKED: bool = FULL || $bt;
            const WIDTH: usize = LAYOUT.width;
            // Two warp columns. Extra warps split rows, not the K reduction.
            const WARP_ROWS: usize = WIDTH / (2 * 32);
            type Unit = Registers<Step, { $m / (16 * WARP_ROWS) }, { $n / 32 }>;
            type Cell = <Unit as Tile>::A;
            const PANELS: Panels = LAYOUT.panels;
            const SLOTS: usize = PANELS.stages;
            const DEPTH: usize = PANELS.depth / size_of::<Cell>();
            const SIZE: usize = PANELS.elements() / size_of::<Cell>();
            let stage = Load::default();
            // SAFETY: all A slots precede the disjoint B slots. The plan
            // checks packet alignment and full tiles before omitting masks.
            unsafe {
                LaunchShared::<Cell>::first(SIZE).with_scratch::<SIZE>(
                    #[inline(always)]
                    |a| {
                        let b = a.offset_elements(SLOTS * $m * DEPTH);
                        product::<Unit, _, _, _, _, _, $m, $n, DEPTH, WIDTH, SLOTS, PACKED, FULL>(
                            args,
                            1,
                            a,
                            b,
                            (stage, stage),
                            super::Accumulate,
                            |acc: <Unit as Tile>::Acc, _| Output::<_, $acc>(acc, core::marker::PhantomData),
                        );
                    },
                );
            }
        }
    };
}

macro_rules! scaled_entry {
    ($name:ident, $ty:ty, $out:ty, $packed:meta; $side:expr, $bt:literal $(, $entry:ty)?) => {
        /// Encoded inputs, independent K32 products and one conversion to dense output.
        /// # Safety
        /// Meet [`ScaledFp8Args`]'s memory and scale contracts and use the entry's
        /// admission on CPU or its plan on the matching native image.
        #[clumsy_compute::kernel($(entry = $entry,)? admit = scaled::admit::<$ty, $out, $side, $bt>,
            launch = scaled::plan::<$ty, $out, $side, $bt>,
            max_threads = scaled::layout($side, $bt, cfg!(clumsy_hip)).width,
            // A 128 target slows 64×64 BT on gfx1201 even without spills.
            // Keep it on CUDA to avoid a second pass over the grid.
            target_registers_per_thread = if $side == TALL {
                192
            } else if cfg!(clumsy_hip) && $side == super::LARGE {
                256
            } else {
                128
            },
            shader_exclude = "Scaled FP8 requires the native or CPU matrix adapter")]
        pub unsafe fn $name(args: ScaledFp8Args<$ty, $out>) {
            let mut gemm = args.gemm;
            if $bt {
                gemm.rhs_strides[0] = 1;
            }
            const LAYOUT: Layout = scaled::layout($side, $bt, cfg!(clumsy_hip));
            // Only the pipelined transposed copy uses the K64 shared layout.
            arithmetic!($ty, f32, $packed, { $bt && LAYOUT.panels.depth == 64 });
            const WIDTH: usize = LAYOUT.width;
            const WARP_ROWS: usize = WIDTH / (2 * 32);
            const R: usize = $side / (16 * WARP_ROWS);
            const C: usize = $side / 32;
            type Unit = Registers<Step, R, C>;
            type Cell = <Unit as Tile>::A;
            // A compact entry can widen into one F16 slot instead of two byte slots.
            const PANELS: Panels = LAYOUT.panels;
            const FULL: bool = LAYOUT.full;
            const PACKED: bool = FULL || $bt;
            const SLOTS: usize = PANELS.stages / size_of::<Cell>();
            const SIZE: usize = PANELS.elements() / size_of::<Cell>();
            let stage = Load::default();
            // SAFETY: all A slots precede B. Admission checks complete panels
            // and packet alignment wherever the corresponding masks are omitted.
            unsafe {
                LaunchShared::<Cell>::first(SIZE).with_scratch::<SIZE>(|a| {
                    let b = a.offset_elements(SIZE / 2);
                    product::<Unit, _, _, _, _, _, $side, $side, { PANELS.depth }, WIDTH, SLOTS, PACKED, FULL>(
                        gemm, 1, a, b, (stage, stage), args,
                        |sum: scaled::Sum<R, C>, _| super::epilogue::cells(sum.total, |x: f32, _| x.conv::<$out>()),
                    );
                });
            }
        }
    };
}

macro_rules! scaled_entries {
    ($name:ident, $ty:ty, $out:ty, $packed:meta) => {
        paste::paste! {
            scaled_entry!($name, $ty, $out, $packed; SMALL, false, ());
            #[cfg(any(clumsy_host, all(clumsy_hip, $packed)))]
            /// One direct wave per short scaled BT tile, without shared memory.
            /// # Safety
            /// Meet [`ScaledFp8Args`]'s storage contract and the entry's admission
            /// or native plan: one product, at most 64 rows, full packed K32 and N16.
            #[clumsy_compute::kernel(admit = scaled::admit::<$ty, $out, { direct::SIDE }, true>,
                launch = scaled::plan::<$ty, $out, { direct::SIDE }, true>,
                max_threads = direct::WIDTH, target_registers_per_thread = 512)]
            pub unsafe fn [<$name _bt_16x16>](args: ScaledFp8Args<$ty, $out>) {
                type Step = clumsy_compute::nn::tile::mma::Mma<$ty, f32>;
                unsafe {
                    direct::run::<$ty, f32, Step, _, _, _, true>(args.gemm, args, |sum| {
                        super::epilogue::cells(sum.total, |x: f32, _| x.conv::<$out>())
                    });
                }
            }
            #[cfg(any(clumsy_host, $packed))]
            scaled_entry!([<$name _bt_32x32>], $ty, $out, all(); SMALL, true);
            #[cfg(any(clumsy_host, $packed))]
            scaled_entry!([<$name _bt_64x64>], $ty, $out, all(); LARGE, true);
            #[cfg(any(clumsy_host, all(clumsy_hip, $packed)))]
            scaled_entry!([<$name _bt_128x128>], $ty, $out, all(); TALL, true);
            #[cfg(any(clumsy_host, $packed))]
            scaled_entry!([<$name _64x64>], $ty, $out, all(); LARGE, false);

            #[cfg(clumsy_host)]
            impl ScaledFp8 for ScaledFp8Args<$ty, $out> {
                const CPU: ScaledFp8Image<Self> = ScaledFp8Image {
                    hip: false,
                    bt_large: Some([<$name _bt_128x128>]::TYPED),
                    bt: Some([<$name _bt_64x64>]::TYPED),
                    square: Some([<$name _64x64>]::TYPED),
                    direct: Some([<$name _bt_16x16>]::TYPED),
                    short: Some([<$name _bt_32x32>]::TYPED),
                    masked: Some($name::TYPED),
                };
            }
        }
    };
}

// The same capability that chooses the compact worker's arithmetic also
// admits the native variants. Never instantiate a widened large tile.
macro_rules! entries {
    ($base:ident, $vector:ident, $ty:ty, $acc:ident, $packed:meta, square_128 = $square:meta $(, scaled = $format:ident)?) => {
        paste::paste! {
            $(
                scaled_entries!([<clumsy_gemm_scaled_ $format _f32>], $ty, f32, $packed);
                scaled_entries!([<clumsy_gemm_scaled_ $format _f16>], $ty, F16, $packed);
                scaled_entries!([<clumsy_gemm_scaled_ $format _bf16>], $ty, clumsy_compute::BF16, $packed);
            )?
            entry!([<$base _32x32>], $ty, $acc, $packed; SMALL, SMALL, bt_only = false, 128);
            #[cfg(any(clumsy_host, all(clumsy_hip, $packed)))]
            /// One row tile with packed row-major A and B.
            /// # Safety
            /// The unbatched inputs and dense output must satisfy [`product`]'s
            /// storage contract and the short-row plan, including complete K and N panels.
            #[clumsy_compute::kernel(launch = short::plan::<$ty>, max_threads = WORKGROUP_SIZE, target_registers_per_thread = 128)]
            pub unsafe fn [<$base _nn_32x32>](args: GemmArgs<$ty>) {
                type Step = clumsy_compute::nn::tile::mma::Mma<$ty, $acc>;
                unsafe { short::run::<$ty, $acc, Registers<Step, 1, 1>>(args) };
            }
            #[cfg(any(clumsy_host, all(clumsy_hip, $packed)))]
            /// One wave loads both operands directly from contiguous K rows.
            /// # Safety
            /// Follow [`product`]'s storage contract and the direct plan: at most
            /// 32 rows, one unbatched product, full aligned K32 and N16 panels.
            #[clumsy_compute::kernel(launch = direct::plan::<$ty>, max_threads = direct::WIDTH, target_registers_per_thread = 512)]
            pub unsafe fn [<$base _bt_16x16>](args: GemmArgs<$ty>) {
                type Step = clumsy_compute::nn::tile::mma::Mma<$ty, $acc>;
                unsafe {
                    direct::run::<$ty, $acc, Step, _, _, _, false>(args, super::Accumulate, |acc| {
                        Output::<_, $acc>(acc[0][0], core::marker::PhantomData)
                    });
                }
            }
            #[cfg(any(clumsy_host, all(clumsy_cuda, $packed)))]
            entry!([<$base _bt_32x64>], $ty, $acc, all(); SMALL, LARGE, bt_only = true, 128);
            #[cfg(any(clumsy_host, $packed))]
            entry!([<$base _bt_64x64>], $ty, $acc, all(); LARGE, LARGE, bt_only = true, 128);
            #[cfg(any(clumsy_host, all(clumsy_cuda, $packed)))]
            // Three 12 KiB slots already limit SM89 to two groups. A
            // 128-register target spills the panel addresses instead.
            entry!([<$base _bt_128x64>], $ty, $acc, all(); TALL, LARGE, bt_only = true, 256);
            #[cfg(any(clumsy_host, $packed))]
            entry!([<$base _64x64>], $ty, $acc, all(); LARGE, LARGE, bt_only = false, 128);
            #[cfg(any(clumsy_host, $packed))]
            entry!([<$base _128x64>], $ty, $acc, all(); TALL, LARGE, bt_only = false, 128);
            // With CUDA half sums the existing 128×64 and 64×64 tiles
            // cover both B layouts without a separate wide square.
            #[cfg(any(clumsy_host, all($packed, $square)))]
            entry!([<$base _bt_128x128>], $ty, $acc, all(); TALL, TALL, bt_only = false,
                if cfg!(clumsy_hip) { 128 } else { 256 });
            #[cfg(any(clumsy_host, $packed))]
            entry!([<$base _256x128>], $ty, $acc, all(); WIDE, TALL, bt_only = false,
                if size_of::<$acc>() == 2 { 128 } else { super::WIDE_REGISTERS });

            #[cfg(clumsy_host)]
            fn [<$base _tiles>](args: &GemmArgs<$ty>, gpu: &super::Gpu, t: Fp8Tiles)
                -> [Option<clumsy_compute::TypedKernel<GemmArgs<$ty>>>; 11]
            {
                let t = eligible::<_, $acc>(args, Some((gpu, t)));
                [
                    t.masked.then_some([<$base _32x32>]::TYPED),
                    t.nn_short.then_some([<$base _nn_32x32>]::TYPED),
                    t.bt_direct.then_some([<$base _bt_16x16>]::TYPED),
                    t.bt_short.then_some([<$base _bt_32x64>]::TYPED),
                    t.bt_square.then_some([<$base _bt_64x64>]::TYPED),
                    t.bt_tall.then_some([<$base _bt_128x64>]::TYPED),
                    t.square.then_some([<$base _64x64>]::TYPED),
                    t.tall.then_some([<$base _128x64>]::TYPED),
                    t.bt.then_some([<$base _bt_128x128>]::TYPED),
                    t.largest.then_some([<$base _256x128>]::TYPED),
                    t.vector.then_some(super::vector::$vector::TYPED),
                ]
            }

            #[clumsy_compute::kernel(plan)]
            fn [<$base _select>](
                args: &GemmArgs<$ty>,
                image: Option<(&super::Gpu, Fp8Tiles)>,
            ) -> Option<clumsy_compute::TypedKernel<GemmArgs<$ty>>> {
                let gpu = image.map(|(gpu, _)| gpu);
                let mut t = eligible::<_, $acc>(args, image);
                // Shorter dots can tune the direct wave but don't prefer it.
                t.bt_direct &= args.k >= 256;
                let bt = args.rhs_strides[0] == 1;
                let units = super::vector::units(gpu);
                let vector = t.vector && prefer_vector::<_, $acc>(args, image, t, units);
                if t.nn_short && short::preferred(args, units, vector) {
                    return Some([<$base _nn_32x32>]::TYPED);
                }
                if vector {
                    return Some(super::vector::$vector::TYPED);
                }
                // CUDA's three-slot K64 pipeline beats the single-slot
                // masked worker even on tiny grids. Prefer that overlap to
                // wider, two-slot tiles. HIP stages synchronously instead.
                let cuda = gpu.is_some_and(|g| g.backend == super::Backend::Cuda);
                let prefer_tall = super::prefer_tall_over_square(args.len, units);
                if t.bt_short && (cuda || args.k >= 256) {
                    return Some([<$base _bt_32x64>]::TYPED);
                }
                if cuda && t.bt_square {
                    return if t.bt_tall && prefer_tall {
                        Some([<$base _bt_128x64>]::TYPED)
                    } else {
                        Some([<$base _bt_64x64>]::TYPED)
                    };
                }
                let enough = |m, n| gpu.is_none() || args.len >= super::MIN_TILES * (m * n) as u64;
                let hip = gpu.is_some_and(|g| g.backend == super::Backend::Hip);
                // On HIP, trade the square's extra groups for B reuse only
                // when there is enough work left for the taller tile.
                let tall = enough(TALL, LARGE) && (!hip || prefer_tall || !(t.bt_square || t.square));
                // CUDA can halve NN input reads once the masked 32² grid
                // needs a second pass. BT avoids the transpose even earlier.
                let square = enough(LARGE, LARGE) || cuda && (bt || args.len > units * (SMALL * SMALL) as u64);
                // Row-major B needs a register transpose. K32 pays for it on
                // HIP; CUDA needs two groups per SM and enough work for both.
                let transpose = hip
                    || (size_of::<$acc>() == 2 && args.len >= 2 * super::MIN_TILES * (WIDE * TALL) as u64);
                if t.largest && (bt || transpose) && enough(WIDE, TALL) && super::prefer_wide(args, gpu) {
                    Some([<$base _256x128>]::TYPED)
                } else if bt && t.bt && enough(TALL, TALL) {
                    Some([<$base _bt_128x128>]::TYPED)
                } else if t.bt_tall && tall {
                    Some([<$base _bt_128x64>]::TYPED)
                } else if t.tall && tall {
                    Some([<$base _128x64>]::TYPED)
                } else if t.bt_square {
                    Some([<$base _bt_64x64>]::TYPED)
                } else if t.square && square {
                    Some([<$base _64x64>]::TYPED)
                } else if t.bt_direct {
                    Some([<$base _bt_16x16>]::TYPED)
                } else {
                    t.masked.then_some([<$base _32x32>]::TYPED)
                }
            }
        }
    };
}

macro_rules! format {
    ($ty:ident, $name:ident) => {
        paste::paste! {
            impl<A: super::Fragment<f32>> super::Fragment<$ty> for Output<A, f32> {
                const CELLS: usize = A::CELLS;

                #[inline(always)]
                fn get(&self, cell: usize) -> $ty {
                    let i = cell & !1;
                    [self.0.get(i), self.0.get(i + 1)].conv::<clumsy_compute::[<$ty x2>]>().lanes()[cell % 2]
                }
            }

            impl<A: super::Fragment<F16>> super::Fragment<$ty> for Output<A, F16> {
                const CELLS: usize = A::CELLS;

                #[inline(always)]
                fn get(&self, cell: usize) -> $ty {
                    let i = cell & !1;
                    clumsy_compute::F16x2::from_lanes([self.0.get(i), self.0.get(i + 1)])
                        .conv::<clumsy_compute::[<$ty x2>]>().lanes()[cell % 2]
                }
            }

            entries!([<clumsy_gemm_f8 $name _acc32>], [<clumsy_gemv_f8 $name _acc32>], $ty, f32,
                any(clumsy_cuda_cap = "mma_m16n8k32_fp8_f32", clumsy_gfx12_wave32_wmma),
                square_128 = all(), scaled = [<f8 $name>]);
            entries!([<clumsy_gemm_f8 $name _acc16>], [<clumsy_gemv_f8 $name _acc16>], $ty, F16,
                clumsy_cuda_cap = "mma_m16n8k32_fp8_f16", square_128 = not(clumsy_cuda));

            #[cfg(clumsy_host)]
            pub fn [<tiles_f8 $name>](args: &GemmArgs<$ty>, op: clumsy_compute::nn::Gemm, image: &Fp8Image)
                -> impl Iterator<Item = clumsy_compute::TypedKernel<GemmArgs<$ty>>>
            {
                let entries = if op.reduced_accumulator_precision {
                    [<clumsy_gemm_f8 $name _acc16_tiles>](args, &image.gpu, image.[<$name _acc16>])
                } else {
                    [<clumsy_gemm_f8 $name _acc32_tiles>](args, &image.gpu, image.[<$name _acc32>])
                };
                entries.into_iter().flatten()
            }

            /// Pass `None` on CPU or `modules.image_fact::<Fp8Image>(&NN)?` on GPU.
            /// A missing export never authorizes switching accumulator precision.
            #[clumsy_compute::kernel(plan)]
            pub fn [<select_f8 $name>](
                args: &GemmArgs<$ty>,
                op: clumsy_compute::nn::Gemm,
                image: Option<&Fp8Image>,
            ) -> Option<clumsy_compute::TypedKernel<GemmArgs<$ty>>> {
                if op.reduced_accumulator_precision {
                    [<clumsy_gemm_f8 $name _acc16_select>](args, image.map(|i| (&i.gpu, i.[<$name _acc16>])))
                } else {
                    [<clumsy_gemm_f8 $name _acc32_select>](args, image.map(|i| (&i.gpu, i.[<$name _acc32>])))
                }
            }
        }
    };
}

format!(F8E4M3FN, e4m3fn);
format!(F8E5M2, e5m2);
