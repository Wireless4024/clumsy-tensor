//! Cooperating lanes compute short rows without staging a padded square.
//!
//! The launch packet and accumulator type are the same as for tiled GEMM.
//! Splitting K changes rounding (including small cancellation residuals),
//! so only a Fast host selects these entries. No image-side policy branch.
use super::{
    Bf16Args,
    GemmArgs,
    Packet,
    WORKGROUP_SIZE,
};
use clumsy_compute::{
    BF16,
    Cast,
    F8E4M3FN,
    F8E4M3FNx4,
    F8E5M2,
    F8E5M2x4,
    F16,
    FloatConstants,
    FusedMulAdd,
    execution,
    memory::{
        Global,
        Memory,
        MemoryInfo,
    },
    subgroup::ShuffleValue,
    workgroup::Workgroup,
};

const LANES: usize = 32;
// Limit the strip to 16 bytes. Two F64 columns leave twice as many
// independent lane groups to stream a row-major matrix as four columns.
const fn strip<T>() -> usize {
    if size_of::<T>() == 8 { 2 } else { 4 }
}

// A column vector output is contiguous too: compute yᵀ = xᵀ Aᵀ.
pub(super) struct Layout {
    rows: u32,
    cols: u32,
    vector: [u32; 2],
    weights: [u32; 2],
}

impl Layout {
    #[inline(always)]
    pub(super) fn new<T, B, D>(args: &GemmArgs<T, B, D>) -> Self {
        if args.n == 1 {
            let [row, k] = args.lhs_strides;
            Self {
                rows: 1,
                cols: args.m,
                vector: [0, args.rhs_strides[0]],
                weights: [k, row],
            }
        } else {
            Self {
                rows: args.m,
                cols: args.n,
                vector: args.lhs_strides,
                weights: args.rhs_strides,
            }
        }
    }

    #[cfg(clumsy_host)]
    pub(super) fn jobs(&self, batches: u64, columns: usize) -> u64 {
        let width = WORKGROUP_SIZE / LANES * columns;
        // Both factors count nonempty slices, so the product is at most len.
        batches * u64::from(self.rows) * u64::from(self.cols.div_ceil(width as u32))
    }

    #[inline(always)]
    pub(super) fn columns<T>(&self) -> usize {
        let [k, col] = self.weights;
        if col < k { strip::<T>() } else { 1 }
    }

    // Four neighboring FP8 values per lane. Every K word must be complete
    // and aligned, including after moving to the next vector or weight row.
    #[inline(always)]
    pub(super) fn packed_k<T: super::MemoryValue, D>(&self, args: &GemmArgs<T, T, D>) -> bool {
        size_of::<T>() == 1
            && self.columns::<T>() == 1
            && args.batch_rank == 0
            && args.k.is_multiple_of(4)
            && self.vector[1] == 1
            && self.weights[0] == 1
            && self.vector[0].is_multiple_of(4)
            && self.weights[1].is_multiple_of(4)
            && args.lhs.is_aligned_by(4)
            && args.rhs.is_aligned_by(4)
    }
}

#[clumsy_compute::kernel(plan)]
fn short_hip_sum(gpu: &super::Gpu, k: u32, columns: usize) -> bool {
    gpu.backend == super::Backend::Hip && k < (32 * LANES / columns) as u32
}

#[clumsy_compute::kernel(plan)]
pub(super) fn units(gpu: Option<&super::Gpu>) -> u64 {
    gpu.filter(|gpu| gpu.compute_unit_count != 0)
        .map_or(super::MIN_TILES, |gpu| u64::from(gpu.compute_unit_count))
}

#[clumsy_compute::kernel(plan)]
pub(super) fn candidate<T, D>(args: &GemmArgs<T, T, D>) -> Option<Layout> {
    use clumsy_compute::ops::NumericalPolicy;

    // A single vector needs at least four terms per lane to amortize the
    // reduction. Only Fast permits the change in summation order.
    (matches!(NumericalPolicy::default(), NumericalPolicy::Fast) && args.k >= 128 && args.len != 0)
        .then(|| Layout::new(args))
}

#[clumsy_compute::kernel(plan)]
pub(super) fn preferred<T, D>(args: &GemmArgs<T, T, D>, gpu: Option<&super::Gpu>) -> bool {
    let Some(layout) = candidate(args) else { return false };
    let columns = layout.columns::<T>();
    if layout.rows == 1 && columns == 1 {
        return true;
    }
    // Otherwise we re-read weights across rows or issue partial memory
    // transactions across columns. Once enough independent outputs fill
    // the device, tiling wins back that traffic. On HIP short stacks also
    // need longer lane sums to pay for the extra groups and shuffles.
    layout.rows <= 8
        && args.len <= units(gpu) * 64
        && (layout.rows == 1 || gpu.is_none_or(|gpu| !short_hip_sum(gpu, args.k, columns)))
}

#[clumsy_compute::kernel(plan)]
pub(super) fn single_matrix<T, D>(args: &GemmArgs<T, T, D>) -> bool {
    args.batch_rank == 0
        && args.len == u64::from(args.m) * u64::from(args.n)
        && args.n > 1
        && args.lhs_strides[1] == 1
        && matches!(args.rhs_strides, [1, pitch] | [pitch, 1] if pitch > 1)
}

#[cfg(clumsy_host)]
pub(super) enum F16Copy {
    General,
    Packed,
    // Small CUDA grid where only the larger packet tile can cover K.
    CudaK32,
}

// Compare the actual number of vector groups with the tile that would
// run on these bindings. The limits are measured groups per physical unit,
// not a cap on M: a tall, narrow result can also starve a tile grid.
#[clumsy_compute::kernel(plan)]
pub(super) fn preferred_f16<D>(args: &GemmArgs<F16, F16, D>, gpu: Option<&super::Gpu>, copies: F16Copy) -> bool {
    let Some(gpu) = gpu.filter(|_| single_matrix(args)) else {
        return preferred(args, gpu);
    };
    let Some(layout) = candidate(args) else { return false };
    let columns = layout.columns::<F16>();
    let groups = layout.jobs(1, columns);
    let units = units(Some(gpu));
    let hip = gpu.backend == super::Backend::Hip;
    let bt = columns == 1;
    if matches!(copies, F16Copy::CudaK32) {
        if bt {
            // The wider tile exposes fewer blocks. Streaming K stays
            // competitive for one more group per two extra terms per lane.
            let limit = (4 + args.k.div_ceil(2 * LANES as u32)).min(16);
            return groups <= u64::from(limit) * units;
        }
        // Only short products with pair copies can still favor GEMV.
        // Keep the strip limit below: even two columns cost a group per row.
        if (args.n | args.rhs_strides[0]).is_multiple_of(8) || args.len > 64 * units {
            return false;
        }
    }
    let packed = matches!(copies, F16Copy::Packed);
    if !hip && packed {
        // CUDA overlaps K64 copies. Only a few groups streaming both
        // operands along K can beat that pipeline on long reductions.
        return bt && args.k >= 512 && groups <= 4 * units;
    }
    if bt && args.m == 1 {
        return true;
    }
    // Short HIP stacks need longer lane sums, except against the
    // general worker's strided B gather.
    if hip && (args.k < 256 || (packed && short_hip_sum(gpu, args.k, columns))) {
        return preferred(args, Some(gpu));
    }
    let partial = !args.n.is_multiple_of(super::SMALL as u32);
    let limit = if bt {
        let whole_sectors = args.rhs_strides[1].is_multiple_of(16);
        if hip {
            // The general worker pays extra for a masked column tile.
            // Crossing 32-byte sectors also slows the packet copies.
            let base = if packed {
                16
            } else if partial {
                36
            } else {
                24
            };
            base + if whole_sectors { 0 } else { 8 }
        } else {
            // CUDA's general tile gathers down columns. Allow four groups
            // per term per lane until repeated reads dominate. Split
            // sectors shorten the range of the contiguous lane stream.
            let ceiling = if whole_sectors { 80 } else { 48 };
            (u64::from(args.k) / 8).min(ceiling)
        }
    } else if packed {
        3
    } else if partial || (!hip && !args.rhs_strides[0].is_multiple_of(8)) {
        8
    } else if hip {
        5
    } else {
        4
    };
    groups <= limit * units
}

#[clumsy_compute::kernel(plan)]
fn plan<P: Packet>(
    packet: &P,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::{
        LaunchDecision,
        LaunchError,
        LaunchPlan,
    };
    let args = packet.matrix();
    let batches = super::batches(args)?;
    if batches == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let lanes = super::native_lanes(context.gpu)?;
    let layout = Layout::new(args);
    let columns = layout.columns::<P::Input>();
    let jobs = layout.jobs(batches, columns);
    let work = jobs
        .checked_mul(WORKGROUP_SIZE as u64)
        .ok_or(LaunchError::ArithmeticOverflow)?;
    // Short HIP reductions slow down near eight groups per CU. Reuse six
    // groups per CU instead, but only if one more pass finishes the job.
    // Longer sums and larger grids benefit from the extra parallelism.
    let limit = 6 * u64::from(context.gpu.compute_unit_count);
    let loads = if layout.packed_k(args) { args.k / 4 } else { args.k };
    let groups = if jobs <= 2 * limit && short_hip_sum(context.gpu, loads, columns) {
        jobs.min(limit)
    } else {
        jobs
    };
    LaunchPlan::subgroups(work, WORKGROUP_SIZE as u32 / lanes, groups, 0, context)
}

#[inline(always)]
unsafe fn multiply<P, A, const C: usize, const PACK: usize>(
    packet: P,
    layout: Layout,
    load: impl Fn(Global<P::Input>) -> [A; PACK],
) where
    P: super::epilogue::Finish<A>,
    A: FloatConstants + FusedMulAdd + ShuffleValue + core::ops::Add<Output = A>,
{
    let args = packet.matrix();
    unsafe {
        reduce::<_, _, C, PACK>(
            args,
            layout,
            |a, b| (load(args.lhs.offset_elements(a)), load(args.rhs.offset_elements(b))),
            |sum, col| packet.finish(sum, col),
        );
    }
}

// Each 32-lane segment owns C adjacent outputs. When K is contiguous
// lanes walk K together. Otherwise keep adjacent matrix columns together
// and split K over the remaining lanes, broadcasting the vector loads.
// SAFETY: `layout` describes `args`. The loader reads a complete packet
// at the given lhs and rhs element offsets; finish and the output satisfy
// the same disjointness requirements as `product`.
#[inline(always)]
pub(super) unsafe fn reduce<A, D: super::MemoryValue, const C: usize, const PACK: usize>(
    args: &GemmArgs<impl super::MemoryValue, impl super::MemoryValue, D>,
    layout: Layout,
    load: impl Fn(usize, usize) -> ([A; PACK], [A; PACK]),
    finish: impl Fn(A, usize) -> D,
) where
    A: FloatConstants + FusedMulAdd + ShuffleValue + core::ops::Add<Output = A>,
{
    if args.len == 0 {
        return;
    }
    let transpose = args.n == 1;
    let Layout {
        rows,
        cols,
        vector: [xr, xk],
        weights: [wk, wc],
    } = layout;
    let width = WORKGROUP_SIZE / LANES * C;
    let tiles = (cols as usize).div_ceil(width);
    let jobs = args.len as usize / cols as usize * tiles;
    let mut group = Workgroup::<A, WORKGROUP_SIZE>::new(A::ZERO);
    let mut job = execution::workgroup_id_x() as usize;
    while job < jobs {
        let row = job / tiles;
        let first = job % tiles * width;
        let (left, right) = if args.k == 0 {
            (0, 0)
        } else {
            unsafe { clumsy_compute::nn::batch_offsets(args.axes, args.batch_rank as usize, row / rows as usize) }
        };
        let (vector, matrix) = if transpose { (right, left) } else { (left, right) };
        let vector = vector + row % rows as usize * xr as usize;
        let column = |i: usize| first + i / LANES * C + i % C;
        group.phase_linear(
            #[inline(always)]
            |i, sum| {
                let col = column(i as usize);
                *sum = A::ZERO;
                if col < cols as usize {
                    let base = matrix + col * wc as usize;
                    // The final increment can pass u32::MAX even on a 32-bit host.
                    let mut k = (i as usize % LANES / C * PACK) as u64;
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(8))]
                    while k < u64::from(args.k) {
                        let x = vector + k as usize * xk as usize;
                        let w = base + k as usize * wk as usize;
                        let (a, b) = if transpose { load(w, x) } else { load(x, w) };
                        for j in 0..PACK {
                            *sum = FusedMulAdd::mul_add(a[j], b[j], *sum);
                        }
                        k += (LANES / C * PACK) as u64;
                    }
                }
            },
        );
        // Complete subgroups, including inactive columns. Only the first C
        // lanes in each segment consume a result, even on a 64-lane wave.
        let mut distance = LANES / 2;
        while distance >= C {
            unsafe { group.down(distance as u32, |s| *s, |s, peer| *s = *s + peer) };
            distance /= 2;
        }
        group.phase_linear(|i, sum| {
            let col = column(i as usize);
            if i as usize % LANES < C && col < cols as usize {
                // Transposing for a column vector doesn't transpose the bias.
                let value = finish(*sum, if transpose { 0 } else { col });
                unsafe { args.output.set(row * cols as usize + col, value) };
            }
        });
        job += execution::num_workgroups_x() as usize;
    }
}

macro_rules! vector_kernel {
    ($name:ident, $packet:ty, $acc:ty $(, $quad:ty)?) => {
        /// Strided matrix-vector products. Lane sums and tree use the same precision.
        /// # Safety
        /// The operands, optional bias, batch planes and output satisfy [`super::product`]'s
        /// buffer contract. Use the entry's launch plan on native devices.
        #[clumsy_compute::kernel(launch = plan::<$packet>, max_threads = WORKGROUP_SIZE)]
        pub unsafe fn $name(packet: $packet) {
            let args = packet.matrix();
            let layout = Layout::new(args);
            $(
                if layout.packed_k(args) {
                    return unsafe {
                        multiply::<_, $acc, 1, 4>(packet, layout, |ptr| ptr.load_aligned::<$quad>().conv())
                    };
                }
            )?
            let scalar = |ptr: Global<<$packet as Packet>::Input>| [unsafe { ptr.get(0) }.conv()];
            const STRIP: usize = strip::<<$packet as Packet>::Input>();
            if layout.columns::<<$packet as Packet>::Input>() == STRIP {
                unsafe { multiply::<_, $acc, STRIP, 1>(packet, layout, scalar) };
            } else {
                unsafe { multiply::<_, $acc, 1, 1>(packet, layout, scalar) };
            }
        }
    };
}

vector_kernel!(clumsy_gemv_f32, GemmArgs<f32>, f32);
vector_kernel!(clumsy_gemv_f64, GemmArgs<f64>, f64);
vector_kernel!(clumsy_gemv_bf16_f32, GemmArgs<BF16, BF16, f32>, f32);
vector_kernel!(clumsy_gemv_f16_f32, GemmArgs<F16, F16, f32>, f32);
vector_kernel!(clumsy_gemv_bf16, Bf16Args, f32);
vector_kernel!(clumsy_gemv_f16, GemmArgs<F16>, f32);
vector_kernel!(clumsy_gemv_f8e4m3fn_acc32, GemmArgs<F8E4M3FN>, f32, F8E4M3FNx4);
vector_kernel!(clumsy_gemv_f8e4m3fn_acc16, GemmArgs<F8E4M3FN>, F16, F8E4M3FNx4);
vector_kernel!(clumsy_gemv_f8e5m2_acc32, GemmArgs<F8E5M2>, f32, F8E5M2x4);
vector_kernel!(clumsy_gemv_f8e5m2_acc16, GemmArgs<F8E5M2>, F16, F8E5M2x4);
