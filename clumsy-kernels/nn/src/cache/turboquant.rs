//! TurboQuant-MSE append and basis transforms. The shared FA2 body stages
//! centroid*norm operands directly from these pages; it never decodes a global
//! KV history. Independent implementation of Algorithm 1, arXiv:2504.19874v1.
use super::*;
use clumsy_compute::{
    encoding::turboquant,
    memory::{
        MemoryInfo,
        WorkgroupScratch,
    },
    ops::{
        Policy,
        Sqrt,
        UnaryOp,
    },
    subgroup::DEFAULT_LANES,
};

/// Canonical packed vectors indexed by physical slot then KV head. Norms use
/// the same vector index. Parameters belong to this codebook, not another seed.
/// Bits are in 1..=8; each vector contains ceil(dim * bits / 8) initialized
/// bytes and the codebook contains 2^bits centroids.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Basis<L = Global<f32>> {
    pub codes: Global<u8>,
    pub norms: Global<f32>,
    pub centroids: L,
    pub bits: u32,
}
impl<L: Memory<f32>> crate::flash::Source for Basis<L> {
    const ROUND: bool = false;
    const TABLE: usize = 256;
    #[inline(always)]
    unsafe fn prepare(self, table: clumsy_compute::memory::WorkgroupScratch<f32>) -> impl crate::flash::Source {
        clumsy_compute::workgroup::WorkItemDomain::Virtual(1 << self.bits).for_each_item(|i| unsafe {
            table.set(i as usize, self.centroids.get(i as usize));
        });
        Basis {
            centroids: table,
            bits: self.bits,
            codes: self.codes,
            norms: self.norms,
        }
    }
    #[cfg(clumsy_host)]
    fn validate(&self) -> Result<(), LaunchError> {
        check_bits(self.bits)
    }
    #[inline(always)]
    unsafe fn read<const N: usize>(
        self,
        _: [u64; 3],
        heads: usize,
        dim: usize,
        slot: usize,
        head: usize,
        col: usize,
    ) -> [BF16; N] {
        let vector = slot * heads + head;
        let norm = unsafe { self.norms.get(vector) };
        if norm == 0. {
            return [BF16::from_bits(0); N];
        }
        let bytes = (dim * self.bits as usize).div_ceil(8);
        let src = self.codes.offset_elements(vector * bytes);
        if N == 8 && self.bits == 8 && src.is_aligned_by(8) {
            let codes = unsafe { src.offset_elements(col).load_aligned::<[u8; 8]>() };
            return core::array::from_fn(|i| BF16::from_f32(unsafe { self.centroids.get(codes[i] as usize) } * norm));
        }
        let codes = unsafe { core::slice::from_raw_parts(src.as_ptr(), bytes) };
        core::array::from_fn(|i| {
            let index = if self.bits == 8 {
                codes[col + i] as usize
            } else {
                turboquant::index(codes, self.bits as u8, col + i)
            };
            BF16::from_f32(unsafe { self.centroids.get(index) } * norm)
        })
    }
}

#[cfg(clumsy_host)]
fn check_bits(bits: u32) -> Result<(), LaunchError> {
    if !(1..=8).contains(&bits) {
        return Err(LaunchError::InvalidWork("invalid TurboQuant bit width"));
    }
    Ok(())
}

/// Rotation followed by centroid indices; the norm reduction uses F64 and the
/// normalized rotations use F32, as in the host codec.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct AppendArgs {
    pub input: [Global<BF16>; 2],
    pub codes: [Global<u8, ReadWrite>; 2],
    pub norms: [Global<f32, ReadWrite>; 2],
    /// Each parameter buffer is row-major rotation followed by centroids.
    pub parameters: [Global<f32>; 2],
    pub slots: Global<u32>,
    pub strides: [[u64; 3]; 2],
    pub bits: [u32; 2],
    pub tokens: u32,
    pub heads: u32,
    pub dim: u32,
}
#[clumsy_compute::kernel(plan)]
fn admit(a: &AppendArgs) -> Result<u64, LaunchError> {
    elements(a.tokens, a.heads, a.dim)?;
    if a.dim > MAX_DIM as u32 {
        return Err(LaunchError::InvalidWork("invalid TurboQuant head width"));
    }
    for bits in a.bits {
        check_bits(bits)?;
    }
    Ok(2 * u64::from(a.tokens) * u64::from(a.heads))
}
const THREADS: usize = 128;
const BATCH: usize = THREADS / DEFAULT_LANES;
const MAX_DIM: usize = 512;
const REUSE: usize = 4;

// Fill the same shared arena with more vectors when each is short. A
// single sparse batch is better off with the original subgroup count.
#[inline(always)]
fn bundled(dim: u32, vectors: u64, groups: u32) -> bool {
    dim as usize <= MAX_DIM / REUSE && vectors >= u64::from(groups) * REUSE as u64
}

#[clumsy_compute::kernel(plan)]
fn append_plan(a: &AppendArgs, _: &(), ctx: &LaunchContext<'_>) -> PlanResult {
    let work = admit(a)?;
    let groups = THREADS as u32 / ctx.gpu.lanes()?.get();
    let vectors = work / 2;
    let reuse = if bundled(a.dim, vectors, groups) { REUSE } else { 1 };
    LaunchPlan::subgroups(
        work,
        groups,
        2 * vectors.div_ceil(u64::from(groups) * reuse as u64),
        0,
        ctx,
    )
}

#[clumsy_compute::kernel(admit=admit, launch=append_plan)]
/// # Safety
/// Slots are unique, in range and private writable tails. Each output covers
/// its complete slot/head domain. Inputs and parameters cover their declared
/// extents, outputs are disjoint, and the planned 128-thread workgroups launch.
/// Projections and norms are finite. Each MSE plan matches `dim` and its
/// bit width (1–8). All address calculations fit usize.
pub unsafe fn clumsy_cache_turboquant(args: AppendArgs) {
    let vectors = u64::from(args.tokens) * u64::from(args.heads);
    clumsy_compute::with_workgroup_scratch!(|normalized: [f32; BATCH * MAX_DIM],
                                             norms: [f32; BATCH * REUSE],
                                             codes: [u8; BATCH * MAX_DIM],
                                             table: [f32; 256]| {
        unsafe {
            if bundled(args.dim, vectors, BATCH as u32) {
                append::<{ BATCH * REUSE }>(args, normalized, norms, codes, table);
            } else {
                append::<BATCH>(args, normalized, norms, codes, table);
            }
        }
    });
}

#[inline(always)]
unsafe fn append<const ROWS: usize>(
    args: AppendArgs,
    normalized: WorkgroupScratch<f32>,
    norms: WorkgroupScratch<f32>,
    codes: WorkgroupScratch<u8>,
    table: WorkgroupScratch<f32>,
) {
    use clumsy_compute::workgroup::{
        WorkItemDomain,
        Workgroup,
        shared_barrier,
    };
    let vectors = args.tokens as usize * args.heads as usize;
    let batches = vectors.div_ceil(ROWS);
    let pitch = BATCH * MAX_DIM / ROWS;
    let dim = args.dim as usize;
    let mut job = execution::workgroup_id_x() as usize;
    unsafe {
        while job < 2 * batches {
            let part = job / batches;
            let first = (job % batches) * ROWS;
            let count = (vectors - first).min(ROWS);
            let heads = args.heads as usize;
            let bits = args.bits[part] as usize;
            let bytes = (dim * bits).div_ceil(8);
            let destination = |v: usize| args.slots.get((first + v) / heads) as usize * heads + (first + v) % heads;
            let parameters = args.parameters[part];
            // Binary searches repeatedly revisit this small sorted table.
            WorkItemDomain::Virtual(1 << bits).for_each_item(|i| {
                table.set(i as usize, parameters.get(dim * dim + i as usize));
            });
            // One subgroup per vector for the norm. Preserve the codec's
            // striped F64 reduction and F32 division before rotation.
            for chunk in 0..ROWS / BATCH {
                let mut workers = Workgroup::<_, THREADS>::new(0f64);
                workers.phase_linear(
                    #[inline(always)]
                    |tid, sum| {
                        let (v, lane) = (
                            chunk * BATCH + tid as usize / DEFAULT_LANES,
                            tid as usize % DEFAULT_LANES,
                        );
                        if v < count {
                            let base = offset(args.strides[part], (first + v) / heads, (first + v) % heads, 0);
                            for i in (lane..dim).step_by(DEFAULT_LANES) {
                                let value = args.input[part].get(base + i * args.strides[part][2] as usize).to_f32();
                                normalized.set(v * pitch + i, value);
                                *sum += (value as f64) * (value as f64);
                            }
                        } else {
                            // The rotation loop processes whole vector batches.
                            for i in (lane..dim).step_by(DEFAULT_LANES) {
                                normalized.set(v * pitch + i, 0.);
                            }
                        }
                    },
                );
                workers.subgroup(
                    |x| *x,
                    |xs| {
                        xs.fold_shuffle_xor::<{ DEFAULT_LANES as u32 }>(
                            Value::full_mask(),
                            1,
                            |delta| if delta < DEFAULT_LANES as u32 / 2 { delta * 2 } else { 0 },
                            |x, y| x + y,
                        )
                    },
                    |x, s| *x = s,
                );
                workers.phase_linear(
                    #[inline(always)]
                    |tid, sum| {
                        let (v, lane) = (
                            chunk * BATCH + tid as usize / DEFAULT_LANES,
                            tid as usize % DEFAULT_LANES,
                        );
                        if v < count {
                            let norm = Sqrt(Policy::Full).scalar(*sum) as f32;
                            if lane == 0 {
                                norms.set(v, norm);
                                args.norms[part].set(destination(v), norm);
                            }
                            if norm != 0. {
                                for i in (lane..dim).step_by(DEFAULT_LANES) {
                                    let at = v * pitch + i;
                                    normalized.set(at, normalized.get(at) / norm);
                                }
                            }
                        }
                    },
                );
            }
            shared_barrier();
            // Each coordinate worker reuses its rotation row for every
            // vector. Do not contract or reorder the ordered F32 dot.
            WorkItemDomain::Full(THREADS as u32).for_each_item(
                #[inline(always)]
                |tid| {
                    for r in (tid as usize..dim).step_by(THREADS) {
                        let mut sums = [0f32; ROWS];
                        let weights = parameters.offset_elements(r * dim);
                        let mut col = 0;
                        if weights.is_aligned_by(16) && normalized.is_aligned_by(16) {
                            let mut accumulate = |col| {
                                let packet = weights.offset_elements(col).load_aligned::<[f32; 4]>();
                                for (v, sum) in sums.iter_mut().enumerate() {
                                    let x = normalized.offset_elements(v * pitch + col).load_aligned::<[f32; 4]>();
                                    for j in 0..4 {
                                        *sum += packet[j] * x[j];
                                    }
                                }
                            };
                            // Small batches need multiple weights in flight.
                            // Wide batches already have independent dot products.
                            if ROWS == BATCH {
                                while col + 16 <= dim {
                                    for j in 0..4 {
                                        accumulate(col + 4 * j);
                                    }
                                    col += 16;
                                }
                            }
                            while col + 4 <= dim {
                                accumulate(col);
                                col += 4;
                            }
                        }
                        while col < dim {
                            let w = weights.get(col);
                            for (v, sum) in sums.iter_mut().enumerate() {
                                *sum += w * normalized.get(v * pitch + col);
                            }
                            col += 1;
                        }
                        // Probe the power-of-two codebook one bit at a time
                        // across all the independent sums. Keep register indices
                        // static, then let the codec pick between adjacent entries.
                        let mut lower = [0u32; ROWS];
                        let mut bit = 1u32 << (bits - 1);
                        while bit != 0 {
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                            for v in 0..ROWS {
                                let mid = lower[v] | bit;
                                if table.get(mid as usize) < sums[v] {
                                    lower[v] = mid;
                                }
                            }
                            bit >>= 1;
                        }
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                        for v in 0..ROWS {
                            if v < count {
                                let code = if norms.get(v) == 0. {
                                    0
                                } else {
                                    let lo = (lower[v] as usize).min((1 << bits) - 2);
                                    let pair = [table.get(lo), table.get(lo + 1)];
                                    (lo + turboquant::nearest(&pair, sums[v])) as u8
                                };
                                codes.set(v * pitch + r, code);
                            }
                        }
                    }
                },
            );
            shared_barrier();
            // A single writer per packed byte, including crossing codes and
            // zero padding in the last byte. Retire readers before reuse.
            WorkItemDomain::Full(THREADS as u32).for_each_item(
                #[inline(always)]
                |tid| {
                    for v in (tid as usize / DEFAULT_LANES..count).step_by(BATCH) {
                        let out = args.codes[part].offset_elements(destination(v) * bytes);
                        // Eight-bit codes are already in their final layout.
                        if bits == 8 && bytes.is_multiple_of(4) && out.is_aligned_by(4) && codes.is_aligned_by(4) {
                            for packet in (tid as usize % DEFAULT_LANES..bytes / 4).step_by(DEFAULT_LANES) {
                                let data = codes.offset_elements(v * pitch + packet * 4).load_aligned::<[u8; 4]>();
                                out.offset_elements(packet * 4).store_aligned(data);
                            }
                            continue;
                        }
                        for byte in (tid as usize % DEFAULT_LANES..bytes).step_by(DEFAULT_LANES) {
                            let first = byte * 8 / bits;
                            let mut word = codes.get(v * pitch + first) >> (byte * 8 % bits);
                            let mut i = first + 1;
                            while i < dim && i * bits < (byte + 1) * 8 {
                                word |= codes.get(v * pitch + i) << (i * bits - byte * 8);
                                i += 1;
                            }
                            out.set(byte, word);
                        }
                    }
                },
            );
            shared_barrier();
            job += execution::num_workgroups_x() as usize;
        }
    }
}

/// A prefix of `len` output elements. The input covers the corresponding
/// complete rows of `dim` elements. `rotation` is square and row major.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct TransformArgs<I, O> {
    pub input: Global<I>,
    pub rotation: Global<f32>,
    pub output: Global<O, ReadWrite>,
    pub strides: [u64; 3],
    pub len: u64,
    pub heads: u32,
    pub dim: u32,
}
#[clumsy_compute::kernel(plan)]
fn admit_rotation<I, O>(a: &TransformArgs<I, O>) -> Result<u64, LaunchError> {
    if a.len == 0 {
        return Ok(0);
    }
    if !(1..=512).contains(&a.dim) || a.heads == 0 || a.len > usize::MAX as u64 / 4 {
        return Err(LaunchError::InvalidWork("invalid rotation dimensions"));
    }
    Ok(a.len)
}
#[clumsy_compute::kernel(plan)]
fn transform_plan<I, O>(a: &TransformArgs<I, O>, _: &(), ctx: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(admit_rotation(a)?, ctx)
}
#[inline(always)]
unsafe fn transform<I: MemoryValue + CastImpl<f32>, O: MemoryValue, const TRANSPOSE: bool, const TILED: bool>(
    args: TransformArgs<I, O>,
) where
    f32: CastImpl<O>,
{
    if args.len == 0 || args.dim == 0 || args.heads == 0 {
        return;
    }
    let dim = args.dim as usize;
    let heads = args.heads as usize;
    let input = |row: usize, col: usize| unsafe {
        args.input
            .get(offset(args.strides, row / heads, row % heads, col))
            .conv::<f32>()
    };
    let matrix = |k: usize, c: usize| unsafe { args.rotation.get(if TRANSPOSE { k * dim + c } else { c * dim + k }) };
    #[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k8_tf32"))]
    if TILED {
        use clumsy_compute::nn::tile::{
            mma::Mma,
            projection,
        };
        clumsy_compute::with_workgroup_scratch!(|scratch: [f32; projection::SIZE]| {
            unsafe {
                projection::run::<f32, Mma<f32>>(
                    [(args.len as usize).div_ceil(dim), dim, dim],
                    scratch,
                    input,
                    matrix,
                    |r, c, x| {
                        let index = r * dim + c;
                        if index < args.len as usize {
                            args.output.set(index, x.conv::<O>());
                        }
                    },
                );
            }
        });
        return;
    }
    let mut index = execution::global_id_x();
    while index < args.len as usize {
        let row = index / dim;
        let coordinate = index % dim;
        let mut value = 0f32;
        for column in 0..dim {
            value += matrix(column, coordinate) * input(row, column);
        }
        unsafe {
            args.output.set(index, value.conv::<O>());
        }
        index += execution::global_size_x();
    }
}
#[clumsy_compute::kernel(launch=transform_plan, admit=admit_rotation)]
/// # Safety
/// Input/output and row-major rotation cover the declared extents, output is
/// disjoint, and all shape/stride arithmetic fits usize. Nonempty work requires
/// nonzero heads and dim. Q is not normalized. Multiplication is full F32.
pub unsafe fn clumsy_rotate_query(args: TransformArgs<BF16, f32>) {
    unsafe {
        transform::<BF16, f32, false, false>(args);
    }
}
#[clumsy_compute::kernel(launch=transform_plan, admit=admit_rotation)]
/// # Safety
/// Same mapped-region requirements as clumsy_rotate_query. Input is the
/// combined F32 value-basis result; final rounding occurs after inverse rotation.
pub unsafe fn clumsy_rotate_output(args: TransformArgs<f32, BF16>) {
    unsafe {
        transform::<f32, BF16, true, false>(args);
    }
}

#[clumsy_compute::kernel(plan)]
fn tiled_plan<I, O>(a: &TransformArgs<I, O>, _: &(), ctx: &LaunchContext<'_>) -> PlanResult {
    use clumsy_compute::{
        launch::{
            Backend,
            LaunchDecision,
        },
        nn::tile::projection,
    };
    let len = admit_rotation(a)?;
    if len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if ctx.gpu.backend != Backend::Cuda || ctx.gpu.subgroup_size != 32 || ctx.gpu.compute_capability.0 < 8 {
        return Err(LaunchError::InvalidGeometry("rotation requires TF32 MMA"));
    }
    let jobs = projection::tiles(len.div_ceil(a.dim as u64), a.dim as u64);
    LaunchPlan::subgroups(jobs, projection::THREADS as u32 / 32, jobs, 0, ctx)
}

/// # Safety
/// As for [`clumsy_rotate_query`], with the planned geometry and explicit
/// TF32 rounding of both matrix operands, for Fast use only.
#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k8_tf32"))]
#[clumsy_compute::kernel(launch=tiled_plan, admit=admit_rotation)]
pub unsafe fn clumsy_rotate_query_tf32(args: TransformArgs<BF16, f32>) {
    unsafe { transform::<_, _, false, true>(args) }
}

/// # Safety
/// As for [`clumsy_rotate_output`] with the same TF32 contract and launch
/// as [`clumsy_rotate_query_tf32`].
#[cfg(any(clumsy_host, clumsy_cuda_cap = "mma_m16n8k8_tf32"))]
#[clumsy_compute::kernel(launch=tiled_plan, admit=admit_rotation)]
pub unsafe fn clumsy_rotate_output_tf32(args: TransformArgs<f32, BF16>) {
    unsafe { transform::<_, _, true, true>(args) }
}
