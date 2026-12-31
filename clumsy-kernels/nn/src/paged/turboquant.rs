//! TurboQuant-MSE append and basis transforms. The shared FA2 body stages
//! centroid*norm operands directly from these pages; it never decodes a global
//! KV history. Independent implementation of Algorithm 1, arXiv:2504.19874v1.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    Backend,
    Gpu,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    execution,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
};
#[cfg(not(clumsy_spirv))]
use clumsy_compute::{
    encoding::turboquant,
    ops::{
        Policy,
        Sqrt,
        UnaryOp,
    },
    row,
    subgroup::DEFAULT_LANES,
};

#[cfg(not(clumsy_spirv))]
mod rotation;

#[cfg(clumsy_host)]
fn native_transform(gpu: &Gpu) -> bool {
    gpu.backend == Backend::Cuda && gpu.subgroup_size == 32 && gpu.compute_capability.0 >= 8
}

/// Prefer tiled TF32 when Fast permits rounding, a full output tile exists,
/// and total tile jobs cover the SMs. Small workloads keep the scalar entry's lower
/// register demand and finer output-coordinate parallelism.
#[cfg(clumsy_host)]
pub fn prefer_tiled_transform(len: u64, dim: u32, gpu: &Gpu) -> bool {
    use clumsy_compute::ops::NumericalPolicy;
    if !matches!(NumericalPolicy::default(), NumericalPolicy::Fast)
        || !native_transform(gpu)
        || dim < rotation::COLUMNS as u32
        || len / u64::from(dim) < rotation::ROWS as u64
        || gpu.compute_unit_count == 0
    {
        return false;
    }
    let tiles = len
        .div_ceil(u64::from(dim))
        .div_ceil(rotation::ROWS as u64)
        .checked_mul(u64::from(dim).div_ceil(rotation::COLUMNS as u64));
    tiles.is_some_and(|tiles| tiles >= u64::from(gpu.compute_unit_count))
}

/// Canonical packed vectors indexed by physical slot then KV head. Norms use
/// the same vector index. Parameters belong to this codebook, not another seed.
/// Bits are in 1..=8; each vector contains ceil(dim * bits / 8) initialized
/// bytes and the codebook contains 2^bits centroids.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Source {
    pub codes: Global<u8>,
    pub norms: Global<f32>,
    pub centroids: Global<f32>,
    pub bits: u32,
}
impl super::flash::Source for Source {
    const ROUND_OUTPUT: bool = false;
    #[inline(always)]
    unsafe fn stage(
        self,
        _: [u64; 3],
        slot: usize,
        head: u32,
        heads: u32,
        col: u32,
        dim: u32,
        target: super::flash::Scratch<u8>,
    ) {
        let vector = slot * heads as usize + head as usize;
        let bytes = (dim * self.bits).div_ceil(8) as usize;
        let codes = unsafe { core::slice::from_raw_parts(self.codes.offset_elements(vector * bytes).as_ptr(), bytes) };
        let norm = unsafe { self.norms.get(vector) };
        let mut values = [0u32; 4];
        if norm != 0. {
            // Eight-coordinate origins are byte-aligned at every supported bit
            // width. Read each payload byte once, including only the initialized
            // bytes of a partial final segment. Vector strides need not be aligned.
            let first = col / 8 * self.bits;
            let count = ((dim - col).min(8) * self.bits).div_ceil(8);
            let mut low = 0u32;
            let mut high = 0u32;
            #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
            for byte in 0..4 {
                if byte < count {
                    low |= u32::from(unsafe { *codes.get_unchecked((first + byte) as usize) }) << (8 * byte);
                }
                if byte + 4 < count {
                    high |= u32::from(unsafe { *codes.get_unchecked((first + byte + 4) as usize) }) << (8 * byte);
                }
            }
            let mask = (1u32 << self.bits) - 1;
            #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
            for i in 0..8 {
                if col + i < dim {
                    let value = unsafe { self.centroids.get((low & mask) as usize) } * norm;
                    values[(i / 2) as usize] |= (BF16::from_f32(value).to_bits() as u32) << (16 * (i % 2));
                }
                // Bits are in 1..=8, so neither shift reaches the word width.
                low = (low >> self.bits) | (high << (32 - self.bits));
                high >>= self.bits;
            }
        }
        unsafe {
            target.cast::<u32>().store(values);
        }
    }
}

/// Rotation followed by centroid indices; the norm reduction uses F64 and the
/// normalized rotations use F32, as in the host codec. A subgroup owns one vector.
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
fn append_plan(args: &AppendArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    row::plan(2 * u64::from(args.tokens) * u64::from(args.heads), context)
}
#[clumsy_compute::kernel(launch=append_plan, shader_exclude="TurboQuant append dynamically indexes arrays of storage bindings")]
/// # Safety
/// Slots are unique, in range and private writable tails. Each output covers
/// its complete slot/head domain. Inputs and parameters cover their declared
/// extents; parameters are finite MSE plans for dim and bits in 1..=8.
pub unsafe fn clumsy_turboquant_append(args: AppendArgs) {
    let vectors = args.tokens as usize * args.heads as usize;
    let dim = args.dim as usize;
    unsafe {
        row::each_row(2 * vectors, dim, || {
            |index, row| {
                let part = index / vectors;
                let index = index % vectors;
                let token = index / args.heads as usize;
                let head = index % args.heads as usize;
                let base = token * args.strides[part][0] as usize + head * args.strides[part][1] as usize;
                let input = #[inline(always)]
                |column| {
                    args.input[part]
                        .get(base + column * args.strides[part][2] as usize)
                        .to_f32()
                };
                let norm = row
                    .reduce(
                        row::Value::splat(()),
                        0f64,
                        #[inline(always)]
                        |column, _| {
                            let x = input(column) as f64;
                            x * x
                        },
                        #[inline(always)]
                        |a, b| a + b,
                    )
                    .map(
                        #[inline(always)]
                        |sum| Sqrt(Policy::Full).scalar(sum) as f32,
                    );
                let slot = args.slots.get(token) as usize;
                let vector = slot * args.heads as usize + head;
                norm.for_each(
                    #[inline(always)]
                    |lane, norm| {
                        if lane == 0 {
                            args.norms[part].set(vector, norm);
                        }
                    },
                );
                let bits = args.bits[part] as usize;
                let bytes = (dim * bits).div_ceil(8);
                let centroids = core::slice::from_raw_parts(
                    args.parameters[part].offset_elements(dim * dim).as_ptr(),
                    1usize << bits,
                );
                let lanes = row::Value::<u32>::lanes();
                let members = row::Value::full_mask();
                for first in (0..dim).step_by(DEFAULT_LANES) {
                    let mut rotated = norm.zip(
                        lanes,
                        #[inline(always)]
                        |norm, lane| {
                            let coordinate = first + lane as usize;
                            (norm != 0. && coordinate < dim, coordinate, 0f32)
                        },
                    );
                    rotated.zip_mut(
                        norm,
                        #[inline(always)]
                        |_, (active, coordinate, sum), norm| {
                            if *active {
                                for column in 0..dim {
                                    *sum +=
                                        args.parameters[part].get(*coordinate * dim + column) * (input(column) / norm);
                                }
                            }
                        },
                    );
                    let codes = rotated.map(
                        #[inline(always)]
                        |(active, _, value)| {
                            if active {
                                turboquant::nearest(centroids, value) as u32
                            } else {
                                0
                            }
                        },
                    );
                    // A subgroup-sized coordinate group ends on a byte boundary for
                    // every bit width. Gather bits before masked stores so each
                    // byte has one writer and all source lanes participate.
                    let mut packed = row::Value::splat(0u8);
                    for bit in 0..8 {
                        let source = lanes.map(
                            #[inline(always)]
                            |lane| ((lane as usize * 8 + bit) / bits).min(DEFAULT_LANES - 1) as u32,
                        );
                        let code = codes.shuffle::<{ DEFAULT_LANES as u32 }>(members, source);
                        packed.zip_mut(
                            code,
                            #[inline(always)]
                            |lane, packed, code| {
                                *packed |= (((code >> ((lane as usize * 8 + bit) % bits)) & 1) as u8) << bit;
                            },
                        );
                    }
                    packed.for_each(
                        #[inline(always)]
                        |lane, packed| {
                            let byte = first * bits / 8 + lane as usize;
                            if (lane as usize) < DEFAULT_LANES * bits / 8 && byte < bytes {
                                args.codes[part].set(vector * bytes + byte, packed);
                            }
                        },
                    );
                }
            }
        });
    }
}

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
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
fn transform_plan<I, O>(args: &TransformArgs<I, O>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if args.dim == 0 || args.heads == 0 {
        return Err(LaunchError::InvalidWork(
            "nonempty rotation needs a dimension and heads",
        ));
    }
    LaunchPlan::linear(args.len, 256, 4, context)
}
#[clumsy_compute::kernel(plan)]
fn tiled_transform_plan<I, O>(args: &TransformArgs<I, O>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if args.dim == 0 || args.heads == 0 {
        return Err(LaunchError::InvalidWork(
            "nonempty rotation needs a dimension and heads",
        ));
    }
    if !native_transform(context.gpu) {
        return Err(LaunchError::InvalidGeometry(
            "tiled rotation requires native TF32 with 32 lanes",
        ));
    }
    let tiles = args
        .len
        .div_ceil(u64::from(args.dim))
        .div_ceil(rotation::ROWS as u64)
        .checked_mul(u64::from(args.dim).div_ceil(rotation::COLUMNS as u64))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    LaunchPlan::subgroups(
        tiles,
        rotation::SUBGROUPS as u32,
        tiles.min(u64::from(context.gpu.compute_unit_count) * 4),
        0,
        context,
    )
}
#[inline(always)]
unsafe fn transform<I: MemoryValue + CastImpl<f32>, O: MemoryValue, const TRANSPOSE: bool>(args: TransformArgs<I, O>)
where
    f32: CastImpl<O>,
{
    if args.len == 0 || args.dim == 0 || args.heads == 0 {
        return;
    }
    let dim = args.dim as usize;
    let mut index = execution::global_id_x();
    while index < args.len as usize {
        let row = index / dim;
        let coordinate = index % dim;
        let base =
            row / args.heads as usize * args.strides[0] as usize + row % args.heads as usize * args.strides[1] as usize;
        let mut value = 0f32;
        for column in 0..dim {
            let matrix = if TRANSPOSE {
                column * dim + coordinate
            } else {
                coordinate * dim + column
            };
            value += unsafe { args.rotation.get(matrix) }
                * unsafe { args.input.get(base + column * args.strides[2] as usize) }.conv::<f32>();
        }
        unsafe {
            args.output.set(index, value.conv::<O>());
        }
        index += execution::global_size_x();
    }
}
#[clumsy_compute::kernel(launch=transform_plan)]
/// # Safety
/// Input/output and row-major rotation cover the declared extents, output is
/// disjoint, and all shape/stride arithmetic fits usize. Nonempty work requires
/// nonzero heads and dim. Q is not normalized. Multiplication is full F32.
pub unsafe fn clumsy_turboquant_query(args: TransformArgs<BF16, f32>) {
    unsafe {
        transform::<BF16, f32, false>(args);
    }
}
#[clumsy_compute::kernel(launch=transform_plan)]
/// # Safety
/// Same mapped-region requirements as clumsy_turboquant_query. Input is the
/// combined F32 value-basis result; final rounding occurs after inverse rotation.
pub unsafe fn clumsy_turboquant_output(args: TransformArgs<f32, BF16>) {
    unsafe {
        transform::<f32, BF16, true>(args);
    }
}

#[clumsy_compute::kernel(launch=tiled_transform_plan, max_threads=128, min_blocks=4,
                        cuda_requires=cfg(target_feature="sm_80"),
                        shader_exclude="tiled rotation requires the native TF32 matrix engine")]
/// # Safety
/// Same mapped-region requirements as clumsy_turboquant_query. Native calls
/// use exactly 128 convergent work items on CUDA with native TF32. This entry
/// rounds operands to TF32 and accumulates in F32. CPU runs its software atom.
pub unsafe fn clumsy_turboquant_query_tiled(args: TransformArgs<BF16, f32>) {
    if args.len != 0 {
        unsafe { rotation::run::<BF16, f32, false>(args) };
    }
}

#[clumsy_compute::kernel(launch=tiled_transform_plan, max_threads=128, min_blocks=4,
                        cuda_requires=cfg(target_feature="sm_80"),
                        shader_exclude="tiled rotation requires the native TF32 matrix engine")]
/// # Safety
/// Same mapped-region, launch and TF32 arithmetic contract as the tiled query
/// transform. Input is the combined F32 value basis; output rounds to BF16 once.
pub unsafe fn clumsy_turboquant_output_tiled(args: TransformArgs<f32, BF16>) {
    if args.len != 0 {
        unsafe { rotation::run::<f32, BF16, true>(args) };
    }
}
