//! Host selection and launch boundaries for the unfused GGML b12556 products.
//! A stage packet is usable for preflight: planning never reads operand memory.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::nn::quantized::QuantizedMatmulArgs;
use clumsy_compute::{
    DType,
    Scalar,
    TypedKernel,
    encoding::{
        self,
        ggml::activation::Scales,
    },
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
    nn::quantized::{
        Matmul,
        ggml::{
            self,
            OperandLayout,
        },
    },
};
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
use clumsy_compute::{
    encoding::{
        QuantizedFormat,
        ggml::{
            activation::Q8Block,
            vecdot::VectorWeight,
        },
    },
    launch::{
        Gpu,
        Lanes,
        LaunchError,
    },
};

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ProductArgs {
    pub lhs: Global<u8>,
    pub rhs: Global<u8>,
    pub output: Global<u8, ReadWrite>,
    pub axes: Global<u64>,
    pub packed: Global<u8, ReadWrite>,
    pub len: u64,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub lhs_strides: [u64; 2],
    pub rhs_strides: [u64; 2],
    pub batch_rank: u64,
    pub rhs_offset: u64,
    pub extent: u64,
    pub workgroup_count: u32,
    pub workgroup_size: u32,
    pub shared: u32,
    pub bf16: u32,
    pub parts: u32,
}

#[inline(always)]
fn operands<A: ProductArgsView>(a: &A) -> Matmul<A::LhsMemory, A::RhsMemory, A::OutputMemory, A::AxesMemory> {
    Matmul {
        lhs: a.lhs(),
        rhs: a.rhs(),
        output: a.output(),
        axes: a.axes(),
        len: a.len() as usize,
        m: a.m() as usize,
        n: a.n() as usize,
        k: a.k() as usize,
        lhs_strides: a.lhs_strides().map(|v| v as usize),
        rhs_strides: a.rhs_strides().map(|v| v as usize),
        batch_rank: a.batch_rank() as usize,
        rhs_offset: a.rhs_offset() as usize,
    }
}

#[clumsy_compute::kernel(plan)]
fn plan(a: &ProductArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let config = LaunchConfig {
        workgroup_count: [a.workgroup_count, 1, 1],
        workgroup_size: [a.workgroup_size, 1, 1],
        dynamic_shared_bytes: a.shared as usize,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: u64::from(a.workgroup_count),
    }))
}

type Entry = TypedKernel<ProductArgs>;

#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
fn vector_row_shape(m: u64, k: u64) -> Option<[u32; 3]> {
    let extent = k.checked_next_multiple_of(512)?;
    u32::try_from(extent.checked_sub(1)?).ok()?;
    let workgroup_count = [(extent / 256) as u32, u32::try_from(m).ok()?, 1];
    (m != 0).then_some(workgroup_count)
}

#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
fn vector_row_grid(m: u64, k: u64, gpu: &Gpu) -> Option<[u32; 3]> {
    let workgroup_count = vector_row_shape(m, k)?;
    (gpu.lanes() == Ok(Lanes::L32)
        && workgroup_count[0] <= gpu.max_grid(0, 256)
        && workgroup_count[1] <= gpu.max_grid(1, 1))
    .then_some(workgroup_count)
}

#[clumsy_compute::kernel(plan)]
fn plan_vector_rows(a: &ProductArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    let workgroup_count = vector_row_shape(a.m, a.k)
        .filter(|g| {
            a.bf16 == 0
                && a.batch_rank == 0
                && a.lhs_strides == [a.k, 1]
                && a.m.checked_mul(a.n) == Some(a.len)
                && u64::from(g[0]) * 256 == a.extent
        })
        .ok_or(LaunchError::InvalidWork("invalid GGML F32 row pack"))?;
    if gpu.lanes()? != Lanes::L32 {
        return Err(LaunchError::InvalidGeometry(
            "GGML F32 row pack requires 32-lane subgroups",
        ));
    }
    let config = LaunchConfig {
        workgroup_count,
        workgroup_size: [256, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: u64::from(workgroup_count[0]) * u64::from(workgroup_count[1]),
    }))
}

/// Host proof for the tiled kernels. Weight strides and K-panel advances stay pointer-sized.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
struct Matmul32Bounds {
    dims: [u64; 4],
    tiles: u32,
    extent: usize,
}

#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
impl Matmul32Bounds {
    fn new(rows: u32, tokens: u32, len: u64, m: u64, n: u64, k: u64) -> Option<Self> {
        let dims = [len, m, n, k];
        let (m, n) = (u32::try_from(m).ok()?, u32::try_from(n).ok()?);
        let matrix = u64::from(m) * u64::from(n);
        if matrix == 0 || len == 0 || !len.is_multiple_of(matrix) || k == 0 {
            return None;
        }
        // `len` is a count; the last element, not the count, must fit.
        u32::try_from(len - 1).ok()?;
        usize::try_from(len).ok()?;
        let batches = u32::try_from(len / matrix).ok()?;
        let tiles = n.div_ceil(rows).checked_mul(m.div_ceil(tokens))?.checked_mul(batches)?;
        // Power-of-two tile dimensions keep padded coordinates representable.
        let extent = OperandLayout::Matrix(Scales::Ds4).extent(usize::try_from(k).ok()?)?;
        let panels = u32::try_from(extent / 128).ok()?;
        // The 16-token worker widens before multiplying by 36, so only
        // the enclosing 32-token tile's word offset needs to fit in u32.
        let base_tokens = tokens.max(32);
        let last_token_tile = (m - 1) / base_tokens * base_tokens;
        (batches - 1)
            .checked_mul(panels)?
            .checked_mul(m)?
            .checked_add(last_token_tile)?
            .checked_mul(36)?;
        Some(Self { dims, tiles, extent })
    }
}

#[clumsy_compute::kernel(plan)]
fn plan_tiled<const ROWS: u32, const TOKENS: u32, const SPLIT: bool>(
    a: &ProductArgs,
    _: &(),
    context: &LaunchContext<'_>,
) -> PlanResult {
    let gpu = context.gpu;
    let shape = Matmul32Bounds::new(ROWS, TOKENS, a.len, a.m, a.n, a.k)
        .filter(|s| s.extent as u64 == a.extent)
        .ok_or(LaunchError::InvalidWork("tiled MMQ requires a Matmul32 packet"))?;
    let jobs = shape
        .tiles
        .checked_mul(a.parts)
        .filter(|_| a.parts > 0 && (a.parts > 1) == SPLIT && a.k.div_ceil(256) >= u64::from(a.parts))
        .ok_or(LaunchError::InvalidWork("invalid tiled MMQ partition count"))?;
    if gpu.lanes()? != Lanes::L32 {
        return Err(LaunchError::InvalidGeometry("tiled MMQ requires 32-lane subgroups"));
    }
    let workgroup_size = ggml::MMQ_WORKGROUP_SIZE as u32;
    let config = LaunchConfig {
        workgroup_count: [jobs.min(gpu.max_grid(0, workgroup_size)), 1, 1],
        workgroup_size: [workgroup_size, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: jobs.into(),
    }))
}

#[cfg(clumsy_host)]
fn admit_stream<const ROWS: u32, const TOKENS: u32, const K: u32>(a: &ProductArgs) -> Result<u64, LaunchError> {
    Matmul32Bounds::new(ROWS, TOKENS, a.len, a.m, a.n, a.k)
        .filter(|s| {
            s.extent as u64 == a.extent && ggml::tiled::StreamK::new(s.tiles, a.k as usize, a.parts, K).is_some()
        })
        .map(|s| u64::from(s.tiles))
        .ok_or(LaunchError::InvalidWork("invalid Stream-K worker grid"))
}

#[clumsy_compute::kernel(plan)]
fn plan_stream<const ROWS: u32, const TOKENS: u32, const K: u32>(
    a: &ProductArgs,
    unused: &(),
    context: &LaunchContext<'_>,
) -> PlanResult {
    let gpu = context.gpu;
    admit_stream::<ROWS, TOKENS, K>(a)?;
    if a.workgroup_count != a.parts || a.workgroup_size != ggml::MMQ_WORKGROUP_SIZE as u32 {
        return Err(LaunchError::InvalidWork("invalid Stream-K worker grid"));
    }
    if gpu.lanes()? != Lanes::L32 {
        return Err(LaunchError::InvalidGeometry("Stream-K MMQ requires 32-lane subgroups"));
    }
    plan(a, unused, context)
}

#[clumsy_compute::kernel(plan)]
fn plan_stream_finish<const ROWS: u32, const TOKENS: u32, const K: u32>(
    a: &ProductArgs,
    unused: &(),
    context: &LaunchContext<'_>,
) -> PlanResult {
    admit_stream::<ROWS, TOKENS, K>(a)?;
    plan(a, unused, context)
}

#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
fn grid_limit(gpu: Option<&Gpu>, workgroup_size: u32) -> u32 {
    // Pack, whole tiles and static partitions use grid-stride loops after this cap.
    gpu.map_or(u32::MAX, |g| g.max_grid(0, workgroup_size))
}

#[derive(Clone, Copy)]
struct Geometry {
    workgroup_count: u32,
    workgroup_size: u32,
    shared: u32,
}

#[derive(Clone, Copy)]
enum Stage {
    Pack,
    Multiply,
    Finish,
}

struct StageGeometry {
    pack: Geometry,
    multiply: Geometry,
    finish: Geometry,
}

/// First activation-row count that selects native MMQ instead of MMVQ.
pub const MMQ_MIN_ROWS: u64 = 8;

/// Native stages permitted by the caller's device/image preflight.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MmqMode {
    Disabled,
    Whole,
    Auto,
}

/// A reusable packed-product specialization. Addresses and allocated scratch
/// belong to each invocation, never to this recipe. Matrix dimensions are
/// output channels (`rows`) and activation rows (`tokens`) per workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PackedRecipe {
    Mmvq {
        columns: u32,
        rows: u32,
    },
    Mmq {
        rows: u32,
        tokens: u32,
    },
    SplitK {
        rows: u32,
        tokens: u32,
        parts: u32,
    },
    /// K128 splits at 128 values; K256 and K512 split at 256 values, with
    /// K512 unrolling two consecutive chunks inside the worker.
    StreamK {
        rows: u32,
        tokens: u32,
        k_chunk: u32,
        workers: u32,
    },
}
impl PackedRecipe {
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    fn tile(self) -> Option<[u32; 2]> {
        match self {
            Self::Mmvq { .. } => None,
            Self::Mmq { rows, tokens } | Self::SplitK { rows, tokens, .. } | Self::StreamK { rows, tokens, .. } => {
                Some([rows, tokens])
            }
        }
    }
}

#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
struct MatrixEntries {
    scales: Scales,
    pack: Entry,
    multiply: Entry,
    finish: Entry,
}

/// Pack scratch and multiply on one stream. The encoded allocation is never rewritten.
pub struct PackedProduct {
    pack: Entry,
    pub layout: OperandLayout,
    pub multiply: Entry,
    pub shared_bytes: usize,
    pub scratch_bytes: usize,
    matmul32: Option<[u64; 4]>,
    extent: usize,
    parts: u32,
    partial_offset: Option<usize>,
    recipe: PackedRecipe,
    finish: Entry,
    geometry: StageGeometry,
}

impl PackedProduct {
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    pub fn supports_matrix(format: QuantizedFormat) -> bool {
        !Self::supported_tiles(format).is_empty()
    }

    /// Geometries implemented by the shared algorithm. A native caller must
    /// additionally preflight the selected entry in its actual loaded image.
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    pub fn supported_tiles(format: QuantizedFormat) -> &'static [[u32; 2]] {
        matrix_tiles(format)
    }

    /// Two-pass shader recipe: one logical subgroup per pack workgroup,
    /// followed by MMVQ or the whole-K tile common to all matrix formats.
    /// Decline if the padded activation cannot fit one shader binding.
    /// Check both entries against the device and its published shader records
    /// before committing to physical weight reconstruction.
    #[cfg(clumsy_host)]
    pub fn prepare_shader<T: Scalar>(
        format: QuantizedFormat,
        reconstruction: DType,
        a: &QuantizedMatmulArgs<T>,
        axes: &[u64],
        binding_limit: usize,
    ) -> Result<Option<Self>, LaunchError> {
        fn work(a: &ProductArgs) -> Result<u64, LaunchError> {
            Ok(u64::from(a.workgroup_count) * u64::from(a.workgroup_size))
        }

        let recipe = if a.m >= MMQ_MIN_ROWS {
            PackedRecipe::Mmq { rows: 64, tokens: 32 }
        } else if let Some(recipe) = Self::vector_recipe(format, a.m, a.k) {
            recipe
        } else {
            return Ok(None);
        };
        let Some(batch) = Self::validate(format, reconstruction, a, axes, None)? else {
            return Ok(None);
        };
        let Some(mut product) = Self::prepare_validated(format, a, axes, None, batch, recipe, Some(binding_limit))?
        else {
            return Ok(None);
        };
        let groups = pack_subgroups(product.layout, product.scratch_bytes);
        product.geometry.pack = Geometry {
            workgroup_count: groups.min(u64::from(u32::MAX)) as u32,
            workgroup_size: 32,
            shared: 0,
        };
        product.pack = product.pack.with_admission(Some(work));
        product.multiply = product.multiply.with_admission(Some(work));
        Ok(Some(product))
    }

    /// Preferred MMVQ specialization, without the ordinary multi-group F32
    /// fallback restriction. Explicit preparation still validates the invocation.
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    pub fn vector_recipe(format: QuantizedFormat, m: u64, k: u64) -> Option<PackedRecipe> {
        let columns = m.min(if format == QuantizedFormat::Q2_K { 4 } else { 8 });
        let rows = vector(format, columns, k)?;
        Some(PackedRecipe::Mmvq {
            columns: columns as u32,
            rows,
        })
    }

    /// Preferred matrix geometry, independent of the MMVQ/MMQ row threshold.
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    pub fn matrix_tile<T: Scalar>(
        format: QuantizedFormat,
        a: &QuantizedMatmulArgs<T>,
        gpu: Option<&Gpu>,
    ) -> Option<[u32; 2]> {
        let supported = Self::supported_tiles(format);
        if supported.is_empty() {
            return None;
        }
        let batches = a.len.checked_div(a.m.checked_mul(a.n)?)?;
        let narrow = gpu.is_some_and(|g| {
            g.backend == clumsy_compute::launch::Backend::Hip
                || (a.k <= 1024
                    && a.n
                        .div_ceil(64)
                        .saturating_mul(a.m.div_ceil(32))
                        .saturating_mul(batches)
                        <= 2 * u64::from(g.compute_unit_count))
        });
        Some([
            if !narrow && supported.contains(&[128, 32]) {
                128
            } else {
                64
            },
            32,
        ])
    }

    pub fn recipe(&self) -> PackedRecipe {
        self.recipe
    }

    /// Prepare the ordinary preference with MMVQ fallback.
    /// Explicit tuning choices use `prepare_recipe` instead.
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    pub fn prepare<T: Scalar>(
        format: QuantizedFormat,
        reconstruction: DType,
        a: &QuantizedMatmulArgs<T>,
        axes: &[u64],
        gpu: Option<&Gpu>,
        mode: MmqMode,
    ) -> Result<Option<Self>, LaunchError> {
        let Some(batch) = Self::validate(format, reconstruction, a, axes, gpu)? else {
            return Ok(None);
        };
        let recipe = if a.m >= MMQ_MIN_ROWS
            && mode != MmqMode::Disabled
            && let Some([rows, _]) = Self::matrix_tile(format, a, gpu)
        {
            let Some(_) = Matmul32Bounds::new(rows, 32, a.len, a.m, a.n, a.k) else {
                return Ok(None);
            };
            let mut recipe = PackedRecipe::Mmq { rows, tokens: 32 };
            if mode == MmqMode::Auto
                && a.k >= 2048
                && let Some(g) = gpu
                && let Some(s) = Matmul32Bounds::new(64, 32, a.len, a.m, a.n, a.k)
                && s.tiles < g.compute_unit_count.saturating_mul(2)
                && let Some(work) = ggml::tiled::StreamK::new(s.tiles, a.k as usize, 1, 128)
            {
                let workers = g
                    .compute_unit_count
                    .saturating_mul(2)
                    .min(grid_limit(gpu, ggml::MMQ_WORKGROUP_SIZE as u32))
                    .min(work.total / 4)
                    .min(s.tiles.saturating_mul(4));
                if workers > 1 && !s.tiles.is_multiple_of(workers) {
                    recipe = PackedRecipe::StreamK {
                        rows: 64,
                        tokens: 32,
                        k_chunk: 128,
                        workers,
                    };
                }
            }
            // Reuse weights across a wider whole-K prompt tile only when the
            // resulting grid still supplies enough independent blocks.
            if matches!(recipe, PackedRecipe::Mmq { .. })
                && a.m >= 64
                && Self::supported_tiles(format).contains(&[64, 64])
                // For IQ weights, pair 32-token tiles only when neither half
                // is empty. Extra padding can outweigh the savings in weight decoding.
                && (a.m.div_ceil(32).is_multiple_of(2) || matches!(format, QuantizedFormat::Q5_K | QuantizedFormat::Q6_K))
                && let Some(g) = gpu
                && g.backend == clumsy_compute::launch::Backend::Cuda
                && let Some(large) = Matmul32Bounds::new(64, 64, a.len, a.m, a.n, a.k)
                && large.tiles >= g.compute_unit_count.saturating_mul(2)
            {
                recipe = PackedRecipe::Mmq { rows: 64, tokens: 64 };
            }
            recipe
        } else {
            let columns = a.m.min(if format == QuantizedFormat::Q2_K { 4 } else { 8 });
            if a.m > columns && T::DTYPE == DType::F32 && format != QuantizedFormat::IQ1_M {
                return Ok(None);
            }
            let Some(recipe) = Self::vector_recipe(format, a.m, a.k) else {
                return Ok(None);
            };
            recipe
        };
        Self::prepare_validated(format, a, axes, gpu, batch, recipe, None)
    }

    /// Prepare one legal specialization without shape or occupancy preferences.
    /// Physical F32 weight reconstruction, packing, subgroup width, coordinate and
    /// scratch bounds remain mandatory. Native entry availability and resources
    /// are checked by planning every stage against the actual loaded image.
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    pub fn prepare_recipe<T: Scalar>(
        format: QuantizedFormat,
        reconstruction: DType,
        a: &QuantizedMatmulArgs<T>,
        axes: &[u64],
        gpu: Option<&Gpu>,
        recipe: PackedRecipe,
    ) -> Result<Option<Self>, LaunchError> {
        let Some(batch) = Self::validate(format, reconstruction, a, axes, gpu)? else {
            return Ok(None);
        };
        Self::prepare_validated(format, a, axes, gpu, batch, recipe, None)
    }

    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    fn validate<T: Scalar>(
        format: QuantizedFormat,
        reconstruction: DType,
        a: &QuantizedMatmulArgs<T>,
        axes: &[u64],
        gpu: Option<&Gpu>,
    ) -> Result<Option<(usize, u64)>, LaunchError> {
        // Scratch, workgroup size and reduction order assume 32 compiled lanes.
        // Integer dots use the physical weight scale, so a view that first
        // rounds reconstructed weights through F16 or BF16 is inapplicable.
        if reconstruction != DType::F32
            || !matches!(T::DTYPE, DType::F32 | DType::BF16)
            || gpu.is_some_and(|g| g.lanes() != Ok(Lanes::L32))
        {
            return Ok(None);
        }
        if a.len == 0 || a.m == 0 || a.n == 0 || a.k == 0 || a.rhs_strides[0] != 1 || a.lhs_strides[1] != 1 {
            return Ok(None);
        }
        let block = format.block_values() as u64;
        let rank = usize::try_from(a.batch_rank).map_err(|_| LaunchError::ArithmeticOverflow)?;
        if Some(axes.len()) != rank.checked_mul(3) {
            return Err(LaunchError::InvalidWork("invalid GGML batch axes"));
        }
        if !a.k.is_multiple_of(block)
            || !a.rhs_offset.is_multiple_of(block)
            || !a.rhs_strides[1].is_multiple_of(block)
            || !axes[2 * rank..].iter().all(|s| s.is_multiple_of(block))
        {
            return Ok(None);
        }
        let matrix = a.m.checked_mul(a.n).ok_or(LaunchError::ArithmeticOverflow)?;
        if !a.len.is_multiple_of(matrix) {
            return Err(LaunchError::InvalidWork("incomplete GGML batch"));
        }
        Ok(Some((rank, a.len / matrix)))
    }

    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    fn prepare_validated<T: Scalar>(
        format: QuantizedFormat,
        a: &QuantizedMatmulArgs<T>,
        axes: &[u64],
        gpu: Option<&Gpu>,
        (rank, batches): (usize, u64),
        recipe: PackedRecipe,
        binding_limit: Option<usize>,
    ) -> Result<Option<Self>, LaunchError> {
        let mut matmul32 = None;
        let mut parts = 1;
        let mut partial_elements = 0;
        let (layout, pack, multiply, finish, workgroup_count, workgroup_size, shared) =
            if let Some([rows, tokens]) = recipe.tile() {
                let Some(entries) = matrix_entries(format, recipe) else {
                    return Ok(None);
                };
                let Some(shape) = Matmul32Bounds::new(rows, tokens, a.len, a.m, a.n, a.k) else {
                    return Ok(None);
                };
                if axes[..rank].iter().any(|&dim| dim == 0 || dim > batches) {
                    return Err(LaunchError::InvalidWork("invalid Matmul32 batch dimension"));
                }
                let workgroup_count = match recipe {
                    PackedRecipe::Mmq { .. } => shape.tiles,
                    PackedRecipe::SplitK { parts: count, .. } => {
                        if count <= 1 || a.k.div_ceil(256) < u64::from(count) {
                            return Ok(None);
                        }
                        let Some(jobs) = shape.tiles.checked_mul(count) else {
                            return Ok(None);
                        };
                        parts = count;
                        partial_elements = a.len as usize;
                        jobs
                    }
                    PackedRecipe::StreamK { k_chunk, workers, .. } => {
                        if ggml::tiled::StreamK::new(shape.tiles, a.k as usize, workers, k_chunk).is_none()
                            || workers > grid_limit(gpu, ggml::MMQ_WORKGROUP_SIZE as u32)
                        {
                            return Ok(None);
                        }
                        parts = workers;
                        partial_elements = 2 * rows as usize * tokens as usize;
                        workers
                    }
                    PackedRecipe::Mmvq { .. } => unreachable!(),
                };
                matmul32 = Some(shape);
                (
                    OperandLayout::Matrix(entries.scales),
                    entries.pack,
                    entries.multiply,
                    entries.finish,
                    u64::from(workgroup_count),
                    ggml::MMQ_WORKGROUP_SIZE as u32,
                    0,
                )
            } else {
                let PackedRecipe::Mmvq { columns, rows } = recipe else {
                    unreachable!()
                };
                let Some((multiply, subgroups)) = vector_entries(format, columns, rows) else {
                    return Ok(None);
                };
                let workgroup_count =
                    a.n.div_ceil(u64::from(rows))
                        .checked_mul(a.m.div_ceil(u64::from(columns)))
                        .and_then(|v| v.checked_mul(batches))
                        .ok_or(LaunchError::ArithmeticOverflow)?;
                (
                    OperandLayout::Vector,
                    if T::DTYPE == DType::F32
                        && rank == 0
                        && batches == 1
                        && a.lhs_strides == [a.k, 1]
                        && gpu.is_some_and(|g| vector_row_grid(a.m, a.k, g).is_some())
                    {
                        clumsy_ggml_pack_vector_rows::TYPED
                    } else {
                        clumsy_ggml_pack_vector::TYPED
                    },
                    multiply,
                    clumsy_ggml_mmq_sum_parts::TYPED,
                    workgroup_count,
                    subgroups * 32,
                    (subgroups - 1) * 32 * columns * rows * 4,
                )
            };
        let extent = match &matmul32 {
            Some(shape) => shape.extent,
            None => layout.extent(a.k as usize).ok_or(LaunchError::ArithmeticOverflow)?,
        };
        let pack_bytes = layout
            .bytes(a.m as usize, a.k as usize, batches as usize)
            .filter(|&n| n <= isize::MAX as usize);
        if let Some(limit) = binding_limit
            && pack_bytes.is_none_or(|bytes| bytes > limit)
        {
            return Ok(None);
        }
        let pack_bytes = pack_bytes.ok_or(LaunchError::ArithmeticOverflow)?;
        // MMVQ packs depend on the activation, not the weight format. Matrix
        // recipes use different activation scaling and need separate scratch.
        // Every stage overwrites its live output/partial slots; repeated dispatch
        // needs no zero reset. Unread boundary slots may retain arbitrary bytes.
        let scratch_bytes = if parts > 1 {
            partial_elements
                .checked_mul(parts as usize)
                .and_then(|v| v.checked_mul(size_of::<f32>()))
                .and_then(|bytes| pack_bytes.checked_add(bytes))
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or(LaunchError::ArithmeticOverflow)?
        } else {
            pack_bytes
        };
        let geom = |workgroup_count: u64, workgroup_size, shared| Geometry {
            workgroup_count: workgroup_count.min(u64::from(grid_limit(gpu, workgroup_size))) as u32,
            workgroup_size,
            shared,
        };
        let pack_subgroups = pack_subgroups(layout, pack_bytes);
        let finish_grid = if matches!(recipe, PackedRecipe::StreamK { .. }) {
            u64::from(matmul32.as_ref().unwrap().tiles)
        } else {
            a.len.div_ceil(256)
        };
        Ok(Some(Self {
            pack,
            layout,
            multiply,
            finish,
            recipe,
            shared_bytes: shared as usize,
            scratch_bytes,
            matmul32: matmul32.map(|shape| shape.dims),
            extent,
            parts,
            partial_offset: (parts > 1).then_some(pack_bytes),
            geometry: StageGeometry {
                pack: geom(pack_subgroups.div_ceil(8), 256, 0),
                multiply: geom(workgroup_count, workgroup_size, shared),
                finish: geom(finish_grid, 256, 0),
            },
        }))
    }

    pub fn is_split(&self) -> bool {
        self.partial_offset.is_some()
    }

    /// Pack, multiply, then combine partial tiles or planes on the same stream if needed.
    pub fn stages<T: Scalar>(
        &self,
        a: &QuantizedMatmulArgs<T>,
        scratch: *mut u8,
    ) -> impl Iterator<Item = (Entry, ProductArgs)> {
        if let Some(dims) = self.matmul32 {
            assert_eq!(dims, [a.len, a.m, a.n, a.k], "cannot rebind a different Matmul32 shape");
        }
        let partial = scratch.wrapping_add(self.partial_offset.unwrap_or(0));
        let stages = [Stage::Pack, Stage::Multiply]
            .into_iter()
            .chain(self.is_split().then_some(Stage::Finish));
        stages.map(move |stage| {
            let (entry, g) = match stage {
                Stage::Pack => (self.pack, self.geometry.pack),
                Stage::Multiply => (self.multiply, self.geometry.multiply),
                Stage::Finish => (self.finish, self.geometry.finish),
            };
            (
                entry,
                ProductArgs {
                    lhs: if matches!(stage, Stage::Finish) {
                        Global::new(partial)
                    } else {
                        a.lhs.cast()
                    },
                    rhs: a.rhs,
                    output: if matches!(stage, Stage::Multiply) && matches!(self.recipe, PackedRecipe::SplitK { .. }) {
                        Global::new_mut(partial)
                    } else {
                        a.output.cast()
                    },
                    axes: a.axes,
                    packed: Global::new_mut(scratch),
                    len: a.len,
                    m: a.m,
                    n: a.n,
                    k: a.k,
                    lhs_strides: a.lhs_strides,
                    rhs_strides: a.rhs_strides,
                    batch_rank: a.batch_rank,
                    rhs_offset: a.rhs_offset,
                    extent: self.extent as u64,
                    workgroup_count: g.workgroup_count,
                    workgroup_size: g.workgroup_size,
                    shared: g.shared,
                    bf16: u32::from(T::DTYPE == DType::BF16),
                    parts: self.parts,
                },
            )
        })
    }
}

#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
fn pack_subgroups(layout: OperandLayout, bytes: usize) -> u64 {
    let blocks = if matches!(layout, OperandLayout::Matrix(_)) {
        4
    } else {
        1
    };
    (bytes / size_of::<Q8Block>() / blocks) as u64
}

#[clumsy_compute::kernel(launch=plan, shader_workgroup=[32,1,1])]
/// # Safety
/// Full subgroups and valid rows of the indicated activation dtype; aligned disjoint scratch sized by `PackedProduct`.
pub unsafe fn clumsy_ggml_pack_vector(a: ProductArgs) {
    unsafe {
        ggml::pack(
            &operands(&a),
            a.bf16() != 0,
            OperandLayout::Vector,
            a.extent() as usize,
            a.packed(),
        );
    }
}

#[clumsy_compute::kernel(launch=plan_vector_rows, shader_workgroup=[32,1,1])]
/// # Safety
/// Unbatched contiguous F32 rows and disjoint vector scratch. CUDA/HIP use the
/// grid from `plan_vector_rows`; shaders use a one-dimensional grid of logical32s.
pub unsafe fn clumsy_ggml_pack_vector_rows(a: ProductArgs) {
    unsafe {
        ggml::pack_vector_rows(
            a.lhs().cast(),
            a.packed().cast(),
            a.m() as usize,
            a.k() as usize,
            a.extent() as usize,
        )
    }
}

macro_rules! matrix_pack {
    ($entry:ident, $scales:ident) => {
        #[clumsy_compute::kernel(launch=plan, shader_workgroup=[32,1,1])]
        /// # Safety
        /// Full subgroups, initialized inputs and disjoint matrix scratch as sized by `PackedProduct`.
        pub unsafe fn $entry(a: ProductArgs) {
            unsafe {
                ggml::pack(
                    &operands(&a),
                    a.bf16() != 0,
                    OperandLayout::Matrix(Scales::$scales),
                    a.extent() as usize,
                    a.packed(),
                );
            }
        }
    };
}
matrix_pack!(clumsy_ggml_pack_d4, D4);
matrix_pack!(clumsy_ggml_pack_ds4, Ds4);
matrix_pack!(clumsy_ggml_pack_d2s6, D2s6);

#[cfg(any(not(clumsy_hip), clumsy_amdgpu_wave = "32"))]
macro_rules! tiled_product {
    ($entry:ident, $weight:ty, $rows:literal, $tokens:literal, $pack:ident, $split:literal, $stream_k:literal, $plan:path) => {
        // D2s6 needs two extra sum fragments per panel. Unrolling two blocks
        // in Stream512 spills at 128 on gfx1201; relaxing Q6_K as well slows it down.
        #[clumsy_compute::kernel(launch = $plan, max_threads = ggml::MMQ_WORKGROUP_SIZE,
            target_registers_per_thread = if cfg!(clumsy_hip) && $stream_k == 512 && matches!(Scales::$pack, Scales::D2s6) {
                256
            } else {
                128
            },
            shader_workgroup = [ggml::MMQ_WORKGROUP_SIZE as u32, 1, 1])]
        #[doc = concat!("Uses the `", stringify!($pack), "` activation pack.")]
        /// # Safety
        /// Requires complete blocks of the named weight format, its finished pack,
        /// a Matmul32-representable shape, 256 work items and the output allocation
        /// for this part count as sized and bound by `PackedProduct`.
        pub unsafe fn $entry(a: ProductArgs) {
            type Packed = Global<u32, ReadWrite>;
            type Scratch = clumsy_compute::memory::WorkgroupScratch<u32>;
            use ggml::tiled::weight::{GroupScale, MmqWeight};
            const { assert!(matches!(<<$weight as MmqWeight>::Scale as GroupScale>::ACTIVATION, Scales::$pack)); }
            const COLS: usize = ggml::tiled::token_tiles($rows, $tokens);
            const WORDS: usize = ggml::tiled::tile_words::<$weight, $tokens, COLS, Packed, Scratch>();
            #[cfg(clumsy_device)]
            clumsy_compute::shared_memory!(tile: [u32; WORDS]);
            #[cfg(clumsy_host)]
            let mut space = clumsy_compute::memory::CpuScratch::<u32, WORDS>::uninit();
            #[cfg(clumsy_host)]
            let tile = space.view_mut();
            let packed: Packed = a.packed().cast();
            let tile: Scratch = tile;
            unsafe { ggml::tiled::run::<$weight, $split, $stream_k, $tokens, COLS, _, _>(&operands(&a), a.bf16() != 0, a.parts(), packed, a.extent() as usize, tile) };
        }
    };
}
// Each geometry names real entry points, so host availability is checked
// against the image rather than inferred from a format or GPU model.
#[cfg(any(not(clumsy_hip), clumsy_amdgpu_wave = "32"))]
macro_rules! geometry_products {
    ($weight:ident, $pack:ident, $rows:literal, $tokens:literal, $tag:tt) => {
        paste::paste! {
            tiled_product!([<clumsy_ggml_mmq $tag _ $weight:lower>], encoding::$weight, $rows, $tokens, $pack,
                false, 0, plan_tiled::<$rows, $tokens, false>);
            tiled_product!([<clumsy_ggml_mmq $tag _split_ $weight:lower>], encoding::$weight, $rows, $tokens, $pack,
                true, 0, plan_tiled::<$rows, $tokens, true>);
            tiled_product!([<clumsy_ggml_stream128_ $tag _ $weight:lower>], encoding::$weight, $rows, $tokens, $pack,
                false, 128, plan_stream::<$rows, $tokens, 128>);
            tiled_product!([<clumsy_ggml_stream256_ $tag _ $weight:lower>], encoding::$weight, $rows, $tokens, $pack,
                false, 256, plan_stream::<$rows, $tokens, 256>);
            tiled_product!([<clumsy_ggml_stream512_ $tag _ $weight:lower>], encoding::$weight, $rows, $tokens, $pack,
                false, 512, plan_stream::<$rows, $tokens, 512>);
        }
    };
}
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
macro_rules! matrix_tile_entries {
    ($weight:ident, $pack:ident, $tag:tt, $recipe:expr) => { paste::paste! {{
        let (multiply, finish) = match $recipe {
            PackedRecipe::Mmq { .. } => ([<clumsy_ggml_mmq $tag _ $weight:lower>]::TYPED, clumsy_ggml_mmq_sum_parts::TYPED),
            PackedRecipe::SplitK { .. } => ([<clumsy_ggml_mmq $tag _split_ $weight:lower>]::TYPED, clumsy_ggml_mmq_sum_parts::TYPED),
            PackedRecipe::StreamK { k_chunk: 128, .. } => ([<clumsy_ggml_stream128_ $tag _ $weight:lower>]::TYPED, [<clumsy_ggml_stream128_ $tag _finish>]::TYPED),
            PackedRecipe::StreamK { k_chunk: 256, .. } => ([<clumsy_ggml_stream256_ $tag _ $weight:lower>]::TYPED, [<clumsy_ggml_stream256_ $tag _finish>]::TYPED),
            PackedRecipe::StreamK { k_chunk: 512, .. } => ([<clumsy_ggml_stream512_ $tag _ $weight:lower>]::TYPED, [<clumsy_ggml_stream256_ $tag _finish>]::TYPED),
            _ => return None,
        };
        MatrixEntries { scales: Scales::$pack, pack: [<clumsy_ggml_pack_ $pack:lower>]::TYPED, multiply, finish }
    }} };
}
// The same format list emits device entry points and the host selection table.
// With eight subgroups and 64 rows, HIP's 16-column MMA tile requires 32 tokens;
// 64×16 and the bracketed whole-K tiles are emitted only on non-HIP targets.
macro_rules! matrix_products {
    (wide { $($wide:ident: $wp:ident $([$wt:literal])?),+ }, compact { $($compact:ident: $cp:ident $([$ct:literal])?),+ }) => {
        $(
            #[cfg(not(clumsy_hip))]
            geometry_products!($wide, $wp, 128, 32, 128);
            #[cfg(any(not(clumsy_hip), clumsy_amdgpu_wave = "32"))]
            geometry_products!($wide, $wp, 64, 32, 64);
            #[cfg(not(clumsy_hip))]
            geometry_products!($wide, $wp, 64, 16, 64x16);
        )+
        $(
            #[cfg(any(not(clumsy_hip), clumsy_amdgpu_wave = "32"))]
            geometry_products!($compact, $cp, 64, 32, 64);
            #[cfg(not(clumsy_hip))]
            geometry_products!($compact, $cp, 64, 16, 64x16);
        )+
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        fn matrix_tiles(format: QuantizedFormat) -> &'static [[u32; 2]] {
            match format {
                $( QuantizedFormat::$wide => &[[64, 32], [128, 32], [64, 16] $(, [64, $wt])?], )+
                $( QuantizedFormat::$compact => &[[64, 32], [64, 16] $(, [64, $ct])?], )+
                _ => &[],
            }
        }
        #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
        fn matrix_entries(format: QuantizedFormat, recipe: PackedRecipe) -> Option<MatrixEntries> {
            let [rows, tokens] = recipe.tile()?;
            Some(match (format, rows, tokens) {
                $(
                    (QuantizedFormat::$wide, 64, 32) => matrix_tile_entries!($wide, $wp, 64, recipe),
                    (QuantizedFormat::$wide, 128, 32) => matrix_tile_entries!($wide, $wp, 128, recipe),
                    (QuantizedFormat::$wide, 64, 16) => matrix_tile_entries!($wide, $wp, 64x16, recipe),
                    $((QuantizedFormat::$wide, 64, $wt) if matches!(recipe, PackedRecipe::Mmq { .. }) => paste::paste! {
                        MatrixEntries {
                            scales: Scales::$wp,
                            pack: [<clumsy_ggml_pack_ $wp:lower>]::TYPED,
                            multiply: [<clumsy_ggml_mmq64_m $wt _ $wide:lower>]::TYPED,
                            finish: clumsy_ggml_mmq_sum_parts::TYPED,
                        }
                    },)?
                )+
                $(
                    (QuantizedFormat::$compact, 64, 32) => matrix_tile_entries!($compact, $cp, 64, recipe),
                    (QuantizedFormat::$compact, 64, 16) => matrix_tile_entries!($compact, $cp, 64x16, recipe),
                    $((QuantizedFormat::$compact, 64, $ct) if matches!(recipe, PackedRecipe::Mmq { .. }) => paste::paste! {
                        MatrixEntries {
                            scales: Scales::$cp,
                            pack: [<clumsy_ggml_pack_ $cp:lower>]::TYPED,
                            multiply: [<clumsy_ggml_mmq64_m $ct _ $compact:lower>]::TYPED,
                            finish: clumsy_ggml_mmq_sum_parts::TYPED,
                        }
                    },)?
                )+
                _ => return None,
            })
        }
        $($(
            #[cfg(not(clumsy_hip))]
            paste::paste! {
                tiled_product!([<clumsy_ggml_mmq64_m $wt _ $wide:lower>], encoding::$wide, 64, $wt, $wp,
                    false, 0, plan_tiled::<64, $wt, false>);
            }
        )?)+
        $($(
            #[cfg(not(clumsy_hip))]
            paste::paste! {
                tiled_product!([<clumsy_ggml_mmq64_m $ct _ $compact:lower>], encoding::$compact, 64, $ct, $cp,
                    false, 0, plan_tiled::<64, $ct, false>);
            }
        )?)+
    };
}
matrix_products!(
    wide {
        Q8_0: D4,
        Q4_K: Ds4,
        Q5_K: Ds4[64],
        IQ4_XS: D4[64]
    },
    compact {
        IQ1_M: D4,
        Q6_K: D4[64],
        IQ1_S: Ds4,
        IQ2_XXS: D4[64],
        IQ2_XS: D4[64],
        IQ2_S: D4[64],
        IQ3_XXS: D4[64],
        IQ3_S: D4[64],
        Q2_K: D2s6
    }
);

macro_rules! stream_finish {
    ($rows:literal, $tokens:literal, $tag:tt, $k:literal) => {
        paste::paste! {
            #[clumsy_compute::kernel(
                launch = plan_stream_finish::<$rows, $tokens, $k>,
                admit = admit_stream::<$rows, $tokens, $k>,
                max_threads = 256,
                shader_workgroup = [256, 1, 1],
            )]
            /// # Safety
            /// `lhs` holds two completed F32 tile slots per worker from the matching
            /// geometry and schedule; `output` is its disjoint final destination.
            pub unsafe fn [<clumsy_ggml_stream $k _ $tag _finish>](a: ProductArgs) {
                let (m, n) = (a.m() as u32, a.n() as u32);
                if m == 0 || n == 0 {
                    return;
                }
                let batches = a.len() / u64::from(m) / u64::from(n);
                let tiles = m.div_ceil($tokens) * n.div_ceil($rows) * batches as u32;
                let Some(schedule) = ggml::tiled::StreamK::new(tiles, a.k() as usize, a.parts(), $k) else {
                    return;
                };
                unsafe {
                    ggml::tiled::finish_stream::<$rows, $tokens>(
                        m, n, tiles, schedule, a.bf16() != 0, a.lhs().cast::<f32>(), a.output(),
                    )
                }
            }
        }
    };
}
stream_finish!(64, 32, 64, 128);
stream_finish!(64, 32, 64, 256);
#[cfg(not(clumsy_hip))]
stream_finish!(64, 16, 64x16, 128);
#[cfg(not(clumsy_hip))]
stream_finish!(64, 16, 64x16, 256);
#[cfg(not(clumsy_hip))]
stream_finish!(128, 32, 128, 128);
#[cfg(not(clumsy_hip))]
stream_finish!(128, 32, 128, 256);

#[clumsy_compute::kernel(launch = plan, max_threads = 256)]
/// # Safety
/// `lhs` holds `parts` completed F32 planes in K order; `output` is disjoint
/// and writable for `len` values of the indicated dtype.
pub unsafe fn clumsy_ggml_mmq_sum_parts(a: ProductArgs) {
    let len = a.len() as usize;
    let planes = a.lhs().cast::<f32>();
    use clumsy_compute::execution::{
        global_id_x,
        global_size_x,
    };
    for i in (global_id_x()..len).step_by(global_size_x()) {
        let mut v = unsafe { planes.get(i) };
        for part in 1..a.parts() as usize {
            v += unsafe { planes.get(part * len + i) };
        }
        if a.bf16() != 0 {
            unsafe {
                a.output()
                    .cast::<clumsy_compute::BF16>()
                    .set(i, clumsy_compute::BF16::from_f32(v))
            };
        } else {
            unsafe { a.output().cast::<f32>().set(i, v) };
        }
    }
}

macro_rules! vector_entry {
    ($b:ident, $m:literal, $w:literal, $r:literal) => {
        paste::paste! {
            #[clumsy_compute::kernel(launch=plan, shader_workgroup=[$w * 32,1,1])]
            /// # Safety
            /// The packed operand, specialization, workgroup geometry and scratch must match `PackedProduct`.
            pub unsafe fn [<clumsy_ggml_mmvq_ $b:lower _ $m x $r>](a: ProductArgs) {
                const WORDS: usize = ($w - 1) * $m * $r * clumsy_compute::subgroup::DEFAULT_LANES;
                let region = clumsy_compute::memory::LaunchShared::<f32>::first(WORDS);
                unsafe {
                    region.with_scratch::<WORDS>(
                        #[inline(always)]
                        |tmp| {
                            ggml::mmvq::<encoding::$b, $m, $w, $r>(
                                &operands(&a), a.bf16() != 0, a.packed().cast(), a.extent() as usize / 32, tmp,
                            );
                        },
                    );
                }
            }
        }
    };
}
macro_rules! vectors {($($b:ident=>$normal:literal),+)=>{paste::paste! {
    $(vector_entry!($b,1,4,$normal);vector_entry!($b,1,4,4);vector_entry!($b,2,4,2);vector_entry!($b,3,4,2);vector_entry!($b,4,4,2);
      vector_entry!($b,5,2,2);vector_entry!($b,6,2,2);vector_entry!($b,7,2,2);vector_entry!($b,8,2,2);)+
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    fn vector_entries(f: QuantizedFormat, columns: u32, rows: u32) -> Option<(Entry, u32)> {
        Some(match (f, columns, rows) {
            $(
                (QuantizedFormat::$b, 1, $normal) => ([<clumsy_ggml_mmvq_ $b:lower _1x $normal>]::TYPED, 4),
                (QuantizedFormat::$b, 1, 4) => ([<clumsy_ggml_mmvq_ $b:lower _1x4>]::TYPED, 4),
                (QuantizedFormat::$b, 2, 2) => ([<clumsy_ggml_mmvq_ $b:lower _2x2>]::TYPED, 4),
                (QuantizedFormat::$b, 3, 2) => ([<clumsy_ggml_mmvq_ $b:lower _3x2>]::TYPED, 4),
                (QuantizedFormat::$b, 4, 2) => ([<clumsy_ggml_mmvq_ $b:lower _4x2>]::TYPED, 4),
                (QuantizedFormat::$b, 5, 2) => ([<clumsy_ggml_mmvq_ $b:lower _5x2>]::TYPED, 2),
                (QuantizedFormat::$b, 6, 2) => ([<clumsy_ggml_mmvq_ $b:lower _6x2>]::TYPED, 2),
                (QuantizedFormat::$b, 7, 2) => ([<clumsy_ggml_mmvq_ $b:lower _7x2>]::TYPED, 2),
                (QuantizedFormat::$b, 8, 2) => ([<clumsy_ggml_mmvq_ $b:lower _8x2>]::TYPED, 2),
            )+
            _ => return None,
        })
    }
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    fn vector(f:QuantizedFormat,m:u64,k:u64)->Option<u32> {
        Some(match (f,m) {$((QuantizedFormat::$b,1)=>{
            let small=!matches!(f,QuantizedFormat::IQ3_S|QuantizedFormat::IQ3_XXS) && k/(f.block_values() as u64)<128/(encoding::$b::LANES as u64);
            if small {4} else {$normal}
        }, (QuantizedFormat::$b,2..=8)=>2,)+ _=>return None})
    }
}};}
vectors!(Q8_0=>1, Q2_K=>2, Q4_K=>1, Q5_K=>1, Q6_K=>1, IQ1_S=>2, IQ1_M=>2, IQ2_XXS=>1, IQ2_XS=>1, IQ2_S=>1, IQ3_XXS=>1, IQ3_S=>1, IQ4_XS=>1);
