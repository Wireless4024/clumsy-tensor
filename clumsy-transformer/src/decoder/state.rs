//! Physical sequence state: paged histories and fixed-size recurrent bundles.
//! Lane positions, page leases and publication belong to the decoder. Recurrent
//! allocation is not validity: a fresh/reset lane has no prior state.
use super::CacheLayout;
use clumsy_nn::{
    TransferLimits,
    TransferQueue,
};
use std::cell::OnceCell;
mod transfer;
use anyhow::{
    Context,
    ensure,
};
#[cfg(feature = "ggml")]
use clumsy_nn::Q8PagedKv;
use clumsy_nn::{
    BF16,
    Bf16PagedKv,
    DType,
    Device,
    EncodedExport,
    EncodedHistory,
    EncodedImport,
    EncodedLayout,
    EncodedParameters,
    Fp8PagedKv,
    KvSequence,
    PagedBatch,
    PagedEncoding,
    ParameterExport,
    Result,
    StoredBytes,
    StoredTensor,
    Tensor,
    TensorMut,
    TurboQuantPagedKv,
};
#[cfg(test)]
pub(super) use transfer::RestorePause;
pub(super) use transfer::RestoredState;
pub(super) use transfer::pages;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistoryId {
    pub(crate) pool: usize,
    pub(crate) layer: usize,
    index: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrentId(pub(crate) usize);
#[derive(Clone, Debug)]
pub struct StateTensor {
    pub dims: Vec<usize>,
    pub dtype: DType,
    pub device: Device,
}
struct HistorySpec {
    id: HistoryId,
    retained: Option<usize>,
}
/// Inference history representation. Every codec supports exact encoded checkpoints;
/// encoded formats do not support dense history interchange.
/// Parses `bf16`, `fp8`, `q8_0` or `turboquant:K:V` (independent widths in 1..=8).
/// Defaults to Q8_0 with `ggml` (enabled by default), or BF16 without that codec.
/// `from_env` opts into environment lookup; model constructors do not read process state.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum KvFormat {
    Bf16,
    Fp8,
    #[allow(non_camel_case_types)]
    Q8_0,
    TurboQuant {
        k: u8,
        v: u8,
    },
}
impl Default for KvFormat {
    fn default() -> Self {
        Self::BUILD_DEFAULT
    }
}
impl std::str::FromStr for KvFormat {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value.trim() {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "q8_0" => Ok(Self::Q8_0),
            value => {
                let (k, v) = value
                    .strip_prefix("turboquant:")
                    .and_then(|value| value.split_once(':'))
                    .context("expected bf16, fp8, q8_0 or turboquant:K:V")?;
                let (k, v) = (k.parse::<u8>()?, v.parse::<u8>()?);
                let format = Self::TurboQuant { k, v };
                format.validate()?;
                Ok(format)
            }
        }
    }
}
impl std::fmt::Display for KvFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bf16 => f.write_str("bf16"),
            Self::Fp8 => f.write_str("fp8"),
            Self::Q8_0 => f.write_str("q8_0"),
            Self::TurboQuant { k, v } => write!(f, "turboquant:{k}:{v}"),
        }
    }
}
impl KvFormat {
    pub const BUILD_DEFAULT: Self = if cfg!(feature = "ggml") { Self::Q8_0 } else { Self::Bf16 };

    /// Can verification discard later rows without changing earlier results?
    /// FP8 shares a K/V scale across a page and a query scale across the batch.
    /// Even one-token pages do not isolate the query from rejected proposals.
    pub fn supports_drafted_prefix(self) -> bool {
        match self {
            Self::Fp8 => false,
            Self::Bf16 | Self::TurboQuant { .. } | Self::Q8_0 => true,
        }
    }

    /// Check codec availability and parameters without allocating a cache.
    pub fn validate(self) -> Result<()> {
        ensure!(self.is_compiled(), "Q8_0 KV requires the ggml feature");
        if let Self::TurboQuant { k, v } = self {
            ensure!(
                (1..=8).contains(&k) && (1..=8).contains(&v),
                "TurboQuant K/V widths must be in 1..=8"
            );
        }
        Ok(())
    }
    /// Whether the codec is compiled into Transformer. Model admission, format
    /// parameters and device/image constraints are checked separately.
    pub const fn is_compiled(self) -> bool {
        match self {
            Self::Q8_0 => cfg!(feature = "ggml"),
            Self::Bf16 | Self::Fp8 | Self::TurboQuant { .. } => true,
        }
    }

    /// Read `CLUMSY_KV_CACHE_TYPE`, using the default only when it is absent.
    /// Invalid values and non-Unicode environment contents are errors.
    pub fn from_env() -> Result<Self> {
        match std::env::var("CLUMSY_KV_CACHE_TYPE") {
            Ok(value) => value
                .parse()
                .context("invalid CLUMSY_KV_CACHE_TYPE. expected bf16, fp8, q8_0 or turboquant:K:V (K/V can be 1..=8)"),
            Err(std::env::VarError::NotPresent) => Ok(Self::default()),
            Err(error) => Err(error)
                .context("invalid CLUMSY_KV_CACHE_TYPE. expected bf16, fp8, q8_0 or turboquant:K:V (K/V can be 1..=8)"),
        }
    }
    // Persistent bytes per token (all KV heads) and shared codec parameters.
    fn layout_bytes(self, heads: usize, dim: usize) -> Result<(u64, u64)> {
        match self {
            Self::Bf16 => Ok((bytes(&[2, heads, dim], DType::BF16)?, 0)),
            Self::Fp8 => Ok((bytes(&[2, heads, dim], DType::U8)?, 0)),
            Self::Q8_0 => Ok((bytes(&[2, heads, dim.div_ceil(32), 34], DType::U8)?, 0)),
            Self::TurboQuant { k, v } => {
                let codes = |bits: u8| {
                    dim.checked_mul(bits as usize)
                        .map(|n| n.div_ceil(8))
                        .context("encoded vector byte overflow")
                };
                let row = codes(k)?
                    .checked_add(codes(v)?)
                    .and_then(|n| n.checked_add(8))
                    .context("encoded vector byte overflow")?;
                let parameters = dim
                    .checked_mul(dim)
                    .and_then(|n| n.checked_mul(2))
                    .and_then(|n| n.checked_add((1usize << k) + (1usize << v)))
                    .context("TurboQuant parameter extent overflow")?;
                Ok((bytes(&[heads, row], DType::U8)?, bytes(&[parameters], DType::F32)?))
            }
        }
    }
}
struct PoolSpec {
    device: Device,
    layers: usize,
    heads: usize,
    dim: usize,
    format: KvFormat,
}
/// Portable numerical layout only: no model, device or allocation owners.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct StateSchema {
    histories: Box<[(KvFormat, usize, usize, Option<usize>)]>,
    recurrent: Box<[Box<[(Box<[usize]>, DType)]>]>,
}
impl StateSchema {
    fn from_spec(spec: &StateSpec) -> Self {
        Self {
            histories: spec
                .histories
                .iter()
                .map(|history| {
                    let pool = &spec.pools[history.id.pool];
                    (pool.format, pool.heads, pool.dim, history.retained)
                })
                .collect(),
            recurrent: spec
                .recurrent
                .iter()
                .map(|group| {
                    group
                        .iter()
                        .map(|component| (component.dims.clone().into(), component.dtype))
                        .collect()
                })
                .collect(),
        }
    }
}
#[derive(Default)]
pub struct StateSpec {
    pools: Vec<PoolSpec>,
    histories: Vec<HistorySpec>,
    recurrent: Vec<Vec<StateTensor>>,
}
impl StateSpec {
    /// Compatible layers share an allocation; aliases reuse the returned ID.
    /// `retained` bounds committed history, not the incoming chunk's visibility.
    pub fn history(&mut self, device: Device, heads: usize, dim: usize, retained: Option<usize>) -> HistoryId {
        self.history_with_format(device, heads, dim, retained, KvFormat::Bf16)
    }
    pub fn history_with_format(
        &mut self,
        device: Device,
        heads: usize,
        dim: usize,
        retained: Option<usize>,
        format: KvFormat,
    ) -> HistoryId {
        let pool = self
            .pools
            .iter()
            .position(|p| p.device.same_device(&device) && p.heads == heads && p.dim == dim && p.format == format)
            .unwrap_or_else(|| {
                self.pools.push(PoolSpec {
                    device,
                    layers: 0,
                    heads,
                    dim,
                    format,
                });
                self.pools.len() - 1
            });
        let id = HistoryId {
            pool,
            layer: self.pools[pool].layers,
            index: self.histories.len(),
        };
        self.pools[pool].layers += 1;
        self.histories.push(HistorySpec { id, retained });
        id
    }
    /// A model-defined tuple, not a hard-coded DeltaNet/Mamba tensor shape.
    pub fn recurrent(&mut self, components: Vec<StateTensor>) -> RecurrentId {
        let id = RecurrentId(self.recurrent.len());
        self.recurrent.push(components);
        id
    }
}
struct Component {
    spec: StateTensor,
    slab: TensorMut,
}
struct Recurrent {
    components: Vec<Component>,
    valid: Vec<bool>,
    current: Vec<usize>,
    pending: Vec<Option<bool>>,
}
pub(crate) enum HistoryPool {
    Bf16(Bf16PagedKv),
    Fp8(Fp8PagedKv),
    TurboQuant {
        cache: TurboQuantPagedKv,
        token_bytes: u64,
    },
    #[cfg(feature = "ggml")]
    Q8 {
        cache: Q8PagedKv,
        token_bytes: u64,
    },
}
impl HistoryPool {
    fn encoded_layout(&self) -> EncodedLayout {
        match self {
            Self::Bf16(cache) => cache.encoded_layout(),
            Self::Fp8(cache) => cache.encoded_layout(),
            Self::TurboQuant { cache, .. } => cache.encoded_layout(),
            #[cfg(feature = "ggml")]
            Self::Q8 { cache, .. } => cache.encoded_layout(),
        }
    }
    fn prepare_parameters(&self) -> Result<ParameterExport> {
        match self {
            Self::Bf16(cache) => cache.prepare_parameters(),
            Self::Fp8(cache) => cache.prepare_parameters(),
            Self::TurboQuant { cache, .. } => cache.prepare_parameters(),
            #[cfg(feature = "ggml")]
            Self::Q8 { cache, .. } => cache.prepare_parameters(),
        }
    }
    fn prepare_export(&self, layer: usize, blocks: &[u32], start: usize, end: usize) -> Result<EncodedExport> {
        match self {
            Self::Bf16(cache) => cache.prepare_export(layer, blocks, start, end),
            Self::Fp8(cache) => cache.prepare_export(layer, blocks, start, end),
            Self::TurboQuant { cache, .. } => cache.prepare_export(layer, blocks, start, end),
            #[cfg(feature = "ggml")]
            Self::Q8 { cache, .. } => cache.prepare_export(layer, blocks, start, end),
        }
    }
    fn prepare_import(
        &mut self,
        layer: usize,
        blocks: &[u32],
        history: &EncodedHistory,
        chunk_bytes: usize,
    ) -> Result<EncodedImport> {
        match self {
            Self::Bf16(cache) => cache.prepare_import(layer, blocks, history, chunk_bytes),
            Self::Fp8(cache) => cache.prepare_import(layer, blocks, history, chunk_bytes),
            Self::TurboQuant { cache, .. } => cache.prepare_import(layer, blocks, history, chunk_bytes),
            #[cfg(feature = "ggml")]
            Self::Q8 { cache, .. } => cache.prepare_import(layer, blocks, history, chunk_bytes),
        }
    }
    fn dense(&self) -> Result<&Bf16PagedKv> {
        match self {
            Self::Bf16(cache) => Ok(cache),
            _ => anyhow::bail!("encoded history has no dense readback; select BF16 KV"),
        }
    }
    pub(crate) fn dense_mut(&mut self) -> Result<&mut Bf16PagedKv> {
        match self {
            Self::Bf16(cache) => Ok(cache),
            _ => anyhow::bail!("encoded history has no dense restore; select BF16 KV"),
        }
    }
    pub(crate) fn device(&self) -> &Device {
        match self {
            Self::Bf16(cache) => cache.device(),
            Self::Fp8(cache) => cache.device(),
            Self::TurboQuant { cache, .. } => cache.device(),
            #[cfg(feature = "ggml")]
            Self::Q8 { cache, .. } => cache.device(),
        }
    }
    pub(crate) fn storages(&self) -> Vec<Tensor> {
        match self {
            Self::Bf16(cache) => vec![cache.storage()],
            Self::Fp8(cache) => vec![cache.storage()],
            Self::TurboQuant { cache, .. } => cache.storage().into(),
            #[cfg(feature = "ggml")]
            Self::Q8 { cache, .. } => vec![cache.storage()],
        }
    }
    pub(crate) async fn prepare_capacity(&self, sequences: &[KvSequence<'_>], max_len: u32) -> Result<PagedBatch> {
        match self {
            Self::Bf16(cache) => cache.prepare_capacity(sequences, max_len).await,
            Self::Fp8(cache) => cache.prepare_capacity(sequences, max_len).await,
            Self::TurboQuant { cache, .. } => cache.prepare_capacity(sequences, max_len).await,
            #[cfg(feature = "ggml")]
            Self::Q8 { cache, .. } => cache.prepare_capacity(sequences, max_len).await,
        }
    }
    pub(crate) async fn append_attention(
        &mut self,
        layer: usize,
        batch: &PagedBatch,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        scale: f32,
    ) -> Result<Tensor> {
        match self {
            Self::Bf16(cache) => cache.append_attention(layer, batch, query, key, value, scale).await,
            Self::Fp8(cache) => cache.append_attention(layer, batch, query, key, value, scale).await,
            Self::TurboQuant { cache, .. } => cache.append_attention(layer, batch, query, key, value, scale).await,
            #[cfg(feature = "ggml")]
            Self::Q8 { cache, .. } => cache.append_attention(layer, batch, query, key, value, scale).await,
        }
    }
    pub(crate) async fn append_kv(
        &mut self,
        layer: usize,
        batch: &PagedBatch,
        key: &Tensor,
        value: &Tensor,
    ) -> Result<()> {
        match self {
            Self::Bf16(cache) => cache.append_kv(layer, batch, key, value).await,
            Self::Fp8(cache) => cache.append_kv(layer, batch, key, value).await,
            Self::TurboQuant { cache, .. } => cache.append_kv(layer, batch, key, value).await,
            #[cfg(feature = "ggml")]
            Self::Q8 { cache, .. } => cache.append_kv(layer, batch, key, value).await,
        }
    }
    pub(crate) async fn attention(
        &self,
        layer: usize,
        batch: &PagedBatch,
        query: &Tensor,
        scale: f32,
        window: Option<u32>,
    ) -> Result<Tensor> {
        match self {
            Self::Bf16(cache) => cache.attention(layer, batch, query, scale, window).await,
            Self::Fp8(cache) => cache.attention(layer, batch, query, scale, window).await,
            Self::TurboQuant { cache, .. } => cache.attention(layer, batch, query, scale, window).await,
            #[cfg(feature = "ggml")]
            Self::Q8 { cache, .. } => cache.attention(layer, batch, query, scale, window).await,
        }
    }
    async fn copy_page(&mut self, source: u32, destination: u32) -> Result<()> {
        match self {
            Self::Bf16(cache) => cache.copy_page(source, destination).await,
            Self::Fp8(cache) => cache.copy_page(source, destination).await,
            Self::TurboQuant { cache, .. } => cache.copy_page(source, destination).await,
            #[cfg(feature = "ggml")]
            Self::Q8 { cache, .. } => cache.copy_page(source, destination).await,
        }
    }
    fn history_bytes(&self, start: usize, end: usize) -> Result<u64> {
        let token_bytes = match self {
            Self::Fp8(cache) => return cache.history_bytes(start, end),
            Self::Bf16(cache) => {
                let shape = cache.storage();
                bytes(&[2, shape.layout().dim(3), shape.layout().dim(4)], DType::BF16)
            }
            Self::TurboQuant { token_bytes, .. } => Ok(*token_bytes),
            #[cfg(feature = "ggml")]
            Self::Q8 { token_bytes, .. } => Ok(*token_bytes),
        }?;
        token_bytes
            .checked_mul((end - start) as u64)
            .context("history byte overflow")
    }
}
/// The history capacity a decode recording is prepared with for one pool whose
/// context ends at `required_end`. A recording serves every end up to its
/// capacity and is made again past it, which costs several forwards, so the
/// capacity reaches ahead: to the next power of two, and at least four times
/// the pool's first attention bound. Attention splits its keys by capacity, so
/// a replayed step can round differently from a forward prepared at the exact
/// end. A context still inside the first bound keeps
/// [`attention_capacity_limit`](clumsy_nn::attention_capacity_limit), where
/// attention takes a single key block as an eager forward does, and so does a
/// pool whose bound is the end itself.
pub fn attention_replay_capacity(device: &Device, layout: EncodedLayout, required_end: u32) -> Result<u32> {
    let first = clumsy_nn::attention_capacity_limit(device, layout, 1)?;
    let exact = clumsy_nn::attention_capacity_limit(device, layout, required_end)?;
    if first == 1 || exact <= first {
        return Ok(exact);
    }
    let ahead = required_end
        .checked_next_power_of_two()
        .unwrap_or(u32::MAX)
        .max(first.saturating_mul(4));
    clumsy_nn::attention_capacity_limit(device, layout, ahead)
}
pub struct LaneStorage {
    /// Advances whenever staged state is published, discarded or a lane is reset.
    epoch: u64,
    identity: std::rc::Rc<()>,
    transfers: std::rc::Rc<OnceCell<TransferQueue>>,
    transfer_capacity: u64,
    #[cfg(test)]
    pub(super) restore_pause: Option<std::rc::Rc<RestorePause>>,
    schema: StateSchema,
    pub(crate) pools: Vec<HistoryPool>,
    histories: Vec<HistorySpec>,
    recurrent: Vec<Recurrent>,
    lanes: usize,
    bytes: u64,
    block_count: u32,
    versioned_pages: bool,
    revisions: Vec<u64>,
}
fn bytes(dims: &[usize], dtype: DType) -> Result<u64> {
    dims.iter().try_fold(dtype.size_in_bytes() as u64, |size, &dim| {
        size.checked_mul(dim as u64).context("state byte extent overflow")
    })
}
/// Exact persistent state backing before allocation. The adjusted physical page
/// layout and declarations are retained together so allocation uses the same plan.
/// This excludes temporary initialization tensors and later execution workspace.
pub struct StatePlan {
    layout: CacheLayout,
    spec: StateSpec,
    requirements: clumsy_nn::memory::MemoryRequirements,
    versioned_pages: bool,
}
impl StateSpec {
    /// Resolve a shared physical pool from encoded page costs and fixed backing.
    /// Finite budgets include provisional pages; the automatic target retains
    /// enough pages for every logical lane plus simultaneous FP8 tail updates.
    pub fn plan(self, mut layout: CacheLayout) -> Result<StatePlan> {
        let spec = self;
        ensure!(
            layout.lane_count > 0 && layout.block_size > 0 && layout.blocks_per_lane > 0,
            "decoder state dimensions must be positive"
        );
        let lanes = layout.lane_count as usize;
        let versioned_pages = spec.pools.iter().any(|p| p.format == KvFormat::Fp8);
        let mut requirements = clumsy_nn::memory::MemoryRequirements::default();
        let mut page_costs = Vec::new();
        let mut page_bytes_total = 0u64;
        for pool in &spec.pools {
            ensure!(
                pool.heads > 0 && pool.dim > 0,
                "history head dimensions must be positive"
            );
            pool.format.validate()?;
            let (token_bytes, parameters) = pool.format.layout_bytes(pool.heads, pool.dim)?;
            let page_bytes = if pool.format == KvFormat::Fp8 {
                u64::try_from(Fp8PagedKv::page_bytes(layout.block_size, pool.heads, pool.dim)?)?
                    .checked_mul(2)
                    .context("FP8 page byte extent overflow")?
            } else {
                token_bytes
                    .checked_mul(u64::from(layout.block_size))
                    .context("page byte extent overflow")?
            };
            let page_bytes = page_bytes
                .checked_mul(pool.layers as u64)
                .context("cache byte extent overflow")?;
            page_bytes_total = page_bytes_total
                .checked_add(page_bytes)
                .context("cache page extent overflow")?;
            page_costs.push((&pool.device, page_bytes));
            requirements.add(&pool.device, parameters)?;
        }
        for group in &spec.recurrent {
            ensure!(!group.is_empty(), "recurrent state needs at least one component");
            for component in group {
                ensure!(
                    component.dims.iter().all(|&n| n > 0),
                    "recurrent state dimensions must be positive"
                );
                let n = bytes(&component.dims, component.dtype)?
                    .checked_mul(lanes as u64)
                    .and_then(|n| n.checked_mul(2))
                    .context("recurrent slab byte overflow")?;
                requirements.add(&component.device, n)?;
            }
        }
        let fixed = requirements.total_bytes();
        ensure!(
            fixed <= layout.max_bytes,
            "fixed decoder state requires {fixed} bytes, exceeding cache budget {}",
            layout.max_bytes
        );
        layout.block_count = if page_bytes_total == 0 {
            0
        } else if layout.max_bytes == u64::MAX {
            layout
                .lane_count
                .checked_mul(layout.blocks_per_lane)
                .and_then(|count| {
                    count.checked_add(if versioned_pages && layout.block_size > 1 {
                        layout.lane_count
                    } else {
                        0
                    })
                })
                .context("automatic KV page capacity overflow")?
        } else {
            let count = (layout.max_bytes - fixed) / page_bytes_total;
            ensure!(
                count > 0,
                "cache budget {} cannot hold fixed state ({fixed} bytes) and one history page ({page_bytes_total} bytes)",
                layout.max_bytes
            );
            u32::try_from(count).context("KV page capacity exceeds kernel index range")?
        };
        layout.token_capacity = layout
            .block_count
            .checked_mul(layout.block_size)
            .context("KV slot capacity overflow")?;
        for (device, page_bytes) in page_costs {
            requirements.add(
                device,
                page_bytes
                    .checked_mul(u64::from(layout.block_count))
                    .context("cache byte extent overflow")?,
            )?;
        }
        Ok(StatePlan {
            layout,
            spec,
            requirements,
            versioned_pages,
        })
    }
}
impl StatePlan {
    pub(crate) fn host_resources(
        &self,
        config: super::DecoderConfig,
    ) -> Result<(clumsy_nn::resource::Bundle, clumsy_nn::memory::MemoryRequirements)> {
        let recurrent = self
            .spec
            .recurrent
            .iter()
            .flatten()
            .map(|component| Ok((&component.device, bytes(&component.dims, component.dtype)?)))
            .collect::<Result<Vec<_>>>()?;
        host_resources(
            config,
            self.total_bytes(),
            self.spec
                .pools
                .iter()
                .map(|pool| &pool.device)
                .chain(recurrent.iter().map(|(device, _)| *device)),
            recurrent.iter().copied(),
        )
    }
    pub fn requirements(&self) -> &clumsy_nn::memory::MemoryRequirements {
        &self.requirements
    }
    pub fn total_bytes(&self) -> u64 {
        self.requirements.total_bytes()
    }
    /// Check current allocator-aware availability, then allocate the planned
    /// state. When replacing a cache, the old cache remains live and receives no
    /// speculative credit; an error leaves the caller's old state untouched.
    pub async fn allocate(self) -> Result<LaneStorage> {
        self.requirements.preflight()?;
        let Self {
            layout,
            spec,
            requirements,
            versioned_pages,
        } = self;
        let lanes = layout.lane_count as usize;
        let size = requirements.total_bytes();
        let schema = StateSchema::from_spec(&spec);
        let mut pools = Vec::new();
        for pool in spec.pools {
            pools.push(match pool.format {
                KvFormat::Bf16 => HistoryPool::Bf16(
                    Bf16PagedKv::new(
                        pool.layers,
                        layout.block_count,
                        layout.block_size,
                        pool.heads,
                        pool.dim,
                        &pool.device,
                    )
                    .await?,
                ),
                KvFormat::Fp8 => HistoryPool::Fp8(
                    Fp8PagedKv::new(
                        pool.layers,
                        layout.block_count,
                        layout.block_size,
                        pool.heads,
                        pool.dim,
                        &pool.device,
                    )
                    .await?,
                ),
                KvFormat::TurboQuant { k, v } => HistoryPool::TurboQuant {
                    cache: TurboQuantPagedKv::with_bits(
                        pool.layers,
                        layout.block_count,
                        layout.block_size,
                        pool.heads,
                        pool.dim,
                        [k, v],
                        &pool.device,
                    )
                    .await?,
                    token_bytes: pool.format.layout_bytes(pool.heads, pool.dim)?.0,
                },
                #[cfg(feature = "ggml")]
                KvFormat::Q8_0 => HistoryPool::Q8 {
                    cache: Q8PagedKv::new(
                        pool.layers,
                        layout.block_count,
                        layout.block_size,
                        pool.heads,
                        pool.dim,
                        &pool.device,
                    )
                    .await?,
                    token_bytes: pool.format.layout_bytes(pool.heads, pool.dim)?.0,
                },
                #[cfg(not(feature = "ggml"))]
                KvFormat::Q8_0 => anyhow::bail!("Q8_0 KV requires the ggml feature"),
            });
        }
        let mut recurrent = Vec::new();
        for group in spec.recurrent {
            let mut components = Vec::new();
            for spec in group {
                let count = usize::try_from(bytes(&spec.dims, spec.dtype)? / spec.dtype.size_in_bytes() as u64)?;
                let shape = [lanes.checked_mul(2).context("recurrent lane capacity overflow")?, count];
                let slab = match spec.dtype {
                    DType::BF16 => TensorMut::full(BF16::from_f32(0.), &shape, &spec.device).await?,
                    DType::F32 => TensorMut::full(0f32, &shape, &spec.device).await?,
                    dtype => {
                        TensorMut::copy(
                            &Tensor::from_slice_on(&[0f32], &[], &spec.device)
                                .await?
                                .to_dtype(dtype)
                                .await?
                                .broadcast_as(&shape)?,
                        )
                        .await?
                    }
                };
                components.push(Component { spec, slab });
            }
            recurrent.push(Recurrent {
                components,
                valid: vec![false; lanes],
                current: vec![0; lanes],
                pending: vec![None; lanes],
            });
        }
        Ok(LaneStorage {
            epoch: 0,
            identity: std::rc::Rc::new(()),
            transfers: std::rc::Rc::new(OnceCell::new()),
            transfer_capacity: size.checked_mul(2).context("transfer capacity overflow")?,
            #[cfg(test)]
            restore_pause: None,
            schema,
            pools,
            histories: spec.histories,
            recurrent,
            lanes,
            bytes: size,
            block_count: layout.block_count,
            versioned_pages,
            revisions: vec![0; lanes],
        })
    }
}
impl LaneStorage {
    pub(crate) fn transfer_retirement(&self) -> TransferRetirement {
        TransferRetirement(self.transfers.clone())
    }
    pub(crate) fn configure_transfers(&mut self, host_capacity: u64) -> Result<()> {
        ensure!(
            self.transfers.get().is_none(),
            "copy capacity must be configured before transfer admission"
        );
        self.transfer_capacity = self
            .bytes
            .max(host_capacity)
            .checked_mul(HOST_COPY_JOBS as u64)
            .context("transfer capacity overflow")?;
        Ok(())
    }
    pub(crate) fn host_resources(&self, config: super::DecoderConfig) -> Result<clumsy_nn::resource::Bundle> {
        let recurrent = self
            .recurrent
            .iter()
            .flat_map(|group| &group.components)
            .map(|component| {
                Ok((
                    &component.spec.device,
                    bytes(&component.spec.dims, component.spec.dtype)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let owners = self
            .pools
            .iter()
            .map(|pool| match pool {
                HistoryPool::Bf16(value) => value.encoded_device(),
                HistoryPool::Fp8(value) => value.encoded_device(),
                HistoryPool::TurboQuant { cache, .. } => cache.encoded_device(),
                #[cfg(feature = "ggml")]
                HistoryPool::Q8 { cache, .. } => cache.encoded_device(),
            })
            .chain(recurrent.iter().map(|(device, _)| *device));
        Ok(host_resources(config, self.bytes, owners, recurrent.iter().copied())?.0)
    }
    pub async fn new(layout: CacheLayout, spec: StateSpec) -> Result<Self> {
        spec.plan(layout)?.allocate().await
    }
    pub(crate) fn block_count(&self) -> u32 {
        if self.histories.is_empty() { 0 } else { self.block_count }
    }
    pub(crate) fn versioned_pages(&self) -> bool {
        self.versioned_pages
    }
    pub(crate) fn supports_drafted_prefix(&self) -> bool {
        self.schema
            .histories
            .iter()
            .all(|(format, ..)| format.supports_drafted_prefix())
    }
    pub(crate) async fn copy_page(&mut self, source: u32, destination: u32) -> Result<()> {
        for pool in &mut self.pools {
            pool.copy_page(source, destination).await?;
        }
        Ok(())
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.bytes
    }
    pub fn has_recurrent(&self) -> bool {
        !self.recurrent.is_empty()
    }
    pub fn supports_prefix(&self) -> bool {
        !self.histories.is_empty()
            && !self.has_recurrent()
            && self.histories.iter().all(|history| history.retained.is_none())
    }
    pub fn recurrent_groups(&self) -> usize {
        self.recurrent.len()
    }
    pub fn history_groups(&self) -> usize {
        self.histories.len()
    }
    pub fn initialized_groups(&self, lane: usize) -> usize {
        self.recurrent.iter().filter(|g| g.valid[lane]).count()
    }
    /// Results staged before the current epoch no longer describe this storage.
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }
    /// Counts the times `lane`'s committed state was replaced other than by a
    /// committed step: a reset or a restored checkpoint. State a model keeps
    /// beside this storage for the lane is stale once this moves.
    pub(crate) fn lane_revision(&self, lane: usize) -> u64 {
        self.revisions[lane]
    }
    pub fn reset(&mut self, lane: usize) {
        self.epoch += 1;
        self.revisions[lane] += 1;
        for group in &mut self.recurrent {
            group.valid[lane] = false;
            group.pending[lane] = None;
        }
    }
    pub fn rollback(&mut self) {
        self.epoch += 1;
        for group in &mut self.recurrent {
            group.pending.fill(None);
        }
    }
    pub fn commit(&mut self) {
        self.epoch += 1;
        for group in &mut self.recurrent {
            for lane in 0..self.lanes {
                if let Some(valid) = group.pending[lane].take() {
                    if valid {
                        group.current[lane] ^= 1;
                    }
                    group.valid[lane] = valid;
                }
            }
        }
    }
    pub fn history_start(&self, id: HistoryId, end: usize) -> usize {
        self.histories[id.index].retained.map_or(0, |n| end.saturating_sub(n))
    }
    /// The capacity a decode recording is prepared with: every pool's
    /// [`attention_replay_capacity`], within the admitted logical context.
    /// Recompute from the actual end even after reset: a shorter context takes
    /// a smaller capacity despite fitting the previous allocation.
    #[cfg(any(test, feature = "cuda", feature = "hip"))]
    pub(crate) fn replay_capacity(&self, required_end: u32, max_seq_len: u32) -> Result<u32> {
        ensure!(
            required_end > 0 && required_end <= max_seq_len,
            "decode exceeds admitted context limit"
        );
        self.pools.iter().try_fold(max_seq_len, |capacity, pool| {
            Ok(capacity.min(attention_replay_capacity(
                pool.device(),
                pool.encoded_layout(),
                required_end,
            )?))
        })
    }
    /// Prepare addressing once per physical pool, shared by its producer and
    /// consumer layers. History retention does not truncate the incoming chunk.
    pub(crate) async fn prepare_histories(
        &self,
        sequences: &[KvSequence<'_>],
        max_len: u32,
    ) -> Result<Vec<PagedBatch>> {
        let mut batches = Vec::with_capacity(self.pools.len());
        for pool in &self.pools {
            batches.push(pool.prepare_capacity(sequences, max_len).await?);
        }
        Ok(batches)
    }
    pub async fn history(&self, id: HistoryId, blocks: &[u32], start: usize, end: usize) -> Result<[Tensor; 2]> {
        self.pools[id.pool]
            .dense()?
            .read_history(
                id.layer,
                blocks,
                start,
                end.checked_sub(start).context("invalid history range")?,
            )
            .await
    }
    pub fn recurrent(&self, id: RecurrentId, lane: usize) -> Result<Option<Vec<Tensor>>> {
        let group = self.recurrent.get(id.0).context("unknown recurrent group")?;
        ensure!(lane < self.lanes, "invalid recurrent lane");
        if !group.valid[lane] {
            return Ok(None);
        }
        group
            .components
            .iter()
            .map(|component| {
                component
                    .slab
                    .narrow(0, lane * 2 + group.current[lane], 1)?
                    .reshape(&component.spec.dims)
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }
    /// One committed slab row per group, refreshed before every paired-slot
    /// launch. Groups can have different parity after a restore or lane reset.
    #[cfg(any(test, feature = "cuda", feature = "hip"))]
    pub(super) fn recurrent_indices(&self, lane: usize) -> Result<Vec<u32>> {
        ensure!(lane < self.lanes, "invalid recurrent lane");
        self.recurrent
            .iter()
            .map(|group| {
                ensure!(group.valid[lane], "missing committed decode state");
                Ok(u32::try_from(2 * lane + group.current[lane])?)
            })
            .collect()
    }

    /// For a paired-slot recording only. Its kernels must read the selected
    /// rows and write only their partners, never a host-captured lane offset.
    pub(crate) fn recurrent_slabs(&self, id: RecurrentId) -> impl Iterator<Item = &TensorMut> {
        self.recurrent[id.0].components.iter().map(|component| &component.slab)
    }

    /// A successful direct launch wrote the inactive rows of every group.
    /// Publication remains part of the ordinary decoder commit.
    #[cfg(any(test, feature = "cuda", feature = "hip"))]
    pub(super) fn stage_slots(&mut self, lane: usize) {
        for group in &mut self.recurrent {
            group.pending[lane] = Some(true);
        }
    }
    /// Stage into the other fixed slot. Only a successful whole-model step can
    /// publish it; failed/cancelled steps never overwrite committed recurrence.
    pub async fn stage_recurrent(&mut self, id: RecurrentId, lane: usize, values: &[Tensor]) -> Result<()> {
        let group = self.recurrent.get_mut(id.0).context("unknown recurrent group")?;
        ensure!(
            lane < self.lanes && values.len() == group.components.len(),
            "recurrent bundle mismatch"
        );
        for (component, value) in group.components.iter_mut().zip(values) {
            ensure!(
                value.dtype() == component.spec.dtype && value.layout().dims().eq(component.spec.dims.iter().copied()),
                "recurrent component representation mismatch"
            );
            component
                .slab
                .set_region(
                    &[lane * 2 + (group.current[lane] ^ 1), 0],
                    &value.reshape(&[1, value.numel()])?,
                )
                .await?;
        }
        group.pending[lane] = Some(true);
        Ok(())
    }
    pub fn active_bytes(&self, lane: usize, end: usize) -> Result<u64> {
        let mut size = self.recurrent_bytes(Some(lane))?;
        for history in &self.histories {
            let pool = &self.pools[history.id.pool];
            size = size
                .checked_add(pool.history_bytes(self.history_start(history.id, end), end)?)
                .context("lane byte overflow")?;
        }
        Ok(size)
    }
    fn recurrent_bytes(&self, lane: Option<usize>) -> Result<u64> {
        if let Some(lane) = lane {
            ensure!(lane < self.lanes, "invalid checkpoint lane");
        }
        let mut size = 0u64;
        for group in &self.recurrent {
            if lane.is_none_or(|lane| group.valid[lane]) {
                for component in &group.components {
                    size = size
                        .checked_add(bytes(&component.spec.dims, component.spec.dtype)?)
                        .context("lane byte overflow")?;
                }
            }
        }
        Ok(size)
    }
    /// Exact published host extent, including codec plans shared by histories.
    pub(crate) fn checkpoint_bytes(&self, lane: usize, end: usize) -> Result<u64> {
        let mut size = self.active_bytes(lane, end)?;
        for pool in &self.pools {
            size = size
                .checked_add(pool.encoded_layout().parameter_bytes()?)
                .context("checkpoint extent overflow")?;
        }
        Ok(size)
    }
    /// Admission bound for a complete future continuation, including recurrence
    /// that has not yet been initialized by the first prefill.
    pub(crate) fn checkpoint_capacity_bytes(&self, end: usize) -> Result<u64> {
        let mut size = self.recurrent_bytes(None)?;
        for history in &self.histories {
            let retained_bytes = self.history_capacity_bytes(history, end)?;
            size = size
                .checked_add(retained_bytes)
                .context("checkpoint capacity overflow")?;
        }
        for pool in &self.pools {
            size = size
                .checked_add(pool.encoded_layout().parameter_bytes()?)
                .context("checkpoint capacity overflow")?;
        }
        Ok(size)
    }
    fn history_capacity_bytes(&self, history: &HistorySpec, end: usize) -> Result<u64> {
        let layout = self.pools[history.id.pool].encoded_layout();
        if layout.codec == clumsy_nn::EncodedCodec::Fp8
            && let Some(window) = history.retained
        {
            let block = layout.block_size as usize;
            // A window can straddle one more page before the final endpoint.
            let pages = end.div_ceil(block).min(
                window
                    .checked_add(block - 1)
                    .context("checkpoint window overflow")?
                    .div_ceil(block),
            );
            layout.history_bytes(0, pages.checked_mul(block).context("checkpoint capacity overflow")?)
        } else {
            layout.history_bytes(self.history_start(history.id, end), end)
        }
    }
    /// Disk files are coalesced. Linear advancement can leave an obsolete tail
    /// beside sealed pages and one expired run at each sliding-window head.
    /// Reserve those bytes; inherited fork overhang is counted separately from
    /// the actual shared file coverage at admission and required publication.
    pub(crate) fn backing_capacity_bytes(&self, end: usize, disk: bool) -> Result<u64> {
        let logical = self.checkpoint_capacity_bytes(end)?;
        if !disk {
            return Ok(logical);
        }
        let mut bound = logical.checked_mul(2).context("disk continuation bound overflow")?;
        for history in &self.histories {
            if history.retained.is_some() {
                let layout = self.pools[history.id.pool].encoded_layout();
                let page = layout.history_bytes(0, layout.block_size as usize)?;
                let extent = (HOST_COPY_CHUNK as u64)
                    .max(page)
                    .min(self.history_capacity_bytes(history, end)?);
                bound = bound.checked_add(extent).context("disk window bound overflow")?;
            }
        }
        Ok(bound)
    }
    pub(super) fn validate_checkpoint(&self, checkpoint: StateCheckpoint, end: usize) -> Result<ValidatedCheckpoint> {
        let manifest = &checkpoint.manifest;
        ensure!(
            manifest.version == 1 && manifest.schema == self.schema && manifest.end == end,
            "checkpoint numerical schema or sequence length mismatch"
        );
        ensure!(
            checkpoint.histories.len() == self.histories.len()
                && checkpoint.recurrent.len() == self.recurrent.len()
                && manifest.histories.len() == self.histories.len()
                && manifest.recurrent.len() == self.recurrent.len(),
            "checkpoint state group count mismatch"
        );
        let mut used_parameters = std::collections::HashSet::new();
        for (index, encoded) in checkpoint.histories.iter().enumerate() {
            let id = self.histories[index].id;
            let saved = &manifest.histories[index];
            let layout = self.pools[id.pool].encoded_layout();
            let start = self.history_start(id, end);
            ensure!(
                saved.tokens == (start..end) && saved.layout == encoded.layout(),
                "checkpoint history position or layout mismatch"
            );
            encoded.validate(layout, start, end)?;
            ensure!(
                saved.parameters.is_some() == (layout.parameter_bytes()? != 0),
                "checkpoint representation parameters missing or unexpected"
            );
            if let Some(parameter) = saved.parameters {
                checkpoint
                    .parameters
                    .get(parameter)
                    .context("checkpoint parameter reference out of range")?
                    .validate(layout)?;
                used_parameters.insert(parameter);
            }
        }
        ensure!(
            used_parameters.len() == checkpoint.parameters.len(),
            "unreferenced checkpoint parameters"
        );
        for (index, values) in checkpoint.recurrent.iter().enumerate() {
            let saved = &manifest.recurrent[index];
            let components = &self.schema.recurrent[index];
            ensure!(
                saved.boundary == end && saved.initialized == values.is_some() && &saved.components == components,
                "checkpoint recurrent boundary or layout mismatch"
            );
            if let Some(values) = values {
                ensure!(
                    values.len() == components.len(),
                    "checkpoint recurrent component count mismatch"
                );
                for (value, (dims, dtype)) in values.iter().zip(components) {
                    ensure!(
                        value.dtype() == *dtype && value.dims() == dims.as_ref() && value.bytes().validate().is_ok(),
                        "checkpoint tensor representation mismatch"
                    );
                }
            }
        }
        ensure!(
            StoredBytes::retained_bytes(checkpoint.stored_bytes())? == checkpoint.bytes,
            "checkpoint payload accounting mismatch"
        );
        Ok(ValidatedCheckpoint(checkpoint))
    }
}
pub const HOST_COPY_COMPONENT: &str = "host_kv_budget";
/// Cleanup ownership survives a cancelled model setup. Await after dropping
/// that numerical owner; completion releases the last staging/stream owner.
#[derive(Clone)]
pub struct TransferRetirement(std::rc::Rc<OnceCell<TransferQueue>>);
impl TransferRetirement {
    pub async fn finish(self) {
        if let Some(queue) = self.0.get() {
            queue.idle().await;
        }
    }
}
const HOST_COPY_JOBS: usize = 2;
pub(super) const HOST_COPY_CHUNK: usize = 4 * 1024 * 1024;
const HOST_COPY_SLOTS: usize = 2;
fn host_resources<'a>(
    config: super::DecoderConfig,
    state_bytes: u64,
    owners: impl IntoIterator<Item = &'a Device>,
    recurrent: impl IntoIterator<Item = (&'a Device, u64)>,
) -> Result<(clumsy_nn::resource::Bundle, clumsy_nn::memory::MemoryRequirements)> {
    use clumsy_nn::resource::{
        Arena,
        Bundle,
    };
    let mut bundle = Bundle::default();
    let mut requirements = clumsy_nn::memory::MemoryRequirements::default();
    let capacity = config.host_capacity(state_bytes)?;
    if capacity == 0 && config.cache_mode != super::CacheMode::Disk {
        return Ok((bundle, requirements));
    }
    let mut devices: Vec<Device> = Vec::new();
    for device in owners {
        if !devices.iter().any(|owner| owner.as_ref().same_device(&device.as_ref())) {
            devices.push(device.clone());
        }
    }
    if devices.is_empty() {
        devices.push(Device::Cpu);
    }
    let mut ids = vec![bundle.reserve("kv/retained_host", Arena::Host { pinned: false }, capacity)];
    for (index, device) in devices.iter().enumerate() {
        ids.push(bundle.reserve(
            format!("kv/staging/{index}"),
            Arena::Host {
                pinned: !matches!(device, Device::Cpu),
            },
            (HOST_COPY_CHUNK * HOST_COPY_SLOTS) as u64,
        ));
    }
    for (device, bytes) in recurrent {
        requirements.add(
            device,
            bytes
                .checked_mul(HOST_COPY_JOBS as u64)
                .context("recurrent copy capacity overflow")?,
        )?;
    }
    for (index, entry) in requirements.entries().iter().enumerate() {
        ids.push(bundle.reserve(
            format!("kv/recurrent_copy/{index}"),
            Arena::on(&entry.device)?,
            entry.bytes,
        ));
    }
    bundle.component(HOST_COPY_COMPONENT, ids)?;
    Ok((bundle, requirements))
}
/// One complete supported logical boundary. History IDs are registration ordinals;
/// source pool packing and physical page IDs are deliberately absent.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct StateManifest {
    version: u32,
    schema: StateSchema,
    end: usize,
    histories: Box<[HistoryManifest]>,
    recurrent: Box<[RecurrentManifest]>,
}
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct HistoryManifest {
    pub layout: EncodedLayout,
    pub tokens: std::ops::Range<usize>,
    pub parameters: Option<usize>,
}
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RecurrentManifest {
    pub boundary: usize,
    pub initialized: bool,
    pub components: Box<[(Box<[usize]>, DType)]>,
}
impl StateManifest {
    pub fn end(&self) -> usize {
        self.end
    }
}
#[derive(Clone)]
pub(crate) struct StateData {
    pub(in crate::decoder) identity: std::rc::Rc<()>,
    pub(in crate::decoder) manifest: StateManifest,
    pub(in crate::decoder) histories: Box<[EncodedHistory]>,
    pub(in crate::decoder) parameters: Box<[EncodedParameters]>,
    pub(in crate::decoder) recurrent: Box<[Option<Box<[StoredTensor]>>]>,
    pub bytes: u64,
    pub(in crate::decoder) history_objects: Box<[Box<[super::backing::CopyLease]>]>,
    pub(in crate::decoder) objects: Box<[super::backing::CopyLease]>,
}
#[derive(Clone)]
pub(crate) struct StateCheckpoint {
    pub(in crate::decoder) data: StateData,
    pub(super) host: super::BackingStore,
}
impl core::ops::Deref for StateCheckpoint {
    type Target = StateData;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}
/// Only schema-checked state can enter parameter validation and restore planning.
pub(super) struct ValidatedCheckpoint(StateCheckpoint);
impl ValidatedCheckpoint {
    pub(super) fn transfer_bytes(&self) -> Result<u64> {
        self.0.transfer_bytes()
    }
    pub(super) fn into_checkpoint(self) -> StateCheckpoint {
        self.0
    }
}
#[cfg(test)]
impl core::ops::DerefMut for StateCheckpoint {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}
impl StateCheckpoint {
    /// Disk leases charge complete files to the backing store. Movement only
    /// retains their selected byte views in memory; inherited file overhang must
    /// not consume the transfer budget for a fitting restore.
    pub(in crate::decoder) fn transfer_bytes(&self) -> Result<u64> {
        if self.host.is_disk() {
            self.stored_bytes().try_fold(0u64, |bytes, value| {
                bytes
                    .checked_add(value.len() as u64)
                    .context("checkpoint transfer extent overflow")
            })
        } else {
            Ok(self.bytes)
        }
    }
}
impl StateData {
    pub(super) fn new(
        manifest: StateManifest,
        histories: Vec<EncodedHistory>,
        parameters: Vec<EncodedParameters>,
        recurrent: Box<[Option<Box<[StoredTensor]>>]>,
        history_objects: Vec<Box<[super::backing::CopyLease]>>,
        objects: Vec<super::backing::CopyLease>,
    ) -> Result<Self> {
        let mut data = Self {
            identity: std::rc::Rc::new(()),
            manifest,
            histories: histories.into(),
            parameters: parameters.into(),
            recurrent,
            bytes: 0,
            history_objects: history_objects.into(),
            objects: objects.into(),
        };
        data.bytes = StoredBytes::retained_bytes(data.stored_bytes())?;
        Ok(data)
    }
    pub(in crate::decoder) fn stored_bytes(&self) -> impl Iterator<Item = &StoredBytes> {
        self.histories
            .iter()
            .flat_map(|history| history.ranges())
            .map(|range| range.bytes())
            .chain(
                self.parameters
                    .iter()
                    .flat_map(|parameters| parameters.ranges())
                    .map(|range| range.bytes()),
            )
            .chain(self.recurrent.iter().flatten().flatten().map(StoredTensor::bytes))
    }

    pub(in crate::decoder) fn leases(&self) -> impl Iterator<Item = &super::backing::CopyLease> {
        self.history_objects.iter().flatten().chain(&self.objects)
    }
    pub fn manifest(&self) -> &StateManifest {
        &self.manifest
    }
    pub fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.stored_bytes().filter_map(StoredBytes::tensor)
    }
    pub fn initialized_groups(&self) -> usize {
        self.recurrent.iter().filter(|state| state.is_some()).count()
    }
}
pub(super) struct RestoreGuard<'a> {
    storage: &'a mut LaneStorage,
    lane: usize,
    complete: bool,
}
impl RestoreGuard<'_> {
    pub(super) fn finish(mut self) {
        self.storage.revisions[self.lane] += 1;
        self.complete = true;
    }
}
impl Drop for RestoreGuard<'_> {
    fn drop(&mut self) {
        if !self.complete {
            self.storage.rollback();
        }
    }
}

/// Model-specific replay/observation data may wrap storage, but allocation and
/// state movement have this one owner for every model.
pub trait CacheState {
    fn storage(&self) -> &LaneStorage;
    fn storage_mut(&mut self) -> &mut LaneStorage;
    fn reset_execution(&mut self) {}
    fn replay_stats(&self) -> super::ReplayStats {
        super::ReplayStats::default()
    }
}
impl CacheState for LaneStorage {
    fn storage(&self) -> &LaneStorage {
        self
    }
    fn storage_mut(&mut self) -> &mut LaneStorage {
        self
    }
}

#[cfg(test)]
#[path = "state_fp8_tests.rs"]
mod fp8_tests;

#[cfg(test)]
mod test_support;

#[cfg(test)]
mod tests {
    #[clumsy_compute_macros::test]
    async fn replay_capacity_intersects_pools_and_admitted_context() -> super::Result<()> {
        use super::*;
        let layout = crate::decoder::DecoderConfig {
            lane_count: 1,
            max_seq_len: 600,
            block_size: 7,
            ..Default::default()
        }
        .cache_layout()?;
        let mut spec = StateSpec::default();
        spec.history(Device::Cpu, 1, 48, None);
        spec.history(Device::Cpu, 1, 128, None);
        // Wide keys have the smallest first bound, so past it this pool reaches
        // least far ahead and decides the capacity of all three.
        spec.history(Device::Cpu, 1, 512, None);
        let storage = LaneStorage::new(layout, spec).await?;
        // The widest first bound, then the next power of two, then the context.
        for (end, expected) in [(63, 64), (65, 128), (256, 256), (257, 512), (513, 600), (63, 64)] {
            assert_eq!(storage.replay_capacity(end, 600)?, expected);
        }
        assert_eq!(storage.replay_capacity(65, 80)?, 80);
        assert!(storage.replay_capacity(0, 600).is_err());
        assert!(storage.replay_capacity(601, 600).is_err());
        let empty = LaneStorage::new(layout, StateSpec::default()).await?;
        assert_eq!(empty.replay_capacity(1, 200)?, 200);
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn explicit_budget_sizes_encoded_pages_independently_of_logical_lanes() -> super::Result<()> {
        use super::*;
        fn spec(recurrent: bool) -> StateSpec {
            let mut spec = StateSpec::default();
            spec.history_with_format(Device::Cpu, 1, 8, None, KvFormat::Fp8);
            spec.history(Device::Cpu, 1, 8, Some(1));
            if recurrent {
                spec.recurrent(vec![
                    StateTensor {
                        dims: vec![2, 3],
                        dtype: DType::F32,
                        device: Device::Cpu,
                    },
                    StateTensor {
                        dims: vec![1, 2, 2],
                        dtype: DType::BF16,
                        device: Device::Cpu,
                    },
                ]);
            }
            spec
        }
        for (lanes, recurrent, budget, pages, bytes) in [
            (1, false, 1344, 6, 1344),
            (8, false, 1344, 6, 1344),
            (8, false, 1343, 5, 1120),
            (2, true, 1472, 6, 1472),
            (4, true, 1472, 5, 1376),
        ] {
            let layout = crate::decoder::DecoderConfig {
                lane_count: lanes,
                max_seq_len: 32,
                block_size: 4,
                max_cache_bytes: budget,
                ..Default::default()
            }
            .cache_layout()?;
            let plan = spec(recurrent).plan(layout)?;
            assert_eq!(plan.total_bytes(), bytes);
            let storage = plan.allocate().await?;
            assert_eq!((storage.block_count(), storage.allocated_bytes()), (pages, bytes));
        }
        let empty = StateSpec::default()
            .plan(
                crate::decoder::DecoderConfig {
                    max_cache_bytes: 0,
                    ..Default::default()
                }
                .cache_layout()?,
            )?
            .allocate()
            .await?;
        assert_eq!((empty.block_count(), empty.allocated_bytes()), (0, 0));
        Ok(())
    }
    #[cfg(not(feature = "ggml"))]
    #[test]
    fn unsupported_q8_plan_fails_before_allocation() -> super::Result<()> {
        let mut spec = super::StateSpec::default();
        spec.history_with_format(super::Device::Cpu, 1, 8, None, super::KvFormat::Q8_0);
        let error = spec
            .plan(crate::decoder::DecoderConfig::default().cache_layout()?)
            .err()
            .unwrap();
        assert!(error.to_string().contains("ggml"));
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn host_window_capacity_covers_the_fp8_alignment_peak() -> super::Result<()> {
        use super::*;
        let mut spec = StateSpec::default();
        spec.history_with_format(Device::Cpu, 1, 8, Some(4), KvFormat::Fp8);
        let storage = LaneStorage::new(
            crate::decoder::DecoderConfig {
                lane_count: 1,
                max_seq_len: 8,
                block_size: 4,
                ..Default::default()
            }
            .cache_layout()?,
            spec,
        )
        .await?;
        let page = storage.checkpoint_bytes(0, 4)?;
        assert!(page > 0);
        assert_eq!(storage.checkpoint_bytes(0, 8)?, page);
        assert_eq!(storage.checkpoint_bytes(0, 7)?, 2 * page);
        assert_eq!(storage.checkpoint_capacity_bytes(4)?, page);
        assert_eq!(storage.checkpoint_capacity_bytes(8)?, 2 * page);
        for end in 0..=8 {
            assert!(storage.checkpoint_capacity_bytes(8)? >= storage.checkpoint_bytes(0, end)?);
        }
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn physical_plan_matches_mixed_histories_and_recurrent_backing() -> super::Result<()> {
        use super::*;
        let layout = crate::decoder::DecoderConfig {
            lane_count: 2,
            max_seq_len: 8,
            block_size: 4,
            ..Default::default()
        }
        .cache_layout()?;
        let mut spec = StateSpec::default();
        spec.history_with_format(Device::Cpu, 1, 8, None, KvFormat::Fp8);
        spec.history(Device::Cpu, 1, 8, Some(1));
        spec.recurrent(vec![
            StateTensor {
                dims: vec![2, 3],
                dtype: DType::F32,
                device: Device::Cpu,
            },
            StateTensor {
                dims: vec![1, 2, 2],
                dtype: DType::BF16,
                device: Device::Cpu,
            },
        ]);
        let plan = spec.plan(layout)?;
        assert_eq!(plan.total_bytes(), 1344 + 128);
        assert_eq!(plan.requirements().entries().len(), 1);
        let storage = plan.allocate().await?;
        let history_bytes = storage
            .pools
            .iter()
            .flat_map(HistoryPool::storages)
            .map(|tensor| tensor.storage().num_bytes() as u64)
            .sum::<u64>();
        let recurrent_bytes = storage
            .recurrent
            .iter()
            .flat_map(|group| &group.components)
            .map(|component| component.slab.storage().num_bytes() as u64)
            .sum::<u64>();
        assert_eq!(history_bytes, 1344);
        assert_eq!(recurrent_bytes, 128);
        assert_eq!(storage.allocated_bytes(), history_bytes + recurrent_bytes);
        assert_eq!(storage.block_count(), 6);
        Ok(())
    }
    use super::*;

    #[clumsy_compute_macros::test]
    async fn paired_replay_publishes_only_on_commit() -> Result<()> {
        let layout = super::super::DecoderConfig {
            lane_count: 2,
            ..Default::default()
        }
        .cache_layout()?;
        let mut spec = StateSpec::default();
        let mut declare = || {
            spec.recurrent(vec![StateTensor {
                dims: vec![1],
                dtype: DType::F32,
                device: Device::Cpu,
            }])
        };
        let (a, b) = (declare(), declare());
        let mut storage = LaneStorage::new(layout, spec).await?;
        let row = [Tensor::from_slice(&[4f32], &[1])?];
        for id in [a, b] {
            storage.stage_recurrent(id, 1, &row).await?;
        }
        storage.commit();
        storage.stage_recurrent(a, 1, &row).await?;
        storage.commit();
        assert_eq!(storage.recurrent_indices(1)?, [2, 3]);
        let new = Tensor::from_slice(&[9f32], &[1, 1])?;
        for (id, slot) in [(a, 3), (b, 2)] {
            let mut slab = storage.recurrent_slabs(id).next().unwrap().clone();
            slab.set_region(&[slot, 0], &new).await?;
        }
        storage.stage_slots(1);
        storage.rollback();
        assert_eq!(storage.recurrent_indices(1)?, [2, 3]);
        storage.stage_slots(1);
        storage.commit();
        assert_eq!(storage.recurrent_indices(1)?, [3, 2]);
        for id in [a, b] {
            assert_eq!(storage.recurrent(id, 1)?.unwrap()[0].as_slice::<f32>()?[0], 9.);
        }
        storage.reset(1);
        assert!(storage.recurrent_indices(1).is_err());
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn snapshot_backings_match_active_bytes() -> Result<()> {
        let device = Device::from_env()?;
        let layout = super::super::DecoderConfig {
            lane_count: 2,
            max_seq_len: 4,
            block_size: 2,
            ..Default::default()
        }
        .cache_layout()?;
        let mut spec = StateSpec::default();
        let history = spec.history(device.clone(), 1, 16, None);
        let recurrent = spec.recurrent(vec![
            StateTensor {
                dims: vec![2, 3],
                dtype: DType::BF16,
                device: device.clone(),
            },
            StateTensor {
                dims: vec![2, 2],
                dtype: DType::F32,
                device: device.clone(),
            },
        ]);
        let mut storage = LaneStorage::new(layout, spec).await?;
        let key = Tensor::from_slice_on(&[BF16::from_f32(1.); 16], &[1, 1, 16], &device).await?;
        let value = Tensor::from_slice_on(&[BF16::from_f32(2.); 16], &[1, 1, 16], &device).await?;
        let components = [
            Tensor::from_slice_on(&[BF16::from_f32(3.); 6], &[2, 3], &device).await?,
            Tensor::from_slice_on(&[4f32; 4], &[2, 2], &device).await?,
        ];
        storage.write_history(history, &[1], 0, [&key, &value]).await?;
        storage.stage_recurrent(recurrent, 1, &components).await?;
        storage.commit();
        let checkpoint = storage.download(1, &[1], 1).await?;
        let histories: Vec<_> = checkpoint.histories[0]
            .ranges()
            .iter()
            .filter_map(|range| range.bytes().tensor())
            .collect();
        let states = checkpoint.recurrent[0]
            .as_ref()
            .unwrap()
            .iter()
            .map(|value| {
                value
                    .bytes()
                    .as_tensor()?
                    .reinterpret_with_shape(value.dtype(), value.dims())
            })
            .collect::<Result<Vec<_>>>()?;
        let mut retained = 0;
        for tensor in histories.iter().copied().chain(&states) {
            assert!(tensor.device().same_device(&Device::Cpu.as_ref()));
            assert_eq!(
                tensor.storage().num_bytes(),
                tensor.numel() * tensor.dtype().size_in_bytes()
            );
            retained += tensor.storage().num_bytes() as u64;
        }
        assert_eq!(retained, 92);
        assert_eq!(retained, checkpoint.bytes);
        assert_eq!(retained, storage.active_bytes(1, 1)?);
        // Reuse both recurrent slots and the history page without changing the checkpoint.
        storage.write_history(history, &[1], 0, [&value, &key]).await?;
        let replacement = [
            Tensor::from_slice_on(&[BF16::from_f32(0.); 6], &[2, 3], &device).await?,
            Tensor::from_slice_on(&[0f32; 4], &[2, 2], &device).await?,
        ];
        for _ in 0..2 {
            storage.stage_recurrent(recurrent, 1, &replacement).await?;
            storage.commit();
        }
        assert_eq!(
            histories[0]
                .reinterpret_with_shape(DType::BF16, &[16])?
                .as_slice::<BF16>()?,
            &[BF16::from_f32(1.); 16]
        );
        assert_eq!(
            histories[1]
                .reinterpret_with_shape(DType::BF16, &[16])?
                .as_slice::<BF16>()?,
            &[BF16::from_f32(2.); 16]
        );
        assert_eq!(states[0].as_slice::<BF16>()?, &[BF16::from_f32(3.); 6]);
        assert_eq!(states[1].as_slice::<f32>()?, &[4f32; 4]);
        for mutation in 0..7 {
            let mut bad = checkpoint.clone();
            match mutation {
                0 => bad.bytes += 1,
                1 => bad.histories = Box::new([]),
                2 => bad.manifest.histories[0].tokens.start = 1,
                3 => bad.manifest.recurrent[0].boundary = 0,
                4 => {
                    bad.recurrent[0] = Some(Box::new([]));
                }
                5 => bad.manifest.schema.histories[0].0 = KvFormat::Q8_0,
                6 => bad.recurrent[0].as_mut().unwrap()[1] = StoredTensor::host(Tensor::from_vec(vec![0f32], &[1])?)?,
                _ => unreachable!(),
            }
            assert!(storage.restore(0, &[0], &bad).await.is_err(), "mutation {mutation}");
            assert!(storage.recurrent(recurrent, 0)?.is_none());
            let [key, value] = storage.history(history, &[0], 0, 1).await?;
            for value in [key, value] {
                assert!(
                    value
                        .to_device(&Device::Cpu)
                        .await?
                        .as_slice::<BF16>()?
                        .iter()
                        .all(|v| v.to_f32() == 0.)
                );
            }
        }
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn complete_manifest_includes_every_codec_window_recurrence_and_shared_plan() -> Result<()> {
        let device = Device::from_env()?;
        let mut spec = StateSpec::default();
        spec.history(device.clone(), 1, 13, None);
        spec.history_with_format(device.clone(), 1, 13, Some(1), KvFormat::Fp8);
        #[cfg(feature = "ggml")]
        spec.history_with_format(device.clone(), 1, 13, Some(3), KvFormat::Q8_0);
        spec.history_with_format(device.clone(), 1, 13, None, KvFormat::TurboQuant { k: 6, v: 4 });
        spec.history_with_format(device.clone(), 1, 13, Some(2), KvFormat::TurboQuant { k: 6, v: 4 });
        let component = StateTensor {
            dims: vec![2],
            dtype: DType::F32,
            device: device.clone(),
        };
        let recurrent = spec.recurrent(vec![component.clone()]);
        spec.recurrent(vec![component.clone()]); // Deliberately uninitialized between live groups.
        let last = spec.recurrent(vec![component]);
        let mut storage = LaneStorage::new(
            super::super::DecoderConfig {
                lane_count: 2,
                max_seq_len: 8,
                block_size: 2,
                ..Default::default()
            }
            .cache_layout()?,
            spec,
        )
        .await?;
        let values = Tensor::from_slice_on(
            &(0..39)
                .map(|i| BF16::from_f32((i as f32 - 17.) / 16.))
                .collect::<Vec<_>>(),
            &[3, 1, 13],
            &device,
        )
        .await?;
        let batches = storage
            .prepare_histories(
                &[KvSequence {
                    position: 0,
                    count: 3,
                    blocks: &[0, 1],
                }],
                3,
            )
            .await?;
        for id in storage.histories.iter().map(|history| history.id).collect::<Vec<_>>() {
            storage.pools[id.pool]
                .append_kv(id.layer, &batches[id.pool], &values, &values)
                .await?;
        }
        storage
            .stage_recurrent(
                recurrent,
                0,
                &[Tensor::from_slice_on(&[3f32, 4.], &[2], &device).await?],
            )
            .await?;
        storage
            .stage_recurrent(last, 0, &[Tensor::from_slice_on(&[5f32, 6.], &[2], &device).await?])
            .await?;
        storage.commit();
        let checkpoint = storage.download(0, &[0, 1], 3).await?;
        assert_eq!(
            checkpoint.parameters.len(),
            1,
            "TQ plans shared across matching histories"
        );
        assert!(
            checkpoint
                .manifest
                .histories
                .iter()
                .all(|history| history.tokens.end == 3)
        );
        assert_eq!(checkpoint.manifest.histories[1].tokens, 2..3);
        assert_eq!(checkpoint.manifest.recurrent[0].boundary, 3);
        assert_eq!(
            checkpoint.bytes,
            storage.active_bytes(0, 3)? + (2 * 13 * 13 + 64 + 16) * 4
        );
        let mut incomplete = checkpoint.clone();
        incomplete.manifest.histories.last_mut().unwrap().tokens.end = 2;
        assert!(storage.restore(1, &[2, 3], &incomplete).await.is_err());
        assert_eq!(storage.initialized_groups(1), 0);
        storage.restore(1, &[2, 3], &checkpoint).await?;
        storage.commit();
        let roundtrip = storage.download(1, &[2, 3], 3).await?;
        assert_eq!(roundtrip.bytes, checkpoint.bytes);
        for (a, b) in checkpoint.tensors().zip(roundtrip.tensors()) {
            assert_eq!(
                a.reinterpret_with_shape(DType::U8, &[a.numel() * a.dtype().size_in_bytes()])?
                    .as_slice::<u8>()?,
                b.reinterpret_with_shape(DType::U8, &[b.numel() * b.dtype().size_in_bytes()])?
                    .as_slice::<u8>()?
            );
        }
        let directory = super::super::disk::tests::Fixture::new("all-codecs");
        let config = directory.config(1024 * 1024);
        let store = super::super::BackingStore::disk(config.clone()).await?;
        let queue = storage.transfer_queue()?;
        let permit = queue.reserve(checkpoint.bytes)?;
        let versions = [std::rc::Rc::new(()), std::rc::Rc::new(())];
        let identity = std::rc::Rc::new(());
        assert_eq!(
            storage.missing_host_bytes(0, 3, &store, &versions, &identity)?,
            checkpoint.bytes
        );
        let plan = storage
            .prepare_checkpoint(0, &[0, 1], 3, &store, &versions, &identity)
            .await?;
        assert_eq!(storage.missing_host_bytes(0, 3, &store, &versions, &identity)?, 0);
        assert!(
            storage
                .missing_host_bytes(0, 3, &store, &versions[..1], &identity)
                .is_err()
        );
        assert!(!storage.history_copies(3, &store, &versions[..1]).is_empty());
        let disk = permit
            .spawn(async move { plan.execute(&queue).await })
            .await?
            .into_result()?;
        assert!(disk.tensors().next().is_none());
        assert!(disk.recurrent[1].is_none());
        let file = |group: usize| {
            disk.recurrent[group].as_ref().unwrap()[0]
                .bytes()
                .file_backing()
                .unwrap()
                .identity()
        };
        assert_eq!(file(0), file(2));
        let tokens = (0..3).map(clumsy_nn::U24::new).collect::<Vec<_>>();
        store.disk_backend().unwrap().remember(&tokens, &disk).await?;
        drop(disk);
        drop(store);
        let store = super::super::BackingStore::disk(config).await?;
        let disk = store
            .lookup_disk(&tokens)
            .context("mixed-codec restart boundary missing")?;
        assert_eq!(disk.parameters.len(), 1);
        storage.restore(1, &[2, 3], &disk).await?;
        storage.commit();
        let restored = storage.download(1, &[2, 3], 3).await?;
        assert_eq!(restored.bytes, checkpoint.bytes);
        assert_eq!(restored.tensors().count(), checkpoint.tensors().count());
        for (a, b) in checkpoint.tensors().zip(restored.tensors()) {
            assert_eq!(a.as_slice::<u8>()?, b.as_slice::<u8>()?);
        }
        Ok(())
    }
}
