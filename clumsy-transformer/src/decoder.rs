//! Fixed-capacity inference lanes over shared history pages and recurrent slabs.
//!
//! A step reserves private history tails and stages recurrent state, executes the
//! whole model, then publishes both. Failure/cancellation leaves committed state
//! intact. Exact full-block prefix reuse is enabled only for history-only models
//! without retention windows; a recurrent prefix requires its exact checkpoint.
//! Host checkpoints contain active state, not unused capacity. Offload releases page
//! leases and retains the valid lower copy across restore while its budget permits.
use crate::{
    PreparedLaneInput,
    PreparedPrompt,
};
use anyhow::{
    Context,
    ensure,
};
pub use clumsy_nn::U24;
use clumsy_nn::{
    Device,
    Result,
    Tensor,
};
use std::collections::{
    BTreeMap,
    BTreeSet,
    HashMap,
};
use std::{
    cell::RefCell,
    rc::Rc,
};

mod backing;
pub(crate) mod drafting;
mod proposals;
pub use proposals::{
    DeviceProposals,
    Proposals,
};
mod disk;
pub use disk::DiskCacheConfig;
mod capacity;
pub use backing::{
    BackingStore,
    BackingUsage,
};
mod generation;
pub use capacity::{
    CacheMode,
    CapacityError,
    HostBackupPolicy,
};
mod checkpoints;
#[cfg(test)]
mod pool_tests;
mod preparation;
pub(crate) mod replay;
mod rows;
mod sampling;
mod session;
mod state;
pub(crate) mod tuning;
pub mod workload;
pub use checkpoints::{
    DownloadedSnapshot,
    RestoredSnapshot,
    SnapshotDownload,
    SnapshotRestore,
};
pub(crate) use generation::CheckpointCore;
pub use generation::{
    Admission,
    ContinuousBatcher,
    FinishReason,
    GeneratedToken,
    GenerationCheckpoint,
    GenerationContextId,
    GenerationLimits,
    GenerationStep,
    GenerationUsage,
    RequestId,
    ResumeContext,
    Submission,
};
pub use preparation::{
    PreparationCase,
    PreparationCaseReport,
    PreparationPhase,
    PreparationReport,
    PreparationStep,
};
pub(crate) use rows::{
    HostInput,
    PackedRows,
    select_rows,
};
pub use sampling::{
    InvalidSampling,
    Sampling,
};
pub use session::ModelSession;
pub(crate) use state::HistoryPool;
pub use state::{
    CacheState,
    HOST_COPY_COMPONENT,
    HistoryId,
    HistoryManifest,
    KvFormat,
    LaneStorage,
    RecurrentId,
    RecurrentManifest,
    StateManifest,
    StatePlan,
    StateSpec,
    StateTensor,
    TransferRetirement,
    attention_replay_capacity,
};
pub use tuning::{
    ModelTuning,
    TokenWorkload,
};
pub use workload::TokenLane;
use workload::{
    Traffic,
    WorkloadObserver,
    WorkloadRoute,
};

/// Process-local identity of immutable weights and their interpretation. Clone
/// only when loading that same generation. Independent loads are incompatible
/// even when paths and tensor shapes happen to agree.
#[derive(Clone, Debug)]
pub struct CacheNamespace(std::rc::Rc<()>);
impl Default for CacheNamespace {
    fn default() -> Self {
        Self::new()
    }
}
impl CacheNamespace {
    pub fn new() -> Self {
        Self(std::rc::Rc::new(()))
    }
}
impl PartialEq for CacheNamespace {
    fn eq(&self, other: &Self) -> bool {
        std::rc::Rc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for CacheNamespace {}

/// Requested host capacity. An explicit byte count, including zero, is fixed
/// across cache replacements. Automatic sizing follows the physical allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(untagged)]
pub enum CacheBudget {
    #[default]
    Automatic,
    Bytes(u64),
}

impl CacheMode {
    fn backed(self, budget: CacheBudget) -> bool {
        self != Self::Resident && budget != CacheBudget::Bytes(0)
    }

    /// Can a greedy stream verify drafts with this cache? `backing` is the
    /// active store's budget (file bytes for Disk, not the host staging limit).
    /// Verification must be able to discard later rows in every KV pool.
    pub fn allows_drafting(self, backing: CacheBudget, independent_rows: bool) -> bool {
        !self.backed(backing) && independent_rows
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderConfig {
    pub lane_count: u32,
    pub max_seq_len: u32,
    pub block_size: u32,
    /// Finite values size the shared physical pool, including codec/recurrent
    /// backing. `u64::MAX` selects automatic lanes × context sizing. Neither
    /// includes weights or model workspace.
    pub max_cache_bytes: u64,
    pub cache_mode: CacheMode,
    /// Unique retained host allocations and pending destination reservations.
    /// Resident caches report zero. Automatic Host capacity is max(64 MiB,
    /// twice physical state); automatic Disk capacity is zero. Disk payload
    /// has its own explicitly attached store and budget.
    pub max_host_bytes: CacheBudget,
    pub host_backup_policy: HostBackupPolicy,
}
impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            lane_count: 1,
            max_seq_len: 2048,
            block_size: 16,
            max_cache_bytes: u64::MAX,
            cache_mode: CacheMode::Resident,
            max_host_bytes: CacheBudget::Automatic,
            host_backup_policy: HostBackupPolicy::Early,
        }
    }
}
/// Logical request passed to the model. [`StateSpec::plan`] resolves physical
/// page counts from the actual codecs; [`TokenDecoder::usage`] reports them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheLayout {
    pub lane_count: u32,
    pub block_size: u32,
    pub blocks_per_lane: u32,
    pub max_bytes: u64,
}
impl DecoderConfig {
    pub fn host_capacity(self, allocated_bytes: u64) -> Result<u64> {
        if self.cache_mode == CacheMode::Resident {
            return Ok(0);
        }
        if let CacheBudget::Bytes(bytes) = self.max_host_bytes {
            return Ok(bytes);
        }
        if self.cache_mode == CacheMode::Disk {
            return Ok(0);
        }
        Ok(allocated_bytes
            .checked_mul(2)
            .context("automatic host cache capacity overflow")?
            .max(64 * 1024 * 1024))
    }
    pub fn cache_layout(self) -> Result<CacheLayout> {
        ensure!(
            self.lane_count > 0 && self.max_seq_len > 0 && self.block_size > 0,
            "decoder dimensions must be positive"
        );
        let blocks_per_lane = self.max_seq_len.div_ceil(self.block_size);
        Ok(CacheLayout {
            lane_count: self.lane_count,
            block_size: self.block_size,
            blocks_per_lane,
            max_bytes: self.max_cache_bytes,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneResidency {
    Device,
    Host,
    Disk,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderInfo {
    pub seq_len: u32,
    pub max_seq_len: u32,
    pub enabled: bool,
    pub residency: LaneResidency,
    pub history_groups: usize,
    pub recurrent_groups: usize,
    pub initialized_recurrent_groups: usize,
    pub active_bytes: u64,
    pub host_bytes: u64,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayStats {
    pub captures: u64,
    pub replays: u64,
}

/// Newly supplied tokens, not the lane's complete history. Each lane occurs once.
#[derive(Clone, Copy, Debug)]
pub struct LaneInput<'a> {
    pub lane: u32,
    pub tokens: &'a [U24],
}

/// Checked, provisional model input. `blocks` maps logical blocks to physical
/// storage; `position` is the committed prefix before these tokens are appended.
pub struct LaneStep<'a> {
    pub lane: u32,
    pub position: u32,
    pub tokens: &'a [U24],
    pub blocks: &'a [u32],
    /// Immutable prompt context retained across prefill and generated text.
    /// Physical history positions remain in `position`.
    pub prepared: Option<&'a PreparedPrompt>,
    /// An image-complete prefix retained across a rewritten chat suffix.
    /// `None` keeps the original prepared prompt's complete token contract.
    pub prepared_prefix: Option<usize>,
}
impl<'a> LaneStep<'a> {
    pub(crate) fn fresh(tokens: &'a [U24], prepared: Option<&'a PreparedPrompt>, blocks: &'a [u32]) -> Self {
        Self {
            lane: 0,
            position: 0,
            tokens,
            blocks,
            prepared,
            prepared_prefix: None,
        }
    }
}
pub struct DecoderStep<'a> {
    pub block_size: u32,
    /// Admitted logical context limit, independent of physical page size.
    pub max_seq_len: u32,
    pub lanes: &'a [LaneStep<'a>],
}

/// Model arithmetic over shared state. Write only newly appended history and
/// stage recurrence; publication and state movement belong to the lane manager.
/// Last returns `[lanes, vocabulary]`; All concatenates each lane's input rows.
#[allow(async_fn_in_trait)]
pub trait TokenModel {
    type Cache: CacheState;
    type Observation;
    /// Override only for an explicitly shared immutable weight/configuration
    /// generation. A mutable/training model must not share a cache namespace.
    fn cache_namespace(&self) -> Option<CacheNamespace> {
        None
    }
    fn vocab_size(&self) -> usize;
    fn max_seq_len(&self) -> usize;
    fn eos_token(&self) -> Option<U24>;
    /// Select sparse policy for this execution. Default behavior uses eligible
    /// operations' actual axes. Overrides may borrow a proven workload binding
    /// or opt out; do not allocate profiles, measure or perform I/O here.
    /// Called by TokenDecoder and Auto full forwards, not raw concrete forwards.
    fn tuning(&self, _workload: &TokenWorkload<'_>) -> ModelTuning<'_> {
        ModelTuning::Automatic
    }
    fn validate_prompt(&self, _prompt: &PreparedPrompt) -> Result<()> {
        anyhow::bail!("projected image input is not supported by this model")
    }
    /// Destination for saved projected inputs. Clone-only CPU consumers need
    /// no allocation; numerical owners perform all native movement in their queue.
    fn prepared_device(&self) -> Option<&Device> {
        None
    }
    async fn allocate_cache(&self, layout: CacheLayout) -> Result<Self::Cache>;
    /// Allocate independent lane state with an explicit format, without changing
    /// this model's default for other caches or full-sequence forwards.
    async fn allocate_cache_with_format(&self, layout: CacheLayout, format: KvFormat) -> Result<Self::Cache> {
        ensure!(format == KvFormat::Bf16, "encoded KV is not supported by this model");
        self.allocate_cache(layout).await
    }
    /// Return logits rows as [`crate::Logits`] selects, rank 2 even for one row.
    /// A logits observation reports this returned tensor, so observers and
    /// callers see one shape.
    async fn forward_batch(
        &self,
        cache: &mut Self::Cache,
        step: &DecoderStep<'_>,
        logits: crate::Logits,
        observe: Option<impl FnMut(Self::Observation, &Tensor)>,
    ) -> Result<Tensor>;
    /// Append one previously emitted token on one lane and return last logits.
    /// Prompt tokens, including a one-token remainder, go through `forward_batch`.
    fn forward_generated_token(
        &self,
        cache: &mut Self::Cache,
        step: &DecoderStep<'_>,
    ) -> impl Future<Output = Result<Tensor>> {
        self.forward_batch(cache, step, crate::Logits::Last, None::<fn(Self::Observation, &Tensor)>)
    }
    fn enable_native_replay(&mut self, _placement: clumsy_nn::Placement) -> Result<clumsy_nn::Device> {
        anyhow::bail!("native replay is not supported by this model")
    }
    fn disable_native_replay(&mut self) {}
    /// Loaded head and number of tokens it may propose after one lane's next token.
    fn draft_head(&self) -> crate::DraftHeadInfo {
        crate::DraftHeadInfo::None
    }
    /// Propose up to `count` tokens to follow the one token of the one lane in
    /// `step`, whose page table covers the token and every proposal. `None`
    /// means the drafter has not seen this lane's whole prefix, so the lane
    /// decodes without it.
    async fn draft(
        &self,
        _cache: &mut Self::Cache,
        _step: &DecoderStep<'_>,
        _count: usize,
    ) -> Result<Option<Proposals>> {
        Ok(None)
    }
    /// Evaluate the lane's anchor followed by its proposals as consecutive decode
    /// steps, returning logits for every row. When `device_ids` is present `step`
    /// contains just the anchor; otherwise it contains all rows. State stays
    /// staged for [`TokenModel::keep_drafted`].
    async fn forward_drafted(
        &self,
        _cache: &mut Self::Cache,
        _step: &DecoderStep<'_>,
        _device_ids: Option<&DeviceProposals>,
    ) -> Result<Tensor> {
        anyhow::bail!("this model has no drafter")
    }
    /// Keep these input tokens (anchor plus accepted proposals) from the latest [`TokenModel::forward_drafted`]
    /// as the lane's staged state; the caller then commits.
    async fn keep_drafted(&self, _cache: &mut Self::Cache, _tokens: &[U24]) -> Result<()> {
        anyhow::bail!("this model has no drafter")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheUsage {
    pub capacity_blocks: usize,
    pub live_blocks: usize,
    pub cached_blocks: usize,
    pub live_references: usize,
    pub reused_tokens: u64,
    /// Total physical decoder state, including recurrent slabs.
    pub allocated_bytes: u64,
    /// Allocated KV history pages and codec parameters by device, not live token occupancy.
    pub kv_bytes_by_device: Rc<BTreeMap<Box<str>, u64>>,
    pub host_bytes: u64,
    pub host_reserved_bytes: u64,
    pub transfer_bytes: u64,
    pub staging_bytes: usize,
}
struct Lane {
    identity: Rc<()>,
    restoring: std::rc::Weak<()>,
    tokens: Vec<U24>,
    prepared: Option<PreparedPrompt>,
    prepared_prefix: Option<usize>,
    prefix: Option<u64>,
    // Exact imports must not be coalesced with token-equal pages produced by a
    // different append schedule (notably FP8 page scales). Temporary preparation
    // lanes also disable publication of reusable request prefixes.
    publish_prefixes: bool,
    enabled: bool,
    resident: bool,
    checkpoint: Option<state::StateCheckpoint>,
    // Until reset or checkout, appends preserve the committed tokens and the
    // prepared input's identity. The checkpoint end selects that exact prefix;
    // neither the token history nor the input needs a second owner.
    anchor: Option<state::StateCheckpoint>,
    // A CPU model may restore prepared inputs by aliasing their host backing.
    // Keep the store charge for as long as the lane can retain those inputs.
    host_objects: Vec<backing::CopyLease>,
}
impl Lane {
    fn prepared_prefix_at(&self, end: usize) -> Option<usize> {
        self.prepared
            .as_ref()
            .map(|prompt| self.prepared_prefix.unwrap_or(prompt.tokens().len()).min(end))
    }
    fn available(&self) -> bool {
        self.enabled && self.restoring.strong_count() == 0
    }
    fn backing(&self) -> Option<&state::StateCheckpoint> {
        self.checkpoint
            .as_ref()
            .filter(|copy| copy.manifest().end() == self.tokens.len())
    }
    fn host_bytes(&self) -> u64 {
        clumsy_tensor::memory::retained_bytes(
            self.checkpoint
                .iter()
                .chain(&self.anchor)
                .flat_map(|copy| copy.tensors()),
        )
        .expect("validated checkpoint allocation extent")
    }
}
impl Default for Lane {
    fn default() -> Self {
        Self {
            identity: Rc::new(()),
            restoring: std::rc::Weak::new(),
            tokens: Vec::new(),
            prepared: None,
            prepared_prefix: None,
            prefix: None,
            publish_prefixes: true,
            enabled: true,
            resident: true,
            checkpoint: None,
            anchor: None,
            host_objects: Vec::new(),
        }
    }
}

struct AppendPages {
    reservation: Reservation,
    tables: Vec<Vec<u32>>,
    copies: Vec<(u32, u32)>,
}

enum ModelRef<'a, M> {
    Borrowed(&'a M),
    Owned(M),
}
impl<M> std::ops::Deref for ModelRef<'_, M> {
    type Target = M;
    fn deref(&self) -> &M {
        match self {
            Self::Borrowed(model) => model,
            Self::Owned(model) => model,
        }
    }
}

/// One state manager for concrete and type-erased callers. Owning the model avoids
/// self-referential Auto models; borrowed construction remains available.
pub struct TokenDecoder<'a, M: TokenModel> {
    model: ModelRef<'a, M>,
    config: DecoderConfig,
    host_capacity: u64,
    layout: CacheLayout,
    cache: M::Cache,
    lanes: Box<[Lane]>,
    tables: Box<[u32]>,
    pool: BlockPool,
    reused_tokens: u64,
    workload: Option<WorkloadObserver>,
    namespace: CacheNamespace,
    namespace_bound: bool,
    host: BackingStore,
}
impl<'a, M: TokenModel> TokenDecoder<'a, M> {
    pub fn new(model: &'a M, config: DecoderConfig) -> impl Future<Output = Result<Self>> {
        Self::build(ModelRef::Borrowed(model), config)
    }
    pub fn owned(model: M, config: DecoderConfig) -> impl Future<Output = Result<Self>> {
        Self::build(ModelRef::Owned(model), config)
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "decoder.allocate"))]
    async fn build(model: ModelRef<'a, M>, config: DecoderConfig) -> Result<Self> {
        let layout = config.cache_layout()?;
        ensure!(
            config.max_seq_len as usize <= model.max_seq_len(),
            "decoder context exceeds model limit"
        );
        crate::text_config::checked_vocab_size(model.vocab_size())
            .context("decoder vocabulary does not fit U24 token IDs (maximum reserved for masking)")?;
        let mut cache = model.allocate_cache(layout).await?;
        let (host_capacity, tables, pool) = Self::prepare_cache(config, layout, &mut cache)?;
        log::debug!(
            "decoder_ready lanes={} context={} block_size={} blocks={} cache_bytes={}",
            config.lane_count,
            config.max_seq_len,
            config.block_size,
            pool.capacity(),
            cache.storage().allocated_bytes()
        );
        let namespace = model.cache_namespace();
        let namespace_bound = namespace.is_some();
        Ok(Self {
            host: BackingStore::new(if config.cache_mode == CacheMode::Host {
                host_capacity
            } else {
                0
            }),
            host_capacity,
            namespace: namespace.unwrap_or_default(),
            namespace_bound,
            model,
            config,
            layout,
            cache,
            lanes: (0..config.lane_count).map(|_| Lane::default()).collect(),
            tables,
            pool,
            reused_tokens: 0,
            workload: None,
        })
    }
    pub(crate) fn bind_cache_namespace(&mut self, namespace: CacheNamespace) -> Result<()> {
        ensure!(
            !self.namespace_bound
                && self.lanes.iter().all(|lane| lane.tokens.is_empty()
                    && lane.prepared.is_none()
                    && lane.checkpoint.is_none()
                    && lane.anchor.is_none()
                    && lane.resident)
                && self.pool.is_pristine(),
            "cache namespace can only be bound once before runtime publication"
        );
        self.namespace = namespace;
        self.namespace_bound = true;
        Ok(())
    }
    fn prepare_cache(
        config: DecoderConfig,
        layout: CacheLayout,
        cache: &mut M::Cache,
    ) -> Result<(u64, Box<[u32]>, BlockPool)> {
        let capacity = config.host_capacity(cache.storage().allocated_bytes())?;
        cache.storage_mut().configure_transfers(capacity)?;
        let blocks = cache.storage().block_count();
        let count = if blocks == 0 {
            0
        } else {
            (layout.lane_count as usize)
                .checked_mul(layout.blocks_per_lane as usize)
                .context("logical page table capacity overflow")?
        };
        Ok((capacity, vec![u32::MAX; count].into(), BlockPool::new(blocks as usize)))
    }
    fn protected_backing_bytes(&self) -> u64 {
        self.host.protected_bytes_except(self.lanes.iter().flat_map(|lane| {
            lane.checkpoint
                .iter()
                .chain(&lane.anchor)
                .flat_map(|copy| copy.leases())
                .chain(&lane.host_objects)
        }))
    }
    pub(crate) async fn reset_kv_cache(&mut self, format: KvFormat) -> Result<()> {
        // Stage all fallible work before discarding requests or captured execution.
        let mut cache = self.model.allocate_cache_with_format(self.layout, format).await?;
        let (host_capacity, tables, pool) = Self::prepare_cache(self.config, self.layout, &mut cache)?;
        let resize = self.config.cache_mode == CacheMode::Host && host_capacity != self.host_capacity;
        // Discarded checkpoints need not fit a smaller store. External leases and
        // pending producers must still fit before any lane can be discarded.
        if resize && host_capacity < self.host_capacity {
            let required_bytes = self.protected_backing_bytes();
            if required_bytes > host_capacity {
                return Err(CapacityError::BackingBudget {
                    required_bytes,
                    capacity_bytes: host_capacity,
                }
                .into());
            }
        }
        self.lanes.fill_with(Lane::default);
        self.host.clear_unused();
        if resize {
            // No yield between the capacity check and releasing the lane leases.
            self.host.set_capacity(host_capacity)?;
        }
        self.host_capacity = host_capacity;
        self.cache = cache;
        self.tables = tables;
        self.pool = pool;
        self.reused_tokens = 0;
        Ok(())
    }
    /// Current lane settings with host capacity resolved for the allocated state.
    pub fn config(&self) -> DecoderConfig {
        DecoderConfig {
            max_host_bytes: CacheBudget::Bytes(self.host_capacity),
            ..self.config
        }
    }
    /// Attach bounded traffic collection independently of tuning effort. The
    /// handle survives resets and conversion into a continuous generator.
    pub fn set_workload_observer(&mut self, observer: Option<WorkloadObserver>) -> Result<()> {
        if let Some(observer) = &observer {
            observer.check_layout(self.config)?;
        }
        self.workload = observer;
        Ok(())
    }
    /// The logical cache request. For physical block capacity see [`Self::usage`].
    pub fn layout(&self) -> CacheLayout {
        self.layout
    }
    pub fn model(&self) -> &M {
        &self.model
    }
    pub(crate) fn owned_model_mut(&mut self) -> &mut M {
        match &mut self.model {
            ModelRef::Owned(model) => model,
            ModelRef::Borrowed(_) => unreachable!("Auto owns its model"),
        }
    }
    pub fn cache(&self) -> &M::Cache {
        &self.cache
    }
    pub fn info(&self, lane: u32) -> Result<DecoderInfo> {
        let state = self.lanes.get(lane as usize).context("invalid decoder lane")?;
        let storage = self.cache.storage();
        Ok(DecoderInfo {
            seq_len: state.tokens.len() as u32,
            max_seq_len: self.config.max_seq_len,
            enabled: state.available(),
            residency: if state.resident {
                LaneResidency::Device
            } else if self.host.is_disk() {
                LaneResidency::Disk
            } else {
                LaneResidency::Host
            },
            history_groups: storage.history_groups(),
            recurrent_groups: storage.recurrent_groups(),
            initialized_recurrent_groups: if state.resident {
                storage.initialized_groups(lane as usize)
            } else {
                state.checkpoint.as_ref().unwrap().initialized_groups()
            },
            active_bytes: if state.resident {
                storage.active_bytes(lane as usize, state.tokens.len())?
            } else {
                state.checkpoint.as_ref().unwrap().bytes
            },
            host_bytes: state.host_bytes(),
        })
    }
    pub fn block_table(&self, lane: u32) -> Result<&[u32]> {
        let info = self.info(lane)?;
        ensure!(
            info.residency == LaneResidency::Device,
            "lane is offloaded; restore it before execution"
        );

        Ok(self.resident_table(lane))
    }
    fn resident_table(&self, lane: u32) -> &[u32] {
        let length = self.history_blocks(self.lanes[lane as usize].tokens.len());
        // Recurrent-only caches allocate no table, even for nonzero lanes.
        if length == 0 {
            return &[];
        }
        let start = lane as usize * self.layout.blocks_per_lane as usize;
        &self.tables[start..start + length]
    }
    pub fn usage(&self) -> CacheUsage {
        let pool = self.pool.0.borrow();
        let host = self.host.host_usage();
        CacheUsage {
            capacity_blocks: pool.blocks.len(),
            live_blocks: pool.blocks.iter().filter(|block| block.references != 0).count(),
            cached_blocks: pool
                .blocks
                .iter()
                .filter(|block| block.references == 0 && block.prefix.is_some())
                .count(),
            live_references: pool.blocks.iter().map(|block| block.references).sum(),
            reused_tokens: self.reused_tokens,
            allocated_bytes: self.cache.storage().allocated_bytes(),
            kv_bytes_by_device: self.cache.storage().kv_bytes_by_device.clone(),
            host_bytes: host.retained_bytes,
            host_reserved_bytes: host.reserved_bytes,
            transfer_bytes: self.cache.storage().transfer_bytes(),
            staging_bytes: self.cache.storage().transfer_staging_bytes(),
        }
    }
    pub fn set_backing_store(&mut self, store: BackingStore) -> Result<()> {
        ensure!(
            self.config.cache_mode != CacheMode::Resident
                && (self.config.cache_mode == CacheMode::Disk) == store.is_disk(),
            "backing tier differs from cache mode"
        );
        ensure!(
            self.lanes
                .iter()
                .all(|lane| lane.tokens.is_empty() && lane.checkpoint.is_none())
                && self.cache.storage().transfer_jobs() == 0,
            "backing owner must be attached before lane use"
        );
        ensure!(
            store.host_usage().capacity_bytes <= self.host_capacity,
            "backing host capacity exceeds the admitted decoder host budget"
        );
        self.host = store;
        Ok(())
    }
    pub fn backing_store(&self) -> BackingStore {
        self.host.clone()
    }
    pub fn set_enabled(&mut self, lane: u32, enabled: bool) -> Result<()> {
        self.lanes
            .get_mut(lane as usize)
            .context("invalid decoder lane")?
            .enabled = enabled;
        Ok(())
    }
    fn release(&mut self, lane: u32) {
        let state = &mut self.lanes[lane as usize];
        if state.resident && self.cache.storage().history_groups() != 0 {
            let count = state.tokens.len().div_ceil(self.config.block_size as usize);
            let start = lane as usize * self.layout.blocks_per_lane as usize;
            for block in &mut self.tables[start..start + count] {
                self.pool.release(*block as usize);
                *block = u32::MAX;
            }
        }
        self.cache.storage_mut().reset(lane as usize);
    }
    /// Discard this request (including a host-only copy), retaining allocations.
    /// Completed pure-attention prefixes remain reusable until clear or eviction.
    pub fn reset(&mut self, lane: u32) -> Result<()> {
        self.namespace_bound = true;
        let info = self.info(lane)?;
        self.release(lane);
        self.lanes[lane as usize] = Lane::default();
        log::trace!("decoder_reset lane={lane} discarded_tokens={}", info.seq_len);
        Ok(())
    }
    /// Evict unused leaf prefixes from one obsolete token history. Live lane
    /// references and ancestors of other cached histories remain intact. Backing
    /// stays allocated; removed blocks become immediately reusable.
    /// Retain complete leading blocks shared with another idle session.
    pub fn evict_prefix(&mut self, tokens: &[U24], retain_tokens: usize) -> usize {
        let path = self.prefix_path(tokens).collect::<Vec<_>>();
        let keep = (retain_tokens / self.config.block_size as usize).min(path.len());
        self.pool.evict_path(&path[keep..])
    }
    fn prefix_path<'t>(&'t self, tokens: &'t [U24]) -> impl Iterator<Item = usize> + 't {
        let mut parent = None;
        tokens
            .chunks_exact(self.config.block_size as usize)
            .map_while(move |tokens| {
                let key = PrefixKey {
                    parent,
                    tokens: tokens.into(),
                };
                let (id, prefix) = self.pool.lookup(&key)?;
                parent = Some(prefix);
                Some(id)
            })
    }
    /// Forget every request and reusable prefix after a parameter update.
    pub fn clear(&mut self) {
        self.namespace_bound = true;
        for lane in 0..self.config.lane_count {
            self.release(lane);
            self.lanes[lane as usize] = Lane::default();
        }
        self.pool.clear_prefixes();
        self.cache.reset_execution();
        log::debug!(
            "decoder_cleared lanes={} blocks={}",
            self.config.lane_count,
            self.pool.capacity()
        );
    }
    /// Discard captured execution while retaining requests, KV, recurrent state
    /// and reusable prefixes. The next eligible decode performs its ordinary
    /// eager preparation before recording a replacement native graph.
    pub fn invalidate_replay(&mut self) {
        self.cache.reset_execution();
    }
    /// Keep an independent host copy without releasing device page leases.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "decoder.download"))]
    pub async fn download(&mut self, lane: u32) -> Result<()> {
        self.require_host()?;
        self.namespace_bound = true;
        self.info(lane)?;
        if self.lanes[lane as usize].checkpoint.is_none() {
            let checkpoint = self.make_checkpoint(lane, true).await?;
            self.lanes[lane as usize].checkpoint = Some(checkpoint);
        }
        Ok(())
    }
    fn missing_backup_bytes(&self, lane: usize) -> Result<u64> {
        let state = &self.lanes[lane];
        if state.backing().is_some() {
            return Ok(0);
        }
        self.cache.storage().missing_host_bytes(
            lane,
            state.tokens.len(),
            &self.host,
            &self.pool.versions(self.block_table(lane as u32)?),
            &state.identity,
        )
    }
    fn export_checkpoint_host_bytes(&self, lane: u32, request_prepared: Option<&PreparedPrompt>) -> Result<u64> {
        self.require_host()?;
        let state = self.lanes.get(lane as usize).context("invalid decoder lane")?;
        let prepared = request_prepared.or(state.prepared.as_ref());
        if let (Some(request), Some(bound)) = (request_prepared, state.prepared.as_ref()) {
            ensure!(
                request.same_prompt(bound),
                "request and lane preparation identity differ"
            );
        }
        let additional = if state.resident && !self.host.is_disk() {
            self.missing_backup_bytes(lane as usize)?
        } else {
            0
        };
        let mut total = self
            .host
            .host_usage()
            .occupied()
            .checked_add(additional)
            .context("checkpoint extent overflow")?;
        if let Some(prepared) = prepared {
            total = total
                .checked_add(self.host.input_store().missing_bytes(
                    &backing::CopyKey::prepared(prepared.backing_identity()),
                    prepared.checkpoint_bytes()?,
                )?)
                .context("checkpoint extent overflow")?;
        }
        Ok(total)
    }
    async fn export_checkpoint(
        &mut self,
        lane: u32,
        request_prepared: Option<&PreparedPrompt>,
    ) -> Result<CheckpointCore> {
        self.export_checkpoint_host_bytes(lane, request_prepared)?;
        self.download(lane).await?;
        let queue = self.cache.storage().transfer_queue()?;
        let state = &self.lanes[lane as usize];
        let mut host_objects = Vec::new();
        let prepared = match request_prepared.or(state.prepared.as_ref()) {
            Some(prompt) => {
                let (value, lease) = self.host.prepared(prompt, &queue).await?;
                host_objects.push(lease);
                Some(value)
            }
            None => None,
        };
        let anchor = state.anchor.clone();
        let checkpoint = state.checkpoint.as_ref().unwrap().clone();
        let bytes = clumsy_tensor::memory::retained_bytes(
            checkpoint
                .tensors()
                .chain(prepared.iter().flat_map(PreparedPrompt::tensors))
                .chain(anchor.iter().flat_map(|copy| copy.tensors())),
        )?;
        Ok(CheckpointCore {
            _host_objects: host_objects.into(),
            namespace: self.namespace.clone(),
            model_type: std::any::type_name::<M>(),
            tokens: state.tokens.as_slice().into(),
            state: checkpoint,
            prepared,
            prepared_prefix: state.prepared_prefix,
            anchor,
            live: None,
            bytes,
        })
    }
    fn import_resources(&self, checkpoint: &CheckpointCore) -> Result<clumsy_nn::resource::Bundle> {
        use clumsy_nn::resource::{
            Arena,
            Bundle,
        };
        let mut bundle = Bundle::default();
        let Some(device) = self
            .model
            .prepared_device()
            .filter(|device| !matches!(device, Device::Cpu))
        else {
            return Ok(bundle);
        };
        let bytes = checkpoint
            .prepared
            .as_ref()
            .map_or(Ok(0), PreparedPrompt::checkpoint_bytes)?;
        if bytes != 0 {
            let input = bundle.backing("restored_inputs", Arena::on(device)?, bytes);
            bundle.component("restored_inputs", [input])?;
        }
        Ok(bundle)
    }
    async fn restore_prompt(&self, prompt: &PreparedPrompt, retained: &[backing::CopyLease]) -> Result<PreparedPrompt> {
        let prompt = if let Some(device) = self.model.prepared_device() {
            let queue = self.cache.storage().transfer_queue()?;
            let permit = queue.reserve(prompt.checkpoint_bytes()?)?;
            let prompt = prompt.clone();
            let device = device.clone();
            let retained = retained.to_vec();
            permit
                .spawn(async move {
                    let _retained = retained;
                    prompt.restore_on(&device, &queue).await
                })
                .await?
                .into_result()?
        } else {
            prompt.clone()
        };
        self.model.validate_prompt(&prompt)?;
        Ok(prompt)
    }
    async fn import_checkpoint(&mut self, lane: u32, checkpoint: &CheckpointCore) -> Result<Option<PreparedPrompt>> {
        self.require_host()?;
        self.namespace_bound = true;
        let info = self.info(lane)?;
        ensure!(
            info.seq_len == 0 && info.enabled && info.residency == LaneResidency::Device,
            "checkpoint import requires an empty enabled resident lane"
        );
        ensure!(
            checkpoint.namespace == self.namespace
                && checkpoint.model_type == std::any::type_name::<M>()
                && checkpoint.tokens.len() <= self.config.max_seq_len as usize
                && (checkpoint.prepared.is_some()
                    || crate::input::tokens_in_vocab(&checkpoint.tokens, self.model.vocab_size())),
            "checkpoint model namespace, context capacity or vocabulary mismatch"
        );
        let validated = self
            .cache
            .storage()
            .validate_checkpoint(checkpoint.state.clone(), checkpoint.tokens.len())?;
        let prepared = match &checkpoint.prepared {
            Some(prompt) => {
                let restored = self.restore_prompt(prompt, &checkpoint._host_objects).await?;
                restored.validate_append(
                    0,
                    &checkpoint.tokens,
                    self.model.vocab_size(),
                    checkpoint.prepared_prefix,
                )?;
                Some(restored)
            }
            None => {
                ensure!(
                    checkpoint.prepared_prefix.is_none(),
                    "checkpoint preparation boundary is missing"
                );
                None
            }
        };
        let anchor = if let Some(anchor) = &checkpoint.anchor {
            let end = anchor.manifest().end();
            ensure!(
                end > 0 && end <= checkpoint.tokens.len(),
                "checkpoint anchor is not a complete prefix"
            );
            if let Some(prompt) = &prepared {
                prompt.validate_checkpoint_prefix(end)?;
            }
            let validated = self.cache.storage().validate_checkpoint(anchor.clone(), end)?;
            self.cache.storage().validate_parameters(&validated).await?;
            Some(validated.into_checkpoint())
        } else {
            None
        };
        let metadata = checkpoints::RestoreMetadata {
            host_objects: checkpoint._host_objects.to_vec(),
            tokens: checkpoint.tokens.to_vec(),
            prepared: prepared.clone(),
            prepared_prefix: checkpoint.prepared_prefix,
            anchor,
        };
        let job = self.begin_validated_restore(lane, validated, metadata).await?;
        let ready = job.await?.into_result()?;
        self.publish_restore(ready).await?;
        Ok(prepared)
    }
    /// Release the lane's device state only after a complete host copy succeeds.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "decoder.offload"))]
    pub async fn offload(&mut self, lane: u32) -> Result<()> {
        self.download(lane).await?;
        self.park_backed(lane)
    }
    fn park_backed(&mut self, lane: u32) -> Result<()> {
        self.require_host()?;
        let state = self.lanes.get(lane as usize).context("invalid decoder lane")?;
        ensure!(state.backing().is_some(), "parking requires a complete current backing");
        self.release(lane);
        self.lanes[lane as usize].resident = false;
        log::debug!("decoder_offloaded lane={lane}");
        Ok(())
    }
    /// Evict a backup, never the last valid copy of an offloaded live request.
    pub fn evict_host(&mut self, lane: u32) -> Result<()> {
        let state = self.lanes.get_mut(lane as usize).context("invalid decoder lane")?;
        ensure!(
            state.resident,
            "restore or reset a host-only lane before evicting its state"
        );
        state.checkpoint = None;
        state.anchor = None;
        self.host.clear_unused();
        Ok(())
    }
    fn backing_full(error: &anyhow::Error) -> bool {
        matches!(
            error.downcast_ref::<CapacityError>(),
            Some(CapacityError::BackingBudget { .. } | CapacityError::BackingFiles { .. })
        )
    }
    fn reclaim_anchors(&mut self) {
        // Even a parked lane only needs its current checkpoint. Clear unused
        // copies too: reusing a cached page can split one disk run into two
        // files even after the checkpoint lease has been dropped.
        for state in &mut self.lanes {
            state.anchor = None;
        }
        self.host.clear_unused();
    }
    /// An optional independent copy at a stable rendered boundary. Replacement
    /// drops the older checkpoint before allocating, so both durable copies and
    /// an in-flight download remain within the configured host payload budget.
    async fn capture_anchor(&mut self, lane: u32) -> Result<bool> {
        if self.config.cache_mode == CacheMode::Resident {
            return Ok(false);
        }
        let info = self.info(lane)?;
        ensure!(
            info.residency == LaneResidency::Device,
            "checkpoint needs a resident lane"
        );
        let state = &self.lanes[lane as usize];
        if let Some(prepared) = &state.prepared {
            prepared.validate_checkpoint_prefix(state.tokens.len())?;
        }
        if state
            .anchor
            .as_ref()
            .is_some_and(|checkpoint| checkpoint.manifest().end() == state.tokens.len())
        {
            return Ok(true);
        }
        self.lanes[lane as usize].anchor = None;
        let checkpoint = match self.make_checkpoint(lane, false).await {
            Ok(checkpoint) => checkpoint,
            Err(error) if Self::backing_full(&error) || error.is::<clumsy_nn::TransferCapacity>() => return Ok(false),
            Err(error) => return Err(error),
        };
        self.lanes[lane as usize].anchor = Some(checkpoint);
        log::debug!(
            "decoder_checkpoint_ready lane={lane} tokens={} bytes={}",
            info.seq_len,
            info.active_bytes
        );
        Ok(true)
    }
    /// Destructively select an already validated checkpoint. Its host copy
    /// remains the last valid copy until retryable `restore` commits device state.
    fn checkout_anchor(&mut self, lane: u32) {
        let checkpoint = self.lanes[lane as usize]
            .anchor
            .take()
            .expect("checked lane checkpoint");
        self.release(lane);
        let state = &mut self.lanes[lane as usize];
        state.identity = Rc::new(());
        let end = checkpoint.manifest().end();
        state.tokens.truncate(end);
        state.prepared_prefix = state.prepared_prefix_at(end);
        state.prefix = None;
        state.checkpoint = Some(checkpoint);
        state.resident = false;
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "decoder.restore"))]
    pub async fn restore(&mut self, lane: u32) -> Result<()> {
        let info = self.info(lane)?;
        if info.residency == LaneResidency::Device {
            return Ok(());
        }
        self.load_checkpoint(lane, lane).await
    }
    /// Continue an exact whole-lane checkpoint in an empty destination. History
    /// and every recurrent component resume at the same committed position.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "decoder.fork"))]
    pub async fn fork(&mut self, source: u32, lane: u32) -> Result<()> {
        ensure!(
            source != lane && self.info(lane)?.seq_len == 0,
            "fork needs a different empty destination lane"
        );
        self.download(source).await?;
        self.load_checkpoint(source, lane).await
    }
    async fn load_checkpoint(&mut self, source: u32, lane: u32) -> Result<()> {
        self.require_host()?;
        let source_state = &self.lanes[source as usize];
        let checkpoint = source_state
            .checkpoint
            .clone()
            .context("source lane has no host checkpoint")?;
        let metadata = checkpoints::RestoreMetadata {
            host_objects: source_state.host_objects.clone(),
            tokens: source_state.tokens.clone(),
            prepared: source_state.prepared.clone(),
            prepared_prefix: source_state.prepared_prefix,
            anchor: self.lanes[lane as usize].anchor.clone(),
        };
        let ready = self
            .begin_state_restore(lane, checkpoint, metadata)
            .await?
            .await?
            .into_result()?;
        self.publish_restore(ready).await
    }
    /// Attach exact cached full blocks to an empty lane. Recurrent/windowed models
    /// return zero: KV alone is not a checkpoint of their complete sequence state.
    pub fn reuse_prefix(&mut self, lane: u32, tokens: &[U24]) -> Result<u32> {
        self.namespace_bound = true;
        let info = self.info(lane)?;
        ensure!(
            info.seq_len == 0 && info.enabled && info.residency == LaneResidency::Device,
            "prefix reuse requires an empty enabled resident lane"
        );
        ensure!(
            tokens.len() <= self.config.max_seq_len as usize,
            "prefix exceeds decoder context"
        );
        ensure!(
            crate::input::tokens_in_vocab(tokens, self.model.vocab_size()),
            "token outside model vocabulary"
        );
        let prefix = self.reserve_prefix(tokens);
        Ok(self.attach_prefix(lane, tokens, prefix) as u32)
    }
    // Pin before reclaiming any other lane, but publish neither tokens nor
    // reuse statistics until admission. A declined reservation unpins on drop.
    fn reserve_prefix(&self, tokens: &[U24]) -> Reservation {
        let mut pages = Reservation::new(&self.pool);
        if self.cache.storage().supports_prefix() {
            pages
                .allocated
                .extend(self.prefix_path(tokens).map(|slot| self.pool.pin(slot)));
        }
        pages
    }
    fn attach_prefix(&mut self, lane: u32, tokens: &[U24], mut pages: Reservation) -> usize {
        let Some(last) = pages.allocated.last() else { return 0 };
        self.namespace_bound = true;
        let start = lane as usize * self.layout.blocks_per_lane as usize;
        let state = &mut self.lanes[lane as usize];
        for (index, page) in pages.allocated.iter().enumerate() {
            self.tables[start + index] = page.slot as u32;
        }
        state.prefix = Some(self.pool.prefix_id(last.slot));
        let consumed = pages.allocated.len() * self.config.block_size as usize;
        state.tokens.extend_from_slice(&tokens[..consumed]);
        pages.committed = true;
        state.checkpoint = None;
        self.reused_tokens += state.tokens.len() as u64;
        log::debug!(
            "decoder_prefix_reused lane={lane} requested_tokens={} cached_tokens={}",
            tokens.len(),
            state.tokens.len()
        );
        consumed
    }
    pub fn append(&mut self, inputs: &[LaneInput<'_>]) -> impl Future<Output = Result<Tensor>> {
        self.append_with(inputs, crate::Logits::Last)
    }
    pub fn append_with(
        &mut self,
        inputs: &[LaneInput<'_>],
        logits: crate::Logits,
    ) -> impl Future<Output = Result<Tensor>> {
        self.append_inner(
            inputs,
            &[],
            logits,
            None::<fn(M::Observation, &Tensor)>,
            Traffic::Supplied,
        )
    }
    /// Bind a prepared prompt to an empty lane and append one or more checked
    /// chunks. After prefill, ordinary `append` retains the prompt's positions.
    pub fn append_prepared(
        &mut self,
        inputs: &[PreparedLaneInput<'_>],
        logits: crate::Logits,
    ) -> impl Future<Output = Result<Tensor>> {
        self.append_prepared_inner(inputs, logits, None::<fn(M::Observation, &Tensor)>)
    }
    pub fn append_prepared_observed(
        &mut self,
        inputs: &[PreparedLaneInput<'_>],
        logits: crate::Logits,
        observe: impl FnMut(M::Observation, &Tensor),
    ) -> impl Future<Output = Result<Tensor>> {
        self.append_prepared_inner(inputs, logits, Some(observe))
    }
    async fn append_prepared_inner(
        &mut self,
        inputs: &[PreparedLaneInput<'_>],
        logits: crate::Logits,
        observe: Option<impl FnMut(M::Observation, &Tensor)>,
    ) -> Result<Tensor> {
        for input in inputs {
            ensure!(
                self.info(input.lane)?.seq_len as usize == input.input.range.start,
                "prepared chunk must start at the committed lane position"
            );
        }
        let tokens = inputs
            .iter()
            .map(|input| LaneInput {
                lane: input.lane,
                tokens: input.input.tokens(),
            })
            .collect::<Vec<_>>();
        let prepared = inputs.iter().map(|input| Some(input.input.prompt)).collect::<Vec<_>>();
        self.append_inner(&tokens, &prepared, logits, observe, Traffic::Supplied)
            .await
    }
    pub fn append_observed(
        &mut self,
        inputs: &[LaneInput<'_>],
        observe: impl FnMut(M::Observation, &Tensor),
    ) -> impl Future<Output = Result<Tensor>> {
        self.append_with_observed(inputs, crate::Logits::Last, observe)
    }
    pub fn append_with_observed(
        &mut self,
        inputs: &[LaneInput<'_>],
        logits: crate::Logits,
        observe: impl FnMut(M::Observation, &Tensor),
    ) -> impl Future<Output = Result<Tensor>> {
        self.append_inner(inputs, &[], logits, Some(observe), Traffic::Supplied)
    }
    fn append_scheduled(
        &mut self,
        inputs: &[LaneInput<'_>],
        prepared: &[Option<&PreparedPrompt>],
        traffic: Traffic<'_>,
    ) -> impl Future<Output = Result<Tensor>> {
        self.append_inner(
            inputs,
            prepared,
            crate::Logits::Last,
            None::<fn(M::Observation, &Tensor)>,
            traffic,
        )
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "decoder.append"))]
    async fn append_inner(
        &mut self,
        inputs: &[LaneInput<'_>],
        prepared: &[Option<&PreparedPrompt>],
        output: crate::Logits,
        observe: Option<impl FnMut(M::Observation, &Tensor)>,
        traffic: Traffic<'_>,
    ) -> Result<Tensor> {
        log::trace!(
            "decoder_append lanes={} tokens={}",
            inputs.len(),
            inputs.iter().map(|input| input.tokens.len()).sum::<usize>()
        );
        ensure!(
            prepared.is_empty() || prepared.len() == inputs.len(),
            "prepared batch size mismatch"
        );
        let mut contexts = Vec::with_capacity(inputs.len());
        let pages = self
            .reserve_append(inputs, None, |decoder, index, lane| {
                let model = decoder.model();
                let input = &inputs[index];
                let retained = lane.prepared.as_ref();
                let supplied = prepared.get(index).copied().flatten();
                if let Some(prompt) = supplied {
                    model.validate_prompt(prompt)?;
                    ensure!(
                        prompt.tokens().len() <= decoder.config.max_seq_len as usize,
                        "prepared prompt exceeds decoder context"
                    );
                    ensure!(
                        retained.map_or(lane.tokens.is_empty(), |old| old.same_prompt(prompt)),
                        "reset the lane before binding a different prepared prompt"
                    );
                }
                let context = supplied.or(retained);
                let prepared_prefix = lane.prepared_prefix;
                if let Some(prompt) = context {
                    let tail =
                        prompt.validate_append(lane.tokens.len(), input.tokens, model.vocab_size(), prepared_prefix)?;
                    if matches!(traffic, Traffic::Supplied) {
                        prompt.validate_supplied_tail(tail)?;
                    }
                } else {
                    ensure!(
                        crate::input::tokens_in_vocab(input.tokens, model.vocab_size()),
                        "token outside model vocabulary"
                    );
                }
                contexts.push(context.cloned());
                Ok(())
            })
            .await?;
        let lanes = inputs
            .iter()
            .zip(&pages.tables)
            .zip(&contexts)
            .map(|((input, blocks), prepared)| LaneStep {
                lane: input.lane,
                position: self.lanes[input.lane as usize].tokens.len() as u32,
                tokens: input.tokens,
                blocks,
                prepared: prepared.as_ref(),
                prepared_prefix: self.lanes[input.lane as usize].prepared_prefix,
            })
            .collect::<Vec<_>>();
        let step = DecoderStep {
            block_size: self.config.block_size,
            max_seq_len: self.config.max_seq_len,
            lanes: &lanes,
        };
        let observation = self.workload.as_ref().filter(|_| traffic.collect());
        let before = observation.map(|_| self.cache.replay_stats());
        let route = traffic.role(0).route(inputs.len());
        let facts = TokenWorkload::new(&step, &traffic, route, output);
        let logits = self
            .model
            .tuning(&facts)
            .scope(|| async {
                if route == WorkloadRoute::Generated {
                    clumsy_nn::no_grad(self.model.forward_generated_token(&mut self.cache, &step)).await
                } else {
                    clumsy_nn::no_grad(self.model.forward_batch(&mut self.cache, &step, output, observe)).await
                }
            })
            .await?;
        let rows = if output == crate::Logits::Last {
            inputs.len()
        } else {
            inputs.iter().map(|input| input.tokens.len()).sum()
        };

        self.validate_logits(&logits, rows)?;
        // No fallible work or suspension between observing the successful
        // forward and publishing its pages. Readback retries never count twice.
        if let Some(observer) = observation {
            observer.record(
                route,
                output == crate::Logits::All,
                lanes.iter().any(|lane| lane.prepared.is_some()),
                facts.lanes().map(|lane| lane.shape),
                (before.unwrap(), self.cache.replay_stats()),
            );
        }
        self.commit_append(pages, inputs, contexts);
        Ok(logits)
    }
    fn validate_logits(&self, logits: &Tensor, rows: usize) -> Result<()> {
        ensure!(
            logits.layout().dims().eq([rows, self.model.vocab_size()]),
            "decoder model returned invalid logits shape"
        );

        Ok(())
    }
    // Both forward paths reserve the entire proposed span before the first
    // device write. Dropping the reservation rolls back all provisional pages.
    async fn reserve_append(
        &mut self,
        inputs: &[LaneInput<'_>],
        draft: Option<usize>,
        check: impl FnMut(&Self, usize, &Lane) -> Result<()>,
    ) -> Result<AppendPages> {
        self.check_append(inputs, draft, check)?;
        let mut reservation = Reservation::new(&self.pool);

        let mut tables = Vec::with_capacity(inputs.len());
        let mut copies = Vec::new();
        for input in inputs {
            let mut blocks = self.resident_table(input.lane).to_vec();
            let position = self.lanes[input.lane as usize].tokens.len();
            let needed = self.history_blocks(position + input.tokens.len() + draft.unwrap_or(0));
            if self.cache.storage().versioned_pages() && !position.is_multiple_of(self.config.block_size as usize) {
                let index = position / self.config.block_size as usize;
                let old = blocks[index];
                let new = reservation.allocate()? as u32;
                copies.push((old, new));
                blocks[index] = new;
            }
            while blocks.len() < needed {
                blocks.push(reservation.allocate()? as u32);
            }

            tables.push(blocks);
        }
        for &(old, new) in &copies {
            self.cache.storage_mut().copy_page(old, new).await?;
        }
        self.namespace_bound = true;
        self.cache.storage_mut().rollback();

        Ok(AppendPages {
            reservation,
            tables,
            copies,
        })
    }
    fn commit_append(
        &mut self,
        pages: AppendPages,
        inputs: &[LaneInput<'_>],
        contexts: impl IntoIterator<Item = Option<PreparedPrompt>>,
    ) {
        let AppendPages {
            mut reservation,
            tables,
            copies,
        } = pages;
        // Only infallible publication remains. Provisional recurrence and history
        // become visible together, including equal prefixes produced in this batch.
        self.cache.storage_mut().commit();
        reservation.committed = true;

        for (old, _) in copies {
            reservation.pool.release(old as usize);
        }
        for ((input, mut blocks), prepared) in inputs.iter().zip(tables).zip(contexts) {
            // Only drafted blocks can reserve more rows than they commit.
            let end = self.lanes[input.lane as usize].tokens.len() + input.tokens.len();
            let needed = self.history_blocks(end);
            for page in blocks.drain(needed..) {
                reservation.pool.release(page as usize);
            }
            let lane = &mut self.lanes[input.lane as usize];
            let first = lane.tokens.len() / self.config.block_size as usize;
            lane.tokens.extend_from_slice(input.tokens);
            lane.prepared = prepared;
            lane.checkpoint = None;
            if lane.prepared.is_none() && self.cache.storage().supports_prefix() {
                publish(
                    &reservation.pool,
                    lane,
                    &mut blocks,
                    first,
                    self.config.block_size as usize,
                );
            }
            if !blocks.is_empty() {
                let start = input.lane as usize * self.layout.blocks_per_lane as usize;
                self.tables[start..start + blocks.len()].copy_from_slice(&blocks);
            }
        }
    }
    /// One greedy round with the model's drafter on `lane`: append `next`, let
    /// the drafter propose up to `count` tokens after it, evaluate them all in
    /// one forward and keep the leading rows `keep` accepts. `keep` receives the
    /// proposals and the model's greedy choice after every row, and returns the
    /// number of rows to keep, at least one. Returns `false`, with the lane
    /// untouched, when the drafter cannot serve this lane.
    pub(crate) async fn append_drafted(
        &mut self,
        lane: u32,
        next: U24,
        count: usize,
        keep: impl FnOnce(&[U24], &[u32]) -> usize,
    ) -> Result<bool> {
        let anchor = [LaneInput {
            lane,
            tokens: std::slice::from_ref(&next),
        }];
        let pages = self.reserve_append(&anchor, Some(count), |_, _, _| Ok(())).await?;
        let state = &self.lanes[lane as usize];
        let lanes = [LaneStep {
            lane,
            position: state.tokens.len() as u32,
            tokens: anchor[0].tokens,
            blocks: &pages.tables[0],
            prepared: None,
            prepared_prefix: state.prepared_prefix,
        }];
        let traffic = Traffic::Drafted(1);
        let single = DecoderStep {
            block_size: self.config.block_size,
            max_seq_len: self.config.max_seq_len,
            lanes: &lanes,
        };
        let facts = TokenWorkload::new(&single, &traffic, WorkloadRoute::Generated, crate::Logits::Last);
        let drafts = self
            .model
            .tuning(&facts)
            .scope(|| async { clumsy_nn::no_grad(self.model.draft(&mut self.cache, &single, count)).await })
            .await?;
        let Some(drafts) = drafts else {
            return Ok(false);
        };
        let rows = 1 + drafts.count();
        ensure!(drafts.count() <= count, "drafter proposed more tokens than requested");

        let mut tokens = vec![next];
        tokens.extend_from_slice(drafts.host_tail());
        let lanes = [LaneStep {
            tokens: &tokens,
            ..lanes[0]
        }];
        let block = DecoderStep {
            lanes: &lanes,
            ..single
        };
        let traffic = Traffic::Drafted(rows);
        let facts = TokenWorkload::new(&block, &traffic, WorkloadRoute::Append, crate::Logits::All);
        let policy = self.model.tuning(&facts);
        let device_ids = match &drafts {
            Proposals::Host(_) => None,
            Proposals::Device(d) => Some(d),
        };
        let logits = policy
            .scope(|| async {
                clumsy_nn::no_grad(self.model.forward_drafted(&mut self.cache, &block, device_ids)).await
            })
            .await?;
        self.validate_logits(&logits, rows)?;
        let (ids, choices) = drafts.choices(&logits).await?;
        let kept = keep(&ids, &choices);
        ensure!((1..=rows).contains(&kept), "invalid kept row count");
        // Device proposals first reach the host here. Host proposals already
        // occupy the input span used for verification.
        if tokens.len() < kept {
            tokens.extend_from_slice(&ids[..kept - 1]);
        }
        policy
            .scope(|| async { clumsy_nn::no_grad(self.model.keep_drafted(&mut self.cache, &tokens[..kept])).await })
            .await?;

        self.commit_append(
            pages,
            &[LaneInput {
                lane,
                tokens: &tokens[..kept],
            }],
            [None],
        );
        Ok(true)
    }
    fn require_host(&self) -> Result<()> {
        ensure!(
            self.config.cache_mode != CacheMode::Resident,
            "resident cache mode does not permit KV preservation"
        );
        ensure!(
            self.config.cache_mode != CacheMode::Disk || self.host.is_disk(),
            "disk cache mode needs a managed backing store before preservation"
        );
        Ok(())
    }
    fn history_blocks(&self, tokens: usize) -> usize {
        if self.cache.storage().history_groups() == 0 {
            0
        } else {
            tokens.div_ceil(self.config.block_size as usize)
        }
    }
    fn tail_reserve(&self, tokens: usize) -> usize {
        usize::from(self.cache.storage().versioned_pages() && self.config.block_size > 1 && tokens > 1)
    }
    fn append_pages(&self, position: usize, count: usize) -> usize {
        self.history_blocks(position + count) - self.history_blocks(position)
            + usize::from(
                self.cache.storage().versioned_pages() && !position.is_multiple_of(self.config.block_size as usize),
            )
    }
    fn check_pages(&self, required: usize, minimum: usize) -> Result<()> {
        let capacity = self.pool.capacity();
        if minimum > capacity {
            return Err(CapacityError::Impossible {
                required: minimum,
                capacity,
            }
            .into());
        }
        let available = self.pool.available();
        if required > available {
            return Err(CapacityError::Waiting { required, available }.into());
        }
        Ok(())
    }
    /// Side-effect-free physical page demand for a supplied append. Validation
    /// of model tokens/prepared input still belongs to `append`; a ready result
    /// is valid until another operation changes this decoder.
    pub fn append_capacity(&self, inputs: &[LaneInput<'_>]) -> Result<usize> {
        self.check_append(inputs, None, |_, _, _| Ok(()))
    }
    // Preserve the first invalid lane's error, including prompt and vocabulary
    // checks, before comparing the complete batch demand against the pool.
    fn check_append(
        &self,
        inputs: &[LaneInput<'_>],
        draft: Option<usize>,
        mut check: impl FnMut(&Self, usize, &Lane) -> Result<()>,
    ) -> Result<usize> {
        ensure!(!inputs.is_empty(), "decoder step needs at least one lane");
        let mut required = 0usize;
        let mut minimum = 0;
        for (index, input) in inputs.iter().enumerate() {
            let lane = self.lanes.get(input.lane as usize).context("invalid decoder lane")?;
            ensure!(
                lane.available() && lane.resident,
                "lane must be enabled and restored before execution"
            );
            let position = lane.tokens.len();
            let room = self.config.max_seq_len as usize - position;
            let count = if let Some(extra) = draft {
                ensure!(
                    extra < room
                        && lane.prepared.is_none()
                        && crate::input::token_in_vocab(input.tokens[0], self.model.vocab_size()),
                    "drafted block needs a text lane with room for every row"
                );
                1 + extra
            } else {
                ensure!(
                    !input.tokens.is_empty() && input.tokens.len() <= room,
                    "empty or over-context decoder append"
                );
                ensure!(
                    !inputs[..index].iter().any(|other| other.lane == input.lane),
                    "duplicate decoder lane"
                );
                input.tokens.len()
            };
            check(self, index, lane)?;
            let demand = self.append_pages(position, count);
            required = required.checked_add(demand).context("append reservation overflow")?;
            minimum = minimum.max(self.history_blocks(position) + demand);
        }
        self.check_pages(required, minimum)?;
        Ok(required)
    }
}
fn publish(pool: &BlockPool, lane: &mut Lane, blocks: &mut [u32], first: usize, block_size: usize) {
    if !lane.publish_prefixes {
        return;
    }
    for (index, tokens) in lane.tokens.chunks_exact(block_size).enumerate().skip(first) {
        let parent = index.checked_sub(1).map(|index| blocks[index] as usize);
        let block = &mut blocks[index];
        *block = pool.publish(
            *block as usize,
            PrefixKey {
                parent: lane.prefix,
                tokens: tokens.into(),
            },
            parent,
        ) as u32;
        lane.prefix = Some(pool.prefix_id(*block as usize));
    }
}
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct PrefixKey {
    parent: Option<u64>,
    tokens: Box<[U24]>,
}
struct Prefix {
    // Immutable object identity within this pool owner, independent of a reused
    // physical slot. Reset drops the entire index and every lane prefix together;
    // these IDs never escape into detached checkpoints or another cache instance.
    id: u64,
    key: PrefixKey,
    parent: Option<usize>,
    children: usize,
}
struct Block {
    generation: u64,
    version: Rc<()>,
    references: usize,
    prefix: Option<Prefix>,
    age: u64,
}
impl Block {
    fn eviction_key(&self, slot: usize) -> (bool, u64, usize) {
        (
            self.prefix.as_ref().is_some_and(|prefix| prefix.children != 0),
            self.age,
            slot,
        )
    }
}
struct PoolState {
    blocks: Box<[Block]>,
    index: HashMap<PrefixKey, usize>,
    // Every unreferenced page remains allocatable. Free pages and cached leaves
    // precede parents, retaining age order within each class. A parent is only a
    // fallback when its descendants are pinned; this must not reduce capacity.
    available: BTreeSet<(bool, u64, usize)>,
    clock: u64,
    next_prefix: u64,
}
impl PoolState {
    fn evict_path(&mut self, path: &[usize]) -> usize {
        let mut removed = 0;
        for &id in path.iter().rev() {
            let block = &self.blocks[id];
            if block.references != 0 || block.prefix.as_ref().is_none_or(|prefix| prefix.children != 0) {
                continue;
            }
            assert!(self.available.remove(&block.eviction_key(id)));
            self.remove_prefix(id);
            self.blocks[id].age = 0;
            assert!(self.available.insert(self.blocks[id].eviction_key(id)));
            removed += 1;
        }
        removed
    }
    fn new(count: usize) -> Self {
        Self {
            blocks: (0..count)
                .map(|_| Block {
                    generation: 0,
                    version: Rc::new(()),
                    references: 0,
                    prefix: None,
                    age: 0,
                })
                .collect(),
            index: HashMap::new(),
            available: (0..count).map(|id| (false, 0, id)).collect(),
            clock: 0,
            next_prefix: 0,
        }
    }
    fn pin(&mut self, id: usize) {
        let block = &mut self.blocks[id];
        if block.references == 0 {
            assert!(self.available.remove(&block.eviction_key(id)));
        }
        block.references += 1;
    }
    fn release(&mut self, id: usize) {
        let block = &mut self.blocks[id];
        assert!(block.references != 0);
        block.references -= 1;
        if block.references == 0 {
            self.clock += 1;
            block.age = if block.prefix.is_some() { self.clock } else { 0 };
            assert!(self.available.insert(block.eviction_key(id)));
        }
    }
    fn allocate(&mut self) -> Result<usize> {
        let &(_, _, id) = self.available.first().ok_or(CapacityError::Waiting {
            required: 1,
            available: 0,
        })?;
        let generation = self.blocks[id]
            .generation
            .checked_add(1)
            .context("KV page generation exhausted")?;
        self.available.pop_first();
        self.remove_prefix(id);
        let block = &mut self.blocks[id];
        block.generation = generation;
        block.version = Rc::new(());
        assert_eq!(block.references, 0);
        block.references = 1;
        Ok(id)
    }
    fn remove_prefix(&mut self, id: usize) {
        let Some(prefix) = self.blocks[id].prefix.take() else {
            return;
        };
        self.index.remove(&prefix.key);
        if let Some(parent) = prefix.parent {
            let block = &mut self.blocks[parent];
            // A capacity fallback may already have recycled the parent's slot.
            if let Some(current) = &mut block.prefix
                && Some(current.id) == prefix.key.parent
            {
                current.children -= 1;
                if current.children == 0 && block.references == 0 {
                    assert!(self.available.remove(&(true, block.age, parent)));
                    assert!(self.available.insert((false, block.age, parent)));
                }
            }
        }
    }
    fn publish(&mut self, id: usize, key: PrefixKey, parent: Option<usize>) -> usize {
        assert!(self.blocks[id].prefix.is_none());
        if let Some(&existing) = self.index.get(&key) {
            self.pin(existing);
            self.release(id);
            return existing;
        }
        if let Some(parent) = parent {
            let block = &mut self.blocks[parent];
            let prefix = block.prefix.as_mut().expect("missing published parent");
            assert_eq!(key.parent, Some(prefix.id));
            if prefix.children == 0 && block.references == 0 {
                assert!(self.available.remove(&(false, block.age, parent)));
                assert!(self.available.insert((true, block.age, parent)));
            }
            prefix.children += 1;
        } else {
            assert!(key.parent.is_none());
        }
        self.next_prefix += 1;
        self.index.insert(key.clone(), id);
        self.blocks[id].prefix = Some(Prefix {
            id: self.next_prefix,
            key,
            parent,
            children: 0,
        });
        id
    }
}
#[derive(Clone)]
struct BlockPool(Rc<RefCell<PoolState>>);
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PageKey {
    slot: usize,
    generation: u64,
}
struct PageLease {
    pool: BlockPool,
    keys: Box<[PageKey]>,
}
impl BlockPool {
    fn new(count: usize) -> Self {
        Self(Rc::new(RefCell::new(PoolState::new(count))))
    }
    fn same_owner(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    fn capacity(&self) -> usize {
        self.0.borrow().blocks.len()
    }
    fn available(&self) -> usize {
        self.0.borrow().available.len()
    }
    fn references(&self, slot: usize) -> usize {
        self.0.borrow().blocks[slot].references
    }
    fn versions(&self, slots: &[u32]) -> Vec<Rc<()>> {
        self.slot_versions(slots.iter().map(|&slot| slot as usize))
    }
    fn slot_versions(&self, slots: impl Iterator<Item = usize>) -> Vec<Rc<()>> {
        let pool = self.0.borrow();
        slots.map(|slot| pool.blocks[slot].version.clone()).collect()
    }
    fn is_pristine(&self) -> bool {
        self.0
            .borrow()
            .blocks
            .iter()
            .all(|block| block.references == 0 && block.prefix.is_none())
    }
    fn lookup(&self, key: &PrefixKey) -> Option<(usize, u64)> {
        let pool = self.0.borrow();
        pool.index
            .get(key)
            .map(|&id| (id, pool.blocks[id].prefix.as_ref().unwrap().id))
    }
    fn prefix_id(&self, slot: usize) -> u64 {
        self.0.borrow().blocks[slot].prefix.as_ref().unwrap().id
    }
    fn pin(&self, slot: usize) -> PageKey {
        let mut pool = self.0.borrow_mut();
        pool.pin(slot);
        PageKey {
            slot,
            generation: pool.blocks[slot].generation,
        }
    }
    fn release(&self, slot: usize) {
        self.0.borrow_mut().release(slot);
    }
    fn publish(&self, slot: usize, key: PrefixKey, parent: Option<usize>) -> usize {
        self.0.borrow_mut().publish(slot, key, parent)
    }
    fn evict_path(&self, path: &[usize]) -> usize {
        self.0.borrow_mut().evict_path(path)
    }
    fn allocate(&self) -> Result<PageKey> {
        let mut pool = self.0.borrow_mut();
        let slot = pool.allocate()?;
        Ok(PageKey {
            slot,
            generation: pool.blocks[slot].generation,
        })
    }
    fn release_key(&self, key: PageKey) {
        let mut pool = self.0.borrow_mut();
        assert_eq!(
            pool.blocks[key.slot].generation, key.generation,
            "stale KV page release"
        );
        pool.release(key.slot);
    }
    fn lease(&self, slots: &[u32]) -> Result<PageLease> {
        let mut slots = slots.to_vec();
        slots.sort_unstable();
        slots.dedup();
        let mut pool = self.0.borrow_mut();
        ensure!(
            slots.iter().all(|&slot| pool
                .blocks
                .get(slot as usize)
                .is_some_and(|block| block.references != 0)),
            "cannot lease an unowned KV page"
        );
        let keys = slots
            .into_iter()
            .map(|slot| {
                let slot = slot as usize;
                pool.pin(slot);
                PageKey {
                    slot,
                    generation: pool.blocks[slot].generation,
                }
            })
            .collect();
        Ok(PageLease {
            pool: self.clone(),
            keys,
        })
    }
    fn clear_prefixes(&self) {
        let mut pool = self.0.borrow_mut();
        pool.index.clear();
        pool.available.clear();
        for block in &mut pool.blocks {
            block.prefix = None;
            block.age = 0;
        }
        pool.available = pool
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(slot, block)| (block.references == 0).then_some(block.eviction_key(slot)))
            .collect();
    }
}
impl Drop for PageLease {
    fn drop(&mut self) {
        for &key in &self.keys {
            self.pool.release_key(key);
        }
    }
}
struct Reservation {
    pool: BlockPool,
    allocated: Vec<PageKey>,
    committed: bool,
}
impl Reservation {
    fn new(pool: &BlockPool) -> Self {
        Self {
            pool: pool.clone(),
            allocated: Vec::new(),
            committed: false,
        }
    }
    fn allocate(&mut self) -> Result<usize> {
        let key = self.pool.allocate()?;
        self.allocated.push(key);
        Ok(key.slot)
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if !self.committed {
            for &key in &self.allocated {
                self.pool.release_key(key);
            }
        }
    }
}
