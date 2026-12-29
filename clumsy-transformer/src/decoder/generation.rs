//! Continuous generation. Admission and cancellation own lane lifetimes;
//! the decoder remains the only owner of KV validity and prefix references.
use super::{
    Append,
    CacheState,
    CapacityError,
    DecoderConfig,
    LaneInput,
    Sampling,
    TokenDecoder,
    TokenModel,
    U24,
    sampling::Sampler,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    Tensor,
};
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index_on_owner,
};
#[cfg(feature = "fastrace")]
use fastrace::future::FutureExt;
use std::{
    collections::VecDeque,
    num::NonZeroUsize,
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};
mod maintenance;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);
/// An optional retained lane, unique across generators in this process.
/// A context may be evicted to admit other work; it is not a durable checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GenerationContextId(std::num::NonZeroU64);
/// A complete immutable CPU checkpoint and caller-owned continuation. Core state
/// includes exact encoded histories, recurrence, projected inputs and a bound
/// immutable model generation. For live requests, the caller freezes its parser
/// and pending output state and acknowledges API-returned tokens, not socket delivery.
#[derive(Clone)]
pub struct GenerationCheckpoint<C = ()> {
    pub(crate) core: CheckpointCore,
    continuation: C,
}
#[derive(Clone)]
pub(crate) struct CheckpointCore {
    pub(super) _host_objects: Vec<super::backing::CopyLease>,
    pub(super) namespace: super::CacheNamespace,
    pub(super) model_type: &'static str,
    pub(super) tokens: Vec<U24>,
    pub(super) snapshot: super::state::StateCheckpoint,
    pub(super) prepared: Option<crate::PreparedPrompt>,
    pub(super) prepared_prefix: Option<usize>,
    pub(super) anchor: Option<super::state::StateCheckpoint>,
    pub(super) live: Option<Box<LiveCursor>>,
    pub(super) bytes: u64,
}
#[derive(Clone)]
pub(super) struct LiveCursor {
    prompt: Vec<U24>,
    checkpoint: Option<usize>,
    consumed: usize,
    next: Option<U24>,
    remaining: u32,
    sampler: Option<Sampler>,
    forced: VecDeque<U24>,
    /// The caller decides after every token whether to force the next ones.
    single: bool,
    emitted: u32,
    retain: bool,
    eos_tokens: Vec<U24>,
    max_seq_len: u32,
}
impl<C> GenerationCheckpoint<C> {
    pub(crate) fn from_core(core: CheckpointCore, continuation: C) -> Self {
        Self { core, continuation }
    }
    /// Actual distinct retained tensor allocations; caller C and metadata excluded.
    pub fn host_bytes(&self) -> u64 {
        self.core.bytes
    }
    pub fn backing_store(&self) -> super::BackingStore {
        self.core.snapshot.host.clone()
    }
    /// Committed tokens only. A pending sampled output is preserved separately.
    pub fn tokens(&self) -> &[U24] {
        &self.core.tokens
    }
    pub fn manifest(&self) -> &super::StateManifest {
        self.core.snapshot.manifest()
    }
    pub fn continuation(&self) -> &C {
        &self.continuation
    }
    /// API-returned outputs already acknowledged by the caller at capture.
    pub fn emitted_tokens(&self) -> Option<u32> {
        self.core.live.as_ref().map(|live| live.emitted)
    }
}
impl GenerationContextId {
    fn new() -> Result<Self> {
        static NEXT_CONTEXT: AtomicU64 = AtomicU64::new(0);
        NEXT_CONTEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| next.checked_add(1))
            .map(|previous| Self(std::num::NonZeroU64::new(previous + 1).expect("checked context ID")))
            .map_err(|_| anyhow::anyhow!("generation context ID exhausted"))
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumeContext {
    Submitted(RequestId),
    Missing,
    Incompatible,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Eos,
    TokenLimit,
    ContextLimit,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeneratedToken {
    pub request: RequestId,
    pub token: U24,
    pub finish: Option<FinishReason>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admission {
    pub request: RequestId,
    pub lane: u32,
    /// Prompt tokens whose committed state is reused, reported once at admission.
    pub cached_tokens: u32,
}
#[derive(Debug, Default)]
pub struct GenerationStep {
    pub admitted: Vec<Admission>,
    pub tokens: Vec<GeneratedToken>,
    /// Terminal request-local failures, including unrecoverable capacity pressure.
    pub failed: Vec<(RequestId, anyhow::Error)>,
    pub processed_tokens: usize,
}
/// Work and waiting-input limits, independent of physical KV capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenerationLimits {
    pub max_batch_tokens: usize,
    pub max_queued_requests: usize,
    pub max_queued_tokens: usize,
}
impl Default for GenerationLimits {
    fn default() -> Self {
        Self {
            max_batch_tokens: 512,
            max_queued_requests: 64,
            max_queued_tokens: 1_048_576,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct GenerationUsage {
    pub queued_requests: usize,
    pub queued_tokens: usize,
    pub running_requests: usize,
    /// Future private pages promised to admitted requests, plus a shared
    /// operational tail reserve. Already live shared pages are counted once by KV usage.
    pub reserved_blocks: usize,
    pub pressure_waits: u64,
    pub retained_evictions: u64,
    pub runnable_requests: usize,
    pub parked_requests: usize,
    pub restoring_requests: usize,
    pub pending_backups: usize,
    pub park_operations: u64,
    pub backup_operations: u64,
    pub restore_operations: u64,
    pub promoted_backups: u64,
    pub reused_backups: u64,
    pub copy_failures: u64,
    pub optional_backup_bytes: u64,
    pub stale_backup_bytes: u64,
}
struct Request {
    id: RequestId,
    context: Option<GenerationContextId>,
    prompt: Vec<U24>,
    prepared: Option<crate::PreparedPrompt>,
    checkpoint: Option<usize>,
    consumed: usize,
    next: Option<U24>,
    remaining: u32,
    emitted: u32,
    sampler: Option<Sampler>,
    forced: VecDeque<U24>,
    /// The caller decides after every token whether to force the next ones.
    single: bool,
    final_blocks: u32,
    needs_tail: bool,
    host_capacity_bytes: u64,
}
struct Retained {
    request: RequestId,
    context: GenerationContextId,
}
enum Slot {
    Vacant,
    Running(Box<Request>),
    Retained(Retained),
}
impl Slot {
    fn request(&self) -> Option<&Request> {
        match self {
            Self::Running(request) => Some(request),
            _ => None,
        }
    }
    fn request_mut(&mut self) -> Option<&mut Request> {
        match self {
            Self::Running(request) => Some(request),
            _ => None,
        }
    }
    fn id(&self) -> Option<RequestId> {
        match self {
            Self::Vacant => None,
            Self::Running(request) => Some(request.id),
            Self::Retained(retained) => Some(retained.request),
        }
    }
    fn context(&self) -> Option<GenerationContextId> {
        match self {
            Self::Vacant => None,
            Self::Running(request) => request.context,
            Self::Retained(retained) => Some(retained.context),
        }
    }
}
struct Pending {
    logits: Tensor,
    ready: Vec<(usize, u32, RequestId)>,
    processed_tokens: usize,
}

/// Shared resident capacity, variable request lengths, and bounded work quanta.
/// Each tick invokes the model once for a fitting subset of admitted lanes,
/// including mixtures of prefill and decode. FIFO requests acquire conservative
/// growth promises; rotating lane selection bounds time between execution turns.
/// Dropping a tick future is retryable: committed logits are retained until their
/// readback succeeds. `cancel` releases a queued, active or retained request.
/// Opt-in contexts retain complete lane state until resumed, released or evicted
/// for another request. They do not occupy more than the configured lane count.
/// Tokenization and streaming transport are deliberately outside this owner.
pub struct ContinuousBatcher<'a, M: TokenModel> {
    decoder: TokenDecoder<'a, M>,
    eos_tokens: Vec<U24>,
    chunk_size: NonZeroUsize,
    queue: VecDeque<Request>,
    lanes: Vec<Slot>,
    next_id: u64,
    admitted: Vec<Admission>,
    pending: Option<Pending>,
    limits: GenerationLimits,
    queued_tokens: usize,
    next_lane: usize,
    pressure_waits: u64,
    retained_evictions: u64,
    maintenance: maintenance::Maintenance,
}
impl<'a, M: TokenModel> ContinuousBatcher<'a, M> {
    pub async fn new(model: &'a M, config: DecoderConfig, prefill_chunk_size: NonZeroUsize) -> Result<Self> {
        Self::from_decoder(TokenDecoder::new(model, config).await?, prefill_chunk_size, None)
    }
    pub(crate) fn from_decoder(
        decoder: TokenDecoder<'a, M>,
        prefill_chunk_size: NonZeroUsize,
        eos_tokens: Option<Vec<U24>>,
    ) -> Result<Self> {
        let mut eos_tokens = eos_tokens.unwrap_or_else(|| decoder.model.eos_token().into_iter().collect());
        eos_tokens.sort_unstable_by_key(|t| t.get());
        eos_tokens.dedup();
        ensure!(
            eos_tokens
                .iter()
                .all(|token| (token.get() as usize) < decoder.model.vocab_size()),
            "EOS token is outside the vocabulary"
        );
        let config = decoder.config();
        for lane in 0..config.lane_count {
            let info = decoder.info(lane)?;
            ensure!(
                info.seq_len == 0 && info.enabled && info.residency == super::LaneResidency::Device,
                "generation requires empty enabled resident lanes; reset existing sessions first"
            );
        }
        log::debug!(
            "generation_ready lanes={} context={} prefill_chunk_size={prefill_chunk_size}",
            config.lane_count,
            config.max_seq_len
        );
        Ok(Self {
            decoder,
            eos_tokens,
            chunk_size: prefill_chunk_size,
            queue: VecDeque::new(),
            lanes: (0..config.lane_count).map(|_| Slot::Vacant).collect(),
            next_id: 0,
            admitted: Vec::new(),
            pending: None,
            limits: GenerationLimits::default(),
            queued_tokens: 0,
            next_lane: 0,
            pressure_waits: 0,
            retained_evictions: 0,
            maintenance: maintenance::Maintenance::new(config.lane_count as usize),
        })
    }
    pub fn set_limits(&mut self, limits: GenerationLimits) -> Result<()> {
        ensure!(
            limits.max_batch_tokens > 0 && limits.max_queued_requests > 0 && limits.max_queued_tokens > 0,
            "generation limits must be positive"
        );
        ensure!(
            self.queue.len() <= limits.max_queued_requests && self.queued_tokens <= limits.max_queued_tokens,
            "new queue limits are below current occupancy"
        );
        self.limits = limits;
        Ok(())
    }
    pub fn generation_usage(&self) -> GenerationUsage {
        let (future, tail) = self.promises();
        GenerationUsage {
            queued_requests: self.queue.len(),
            queued_tokens: self.queued_tokens,
            running_requests: self.lanes.iter().filter(|slot| slot.request().is_some()).count(),
            reserved_blocks: future + tail,
            pressure_waits: self.pressure_waits,
            retained_evictions: self.retained_evictions,
            runnable_requests: self
                .lanes
                .iter()
                .enumerate()
                .filter(|(lane, slot)| {
                    slot.request().is_some()
                        && self.decoder.lanes[*lane].resident
                        && !self.parking(*lane)
                        && !self.restoring(*lane)
                })
                .count(),
            parked_requests: self
                .lanes
                .iter()
                .enumerate()
                .filter(|(lane, slot)| {
                    slot.request().is_some() && !self.decoder.lanes[*lane].resident && !self.restoring(*lane)
                })
                .count(),
            restoring_requests: (0..self.lanes.len()).filter(|&lane| self.restoring(lane)).count(),
            pending_backups: (0..self.lanes.len()).filter(|&lane| self.backup_pending(lane)).count(),
            park_operations: self.maintenance.parked,
            backup_operations: self.maintenance.backups,
            restore_operations: self.maintenance.restores,
            promoted_backups: self.maintenance.promotions,
            reused_backups: self.maintenance.reused_backups,
            copy_failures: self.maintenance.failures,
            optional_backup_bytes: self.maintenance.optional_bytes,
            stale_backup_bytes: self.maintenance.stale_bytes,
        }
    }
    fn promises(&self) -> (usize, usize) {
        if self.host_mode() {
            return (self.host_promises(), 0);
        }
        self.full_promises()
    }
    fn full_promises(&self) -> (usize, usize) {
        let mut future = 0;
        let mut tail = 0;
        for (lane, slot) in self.lanes.iter().enumerate() {
            if let Some(request) = slot.request() {
                let state = &self.decoder.lanes[lane];
                let resident = if state.resident {
                    self.decoder.history_blocks(state.tokens.len())
                } else {
                    0
                };
                future += request.final_blocks as usize - resident;
                tail = tail.max(usize::from(request.needs_tail));
            }
        }
        (future, tail)
    }
    fn enqueue(&mut self, request: Request) -> Result<()> {
        let tokens = self
            .queued_tokens
            .checked_add(request.prompt.len())
            .context("queued token count overflow")?;
        if self.queue.len() >= self.limits.max_queued_requests || tokens > self.limits.max_queued_tokens {
            return Err(CapacityError::QueueFull {
                requests: self.queue.len(),
                tokens: self.queued_tokens,
            }
            .into());
        }
        self.queued_tokens = tokens;
        self.queue.push_back(request);
        Ok(())
    }
    fn dequeue(&mut self, index: usize) -> Request {
        let request = self.queue.remove(index).expect("checked queue index");
        self.queued_tokens -= request.prompt.len();
        request
    }
    fn oldest_retained(&self, except: Option<usize>) -> Option<usize> {
        self.lanes
            .iter()
            .enumerate()
            .filter_map(|(lane, slot)| match slot {
                Slot::Retained(retained) if Some(lane) != except && self.decoder.lanes[lane].available() => {
                    Some((retained.request.0, lane))
                }
                _ => None,
            })
            .min()
            .map(|(_, lane)| lane)
    }
    fn evict_retained(&mut self, lane: usize) {
        self.release_lane(lane);
        self.retained_evictions += 1;
    }
    fn reclaim_for(&mut self, future: usize, tail: usize, except: usize) -> bool {
        while future + tail > self.decoder.pool.available() {
            let Some(lane) = self.oldest_retained(Some(except)) else {
                return false;
            };
            // A shared victim may release zero physical pages. Visit it once,
            // then continue; availability comes from actual reference counts.
            self.evict_retained(lane);
        }
        true
    }
    pub fn decoder(&self) -> &TokenDecoder<'a, M> {
        &self.decoder
    }
    pub fn set_workload_observer(&mut self, observer: Option<super::workload::WorkloadObserver>) -> Result<()> {
        self.decoder.set_workload_observer(observer)
    }
    pub fn evict_prefix(&mut self, tokens: &[U24], retain_tokens: usize) -> usize {
        self.decoder.evict_prefix(tokens, retain_tokens)
    }
    pub fn is_idle(&self) -> bool {
        self.queue.is_empty() && self.lanes.iter().all(|slot| slot.request().is_none()) && self.pending.is_none()
    }
    /// Add application turn boundaries without replacing checkpoint EOS policy.
    /// Retained contexts are preserved; active requests cannot change policy.
    pub fn add_stop_tokens(&mut self, tokens: &[U24]) -> Result<()> {
        ensure!(self.is_idle(), "stop tokens can only be added while generation is idle");
        ensure!(
            tokens
                .iter()
                .all(|token| (token.get() as usize) < self.decoder.model.vocab_size()),
            "stop token is outside the vocabulary"
        );
        self.eos_tokens.extend_from_slice(tokens);
        self.eos_tokens.sort_unstable_by_key(|t| t.get());
        self.eos_tokens.dedup();
        Ok(())
    }
    pub fn submit(&mut self, prompt: Vec<U24>, max_new_tokens: u32) -> Result<RequestId> {
        self.submit_with_sampling(prompt, max_new_tokens, Sampling::default())
    }
    pub fn submit_with_sampling(
        &mut self,
        prompt: Vec<U24>,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<RequestId> {
        self.submit_inner(prompt, None, max_new_tokens, sampling)
    }
    /// Retain completed ordinary text for exact-prefix continuation or export.
    /// This uses the same bounded lane slots as prepared contexts.
    pub fn submit_retained(
        &mut self,
        prompt: Vec<U24>,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)> {
        self.submit_retained_inner(prompt, None, None, max_new_tokens, sampling)
    }
    /// Also save the complete state at a nonempty prefix of the rendered text.
    /// Capture is optional and shares the decoder's backing budget.
    pub fn submit_retained_with_checkpoint(
        &mut self,
        prompt: Vec<U24>,
        stable_prefix_tokens: usize,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)> {
        self.submit_retained_inner(prompt, None, Some(stable_prefix_tokens), max_new_tokens, sampling)
    }
    /// Predict total owned host snapshot payload after export, without copying.
    /// A missing/evicted handle returns None; a busy context is an error.
    pub fn export_context_host_bytes(&self, context: GenerationContextId) -> Result<Option<u64>> {
        self.decoder.require_host()?;
        ensure!(self.is_idle(), "checkpoint export requires an idle generator");
        let Some(lane) = self.lanes.iter().position(|slot| slot.context() == Some(context)) else {
            return Ok(None);
        };
        ensure!(
            matches!(self.lanes[lane], Slot::Retained(_)),
            "generation context is busy"
        );
        Ok(Some(self.decoder.export_checkpoint_host_bytes(lane as u32, None)?))
    }
    /// Copy a completed retained context into an immutable host checkpoint. The source remains valid.
    pub async fn export_context(&mut self, context: GenerationContextId) -> Result<Option<GenerationCheckpoint>> {
        ensure!(self.is_idle(), "checkpoint export requires an idle generator");
        let Some(lane) = self.lanes.iter().position(|slot| slot.context() == Some(context)) else {
            return Ok(None);
        };
        ensure!(
            matches!(self.lanes[lane], Slot::Retained(_)),
            "generation context is busy"
        );
        self.join_backup(lane).await?;
        Ok(Some(GenerationCheckpoint::from_core(
            self.decoder.export_checkpoint(lane as u32, None).await?,
            (),
        )))
    }
    /// Import into a vacant lane after reloading the same immutable model.
    /// The host checkpoint is borrowed and survives failed or cancelled import.
    pub async fn import_context(&mut self, checkpoint: &GenerationCheckpoint) -> Result<GenerationContextId> {
        ensure!(self.is_idle(), "checkpoint import requires an idle generator");
        ensure!(
            checkpoint.core.live.is_none(),
            "a live checkpoint requires import_request"
        );
        let lane = self
            .lanes
            .iter()
            .enumerate()
            .position(|(lane, slot)| matches!(slot, Slot::Vacant) && self.decoder.lanes[lane].available())
            .context("checkpoint import requires a vacant lane")?;
        let context = GenerationContextId::new()?;
        let request = RequestId(self.next_id);
        let next_id = self.next_id.checked_add(1).context("generation request ID exhausted")?;
        self.decoder.import_checkpoint(lane as u32, &checkpoint.core).await?;
        self.next_id = next_id;
        self.lanes[lane] = Slot::Retained(Retained { request, context });
        Ok(context)
    }
    /// Additional prepared-input target allocations. Saved host copies and the
    /// numerical owner's bounded copy envelope are declared separately.
    pub fn import_resources<C>(&self, checkpoint: &GenerationCheckpoint<C>) -> Result<clumsy_nn::resource::Bundle> {
        self.import_resources_core(&checkpoint.core)
    }
    pub(crate) fn import_resources_core(&self, checkpoint: &CheckpointCore) -> Result<clumsy_nn::resource::Bundle> {
        self.decoder.import_resources(checkpoint)
    }
    /// Capture an admitted unfinished request after a completed, acknowledged
    /// step. Pending logits or unreported admission events are not a boundary.
    /// The caller freezes parser/queued-output state in C; this is not a network
    /// delivery acknowledgement. Capture does not pause or consume the source.
    pub async fn export_request<C: Clone>(
        &mut self,
        request: RequestId,
        acknowledged_tokens: u32,
        continuation: &C,
    ) -> Result<GenerationCheckpoint<C>> {
        let continuation = continuation.clone();
        let core = self.export_request_core(request, acknowledged_tokens).await?;
        Ok(GenerationCheckpoint::from_core(core, continuation))
    }
    pub(crate) async fn export_request_core(
        &mut self,
        id: RequestId,
        acknowledged_tokens: u32,
    ) -> Result<CheckpointCore> {
        self.decoder.require_host()?;
        ensure!(
            self.pending.is_none() && self.admitted.is_empty(),
            "live capture requires a completed acknowledged step"
        );
        let lane = self
            .lanes
            .iter()
            .position(|slot| slot.request().is_some_and(|r| r.id == id))
            .context("live capture requires an admitted unfinished request")?;
        let request = self.lanes[lane].request().unwrap();
        ensure!(
            request.emitted == acknowledged_tokens,
            "live capture output acknowledgement mismatch"
        );
        let live = LiveCursor {
            prompt: request.prompt.clone(),
            checkpoint: request.checkpoint,
            consumed: request.consumed,
            next: request.next,
            remaining: request.remaining,
            sampler: request.sampler.clone(),
            forced: request.forced.clone(),
            single: request.single,
            emitted: request.emitted,
            retain: request.context.is_some(),
            eos_tokens: self.eos_tokens.clone(),
            max_seq_len: self.decoder.config.max_seq_len,
        };
        let prepared = request.prepared.clone();
        self.join_backup(lane).await?;
        let mut core = self.decoder.export_checkpoint(lane as u32, prepared.as_ref()).await?;
        core.live = Some(Box::new(live));
        Ok(core)
    }
    /// Restore with fresh local request/context handles. On failure/drop the
    /// checkpoint remains reusable and no destination request is published.
    /// Resume the frozen caller continuation through checkpoint.continuation().
    pub async fn import_request<C>(
        &mut self,
        checkpoint: &GenerationCheckpoint<C>,
    ) -> Result<(RequestId, Option<GenerationContextId>)> {
        self.import_request_core(&checkpoint.core).await
    }
    pub(crate) async fn import_request_core(
        &mut self,
        checkpoint: &CheckpointCore,
    ) -> Result<(RequestId, Option<GenerationContextId>)> {
        self.decoder.require_host()?;
        ensure!(
            self.pending.is_none() && self.admitted.is_empty() && self.queue.is_empty(),
            "live import requires an acknowledged boundary without queued work"
        );
        let live = checkpoint
            .live
            .as_ref()
            .context("a retained checkpoint requires import_context")?;
        ensure!(
            live.max_seq_len == self.decoder.config.max_seq_len && live.eos_tokens == self.eos_tokens,
            "live checkpoint context or stop policy mismatch"
        );
        let committed = checkpoint.tokens.len();
        let prompt = live.prompt.len();
        ensure!(
            prompt > 0
                && prompt <= live.max_seq_len as usize
                && live.remaining > 0
                && committed < live.max_seq_len as usize,
            "invalid live checkpoint boundary"
        );
        if let Some(next) = live.next {
            ensure!(
                live.consumed == prompt
                    && live.emitted > 0
                    && committed as u64 == prompt as u64 + u64::from(live.emitted) - 1
                    && !live.eos_tokens.contains(&next)
                    && (next.get() as usize) < self.decoder.model.vocab_size(),
                "invalid sampled-token checkpoint cursor"
            );
        } else {
            ensure!(
                live.consumed < prompt && committed == live.consumed && live.emitted == 0,
                "invalid partial-prefill checkpoint cursor"
            );
        }
        ensure!(
            live.forced.len() <= live.remaining as usize
                && live
                    .forced
                    .iter()
                    .all(|token| (token.get() as usize) < self.decoder.model.vocab_size()),
            "invalid checkpoint forced-token suffix"
        );
        if let Some(prepared) = &checkpoint.prepared {
            prepared.validate_append(
                0,
                &live.prompt,
                self.decoder.model.vocab_size(),
                checkpoint.prepared_prefix,
            )?;
        } else {
            ensure!(
                live.prompt
                    .iter()
                    .all(|t| (t.get() as usize) < self.decoder.model.vocab_size()),
                "invalid checkpoint replay input"
            );
        }
        Self::validate_checkpoint(checkpoint.prepared.as_ref(), prompt, live.checkpoint)?;
        let final_tokens = if live.next.is_some() {
            committed as u64 + u64::from(live.remaining)
        } else {
            prompt as u64 + u64::from(live.remaining) - 1
        };
        let final_tokens = final_tokens.min(u64::from(live.max_seq_len)) as usize;
        let final_blocks = self.decoder.history_blocks(final_tokens);
        let tail = self.decoder.tail_reserve(final_tokens);
        let capacity = self.decoder.pool.capacity();
        if final_blocks + tail > capacity {
            return Err(CapacityError::Impossible {
                required: final_blocks + tail,
                capacity,
            }
            .into());
        }
        let host_capacity_bytes = self
            .decoder
            .cache
            .storage()
            .backing_capacity_bytes(final_tokens, self.decoder.host.is_disk())?
            .checked_add(
                checkpoint
                    .prepared
                    .as_ref()
                    .map_or(Ok(0), crate::PreparedPrompt::checkpoint_bytes)?,
            )
            .context("continuation host extent overflow")?;
        let source_pinned = if self.decoder.host.same_owner(&checkpoint.snapshot.host) {
            0
        } else {
            checkpoint.snapshot.host.protected_bytes_except(std::iter::empty())
        };
        let host_admission = host_capacity_bytes
            .checked_add(source_pinned)
            .is_some_and(|bytes| self.continuation_fits_host(bytes, None));
        let (promised, old_tail) = if host_admission {
            self.promises()
        } else {
            self.full_promises()
        };
        let required = promised
            .checked_add(final_blocks)
            .and_then(|n| n.checked_add(old_tail.max(tail)))
            .context("checkpoint reservation overflow")?;
        let available = self.decoder.pool.available();
        if required > available {
            return Err(CapacityError::Waiting { required, available }.into());
        }
        let lane = self
            .lanes
            .iter()
            .enumerate()
            .position(|(lane, slot)| matches!(slot, Slot::Vacant) && self.decoder.lanes[lane].available())
            .context("live import requires a vacant enabled lane")?;
        let id = RequestId(self.next_id);
        let next_id = self.next_id.checked_add(1).context("request ID exhausted")?;
        let context = if live.retain {
            Some(GenerationContextId::new()?)
        } else {
            None
        };
        let mut request = Request {
            id,
            context,
            prompt: live.prompt.clone(),
            prepared: None,
            checkpoint: live.checkpoint,
            consumed: live.consumed,
            next: live.next,
            remaining: live.remaining,
            emitted: live.emitted,
            sampler: live.sampler.clone(),
            forced: live.forced.clone(),
            single: live.single,
            final_blocks: u32::try_from(final_blocks)?,
            needs_tail: tail != 0,
            host_capacity_bytes,
        };
        request.prepared = self.decoder.import_checkpoint(lane as u32, checkpoint).await?;
        // No awaits or fallible work after whole-state publication.
        self.next_id = next_id;
        self.admitted.push(Admission {
            request: id,
            lane: lane as u32,
            cached_tokens: live.consumed as u32,
        });
        self.lanes[lane] = Slot::Running(Box::new(request));
        self.maintenance.admit(lane);
        Ok((id, context))
    }
    pub fn submit_prepared(&mut self, prompt: crate::PreparedPrompt, max_new_tokens: u32) -> Result<RequestId> {
        self.submit_prepared_with_sampling(prompt, max_new_tokens, Sampling::default())
    }
    pub fn submit_prepared_with_sampling(
        &mut self,
        prompt: crate::PreparedPrompt,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<RequestId> {
        self.submit_inner(prompt.tokens().to_vec(), Some(prompt), max_new_tokens, sampling)
    }
    /// Retain the completed lane's image context and numerical state. The final
    /// sampled token is uncommitted; a continuation supplies the actual rendered
    /// assistant boundary and next turn instead of feeding that token blindly.
    pub fn submit_retained_prepared(
        &mut self,
        prompt: crate::PreparedPrompt,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)> {
        self.submit_retained_inner(prompt.tokens().to_vec(), Some(prompt), None, max_new_tokens, sampling)
    }
    /// Also retain one whole-lane checkpoint at an image-complete, stable prefix
    /// of this rendered prompt. Prefill stops at the boundary before proceeding;
    /// capture is optional when the decoder's host snapshot budget is exhausted.
    pub fn submit_retained_prepared_with_checkpoint(
        &mut self,
        prompt: crate::PreparedPrompt,
        stable_prefix_tokens: usize,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)> {
        self.submit_retained_inner(
            prompt.tokens().to_vec(),
            Some(prompt),
            Some(stable_prefix_tokens),
            max_new_tokens,
            sampling,
        )
    }
    fn submit_retained_inner(
        &mut self,
        prompt: Vec<U24>,
        prepared: Option<crate::PreparedPrompt>,
        checkpoint: Option<usize>,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)> {
        Self::validate_checkpoint(prepared.as_ref(), prompt.len(), checkpoint)?;
        let context = GenerationContextId::new()?;
        let mut request = self.request(prompt, prepared, max_new_tokens, sampling, Some(context), None)?;
        request.checkpoint = checkpoint.filter(|_| self.host_mode());
        let id = request.id;
        self.enqueue(request)?;
        Ok((id, context))
    }
    /// Resume a completed context only when its committed logical tokens, or its
    /// optional stable checkpoint, exactly prefix the rendered prompt. Incompatibility and validation
    /// failures leave the context untouched. A successful submission checks out
    /// the lane destructively: cancellation releases it, without rolling back to
    /// the preceding turn. A queued or running context is busy and returns an error.
    pub fn resume_context(
        &mut self,
        context: GenerationContextId,
        prompt: Vec<U24>,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<ResumeContext> {
        self.resume_context_inner(context, prompt, None, max_new_tokens, sampling)
    }
    /// Prefer the complete retained prefix, otherwise resume its exact earlier
    /// checkpoint when a template changed the assistant tail. Capture a new
    /// stable boundary as prefill reaches it, replacing the preceding checkpoint.
    /// A boundary already passed by the preferred completed state is not recaptured.
    pub fn resume_context_with_checkpoint(
        &mut self,
        context: GenerationContextId,
        prompt: Vec<U24>,
        stable_prefix_tokens: usize,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<ResumeContext> {
        self.resume_context_inner(context, prompt, Some(stable_prefix_tokens), max_new_tokens, sampling)
    }
    fn resume_context_inner(
        &mut self,
        context: GenerationContextId,
        prompt: Vec<U24>,
        checkpoint: Option<usize>,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<ResumeContext> {
        ensure!(
            !self.queue.iter().any(|request| request.context == Some(context)),
            "generation context is busy"
        );
        let Some(lane) = self.lanes.iter().position(|slot| slot.context() == Some(context)) else {
            return Ok(ResumeContext::Missing);
        };
        ensure!(
            matches!(self.lanes[lane], Slot::Retained(_)),
            "generation context is busy"
        );
        let state = &self.decoder.lanes[lane];
        // Without an appended token there are no logits for a new sampling stream.
        let matches = |end| prompt.len() > end && prompt.starts_with(&state.tokens[..end]);
        let (consumed, rewind) = if matches(state.tokens.len()) {
            (state.tokens.len(), false)
        } else if let Some(saved) = &state.checkpoint
            && matches(saved.manifest().end())
        {
            (saved.manifest().end(), true)
        } else {
            return Ok(ResumeContext::Incompatible);
        };
        Self::validate_checkpoint(state.prepared.as_ref(), prompt.len(), checkpoint)?;
        if let Some(prepared) = &state.prepared {
            prepared.validate_supplied_tail(&prompt[consumed..])?;
        }
        let mut request = self.request(
            prompt,
            state.prepared.clone(),
            max_new_tokens,
            sampling,
            Some(context),
            state.prepared_prefix_at(consumed),
        )?;
        request.consumed = consumed;
        request.checkpoint = checkpoint.filter(|&boundary| boundary >= consumed && self.host_mode());
        let id = request.id;
        // Immediate resume must not bypass older queued work. A caller holding
        // complete input can submit it through the same FIFO queue instead.
        let (future, tail) = self.full_promises();
        let committed = if rewind || !self.decoder.lanes[lane].resident {
            0
        } else {
            self.decoder.history_blocks(consumed)
        };
        let extra = request.final_blocks as usize - committed;
        let required = future + extra + tail.max(usize::from(request.needs_tail));
        let reclaimable = if rewind && self.decoder.lanes[lane].resident {
            self.decoder
                .block_table(lane as u32)?
                .iter()
                .filter(|&&id| self.decoder.pool.references(id as usize) == 1)
                .count()
        } else {
            0
        };
        if !self.queue.is_empty()
            || (!self.continuation_fits_host(request.host_capacity_bytes, Some((lane, rewind)))
                && !self.reclaim_for(required.saturating_sub(reclaimable), 0, lane))
        {
            self.pressure_waits += 1;
            return Err(CapacityError::Waiting {
                required,
                available: self.decoder.pool.available(),
            }
            .into());
        }
        if rewind {
            self.decoder.checkout_checkpoint(lane as u32);
        }
        self.maintenance.release(lane);
        self.admitted.push(Admission {
            request: id,
            lane: lane as u32,
            cached_tokens: consumed as u32,
        });
        self.decoder.reused_tokens += consumed as u64;
        self.lanes[lane] = Slot::Running(Box::new(request));
        self.maintenance.admit(lane);
        Ok(ResumeContext::Submitted(id))
    }
    fn validate_checkpoint(
        prepared: Option<&crate::PreparedPrompt>,
        prompt_tokens: usize,
        checkpoint: Option<usize>,
    ) -> Result<()> {
        if let Some(prefix) = checkpoint {
            ensure!(
                prefix > 0 && prefix <= prompt_tokens,
                "retained checkpoint prefix is out of range"
            );
            if let Some(prepared) = prepared {
                prepared.validate_checkpoint_prefix(prefix)?;
            }
        }
        Ok(())
    }
    /// Release a queued, running or completed context. Missing and already
    /// evicted handles are harmless, including handles from another generator.
    pub fn release_context(&mut self, context: GenerationContextId) -> bool {
        if let Some(index) = self.queue.iter().position(|request| request.context == Some(context)) {
            self.dequeue(index);
            return true;
        }
        if let Some(lane) = self.lanes.iter().position(|slot| slot.context() == Some(context)) {
            self.release_lane(lane);
            return true;
        }
        false
    }
    fn submit_inner(
        &mut self,
        prompt: Vec<U24>,
        prepared: Option<crate::PreparedPrompt>,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<RequestId> {
        let request = self.request(prompt, prepared, max_new_tokens, sampling, None, None)?;
        let id = request.id;
        let prompt_tokens = request.prompt.len();
        self.enqueue(request)?;
        log::debug!(
            "generation_submitted request={} prompt_tokens={prompt_tokens} output_limit={max_new_tokens} queued={}",
            id.0,
            self.queue.len()
        );
        Ok(id)
    }
    fn request(
        &mut self,
        prompt: Vec<U24>,
        prepared: Option<crate::PreparedPrompt>,
        max_new_tokens: u32,
        sampling: Sampling,
        context: Option<GenerationContextId>,
        prepared_prefix: Option<usize>,
    ) -> Result<Request> {
        ensure!(
            !prompt.is_empty() && prompt.len() <= self.decoder.config.max_seq_len as usize,
            "empty or over-context prompt"
        );
        if let Some(prepared) = &prepared {
            self.decoder.model.validate_prompt(prepared)?;
            prepared.validate_append(0, &prompt, self.decoder.model.vocab_size(), prepared_prefix)?;
        } else {
            ensure!(
                prompt
                    .iter()
                    .all(|&token| (token.get() as usize) < self.decoder.model.vocab_size()),
                "token outside model vocabulary"
            );
        }
        ensure!(max_new_tokens > 0, "generation token limit must be positive");
        // The terminal sampled token is emitted but never appended to KV.
        let final_tokens = (prompt.len() as u64 + u64::from(max_new_tokens) - 1)
            .min(u64::from(self.decoder.config.max_seq_len)) as usize;
        let final_blocks = self.decoder.history_blocks(final_tokens);
        let tail_reserve = self.decoder.tail_reserve(final_tokens);
        let required = final_blocks + tail_reserve;
        let capacity = self.decoder.pool.capacity();
        if required > capacity {
            return Err(CapacityError::Impossible { required, capacity }.into());
        }
        let host_capacity_bytes = self
            .decoder
            .cache
            .storage()
            .backing_capacity_bytes(final_tokens, self.decoder.host.is_disk())?
            .checked_add(
                prepared
                    .as_ref()
                    .map_or(Ok(0), crate::PreparedPrompt::checkpoint_bytes)?,
            )
            .context("continuation host extent overflow")?;
        let id = RequestId(self.next_id);
        self.next_id = self.next_id.checked_add(1).context("request ID exhausted")?;
        Ok(Request {
            id,
            context,
            prompt,
            prepared,
            checkpoint: None,
            consumed: 0,
            next: None,
            remaining: max_new_tokens,
            emitted: 0,
            sampler: sampling.sampler(),
            forced: VecDeque::new(),
            single: false,
            final_blocks: u32::try_from(final_blocks).context("request page count exceeds kernel index range")?,
            needs_tail: tail_reserve != 0,
            host_capacity_bytes,
        })
    }
    /// Force the next output tokens of an unfinished request. They consume the
    /// ordinary output/context allowance and enter KV through the same feedback
    /// path as sampled tokens. Forced positions do not advance the sampling RNG.
    /// Validate the complete sequence before changing the request.
    pub fn force_tokens(&mut self, id: RequestId, tokens: &[U24]) -> Result<()> {
        ensure!(
            tokens
                .iter()
                .all(|token| (token.get() as usize) < self.decoder.model.vocab_size()),
            "forced token outside model vocabulary"
        );
        let request = self
            .queue
            .iter_mut()
            .find(|request| request.id == id)
            .or_else(|| {
                self.lanes
                    .iter_mut()
                    .filter_map(Slot::request_mut)
                    .find(|request| request.id == id)
            })
            .context("forced tokens require an unfinished request")?;
        ensure!(request.forced.is_empty(), "a forced sequence is already pending");
        ensure!(
            tokens.len() <= request.remaining as usize,
            "forced sequence exceeds remaining output tokens"
        );
        request.forced.extend(tokens.iter().copied());
        Ok(())
    }
    /// Keep an unfinished request to one token a step. A caller that decides
    /// after each token whether to force the next ones needs that: a drafted
    /// round emits several tokens before the caller sees the first of them.
    pub fn single_steps(&mut self, id: RequestId) -> Result<()> {
        self.queue
            .iter_mut()
            .find(|request| request.id == id)
            .or_else(|| {
                self.lanes
                    .iter_mut()
                    .filter_map(Slot::request_mut)
                    .find(|request| request.id == id)
            })
            .context("single steps require an unfinished request")?
            .single = true;
        Ok(())
    }
    fn release_lane(&mut self, lane: usize) {
        let id = self.lanes[lane].id();
        self.maintenance.release(lane);
        self.decoder.reset(lane as u32).expect("batcher lane is valid");
        self.lanes[lane] = Slot::Vacant;
        self.admitted.retain(|event| Some(event.request) != id);
    }
    pub fn cancel(&mut self, id: RequestId) -> bool {
        if let Some(index) = self.queue.iter().position(|request| request.id == id) {
            self.dequeue(index);
            log::debug!("generation_cancelled request={} stage=queued", id.0);
            return true;
        }
        if let Some(lane) = self.lanes.iter().position(|slot| slot.id() == Some(id)) {
            self.release_lane(lane);
            log::debug!("generation_cancelled request={} lane={lane}", id.0);
            return true;
        }
        false
    }
    async fn capture_checkpoints(&mut self) -> Result<()> {
        for lane in 0..self.lanes.len() {
            let Some(request) = self.lanes[lane].request() else {
                continue;
            };
            if request.checkpoint != Some(request.consumed) || !self.decoder.lanes[lane].resident {
                continue;
            }
            // Publication follows a complete download. A dropped future leaves
            // the boundary pending and committed device state available to retry.
            self.decoder.capture_checkpoint(lane as u32).await?;
            self.lanes[lane].request_mut().unwrap().checkpoint = None;
        }
        Ok(())
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "generation.step"))]
    pub async fn step(&mut self) -> Result<GenerationStep> {
        self.maintenance.resume();
        if self.pending.is_none() {
            loop {
                self.collect_jobs().await?;
                while !self.queue.is_empty() {
                    let lane = self
                        .lanes
                        .iter()
                        .enumerate()
                        .position(|(lane, slot)| matches!(slot, Slot::Vacant) && self.decoder.lanes[lane].available())
                        .or_else(|| self.oldest_retained(None));
                    let Some(lane) = lane else {
                        break;
                    };
                    if matches!(self.lanes[lane], Slot::Retained(_)) {
                        self.evict_retained(lane);
                    }
                    let request = self.queue.front().unwrap();
                    // KV alone cannot recover logits for a completely cached prompt.
                    // Acquire reusable pages before reclaiming other retained lanes.
                    let reused_before = self.decoder.reused_tokens;
                    let mut consumed = if request.prepared.is_none() {
                        self.decoder
                            .reuse_prefix(lane as u32, &request.prompt[..request.prompt.len() - 1])?
                            as usize
                    } else {
                        0
                    };
                    let backing_headroom = self.continuation_headroom(request.host_capacity_bytes, None);
                    if backing_headroom.is_some() && self.decoder.pool.available() < self.host_promises() {
                        self.decoder.reset(lane as u32)?;
                        self.decoder.reused_tokens = reused_before;
                        consumed = 0;
                    }
                    let (future, tail) = self.full_promises();
                    let future = future + request.final_blocks as usize - self.decoder.history_blocks(consumed);
                    let tail = tail.max(usize::from(request.needs_tail));
                    if backing_headroom.is_none() && !self.reclaim_for(future, tail, lane) {
                        self.decoder.reset(lane as u32)?;
                        self.decoder.reused_tokens = reused_before;
                        self.pressure_waits += 1;
                        // Earlier admitted requests own enough growth capacity to
                        // finish. Keep FIFO order and run them before retrying.
                        break;
                    }
                    // Disk restore allocates one private page per block it saves
                    // in future growth. Unlike shared pages, it cannot help admission.
                    let request = self.queue.front().unwrap();
                    if consumed == 0 && request.prepared.is_none() && self.decoder.host.is_disk() {
                        let reserve = self.host_promises() + 1 + usize::from(request.needs_tail);
                        consumed = self
                            .decoder
                            .reuse_disk_prefix(
                                lane as u32,
                                &request.prompt[..request.prompt.len() - 1],
                                reserve,
                                backing_headroom,
                            )
                            .await?;
                    }
                    let mut request = self.dequeue(0);
                    request.consumed = consumed;
                    self.admitted.push(Admission {
                        request: request.id,
                        lane: lane as u32,
                        cached_tokens: request.consumed as u32,
                    });
                    log::debug!(
                        "generation_admitted request={} lane={lane} prompt_tokens={} cached_tokens={}",
                        request.id.0,
                        request.prompt.len(),
                        request.consumed
                    );
                    self.lanes[lane] = Slot::Running(Box::new(request));
                    self.maintenance.admit(lane);
                }
                // Rotate bounded quanta across lanes. Demand includes any restore
                // and provisional tail; copies cannot borrow future deduplication.
                if let Err(error) = self.prepare_host_focus().await {
                    if matches!(
                        error.downcast_ref::<CapacityError>(),
                        Some(CapacityError::BackingBudget { .. } | CapacityError::BackingFiles { .. })
                    ) && let Some(lane) = self.focus_lane()
                        && let Some(request) = self.lanes[lane].id()
                    {
                        self.release_lane(lane);
                        return Ok(GenerationStep {
                            admitted: std::mem::take(&mut self.admitted),
                            failed: vec![(request, error)],
                            ..Default::default()
                        });
                    }
                    return Err(error);
                }
                let drafting = self.drafted_lane()?;
                let focus = self.focus_lane();
                let mut protected = self.host_promises();
                let mut available = self.decoder.pool.available();
                let mut remaining = self.limits.max_batch_tokens;
                let mut selected = Vec::<(usize, usize)>::new();
                let mut feedback_only = true;
                let order = focus
                    .into_iter()
                    .chain(
                        (0..self.lanes.len())
                            .map(|offset| (self.next_lane + offset) % self.lanes.len())
                            .filter(|lane| Some(*lane) != focus),
                    )
                    .collect::<Vec<_>>();
                for lane in order {
                    if remaining == 0 {
                        break;
                    }
                    let Some(request) = self.lanes[lane].request() else {
                        continue;
                    };
                    if !self.decoder.lanes[lane].available()
                        || (self.host_mode() && (!self.decoder.lanes[lane].resident || self.parking(lane)))
                    {
                        continue;
                    }
                    let prefill = request.consumed < request.prompt.len();
                    let mut count = if prefill {
                        let end = request
                            .consumed
                            .saturating_add(self.chunk_size.get())
                            .min(request.prompt.len());
                        request
                            .checkpoint
                            .filter(|&boundary| boundary > request.consumed)
                            .map_or(end, |boundary| end.min(boundary))
                            - request.consumed
                    } else {
                        // A drafted round appends the next token and every proposal.
                        1 + drafting
                            .filter(|drafted| drafted.0 == lane)
                            .map_or(0, |drafted| drafted.1)
                    }
                    .min(remaining);
                    let state = &self.decoder.lanes[lane];
                    let position = state.tokens.len();
                    let free = if Some(lane) == focus {
                        if protected > available {
                            continue;
                        }
                        count = count.min(self.focus_end().unwrap() - position);
                        available
                    } else {
                        available.saturating_sub(protected)
                    };
                    let restore = if state.resident {
                        0
                    } else {
                        self.decoder.history_blocks(position)
                    };
                    let demand = |count| restore + self.decoder.append_pages(position, count);
                    // Find the largest fitting token quantum, without scanning KV.
                    let (mut low, mut high) = (0, count);
                    while low < high {
                        let mid = low + (high - low).div_ceil(2);
                        if demand(mid) <= free {
                            low = mid;
                        } else {
                            high = mid - 1;
                        }
                    }
                    if low == 0 {
                        continue;
                    }
                    available -= demand(low);
                    if Some(lane) == focus {
                        let end = self.focus_end().unwrap();
                        protected = if position + low < end {
                            self.decoder.history_blocks(end) - self.decoder.history_blocks(position + low)
                                + self.decoder.tail_reserve(end)
                        } else {
                            0
                        };
                    }
                    remaining -= low;
                    feedback_only &= !prefill;
                    selected.push((lane, low));
                }
                if selected.is_empty() {
                    if self.decoder.lanes.iter().any(|lane| lane.restoring.strong_count() != 0)
                        || self.decoder.cache.storage().transfer_jobs() != 0
                    {
                        self.pressure_waits += 1;
                        self.wait_jobs().await?;
                        continue;
                    }
                    ensure!(
                        self.lanes.iter().all(|slot| slot.request().is_none()) && self.queue.is_empty(),
                        "admitted generation has no feasible progress step"
                    );
                    return Ok(GenerationStep::default());
                }
                for &(lane, _) in &selected {
                    self.decoder.restore(lane as u32).await?;
                }
                self.start_optional().await?;
                self.capture_checkpoints().await?;
                if let Some((drafted, _)) = drafting
                    && let [(lane, rows)] = selected[..]
                    && lane == drafted
                {
                    if let Some(result) = self.step_drafted(lane, rows - 1).await? {
                        return Ok(result);
                    }
                    selected[0].1 = 1;
                }
                let inputs = selected
                    .iter()
                    .map(|&(lane, count)| {
                        let request = self.lanes[lane].request().unwrap();
                        let tokens = if request.consumed < request.prompt.len() {
                            &request.prompt[request.consumed..request.consumed + count]
                        } else {
                            std::slice::from_ref(request.next.as_ref().expect("completed prefill has a next token"))
                        };
                        LaneInput {
                            lane: lane as u32,
                            tokens,
                        }
                    })
                    .collect::<Vec<_>>();
                let append = if feedback_only && inputs.len() == 1 {
                    Append::Generated
                } else {
                    Append::Supplied(crate::Logits::Last, None::<fn(M::Observation, &Tensor)>)
                };
                let prepared = inputs
                    .iter()
                    .map(|input| self.lanes[input.lane as usize].request().unwrap().prepared.as_ref())
                    .collect::<Vec<_>>();
                let roles = |index: usize| {
                    let request = self.lanes[inputs[index].lane as usize].request().unwrap();
                    if request.consumed == request.prompt.len() {
                        super::workload::WorkloadRole::Generated
                    } else {
                        super::workload::WorkloadRole::Supplied
                    }
                };
                let logits = self
                    .decoder
                    .append_inner(&inputs, &prepared, append, super::workload::Traffic::Scheduled(&roles))
                    .await?;
                self.next_lane = (selected.last().unwrap().0 + 1) % self.lanes.len();
                let consumed = inputs
                    .iter()
                    .map(|input| (input.lane, input.tokens.len()))
                    .collect::<Vec<_>>();
                let processed_tokens = consumed.iter().map(|&(_, count)| count).sum();
                let mut ready = Vec::new();
                for (row, (lane, count)) in consumed.into_iter().enumerate() {
                    self.maintenance.served(lane as usize);
                    let request = self.lanes[lane as usize].request_mut().unwrap();
                    request.consumed = (request.consumed + count).min(request.prompt.len());
                    request.next = None;
                    if request.consumed == request.prompt.len() {
                        ready.push((row, lane, request.id));
                    }
                }
                self.pending = Some(Pending {
                    logits,
                    ready,
                    processed_tokens,
                });
                break;
            }
        }
        self.capture_checkpoints().await?;
        let readback = self.readback(self.pending.as_ref().unwrap());
        #[cfg(feature = "fastrace")]
        let readback = readback.in_span(fastrace::Span::enter_with_local_parent("generation.readback"));
        let (indices, logits) = readback.await?;
        let indices = indices.as_ref().map(Tensor::as_slice::<u32>).transpose()?;
        let logits = logits.as_ref().map(Tensor::as_slice::<f64>).transpose()?;
        let vocab = self.decoder.model().vocab_size();
        // Finish every fallible readback before consuming pending logits or advancing a cursor.
        let pending = self.pending.take().unwrap();
        let mut result = GenerationStep {
            admitted: std::mem::take(&mut self.admitted),
            processed_tokens: pending.processed_tokens,
            ..Default::default()
        };
        for (row, lane, id) in pending.ready {
            let Some(request) = self.lanes[lane as usize].request_mut().filter(|r| r.id == id) else {
                continue;
            };
            let index = if let Some(token) = request.forced.pop_front() {
                token.get()
            } else if let Some(sampler) = &mut request.sampler {
                let start = row * vocab;
                match sampler.select(&logits.as_ref().unwrap()[start..start + vocab]) {
                    Ok(index) => index,
                    Err(error) => {
                        self.release_lane(lane as usize);
                        result.failed.push((id, error));
                        continue;
                    }
                }
            } else {
                indices.as_ref().unwrap()[row]
            };
            let token = U24::checked(index).expect("logit index fits the checked decoder vocabulary");
            request.remaining -= 1;
            request.emitted += 1;
            let finish = if self.eos_tokens.contains(&token) {
                Some(FinishReason::Eos)
            } else if request.remaining == 0 {
                Some(FinishReason::TokenLimit)
            } else if self.decoder.info(lane)?.seq_len == self.decoder.config.max_seq_len {
                Some(FinishReason::ContextLimit)
            } else {
                None
            };
            result.tokens.push(GeneratedToken {
                request: id,
                token,
                finish,
            });
            if finish.is_some() {
                if let Some(context) = request.context {
                    self.lanes[lane as usize] = Slot::Retained(Retained { request: id, context });
                    self.maintenance.complete(lane as usize);
                } else {
                    self.release_lane(lane as usize);
                }
                log::debug!("generation_finished request={} lane={lane} reason={finish:?}", id.0);
            } else {
                request.next = Some(token);
            }
        }
        log::trace!(
            "generation_step processed_tokens={} emitted_tokens={} admitted={} queued={}",
            result.processed_tokens,
            result.tokens.len(),
            result.admitted.len(),
            self.queue.len()
        );
        Ok(result)
    }

    /// The one running request when it may advance by drafted rounds, and the
    /// proposals a round asks its drafter for: a lone stream on a device-resident
    /// cache that decodes text greedily and is not held to single steps. Other
    /// lanes advance in a batch, which already shares each forward.
    fn drafted_lane(&self) -> Result<Option<(usize, usize)>> {
        let capacity = self.decoder.model().draft_capacity();
        if capacity == 0 || self.host_mode() || !self.decoder.cache.storage().supports_drafted_prefix() {
            return Ok(None);
        }
        let mut running = self
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(lane, slot)| Some((lane, slot.request()?)));
        let (Some((lane, request)), None) = (running.next(), running.next()) else {
            return Ok(None);
        };
        if request.consumed < request.prompt.len()
            || request.single
            || request.sampler.is_some()
            || request.prepared.is_some()
        {
            return Ok(None);
        }
        let room = (self.decoder.config.max_seq_len - self.decoder.info(lane as u32)?.seq_len) as usize;
        Ok(Some((lane, capacity.min(room.saturating_sub(1)))))
    }
    /// Advance `lane` by a drafted round of up to `count` proposals. The round
    /// emits what single steps would: the token that follows the pending one,
    /// then one more after every proposal that equalled the token before it. A
    /// forced token takes the place of the model's choice. `None` leaves the lane
    /// to an ordinary step.
    async fn step_drafted(&mut self, lane: usize, count: usize) -> Result<Option<GenerationStep>> {
        let request = self.lanes[lane].request().unwrap();
        let next = request.next.expect("completed prefill has a next token");
        let id = request.id;
        let remaining = request.remaining as usize;
        let forced = request.forced.iter().copied().collect::<Vec<_>>();
        let room = (self.decoder.config.max_seq_len - self.decoder.info(lane as u32)?.seq_len) as usize;
        let eos = &self.eos_tokens;
        let mut emitted = Vec::new();
        let mut finish = None;
        let mut rows = 0;
        let drafted = self
            .decoder
            .append_drafted(lane as u32, next, count, |drafts, choices| {
                rows = choices.len();
                for (row, &choice) in choices.iter().enumerate() {
                    let token = forced.get(row).copied().unwrap_or_else(|| {
                        U24::checked(choice).expect("logit index fits the checked decoder vocabulary")
                    });
                    emitted.push(token);
                    finish = if eos.contains(&token) {
                        Some(FinishReason::Eos)
                    } else if emitted.len() == remaining {
                        Some(FinishReason::TokenLimit)
                    } else if emitted.len() == room {
                        Some(FinishReason::ContextLimit)
                    } else {
                        None
                    };
                    if finish.is_some() || drafts.get(row) != Some(&token) {
                        break;
                    }
                }
                emitted.len()
            })
            .await?;
        if !drafted {
            return Ok(None);
        }
        // The round is committed: nothing below may fail or wait.
        self.next_lane = (lane + 1) % self.lanes.len();
        self.maintenance.served(lane);
        let mut result = GenerationStep {
            admitted: std::mem::take(&mut self.admitted),
            processed_tokens: rows,
            ..Default::default()
        };
        let last = emitted.len() - 1;
        for (index, &token) in emitted.iter().enumerate() {
            result.tokens.push(GeneratedToken {
                request: id,
                token,
                finish: finish.filter(|_| index == last),
            });
        }
        let request = self.lanes[lane].request_mut().unwrap();
        request.forced.drain(..emitted.len().min(forced.len()));
        request.remaining -= emitted.len() as u32;
        request.emitted += emitted.len() as u32;
        if finish.is_some() {
            if let Some(context) = request.context {
                self.lanes[lane] = Slot::Retained(Retained { request: id, context });
                self.maintenance.complete(lane);
            } else {
                self.release_lane(lane);
            }
            log::debug!("generation_finished request={} lane={lane} reason={finish:?}", id.0);
        } else {
            request.next = Some(emitted[last]);
        }
        Ok(Some(result))
    }

    async fn readback(&self, pending: &Pending) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let mut ready = pending.ready.iter().filter_map(|&(_, lane, id)| {
            let request = self.lanes[lane as usize].request().filter(|r| r.id == id)?;
            Some(&request.sampler)
        });
        // Preserve strict device argmax, including for greedy lanes in a mixed batch.
        let indices = if ready.clone().any(Option::is_none) {
            Some(
                extreme_index_on_owner(&pending.logits, 1, Extremum::Max, true)
                    .await?
                    .to_device(&Device::Cpu)
                    .await?,
            )
        } else {
            None
        };
        let logits = if ready.any(Option::is_some) {
            Some(
                pending
                    .logits
                    .to_device(&Device::Cpu)
                    .await?
                    .to_dtype(DType::F64)
                    .await?
                    .contiguous()
                    .await?,
            )
        } else {
            None
        };
        Ok((indices, logits))
    }
}

#[cfg(test)]
#[path = "generation_capacity_tests.rs"]
mod capacity_tests;

#[cfg(all(test, any(feature = "cuda", feature = "hip")))]
#[path = "generation_native_tests.rs"]
mod native_host_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Logits,
        decoder::{
            CacheLayout,
            CacheState,
            DecoderStep,
            HistoryId,
            LaneResidency,
            LaneStorage,
            ModelTuning,
            RecurrentId,
            StateSpec,
            StateTensor,
            TokenLane,
            TokenWorkload,
            workload::WorkloadRoute,
        },
    };

    #[derive(Default)]
    struct StridedLogits {
        feedback_count: std::cell::Cell<usize>,
        tuning_calls: std::cell::RefCell<Vec<(WorkloadRoute, Vec<TokenLane>)>>,
    }
    impl TokenModel for StridedLogits {
        type Cache = LaneStorage;
        type Observation = ();
        fn tuning(&self, workload: &TokenWorkload<'_>) -> ModelTuning<'_> {
            self.tuning_calls
                .borrow_mut()
                .push((workload.route, workload.lanes().collect()));
            ModelTuning::Automatic
        }
        fn vocab_size(&self) -> usize {
            3
        }
        fn max_seq_len(&self) -> usize {
            8
        }
        fn eos_token(&self) -> Option<U24> {
            None
        }
        async fn allocate_cache(&self, layout: CacheLayout) -> Result<LaneStorage> {
            LaneStorage::new(layout, StateSpec::default()).await
        }
        async fn forward_batch(
            &self,
            _: &mut LaneStorage,
            step: &DecoderStep<'_>,
            output: Logits,
            _: Option<impl FnMut((), &Tensor)>,
        ) -> Result<Tensor> {
            assert_eq!(output, Logits::Last);
            let mut values = Vec::new();
            for token in 0..self.vocab_size() {
                for lane in step.lanes {
                    let preferred = lane.tokens.last().unwrap().get();
                    values.push(if preferred != 0 && token == preferred as usize {
                        0.
                    } else {
                        f64::NEG_INFINITY
                    });
                }
            }
            Tensor::from_vec(values, &[self.vocab_size(), step.lanes.len()])?.transpose(-2, -1)
        }
        async fn forward_generated_token(&self, cache: &mut LaneStorage, step: &DecoderStep<'_>) -> Result<Tensor> {
            self.feedback_count.set(self.feedback_count.get() + 1);
            self.forward_batch(cache, step, Logits::Last, None::<fn((), &Tensor)>)
                .await
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct ContextCall {
        position: u32,
        tokens: Vec<U24>,
        condition: Option<u32>,
    }
    #[derive(Default)]
    struct ContextModel {
        eos: Option<U24>,
        calls: std::cell::RefCell<Vec<ContextCall>>,
        fail_forward: std::cell::Cell<bool>,
    }
    impl TokenModel for ContextModel {
        type Cache = LaneStorage;
        type Observation = ();
        fn vocab_size(&self) -> usize {
            7
        }
        fn max_seq_len(&self) -> usize {
            32
        }
        fn eos_token(&self) -> Option<U24> {
            self.eos
        }
        fn validate_prompt(&self, prompt: &crate::PreparedPrompt) -> Result<()> {
            ensure!(*prompt.context::<u32>()? < 7, "invalid condition");
            Ok(())
        }
        async fn allocate_cache(&self, layout: CacheLayout) -> Result<LaneStorage> {
            LaneStorage::new(layout, StateSpec::default()).await
        }
        async fn forward_batch(
            &self,
            _: &mut LaneStorage,
            step: &DecoderStep<'_>,
            output: Logits,
            _: Option<impl FnMut((), &Tensor)>,
        ) -> Result<Tensor> {
            ensure!(!self.fail_forward.get(), "injected model failure");
            assert_eq!(output, Logits::Last);
            let mut logits = vec![0f32; step.lanes.len() * self.vocab_size()];
            for (index, lane) in step.lanes.iter().enumerate() {
                let condition = lane
                    .prepared
                    .map(|prompt| prompt.context::<u32>().copied())
                    .transpose()?;
                self.calls.borrow_mut().push(ContextCall {
                    position: lane.position,
                    tokens: lane.tokens.to_vec(),
                    condition,
                });
                logits[index * self.vocab_size() + condition.unwrap_or(4) as usize] = 1.;
            }
            Tensor::from_vec(logits, &[step.lanes.len(), self.vocab_size()])
        }
    }
    async fn context_prompt(condition: u32) -> Result<crate::PreparedPrompt> {
        let image = crate::ImageFeatures::new(
            1,
            Tensor::from_vec(vec![clumsy_nn::BF16::from_f32(condition as f32); 2], &[2, 1])?,
        )
        .await?;
        crate::PreparedPrompt::new(
            [1, 7, 7, 2].into_iter().map(U24::new).collect(),
            vec![image],
            7,
            7,
            1,
            condition,
        )
    }
    fn context_config(lanes: u32) -> DecoderConfig {
        DecoderConfig {
            lane_count: lanes,
            max_seq_len: 32,
            cache_mode: super::super::CacheMode::Host,
            ..Default::default()
        }
    }

    #[clumsy_compute_macros::test]
    async fn forced_suffix_preserves_rng_feedback_and_retained_context() -> Result<()> {
        let model = ContextModel::default();
        let reference = ContextModel::default();
        let mut controlled = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        let mut ordinary = ContinuousBatcher::new(&reference, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        let sampling = Sampling::new(0.8, 1., Some(42))?;
        let (id, context) = controlled.submit_retained(vec![U24::new(1)], 5, sampling)?;
        ordinary.submit_with_sampling(vec![U24::new(1)], 3, sampling)?;
        controlled.force_tokens(id, &[U24::new(2), U24::new(3)])?;
        assert!(controlled.force_tokens(id, &[U24::new(9)]).is_err());
        assert!(controlled.force_tokens(id, &[U24::new(4)]).is_err());
        let mut actual = Vec::new();
        while !controlled.is_idle() {
            actual.extend(controlled.step().await?.tokens.into_iter().map(|token| token.token));
        }
        let mut expected = Vec::new();
        while !ordinary.is_idle() {
            expected.extend(ordinary.step().await?.tokens.into_iter().map(|token| token.token));
        }
        assert_eq!(&actual[..2], &[U24::new(2), U24::new(3)]);
        assert_eq!(&actual[2..], expected, "forced positions must not advance Philox");
        assert_eq!(model.calls.borrow()[1].tokens, vec![U24::new(2)]);
        assert_eq!(model.calls.borrow()[2].tokens, vec![U24::new(3)]);
        assert_eq!(
            controlled.decoder.lanes[0].tokens,
            [vec![U24::new(1)], actual[..4].to_vec()].concat()
        );
        assert!(controlled.force_tokens(id, &[U24::new(1)]).is_err());
        assert!(controlled.release_context(context));
        let id = controlled.submit(vec![U24::new(1)], 2)?;
        assert!(controlled.force_tokens(id, &[U24::new(1); 3]).is_err());
        controlled.force_tokens(id, &[U24::new(2), U24::new(3)])?;
        assert_eq!(controlled.step().await?.tokens[0].finish, None);
        assert_eq!(
            controlled.step().await?.tokens[0].finish,
            Some(FinishReason::TokenLimit)
        );
        let id = controlled.submit(vec![U24::new(1)], 2)?;
        controlled.force_tokens(id, &[U24::new(2)])?;
        assert!(controlled.cancel(id));
        controlled.submit(vec![U24::new(1)], 1)?;
        assert_eq!(controlled.step().await?.tokens[0].token, U24::new(4));
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn forced_suffix_preserves_prepared_image_condition() -> Result<()> {
        let model = ContextModel::default();
        let mut batcher = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        let (id, _) = batcher.submit_retained_prepared(context_prompt(2).await?, 3, Sampling::default())?;
        let first = batcher.step().await?;
        assert_eq!(first.tokens[0].token, U24::new(2));
        batcher.force_tokens(id, &[U24::new(3)])?;
        assert_eq!(batcher.step().await?.tokens[0].token, U24::new(3));
        assert_eq!(batcher.step().await?.tokens[0].token, U24::new(2));
        assert!(model.calls.borrow().iter().all(|call| call.condition == Some(2)));
        assert_eq!(model.calls.borrow().last().unwrap().tokens, vec![U24::new(3)]);
        Ok(())
    }

    #[derive(Default)]
    struct CheckpointModel {
        namespace: super::super::CacheNamespace,
        pause: std::cell::Cell<bool>,
        paused: std::cell::Cell<bool>,
    }
    struct CheckpointCache {
        storage: LaneStorage,
        history: HistoryId,
        recurrent: RecurrentId,
    }
    impl CacheState for CheckpointCache {
        fn storage(&self) -> &LaneStorage {
            &self.storage
        }
        fn storage_mut(&mut self) -> &mut LaneStorage {
            &mut self.storage
        }
    }
    impl TokenModel for CheckpointModel {
        fn cache_namespace(&self) -> Option<super::super::CacheNamespace> {
            Some(self.namespace.clone())
        }
        type Cache = CheckpointCache;
        type Observation = ();
        fn vocab_size(&self) -> usize {
            8
        }
        fn max_seq_len(&self) -> usize {
            32
        }
        fn eos_token(&self) -> Option<U24> {
            None
        }
        fn validate_prompt(&self, prompt: &crate::PreparedPrompt) -> Result<()> {
            ensure!(*prompt.context::<u32>()? < 7, "invalid condition");
            Ok(())
        }
        async fn allocate_cache(&self, layout: CacheLayout) -> Result<CheckpointCache> {
            let mut spec = StateSpec::default();
            let history = spec.history(Device::Cpu, 1, 16, Some(2));
            let recurrent = spec.recurrent(vec![StateTensor {
                dims: vec![2],
                dtype: DType::F32,
                device: Device::Cpu,
            }]);
            Ok(CheckpointCache {
                storage: LaneStorage::new(layout, spec).await?,
                history,
                recurrent,
            })
        }
        async fn forward_batch(
            &self,
            cache: &mut CheckpointCache,
            step: &DecoderStep<'_>,
            output: Logits,
            _: Option<impl FnMut((), &Tensor)>,
        ) -> Result<Tensor> {
            assert_eq!(output, Logits::Last);
            let mut logits = vec![0f32; step.lanes.len() * self.vocab_size()];
            for (index, lane) in step.lanes.iter().enumerate() {
                let condition = lane
                    .prepared
                    .map(|prompt| prompt.context::<u32>().copied())
                    .transpose()?
                    .unwrap_or(0);
                let old = cache.storage.recurrent(cache.recurrent, lane.lane as usize)?;
                let (mut rolling, mut sum) = if let Some(old) = old {
                    let old = old[0].as_slice::<f32>()?;
                    (old[0] as u32, old[1] as u32)
                } else {
                    (condition, 0)
                };
                let mut window = VecDeque::new();
                if lane.position > 0 {
                    let end = lane.position as usize;
                    let start = cache.storage.history_start(cache.history, end);
                    let [_, values] = cache.storage.history(cache.history, lane.blocks, start, end).await?;
                    window.extend(
                        values
                            .as_slice::<clumsy_nn::BF16>()?
                            .as_chunks::<16>()
                            .0
                            .iter()
                            .map(|row| row[0].to_f32() as u32),
                    );
                }
                let mut keys = Vec::new();
                let mut values = Vec::new();
                for token in lane.tokens {
                    let value = token.get() + condition;
                    rolling = (rolling * 3 + value) % 97;
                    sum += value;
                    window.push_back(value);
                    if window.len() > 2 {
                        window.pop_front();
                    }
                    keys.extend(std::iter::repeat_n(clumsy_nn::BF16::from_f32(token.get() as f32), 16));
                    values.extend(std::iter::repeat_n(clumsy_nn::BF16::from_f32(value as f32), 16));
                }
                let shape = [lane.tokens.len(), 1, 16];
                let key = Tensor::from_vec(keys, &shape)?;
                let value = Tensor::from_vec(values, &shape)?;
                cache
                    .storage
                    .write_history(cache.history, lane.blocks, lane.position as usize, [&key, &value])
                    .await?;
                cache
                    .storage
                    .stage_recurrent(
                        cache.recurrent,
                        lane.lane as usize,
                        &[Tensor::from_vec(vec![rolling as f32, sum as f32], &[2])?],
                    )
                    .await?;
                if self.pause.get() {
                    self.paused.set(true);
                    std::future::pending::<()>().await;
                }
                let preferred = (rolling + sum + window.iter().sum::<u32>()) % 7;
                logits[index * self.vocab_size() + preferred as usize] = 1.;
            }
            Tensor::from_vec(logits, &[step.lanes.len(), self.vocab_size()])
        }
    }
    async fn checkpoint_prompt(condition: u32, tokens: Vec<U24>) -> Result<crate::PreparedPrompt> {
        let image = crate::ImageFeatures::new(
            1,
            Tensor::from_vec(vec![clumsy_nn::BF16::from_f32(condition as f32); 2], &[2, 1])?,
        )
        .await?;
        crate::PreparedPrompt::new(tokens, vec![image], 7, 8, 1, condition)
    }
    async fn finish_checkpoint_turn(
        batcher: &mut ContinuousBatcher<'_, CheckpointModel>,
    ) -> Result<(Vec<U24>, Vec<(RequestId, u32)>, usize)> {
        let mut tokens = Vec::new();
        let mut cached = Vec::new();
        let mut processed = 0;
        for _ in 0..64 {
            if batcher.is_idle() {
                return Ok((tokens, cached, processed));
            }
            let step = batcher.step().await?;
            ensure!(
                step.failed.is_empty(),
                "checkpoint generation failed: {:?}",
                step.failed
            );
            tokens.extend(step.tokens.into_iter().map(|token| token.token));
            cached.extend(
                step.admitted
                    .into_iter()
                    .map(|event| (event.request, event.cached_tokens)),
            );
            processed += step.processed_tokens;
        }
        anyhow::bail!("checkpoint generation did not finish")
    }
    async fn checkpoint_state(
        batcher: &ContinuousBatcher<'_, CheckpointModel>,
        lane: u32,
    ) -> Result<(Vec<f32>, Vec<clumsy_nn::BF16>, Vec<clumsy_nn::BF16>)> {
        let decoder = batcher.decoder();
        let cache = decoder.cache();
        let recurrent = cache.storage.recurrent(cache.recurrent, lane as usize)?.unwrap();
        let end = decoder.info(lane)?.seq_len as usize;
        let start = cache.storage.history_start(cache.history, end);
        let [key, value] = cache
            .storage
            .history(cache.history, decoder.block_table(lane)?, start, end)
            .await?;
        Ok((
            recurrent[0].as_slice::<f32>()?.to_vec(),
            key.as_slice::<clumsy_nn::BF16>()?.to_vec(),
            value.as_slice::<clumsy_nn::BF16>()?.to_vec(),
        ))
    }

    #[clumsy_compute_macros::test]
    async fn host_live_hybrid_parking_preserves_recurrence_window_rng_and_forced_cursor() -> Result<()> {
        async fn run(
            pages: u64,
        ) -> Result<(
            Vec<Vec<U24>>,
            Vec<(Vec<f32>, Vec<clumsy_nn::BF16>, Vec<clumsy_nn::BF16>)>,
            u64,
        )> {
            let model = CheckpointModel::default();
            let mut batcher = ContinuousBatcher::new(
                &model,
                DecoderConfig {
                    block_size: 2,
                    max_cache_bytes: pages * 128 + 32,
                    max_host_bytes: crate::decoder::CacheBudget::Bytes(512),
                    ..context_config(2)
                },
                NonZeroUsize::new(2).unwrap(),
            )
            .await?;
            assert_eq!(batcher.decoder.usage().capacity_blocks as u64, pages);
            batcher.set_limits(GenerationLimits {
                max_batch_tokens: 2,
                ..Default::default()
            })?;
            let sampling = Sampling::new(0.7, 1., Some(42))?;
            let ids = [
                batcher
                    .submit_retained_prepared(
                        checkpoint_prompt(2, [1, 7, 7, 2].map(U24::new).to_vec()).await?,
                        5,
                        sampling,
                    )?
                    .0,
                batcher
                    .submit_retained_prepared(
                        checkpoint_prompt(3, [2, 7, 7, 3].map(U24::new).to_vec()).await?,
                        5,
                        sampling,
                    )?
                    .0,
            ];
            batcher.force_tokens(ids[0], &[U24::new(5), U24::new(6)])?;
            batcher.force_tokens(ids[1], &[U24::new(4), U24::new(1)])?;
            let mut output = vec![Vec::new(), Vec::new()];
            for _ in 0..32 {
                if batcher.is_idle() {
                    break;
                }
                let step = batcher.step().await?;
                assert!(step.failed.is_empty());
                for event in step.tokens {
                    output[usize::from(event.request == ids[1])].push(event.token);
                }
            }
            assert!(batcher.is_idle());
            let parks = batcher.generation_usage().park_operations;
            batcher.quiesce().await?;
            for lane in 0..2 {
                if batcher.decoder.lanes[lane].resident {
                    batcher.decoder.offload(lane as u32).await?;
                }
            }
            let mut states = Vec::new();
            for lane in 0..2 {
                batcher.decoder.restore(lane).await?;
                states.push(checkpoint_state(&batcher, lane).await?);
                batcher.decoder.offload(lane).await?;
            }
            Ok((output, states, parks))
        }
        let resident = run(8).await?;
        let pressured = run(4).await?;
        assert_eq!(pressured.0, resident.0);
        assert_eq!(pressured.1, resident.1);
        assert!(pressured.2 > 0);
        assert_eq!(pressured.0.iter().map(Vec::len).collect::<Vec<_>>(), [5, 5]);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn host_restored_cpu_prepared_alias_keeps_its_charge_after_source_release() -> Result<()> {
        let model = CheckpointModel::default();
        let mut source = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(4).unwrap()).await?;
        let (_, original) = source.submit_retained_prepared(
            checkpoint_prompt(2, [1, 7, 7, 2].map(U24::new).to_vec()).await?,
            1,
            Sampling::default(),
        )?;
        finish_checkpoint_turn(&mut source).await?;
        let checkpoint = source.export_context(original).await?.unwrap();
        let mut target = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(4).unwrap()).await?;
        assert!(target.import_resources(&checkpoint)?.backings.is_empty());
        let restored = target.import_context(&checkpoint).await?;
        assert!(source.release_context(original));
        drop(checkpoint);
        target.backing_store().clear_unused();
        assert_eq!(target.backing_store().usage().retained_bytes, 140);
        assert!(target.release_context(restored));
        target.backing_store().clear_unused();
        assert_eq!(target.backing_store().usage().retained_bytes, 0);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn due_checkpoint_at_resume_boundary_does_not_create_a_zero_token_step() -> Result<()> {
        let model = CheckpointModel::default();
        let mut batcher = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        let (_, context) = batcher.submit_retained_prepared_with_checkpoint(
            checkpoint_prompt(2, [1, 7, 7, 2].map(U24::new).to_vec()).await?,
            3,
            1,
            Sampling::default(),
        )?;
        finish_checkpoint_turn(&mut batcher).await?;
        // Rewind and request exactly the saved boundary; restore/capture precedes the append.
        let resumed = batcher.resume_context_with_checkpoint(
            context,
            [1, 7, 7, 5].map(U24::new).to_vec(),
            3,
            1,
            Sampling::default(),
        )?;
        assert!(matches!(resumed, ResumeContext::Submitted(_)));
        assert_eq!(finish_checkpoint_turn(&mut batcher).await?.2, 1);
        // The same boundary condition on a retained resident state.
        let resumed = batcher.resume_context_with_checkpoint(
            context,
            [1, 7, 7, 5, 6].map(U24::new).to_vec(),
            4,
            1,
            Sampling::default(),
        )?;
        assert!(matches!(resumed, ResumeContext::Submitted(_)));
        assert_eq!(finish_checkpoint_turn(&mut batcher).await?.2, 1);
        let mut resident = ContinuousBatcher::new(
            &model,
            DecoderConfig {
                cache_mode: super::super::CacheMode::Resident,
                ..context_config(1)
            },
            NonZeroUsize::new(8).unwrap(),
        )
        .await?;
        resident.submit_retained_prepared_with_checkpoint(
            checkpoint_prompt(2, [1, 7, 7, 2].map(U24::new).to_vec()).await?,
            3,
            1,
            Sampling::default(),
        )?;
        finish_checkpoint_turn(&mut resident).await?;
        assert_eq!(resident.decoder.usage().host_bytes, 0);
        assert!(resident.decoder.lanes[0].checkpoint.is_none());
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn text_checkpoint_survives_live_prefill_and_rolls_forward_with_exact_state() -> Result<()> {
        let model = CheckpointModel::default();
        let config = context_config(1);
        let chunk = NonZeroUsize::new(2).unwrap();
        let sampling = Sampling::default();
        let first = [1, 2, 3, 4, 5].map(U24::new);
        let mut source = ContinuousBatcher::new(&model, config, chunk).await?;
        for invalid in [0, first.len() + 1] {
            assert!(
                source
                    .submit_retained_with_checkpoint(first.to_vec(), invalid, 2, sampling)
                    .is_err()
            );
        }
        let (id, _) = source.submit_retained_with_checkpoint(first.to_vec(), 3, 2, sampling)?;
        assert_eq!(source.step().await?.processed_tokens, 2);
        let pending = source.export_request(id, 0, &()).await?;
        drop(source);
        let mut batcher = ContinuousBatcher::new(&model, config, chunk).await?;
        let (_, context) = batcher.import_request(&pending).await?;
        let context = context.unwrap();
        drop(pending);
        finish_checkpoint_turn(&mut batcher).await?;
        let mut reference = ContinuousBatcher::new(&model, config, chunk).await?;
        let mut edited = first;
        edited[2] = U24::new(6);
        assert_eq!(
            batcher.resume_context(context, edited.to_vec(), 2, sampling)?,
            ResumeContext::Incompatible
        );

        for (prompt, cached) in [(&[1, 2, 3, 6, 5, 4][..], 3), (&[1, 2, 3, 6, 5, 1, 2], 5)] {
            let prompt = prompt.iter().copied().map(U24::new).collect::<Vec<_>>();
            let ResumeContext::Submitted(id) =
                batcher.resume_context_with_checkpoint(context, prompt.clone(), prompt.len() - 1, 2, sampling)?
            else {
                panic!("expected an exact text checkpoint");
            };
            let (actual, admissions, processed) = finish_checkpoint_turn(&mut batcher).await?;
            reference.submit_retained(prompt.clone(), 2, sampling)?;
            assert_eq!(actual, finish_checkpoint_turn(&mut reference).await?.0);
            assert_eq!(
                checkpoint_state(&batcher, 0).await?,
                checkpoint_state(&reference, 0).await?
            );
            assert_eq!(admissions, [(id, cached)]);
            assert_eq!(processed, prompt.len() - cached as usize + 1);
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn text_checkpoint_yields_to_complete_export_under_pressure() -> Result<()> {
        let model = CheckpointModel::default();
        let sampling = Sampling::default();
        let prompt = [1, 2, 3, 4].map(U24::new);
        // Two window positions and the recurrent pair fit once, not twice.
        for budget in [0, 136] {
            let config = DecoderConfig {
                max_host_bytes: crate::decoder::CacheBudget::Bytes(budget),
                ..context_config(1)
            };
            let mut batcher = ContinuousBatcher::new(&model, config, NonZeroUsize::new(8).unwrap()).await?;
            let (_, context) = batcher.submit_retained_with_checkpoint(prompt.to_vec(), 2, 1, sampling)?;
            finish_checkpoint_turn(&mut batcher).await?;
            assert_eq!(batcher.decoder().info(0)?.host_bytes, budget);
            if budget != 0 {
                let checkpoint = batcher.export_context(context).await?.unwrap();
                assert_eq!(checkpoint.tokens(), prompt);
                assert_eq!(checkpoint.host_bytes(), budget);
            }
            let changed = [1, 2, 5].map(U24::new).to_vec();
            assert_eq!(
                batcher.resume_context(context, changed, 1, sampling)?,
                ResumeContext::Incompatible
            );
            let full = prompt.into_iter().chain([U24::new(5)]).collect();
            assert!(matches!(
                batcher.resume_context(context, full, 1, sampling)?,
                ResumeContext::Submitted(_)
            ));
            assert_eq!(finish_checkpoint_turn(&mut batcher).await?.2, 1);
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn text_checkpoint_releases_disk_files_for_a_coalesced_export() -> Result<()> {
        use crate::decoder::{
            BackingStore,
            CacheMode,
            HostBackupPolicy,
            disk::tests::Fixture,
        };
        let directory = Fixture::new("text-file-pressure");
        let model = CheckpointModel::default();
        let config = DecoderConfig {
            block_size: 1,
            cache_mode: CacheMode::Disk,
            host_backup_policy: HostBackupPolicy::Pressure,
            ..context_config(1)
        };
        // Both history pages fit in one file; recurrence needs the other.
        let mut disk = directory.config(8192);
        disk.capacity_files = 2;
        let tokens = [1, 2].map(U24::new);
        {
            let mut batcher = ContinuousBatcher::new(&model, config, NonZeroUsize::new(8).unwrap()).await?;
            batcher.set_backing_store(BackingStore::disk(disk.clone()).await?)?;
            let (_, context) = batcher.submit_retained_with_checkpoint(tokens.to_vec(), 1, 1, Sampling::default())?;
            finish_checkpoint_turn(&mut batcher).await?;
            let complete = batcher.export_context(context).await?.unwrap();
            assert_eq!(complete.tokens(), tokens);
        }
        let reopened = BackingStore::disk(disk).await?;
        assert_eq!(reopened.lookup_disk(&tokens).unwrap().manifest().end(), tokens.len());
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn text_checkpoint_on_parked_request_yields_to_live_generation() -> Result<()> {
        let model = CheckpointModel::default();
        let config = DecoderConfig {
            block_size: 2,
            max_cache_bytes: 3 * 128 + 32,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(2 * 136),
            ..context_config(2)
        };
        let mut batcher = ContinuousBatcher::new(&model, config, NonZeroUsize::new(2).unwrap()).await?;
        batcher.set_limits(GenerationLimits {
            max_batch_tokens: 2,
            ..Default::default()
        })?;
        let sampling = Sampling::default();
        batcher.submit_retained_with_checkpoint([1, 2, 3, 4].map(U24::new).to_vec(), 2, 2, sampling)?;
        batcher.submit_retained([4, 3, 2, 1].map(U24::new).to_vec(), 2, sampling)?;
        let (output, _, _) = finish_checkpoint_turn(&mut batcher).await?;
        assert_eq!(output.len(), 4);
        assert!(batcher.generation_usage().park_operations > 0);
        assert!(batcher.backing_store().usage().peak_bytes <= 2 * 136);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn text_checkpoint_keeps_complete_disk_restart_eligible() -> Result<()> {
        use crate::decoder::{
            BackingStore,
            CacheMode,
            HostBackupPolicy,
            disk::tests::Fixture,
        };
        let directory = Fixture::new("text-anchor");
        let model = CheckpointModel::default();
        let config = DecoderConfig {
            cache_mode: CacheMode::Disk,
            host_backup_policy: HostBackupPolicy::Pressure,
            ..context_config(1)
        };
        let tokens = [1, 2, 3, 4, 5].map(U24::new);
        {
            let mut batcher = ContinuousBatcher::new(&model, config, NonZeroUsize::new(8).unwrap()).await?;
            batcher.set_backing_store(BackingStore::disk(directory.config(8192)).await?)?;
            let (_, context) = batcher.submit_retained_with_checkpoint(tokens.to_vec(), 3, 1, Sampling::default())?;
            finish_checkpoint_turn(&mut batcher).await?;
            batcher.export_context(context).await?.unwrap();
        }
        let reopened = BackingStore::disk(directory.config(8192)).await?;
        assert_eq!(reopened.lookup_disk(&tokens).unwrap().manifest().end(), tokens.len());
        assert_eq!(reopened.lookup_disk(&tokens[..4]).unwrap().manifest().end(), 3);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn detached_text_checkpoint_survives_owner_destruction_and_resumes_full_state() -> Result<()> {
        let config = DecoderConfig {
            max_seq_len: 32,
            block_size: 2,
            cache_mode: super::super::CacheMode::Host,
            ..Default::default()
        };
        let namespace = super::super::CacheNamespace::new();
        let prompt = [1, 2, 4].map(U24::new).to_vec();
        let (checkpoint, expected_state, first_tokens) = {
            let model = CheckpointModel {
                namespace: namespace.clone(),
                ..Default::default()
            };
            let mut source = ContinuousBatcher::new(&model, config, NonZeroUsize::new(2).unwrap()).await?;
            let (_, context) = source.submit_retained(prompt.clone(), 3, Sampling::default())?;
            let tokens = finish_checkpoint_turn(&mut source).await?.0;
            let checkpoint = source.export_context(context).await?.unwrap();
            assert_eq!(checkpoint.host_bytes(), 2 * 2 * 16 * 2 + 2 * 4);
            (checkpoint, checkpoint_state(&source, 0).await?, tokens)
        }; // Both the source generator and model have been destroyed.
        let wrong_model = CheckpointModel::default();
        let mut wrong = ContinuousBatcher::new(&wrong_model, config, NonZeroUsize::new(2).unwrap()).await?;
        assert!(
            wrong
                .import_context(&checkpoint)
                .await
                .unwrap_err()
                .to_string()
                .contains("namespace")
        );
        assert_eq!(wrong.decoder().usage().live_blocks, 0);
        let model = CheckpointModel {
            namespace: namespace.clone(),
            ..Default::default()
        };
        let mut restored = ContinuousBatcher::new(&model, config, NonZeroUsize::new(2).unwrap()).await?;
        let context = restored.import_context(&checkpoint).await?;
        assert_eq!(checkpoint_state(&restored, 0).await?, expected_state);
        let mut bad = checkpoint.tokens().to_vec();
        bad[0] = U24::new(5);
        bad.push(U24::new(2));
        assert_eq!(
            restored.resume_context(context, bad, 3, Sampling::default())?,
            ResumeContext::Incompatible
        );
        assert_eq!(checkpoint_state(&restored, 0).await?, expected_state);
        let reference_model = CheckpointModel::default();
        let mut reference = ContinuousBatcher::new(&reference_model, config, NonZeroUsize::new(2).unwrap()).await?;
        let (_, reference_context) = reference.submit_retained(prompt, 3, Sampling::default())?;
        assert_eq!(finish_checkpoint_turn(&mut reference).await?.0, first_tokens);
        let mut continuation = checkpoint.tokens().to_vec();
        continuation.extend([U24::new(3), U24::new(2)]);
        assert!(matches!(
            restored.resume_context(context, continuation.clone(), 4, Sampling::default())?,
            ResumeContext::Submitted(_)
        ));
        reference.resume_context(reference_context, continuation, 4, Sampling::default())?;
        let actual = finish_checkpoint_turn(&mut restored).await?;
        let expected = finish_checkpoint_turn(&mut reference).await?;
        assert_eq!(actual.0, expected.0);
        assert_eq!(actual.1[0].1 as usize, checkpoint.tokens().len());
        assert_eq!(actual.2, expected.2);
        assert_eq!(
            checkpoint_state(&restored, 0).await?,
            checkpoint_state(&reference, 0).await?
        );
        // An incompatible destination does not consume or mutate the last valid host state.
        let mut too_small = ContinuousBatcher::new(
            &model,
            DecoderConfig {
                max_seq_len: 2,
                ..config
            },
            NonZeroUsize::new(2).unwrap(),
        )
        .await?;
        let before = too_small.decoder().usage();
        assert!(too_small.import_context(&checkpoint).await.is_err());
        assert_eq!(too_small.decoder().usage(), before);
        // The context length fits, but the destination has just one physical page.
        let mut short_pool = ContinuousBatcher::new(
            &model,
            DecoderConfig {
                max_cache_bytes: 16 + 128,
                ..config
            },
            NonZeroUsize::new(2).unwrap(),
        )
        .await?;
        let target = short_pool.backing_store();
        let before = short_pool.decoder().usage();
        let error = short_pool.import_context(&checkpoint).await.unwrap_err();
        assert!(matches!(
            error.downcast_ref::<CapacityError>(),
            Some(CapacityError::Impossible { capacity: 1, .. })
        ));
        assert!(!target.same_owner(&checkpoint.backing_store()));
        assert_eq!(short_pool.decoder().usage(), before);
        let mut retry = ContinuousBatcher::new(&model, config, NonZeroUsize::new(2).unwrap()).await?;
        retry.import_context(&checkpoint).await?;
        assert_eq!(checkpoint_state(&retry, 0).await?, expected_state);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn retained_checkpoint_rewinds_a_changed_template_tail_and_replaces_the_boundary() -> Result<()> {
        let model = CheckpointModel::default();
        let initial = checkpoint_prompt(2, [1, 7, 7, 2].map(U24::new).to_vec()).await?;
        let config = DecoderConfig {
            max_host_bytes: crate::decoder::CacheBudget::Bytes(136),
            block_size: 2,
            ..context_config(1)
        };
        let mut batcher = ContinuousBatcher::new(&model, config, NonZeroUsize::new(8).unwrap()).await?;
        let (first, context) =
            batcher.submit_retained_prepared_with_checkpoint(initial.clone(), 3, 3, Sampling::default())?;
        let boundary = batcher.step().await?;
        assert_eq!(
            boundary.processed_tokens, 3,
            "prefill must stop exactly at the checkpoint"
        );
        assert!(boundary.tokens.is_empty(), "a partial prompt must not sample");
        assert_eq!(
            boundary.admitted,
            [Admission {
                request: first,
                lane: 0,
                cached_tokens: 0
            }]
        );
        assert_eq!(batcher.decoder().usage().host_bytes, 136);
        assert_eq!(batcher.decoder().info(0)?.host_bytes, 136);
        let copied = batcher.decoder.cache.storage.transfer_stats();
        batcher.decoder.download(0).await?;
        assert_eq!(batcher.decoder.cache.storage.transfer_stats(), copied);
        assert_eq!(batcher.decoder().usage().host_bytes, 136);
        let (emitted, _, _) = finish_checkpoint_turn(&mut batcher).await?;
        assert_eq!(emitted.len(), 3);
        assert_eq!(
            batcher.decoder().info(0)?.seq_len,
            6,
            "the final sampled token is uncommitted"
        );

        let rendered = [1, 7, 7, 5, 6, 1, 2].map(U24::new).to_vec();
        let mut fresh = ContinuousBatcher::new(&model, config, NonZeroUsize::new(8).unwrap()).await?;
        fresh.submit_retained_prepared(checkpoint_prompt(2, rendered.clone()).await?, 2, Sampling::default())?;
        let (expected, _, _) = finish_checkpoint_turn(&mut fresh).await?;
        let ResumeContext::Submitted(second) =
            batcher.resume_context_with_checkpoint(context, rendered.clone(), 6, 2, Sampling::default())?
        else {
            panic!("the exact stable prefix was not resumed");
        };
        assert_eq!(batcher.decoder().info(0)?.residency, LaneResidency::Host);
        assert_eq!(batcher.decoder().info(0)?.seq_len, 3);
        assert_eq!(batcher.decoder().usage().host_bytes, 136);
        assert_eq!(batcher.decoder().usage().live_references, 0);
        let (actual, cached, processed) = finish_checkpoint_turn(&mut batcher).await?;
        assert_eq!(actual, expected);
        assert_eq!(checkpoint_state(&batcher, 0).await?, checkpoint_state(&fresh, 0).await?);
        assert_eq!(cached, [(second, 3)]);
        assert_eq!(processed, rendered.len() - 3 + 1);
        assert!(
            batcher.decoder.lanes[0]
                .prepared
                .as_ref()
                .unwrap()
                .same_prompt(&initial)
        );
        assert_eq!(
            batcher.decoder().usage().host_bytes,
            136,
            "replacement must fit without two anchors"
        );

        let third_prompt = rendered[..6]
            .iter()
            .copied()
            .chain([U24::new(4), U24::new(1)])
            .collect();
        let ResumeContext::Submitted(third) =
            batcher.resume_context_with_checkpoint(context, third_prompt, 7, 1, Sampling::default())?
        else {
            panic!("the replacement checkpoint was not resumed");
        };
        assert_eq!(finish_checkpoint_turn(&mut batcher).await?.1, [(third, 6)]);
        let completed = batcher.decoder.lanes[0].tokens.clone();
        let final_prompt = completed.iter().copied().chain([U24::new(5)]).collect::<Vec<_>>();
        let final_boundary = final_prompt.len();
        let ResumeContext::Submitted(last) =
            batcher.resume_context_with_checkpoint(context, final_prompt, final_boundary, 1, Sampling::default())?
        else {
            panic!("the complete retained prefix was not resumed");
        };
        assert_eq!(batcher.decoder().info(0)?.residency, LaneResidency::Device);
        assert_eq!(
            finish_checkpoint_turn(&mut batcher).await?.1,
            [(last, completed.len() as u32)]
        );
        assert_eq!(
            batcher.decoder.lanes[0].checkpoint.as_ref().unwrap().manifest().end(),
            final_boundary
        );
        assert!(batcher.cancel(last));
        batcher.backing_store().clear_unused();
        assert_eq!(batcher.decoder().usage().host_bytes, 0);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn retained_checkpoint_validation_is_nondestructive_and_rejects_new_placeholders() -> Result<()> {
        let model = CheckpointModel::default();
        let initial = checkpoint_prompt(2, [1, 7, 7, 2].map(U24::new).to_vec()).await?;
        let mut batcher = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        for boundary in [0, 2, 5] {
            assert!(
                batcher
                    .submit_retained_prepared_with_checkpoint(initial.clone(), boundary, 1, Sampling::default())
                    .is_err()
            );
            assert!(batcher.is_idle());
        }
        let (_, context) = batcher.submit_retained_prepared_with_checkpoint(initial, 3, 1, Sampling::default())?;
        finish_checkpoint_turn(&mut batcher).await?;
        let before = batcher.decoder().info(0)?;
        let valid = [1, 7, 7, 5, 6].map(U24::new).to_vec();
        for boundary in [0, 2, 6] {
            assert!(
                batcher
                    .resume_context_with_checkpoint(context, valid.clone(), boundary, 1, Sampling::default())
                    .is_err()
            );
        }
        let mut new_image = valid.clone();
        new_image.push(U24::new(7));
        assert!(
            batcher
                .resume_context_with_checkpoint(context, new_image, 5, 1, Sampling::default())
                .is_err()
        );
        assert!(
            batcher
                .resume_context_with_checkpoint(context, valid.clone(), 4, 0, Sampling::default())
                .is_err()
        );
        let mut mismatch = valid.clone();
        mismatch[0] = U24::new(3);
        assert_eq!(
            batcher.resume_context_with_checkpoint(context, mismatch, 4, 1, Sampling::default())?,
            ResumeContext::Incompatible
        );
        assert_eq!(batcher.decoder().info(0)?, before);
        assert!(batcher.decoder.lanes[0].checkpoint.is_some());
        let ResumeContext::Submitted(request) =
            batcher.resume_context_with_checkpoint(context, valid, 4, 1, Sampling::default())?
        else {
            panic!("validation damaged the retained checkpoint");
        };
        assert!(batcher.cancel(request), "a host-only checkout is cancellable");
        batcher.backing_store().clear_unused();
        assert_eq!(batcher.decoder().usage().host_bytes, 0);
        assert_eq!(batcher.decoder().info(0)?.seq_len, 0);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn retained_checkpoint_budget_eviction_and_image_isolation() -> Result<()> {
        let model = CheckpointModel::default();
        let tokens = [1, 7, 7, 2].map(U24::new).to_vec();
        let config = DecoderConfig {
            max_host_bytes: crate::decoder::CacheBudget::Bytes(136),
            ..context_config(2)
        };
        let mut batcher = ContinuousBatcher::new(&model, config, NonZeroUsize::new(8).unwrap()).await?;
        let (_, first) = batcher.submit_retained_prepared_with_checkpoint(
            checkpoint_prompt(2, tokens.clone()).await?,
            3,
            1,
            Sampling::default(),
        )?;
        let (_, second) = batcher.submit_retained_prepared_with_checkpoint(
            checkpoint_prompt(3, tokens.clone()).await?,
            3,
            1,
            Sampling::default(),
        )?;
        finish_checkpoint_turn(&mut batcher).await?;
        assert_eq!(batcher.decoder().usage().host_bytes, 136);
        assert!(batcher.decoder.lanes[0].checkpoint.is_some());
        assert!(
            batcher.decoder.lanes[1].checkpoint.is_none(),
            "a second anchor must not overcommit the shared budget"
        );
        assert_ne!(
            checkpoint_state(&batcher, 0).await?,
            checkpoint_state(&batcher, 1).await?
        );
        let changed = [1, 7, 7, 5, 6].map(U24::new).to_vec();
        assert_eq!(
            batcher.resume_context(second, changed.clone(), 1, Sampling::default())?,
            ResumeContext::Incompatible
        );
        assert!(batcher.release_context(first));
        batcher.backing_store().clear_unused();
        assert_eq!(batcher.decoder().usage().host_bytes, 0);
        assert!(batcher.release_context(second));

        let (_, evicted) = batcher.submit_retained_prepared_with_checkpoint(
            checkpoint_prompt(2, tokens.clone()).await?,
            3,
            1,
            Sampling::default(),
        )?;
        finish_checkpoint_turn(&mut batcher).await?;
        let (_, other) =
            batcher.submit_retained_prepared(checkpoint_prompt(3, tokens.clone()).await?, 1, Sampling::default())?;
        finish_checkpoint_turn(&mut batcher).await?;
        batcher.submit(vec![U24::new(1)], 1)?;
        finish_checkpoint_turn(&mut batcher).await?;
        batcher.backing_store().clear_unused();
        assert_eq!(batcher.decoder().usage().host_bytes, 0);
        assert_eq!(
            batcher.resume_context(evicted, changed.clone(), 1, Sampling::default())?,
            ResumeContext::Missing
        );
        assert!(batcher.release_context(other));

        let mut no_host = ContinuousBatcher::new(
            &model,
            DecoderConfig {
                max_host_bytes: crate::decoder::CacheBudget::Bytes(0),
                ..context_config(1)
            },
            NonZeroUsize::new(8).unwrap(),
        )
        .await?;
        let (_, context) = no_host.submit_retained_prepared_with_checkpoint(
            checkpoint_prompt(2, tokens.clone()).await?,
            3,
            1,
            Sampling::default(),
        )?;
        finish_checkpoint_turn(&mut no_host).await?;
        assert_eq!(no_host.decoder().usage().host_bytes, 0);
        assert!(no_host.decoder.lanes[0].checkpoint.is_none());
        assert_eq!(
            no_host.resume_context(context, changed, 1, Sampling::default())?,
            ResumeContext::Incompatible
        );
        let full = tokens.into_iter().chain([U24::new(5)]).collect();
        let ResumeContext::Submitted(resumed) =
            no_host.resume_context_with_checkpoint(context, full, 5, 1, Sampling::default())?
        else {
            panic!("zero host budget must preserve completed-lane reuse");
        };
        assert_eq!(finish_checkpoint_turn(&mut no_host).await?.1, [(resumed, 4)]);
        assert_eq!(no_host.decoder().usage().host_bytes, 0);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn retained_checkpoint_dropped_step_retries_restored_recurrent_and_windowed_state() -> Result<()> {
        let model = CheckpointModel::default();
        let initial = checkpoint_prompt(2, [1, 7, 7, 2].map(U24::new).to_vec()).await?;
        let mut batcher = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        let (_, context) = batcher.submit_retained_prepared_with_checkpoint(initial, 3, 1, Sampling::default())?;
        assert!(batcher.step().await?.tokens.is_empty());
        let before = checkpoint_state(&batcher, 0).await?;
        model.pause.set(true);
        model.paused.set(false);
        {
            let mut pending = std::pin::pin!(batcher.step());
            let mut task = std::task::Context::from_waker(std::task::Waker::noop());
            for _ in 0..1000 {
                assert!(std::future::Future::poll(pending.as_mut(), &mut task).is_pending());
                if model.paused.get() {
                    break;
                }
                clumsy_runtime::yield_now().await;
            }
            assert!(model.paused.get(), "test must reach the model's post-write pause");
        }
        assert_eq!(batcher.decoder().info(0)?.seq_len, 3);
        assert_eq!(checkpoint_state(&batcher, 0).await?, before);
        assert_eq!(batcher.decoder().usage().host_bytes, 136);
        model.pause.set(false);
        finish_checkpoint_turn(&mut batcher).await?;

        let rendered = [1, 7, 7, 5, 6, 1].map(U24::new).to_vec();
        let ResumeContext::Submitted(request) =
            batcher.resume_context_with_checkpoint(context, rendered.clone(), 5, 1, Sampling::default())?
        else {
            panic!("checkpoint was lost after a dropped step");
        };
        let pause = std::rc::Rc::new(super::super::state::RestorePause::default());
        batcher.decoder.cache.storage.restore_pause = Some(pause.clone());
        {
            let mut pending = std::pin::pin!(batcher.step());
            let mut task = std::task::Context::from_waker(std::task::Waker::noop());
            for _ in 0..1000 {
                assert!(std::future::Future::poll(pending.as_mut(), &mut task).is_pending());
                if pause.entered() {
                    break;
                }
                clumsy_runtime::yield_now().await;
            }
            assert!(pause.entered(), "drop a running step during actual restore");
        }
        assert!(!batcher.decoder.info(0)?.enabled);
        assert_eq!(batcher.decoder.info(0)?.residency, LaneResidency::Host);
        let waits = batcher.pressure_waits;
        {
            let mut pending = std::pin::pin!(batcher.step());
            let mut task = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(std::future::Future::poll(pending.as_mut(), &mut task).is_pending());
        }
        assert_eq!(batcher.pressure_waits, waits + 1);
        batcher.decoder.cache.storage.restore_pause = None;
        pause.release();
        batcher.maintenance().await?;
        model.pause.set(true);
        model.paused.set(false);
        {
            let mut pending = std::pin::pin!(batcher.step());
            let mut task = std::task::Context::from_waker(std::task::Waker::noop());
            for _ in 0..1000 {
                assert!(std::future::Future::poll(pending.as_mut(), &mut task).is_pending());
                if model.paused.get() {
                    break;
                }
                clumsy_runtime::yield_now().await;
            }
            assert!(model.paused.get(), "test must reach the model's post-write pause");
        }
        assert_eq!(batcher.decoder().info(0)?.seq_len, 3);
        assert_eq!(batcher.decoder().info(0)?.residency, LaneResidency::Device);
        assert_eq!(checkpoint_state(&batcher, 0).await?, before);
        model.pause.set(false);
        let (actual, cached, processed) = finish_checkpoint_turn(&mut batcher).await?;
        assert_eq!(cached, [(request, 3)]);
        assert_eq!(processed, rendered.len() - 3);
        let mut fresh = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        fresh.submit_retained_prepared(checkpoint_prompt(2, rendered).await?, 1, Sampling::default())?;
        assert_eq!(actual, finish_checkpoint_turn(&mut fresh).await?.0);
        assert_eq!(checkpoint_state(&batcher, 0).await?, checkpoint_state(&fresh, 0).await?);
        assert!(batcher.release_context(context));
        batcher.backing_store().clear_unused();
        assert_eq!(batcher.decoder().usage().host_bytes, 0);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn retained_context_appends_the_rendered_suffix_after_terminal_sampling() -> Result<()> {
        for (eos, suffix) in [
            (Some(U24::new(2)), vec![2, 5, 6]),
            (Some(U24::new(2)), vec![5, 6]),
            (None, vec![2, 5, 6]),
        ] {
            let model = ContextModel {
                eos,
                ..Default::default()
            };
            let prompt = context_prompt(2).await?;
            let mut batcher = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
            let (first, context) = batcher.submit_retained_prepared(prompt.clone(), 1, Sampling::default())?;
            let step = batcher.step().await?;
            assert_eq!(
                step.admitted,
                [Admission {
                    request: first,
                    lane: 0,
                    cached_tokens: 0
                }]
            );
            assert_eq!(step.tokens[0].token, U24::new(2));
            assert_eq!(
                step.tokens[0].finish,
                Some(if eos.is_some() {
                    FinishReason::Eos
                } else {
                    FinishReason::TokenLimit
                })
            );
            assert_eq!(batcher.decoder.info(0)?.seq_len, 4);
            assert!(batcher.is_idle());
            let suffix = suffix.into_iter().map(U24::new).collect::<Vec<_>>();
            let rendered = prompt.tokens().iter().chain(&suffix).copied().collect::<Vec<_>>();
            let ResumeContext::Submitted(second) =
                batcher.resume_context(context, rendered.clone(), 1, Sampling::default())?
            else {
                panic!("compatible context was not resumed");
            };
            let step = batcher.step().await?;
            assert_eq!(
                step.admitted,
                [Admission {
                    request: second,
                    lane: 0,
                    cached_tokens: 4
                }]
            );
            assert_eq!(batcher.decoder.usage().reused_tokens, 4);
            assert_eq!(step.processed_tokens, suffix.len());
            assert_eq!(
                model.calls.borrow().last().unwrap(),
                &ContextCall {
                    position: 4,
                    tokens: suffix,
                    condition: Some(2),
                }
            );
            assert_eq!(batcher.decoder.lanes[0].tokens, rendered);
            assert!(batcher.decoder.lanes[0].prepared.as_ref().unwrap().same_prompt(&prompt));
            assert!(
                batcher.cancel(second),
                "a completed request still owns its retained context"
            );
            assert_eq!(batcher.decoder.info(0)?.seq_len, 0);
            assert!(!batcher.release_context(context));
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn additive_turn_stops_preserve_retained_context_and_validate_atomically() -> Result<()> {
        let model = ContextModel {
            eos: Some(U24::new(6)),
            ..Default::default()
        };
        let prompt = context_prompt(2).await?;
        let mut batcher = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        assert!(batcher.add_stop_tokens(&[U24::new(2), U24::new(999)]).is_err());
        assert_eq!(batcher.eos_tokens, [U24::new(6)]);
        batcher.add_stop_tokens(&[U24::new(2), U24::new(2)])?;
        assert_eq!(batcher.eos_tokens, [U24::new(2), U24::new(6)]);
        let (first, context) = batcher.submit_retained_prepared(prompt.clone(), 8, Sampling::default())?;
        assert!(batcher.add_stop_tokens(&[U24::new(3)]).is_err());
        let step = batcher.step().await?;
        assert_eq!(
            step.admitted,
            [Admission {
                request: first,
                lane: 0,
                cached_tokens: 0
            }]
        );
        assert_eq!(step.tokens[0].token, U24::new(2));
        assert_eq!(step.tokens[0].finish, Some(FinishReason::Eos));
        assert_eq!(batcher.decoder.info(0)?.seq_len, 4);
        assert!(batcher.is_idle());
        batcher.add_stop_tokens(&[U24::new(3)])?;
        let suffix = [2, 5, 6].map(U24::new);
        let rendered = prompt.tokens().iter().chain(&suffix).copied().collect::<Vec<_>>();
        let ResumeContext::Submitted(second) =
            batcher.resume_context(context, rendered.clone(), 1, Sampling::default())?
        else {
            panic!("normal turn stop lost retained context")
        };
        let step = batcher.step().await?;
        assert_eq!(
            step.admitted,
            [Admission {
                request: second,
                lane: 0,
                cached_tokens: 4
            }]
        );
        assert_eq!(step.processed_tokens, suffix.len());
        assert_eq!(batcher.decoder.lanes[0].tokens, rendered);
        assert!(batcher.decoder.lanes[0].prepared.as_ref().unwrap().same_prompt(&prompt));
        assert!(batcher.release_context(context));
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn retained_context_validation_preserves_the_completed_lane() -> Result<()> {
        let model = ContextModel::default();
        let prompt = context_prompt(2).await?;
        let mut batcher = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        let (_, context) = batcher.submit_retained_prepared(prompt.clone(), 1, Sampling::default())?;
        let rendered = prompt
            .tokens()
            .iter()
            .copied()
            .chain([U24::new(2), U24::new(5)])
            .collect::<Vec<_>>();
        assert!(
            batcher
                .resume_context(context, rendered.clone(), 1, Sampling::default())
                .is_err()
        );
        batcher.step().await?;
        let before = batcher.decoder.info(0)?;
        let mut mismatched = rendered.clone();
        mismatched[0] = U24::new(3);
        assert_eq!(
            batcher.resume_context(context, mismatched, 1, Sampling::default())?,
            ResumeContext::Incompatible
        );
        assert_eq!(
            batcher.resume_context(context, prompt.tokens().to_vec(), 1, Sampling::default())?,
            ResumeContext::Incompatible
        );
        assert!(
            batcher
                .resume_context(context, rendered.clone(), 0, Sampling::default())
                .is_err()
        );
        let mut invalid = rendered.clone();
        invalid.push(U24::new(7));
        assert!(
            batcher
                .resume_context(context, invalid, 1, Sampling::default())
                .is_err()
        );
        let mut over_context = rendered.clone();
        over_context.resize(33, U24::new(5));
        assert!(
            batcher
                .resume_context(context, over_context, 1, Sampling::default())
                .is_err()
        );
        assert_eq!(batcher.decoder.info(0)?, before);
        assert_eq!(batcher.decoder.lanes[0].tokens, prompt.tokens());
        let ResumeContext::Submitted(request) =
            batcher.resume_context(context, rendered.clone(), 1, Sampling::default())?
        else {
            panic!("valid context was not resumed");
        };
        assert!(
            batcher
                .resume_context(context, rendered.clone(), 1, Sampling::default())
                .is_err()
        );
        model.fail_forward.set(true);
        assert!(batcher.step().await.is_err());
        assert_eq!(batcher.decoder.info(0)?, before);
        assert!(batcher.release_context(context));
        assert!(!batcher.cancel(request));
        assert!(batcher.is_idle());
        assert_eq!(batcher.decoder.info(0)?.seq_len, 0);
        assert_eq!(
            batcher.resume_context(context, rendered, 1, Sampling::default())?,
            ResumeContext::Missing
        );
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn retained_contexts_are_bounded_and_never_cross_images_or_generators() -> Result<()> {
        let model = ContextModel::default();
        let first_prompt = context_prompt(2).await?;
        let other_prompt = context_prompt(3).await?;
        assert_eq!(first_prompt.tokens(), other_prompt.tokens());
        let mut batcher = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        let mut other = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        let (_, first) = batcher.submit_retained_prepared(first_prompt.clone(), 1, Sampling::default())?;
        let (_, foreign) = other.submit_retained_prepared(other_prompt.clone(), 1, Sampling::default())?;
        assert_ne!(first, foreign);
        assert_eq!(batcher.step().await?.tokens[0].token, U24::new(2));
        assert_eq!(other.step().await?.tokens[0].token, U24::new(3));
        let rendered = first_prompt
            .tokens()
            .iter()
            .copied()
            .chain([U24::new(5)])
            .collect::<Vec<_>>();
        assert_eq!(
            batcher.resume_context(foreign, rendered.clone(), 1, Sampling::default())?,
            ResumeContext::Missing
        );
        assert!(!batcher.release_context(foreign));
        let text = batcher.submit(vec![U24::new(1)], 1)?;
        let step = batcher.step().await?;
        assert_eq!(
            step.admitted,
            [Admission {
                request: text,
                lane: 0,
                cached_tokens: 0
            }]
        );
        assert_eq!(step.tokens[0].token, U24::new(4));
        assert_eq!(batcher.decoder.info(0)?.seq_len, 0);
        assert_eq!(
            batcher.resume_context(first, rendered, 1, Sampling::default())?,
            ResumeContext::Missing
        );
        let (alternate, context) = batcher.submit_retained_prepared(other_prompt, 1, Sampling::default())?;
        let step = batcher.step().await?;
        assert_eq!(
            step.admitted,
            [Admission {
                request: alternate,
                lane: 0,
                cached_tokens: 0
            }]
        );
        assert_eq!(step.tokens[0].token, U24::new(3));
        assert_eq!(batcher.lanes.len(), 1);
        assert!(batcher.release_context(context));
        assert!(other.release_context(foreign));
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn retained_context_uses_vacant_lanes_before_eviction_and_releases_partial_prefill() -> Result<()> {
        let model = ContextModel::default();
        let prompt = context_prompt(2).await?;
        let mut batcher = ContinuousBatcher::new(&model, context_config(2), NonZeroUsize::new(2).unwrap()).await?;
        let (_, queued) = batcher.submit_retained_prepared(prompt.clone(), 1, Sampling::default())?;
        assert!(batcher.release_context(queued));
        assert!(batcher.is_idle());
        let (_, partial) = batcher.submit_retained_prepared(prompt.clone(), 1, Sampling::default())?;
        assert!(batcher.step().await?.tokens.is_empty());
        assert_eq!(batcher.decoder.info(0)?.seq_len, 2);
        assert!(batcher.release_context(partial));
        assert_eq!(batcher.decoder.info(0)?.seq_len, 0);
        let (request, retained) = batcher.submit_retained_prepared(prompt, 1, Sampling::default())?;
        batcher.step().await?;
        batcher.step().await?;
        let text = batcher.submit(vec![U24::new(1)], 1)?;
        assert_eq!(
            batcher.step().await?.admitted,
            [Admission {
                request: text,
                lane: 1,
                cached_tokens: 0
            }]
        );
        assert_eq!(batcher.decoder.info(0)?.seq_len, 4);
        assert!(batcher.cancel(request));
        assert!(!batcher.release_context(retained));
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn full_retained_context_rejects_a_further_append_without_mutation() -> Result<()> {
        let model = ContextModel::default();
        let prompt = context_prompt(2).await?;
        let mut batcher = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(32).unwrap()).await?;
        let (_, context) = batcher.submit_retained_prepared(prompt.clone(), 1, Sampling::default())?;
        batcher.step().await?;
        let mut rendered = prompt.tokens().to_vec();
        rendered.resize(32, U24::new(5));
        let ResumeContext::Submitted(request) =
            batcher.resume_context(context, rendered.clone(), 2, Sampling::default())?
        else {
            panic!("context-sized continuation was not resumed");
        };
        let step = batcher.step().await?;
        assert_eq!(
            step.admitted,
            [Admission {
                request,
                lane: 0,
                cached_tokens: 4
            }]
        );
        assert_eq!(step.processed_tokens, 28);
        assert_eq!(step.tokens[0].finish, Some(FinishReason::ContextLimit));
        assert!(batcher.is_idle());
        rendered.push(U24::new(5));
        assert!(
            batcher
                .resume_context(context, rendered, 1, Sampling::default())
                .is_err()
        );
        assert_eq!(batcher.decoder.info(0)?.seq_len, 32);
        assert!(batcher.release_context(context));
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn tuning_sees_every_lane_and_prompt_tail_without_an_observer() -> Result<()> {
        use crate::decoder::{
            TokenLane,
            workload::{
                WorkloadRole,
                WorkloadRoute,
            },
        };
        for lane_count in [2, 65] {
            let model = StridedLogits::default();
            let config = DecoderConfig {
                lane_count,
                max_seq_len: 8,
                ..Default::default()
            };
            let mut batcher = ContinuousBatcher::new(&model, config, NonZeroUsize::new(2).unwrap()).await?;
            batcher.set_limits(GenerationLimits {
                max_queued_requests: lane_count as usize,
                ..Default::default()
            })?;
            batcher.submit(vec![U24::new(2); 3], 3)?;
            for _ in 1..lane_count {
                batcher.submit(vec![U24::new(1)], 3)?;
            }
            batcher.step().await?;
            batcher.step().await?;
            let calls = model.tuning_calls.borrow();
            assert_eq!(calls.len(), 2);
            let (route, lanes) = &calls[1];
            assert_eq!(*route, WorkloadRoute::Append);
            assert_eq!(lanes.len(), lane_count as usize);
            assert_eq!(
                lanes[0],
                TokenLane {
                    role: WorkloadRole::Supplied,
                    context_tokens: 2,
                    new_tokens: 1,
                    conditioned: false,
                }
            );
            assert!(lanes[1..].iter().all(|lane| *lane
                == TokenLane {
                    role: WorkloadRole::Generated,
                    context_tokens: 1,
                    new_tokens: 1,
                    conditioned: false,
                }));
            assert_eq!(lanes.last().unwrap().role, WorkloadRole::Generated);
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn workload_tracks_mixed_roles_and_retries_pending_readback_once() -> Result<()> {
        use crate::decoder::workload::{
            Traffic,
            WorkloadConfig,
            WorkloadIdentity,
            WorkloadObserver,
            WorkloadRole,
        };
        let model = StridedLogits::default();
        let config = DecoderConfig {
            lane_count: 2,
            max_seq_len: 8,
            ..Default::default()
        };
        let observer = WorkloadObserver::new(WorkloadIdentity::new("strided", config), WorkloadConfig::default())?;
        let mut batcher = ContinuousBatcher::new(&model, config, NonZeroUsize::new(2).unwrap()).await?;
        batcher.set_workload_observer(Some(observer.clone()))?;
        let first = batcher.submit(vec![U24::new(1)], 4)?;
        let second = batcher.submit(vec![U24::new(2); 5], 4)?;
        for _ in 0..3 {
            batcher.step().await?;
        }
        let snapshot = observer.snapshot();
        assert_eq!(snapshot.totals.steps, 3);
        assert!(snapshot.entries.iter().any(|entry| {
            entry
                .shape
                .lanes
                .iter()
                .map(|lane| (lane.role, lane.context_tokens, lane.new_tokens))
                .collect::<Vec<_>>()
                == [(WorkloadRole::Generated, 2, 1), (WorkloadRole::Supplied, 4, 1)]
        }));
        batcher.step().await?;
        assert!(observer.snapshot().entries.iter().any(|entry| {
            entry.shape.lanes.len() == 2
                && entry
                    .shape
                    .lanes
                    .iter()
                    .all(|lane| lane.role == WorkloadRole::Generated)
        }));
        assert!(!batcher.cancel(first));
        assert!(batcher.cancel(second));
        let request = batcher.submit(vec![U24::new(1)], 3)?;
        batcher.step().await?;
        // Inject a readback error at the existing pending-result boundary after a
        // real committed append. Retrying this result must not execute again.
        let lane = batcher
            .lanes
            .iter()
            .position(|slot| slot.request().is_some_and(|r| r.id == request))
            .unwrap() as u32;
        let logits = batcher
            .decoder
            .append_inner(
                &[LaneInput {
                    lane,
                    tokens: &[U24::new(1)],
                }],
                &[],
                Append::<fn((), &Tensor)>::Generated,
                Traffic::Scheduled(&|_| WorkloadRole::Generated),
            )
            .await?;
        batcher.lanes[lane as usize].request_mut().unwrap().next = None;
        batcher.pending = Some(Pending {
            logits: Tensor::from_vec(vec![1f32], &[1])?,
            ready: vec![(0, lane, request)],
            processed_tokens: 1,
        });
        let before_retry = observer.snapshot();
        let tuning_calls = model.tuning_calls.borrow().len();
        assert!(batcher.step().await.is_err());
        assert!(batcher.step().await.is_err());
        assert_eq!(observer.snapshot(), before_retry);
        batcher.pending.as_mut().unwrap().logits = logits;
        assert_eq!(batcher.step().await?.tokens.len(), 1);
        assert_eq!(observer.snapshot(), before_retry);
        assert!(batcher.cancel(request));
        assert_eq!(model.tuning_calls.borrow().len(), tuning_calls);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn singleton_prompt_tail_is_not_generated_feedback() -> Result<()> {
        let model = StridedLogits::default();
        let mut batcher = ContinuousBatcher::new(
            &model,
            DecoderConfig {
                lane_count: 1,
                max_seq_len: 8,
                ..Default::default()
            },
            NonZeroUsize::new(3).unwrap(),
        )
        .await?;
        batcher.submit(vec![U24::new(1); 4], 2)?;
        assert!(batcher.step().await?.tokens.is_empty());
        assert_eq!(batcher.step().await?.tokens.len(), 1);
        assert_eq!(model.feedback_count.get(), 0);
        assert_eq!(batcher.step().await?.tokens.len(), 1);
        assert_eq!(model.feedback_count.get(), 1);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn invalid_sampling_row_releases_only_its_lane_in_a_strided_batch() -> Result<()> {
        let config = DecoderConfig {
            lane_count: 2,
            max_seq_len: 8,
            ..Default::default()
        };
        let model = StridedLogits::default();
        let mut batcher = ContinuousBatcher::new(&model, config, NonZeroUsize::MIN).await?;
        let options = Sampling::new(1., 1., Some(42))?;
        let bad = batcher.submit_with_sampling(vec![U24::new(0)], 2, options)?;
        let good = batcher.submit_with_sampling(vec![U24::new(2)], 2, options)?;
        let queued = batcher.submit_with_sampling(vec![U24::new(1)], 1, options)?;
        let first = batcher.step().await?;
        assert_eq!(first.failed.len(), 1);
        assert_eq!(first.failed[0].0, bad);
        assert_eq!(
            first.tokens,
            [GeneratedToken {
                request: good,
                token: U24::new(2),
                finish: None
            }]
        );
        let second = batcher.step().await?;
        assert!(second.failed.is_empty());
        assert_eq!(
            second.admitted,
            [Admission {
                request: queued,
                lane: 0,
                cached_tokens: 0
            }]
        );
        assert_eq!(second.tokens.len(), 2);
        for (request, id) in [(good, 2), (queued, 1)] {
            assert!(second.tokens.contains(&GeneratedToken {
                request,
                token: U24::new(id),
                finish: Some(FinishReason::TokenLimit),
            }));
        }
        assert!(batcher.is_idle());
        Ok(())
    }
    fn checkpoint_text_decoder() -> Result<crate::chat::ChatStreamDecoder> {
        let vocab = ["[UNK]", "<0xF0>", "<0x9F>", "<0x98>", "<0x80>", " x", "y", "[image]"]
            .into_iter()
            .enumerate()
            .map(|(id, text)| (text.to_owned(), id as u32))
            .collect();
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_fallback::ByteFallback::default()));
        let assets: crate::chat::ChatAssets = serde_json::from_value(serde_json::json!({
            "format_version": 1, "tokenizer_json": tokenizer.to_string(false).unwrap(),
            "chat_template": "{{ messages }}"
        }))?;
        Ok(crate::chat::ChatTokenizer::from_assets(&assets)?.stream_decoder())
    }
    async fn finish_live(
        batcher: &mut ContinuousBatcher<'_, CheckpointModel>,
        parser: &mut crate::chat::ChatStreamDecoder,
    ) -> Result<(Vec<(U24, Option<FinishReason>)>, Vec<Option<String>>)> {
        let mut tokens = Vec::new();
        let mut deltas = Vec::new();
        while !batcher.is_idle() {
            let step = batcher.step().await?;
            ensure!(step.failed.is_empty(), "test generation failed");
            for event in step.tokens {
                deltas.push(parser.push(event.token)?);
                tokens.push((event.token, event.finish));
            }
        }
        Ok((tokens, deltas))
    }
    #[clumsy_compute_macros::test]
    async fn live_checkpoint_matches_stop_set_regardless_of_order() -> Result<()> {
        let model = CheckpointModel::default();
        let config = context_config(1);
        let decoder = TokenDecoder::new(&model, config).await?;
        let mut source =
            ContinuousBatcher::from_decoder(decoder, NonZeroUsize::MIN, Some([5, 7, 5].map(U24::new).to_vec()))?;
        let id = source.submit([1, 2].map(U24::new).to_vec(), 2)?;
        source.step().await?;
        let saved = source.export_request(id, 0, &()).await?;
        let decoder = TokenDecoder::new(&model, config).await?;
        let mut target = ContinuousBatcher::from_decoder(decoder, NonZeroUsize::MIN, Some(vec![U24::new(7)]))?;
        target.add_stop_tokens(&[U24::new(5)])?;
        target.import_request(&saved).await?;
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn rewound_image_feedback_is_text_but_new_input_needs_bound_placeholders() -> Result<()> {
        let model = CheckpointModel::default();
        let mut batcher = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        let (_, context) = batcher.submit_retained_prepared_with_checkpoint(
            checkpoint_prompt(2, [1, 7, 7, 2].map(U24::new).to_vec()).await?,
            3,
            1,
            Sampling::default(),
        )?;
        finish_checkpoint_turn(&mut batcher).await?;
        let ResumeContext::Submitted(id) =
            batcher.resume_context(context, [1, 7, 7, 4].map(U24::new).to_vec(), 2, Sampling::default())?
        else {
            panic!("expected rewind")
        };
        batcher.force_tokens(id, &[7, 5].map(U24::new))?;
        assert_eq!(finish_checkpoint_turn(&mut batcher).await?.0, [7, 5].map(U24::new));
        let saved = batcher.export_context(context).await?.expect("retained turn");
        let mut target = ContinuousBatcher::new(&model, context_config(1), NonZeroUsize::new(8).unwrap()).await?;
        let context = target.import_context(&saved).await?;
        assert!(
            target
                .resume_context(
                    context,
                    [1, 7, 7, 4, 7, 7].map(U24::new).to_vec(),
                    1,
                    Sampling::default()
                )
                .is_err()
        );
        assert!(matches!(
            target.resume_context(
                context,
                [1, 7, 7, 4, 7, 5].map(U24::new).to_vec(),
                1,
                Sampling::default()
            )?,
            ResumeContext::Submitted(_)
        ));
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn live_checkpoint_preserves_hybrid_images_rng_forcing_parser_and_anchor() -> Result<()> {
        for sampled in [false, true] {
            let model = CheckpointModel::default();
            let config = context_config(1);
            let mut source = ContinuousBatcher::new(&model, config, NonZeroUsize::new(2).unwrap()).await?;
            let (id, context) = source.submit_retained_prepared_with_checkpoint(
                checkpoint_prompt(2, [1, 7, 7, 2].map(U24::new).to_vec()).await?,
                3,
                8,
                Sampling::new(0.8, 1., Some(123))?,
            )?;
            assert!(source.export_request(id, 0, &()).await.is_err()); // Still queued.
            let mut parser = checkpoint_text_decoder()?;
            let first = source.step().await?;
            assert!(first.tokens.is_empty());
            let mut emitted = 0;
            if sampled {
                while emitted == 0 {
                    for event in source.step().await?.tokens {
                        parser.push(event.token)?;
                        emitted += 1;
                    }
                }
                source.force_tokens(id, &[1, 2, 3, 4].map(U24::new))?;
                for _ in 0..2 {
                    for event in source.step().await?.tokens {
                        parser.push(event.token)?;
                        emitted += 1;
                    }
                }
            }
            let usage = source.decoder().usage();
            assert!(source.export_request(id, emitted + 1, &parser).await.is_err());
            assert_eq!(source.decoder().usage(), usage);
            source.pending = Some(Pending {
                logits: Tensor::from_vec(vec![0f32; 8], &[1, 8])?,
                ready: vec![],
                processed_tokens: 0,
            });
            assert!(source.export_request(id, emitted, &parser).await.is_err());
            source.pending = None;
            let checkpoint = source.export_request(id, emitted, &parser).await?;
            assert_eq!(checkpoint.emitted_tokens(), Some(emitted));
            assert_eq!(checkpoint.manifest().end(), checkpoint.tokens().len());
            let expected = finish_live(&mut source, &mut parser).await?;
            let expected_state = checkpoint_state(&source, 0).await?;
            let mut restored = ContinuousBatcher::new(&model, config, NonZeroUsize::new(3).unwrap()).await?;
            let (_, restored_context) = restored.import_request(&checkpoint).await?;
            let restored_context = restored_context.unwrap();
            let mut parser = checkpoint.continuation().clone();
            assert_eq!(finish_live(&mut restored, &mut parser).await?, expected);
            assert_eq!(checkpoint_state(&restored, 0).await?, expected_state);
            // The stable image anchor and future capture target are distinct.
            for (batcher, context) in [(&mut source, context), (&mut restored, restored_context)] {
                assert!(matches!(
                    batcher.resume_context_with_checkpoint(
                        context,
                        [1, 7, 7, 5, 6].map(U24::new).to_vec(),
                        3,
                        2,
                        Sampling::default(),
                    )?,
                    ResumeContext::Submitted(_)
                ));
            }
            assert_eq!(
                finish_checkpoint_turn(&mut source).await?.0,
                finish_checkpoint_turn(&mut restored).await?.0
            );
        }
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn live_checkpoint_preserves_admitted_unstarted_prepared_input_and_mode_boundary() -> Result<()> {
        let model = ContextModel::default(); // Legal image placeholder 7 is outside vocabulary 0..7.
        let mut source = ContinuousBatcher::new(&model, context_config(2), NonZeroUsize::MIN).await?;
        source.set_limits(GenerationLimits {
            max_batch_tokens: 1,
            ..Default::default()
        })?;
        let first = source.submit_prepared(context_prompt(2).await?, 2)?;
        let second = source.submit_prepared(context_prompt(3).await?, 2)?;
        let step = source.step().await?;
        assert_eq!(step.admitted.len(), 2);
        let lane = source.lanes.iter().position(|slot| slot.id() == Some(second)).unwrap();
        assert!(source.decoder.lanes[lane].tokens.is_empty());
        assert!(source.decoder.lanes[lane].prepared.is_none());
        let checkpoint = source.export_request(second, 0, &()).await?;
        assert!(checkpoint.core.prepared.is_some());
        source.cancel(first);
        source.cancel(second);
        let (restored, _) = source.import_request(&checkpoint).await?;
        let mut outputs = Vec::new();
        while !source.is_idle() {
            outputs.extend(source.step().await?.tokens);
        }
        assert_eq!(outputs.len(), 2);
        assert!(
            outputs
                .iter()
                .all(|event| event.request == restored && event.token == U24::new(3))
        );
        // Capture a committed image prefix too, not just the empty boundary.
        let id = source.submit_prepared(context_prompt(2).await?, 3)?;
        let mut emitted = 0;
        while emitted == 0 {
            emitted += source.step().await?.tokens.len() as u32;
        }
        let checkpoint = source.export_request(id, emitted, &()).await?;
        source.cancel(id);
        source.import_request(&checkpoint).await?;
        while !source.is_idle() {
            source.step().await?;
        }
        let mut resident = ContinuousBatcher::new(
            &model,
            DecoderConfig {
                cache_mode: super::super::CacheMode::Resident,
                ..context_config(1)
            },
            NonZeroUsize::MIN,
        )
        .await?;
        assert!(resident.import_request(&checkpoint).await.is_err());
        let id = resident.submit(vec![U24::new(1)], 2)?;
        resident.step().await?;
        assert!(resident.export_request(id, 1, &()).await.is_err());
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn checkpoint_late_failure_and_cancellation_preserve_source_and_survivor() -> Result<()> {
        use std::{
            future::Future,
            task::{
                Context,
                Poll,
                Waker,
            },
        };
        let model = CheckpointModel::default();
        let config = context_config(2);
        let mut source = ContinuousBatcher::new(&model, config, NonZeroUsize::new(2).unwrap()).await?;
        let (_, context) = source.submit_retained([1, 2, 4].map(U24::new).to_vec(), 3, Sampling::default())?;
        finish_checkpoint_turn(&mut source).await?;
        let checkpoint = source.export_context(context).await?.unwrap();
        let expected = checkpoint_state(&source, 0).await?;
        let mut target = ContinuousBatcher::new(&model, config, NonZeroUsize::new(2).unwrap()).await?;
        target.submit_retained(vec![U24::new(5)], 2, Sampling::default())?;
        finish_checkpoint_turn(&mut target).await?;
        let survivor = checkpoint_state(&target, 0).await?;
        let before = target.decoder.usage();
        let recurrent = target
            .decoder
            .cache
            .storage
            .recurrent(target.decoder.cache.recurrent, 0)?
            .unwrap()[0]
            .clone();
        let held = recurrent.as_slice::<f32>()?;
        let error = target.import_context(&checkpoint).await.unwrap_err();
        assert!(
            matches!(
                error.downcast_ref::<clumsy_tensor::TensorError>(),
                Some(clumsy_tensor::TensorError::StorageBorrow)
            ),
            "{error:?}"
        );
        assert_eq!(target.decoder.usage().live_references, before.live_references);
        assert_eq!(target.decoder.usage().live_blocks, before.live_blocks);
        assert!(matches!(target.lanes[1], Slot::Vacant));
        assert_eq!(target.decoder.info(1)?.seq_len, 0);
        assert_eq!(checkpoint_state(&target, 0).await?, survivor);
        drop(held);
        let before = target.decoder.usage();
        let pause = std::rc::Rc::new(super::super::state::RestorePause::default());
        target.decoder.cache.storage.restore_pause = Some(pause.clone());
        let mut attempt = Box::pin(target.import_context(&checkpoint));
        for _ in 0..1000 {
            assert!(matches!(
                attempt.as_mut().poll(&mut Context::from_waker(Waker::noop())),
                Poll::Pending
            ));
            if pause.entered() {
                break;
            }
            clumsy_runtime::yield_now().await;
        }
        assert!(
            pause.entered(),
            "cancellation must follow an actual first history import"
        );
        drop(attempt);
        target.decoder.cache.storage.restore_pause = None;
        assert!(target.decoder.usage().live_references > before.live_references);
        assert!(!target.decoder.info(1)?.enabled);
        // A claimed vacant lane is a progress dependency, not an invalid request.
        target.decoder.set_enabled(0, false)?;
        let waiting = target.submit(vec![U24::new(6)], 1)?;
        let waits = target.pressure_waits;
        {
            let mut pending = std::pin::pin!(target.step());
            assert!(
                pending
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
        }
        assert_eq!(target.pressure_waits, waits + 1);
        assert!(target.cancel(waiting));
        target.decoder.set_enabled(0, true)?;
        assert_eq!(checkpoint_state(&target, 0).await?, survivor);
        pause.release();
        let transfers = target.decoder.cache.storage.transfer_queue()?;
        while transfers.jobs() != 0 {
            clumsy_runtime::yield_now().await;
        }
        assert_eq!(target.decoder.usage(), before);
        assert!(matches!(target.lanes[1], Slot::Vacant));
        assert_eq!(checkpoint_state(&target, 0).await?, survivor);
        target.import_context(&checkpoint).await?;
        assert_eq!(checkpoint_state(&target, 1).await?, expected);
        assert_eq!(checkpoint_state(&target, 0).await?, survivor);
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn cache_replacement_preserves_prepared_copy_capacity() -> Result<()> {
        let model = ContextModel::default();
        let mut decoder = TokenDecoder::new(&model, context_config(1)).await?;
        assert_eq!(decoder.cache.storage().allocated_bytes(), 0);
        for replace in [false, true] {
            if replace {
                decoder.reset_kv_cache(super::super::KvFormat::Bf16).await?;
            }
            // A fresh preparation cannot hit the previous retained feature copy.
            let prepared = context_prompt(2).await?;
            let checkpoint = decoder.export_checkpoint(0, Some(&prepared)).await?;
            assert_eq!(checkpoint.bytes, 4);
            assert_eq!(checkpoint.prepared.as_ref().unwrap().checkpoint_bytes()?, 4);
        }
        decoder.clear();
        decoder.host.clear_unused();
        assert_eq!(decoder.usage().host_bytes, 0);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn owned_downloads_reject_stale_append_clear_and_cache_replacement() -> Result<()> {
        let model = CheckpointModel::default();
        let mut decoder = TokenDecoder::new(&model, context_config(2)).await?;
        let tokens = [1, 2, 3].map(U24::new);
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &tokens,
            }])
            .await?;
        let job = decoder.begin_download(0).await?;
        assert!(decoder.usage().live_references > decoder.usage().live_blocks);
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &[U24::new(4)],
            }])
            .await?;
        let ready = job.await?.into_result()?;
        assert_eq!(ready.tokens(), tokens);
        assert!(decoder.publish_download(ready).is_err());
        assert_eq!(decoder.info(0)?.seq_len, 4);

        let job = decoder.begin_download(0).await?;
        decoder.clear();
        assert!(decoder.usage().live_references > 0, "clear must retain export pins");
        decoder
            .append(&[LaneInput {
                lane: 1,
                tokens: &tokens,
            }])
            .await?;
        let ready = job.await?.into_result()?;
        assert_eq!(ready.tokens(), [1, 2, 3, 4].map(U24::new));
        assert!(decoder.publish_download(ready).is_err());
        assert_eq!(decoder.usage().live_references, 1);

        let job = decoder.begin_download(1).await?;
        let old_pool = decoder.pool.clone();
        decoder.reset_kv_cache(super::super::KvFormat::Bf16).await?;
        assert!(!decoder.pool.same_owner(&old_pool));
        assert_eq!(decoder.usage().live_references, 0);
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &tokens,
            }])
            .await?;
        let ready = job.await?.into_result()?;
        assert_eq!(ready.tokens(), tokens);
        assert!(decoder.publish_download(ready).is_err());
        assert_eq!(decoder.info(0)?.seq_len, 3);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn owned_restore_stays_private_until_publication_and_reset_releases_it() -> Result<()> {
        let model = CheckpointModel::default();
        let mut decoder = TokenDecoder::new(&model, context_config(2)).await?;
        let tokens = [1, 2, 3].map(U24::new);
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &tokens,
            }])
            .await?;
        decoder.offload(0).await?;
        let host_bytes = decoder.info(0)?.host_bytes;
        let copy = decoder.begin_download(0).await?;
        assert_eq!(decoder.cache.storage.transfer_queue()?.retained_bytes(), host_bytes);
        assert_eq!(copy.await?.into_result()?.payload_bytes(), host_bytes);

        decoder.set_enabled(0, false)?;
        let job = decoder.begin_restore(0).await?;
        assert!(!decoder.info(0)?.enabled);
        assert_eq!(decoder.info(0)?.residency, super::super::LaneResidency::Host);
        // The private import must not occupy global recurrent publication slots.
        decoder
            .append(&[LaneInput {
                lane: 1,
                tokens: &[U24::new(5)],
            }])
            .await?;
        let ready = job.await?.into_result()?;
        assert!(!decoder.info(0)?.enabled, "ready state still owns the lane claim");
        decoder.publish_restore(ready).await?;
        assert!(!decoder.info(0)?.enabled, "restore preserves disabled execution policy");
        decoder.set_enabled(0, true)?;
        assert!(decoder.info(0)?.enabled);
        assert_eq!(decoder.info(0)?.residency, super::super::LaneResidency::Device);
        assert_eq!(decoder.info(1)?.seq_len, 1);
        decoder.offload(0).await?;
        let job = decoder.begin_restore(0).await?;
        decoder.reset(0)?;
        let ready = job.await?.into_result()?;
        assert!(decoder.publish_restore(ready).await.is_err());
        assert_eq!(decoder.usage().live_references, 1);
        assert_eq!(decoder.info(0)?.seq_len, 0);
        assert_eq!(decoder.info(1)?.seq_len, 1);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn consumed_download_results_retain_host_capacity_until_the_last_consumer() -> Result<()> {
        let model = CheckpointModel::default();
        let mut decoder = TokenDecoder::new(&model, context_config(2)).await?;
        let tokens = [1, 2, 3].map(U24::new);
        decoder
            .append(&[
                LaneInput {
                    lane: 0,
                    tokens: &tokens,
                },
                LaneInput {
                    lane: 1,
                    tokens: &tokens,
                },
            ])
            .await?;
        let capacity = decoder.cache.storage.checkpoint_bytes(0, tokens.len())?;
        decoder.host.set_capacity(capacity)?;
        let first = decoder.begin_download(0).await?.await?.into_result()?;
        assert_eq!(decoder.cache.storage.transfer_jobs(), 0);
        let copied = decoder.cache.storage.transfer_stats();
        let error = decoder
            .begin_download(1)
            .await
            .err()
            .expect("held result must retain its capacity");
        assert!(matches!(
            error.downcast_ref::<super::super::CapacityError>(),
            Some(super::super::CapacityError::BackingBudget { .. })
        ));
        assert_eq!(decoder.cache.storage.transfer_stats(), copied);
        decoder.publish_download(first)?;
        assert_eq!(decoder.usage().host_bytes, capacity);
        assert_eq!(decoder.info(1)?.host_bytes, 0);
        decoder.reset(0)?;
        decoder.host.clear_unused();
        decoder.download(1).await?;
        assert_eq!(decoder.info(1)?.host_bytes, capacity);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn model_namespace_binding_rejects_rebinding_and_used_decoders() -> Result<()> {
        let model = StridedLogits::default();
        let config = DecoderConfig {
            max_seq_len: 8,
            ..Default::default()
        };
        let mut pristine = TokenDecoder::new(&model, config).await?;
        pristine.bind_cache_namespace(super::super::CacheNamespace::new())?;
        assert!(
            pristine
                .bind_cache_namespace(super::super::CacheNamespace::new())
                .is_err()
        );
        let mut used = TokenDecoder::new(&model, config).await?;
        used.append(&[LaneInput {
            lane: 0,
            tokens: &[U24::new(1)],
        }])
        .await?;
        used.clear();
        assert!(used.bind_cache_namespace(super::super::CacheNamespace::new()).is_err());
        Ok(())
    }

    /// Every token is followed by its successor. The drafter proposes the
    /// successors a script allows, then a token the model never chooses.
    #[derive(Default)]
    struct DraftedModel {
        capacity: usize,
        eos: Option<U24>,
        unavailable: bool,
        /// Correct proposals per round; a round past the script gets all of them right.
        correct: std::cell::RefCell<std::collections::VecDeque<usize>>,
        /// Tokens of every drafted block and the rows kept from it.
        blocks: std::cell::RefCell<Vec<(Vec<U24>, usize)>>,
        steps: std::cell::Cell<usize>,
    }
    impl DraftedModel {
        const VOCAB: usize = 64;
        fn logits(&self, tokens: impl ExactSizeIterator<Item = U24>) -> Result<Tensor> {
            let rows = tokens.len();
            let mut logits = vec![0f32; rows * Self::VOCAB];
            for (row, token) in tokens.enumerate() {
                logits[row * Self::VOCAB + (token.get() as usize + 1) % Self::VOCAB] = 1.;
            }
            Tensor::from_vec(logits, &[rows, Self::VOCAB])
        }
    }
    impl TokenModel for DraftedModel {
        type Cache = LaneStorage;
        type Observation = ();
        fn vocab_size(&self) -> usize {
            Self::VOCAB
        }
        fn max_seq_len(&self) -> usize {
            32
        }
        fn eos_token(&self) -> Option<U24> {
            self.eos
        }
        async fn allocate_cache(&self, layout: CacheLayout) -> Result<LaneStorage> {
            LaneStorage::new(layout, StateSpec::default()).await
        }
        async fn forward_batch(
            &self,
            _: &mut LaneStorage,
            step: &DecoderStep<'_>,
            output: Logits,
            _: Option<impl FnMut((), &Tensor)>,
        ) -> Result<Tensor> {
            assert_eq!(output, Logits::Last);
            self.steps.set(self.steps.get() + 1);
            self.logits(step.lanes.iter().map(|lane| *lane.tokens.last().unwrap()))
        }
        fn draft_capacity(&self) -> usize {
            self.capacity
        }
        async fn draft(
            &self,
            _: &mut LaneStorage,
            step: &DecoderStep<'_>,
            count: usize,
        ) -> Result<Option<crate::decoder::Proposals>> {
            if self.unavailable {
                return Ok(None);
            }
            let [lane] = step.lanes else { unreachable!() };
            let [next] = lane.tokens else { unreachable!() };
            let correct = self.correct.borrow_mut().pop_front().unwrap_or(count);
            Ok(Some(crate::decoder::Proposals::Host(
                (0..count)
                    .map(|index| {
                        if index < correct {
                            U24::new((next.get() + 1 + index as u32) % Self::VOCAB as u32)
                        } else {
                            U24::new(0)
                        }
                    })
                    .collect(),
            )))
        }
        async fn forward_drafted(
            &self,
            _: &mut LaneStorage,
            step: &DecoderStep<'_>,
            ids: Option<&crate::decoder::DeviceProposals>,
        ) -> Result<Tensor> {
            assert!(ids.is_none());
            let [lane] = step.lanes else { unreachable!() };
            self.blocks.borrow_mut().push((lane.tokens.to_vec(), 0));
            self.logits(lane.tokens.iter().copied())
        }
        async fn keep_drafted(&self, _: &mut LaneStorage, tokens: &[U24]) -> Result<()> {
            self.blocks.borrow_mut().last_mut().unwrap().1 = tokens.len();
            Ok(())
        }
    }
    type Stream = Vec<(u32, Option<FinishReason>)>;
    /// Run one greedy request to its end and return its tokens and each step's emitted count.
    async fn drafted_run(
        model: &DraftedModel,
        max_seq_len: u32,
        limit: u32,
        forced: &[u32],
    ) -> Result<(Stream, Vec<usize>, Vec<U24>)> {
        let config = DecoderConfig {
            max_seq_len,
            ..Default::default()
        };
        let mut batcher = ContinuousBatcher::new(model, config, NonZeroUsize::new(8).unwrap()).await?;
        let (id, _) = batcher.submit_retained(vec![U24::new(1)], limit, Sampling::default())?;
        let mut stream = Vec::new();
        let mut steps = Vec::new();
        while !batcher.is_idle() {
            let step = batcher.step().await?;
            steps.push(step.tokens.len());
            stream.extend(step.tokens.iter().map(|token| (token.token.get(), token.finish)));
            if stream.len() == 1 && !forced.is_empty() && !batcher.is_idle() {
                batcher.force_tokens(id, &forced.iter().copied().map(U24::new).collect::<Vec<_>>())?;
            }
        }
        Ok((stream, steps, batcher.decoder.lanes[0].tokens.clone()))
    }

    #[clumsy_compute_macros::test]
    async fn drafted_rounds_emit_what_single_steps_emit() -> Result<()> {
        let plain = DraftedModel::default();
        let drafted = |correct: &[usize]| DraftedModel {
            capacity: 3,
            correct: std::cell::RefCell::new(correct.iter().copied().collect()),
            ..Default::default()
        };
        // Limits inside a round, at its end and before any round.
        for (max_seq_len, limit) in [(32, 9), (32, 7), (32, 2), (32, 1), (6, 20), (2, 20)] {
            let expected = drafted_run(&plain, max_seq_len, limit, &[]).await?;
            for script in [&[][..], &[1, 0, 3, 2], &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]] {
                let model = drafted(script);
                let actual = drafted_run(&model, max_seq_len, limit, &[]).await?;
                assert_eq!(
                    actual.0, expected.0,
                    "limit {limit} context {max_seq_len} script {script:?}"
                );
                assert_eq!(actual.2, expected.2);
                // Only the prompt takes an ordinary step.
                assert_eq!(model.steps.get(), 1);
                for (tokens, kept) in model.blocks.borrow().iter() {
                    assert!((1..=tokens.len()).contains(kept));
                }
            }
        }
        // Every proposal right: the prompt's token, then four tokens a round.
        let model = drafted(&[]);
        let (stream, steps, lane) = drafted_run(&model, 32, 9, &[]).await?;
        assert_eq!(steps, [1, 4, 4]);
        assert_eq!(stream.last(), Some(&(10, Some(FinishReason::TokenLimit))));
        assert_eq!(lane.len(), 9);
        assert_eq!(
            *model.blocks.borrow(),
            [
                ([2, 3, 4, 5].map(U24::new).to_vec(), 4),
                ([6, 7, 8, 9].map(U24::new).to_vec(), 4)
            ]
        );
        // One right proposal, then none: the rejected rows are not kept.
        let model = drafted(&[1, 0]);
        let (_, steps, _) = drafted_run(&model, 32, 5, &[]).await?;
        assert_eq!(steps, [1, 2, 1, 1]);
        assert_eq!(model.blocks.borrow()[0], ([2, 3, 0, 0].map(U24::new).to_vec(), 2));
        assert_eq!(model.blocks.borrow()[1], ([4, 0, 0, 0].map(U24::new).to_vec(), 1));
        // A stop token inside a round ends it there.
        let stop = |capacity| DraftedModel {
            capacity,
            eos: Some(U24::new(4)),
            ..Default::default()
        };
        let expected = drafted_run(&stop(0), 32, 9, &[]).await?;
        let model = stop(3);
        let actual = drafted_run(&model, 32, 9, &[]).await?;
        assert_eq!(actual.0, expected.0);
        assert_eq!(actual.0.last(), Some(&(4, Some(FinishReason::Eos))));
        assert_eq!(actual.1, [1, 2]);
        assert_eq!(actual.2, expected.2);
        assert_eq!(model.blocks.borrow()[0].1, 2);
        // Forced tokens replace the model's choices and end the run of kept proposals.
        let expected = drafted_run(&plain, 32, 8, &[20, 21, 30]).await?;
        let model = drafted(&[]);
        let actual = drafted_run(&model, 32, 8, &[20, 21, 30]).await?;
        assert_eq!(actual.0, expected.0);
        assert_eq!(actual.2, expected.2);
        assert_eq!(
            actual.0.iter().map(|token| token.0).collect::<Vec<_>>(),
            [2, 20, 21, 30, 31, 32, 33, 34]
        );
        // A drafter that cannot serve the lane leaves it to ordinary steps.
        let model = DraftedModel {
            capacity: 3,
            unavailable: true,
            ..Default::default()
        };
        let expected = drafted_run(&plain, 32, 6, &[]).await?;
        let actual = drafted_run(&model, 32, 6, &[]).await?;
        assert_eq!((actual.0, actual.2), (expected.0, expected.2));
        assert!(model.blocks.borrow().is_empty());
        assert_eq!(model.steps.get(), 6);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn drafted_rounds_serve_one_greedy_stream() -> Result<()> {
        let model = DraftedModel {
            capacity: 3,
            ..Default::default()
        };
        let config = DecoderConfig {
            lane_count: 2,
            max_seq_len: 32,
            ..Default::default()
        };
        // A sampled request takes ordinary steps.
        let mut batcher = ContinuousBatcher::new(&model, config, NonZeroUsize::new(8).unwrap()).await?;
        batcher.submit_with_sampling(vec![U24::new(1)], 4, Sampling::new(0.8, 1., Some(7))?)?;
        while !batcher.is_idle() {
            batcher.step().await?;
        }
        assert!(model.blocks.borrow().is_empty());
        // So does a request whose caller decides after each token.
        let held = batcher.submit(vec![U24::new(1)], 4)?;
        batcher.single_steps(held)?;
        while !batcher.is_idle() {
            assert!(batcher.step().await?.tokens.len() <= 1);
        }
        assert!(model.blocks.borrow().is_empty());
        assert!(batcher.single_steps(held).is_err());
        // Two streams share each forward; the one left alone then drafts.
        let short = batcher.submit(vec![U24::new(1)], 3)?;
        let long = batcher.submit(vec![U24::new(9)], 12)?;
        let mut tokens = std::collections::BTreeMap::<u64, Vec<u32>>::new();
        while !batcher.is_idle() {
            let alone = batcher.lanes.iter().filter(|slot| slot.request().is_some()).count() == 1;
            let before = model.blocks.borrow().len();
            for token in batcher.step().await?.tokens {
                tokens.entry(token.request.0).or_default().push(token.token.get());
            }
            assert!(alone || model.blocks.borrow().len() == before);
        }
        assert_eq!(tokens[&short.0], [2, 3, 4]);
        assert_eq!(tokens[&long.0], (10..22).collect::<Vec<_>>());
        assert!(!model.blocks.borrow().is_empty());
        Ok(())
    }
}
