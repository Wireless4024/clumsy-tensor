//! Type erasure once at model construction, not a model match in every lane operation.
use super::{
    Logits,
    TransformerModel,
};
use crate::decoder::{
    CacheNamespace,
    CacheState,
    CacheUsage,
    CheckpointCore,
    ContinuousBatcher,
    DecoderConfig,
    DecoderInfo,
    GenerationCheckpoint,
    GenerationContextId,
    GenerationLimits,
    GenerationStep,
    GenerationUsage,
    KvFormat,
    LaneInput,
    PreparationCase,
    PreparationReport,
    ReplayStats,
    RequestId,
    ResumeContext,
    Sampling,
    TokenDecoder,
    TokenModel,
    workload::WorkloadObserver,
};
use crate::{
    PreparedLaneInput,
    PreparedPrompt,
};
use anyhow::Context;
use clumsy_nn::{
    Device,
    Placement,
    Result,
    Tensor,
    U24,
};
type Future<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + 'a>>;

pub(super) trait Lanes {
    fn set_workload_observer(&mut self, observer: Option<WorkloadObserver>) -> Result<()>;
    fn config(&self) -> DecoderConfig;
    fn info(&self, lane: u32) -> Result<DecoderInfo>;
    fn usage(&self) -> CacheUsage;
    fn reset(&mut self, lane: u32) -> Result<()>;
    fn clear(&mut self);
    fn invalidate_replay(&mut self);
    fn prepare_inference<'a>(&'a mut self, cases: &'a [PreparationCase]) -> Future<'a, Result<PreparationReport>>;
    fn set_enabled(&mut self, lane: u32, enabled: bool) -> Result<()>;
    fn evict_host(&mut self, lane: u32) -> Result<()>;
    fn reuse_prefix(&mut self, lane: u32, tokens: &[U24]) -> Result<u32>;
    fn replay_stats(&self) -> ReplayStats;
    fn download(&mut self, lane: u32) -> Future<'_, Result<()>>;
    fn offload(&mut self, lane: u32) -> Future<'_, Result<()>>;
    fn restore(&mut self, lane: u32) -> Future<'_, Result<()>>;
    fn fork(&mut self, source: u32, lane: u32) -> Future<'_, Result<()>>;
    fn append<'a>(&'a mut self, inputs: &'a [LaneInput<'a>], logits: Logits) -> Future<'a, Result<Tensor>>;
    fn append_prepared<'a>(
        &'a mut self,
        inputs: &'a [PreparedLaneInput<'a>],
        logits: Logits,
    ) -> Future<'a, Result<Tensor>>;
}
impl<M: TokenModel> Lanes for TokenDecoder<'_, M> {
    fn set_workload_observer(&mut self, observer: Option<WorkloadObserver>) -> Result<()> {
        self.set_workload_observer(observer)
    }
    fn config(&self) -> DecoderConfig {
        self.config()
    }
    fn info(&self, lane: u32) -> Result<DecoderInfo> {
        self.info(lane)
    }
    fn usage(&self) -> CacheUsage {
        self.usage()
    }
    fn reset(&mut self, lane: u32) -> Result<()> {
        self.reset(lane)
    }
    fn clear(&mut self) {
        self.clear();
    }
    fn invalidate_replay(&mut self) {
        self.invalidate_replay();
    }
    fn prepare_inference<'a>(&'a mut self, cases: &'a [PreparationCase]) -> Future<'a, Result<PreparationReport>> {
        Box::pin(self.prepare_inference(cases))
    }
    fn set_enabled(&mut self, lane: u32, enabled: bool) -> Result<()> {
        self.set_enabled(lane, enabled)
    }
    fn evict_host(&mut self, lane: u32) -> Result<()> {
        self.evict_host(lane)
    }
    fn reuse_prefix(&mut self, lane: u32, tokens: &[U24]) -> Result<u32> {
        self.reuse_prefix(lane, tokens)
    }
    fn replay_stats(&self) -> ReplayStats {
        self.cache().replay_stats()
    }
    fn download(&mut self, lane: u32) -> Future<'_, Result<()>> {
        Box::pin(self.download(lane))
    }
    fn offload(&mut self, lane: u32) -> Future<'_, Result<()>> {
        Box::pin(self.offload(lane))
    }
    fn restore(&mut self, lane: u32) -> Future<'_, Result<()>> {
        Box::pin(self.restore(lane))
    }
    fn fork(&mut self, source: u32, lane: u32) -> Future<'_, Result<()>> {
        Box::pin(self.fork(source, lane))
    }
    fn append<'a>(&'a mut self, inputs: &'a [LaneInput<'a>], logits: Logits) -> Future<'a, Result<Tensor>> {
        Box::pin(self.append_with(inputs, logits))
    }
    fn append_prepared<'a>(
        &'a mut self,
        inputs: &'a [PreparedLaneInput<'a>],
        logits: Logits,
    ) -> Future<'a, Result<Tensor>> {
        Box::pin(self.append_prepared(inputs, logits))
    }
}
pub(super) trait Runtime {
    fn bind_cache_namespace(&mut self, namespace: CacheNamespace) -> Result<()>;
    fn vocab_size(&self) -> usize;
    fn max_seq_len(&self) -> usize;
    fn forward<'a>(&'a self, tokens: &'a [U24], logits: Logits) -> Future<'a, Result<Tensor>>;
    fn forward_prepared<'a>(&'a self, prompt: &'a PreparedPrompt, logits: Logits) -> Future<'a, Result<Tensor>>;
    fn lanes(&self) -> Result<&dyn Lanes>;
    fn lanes_mut(&mut self) -> Result<&mut dyn Lanes>;
    fn enable_native_replay(&mut self, placement: Placement) -> Result<Device>;
    fn disable_native_replay(&mut self);
    fn reset_kv_cache(&mut self, format: KvFormat) -> Future<'_, Result<()>>;
    fn into_generator(
        self: Box<Self>,
        prefill_chunk_size: std::num::NonZeroUsize,
        eos_tokens: Option<Vec<U24>>,
    ) -> Result<Box<dyn Generator>>;
}
pub(super) trait Generator {
    fn set_backing_store(&mut self, store: crate::decoder::BackingStore) -> Result<()>;
    fn backing_store(&self) -> crate::decoder::BackingStore;
    fn transfer_retirement(&self) -> crate::decoder::TransferRetirement;
    fn cancel_all(&mut self);
    fn host_resources(&self) -> Result<clumsy_nn::resource::Bundle>;
    fn import_resources(&self, checkpoint: &CheckpointCore) -> Result<clumsy_nn::resource::Bundle>;
    fn has_maintenance(&self) -> bool;
    fn maintenance(&mut self) -> Future<'_, Result<()>>;
    fn quiesce(&mut self) -> Future<'_, Result<()>>;
    fn set_limits(&mut self, limits: GenerationLimits) -> Result<()>;
    fn generation_usage(&self) -> GenerationUsage;
    fn force_tokens(&mut self, request: RequestId, tokens: &[U24]) -> Result<()>;
    fn single_steps(&mut self, request: RequestId) -> Result<()>;
    fn add_stop_tokens(&mut self, tokens: &[U24]) -> Result<()>;
    fn evict_prefix(&mut self, tokens: &[U24], retain_tokens: usize) -> usize;
    fn submit(&mut self, prompt: Vec<U24>, max_new_tokens: u32, sampling: Sampling) -> Result<RequestId>;
    fn submit_retained(
        &mut self,
        prompt: Vec<U24>,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)>;
    fn submit_retained_with_checkpoint(
        &mut self,
        prompt: Vec<U24>,
        stable_prefix_tokens: usize,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)>;
    fn export_context_host_bytes(&self, context: GenerationContextId) -> Result<Option<u64>>;
    fn export_context(&mut self, context: GenerationContextId) -> Future<'_, Result<Option<GenerationCheckpoint>>>;
    fn import_context<'a>(
        &'a mut self,
        checkpoint: &'a GenerationCheckpoint,
    ) -> Future<'a, Result<GenerationContextId>>;
    fn export_request(&mut self, request: RequestId, acknowledged_tokens: u32) -> Future<'_, Result<CheckpointCore>>;
    fn import_request<'a>(
        &'a mut self,
        checkpoint: &'a CheckpointCore,
    ) -> Future<'a, Result<(RequestId, Option<GenerationContextId>)>>;
    fn submit_prepared(&mut self, prompt: PreparedPrompt, max_new_tokens: u32, sampling: Sampling)
    -> Result<RequestId>;
    fn submit_retained_prepared(
        &mut self,
        prompt: PreparedPrompt,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)>;
    fn submit_retained_prepared_with_checkpoint(
        &mut self,
        prompt: PreparedPrompt,
        stable_prefix_tokens: usize,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)>;
    fn resume_context(
        &mut self,
        context: GenerationContextId,
        prompt: Vec<U24>,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<ResumeContext>;
    fn resume_context_with_checkpoint(
        &mut self,
        context: GenerationContextId,
        prompt: Vec<U24>,
        stable_prefix_tokens: usize,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<ResumeContext>;
    fn release_context(&mut self, context: GenerationContextId) -> bool;
    fn cancel(&mut self, request: RequestId) -> bool;
    fn is_idle(&self) -> bool;
    fn usage(&self) -> CacheUsage;
    fn replay_stats(&self) -> ReplayStats;
    fn step(&mut self) -> Future<'_, Result<GenerationStep>>;
}
impl<M: TokenModel> Generator for ContinuousBatcher<'_, M> {
    fn set_backing_store(&mut self, store: crate::decoder::BackingStore) -> Result<()> {
        self.set_backing_store(store)
    }
    fn backing_store(&self) -> crate::decoder::BackingStore {
        self.backing_store()
    }
    fn transfer_retirement(&self) -> crate::decoder::TransferRetirement {
        self.transfer_retirement()
    }
    fn cancel_all(&mut self) {
        self.cancel_all()
    }
    fn host_resources(&self) -> Result<clumsy_nn::resource::Bundle> {
        self.host_resources()
    }
    fn import_resources(&self, checkpoint: &CheckpointCore) -> Result<clumsy_nn::resource::Bundle> {
        self.import_resources_core(checkpoint)
    }
    fn has_maintenance(&self) -> bool {
        self.has_maintenance()
    }
    fn maintenance(&mut self) -> Future<'_, Result<()>> {
        Box::pin(self.maintenance())
    }
    fn quiesce(&mut self) -> Future<'_, Result<()>> {
        Box::pin(self.quiesce())
    }
    fn set_limits(&mut self, limits: GenerationLimits) -> Result<()> {
        self.set_limits(limits)
    }
    fn generation_usage(&self) -> GenerationUsage {
        self.generation_usage()
    }
    fn force_tokens(&mut self, request: RequestId, tokens: &[U24]) -> Result<()> {
        self.force_tokens(request, tokens)
    }
    fn single_steps(&mut self, request: RequestId) -> Result<()> {
        self.single_steps(request)
    }
    fn submit_retained(
        &mut self,
        prompt: Vec<U24>,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)> {
        self.submit_retained(prompt, max_new_tokens, sampling)
    }
    fn submit_retained_with_checkpoint(
        &mut self,
        prompt: Vec<U24>,
        stable_prefix_tokens: usize,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)> {
        self.submit_retained_with_checkpoint(prompt, stable_prefix_tokens, max_new_tokens, sampling)
    }
    fn export_context_host_bytes(&self, context: GenerationContextId) -> Result<Option<u64>> {
        self.export_context_host_bytes(context)
    }
    fn export_context(&mut self, context: GenerationContextId) -> Future<'_, Result<Option<GenerationCheckpoint>>> {
        Box::pin(self.export_context(context))
    }
    fn import_context<'a>(
        &'a mut self,
        checkpoint: &'a GenerationCheckpoint,
    ) -> Future<'a, Result<GenerationContextId>> {
        Box::pin(self.import_context(checkpoint))
    }
    fn export_request(&mut self, request: RequestId, acknowledged_tokens: u32) -> Future<'_, Result<CheckpointCore>> {
        Box::pin(self.export_request_core(request, acknowledged_tokens))
    }
    fn import_request<'a>(
        &'a mut self,
        checkpoint: &'a CheckpointCore,
    ) -> Future<'a, Result<(RequestId, Option<GenerationContextId>)>> {
        Box::pin(self.import_request_core(checkpoint))
    }
    fn add_stop_tokens(&mut self, tokens: &[U24]) -> Result<()> {
        self.add_stop_tokens(tokens)
    }
    fn evict_prefix(&mut self, tokens: &[U24], retain_tokens: usize) -> usize {
        self.evict_prefix(tokens, retain_tokens)
    }
    fn submit(&mut self, prompt: Vec<U24>, max_new_tokens: u32, sampling: Sampling) -> Result<RequestId> {
        self.submit_with_sampling(prompt, max_new_tokens, sampling)
    }
    fn submit_prepared(
        &mut self,
        prompt: PreparedPrompt,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<RequestId> {
        self.submit_prepared_with_sampling(prompt, max_new_tokens, sampling)
    }
    fn submit_retained_prepared(
        &mut self,
        prompt: PreparedPrompt,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)> {
        self.submit_retained_prepared(prompt, max_new_tokens, sampling)
    }
    fn submit_retained_prepared_with_checkpoint(
        &mut self,
        prompt: PreparedPrompt,
        stable_prefix_tokens: usize,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<(RequestId, GenerationContextId)> {
        self.submit_retained_prepared_with_checkpoint(prompt, stable_prefix_tokens, max_new_tokens, sampling)
    }
    fn resume_context(
        &mut self,
        context: GenerationContextId,
        prompt: Vec<U24>,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<ResumeContext> {
        self.resume_context(context, prompt, max_new_tokens, sampling)
    }
    fn resume_context_with_checkpoint(
        &mut self,
        context: GenerationContextId,
        prompt: Vec<U24>,
        stable_prefix_tokens: usize,
        max_new_tokens: u32,
        sampling: Sampling,
    ) -> Result<ResumeContext> {
        self.resume_context_with_checkpoint(context, prompt, stable_prefix_tokens, max_new_tokens, sampling)
    }
    fn release_context(&mut self, context: GenerationContextId) -> bool {
        self.release_context(context)
    }
    fn cancel(&mut self, request: RequestId) -> bool {
        self.cancel(request)
    }
    fn is_idle(&self) -> bool {
        self.is_idle()
    }
    fn usage(&self) -> CacheUsage {
        self.decoder().usage()
    }
    fn replay_stats(&self) -> ReplayStats {
        self.decoder().cache().replay_stats()
    }
    fn step(&mut self) -> Future<'_, Result<GenerationStep>> {
        Box::pin(self.step())
    }
}
// The runtime is already boxed; boxing its cached variant adds another allocation.
#[allow(clippy::large_enum_variant)]
enum Engine<M: TokenModel + 'static> {
    Uncached(M),
    Cached(TokenDecoder<'static, M>),
}
impl<M: TokenModel + TransformerModel + 'static> Engine<M> {
    fn model(&self) -> &M {
        match self {
            Self::Uncached(model) => model,
            Self::Cached(decoder) => decoder.model(),
        }
    }
}
#[cfg_attr(feature = "fastrace", fastrace::trace(name = "model.runtime_init"))]
pub(super) async fn runtime<M: TokenModel + TransformerModel + 'static>(
    model: M,
    config: Option<DecoderConfig>,
) -> Result<Box<dyn Runtime>> {
    log::debug!(
        "runtime_initializing cached={} lanes={} context={}",
        config.is_some(),
        config.map_or(0, |config| config.lane_count),
        config.map_or(0, |config| config.max_seq_len)
    );
    Ok(Box::new(if let Some(config) = config {
        Engine::Cached(TokenDecoder::owned(model, config).await?)
    } else {
        Engine::Uncached(model)
    }))
}
impl<M: TokenModel + TransformerModel + 'static> Runtime for Engine<M> {
    fn bind_cache_namespace(&mut self, namespace: CacheNamespace) -> Result<()> {
        match self {
            Self::Cached(decoder) => decoder.bind_cache_namespace(namespace),
            Self::Uncached(_) => Ok(()),
        }
    }
    fn vocab_size(&self) -> usize {
        TransformerModel::vocab_size(self.model())
    }
    fn max_seq_len(&self) -> usize {
        TransformerModel::max_seq_len(self.model())
    }
    fn forward<'a>(&'a self, tokens: &'a [U24], logits: Logits) -> Future<'a, Result<Tensor>> {
        Box::pin(crate::decoder::tuning::full_forward(
            self.model(),
            tokens,
            None,
            logits,
            move || self.model().forward(tokens, logits),
        ))
    }
    fn forward_prepared<'a>(&'a self, prompt: &'a PreparedPrompt, logits: Logits) -> Future<'a, Result<Tensor>> {
        Box::pin(crate::decoder::tuning::full_forward(
            self.model(),
            prompt.tokens(),
            Some(prompt),
            logits,
            move || self.model().forward_prepared(prompt, logits),
        ))
    }
    fn lanes(&self) -> Result<&dyn Lanes> {
        match self {
            Self::Cached(decoder) => Some(decoder as &dyn Lanes),
            Self::Uncached(_) => None,
        }
        .context("no inference lanes were configured at load time")
    }
    fn lanes_mut(&mut self) -> Result<&mut dyn Lanes> {
        match self {
            Self::Cached(decoder) => Some(decoder as &mut dyn Lanes),
            Self::Uncached(_) => None,
        }
        .context("no inference lanes were configured at load time")
    }
    fn enable_native_replay(&mut self, placement: Placement) -> Result<Device> {
        let model = match self {
            Self::Uncached(model) => model,
            Self::Cached(decoder) => decoder.owned_model_mut(),
        };
        model.enable_native_replay(placement)
    }
    fn disable_native_replay(&mut self) {
        let model = match self {
            Self::Uncached(model) => model,
            Self::Cached(decoder) => decoder.owned_model_mut(),
        };
        model.disable_native_replay();
    }
    fn reset_kv_cache(&mut self, format: KvFormat) -> Future<'_, Result<()>> {
        Box::pin(async move {
            match self {
                Self::Cached(decoder) => decoder.reset_kv_cache(format).await,
                Self::Uncached(_) => anyhow::bail!("no inference lanes were configured at load time"),
            }
        })
    }
    fn into_generator(
        self: Box<Self>,
        prefill_chunk_size: std::num::NonZeroUsize,
        eos_tokens: Option<Vec<U24>>,
    ) -> Result<Box<dyn Generator>> {
        match *self {
            Self::Cached(decoder) => Ok(Box::new(ContinuousBatcher::from_decoder(
                decoder,
                prefill_chunk_size,
                eos_tokens,
            )?)),
            Self::Uncached(_) => {
                anyhow::bail!("generation requires inference lanes configured at load time")
            }
        }
    }
}
