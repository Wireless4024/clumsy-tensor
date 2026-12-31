//! Architecture selection and a shared forward over the concrete model owners.
//! Loading selects parameter ownership; output rows do not select gradient mode.
use crate::decoder::{
    CacheUsage,
    DecoderConfig,
    DecoderInfo,
    GenerationCheckpoint,
    GenerationContextId,
    GenerationStep,
    KvFormat,
    LaneInput,
    PreparationCase,
    PreparationReport,
    ReplayStats,
    RequestId,
    ResumeContext,
    Submission,
    TokenModel,
};
use crate::image::{
    ImageAssets,
    ImageInput,
    ImageLoadOptions,
};
use crate::{
    PreparedInput,
    PreparedLaneInput,
    PreparedPrompt,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::tuning::{
    ModelProfile,
    ProfileContext,
};
use clumsy_nn::{
    DType,
    Device,
    LoadMode,
    Parameters,
    Placement,
    PlacementProfile,
    Result,
    SourceArchive,
    Tensor,
    U24,
    VarStore,
    WeightBlocks,
};
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use std::{
    future::Future,
    path::Path,
    rc::Rc,
};
#[cfg(test)]
mod backward_tests;
pub(crate) mod checkpoint;
mod encoding;
pub use encoding::{
    EncodingFormat,
    EncodingFormatDescription,
    EncodingOptions,
    EncodingPreset,
    EncodingPresetDescription,
    EncodingRole,
    ProjectionEncoding,
};
#[cfg(feature = "ggml")]
pub(crate) mod gguf;
mod loading;
mod registry;
mod runtime;
pub(crate) type ModelFuture<'a, T> = std::pin::Pin<Box<dyn Future<Output = Result<T>> + 'a>>;

pub use loading::ResidentOptions;
pub(crate) use loading::{
    ComponentWeights,
    ResidentLoading,
    StreamingLoad,
    TranscriptionSource,
    text,
    tower,
};
pub(crate) use registry::{
    AdapterFuture,
    Architecture,
    ModelConfig,
    ModelLoadFuture,
    registered_architectures,
};
pub use registry::{
    ArchiveConfig,
    ModelCapabilities,
    TransformerConfig,
    UnsupportedArchiveFormat,
};
#[cfg(feature = "ggml")]
pub(crate) use registry::{
    GgufRegistration,
    gguf_config,
};

/// Source backing for streamed immutable weights, separate from CPU execution.
#[derive(Clone, Copy, Debug)]
pub enum WeightSource {
    Pinned { budget: u64 },
    Disk,
}
impl WeightSource {
    fn validate(self) -> Result<()> {
        if let Self::Pinned { budget } = self {
            ensure!(
                budget > 0,
                "pinned weights require a positive host budget; select Disk explicitly for disk streaming"
            );
        }
        Ok(())
    }
}
/// Hard default-device weight limit. KV, activations and host staging are separate.
/// Two reusable slots overlap the current cluster with the incoming cluster.
#[derive(Clone, Copy, Debug)]
pub struct WeightStreaming {
    pub budget_bytes: u64,
    pub slots: usize,
    pub source: WeightSource,
}

pub(crate) fn graph_capture_enabled() -> Result<bool> {
    match std::env::var("CLUMSY_GRAPH_CAPTURE") {
        Ok(value) => match value.trim() {
            "1" | "true" => Ok(true),
            "0" | "false" => Ok(false),
            _ => anyhow::bail!("invalid CLUMSY_GRAPH_CAPTURE; expected 0/false or 1/true"),
        },
        Err(std::env::VarError::NotPresent) => Ok(true),
        Err(error) => Err(error).context("invalid CLUMSY_GRAPH_CAPTURE; expected 0/false or 1/true"),
    }
}

/// Select output rows without changing causal context or gradient recording.
/// Every logits result is rank 2, `[rows, vocabulary]`, including single-row
/// results: `All` keeps each appended row and `Last` one row per sequence or lane.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Logits {
    All,
    Last,
}

/// One complete batch-one causal sequence with fresh model-owned state.
///
/// Returns `[tokens.len(), vocabulary]` for All or `[1, vocabulary]` for Last.
/// Both use the same layers as cached decoding. Training adds a loss and ordinary
/// Tensor backward; `no_grad` suppresses recording without changing output rows.
/// Parameter setup and backward qualification remain separate from this interface.
/// Token IDs are packed U24 values; the maximum value is reserved for masked labels,
/// not an input token. Convert external u32 IDs with `U24::checked` before calling.
#[allow(async_fn_in_trait)]
pub trait TransformerModel {
    async fn forward(&self, tokens: &[U24], logits: Logits) -> Result<Tensor>;
    /// Score a complete text sequence for supervised fine-tuning. Supply labels
    /// aligned with the inputs; [`causal_lm_loss`] validates and shifts them once.
    /// Skip all-masked sequences in optimizer loops.
    async fn sft_loss(&self, tokens: &[U24], labels: &[U24]) -> Result<Tensor> {
        let logits = self.forward(tokens, Logits::All).await?;
        causal_lm_loss(&logits, labels).await
    }
    /// Fresh-state execution of a family-prepared projected-image prompt.
    async fn forward_prepared(&self, _prompt: &PreparedPrompt, _logits: Logits) -> Result<Tensor> {
        anyhow::bail!("projected image input is not supported by this model")
    }
}

/// Next-token mean cross-entropy over all-row logits. Labels align with input
/// tokens: row i predicts labels[i+1], and the final row is masked. `U24::MAX`
/// masks labels, not attention context. An all-masked mean is NaN with zero gradients.
pub async fn causal_lm_loss(logits: &Tensor, labels: &[U24]) -> Result<Tensor> {
    ensure!(
        logits.layout().rank() == 2 && logits.layout().dim(0) == labels.len(),
        "labels must align with all-token logits"
    );
    let vocab = logits.layout().dim(1);
    crate::input::validate_labels(labels, vocab)?;
    let targets = labels
        .iter()
        .skip(1)
        .copied()
        .chain([U24::new(U24::MAX)])
        .collect::<Vec<_>>();
    let targets = Tensor::from_slice_on(&targets, &[targets.len()], &logits.device().to_owned()).await?;
    cross_entropy(&logits.to_dtype(DType::F32).await?, &targets, -1, Reduction::Mean).await
}

/// Explicit loading policy. The default is resident inference on the supplied
/// device. `placement` uses the existing resident group-prefix/range syntax;
/// only SmolLM3 currently qualifies multi-device execution. SmolLM3, Qwen3.5,
/// and Gemma4 admit first-order text training. Resident dense BF16 Qwen3.5
/// and Gemma4 also admit training with their paired still-image towers.
/// Placement and KV format are explicit. Supported SmolLM3 inference enables
/// native replay unless `CLUMSY_GRAPH_CAPTURE=0` disables it.
/// Inference requires `lanes: Some(config)`; training can omit cached lanes.
/// `kv_format: None` uses the registered inference default, or BF16 for training.
/// Explicit requests are never downgraded. Select `Some(KvFormat::Bf16)` for
/// dense history observation, host transfer or BF16 reference comparisons.
/// `weight_block_bytes` defaults to compact packed uploads of up to 256 MiB per
/// block, or None with `unpacked-weights`. Larger tensors stay dedicated. Set None
/// to opt out per load. Training ignores packing and keeps mutable weights.
/// Packing uses the models' declared groups, including nested layer weights.
/// Native inference reads portable files directly into two reusable 16 MiB
/// registered slots per execution owner; cooperative waits allow reads to overlap
/// uploads. Memory archives, CPU and explicit vendor I/O retain ordinary imports. GPU completion
/// policy changes waiting behavior without disabling the loader or streaming APIs.
/// `weight_streaming` selects a hard default-device weight ceiling and overrides
/// resident block sizing. Smol's decoder groups share one execution owner;
/// explicit non-layer placement remains independent. Qwen3.5 rolls whole decoder
/// layers on one owner, keeping the embedding, head and final norm resident.
/// Streaming is eager text inference without a drafter. It requires a local
/// async file runtime and excludes KV/activation memory from the weight budget.
#[derive(Clone, Debug)]
pub struct ModelLoadOptions {
    pub mode: LoadMode,
    /// Train only these dense weights. Other parameters remain in the resident
    /// model and its save, without autograd leaves or optimizer moments.
    pub full_rank: Option<clumsy_nn::FullRank>,
    /// Exact Linear scopes, e.g. `model.layers.3.self_attn.k_proj` or, on a paired
    /// Qwen3.5 image model, `model.visual.merger.linear_fc2`.
    /// Train dense projections in `weight_qat_format`, or GGUF projections in their own source formats.
    /// All other weights remain frozen, including embeddings and the output head.
    pub weight_qat: Box<[Box<str>]>,
    /// Explicit deployment encoding for the selected dense BF16 weights. Leave unset for GGUF.
    pub weight_qat_format: Option<clumsy_compute::encoding::QuantizedFormat>,
    /// Trainable-only native QAT export to apply to its original GGUF for inference.
    pub qat_replacements: Option<std::path::PathBuf>,
    /// Adapters on resident built-in Linear projections. Targets are exact
    /// scopes such as `model.layers.0.self_attn.v_proj`. F32 factors are
    /// separate from the frozen checkpoint, including packed Q8_0 weights. A
    /// training load trains them; an inference load applies saved ones and
    /// requires `lora_factors`.
    pub lora: Option<clumsy_nn::LoraConfig>,
    /// Saved values for every factor `lora` selects. An inference load adds
    /// them as frozen residuals beside the base weights in every forward,
    /// cached decoding included; nothing is merged. A training load starts
    /// from them instead of fresh factors. Models that support this on an
    /// inference load report `ModelCapabilities::inference_adapters`.
    pub lora_factors: Option<clumsy_nn::LoraFactors>,
    /// A saved adapter that supplies `lora` and `lora_factors`, so neither may
    /// be set beside it. The model's configuration maps the adapter's module
    /// paths onto its projections when the load opens the base weights, and the
    /// factors are read again for each load of a [`crate::ModelLoadPlan`]. The
    /// rules of `lora_factors` apply: an adapter the model cannot apply in full
    /// fails the load by name.
    pub adapter: Option<crate::AdapterSource>,
    /// Recompute uncached Qwen3.5 or Gemma 4 decoder blocks during resident LoRA backward.
    /// Image rows of a prepared prompt are decoder rows like any other; the vision
    /// tower's own blocks keep their activations.
    pub activation_checkpointing: bool,
    pub placement: String,
    /// Complete policy, mutually exclusive with nonempty `placement`. Overrides
    /// weight_block_bytes. Single-owner models retain their existing "model"
    /// owner; this does not enable multi-device placement for those models.
    pub placement_profile: Option<PlacementProfile>,
    /// Retain construction groups and scope ordinary model execution under this
    /// profile. Attachment is independent of tuning effort, including bypass;
    /// measured search still requires an explicit `do_tuning` scope.
    pub tuning_profile: Option<ModelProfile>,
    pub lanes: Option<DecoderConfig>,
    pub kv_format: Option<KvFormat>,
    pub weight_block_bytes: Option<u64>,
    pub weight_streaming: Option<WeightStreaming>,
    /// Limits on declared model/state/loading backing; not a total RSS limit.
    pub phase_memory: clumsy_nn::resource::MemoryPolicy,
    /// Caller-owned host backing that remains live during this load. It counts
    /// toward the managed host cap but is not retained by the returned model.
    pub retained_host_bytes: u64,
    /// Live backing of a peer for this attempt only, never a captured source.
    pub retained_peer: Option<crate::pretrained::RetainedPeer>,
    pub progress: Option<crate::progress::LoadProgress>,
    /// Explicit visual component loading. Text-only loads leave this absent.
    pub images: Option<ImageLoadOptions>,
    /// The drafter of an inference load's generator. A training load has no
    /// drafter and rejects [`Drafter::Mtp`] and [`Drafter::Dspark`].
    pub drafting: DraftOptions,
    /// A local dense safetensors file, index or directory that holds the
    /// drafter's weights. A DSpark draft model, which its `config.json` beside
    /// the weights declares, attaches whole and drafts as [`Drafter::Dspark`].
    /// For [`Drafter::Mtp`], Qwen3.5 takes the donor's `mtp.*` tensors;
    /// SmolLM3 takes a head containing only `fc.weight` and `norm.weight`.
    /// Gemma 4 takes a compatible `Gemma4AssistantForCausalLM` with its own
    /// config, all-shared attention blocks, and ordered vocabulary projection.
    /// SmolLM3 requires resident inference weights. Its heads keep their own
    /// state in BF16 independently of the target cache. An explicit donor must load; shape compatibility does not
    /// establish that it was trained with this target.
    pub draft_model: Option<std::path::PathBuf>,
}
/// What proposes tokens ahead of the model during generation. The model checks
/// every proposal in one forward and keeps the ones that match its own greedy
/// choices, so a drafter proposes and never decides. That forward rounds
/// differently from a single step, which can change the choice between two
/// tokens the model scores within rounding of each other.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Drafter {
    /// Use the named donor if present. Otherwise Qwen3.5 prefers an embedded
    /// DSpark over MTP, SmolLM3 checks only its one-step MTP, and Gemma 4
    /// checks for its assistant. No compatible head means ordinary decoding.
    #[default]
    Auto,
    /// No drafter. A head in the checkpoint is not loaded and keeps no history.
    None,
    /// The checkpoint's multi-token prediction head. The load fails when the
    /// checkpoint has none this load can use.
    Mtp,
    /// A DSpark draft model from the checkpoint or [`ModelLoadOptions::draft_model`].
    /// The load fails without one.
    Dspark,
}
/// Proposal capacity of the declared head, after applying checkpoint limits.
/// A generation step can use fewer proposals, or none, depending on the request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "kind", content = "capacity", rename_all = "snake_case")]
pub enum DraftHeadInfo {
    None,
    Mtp(usize),
    Dspark(usize),
}
impl DraftHeadInfo {
    pub fn capacity(self) -> usize {
        match self {
            Self::None => 0,
            Self::Mtp(n) | Self::Dspark(n) => n,
        }
    }
}

/// Candidate from local headers only. A matching family still needs the
/// target's declaration to check geometry, layouts and attached weights.
#[derive(Debug, serde::Serialize)]
pub struct DraftCandidate {
    pub kind: &'static str,
    pub targets: &'static [&'static str],
    pub ceiling: usize,
    pub donor_only: bool,
}

fn draft_config(path: &std::path::Path) -> Result<Option<(Vec<u8>, serde_json::Value)>> {
    let config = if path.is_dir() {
        path.join("config.json")
    } else {
        path.with_file_name("config.json")
    };
    let config = if let Some(bytes) = clumsy_nn::Sidecar::Config.optional_bytes(&config)? {
        let value = serde_json::from_slice::<serde_json::Value>(&bytes)
            .with_context(|| format!("parse {}", config.display()))?;
        Some((bytes, value))
    } else {
        None
    };
    Ok(config)
}

impl DraftCandidate {
    pub async fn inspect(path: &std::path::Path) -> Result<Option<Self>> {
        use crate::{
            gemma::gemma4,
            qwen::qwen3_5,
            smollm::smollm3,
        };
        let archive = SourceArchive::open(path).await?;
        let names = archive.tensors();
        let limit = DraftOptions::MAX_TOKENS;
        if let Some((bytes, config)) = draft_config(path)? {
            if crate::dspark::Config::describes(&config) {
                let config = serde_json::from_slice::<crate::dspark::Config>(&bytes)?;
                config.validate()?;
                return Ok(Some(Self {
                    kind: "draft-dspark",
                    targets: &[smollm3::MODEL_TYPE, qwen3_5::MODEL_TYPE],
                    ceiling: limit.min(config.block_size),
                    donor_only: true,
                }));
            }
            if config["model_type"] == "gemma4_assistant" {
                return Ok(Some(Self {
                    kind: "draft-mtp",
                    targets: &[gemma4::MODEL_TYPE],
                    ceiling: limit,
                    donor_only: true,
                }));
            }
        }
        if smollm3::one_step_donor(&archive) {
            return Ok(Some(Self {
                kind: "draft-mtp",
                targets: &[smollm3::MODEL_TYPE],
                ceiling: 1,
                donor_only: true,
            }));
        }
        Ok(
            (names.contains_key("mtp.fc.weight") && names.keys().any(|key| key.starts_with("mtp.layers."))).then(
                || Self {
                    kind: "draft-mtp",
                    targets: &[qwen3_5::MODEL_TYPE],
                    ceiling: limit,
                    donor_only: names.keys().all(|name| name.starts_with("mtp.")),
                },
            ),
        )
    }
}

/// Drafting policy of an inference load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftOptions {
    pub drafter: Drafter,
    /// Most tokens proposed per round, 1 to [`Self::MAX_TOKENS`]. `None` is
    /// the default of the drafter the load ends up with: [`Self::MTP_TOKENS`]
    /// for a Qwen3.5 MTP head or a Gemma 4 assistant, [`Self::DSPARK_TOKENS`]
    /// for a DSpark draft model. A DSpark model never proposes more than its
    /// block size, and SmolLM3's one-step MTP head proposes one token whatever
    /// this says.
    pub max_tokens: Option<usize>,
}
impl DraftOptions {
    /// The largest [`Self::max_tokens`]. A round reaches its consumer as one
    /// generation step of up to one more token than this, which bounds the
    /// burst a token stream has to absorb.
    pub const MAX_TOKENS: usize = 16;
    /// Proposals per round of a Qwen3.5 MTP head or a Gemma 4 assistant unless
    /// the load says otherwise. The head runs once per proposal and its later
    /// proposals are kept less often.
    pub const MTP_TOKENS: usize = 2;
    /// Proposals per round of a DSpark draft model unless the load says
    /// otherwise or its block is smaller. One pass of its layers proposes them all, a Markov step
    /// each, and every proposal adds a row to the model's forward.
    pub const DSPARK_TOKENS: usize = 4;
}
impl Default for ModelLoadOptions {
    fn default() -> Self {
        Self {
            mode: LoadMode::Inference,
            full_rank: None,
            weight_qat: Box::default(),
            weight_qat_format: None,
            qat_replacements: None,
            lora: None,
            lora_factors: None,
            adapter: None,
            activation_checkpointing: false,
            placement: String::new(),
            placement_profile: None,
            tuning_profile: None,
            lanes: None,
            kv_format: None,
            weight_block_bytes: ResidentOptions::default().weight_block_bytes,
            weight_streaming: None,
            phase_memory: Default::default(),
            retained_host_bytes: 0,
            retained_peer: None,
            progress: None,
            images: None,
            drafting: Default::default(),
            draft_model: None,
        }
    }
}
impl ModelLoadOptions {
    /// Configure the decoder's projection policy before any Linear binds its
    /// weight. With no new selection, placement restores saved QAT arithmetic
    /// from the source, if present.
    pub(crate) fn decoder_builder(&self, placement: &Placement, prefix: &str) -> Result<clumsy_nn::VarBuilder> {
        self.projection_builder(placement, prefix, None)
    }
    /// A paired model declares the tower and decoder in one placement. Register
    /// their scopes before either binds weights; only actual projections can claim them.
    pub(crate) fn projection_builder(
        &self,
        placement: &Placement,
        decoder: &str,
        vision: Option<&str>,
    ) -> Result<clumsy_nn::VarBuilder> {
        if let Some(config) = &self.lora {
            placement.configure_lora(config)?;
        }
        ensure!(
            self.weight_qat.is_empty() || self.images.is_none() || vision.is_some(),
            "this model does not support paired image weight QAT"
        );
        for scope in &self.weight_qat {
            // A tied output head is a Linear at the token table's scope.
            let local = scope.strip_prefix(decoder).and_then(|s| s.strip_prefix('.'));
            ensure!(
                local.is_some_and(|s| s != "embed_tokens")
                    || vision.is_some_and(|prefix| scope.strip_prefix(prefix).is_some_and(|s| s.starts_with('.'))),
                "{scope} is not a selectable projection"
            );
        }
        placement.configure_qat_projections(&self.weight_qat, self.weight_qat_format)?;
        placement.builder(DType::BF16)
    }
    fn resident_blocks(&self) -> Result<Option<WeightBlocks>> {
        if self.mode == LoadMode::Training {
            return Ok(None);
        }
        if let Some(profile) = &self.placement_profile {
            return Ok(profile.weight_blocks);
        }
        loading::weight_blocks(self.weight_block_bytes)
    }
    pub(crate) fn resolved_placement(&self) -> Result<PlacementProfile> {
        Ok(PlacementProfile {
            weight_blocks: self.resident_blocks()?,
            ..match &self.placement_profile {
                Some(profile) => profile.clone(),
                None => PlacementProfile::from_spec(&self.placement)?,
            }
        })
    }
    /// Capture sidecars in the plan's source, so reloads and cache identities
    /// use the same opened files. Verify replacements against the GGUF alone.
    pub(crate) async fn attach_weight_sources<'a>(
        &mut self,
        mut source: SourceArchive<'a>,
        config: &TransformerConfig,
    ) -> Result<SourceArchive<'a>> {
        if let Some(path) = self.qat_replacements.take() {
            source = source.with_gguf_replacements(SourceArchive::open(&path).await?).await?;
        }
        self.attach_draft_model(&mut source, config).await?;
        Ok(source)
    }
    /// Move the drafter's weights from [`Self::draft_model`] into `source`, so
    /// the model's one placement loads them, and require that drafter from
    /// then on. A DSpark draft model's tensors take the scope
    /// [`crate::dspark::SCOPE`], with a portable [`crate::dspark::CONFIG_KEY`] document.
    async fn attach_draft_model(&mut self, source: &mut SourceArchive<'_>, target: &TransformerConfig) -> Result<()> {
        let Some(path) = self.draft_model.take() else {
            return Ok(());
        };
        let config = draft_config(&path)?;
        let drafter = SourceArchive::open(&path)
            .await
            .with_context(|| format!("open draft model {}", path.display()))?;
        match config {
            Some((bytes, config)) if crate::dspark::Config::describes(&config) => {
                ensure!(
                    self.drafting.drafter != Drafter::Mtp,
                    "draft model {} is a DSpark draft model, not an MTP head",
                    path.display()
                );
                // The metadata value cannot represent duplicate fields. Validate the original document.
                serde_json::from_slice::<crate::dspark::Config>(&bytes)
                    .context("parse the DSpark configuration")
                    .and_then(|config| config.validate())
                    .with_context(|| format!("draft model {}", path.display()))?;
                let count = source
                    .adopt(drafter, |name| {
                        crate::dspark::Drafter::reads(name).then(|| format!("{}{name}", crate::dspark::SCOPE).into())
                    })
                    .with_context(|| format!("take the DSpark draft model {}", path.display()))?;
                ensure!(count != 0, "draft model {} has no tensors", path.display());
                source.attach_metadata(crate::dspark::CONFIG_KEY, config)?;
                self.drafting.drafter = Drafter::Dspark;
            }
            other => {
                ensure!(
                    self.drafting.drafter != Drafter::Dspark,
                    "draft model {} is not a DSpark draft model",
                    path.display()
                );
                target
                    .adopt_mtp(source, drafter, other.map(|(_, value)| value))
                    .with_context(|| format!("attach prediction head {}", path.display()))?;
                self.drafting.drafter = Drafter::Mtp;
            }
        }
        Ok(())
    }
    pub(crate) fn validate(&self, config: &TransformerConfig) -> Result<KvFormat> {
        self.phase_memory.validate()?;
        ensure!(
            self.retained_host_bytes <= isize::MAX as u64,
            "retained host usage exceeds addressable byte extent"
        );
        ensure!(
            (self.phase_memory == Default::default() && self.retained_peer.is_none())
                || (self.mode == LoadMode::Inference && self.weight_streaming.is_none()),
            "phase memory policy requires resident inference loading"
        );
        let capabilities = config.capabilities();
        ensure!(
            self.drafting.drafter == Drafter::None
                || self
                    .drafting
                    .max_tokens
                    .is_none_or(|count| (1..=DraftOptions::MAX_TOKENS).contains(&count)),
            "a drafter proposes 1 to {} tokens per round",
            DraftOptions::MAX_TOKENS
        );
        ensure!(
            (matches!(self.drafting.drafter, Drafter::Auto | Drafter::None) && self.draft_model.is_none())
                || self.mode == LoadMode::Inference,
            "drafting requires inference weights"
        );
        ensure!(
            self.draft_model.is_none() || (self.drafting.drafter != Drafter::None && self.weight_streaming.is_none()),
            "a draft model requires a resident load that drafts"
        );
        ensure!(
            self.adapter.is_none() || (self.lora.is_none() && self.lora_factors.is_none()),
            "an adapter source supplies the LoRA selection and its factors; set either the adapter or lora"
        );
        let adapted = self.lora.is_some() || self.adapter.is_some();
        ensure!(
            self.full_rank.is_none()
                || (self.mode == LoadMode::Training
                    && !adapted
                    && self.weight_qat.is_empty()
                    && self.qat_replacements.is_none()),
            "full-rank selection requires training without adapters or QAT"
        );
        ensure!(
            self.weight_qat_format.is_none() || !self.weight_qat.is_empty(),
            "a deployment encoding requires selected QAT projections"
        );
        if !self.weight_qat.is_empty() || self.qat_replacements.is_some() {
            let training = !self.weight_qat.is_empty();
            ensure!(
                cfg!(feature = "ggml")
                    && (self.mode == LoadMode::Training) == training
                    && (self.qat_replacements.is_none() == training)
                    && !adapted
                    && (self.images.is_none() || (training && self.weight_qat_format.is_some()))
                    && self.weight_streaming.is_none(),
                "weight QAT requires ggml and resident weights without adapters; paired image QAT requires a dense source and an explicit deployment format"
            );
        }
        if self.activation_checkpointing {
            ensure!(
                capabilities.activation_checkpointing
                    && self.mode == LoadMode::Training
                    && adapted
                    && self.weight_streaming.is_none(),
                "activation checkpointing requires resident LoRA training on a supported architecture (got {})",
                config.architecture()
            );
        }
        ensure!(
            self.lora.is_some() || self.lora_factors.is_none(),
            "saved LoRA factors need a LoRA selection"
        );
        if adapted {
            if self.mode == LoadMode::Inference {
                ensure!(
                    self.lora_factors.is_some() || self.adapter.is_some(),
                    "LoRA on an inference load needs saved factors; a training load creates fresh ones"
                );
                ensure!(
                    capabilities.inference_adapters,
                    "LoRA factors on an inference load are not supported for {}",
                    config.architecture()
                );
                ensure!(self.weight_streaming.is_none(), "LoRA requires resident base weights");
            }
            if let Some(lora) = &self.lora {
                lora.check()?;
            }
            let profile = self.resolved_placement()?;
            ensure!(profile.fully_resident(), "LoRA requires resident base weights");
        }
        if self.images.is_some() {
            ensure!(
                self.weight_streaming.is_none(),
                "image loading requires resident weights"
            );
            ensure!(
                self.mode == LoadMode::Inference || config.supports_image_training(),
                "image training requires a supported resident dense visual configuration"
            );
            ensure!(
                config.image_asset_filename().is_some(),
                "{} has no loadable visual component configuration",
                config.architecture()
            );
        }
        ensure!(
            self.placement.is_empty() || self.placement_profile.is_none(),
            "select either inline placement or a placement profile, not both"
        );
        if let Some(streaming) = self.weight_streaming {
            ensure!(
                self.mode == LoadMode::Inference && capabilities.streamed_weights,
                "streamed weights are not supported for {} in {:?} mode",
                config.architecture(),
                self.mode
            );
            ensure!(
                streaming.budget_bytes > 0 && (2..=1024).contains(&streaming.slots),
                "streamed weights require a positive budget and 2..1024 GPU slots"
            );
            streaming.source.validate()?;
            ensure!(
                matches!(self.drafting.drafter, Drafter::Auto | Drafter::None),
                "explicit drafting requires resident weights"
            );
        }
        if let Some(blocks) = self.resident_blocks()? {
            ensure!(
                capabilities.packed_weights,
                "packed weight uploads are not supported for {} in {:?} mode",
                config.architecture(),
                self.mode
            );
            blocks.capacity().context("invalid weight_block_bytes")?;
        }
        if self.mode == LoadMode::Training {
            ensure!(
                capabilities.training,
                "{} training is not supported",
                config.architecture()
            );
        }
        ensure!(
            self.placement.is_empty() || capabilities.resident_placement,
            "resident multi-device placement is not supported for {}",
            config.architecture()
        );
        ensure!(
            self.mode == LoadMode::Training || self.lanes.is_some(),
            "inference loading requires an explicit lane configuration"
        );
        if let Some(lanes) = self.lanes {
            lanes.cache_layout()?;
        }
        capabilities.resolve_kv_format(self.kv_format, self.mode)
    }
}

impl TransformerConfig {
    /// Declaration and execution must agree on adapter mapping, attached heads
    /// and the physical scopes of the base archive.
    pub(crate) async fn prepare<'a>(
        &self,
        source: SourceArchive<'a>,
        options: &mut ModelLoadOptions,
    ) -> Result<(SourceArchive<'a>, KvFormat)> {
        let kv_format = options.validate(self)?;
        if let Some(adapter) = options.adapter.take() {
            if let Some(progress) = &options.progress {
                progress.stage(crate::progress::LoadStage::ReadingAdapter);
            }
            let (lora, factors) = self.read_adapter(&source, &adapter).await?;
            options.lora = Some(lora);
            options.lora_factors = Some(factors);
            options.validate(self)?;
        }
        let source = options.attach_weight_sources(source, self).await?;
        if let Some(images) = &mut options.images {
            if let Some(assets) = ImageAssets::from_archive(&source)? {
                images.assets = Some(assets);
            }
            images
                .assets
                .as_ref()
                .context("image loading requires processor assets")?
                .validate()?;
        }
        Ok((self.adapt_source(source)?, kv_format))
    }
}

/// A concrete architecture selected by configuration, not another execution engine.
/// Tokenizers and chat templates are loaded separately. Training retains the same
/// canonical parameter handles used by forward and existing owner-local optimizers.
pub struct AutoTransformerModel {
    runtime: Box<dyn runtime::Runtime>,
    placement: Placement,
    config: TransformerConfig,
    training: Option<VarStore>,
    generation: checkpoint::GenerationMetadata,
    image_input: Option<Rc<dyn ImageInput>>,
    tuning: Option<ProfileContext>,
    workload: Option<crate::decoder::workload::WorkloadObserver>,
}
/// Model factories share this assembly boundary and the existing local runtime.
pub(crate) struct LoadedModel {
    runtime: Box<dyn runtime::Runtime>,
    placement: Placement,
    training: Option<VarStore>,
    image_input: Option<Rc<dyn ImageInput>>,
}
impl LoadedModel {
    pub(crate) async fn new<M: TokenModel + TransformerModel + 'static>(
        model: M,
        placement: Placement,
        training: Option<VarStore>,
        image_input: Option<Rc<dyn ImageInput>>,
        options: &ModelLoadOptions,
    ) -> Result<Self> {
        if let Some(progress) = &options.progress {
            progress.stage(crate::progress::LoadStage::AllocatingCache);
        }
        Ok(Self {
            runtime: runtime::runtime(model, options.lanes).await?,
            placement,
            training,
            image_input,
        })
    }
}
impl AutoTransformerModel {
    /// Load an HF config directory or a self-describing native checkpoint.
    pub fn load(path: impl AsRef<Path>, device: Device, lanes: DecoderConfig) -> impl Future<Output = Result<Self>> {
        Self::load_with_options(
            path,
            device,
            ModelLoadOptions {
                lanes: Some(lanes),
                ..Default::default()
            },
        )
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "model.load_path"))]
    pub async fn load_with_options(path: impl AsRef<Path>, device: Device, options: ModelLoadOptions) -> Result<Self> {
        crate::PretrainedSource::resolve_local(path.as_ref(), options.progress.clone())
            .await?
            .load_model(device, options)
            .await
    }
    /// The same construction path for explicit single-file, sharded or in-memory
    /// sources with caller-supplied configuration. Use `from_checkpoint` to read
    /// the configuration from native state metadata instead. Image loading needs
    /// supplied or embedded processor assets; tokenizer/template loading remains
    /// separate, and chat callers validate their tokenizer with the image owner.
    pub fn from_archive(
        config: TransformerConfig,
        source: SourceArchive<'_>,
        device: Device,
        options: ModelLoadOptions,
    ) -> impl Future<Output = Result<Self>> {
        Self::from_archive_in_namespace(
            config,
            source,
            device,
            options,
            crate::decoder::CacheNamespace::new(),
            Default::default(),
        )
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "model.load"))]
    pub(crate) async fn from_archive_in_namespace(
        config: TransformerConfig,
        source: SourceArchive<'_>,
        device: Device,
        mut options: ModelLoadOptions,
        namespace: crate::decoder::CacheNamespace,
        generation: checkpoint::GenerationMetadata,
    ) -> Result<Self> {
        if let Some(progress) = &options.progress {
            progress.clear_memory();
        }
        let (source, kv_format) = config.prepare(source, &mut options).await?;
        let model_type = config.model_type();
        let architecture = config.architecture();
        let started = std::time::Instant::now();
        log::info!(
            "model_loading architecture={architecture} model_type={model_type} device={device:?} mode={:?} lanes={} tensors={} shards={}",
            options.mode,
            options.lanes.map_or(0, |lanes| lanes.lane_count),
            source.tensors().len(),
            source.shards().len()
        );
        let progress = options.progress.clone();
        let tuning = options.tuning_profile.as_ref().map(ModelProfile::context);
        let LoadedModel {
            mut runtime,
            placement,
            training,
            image_input,
        } = config.load(source, device, options, kv_format).await?;
        runtime.bind_cache_namespace(namespace)?;
        if let Some(progress) = &progress {
            progress.stage(crate::progress::LoadStage::Ready);
        }
        log::info!(
            "model_ready architecture={architecture} model_type={model_type} elapsed_ms={}",
            started.elapsed().as_millis()
        );
        Ok(Self {
            runtime,
            placement,
            config,
            training,
            generation,
            image_input,
            tuning,
            workload: None,
        })
    }
    /// Require native decode replay for supported resident single-device inference.
    /// SmolLM3 accepts one token per active lane; Qwen3.5 and Gemma 4 accept
    /// generated text feedback on one lane with eligible weights. Multi-token prefill, full-sequence
    /// forwards and observations stay eager. `CLUMSY_GRAPH_CAPTURE=0` overrides
    /// explicit requests as well as default selection.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "model.prepare_replay"))]
    pub async fn with_native_replay(mut self) -> Result<Self> {
        if !graph_capture_enabled()? {
            return Ok(self.without_native_replay());
        }
        ensure!(
            self.training.is_none(),
            "native replay is currently qualified only for inference loads"
        );
        ensure!(
            self.placement.fully_resident()?,
            "Auto native replay currently requires resident weights"
        );
        let device = self.runtime.enable_native_replay(self.placement.clone())?;
        self.placement.prepare_execution(&device).await?.finish().await?;
        log::debug!("native_replay_ready model_type={}", self.model_type());
        Ok(self)
    }
    /// Force eager execution without changing weights, KV format or lane state.
    pub fn without_native_replay(mut self) -> Self {
        self.runtime.disable_native_replay();
        self
    }
    /// Generate to the request's token limit even if the model emits EOS. This
    /// changes termination only: EOS remains an ordinary candidate for sampling.
    pub fn without_eos_stops(mut self) -> Self {
        self.generation.eos = Some(Box::new([]));
        self
    }
    pub fn model_type(&self) -> &'static str {
        self.config.model_type()
    }
    pub fn architecture(&self) -> &'static str {
        self.config.architecture()
    }
    pub fn capabilities(&self) -> ModelCapabilities {
        self.config.capabilities()
    }
    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }
    /// The optional loaded visual owner, shared locally with chat callers. It
    /// retains the shared model placement until the last owner is dropped.
    pub fn image_input(&self) -> Option<Rc<dyn ImageInput>> {
        self.image_input.clone()
    }
    pub fn placement(&self) -> &Placement {
        &self.placement
    }
    /// Parameter-selection owner, present only for training loads. For LoRA,
    /// contains only adapter factors, not a self-contained model checkpoint.
    pub fn training_state(&self) -> Option<&VarStore> {
        self.training.as_ref()
    }
    pub fn parameters(&self) -> Result<Parameters> {
        Ok(self
            .training
            .as_ref()
            .context("model was not loaded for training")?
            .parameters())
    }
    pub fn forward(&self, tokens: &[U24], logits: Logits) -> impl Future<Output = Result<Tensor>> {
        TransformerModel::forward(self, tokens, logits)
    }
    /// Collect bounded successful append/full-forward geometry. Keep a clone of
    /// the handle to snapshot outside generation; preparation is excluded. The
    /// same decoder retains collection when this model becomes a generator.
    pub fn set_workload_observer(
        &mut self,
        observer: Option<crate::decoder::workload::WorkloadObserver>,
    ) -> Result<()> {
        ensure!(
            self.training.is_none(),
            "workload collection requires an inference load"
        );
        self.runtime.lanes_mut()?.set_workload_observer(observer.clone())?;
        self.workload = observer;
        Ok(())
    }
    /// The allocated lanes' settings, with `max_host_bytes` resolved to
    /// `CacheBudget::Bytes` (zero for Resident). A format reset resolves the
    /// original request again. Returns an error when no lanes were configured.
    pub fn lane_config(&self) -> Result<DecoderConfig> {
        Ok(self.runtime.lanes()?.config())
    }
    pub fn info(&self, lane: u32) -> Result<DecoderInfo> {
        self.runtime.lanes()?.info(lane)
    }
    pub fn cache_usage(&self) -> Result<CacheUsage> {
        Ok(self.runtime.lanes()?.usage())
    }
    pub fn reset(&mut self, lane: u32) -> Result<()> {
        self.runtime.lanes_mut()?.reset(lane)
    }
    /// Forget all requests and prefix reuse entries after changing parameters.
    pub fn clear(&mut self) -> Result<()> {
        self.runtime.lanes_mut()?.clear();
        Ok(())
    }
    /// Retain requests and KV while discarding the captured decode executable.
    /// Use after changing kernel selections: the next eligible decode warms and
    /// records the replacement through the ordinary model path.
    pub fn invalidate_replay(&mut self) -> Result<()> {
        self.runtime.lanes_mut()?.invalidate_replay();
        Ok(())
    }
    /// Prepare representative prefill and greedy feedback in temporary empty
    /// lanes, inheriting the caller's tuning effort. A profile supplied at load
    /// time scopes execution automatically; otherwise the caller's scope applies.
    /// Temporary requests are released on success, error and cancellation; the
    /// final compatible native graph and kernel selections remain available.
    /// See [`crate::decoder::TokenDecoder::prepare_inference`] for route and
    /// single-retained-graph limits. Operation tuning coverage is reported by the
    /// enclosing profile separately from these actual execution counts.
    pub async fn prepare_inference(&mut self, cases: &[PreparationCase]) -> Result<PreparationReport> {
        ensure!(
            self.training.is_none(),
            "inference preparation requires an inference load"
        );
        let lanes = self.runtime.lanes_mut()?;
        with_tuning_context(self.tuning.as_ref(), || lanes.prepare_inference(cases)).await
    }
    /// Replace every configured lane's KV cache without reloading weights.
    /// Retains placement, requested lane configuration and eager/replay policy; discards all
    /// request histories, recurrent state, reusable prefixes, host snapshots and
    /// captured execution. New replay captures are prepared on subsequent decode.
    ///
    /// # Caution
    /// Use only between independent runs. Await active forward/append calls and
    /// finish any backward work depending on the old cached history before reset.
    /// Continuing a sequence across this boundary without re-prefilling its full
    /// context can produce meaningless results: reset is not history conversion.
    /// Completed output tensors remain valid. Independent full-sequence `forward`
    /// calls keep their existing cache policy; only configured lanes change format.
    ///
    /// Unsupported formats, allocation errors and cancellation leave the old state
    /// intact. The replacement is allocated first, so both cache allocations may
    /// temporarily coexist. The configured cache budget applies to the replacement.
    /// Discarded lanes release their host copies; like `evict_host`, this sweeps
    /// every unreferenced copy in the attached backing store, including another
    /// sharer's optional backups and, on disk, every restart record.
    pub async fn reset_kv_cache(&mut self, format: KvFormat) -> Result<()> {
        let mode = if self.training.is_some() {
            LoadMode::Training
        } else {
            LoadMode::Inference
        };
        self.capabilities().resolve_kv_format(Some(format), mode)?;
        self.runtime.reset_kv_cache(format).await
    }
    pub fn set_enabled(&mut self, lane: u32, enabled: bool) -> Result<()> {
        self.runtime.lanes_mut()?.set_enabled(lane, enabled)
    }
    pub async fn download(&mut self, lane: u32) -> Result<()> {
        self.runtime.lanes_mut()?.download(lane).await
    }
    pub async fn offload(&mut self, lane: u32) -> Result<()> {
        self.runtime.lanes_mut()?.offload(lane).await
    }
    pub async fn restore(&mut self, lane: u32) -> Result<()> {
        self.runtime.lanes_mut()?.restore(lane).await
    }
    pub async fn fork(&mut self, source: u32, lane: u32) -> Result<()> {
        self.runtime.lanes_mut()?.fork(source, lane).await
    }
    pub fn evict_host(&mut self, lane: u32) -> Result<()> {
        self.runtime.lanes_mut()?.evict_host(lane)
    }
    pub fn reuse_prefix(&mut self, lane: u32, tokens: &[U24]) -> Result<u32> {
        self.runtime.lanes_mut()?.reuse_prefix(lane, tokens)
    }
    pub async fn append(&mut self, inputs: &[LaneInput<'_>], logits: Logits) -> Result<Tensor> {
        let lanes = self.runtime.lanes_mut()?;
        with_tuning_context(self.tuning.as_ref(), || lanes.append(inputs, logits)).await
    }
    pub async fn append_prepared(&mut self, inputs: &[PreparedLaneInput<'_>], logits: Logits) -> Result<Tensor> {
        let lanes = self.runtime.lanes_mut()?;
        with_tuning_context(self.tuning.as_ref(), || lanes.append_prepared(inputs, logits)).await
    }
    /// Borrow one boot-allocated lane. Dropping this view does not discard state;
    /// reset is explicit. Use append for multi-lane scheduling.
    pub fn session(&mut self, lane: u32) -> Result<AutoSession<'_>> {
        let lanes = self.runtime.lanes_mut()?;
        lanes.info(lane)?;
        Ok(AutoSession {
            lanes,
            lane,
            tuning: self.tuning.clone(),
        })
    }
    /// Consume an inference model and hand its already allocated lanes to the
    /// continuous batcher when the model advertises generation support.
    /// Local/Hub loads use generation_config.json EOS IDs when present;
    /// explicit-config archive loads and checkpoints without an override use
    /// the model's EOS. Native exports preserve a loaded generation override.
    pub fn into_generator(self, prefill_chunk_size: std::num::NonZeroUsize) -> Result<AutoGenerator> {
        ensure!(self.training.is_none(), "generation requires an inference load");
        ensure!(
            self.capabilities().generation,
            "Auto generation is not supported for {}",
            self.architecture()
        );
        log::debug!(
            "model_into_generator model_type={} prefill_chunk_size={prefill_chunk_size}",
            self.model_type()
        );
        Ok(AutoGenerator {
            inner: self
                .runtime
                .into_generator(prefill_chunk_size, self.generation.eos.map(Vec::from))?,
            placement: self.placement,
            image_input: self.image_input,
            tuning: self.tuning,
        })
    }
}
impl TransformerModel for AutoTransformerModel {
    async fn forward(&self, tokens: &[U24], logits: Logits) -> Result<Tensor> {
        let output = with_tuning_context(self.tuning.as_ref(), || self.runtime.forward(tokens, logits)).await?;
        if let Some(observer) = &self.workload {
            observer.forward(tokens.len(), logits == Logits::All, false);
        }
        Ok(output)
    }
    async fn forward_prepared(&self, prompt: &PreparedPrompt, logits: Logits) -> Result<Tensor> {
        let output =
            with_tuning_context(self.tuning.as_ref(), || self.runtime.forward_prepared(prompt, logits)).await?;
        if let Some(observer) = &self.workload {
            observer.forward(prompt.tokens().len(), logits == Logits::All, true);
        }
        Ok(output)
    }
}

// Entry points use the retained root once; nested modules enter their numeric
// construction groups and preserve any compatible workload coordinate. Models
// without an attached profile keep the caller's scope and avoid a task-local.
async fn with_tuning_context<F: Future>(context: Option<&ProfileContext>, forward: impl FnOnce() -> F) -> F::Output {
    match context {
        Some(context) => context.scope(forward).await,
        None => forward().await,
    }
}

/// Owned request scheduling over the same decoder/cache as Auto loading.
/// Submit tokenized prompts, drive step until idle, or cancel individual requests.
/// Model and tensor handles remain on their execution thread.
pub struct AutoGenerator {
    inner: Box<dyn runtime::Generator>,
    placement: Placement,
    image_input: Option<Rc<dyn ImageInput>>,
    tuning: Option<ProfileContext>,
}
impl AutoGenerator {
    /// The loaded head, not the requested selection (which may be automatic).
    pub fn draft_head(&self) -> DraftHeadInfo {
        self.inner.draft_head()
    }
    pub fn set_backing_store(&mut self, store: crate::decoder::BackingStore) -> Result<()> {
        self.inner.set_backing_store(store)
    }
    pub fn backing_store(&self) -> crate::decoder::BackingStore {
        self.inner.backing_store()
    }
    pub fn transfer_retirement(&self) -> crate::decoder::TransferRetirement {
        self.inner.transfer_retirement()
    }
    pub fn cancel_all(&mut self) {
        self.inner.cancel_all()
    }
    pub fn host_resources(&self) -> Result<clumsy_nn::resource::Bundle> {
        self.inner.host_resources()
    }
    pub fn has_maintenance(&self) -> bool {
        self.inner.has_maintenance()
    }
    pub fn maintenance(&mut self) -> impl Future<Output = Result<()>> {
        self.inner.maintenance()
    }
    pub fn quiesce(&mut self) -> impl Future<Output = Result<()>> {
        self.inner.quiesce()
    }
    pub fn set_limits(&mut self, limits: crate::decoder::GenerationLimits) -> Result<()> {
        self.inner.set_limits(limits)
    }
    pub fn generation_usage(&self) -> crate::decoder::GenerationUsage {
        self.inner.generation_usage()
    }
    /// Force a bounded protocol suffix without restarting the request or its
    /// sampling stream. Tokens consume the ordinary output/context allowance.
    pub fn force_tokens(&mut self, request: RequestId, tokens: &[U24]) -> Result<()> {
        self.inner.force_tokens(request, tokens)
    }
    /// Keep an unfinished request to one token a step, so the caller can force
    /// tokens right after any token it sees. Without this a model with a
    /// drafter may emit several greedy tokens in one step.
    pub fn single_steps(&mut self, request: RequestId) -> Result<()> {
        self.inner.single_steps(request)
    }
    pub fn image_input(&self) -> Option<Rc<dyn ImageInput>> {
        self.image_input.clone()
    }
    pub fn evict_prefix(&mut self, tokens: &[U24], retain_tokens: usize) -> usize {
        self.inner.evict_prefix(tokens, retain_tokens)
    }
    /// Queue an independent text or prepared turn. Defaults to greedy decoding.
    pub fn submit(&mut self, submission: Submission) -> Result<RequestId> {
        self.inner.submit(submission)
    }
    /// Retain the completed lane for continuation, optionally checkpointing a stable prefix.
    pub fn submit_retained(&mut self, submission: Submission) -> Result<(RequestId, GenerationContextId)> {
        self.inner.submit_retained(submission)
    }
    /// Predict total owned host snapshot tensor payload after export, without copying.
    pub fn export_context_host_bytes(&self, context: GenerationContextId) -> Result<Option<u64>> {
        self.inner.export_context_host_bytes(context)
    }
    /// Export immutable CPU tensors without GPU ownership in the checkpoint.
    /// The source context remains usable until explicitly released or evicted.
    pub fn export_context(
        &mut self,
        context: GenerationContextId,
    ) -> impl Future<Output = Result<Option<GenerationCheckpoint>>> {
        self.inner.export_context(context)
    }
    /// Import after reloading the same immutable ModelLoadPlan. Both model
    /// generation and complete numerical representation are validated.
    pub fn import_context<'a>(
        &'a mut self,
        checkpoint: &'a GenerationCheckpoint,
    ) -> impl Future<Output = Result<GenerationContextId>> {
        self.inner.import_context(checkpoint)
    }
    /// Additional prepared input allocations needed by an import.
    pub fn import_resources<C>(&self, checkpoint: &GenerationCheckpoint<C>) -> Result<clumsy_nn::resource::Bundle> {
        self.inner.import_resources(&checkpoint.core)
    }
    /// Freeze a completed API step together with the caller's parser/output
    /// continuation. acknowledged_tokens counts outputs already received by the
    /// caller; automatic server parking and socket delivery are separate.
    pub async fn export_request<C: Clone>(
        &mut self,
        request: RequestId,
        acknowledged_tokens: u32,
        continuation: &C,
    ) -> Result<GenerationCheckpoint<C>> {
        let continuation = continuation.clone();
        let core = self.inner.export_request(request, acknowledged_tokens).await?;
        Ok(GenerationCheckpoint::from_core(core, continuation))
    }
    /// Restore the core with fresh IDs; the saved caller continuation remains
    /// available by reference even if this operation fails or is cancelled.
    pub fn import_request<'a, C>(
        &'a mut self,
        checkpoint: &'a GenerationCheckpoint<C>,
    ) -> impl Future<Output = Result<(RequestId, Option<GenerationContextId>)>> {
        self.inner.import_request(&checkpoint.core)
    }
    /// Reuse a compatible completed lane or its stable checkpoint. Supply the
    /// full rendered tokens, not new projections. A capacity wait leaves the source intact.
    pub fn resume_context(&mut self, context: GenerationContextId, submission: Submission) -> Result<ResumeContext> {
        self.inner.resume_context(context, submission)
    }
    pub fn release_context(&mut self, context: GenerationContextId) -> bool {
        self.inner.release_context(context)
    }
    pub fn cancel(&mut self, request: RequestId) -> bool {
        self.inner.cancel(request)
    }
    pub fn is_idle(&self) -> bool {
        self.inner.is_idle()
    }
    /// Supplement the loaded EOS policy with application turn boundaries.
    /// All tokens are validated before mutation; generation must be idle.
    pub fn add_stop_tokens(&mut self, tokens: &[U24]) -> Result<()> {
        self.inner.add_stop_tokens(tokens)
    }
    pub fn cache_usage(&self) -> CacheUsage {
        self.inner.usage()
    }
    /// Actual native graph captures and replays across this generator's requests.
    pub fn replay_stats(&self) -> ReplayStats {
        self.inner.replay_stats()
    }
    pub fn placement(&self) -> &Placement {
        &self.placement
    }
    pub async fn step(&mut self) -> Result<GenerationStep> {
        let inner = &mut self.inner;
        with_tuning_context(self.tuning.as_ref(), || inner.step()).await
    }
}

/// A borrowed view of one model-owned inference lane, not another cache/executor.
pub struct AutoSession<'a> {
    lanes: &'a mut dyn runtime::Lanes,
    lane: u32,
    tuning: Option<ProfileContext>,
}
impl AutoSession<'_> {
    pub fn info(&self) -> DecoderInfo {
        self.lanes.info(self.lane).expect("session lane")
    }
    pub fn len(&self) -> usize {
        self.info().seq_len as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Aggregate execution counts for this model's shared cache.
    pub fn replay_stats(&self) -> ReplayStats {
        self.lanes.replay_stats()
    }
    pub fn reset(&mut self) {
        self.lanes.reset(self.lane).expect("session lane");
    }
    pub fn set_enabled(&mut self, enabled: bool) {
        self.lanes.set_enabled(self.lane, enabled).expect("session lane");
    }
    pub fn download(&mut self) -> impl Future<Output = Result<()>> {
        self.lanes.download(self.lane)
    }
    pub fn offload(&mut self) -> impl Future<Output = Result<()>> {
        self.lanes.offload(self.lane)
    }
    pub fn restore(&mut self) -> impl Future<Output = Result<()>> {
        self.lanes.restore(self.lane)
    }
    pub fn evict_host(&mut self) -> Result<()> {
        self.lanes.evict_host(self.lane)
    }
    /// Append tokens and return the final-token logits row `[1, vocabulary]`.
    pub async fn forward(&mut self, tokens: &[U24]) -> Result<Tensor> {
        let inputs = [LaneInput {
            lane: self.lane,
            tokens,
        }];
        let lanes = &mut *self.lanes;
        with_tuning_context(self.tuning.as_ref(), || lanes.append(&inputs, Logits::Last)).await
    }
    /// Append a prepared prefill chunk; return the final-token logits row `[1, vocabulary]`.
    pub async fn append_prepared(&mut self, input: PreparedInput<'_>) -> Result<Tensor> {
        let inputs = [PreparedLaneInput { lane: self.lane, input }];
        let lanes = &mut *self.lanes;
        with_tuning_context(self.tuning.as_ref(), || lanes.append_prepared(&inputs, Logits::Last)).await
    }
}
