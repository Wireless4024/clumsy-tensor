//! Packed SmolLM3 execution with direct block-table attention.
//!
//! One model path serves independent sessions and continuously batched lanes.
//! KV contains already-rotated keys and unrotated values. The decoder owns block
//! sharing and committed lengths; model execution only writes provisional tails.
use crate::decoder::{
    CacheLayout,
    CacheState,
    DecoderConfig,
    DecoderStep,
    DeviceProposals,
    HistoryPool,
    KvFormat,
    LaneStorage,
    ModelSession,
    Proposals,
    StateSpec,
    TokenModel,
};
use crate::draft_layer::{
    DraftInputs,
    DraftLayer,
};
use crate::grouped_attention::{
    Attention,
    AttentionConfig,
};
use crate::model::{
    AdapterFuture,
    Architecture,
    LoadedModel,
    ModelCapabilities,
    ModelConfig,
    ModelLoadFuture,
    ModelLoadOptions,
    ResidentLoading,
    TransformerConfig,
    graph_capture_enabled,
};
use crate::weights::{
    Bf16RmsNorm,
    TokenTable,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    DynModule,
    Linear,
    LoadMode,
    Module,
    ModuleConfiguration,
    ModuleOutput,
    ModuleRegistry,
    ModuleSpec,
    Placement,
    Result,
    RmsNorm,
    SourceArchive,
    Tensor,
    U24,
    VarBuilder,
    rms_norm,
};
use clumsy_nn::{
    KvSequence,
    PagedBatch,
};
use clumsy_tensor::operation::shape;
use serde::{
    Deserialize,
    Serialize,
};
use std::path::Path;
mod drafting;
#[cfg(feature = "ggml")]
mod gguf;
use crate::gated_mlp::{
    Mlp,
    MlpConfig,
};
mod prefill;
#[cfg(any(feature = "cuda", feature = "hip"))]
use crate::decoder::replay;
use crate::rotary::{
    Frequencies,
    Rope,
    RopeClass,
    RopeType,
};
use crate::text_config::{
    RmsConfig,
    TokenConfig,
};
mod training;

/// Supported checkpoint geometry. Unsupported architectural variants are
/// rejected before weight payloads are loaded; unrelated training metadata is ignored.
#[derive(Clone, Debug, clumsy_nn::ModelConfiguration)]
pub struct Config {
    pub decoder: DecoderGeometry,
    #[config(keys("hidden_size", "intermediate_size", "hidden_act"))]
    pub mlp: MlpConfig,
    pub attention: AttentionConfig,
    #[config(at("rope_parameters"))]
    pub rope: Rope,
    pub embedding: TokenConfig,
    pub norm: RmsConfig<f64>,
}

/// Model-level geometry and layer scheduling in the flat HF checkpoint.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DecoderGeometry {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub eos_token_id: u32,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default)]
    pub use_sliding_window: bool,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub no_rope_layers: Option<Vec<u8>>,
    #[serde(default = "default_no_rope_interval")]
    pub no_rope_layer_interval: usize,
}
fn default_no_rope_interval() -> usize {
    4
}

/// What `SmolLM3Config` declares for its rotary rule, and the kinds this model runs.
pub const ROPE: RopeClass = RopeClass {
    theta: Some(2_000_000.),
    kinds: &[RopeType::Default, RopeType::Yarn],
    ..RopeClass::TEXT
};

impl Config {
    /// Read a Transformers `config.json`, or its `text_config`, with the rotary
    /// members in the spellings [`crate::rotary::standardize`] reads. Serde
    /// alone reads the one spelling this config serializes.
    pub fn from_json(mut json: serde_json::Value) -> Result<Self> {
        if let Some(text) = json.get_mut("text_config") {
            json = text.take();
        }
        crate::rotary::standardize(json.as_object_mut().context("SmolLM3 config must be an object")?, &ROPE)?;
        Ok(serde_json::from_value(json)?)
    }
    /// Apply an edit in HF coordinates. Shared keys update all their consumers.
    /// A document that no longer parses leaves the original config intact.
    /// Whether a model can use the result is its constructor's decision.
    pub fn edit_hf(&mut self, edit: impl FnOnce(&mut serde_json::Value)) -> Result<()> {
        crate::text_config::edit_hf(self, edit, Self::from_json)
    }
}

/// Refuses what this model does not implement, reading the config alone. The
/// constructor calls it before it reads a tensor.
fn supports(config: &Config) -> Result<()> {
    let decoder = &config.decoder;
    ensure!(decoder.model_type == "smollm3", "expected model_type=smollm3");
    ensure!(decoder.tie_word_embeddings, "expected tied embeddings");
    ensure!(!decoder.mlp_bias, "biased SmolLM3 projections are not supported");
    config.attention.supports()?;
    ensure!(
        !decoder.use_sliding_window && decoder.sliding_window.is_none(),
        "sliding attention is not supported"
    );
    ensure!(
        decoder
            .layer_types
            .iter()
            .flatten()
            .all(|kind| kind == "full_attention"),
        "only full_attention layers are supported"
    );
    ROPE.runs(config.rope.rope_type)
}

impl DecoderGeometry {
    /// Refuses a rotary schedule the layers cannot index or Transformers
    /// cannot derive: it takes one flag per layer, or a positive interval.
    fn rope_schedule(&self) -> Result<()> {
        match &self.no_rope_layers {
            Some(flags) => ensure!(
                flags.len() >= self.num_hidden_layers,
                "no_rope_layers has {} flags for {} layers",
                flags.len(),
                self.num_hidden_layers
            ),
            None => ensure!(
                self.no_rope_layer_interval > 0,
                "no_rope_layer_interval must be positive"
            ),
        }
        Ok(())
    }
    fn uses_rope(&self, layer: usize) -> bool {
        // Despite its name, the checkpoint mask is nonzero for RoPE and 0 for NoPE.
        self.no_rope_layers.as_ref().map_or_else(
            || !(layer + 1).is_multiple_of(self.no_rope_layer_interval),
            |flags| flags[layer] != 0,
        )
    }
}

pub(super) static ARCHITECTURE: Architecture = Architecture {
    discovery: crate::catalog::Description {
        id: "smollm3",
        label: "SmolLM3",
        tasks: &["text"],
        roles: &[],
        requirements: &[
            "Text generation. A PEFT Linear LoRA can be attached to a compatible base model.",
            "Full-parameter training exports are selected as the model checkpoint.",
        ],
        examples: &["HuggingFaceTB/SmolLM3-3B"],
    },
    name: "SmolLM3ForCausalLM",
    #[cfg(feature = "ggml")]
    gguf: Some(crate::model::GgufRegistration {
        architecture: "smollm3",
        config: crate::model::gguf_config::<Config>,
        tokenizer: gguf::tokenizer,
        extra_stops: &[],
    }),
    aliases: &[],
    model_type: "smollm3",
    capabilities: ModelCapabilities {
        training: true,
        resident_placement: true,
        default_kv_format: KvFormat::BUILD_DEFAULT,
        packed_weights: true,
        streamed_weights: true,
        generation: true,
        pretrained: true,
        inference_adapters: true,
    },
    parse: |json| Ok(Config::from_json(json)?.into()),
};
impl crate::ArchiveConfig for Config {
    fn from_archive(source: &SourceArchive<'_>) -> Result<Self> {
        ARCHITECTURE.read_config(source, Config::from_json)
    }
    #[cfg(feature = "ggml")]
    fn from_gguf_archive(source: &clumsy_nn::GgufArchive<'_>) -> Result<Self> {
        ARCHITECTURE.check_gguf(source)?;
        gguf::config(source)
    }
}
impl From<Config> for TransformerConfig {
    fn from(config: Config) -> Self {
        Self::new(config, &ARCHITECTURE)
    }
}
impl ModelConfig for Config {
    fn adopt_mtp(
        &self,
        target: &mut SourceArchive<'_>,
        donor: SourceArchive<'static>,
        _: Option<serde_json::Value>,
    ) -> Result<()> {
        ensure!(
            donor.tensors().len() == drafting::MTP_TENSORS.len()
                && drafting::MTP_TENSORS.iter().all(|&n| donor.tensors().contains_key(n)),
            "SmolLM3 one-step MTP needs fc.weight and norm.weight"
        );
        target.adopt(donor.into_dense_parameters()?, |name| {
            Some(format!("mtp.{name}").into())
        })?;
        Ok(())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn to_json(&self) -> Result<serde_json::Value> {
        Ok(serde_json::to_value(self)?)
    }
    fn vocab_size(&self) -> usize {
        self.embedding.vocab_size
    }
    fn max_seq_len(&self) -> usize {
        self.decoder.max_position_embeddings
    }
    fn supports(&self) -> Result<()> {
        supports(self)
    }
    fn read_adapter<'a>(
        &'a self,
        source: &'a SourceArchive<'_>,
        adapter: &'a crate::AdapterSource,
    ) -> AdapterFuture<'a> {
        Box::pin(async move {
            let layout = WeightLayout::from_archive(source)?;
            adapter
                .file()
                .read_mapped(|module| layout.peft_target(module, self.attention.head_dim()))
                .await
        })
    }
    fn load<'a>(
        &'a self,
        source: SourceArchive<'a>,
        device: Device,
        options: ModelLoadOptions,
        format: KvFormat,
    ) -> ModelLoadFuture<'a> {
        Box::pin(async move {
            let loading = ResidentLoading::new(&source, &device, &options);
            ensure!(
                options.weight_streaming.is_none()
                    || matches!(options.drafting.drafter, crate::Drafter::Auto | crate::Drafter::None),
                "explicit SmolLM3 drafting requires resident weights"
            );
            let layout = WeightLayout::from_archive(&source)?;
            let head_metadata = drafting::Head::metadata(&source, &options)?;
            let profile = options.resolved_placement()?;
            let placement = Placement::from_profile_with_budget(
                source.into_owned(),
                device.clone(),
                &profile,
                options.weight_streaming.map(|policy| policy.budget_bytes),
            )?;
            let variables = options.decoder_builder(&placement, "model")?;
            if options.weight_streaming.is_some() {
                let mut profile = profile;
                let mut model = Model::from_streaming_variables(self.clone(), variables, layout)
                    .await?
                    .with_kv_format(format);
                let groups = model
                    .layers
                    .iter()
                    .flat_map(|layer| layer.stages.as_ref().expect("streaming layer stages").iter().cloned())
                    .collect::<Vec<_>>();
                placement.stream_groups(&mut profile, &groups)?;
                let units = model
                    .layers
                    .iter()
                    .map(|layer| {
                        clumsy_nn::StreamingUnit::Sequence(
                            layer
                                .stages
                                .as_ref()
                                .expect("streaming layer stages")
                                .iter()
                                .cloned()
                                .map(clumsy_nn::StreamingUnit::Group)
                                .collect(),
                        )
                    })
                    .collect::<Vec<_>>();
                model.streaming = Some(
                    crate::model::materialize_streaming(&placement, &device, profile, &units, &options, || {
                        model.state_spec(format).map(|d| d.spec)
                    })
                    .await?,
                );
                return LoadedModel::new(model, placement, None, &options).await;
            }
            let head = drafting::Head::load(
                crate::dspark::inference::Target {
                    width: self.decoder.hidden_size,
                    layers: self.decoder.num_hidden_layers,
                    vocab: self.embedding.vocab_size,
                    max_positions: self.decoder.max_position_embeddings,
                },
                &options,
                head_metadata,
                variables.clone(),
            )
            .await?;
            let mut model = Model::from_variables_with_head(self.clone(), variables, head, layout)
                .await?
                .with_kv_format(format);
            let training = loading
                .materialize(&placement, Some(&profile), || model.state_spec(format).map(|d| d.spec))
                .await?;
            if options.mode == LoadMode::Inference {
                model.enable_default_native_replay(Some(placement.clone())).await?;
            }
            LoadedModel::new(model, placement, training, &options).await
        })
    }
}

/// Resident or explicitly streamed model weights. The embedding also serves as the LM head;
/// no separate copy or `lm_head.weight` checkpoint entry is required.
/// Packed GGUF tables decode just the requested input rows and stay packed for logits.
/// Ordinary loading uses concrete MLPs; imported recipes use `Model<DynModule>`.
/// Activations remain BF16, with F32 internal accumulation. KV uses
/// `KvFormat::default()`; BF16 and FP8 support full-sequence first-order training.
/// Host offload requires BF16 KV.
pub struct Model<M = Mlp> {
    config: Config,
    device: Device,
    embedding: TokenTable,
    lm_head: Linear,
    layers: Box<[DraftLayer<Layer<M>>]>,
    norm: Bf16RmsNorm,
    rotary: Frequencies,
    native_replay: bool,
    placement: Option<clumsy_nn::Placement>,
    streaming: Option<clumsy_nn::StreamingPlan>,
    prefill: Option<clumsy_nn::tuning::WorkloadProfile>,
    kv_format: KvFormat,
    head: Option<drafting::Head>,
}
impl Model<Mlp> {
    pub async fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        let (config, weights) = crate::open_archive::<Config>(path).await?;
        Self::from_archive(config, weights, device).await
    }
    /// Construct from the same validated archive owner used by other NN loaders.
    /// BF16 weights are uploaded without widening.
    /// Borrowed in-memory archives are copied once into the builder's ownership;
    /// file-backed archives remain lazy and do not copy the whole checkpoint.
    pub async fn from_archive(config: Config, source: SourceArchive<'_>, device: Device) -> Result<Self> {
        let options = crate::model::ModelLoadOptions::default();
        let loading = crate::model::ResidentLoading::new(&source, &device, &options);
        let layout = WeightLayout::from_archive(&source)?;
        let placement = clumsy_nn::Placement::from_archive(
            source.into_owned(),
            vec![clumsy_nn::PlacementOwner::new("default", device, u64::MAX)],
        )?;
        let mut model =
            Self::from_variables_with_head(config, options.decoder_builder(&placement, "model")?, None, layout).await?;
        loading
            .materialize(&placement, None, || model.state_spec(model.kv_format).map(|d| d.spec))
            .await?;
        model.enable_default_native_replay(Some(placement)).await?;
        Ok(model)
    }
    /// Construct the same model from existing, initialized or training-owned
    /// BF16 parameters. The caller retains the store for optimizer/checkpoint use.
    /// Archive loading remains strict through the corresponding VarBuilder.
    /// This low-level constructor stays eager; inference archive/Auto loaders
    /// select native replay without changing training-owned parameter semantics.
    pub async fn from_variables(config: Config, variables: VarBuilder) -> Result<Self> {
        Self::from_variables_with_head(config, variables, None, WeightLayout::default()).await
    }
    async fn from_variables_with_head(
        config: Config,
        variables: VarBuilder,
        head: Option<drafting::Head>,
        layout: WeightLayout,
    ) -> Result<Self> {
        let context = variables.tuning_context().cloned();
        let mlp = config.mlp.clone();
        let mut model = Self::build(config, variables, layout, false, head, async |variables| {
            mlp.clone().load(variables).await
        })
        .await?;
        if let Some(context) = context {
            model.prefill = prefill::profile(&model, &context)?;
        }
        Ok(model)
    }
    async fn from_streaming_variables(config: Config, variables: VarBuilder, layout: WeightLayout) -> Result<Self> {
        let mlp = config.mlp.clone();
        Self::build(config, variables, layout, true, None, async |variables| {
            mlp.clone().load(variables).await
        })
        .await
    }
    /// Load an MLP recipe with a builder scoped to `model.layers.{index}.mlp`.
    /// The selected module requests its own local weights; bindings name canonical
    /// checkpoint tensors. The recipe must accept one `[tokens, hidden_size]`
    /// BF16 Tensor and return one Tensor of the same shape and dtype. Attention
    /// and request state are unchanged. The same recipe is reused for all layers;
    /// ordinary model loading does not scan for sidecar MLP overrides.
    pub async fn from_archive_with_mlp(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        mlp: ModuleSpec,
    ) -> Result<Model<DynModule>> {
        let mut registry = ModuleRegistry::with_builtins()?;
        registry.register::<Mlp>()?;
        let layout = WeightLayout::from_archive(&source)?;
        let options = crate::model::ModelLoadOptions::default();
        let loading = crate::model::ResidentLoading::new(&source, &device, &options);
        let placement = clumsy_nn::Placement::from_archive(
            source.into_owned(),
            vec![clumsy_nn::PlacementOwner::new("default", device, u64::MAX)],
        )?;
        let mut model = Model::build(
            config,
            options.decoder_builder(&placement, "model")?,
            layout,
            false,
            None,
            async |variables| {
                let module = registry.load(&mlp, variables).await?;
                ensure!(
                    module.signature().inputs.len() == 1 && module.signature().outputs.len() == 1,
                    "SmolLM3 MLP recipe must have one input and one output"
                );
                Ok(module)
            },
        )
        .await?;
        loading
            .materialize(&placement, None, || model.state_spec(model.kv_format).map(|d| d.spec))
            .await?;
        model.enable_default_native_replay(Some(placement)).await?;
        Ok(model)
    }
}
impl<M: Module> Model<M> {
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "smollm3.construct"))]
    async fn build(
        config: Config,
        variables: VarBuilder,
        layout: WeightLayout,
        split_layers: bool,
        head: Option<drafting::Head>,
        make_mlp: impl AsyncFn(VarBuilder) -> Result<M>,
    ) -> Result<Self> {
        supports(&config)?;
        ensure!(variables.dtype() == DType::BF16, "SmolLM3 parameters must be BF16");
        let device = variables.device().clone();
        let (embedding, lm_head) = variables
            .pp("model.embed_tokens")
            .with_group("tied_embedding", async |variables| {
                Ok((
                    config.embedding.table(layout.packed_tokens, variables.clone()).await?,
                    config.embedding.head(variables).await?,
                ))
            })
            .await?;
        // The table has pinned the vocabulary, and a wider ID would lose its high bits.
        ensure!(
            (config.decoder.eos_token_id as usize) < config.embedding.vocab_size,
            "EOS token is outside the vocabulary"
        );
        config.decoder.rope_schedule()?;
        // No tensor has pinned the layer count yet, so it sizes nothing.
        let mut layers = Vec::new();
        let inputs = head.as_ref().map_or(DraftInputs::Layers(&[]), drafting::Head::inputs);
        for index in 0..config.decoder.num_hidden_layers {
            layers.push(
                inputs.wrap_layer(
                    index,
                    Layer::load(&variables, &config, index, layout, split_layers, &make_mlp)
                        .await
                        .with_context(|| format!("loading SmolLM3 layer {index}"))?,
                ),
            );
        }
        // The loaded tensors have pinned the head width the table is sized from.
        let rotary = Frequencies::from_config(&ROPE, &config.rope, config.attention.head_dim())?;
        let norm = layout.norm(&config.norm, variables.pp("model.norm")).await?;
        log::debug!(
            "smollm3_constructed layers={} hidden={} vocabulary={} device={device:?}",
            config.decoder.num_hidden_layers,
            config.decoder.hidden_size,
            config.embedding.vocab_size
        );
        Ok(Self {
            config,
            device,
            embedding,
            lm_head,
            layers: layers.into_boxed_slice(),
            norm,
            rotary,
            native_replay: false,
            head,
            placement: None,
            streaming: None,
            prefill: None,
            kv_format: ARCHITECTURE.capabilities.default_kv_format,
        })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn dtype(&self) -> DType {
        self.lm_head.weight().dtype()
    }
    pub fn kv_format(&self) -> KvFormat {
        self.kv_format
    }
    /// Select the history representation for new caches. FP8 also supports the
    /// first-order full-sequence training path; other encoded formats have no
    /// training VJP. Encoded history has no dense-history/host-offload interface.
    pub fn with_kv_format(mut self, format: KvFormat) -> Self {
        self.kv_format = format;
        self
    }
    /// Require fixed-address one-step native decode replay. Inference loaders
    /// enable it by default where supported; `CLUMSY_GRAPH_CAPTURE=0` overrides
    /// explicit enable requests too. Multi-token prefill, mixed token
    /// counts and observed forwards still use the same eager arithmetic. Preparation
    /// warms and records the current signature before capturing; it is not free.
    /// Only the most recent lane-count/attention-capacity signature is retained.
    pub fn with_native_replay(mut self) -> Result<Self> {
        self.enable_native_replay(None)?;
        Ok(self)
    }
    /// Force eager execution, including on native inference devices.
    pub fn without_native_replay(mut self) -> Self {
        self.native_replay = false;
        self
    }
    fn supports_native_replay(&self) -> bool {
        match &self.device {
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => true,
            #[cfg(feature = "hip")]
            Device::Hip(_) => true,
            _ => false,
        }
    }
    pub(crate) async fn enable_default_native_replay(&mut self, placement: Option<clumsy_nn::Placement>) -> Result<()> {
        self.placement = placement;
        if !graph_capture_enabled()? || !self.supports_native_replay() {
            return Ok(());
        }
        if let Some(placement) = &self.placement {
            if !placement.is_resident_on(&self.device)? {
                return Ok(());
            }
            placement.prepare_execution(&self.device).await?.finish().await?;
        }
        self.enable_native_replay(None)
    }
    pub(crate) fn enable_native_replay(&mut self, placement: Option<clumsy_nn::Placement>) -> Result<()> {
        if let Some(placement) = placement {
            self.placement = Some(placement);
        }
        if !graph_capture_enabled()? {
            self.native_replay = false;
            return Ok(());
        }
        ensure!(
            self.streaming.is_none(),
            "native replay requires resident weights; streamed weights use eager execution"
        );
        ensure!(
            self.placement.is_some()
                || (!self.lm_head.weight().is_logical() && self.layers.iter().all(|layer| layer.group.is_none())),
            "SmolLM3 logical weights require placement preparation for native replay"
        );
        ensure!(
            self.supports_native_replay(),
            "SmolLM3 native replay requires CUDA or HIP"
        );
        self.native_replay = true;
        Ok(())
    }
    /// Start an empty, independent request with an explicit context bound.
    pub fn session(&self, context_limit: usize) -> Result<ModelSession<'_, Self>> {
        ModelSession::new(self, context_limit)
    }
}

impl<M: Module> TokenModel for Model<M> {
    type Cache = Cache;
    type Observation = ForwardPoint;
    fn vocab_size(&self) -> usize {
        self.config.embedding.vocab_size
    }
    fn max_seq_len(&self) -> usize {
        self.config.decoder.max_position_embeddings
    }
    fn eos_token(&self) -> Option<U24> {
        Some(U24::new(self.config.decoder.eos_token_id))
    }
    fn draft_capacity(&self) -> usize {
        self.head.as_ref().map_or(0, drafting::Head::capacity)
    }
    async fn draft(&self, cache: &mut Cache, step: &DecoderStep<'_>, count: usize) -> Result<Option<Proposals>> {
        self.propose(cache, step, count).await
    }
    async fn forward_drafted(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        ids: Option<&DeviceProposals>,
    ) -> Result<Tensor> {
        ensure!(
            cache.state.supports_drafted_prefix(),
            "speculative verification requires independent row scales"
        );
        self.forward_with_head(cache, step, crate::Logits::All, None, true, ids)
            .await
    }
    async fn keep_drafted(&self, cache: &mut Cache, tokens: &[U24]) -> Result<()> {
        let staged = cache.staged.take().context("no staged SmolLM3 draft")?;
        self.keep_features(
            cache,
            staged.lane,
            staged.position,
            &staged.blocks,
            staged.block_size,
            &staged.features.narrow(0, 0, tokens.len())?,
        )
        .await
    }
    fn tuning(&self, workload: &crate::decoder::TokenWorkload<'_>) -> crate::decoder::ModelTuning<'_> {
        match self.prefill.as_ref().zip(prefill::eligible(workload)) {
            Some((profile, extent)) => crate::decoder::ModelTuning::Workload(profile, extent),
            None => crate::decoder::ModelTuning::Automatic,
        }
    }
    async fn allocate_cache(&self, layout: CacheLayout) -> Result<Cache> {
        self.allocate_state(layout, self.kv_format).await
    }
    async fn allocate_cache_with_format(&self, layout: CacheLayout, format: KvFormat) -> Result<Cache> {
        self.allocate_state(layout, format).await
    }
    fn enable_native_replay(&mut self, placement: clumsy_nn::Placement) -> Result<Device> {
        self.enable_native_replay(Some(placement))?;
        Ok(self.device.clone())
    }
    fn disable_native_replay(&mut self) {
        self.native_replay = false;
    }
    async fn forward_batch(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        logits: crate::Logits,
        mut observe: Option<impl FnMut(ForwardPoint, &Tensor)>,
    ) -> Result<Tensor> {
        if self.head.is_some() {
            return self
                .forward_with_head(
                    cache,
                    step,
                    logits,
                    observe.as_mut().map(|f| f as &mut dyn FnMut(ForwardPoint, &Tensor)),
                    false,
                    None,
                )
                .await;
        }
        let input = HostInput::new(self, step, None)?;
        let hidden = self.lookup_rows(&input).await?;
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if self.native_replay && observe.is_none() && step.lanes.iter().all(|lane| lane.tokens.len() == 1) {
            let rope = Rotary::new(&self.rotary, &input.positions, &self.device).await?;
            return clumsy_nn::no_grad(replay::run(
                cache,
                step,
                &hidden,
                &[&rope.cos, &rope.sin],
                self.placement.as_ref(),
                async |cache, bindings| {
                    let rope = Rotary {
                        cos: bindings.parameters[0].to_tensor(),
                        sin: bindings.parameters[1].to_tensor(),
                    };
                    let logits = self
                        .forward_prepared(
                            cache,
                            bindings.hidden.to_tensor(),
                            &bindings.batches,
                            &[rope],
                            None,
                            None,
                        )
                        .await?;
                    Ok(replay::DecodeOutput::new(logits, Vec::new()))
                },
            ))
            .await;
        }
        self.forward_eager(
            cache,
            &input,
            hidden,
            logits,
            observe.as_mut().map(|f| f as &mut dyn FnMut(ForwardPoint, &Tensor)),
        )
        .await
    }
}
impl<M: Module> Model<M> {
    async fn lookup_rows(&self, input: &HostInput<'_>) -> Result<Tensor> {
        let TokenTable::Dense(table) = &self.embedding else {
            return self.embedding.lookup(&input.tokens, &self.device).await;
        };
        let embedding = table.weight().acquire().await?;
        let indices =
            Tensor::from_slice_on(&input.tokens, &[input.tokens.len()], &embedding.device().to_owned()).await?;
        // HostInput validated every row before lookup.
        let hidden = unsafe { embedding.index_select_unchecked(&indices, 0).await? };
        embedding.finish().await?;
        Ok(hidden)
    }
    async fn forward_eager(
        &self,
        cache: &mut Cache,
        input: &HostInput<'_>,
        hidden: Tensor,
        logits: crate::Logits,
        observe: Option<&mut dyn FnMut(ForwardPoint, &Tensor)>,
    ) -> Result<Tensor> {
        let batches = cache.state.prepare_histories(&input.sequences, input.max_len()).await?;
        let mut rotary = Vec::with_capacity(batches.len());
        for pool in &cache.state.pools {
            rotary.push(Rotary::new(&self.rotary, &input.positions, pool.device()).await?);
        }
        let last = if logits == crate::Logits::Last {
            let owner = cache.layers.last().context("SmolLM3 has no layers")?.0;
            Some(Tensor::from_slice_on(&input.last, &[input.last.len()], cache.state.pools[owner].device()).await?)
        } else {
            None
        };
        self.forward_prepared(cache, hidden, &batches, &rotary, last.as_ref(), observe)
            .await
    }
}

/// Physical storage and execution resources stay model-owned. Replays do not
/// change KV capacity or prefix ownership, and never publish provisional lengths.
pub struct Cache {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    replay: replay::DecodeReplay,
    state: LaneStorage,
    layers: Vec<(usize, usize)>,
    draft: drafting::HeadState,
    staged: Option<drafting::Staged>,
}
#[cfg(any(feature = "cuda", feature = "hip"))]
impl replay::ReplayCache for Cache {
    fn replay(&mut self) -> &mut replay::DecodeReplay {
        &mut self.replay
    }
}
pub use crate::decoder::ReplayStats;
impl Cache {
    pub fn storages(&self) -> Vec<Tensor> {
        self.state.pools.iter().flat_map(HistoryPool::storages).collect()
    }
    pub fn replay_stats(&self) -> ReplayStats {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        {
            self.replay.stats
        }
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        {
            ReplayStats::default()
        }
    }
}
impl CacheState for Cache {
    fn storage(&self) -> &LaneStorage {
        &self.state
    }
    fn storage_mut(&mut self) -> &mut LaneStorage {
        &mut self.state
    }
    fn replay_stats(&self) -> ReplayStats {
        self.replay_stats()
    }
    fn reset_execution(&mut self) {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        {
            self.replay.invalidate();
        }
    }
}
struct HostInput<'a> {
    tokens: Vec<U24>,
    positions: Vec<u32>,
    last: Vec<u32>,
    sequences: Vec<KvSequence<'a>>,
}
impl<'a> HostInput<'a> {
    fn new<M: Module>(
        model: &Model<M>,
        step: &'a DecoderStep<'_>,
        proposals: Option<&DeviceProposals>,
    ) -> Result<Self> {
        ensure!(!step.lanes.is_empty(), "SmolLM3 batch is empty");
        ensure!(
            proposals.is_none() || matches!(step.lanes, [lane] if lane.tokens.len() == 1),
            "device proposals need one anchor"
        );
        let extra = proposals.map_or(0, DeviceProposals::count);
        let mut tokens = Vec::new();
        let mut positions = Vec::new();
        let mut last = Vec::new();
        for lane in step.lanes {
            ensure!(
                lane.prepared.is_none(),
                "projected image input is not supported by SmolLM3"
            );
            ensure!(!lane.tokens.is_empty(), "SmolLM3 lane is empty");
            ensure!(
                lane.tokens
                    .iter()
                    .all(|token| (token.get() as usize) < model.config.embedding.vocab_size),
                "token outside SmolLM3 vocabulary"
            );
            let end = lane
                .position
                .checked_add(u32::try_from(lane.tokens.len() + extra)?)
                .context("SmolLM3 position overflow")?;
            ensure!(
                end as usize <= model.config.decoder.max_position_embeddings,
                "SmolLM3 context limit exceeded"
            );
            tokens.extend_from_slice(lane.tokens);
            positions.extend(lane.position..end);
            last.push(u32::try_from(positions.len() - 1)?);
        }
        let sequences = step
            .lanes
            .iter()
            .map(|lane| KvSequence {
                position: lane.position,
                count: lane.tokens.len() + extra,
                blocks: lane.blocks,
            })
            .collect::<Vec<_>>();
        Ok(Self {
            tokens,
            positions,
            last,
            sequences,
        })
    }
    fn max_len(&self) -> u32 {
        self.positions.iter().copied().max().unwrap() + 1
    }
}
impl<M: Module> Model<M> {
    fn state_spec(&self, format: KvFormat) -> Result<drafting::Declaration> {
        let mut spec = StateSpec::default();
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let id = spec.history_with_format(
                layer.attention.device()?,
                self.config.attention.num_key_value_heads.get(),
                self.config.attention.head_dim(),
                None,
                format,
            );
            layers.push((id.pool, id.layer));
        }
        let head = drafting::HeadState::declare(self, &mut spec);
        Ok(drafting::Declaration { spec, layers, head })
    }
    async fn allocate_state(&self, layout: CacheLayout, format: KvFormat) -> Result<Cache> {
        let drafting::Declaration { spec, layers, head } = self.state_spec(format)?;
        let state = LaneStorage::new(layout, spec).await?;
        Ok(Cache {
            state,
            layers,
            draft: head,
            staged: None,
            #[cfg(any(feature = "cuda", feature = "hip"))]
            replay: Default::default(),
        })
    }
    async fn forward_prepared(
        &self,
        cache: &mut Cache,
        mut hidden: Tensor,
        batches: &[PagedBatch],
        rotary: &[Rotary],
        last: Option<&Tensor>,
        mut observe: Option<&mut dyn FnMut(ForwardPoint, &Tensor)>,
    ) -> Result<Tensor> {
        if let Some(observe) = &mut observe {
            observe(ForwardPoint::Embedding, &hidden);
        }
        if let Some(plan) = &self.streaming {
            let mut start = 0;
            hidden = plan
                .run(hidden, true, async |index, mut hidden| {
                    let end = start + plan.clusters[index].groups().len();
                    for stage in start..end {
                        let layer = &self.layers[stage / 2];
                        let (owner, local) = cache.layers[layer.index];
                        let group = &layer.stages.as_ref().expect("streaming layer stages")[stage % 2];
                        hidden = group
                            .execute(&[hidden], false, async |inputs| {
                                if stage % 2 == 0 {
                                    layer
                                        .forward_attention(
                                            &inputs[0],
                                            &mut cache.state.pools[owner],
                                            local,
                                            &batches[owner],
                                            &rotary[owner],
                                            &mut observe,
                                        )
                                        .await
                                } else {
                                    layer.forward_mlp(&inputs[0]).await
                                }
                            })
                            .await
                            .with_context(|| format!("SmolLM3 layer {} stage {}", layer.index, stage % 2))?;
                        if stage % 2 == 1
                            && let Some(observe) = &mut observe
                        {
                            observe(ForwardPoint::LayerOutput(layer.index), &hidden);
                        }
                    }
                    start = end;
                    Ok(hidden)
                })
                .await?;
        } else {
            for layer in &self.layers {
                let (owner, local) = cache.layers[layer.index];
                hidden = layer
                    .forward(
                        &hidden,
                        &mut cache.state.pools[owner],
                        local,
                        &batches[owner],
                        &rotary[owner],
                        &mut observe,
                    )
                    .await
                    .with_context(|| format!("SmolLM3 layer {}", layer.index))?;
                if let Some(observe) = &mut observe {
                    observe(ForwardPoint::LayerOutput(layer.index), &hidden);
                }
            }
        }
        let last = match last {
            // HostInput computed these indices from nonempty checked token ranges.
            Some(last) => unsafe { hidden.index_select_unchecked(last, 0).await? },
            None => hidden,
        };
        let normalized = self.norm.forward_single(&last).await?;
        if let Some(observe) = &mut observe {
            observe(ForwardPoint::FinalNorm, &normalized);
        }
        let logits = self.lm_head.forward_single(&normalized).await?;
        if let Some(observe) = &mut observe {
            observe(ForwardPoint::Logits, &logits);
        }
        Ok(logits)
    }
}

struct Layer<M> {
    index: usize,
    group: Option<clumsy_nn::ExecutionGroup>,
    stages: Option<[clumsy_nn::ExecutionGroup; 2]>,
    input_norm: Bf16RmsNorm,
    post_norm: Bf16RmsNorm,
    attention: Attention,
    layout: WeightLayout,
    mlp: M,
    use_rope: bool,
}
struct Rotary {
    cos: Tensor,
    sin: Tensor,
}

#[derive(Clone, Copy, Default)]
struct WeightLayout {
    converted: bool,
    packed_tokens: bool,
}
impl WeightLayout {
    fn from_archive(source: &SourceArchive<'_>) -> Result<Self> {
        if !source.uses_gguf_layout()? {
            return Ok(Self::default());
        }
        let state = source.inspect_state()?;
        let info = |name: &str| {
            state.state_info(if source.is_gguf() {
                source.weight_name(name)?
            } else {
                name
            })
        };
        // A GGUF container can hold model-order rows. The converter binds the
        // query to a physical GGUF key; native QAT exports retain that alias.
        Ok(Self {
            converted: info("model.layers.0.self_attn.q_proj.weight")?.name.as_ref() == "blk.0.attn_q.weight",
            packed_tokens: info("model.embed_tokens.weight")?.encoding.is_some(),
        })
    }
    fn peft_target(self, module: &str, head_dim: usize) -> Result<String> {
        // Only decoder Q/K passes through rotary_channels after the Linear
        // residual. An attached drafter owns its own projections and layout.
        let decoder_qk = module
            .strip_prefix("model.layers.")
            .and_then(|layer| layer.split_once('.'))
            .is_some_and(|(_, role)| matches!(role, "self_attn.q_proj" | "self_attn.k_proj"));
        ensure!(
            !(self.converted && head_dim > 2 && decoder_qk),
            "unsupported HF PEFT target {module}: SmolLM3 GGUF uses a different Q/K channel order"
        );
        Ok(module.to_owned())
    }
    async fn norm(self, c: &RmsConfig<f64>, variables: VarBuilder) -> Result<Bf16RmsNorm> {
        let dtype = if self.converted { DType::F32 } else { variables.dtype() };
        Bf16RmsNorm::load(c.hidden_size, c.rms_norm_eps, variables.with_dtype(dtype)).await
    }
    /// GGUF stores the two halves of each Q/K head as adjacent pairs, even on
    /// NoPE layers. Restore the activation order without unpacking weight rows.
    async fn rotary_channels(self, x: Tensor) -> Result<Tensor> {
        if !self.converted {
            return Ok(x);
        }
        let [tokens, heads, dim] = [0, 1, 2].map(|i| x.layout().dim(i));
        x.reshape(&[tokens, heads, dim / 2, 2])?
            .transpose(2, 3)?
            .contiguous()
            .await?
            .reshape(&[tokens, heads, dim])
    }
}

impl<M: Module> Layer<M> {
    async fn load(
        variables: &VarBuilder,
        config: &Config,
        index: usize,
        layout: WeightLayout,
        split: bool,
        make_mlp: &impl AsyncFn(VarBuilder) -> Result<M>,
    ) -> Result<Self> {
        let variables = variables.pp(format!("model.layers.{index}"));
        let build = async |variables: VarBuilder| {
            let prefix = variables.prefix().to_owned();
            let group = variables.execution_group()?;
            let (attention_group, input_norm, attention) = variables
                .pp("self_attn")
                .with_group("smollm3_attention", async |variables| {
                    let variables = variables.root().pp(&prefix);
                    Ok((
                        variables.execution_group()?,
                        layout.norm(&config.norm, variables.pp("input_layernorm")).await?,
                        config.attention.load(variables.pp("self_attn")).await?,
                    ))
                })
                .await?;
            let (feed_forward, post_norm, mlp) = variables
                .pp("mlp")
                .with_group("smollm3_mlp", async |variables| {
                    let variables = variables.root().pp(&prefix);
                    Ok((
                        variables.execution_group()?,
                        layout
                            .norm(&config.norm, variables.pp("post_attention_layernorm"))
                            .await?,
                        make_mlp(variables.pp("mlp")).await?,
                    ))
                })
                .await?;
            let stages = if split {
                Some([
                    attention_group.context("streaming attention group")?,
                    feed_forward.context("streaming MLP group")?,
                ])
            } else {
                None
            };
            Ok(Self {
                index,
                group,
                stages,
                input_norm,
                post_norm,
                attention,
                layout,
                mlp,
                use_rope: config.decoder.uses_rope(index),
            })
        };
        if split {
            build(variables).await
        } else {
            variables.with_group("smollm3_layer", build).await
        }
    }
    async fn forward(
        &self,
        input: &Tensor,
        cache: &mut HistoryPool,
        local: usize,
        batch: &PagedBatch,
        rotary: &Rotary,
        observe: &mut Option<&mut dyn FnMut(ForwardPoint, &Tensor)>,
    ) -> Result<Tensor> {
        if let Some(group) = &self.group {
            group
                .execute(std::slice::from_ref(input), false, async |inputs| {
                    self.forward_local(&inputs[0], cache, local, batch, rotary, observe)
                        .await
                })
                .await
        } else {
            self.forward_local(input, cache, local, batch, rotary, observe).await
        }
    }
    async fn forward_local(
        &self,
        input: &Tensor,
        cache: &mut HistoryPool,
        local: usize,
        batch: &PagedBatch,
        rotary: &Rotary,
        observe: &mut Option<&mut dyn FnMut(ForwardPoint, &Tensor)>,
    ) -> Result<Tensor> {
        let hidden = self
            .forward_attention(input, cache, local, batch, rotary, observe)
            .await?;
        self.forward_mlp(&hidden).await
    }
    async fn forward_attention(
        &self,
        input: &Tensor,
        cache: &mut HistoryPool,
        local: usize,
        batch: &PagedBatch,
        rotary: &Rotary,
        observe: &mut Option<&mut dyn FnMut(ForwardPoint, &Tensor)>,
    ) -> Result<Tensor> {
        let normalized = self.input_norm.forward_single(input).await?;
        let [query, key, value] = self.attention.project_qkv(&normalized).await?;
        let mut query = self.layout.rotary_channels(query).await?;
        let mut key = self.layout.rotary_channels(key).await?;
        if self.use_rope {
            query = rotary.apply(&query).await?;
            key = rotary.apply(&key).await?;
        }
        if let Some(observe) = observe {
            observe(ForwardPoint::Query(self.index), &query);
            observe(ForwardPoint::Key(self.index), &key);
            observe(ForwardPoint::Value(self.index), &value);
        }
        let attended = cache
            .append_attention(local, batch, &query, &key, &value, self.attention.scale())
            .await?;
        input.add(&self.attention.project_output(&attended).await?).await
    }
    async fn forward_mlp(&self, hidden: &Tensor) -> Result<Tensor> {
        let normalized = self.post_norm.forward_single(hidden).await?;
        let outputs = self.mlp.forward_single(&normalized).await?;
        let mlp = &outputs.as_tensors()[0];
        ensure!(
            mlp.dtype() == normalized.dtype() && mlp.layout().dims().eq(normalized.layout().dims()),
            "SmolLM3 MLP output shape/dtype mismatch"
        );
        let output = hidden.add(mlp).await?;
        Ok(output)
    }
}
impl Rotary {
    async fn new(frequencies: &Frequencies, positions: &[u32], device: &Device) -> Result<Self> {
        let count = positions.len();
        let (frequencies, attention) = (&frequencies.inverse, frequencies.attention);
        let half = frequencies.len();
        let mut angles = Vec::with_capacity(count * half);
        for &position in positions {
            for frequency in frequencies {
                angles.push(position as f32 * frequency);
            }
        }
        // Evaluate on the model device, as HF does. Host sin_cos rounding can
        // change a rotated query's BF16 rounding and propagate through attention.
        let angles = Tensor::from_slice_on(&angles, &[count, 1, half], device).await?;
        // HF rounds the F32 coefficients to the activation dtype before RoPE.
        let (mut cos, mut sin) = (angles.cos().await?, angles.sin().await?);
        if attention != 1. {
            cos = cos.mul_scalar(attention).await?;
            sin = sin.mul_scalar(attention).await?;
        }
        Ok(Self {
            cos: cos.to_dtype(DType::BF16).await?,
            sin: sin.to_dtype(DType::BF16).await?,
        })
    }
    async fn apply(&self, input: &Tensor) -> Result<Tensor> {
        let axis = input.layout().rank() - 1;
        let half = input.layout().dim(axis) / 2;
        let first = input.narrow(axis, 0, half)?;
        let second = input.narrow(axis, half, half)?;
        let left = first.mul(&self.cos).await?.sub(&second.mul(&self.sin).await?).await?;
        let right = second.mul(&self.cos).await?.add(&first.mul(&self.sin).await?).await?;
        shape::cat(&[&left, &right], axis).await
    }
}

/// Observation points in the ordinary forward path, without alternate model math.
/// Query/key are observed after RoPE (where enabled); Q/K/V are the exact
/// `[appended_tokens, heads, head_dim]` inputs to paged attention.
#[derive(Clone, Copy, Debug)]
pub enum ForwardPoint {
    Embedding,
    Query(usize),
    Key(usize),
    Value(usize),
    LayerOutput(usize),
    FinalNorm,
    Logits,
}
impl ForwardPoint {
    pub fn name(self) -> String {
        match self {
            Self::Embedding => "embedding".into(),
            Self::LayerOutput(index) => format!("layer-{index:02}"),
            Self::Query(index) => format!("layer-{index:02}.query"),
            Self::Key(index) => format!("layer-{index:02}.key"),
            Self::Value(index) => format!("layer-{index:02}.value"),
            Self::FinalNorm => "final_norm".into(),
            Self::Logits => "logits".into(),
        }
    }
}
