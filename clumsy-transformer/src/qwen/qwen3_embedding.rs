//! Qwen3 text embeddings over the shared causal decoder.
//!
//! The checkpoint tokenizer owns special tokens. Queries arrive with their task
//! instruction already applied; documents are plain text. Every sequence starts
//! at position zero. The last actual token's final-normalized hidden state is
//! truncated to the requested dimension and L2-normalized in F32.
use crate::{
    PretrainedOptions,
    qwen::dense,
    weights::TokenTable,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Placement,
    PlacementOwner,
    Result,
    SourceArchive,
    Tensor,
    U24,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::path::{
    Path,
    PathBuf,
};

mod source;

pub(crate) const DISCOVERY: crate::catalog::TaskFamily = crate::catalog::TaskFamily {
    description: crate::catalog::Description {
        id: "qwen3-embedding",
        label: "Qwen3 Embedding",
        tasks: &["embedding"],
        roles: &[],
        requirements: &[
            "Use a dense Qwen3 embedding checkpoint with its tokenizer.",
            "Embedding output uses last-token pooling and normalization rather than chat generation.",
        ],
        examples: &["Qwen/Qwen3-Embedding-0.6B"],
    },
    architectures: &[],
    model_type: Some("qwen3"),
};
pub use source::{
    Embedder,
    WeightSource,
};

pub use super::dense::Config as DenseConfig;
use crate::text_config::TokenConfig;

/// Checkpoint settings for the pooled encoder. The token table and causal backbone share the residual width.
#[derive(Clone, Debug, PartialEq, clumsy_nn::ModelConfiguration)]
pub struct Config {
    pub embedding: TokenConfig,
    pub backbone: DenseConfig,
    #[config(at("rope_parameters"))]
    pub rope: crate::rotary::Rope,
    pub policy: EmbeddingPolicy,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct EmbeddingPolicy {
    pub model_type: Box<str>,
    #[serde(default)]
    pub use_sliding_window: bool,
}
impl Config {
    pub fn from_json(mut value: serde_json::Value) -> Result<Self> {
        crate::rotary::standardize(
            value.as_object_mut().context("expected a Qwen3 config object")?,
            &dense::ROPE,
        )?;
        Ok(serde_json::from_value(value)?)
    }
    /// Edit checkpoint keys for the token table and backbone together.
    pub fn edit_hf(&mut self, edit: impl FnOnce(&mut serde_json::Value)) -> Result<()> {
        crate::text_config::edit_hf(self, edit, Self::from_json)
    }
    fn supports(&self) -> Result<()> {
        ensure!(
            self.policy.model_type.as_ref() == "qwen3",
            "expected a dense Qwen3 embedding checkpoint"
        );
        ensure!(
            !self.policy.use_sliding_window,
            "embedding task requires full causal attention"
        );
        dense::ROPE.runs(self.rope.rope_type)
    }
    pub fn dimensions(&self, dimensions: Option<usize>) -> Result<usize> {
        let dimensions = dimensions.unwrap_or(self.embedding.hidden_size);
        ensure!(
            (32..=self.embedding.hidden_size).contains(&dimensions),
            "embedding dimensions must be in 32..={}",
            self.embedding.hidden_size
        );
        Ok(dimensions)
    }
    /// Per-sequence live activations. Cache-free SDPA is tiled: no N×N score
    /// tensor or retained KV slab is allocated. The coefficients cover rotary,
    /// normalization, Q/K/V, residual and gated-MLP intermediates in BF16/F32.
    fn workspace_bytes(&self, tokens: usize) -> Result<u64> {
        let width = self
            .embedding
            .hidden_size
            .checked_mul(16)
            .and_then(|n| self.backbone.intermediate_size.checked_mul(6)?.checked_add(n))
            .and_then(|n| {
                self.backbone
                    .num_attention_heads
                    .checked_mul(self.backbone.head_dim)?
                    .checked_mul(12)?
                    .checked_add(n)
            })
            .and_then(|n| {
                self.backbone
                    .num_key_value_heads
                    .checked_mul(self.backbone.head_dim)?
                    .checked_mul(8)?
                    .checked_add(n)
            })
            .context("embedding workspace width overflow")?;
        (tokens as u64)
            .checked_mul(width as u64)
            .and_then(|n| n.checked_mul(4))
            .filter(|&n| n <= isize::MAX as u64)
            .context("embedding workspace extent overflow")
    }
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub weight_budget: u64,
    pub weight_block_bytes: Option<u64>,
    pub phase_memory: clumsy_nn::resource::MemoryPolicy,
    pub retained_host_bytes: u64,
    /// Already-live peer models. Their backing remains charged to host limits
    /// but does not require a second device allocation.
    pub retained_resources: clumsy_nn::resource::Bundle,
    /// Execution owners for peer devices absent from this model's placement.
    pub retained_devices: Vec<Device>,
    pub workspace_bytes: u64,
    pub progress: Option<crate::progress::LoadProgress>,
}
impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            weight_budget: u64::MAX,
            weight_block_bytes: crate::ModelLoadOptions::default().weight_block_bytes,
            phase_memory: Default::default(),
            retained_host_bytes: 0,
            retained_resources: Default::default(),
            retained_devices: Vec::new(),
            workspace_bytes: 0,
            progress: None,
        }
    }
}

/// Parameters to optimize through the last-token pooled [`Model::encode`].
pub enum TrainingWeights {
    Dense,
    Lora(clumsy_nn::LoraConfig),
    /// Train BF16 masters for whole Linear projections using the deployment encoding on every forward.
    #[cfg(feature = "ggml")]
    Qat {
        scopes: Box<[Box<str>]>,
        format: clumsy_compute::encoding::QuantizedFormat,
    },
}

enum Training {
    Dense(clumsy_nn::VarStore),
    Lora(clumsy_nn::VarStore),
    #[cfg(feature = "ggml")]
    Qat(clumsy_nn::VarStore),
}

/// Resident weights only; no query or document state survives an encode call.
pub struct Model {
    config: Config,
    device: Device,
    placement: Placement,
    embedding: TokenTable,
    transformer: dense::Transformer,
    training: Option<Training>,
}
impl Model {
    pub async fn load(directory: impl AsRef<Path>, weights: Option<&Path>, device: Device) -> Result<Self> {
        let (config, source) = source::open_local(directory.as_ref(), weights).await?;
        Self::from_archive(config, source, device, LoadOptions::default()).await
    }
    /// Load the same config and weights as [`Self::load`]. Use [`Self::encode`] for
    /// the differentiable pooled vector; [`Self::embedding`] returns a host vector.
    pub async fn load_for_training(
        directory: impl AsRef<Path>,
        weights: Option<&Path>,
        device: Device,
        train: TrainingWeights,
    ) -> Result<Self> {
        let (config, source) = source::open_local(directory.as_ref(), weights).await?;
        let mut policy = crate::ModelLoadOptions {
            mode: clumsy_nn::LoadMode::Training,
            ..Default::default()
        };
        let full = matches!(train, TrainingWeights::Dense);
        match train {
            TrainingWeights::Dense => {}
            TrainingWeights::Lora(config) => policy.lora = Some(config),
            #[cfg(feature = "ggml")]
            TrainingWeights::Qat { scopes, format } => {
                ensure!(!scopes.is_empty(), "embedding QAT requires selected Linear projections");
                policy.weight_qat = scopes;
                policy.weight_qat_format = Some(format);
            }
        }
        Self::from_archive_admitted(config, source, device, LoadOptions::default(), policy, |placement| {
            if full {
                for backing in placement.resource_bundle()?.backings {
                    for weight in backing.members {
                        ensure!(
                            weight.encoding.is_none(),
                            "dense training cannot update packed weight {}",
                            weight.name
                        );
                    }
                }
            }
            Ok(())
        })
        .await
    }
    pub async fn from_archive(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
    ) -> Result<Self> {
        Self::from_archive_admitted(
            config,
            source,
            device.clone(),
            options.clone(),
            Default::default(),
            |placement| {
                source::admit_resources(
                    placement,
                    &device,
                    &options,
                    false,
                    options.retained_host_bytes,
                    options.workspace_bytes,
                )
            },
        )
        .await
    }
    async fn from_archive_admitted(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
        policy: crate::ModelLoadOptions,
        admit: impl FnOnce(&Placement) -> Result<()>,
    ) -> Result<Self> {
        config.supports()?;
        options.phase_memory.validate()?;
        ensure!(options.weight_budget > 0, "embedding weight budget must be positive");
        let info = |name: &str| -> Result<(DType, bool)> {
            if source.is_gguf() {
                let info = source.saved_weight(name)?;
                Ok((info.dtype, info.encoding.is_some()))
            } else {
                Ok((source.tensor(name)?.tensor_dtype()?, false))
            }
        };
        let (table_dtype, packed_table) = info("embed_tokens.weight")?;
        ensure!(
            packed_table || table_dtype == DType::BF16,
            "embedding table must be BF16 or packed GGML"
        );
        let norm_dtype = |name: &str| -> Result<DType> {
            let (dtype, packed) = info(name)?;
            ensure!(
                !packed && matches!(dtype, DType::BF16 | DType::F32),
                "normalization {name} must be dense BF16/F32"
            );
            Ok(dtype)
        };
        let final_dtype = norm_dtype("norm.weight")?;
        let mut norms = Vec::new();
        for index in 0..config.backbone.num_hidden_layers {
            let mut dtypes = [DType::BF16; 4];
            for (slot, name) in [
                "input_layernorm",
                "post_attention_layernorm",
                "self_attn.q_norm",
                "self_attn.k_norm",
            ]
            .into_iter()
            .enumerate()
            {
                dtypes[slot] = norm_dtype(&format!("layers.{index}.{name}.weight"))?;
            }
            norms.push(dtypes);
        }
        let policy = crate::ModelLoadOptions {
            weight_block_bytes: options.weight_block_bytes,
            phase_memory: options.phase_memory,
            retained_host_bytes: options.retained_host_bytes,
            progress: options.progress,
            ..policy
        };
        if let Some(progress) = &policy.progress {
            progress.clear_memory();
        }
        let loading = crate::model::ResidentLoading::new(&source, &device, &policy);
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![PlacementOwner::new(
                "qwen3_embedding",
                device.clone(),
                options.weight_budget,
            )],
        )?;
        if let Some(config) = &policy.lora {
            placement.configure_lora(config)?;
        }
        placement.configure_qat_projections(&policy.weight_qat, policy.weight_qat_format)?;
        let variables = placement.builder(DType::BF16)?;
        let embedding = variables
            .pp("embed_tokens")
            .with_group("embedding", async |v| config.embedding.table(packed_table, v).await)
            .await?;
        ensure!(
            config.embedding.hidden_size == config.backbone.hidden_size,
            "inconsistent Qwen3 embedding width"
        );
        config.dimensions(None)?;
        let transformer =
            dense::Transformer::load_with_norm_dtypes(variables, &config.backbone, &config.rope, final_dtype, &norms)
                .await?;
        let training = loading
            .materialize_admitted(&placement, None, || Ok(crate::decoder::StateSpec::default()), admit)
            .await?
            .map(|store| {
                #[cfg(feature = "ggml")]
                if !policy.weight_qat.is_empty() {
                    return Training::Qat(store);
                }
                if policy.lora.is_some() {
                    Training::Lora(store)
                } else {
                    Training::Dense(store)
                }
            });
        if let Some(progress) = &policy.progress {
            progress.stage("ready");
        }
        Ok(Self {
            config,
            device,
            placement,
            embedding,
            transformer,
            training,
        })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn placement(&self) -> &Placement {
        &self.placement
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    /// Recompute each decoder layer during backward instead of retaining its
    /// activations. Applies to the uncached forward of a LoRA training load and
    /// changes no value. Layer boundaries and rotary tables are still retained, and
    /// an observer receives each replayed layer's output but not its interior values.
    pub fn set_activation_checkpointing(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || matches!(self.training, Some(Training::Lora(_))),
            "activation checkpointing requires a LoRA training load"
        );
        self.transformer.set_activation_checkpointing(enabled);
        Ok(())
    }
    /// Canonical dense parameters, selected QAT masters, or just the LoRA A/B factors.
    pub fn parameters(&self) -> Result<clumsy_nn::Parameters> {
        let store = match self
            .training
            .as_ref()
            .context("embedding model was not loaded for training")?
        {
            Training::Dense(store) | Training::Lora(store) => store,
            #[cfg(feature = "ggml")]
            Training::Qat(store) => store,
        };
        Ok(store.parameters())
    }
    /// Write full inference weights after dense training or QAT. Reload with the
    /// original config directory and `Some(file)` in [`Self::load`].
    pub async fn save_weights(&self, file: impl AsRef<Path>) -> Result<()> {
        match &self.training {
            Some(Training::Dense(store)) => store.save(file).await,
            #[cfg(feature = "ggml")]
            Some(Training::Qat(_)) => {
                self.placement
                    .export(
                        file.as_ref(),
                        clumsy_nn::ExportRequest::Qat {
                            mode: clumsy_nn::QatExport::Full,
                            metadata: &Default::default(),
                        },
                    )
                    .await?;
                Ok(())
            }
            _ => anyhow::bail!("saving full embedding weights requires dense or QAT training"),
        }
    }
    /// Persistent weight, loader and ordinary-transfer backing. Per-request
    /// tokens, output vectors and activations are not part of this bundle.
    pub fn resident_resources(&self) -> Result<clumsy_nn::resource::Bundle> {
        source::resident_resources(&self.placement, &self.device)
    }
    /// Return the final-normalized hidden state of the last unpadded token.
    pub async fn encode(&self, tokens: &[U24]) -> Result<Tensor> {
        self.encode_observed(tokens, |_, _| {}).await
    }
    /// Observe the ordinary dense stages without changing pooling or arithmetic.
    /// With activation checkpointing on, a replayed layer reports its output but not its interior values.
    pub async fn encode_observed(&self, tokens: &[U24], mut observe: impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        ensure!(
            !tokens.is_empty() && tokens.len() <= self.config.backbone.max_position_embeddings,
            "embedding token count outside model context"
        );
        ensure!(
            tokens
                .iter()
                .all(|t| (t.get() as usize) < self.config.embedding.vocab_size),
            "embedding token outside vocabulary"
        );
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = async {
            let input = self.embedding.lookup(tokens, &self.device).await?;
            observe("embed_tokens", &input);
            let output = self
                .transformer
                .forward(&input, &self.config.backbone, None, &mut observe)
                .await?;
            output
                .narrow(0, tokens.len() - 1, 1)?
                .reshape(&[self.config.embedding.hidden_size])
        }
        .await;
        execution.finish().await?;
        result
    }
    pub async fn embedding(&self, tokens: &[U24], dimensions: Option<usize>) -> Result<Vec<f32>> {
        let dimensions = self.config.dimensions(dimensions)?;
        let output = self
            .encode(tokens)
            .await?
            .narrow(0, 0, dimensions)?
            .to_dtype(DType::F32)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .contiguous()
            .await?;
        let mut values = output.as_slice::<f32>()?.to_vec();
        normalize(&mut values)?;
        Ok(values)
    }
}

fn normalize(values: &mut [f32]) -> Result<()> {
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "embedding contains non-finite values"
    );
    let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
    ensure!(norm.is_finite() && norm > 0., "embedding has no finite direction");
    for value in values {
        *value /= norm;
    }
    Ok(())
}
