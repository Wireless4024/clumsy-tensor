//! Captured checkpoint metadata and independently admitted embedding batches.
use super::*;
use clumsy_nn::resource::{
    Arena,
    Phase,
};

/// An explicit weight override keeps HF tokenizer/config metadata independent
/// of quantized exports. Hub revisions are resolved once per configuration.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum WeightSource {
    Local(PathBuf),
    Hub {
        repository: String,
        filename: String,
        revision: String,
    },
}

pub struct Embedder {
    config: Config,
    tokenizer: tokenizers::Tokenizer,
    source: SourceArchive<'static>,
    adapter: Option<clumsy_nn::peft::AdapterFile>,
}
impl Embedder {
    pub async fn resolve(identifier: &str, weights: Option<&WeightSource>, options: PretrainedOptions) -> Result<Self> {
        ensure!(
            !identifier.is_empty() && options.subfolder().is_empty(),
            "embedding source requires a checkpoint root"
        );
        let path = Path::new(identifier);
        let (config, directory, default_weights) = if path.is_dir() {
            (
                read_config(&path.join("config.json"))?,
                path.to_owned(),
                path.to_owned(),
            )
        } else {
            ensure!(
                !path.is_absolute() && !identifier.starts_with('.'),
                "local embedding checkpoint directory does not exist"
            );
            hub_metadata(identifier, &options, weights.is_none()).await?
        };
        let mut tokenizer = tokenizers::Tokenizer::from_file(directory.join("tokenizer.json"))
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        // Reject an overlong request ourselves; never silently change a stored
        // document through a tokenizer's saved truncation/padding settings.
        tokenizer
            .with_truncation(None)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        tokenizer.with_padding(None);
        let weights = match weights {
            None => default_weights,
            Some(WeightSource::Local(path)) => path.clone(),
            Some(WeightSource::Hub {
                repository,
                filename,
                revision,
            }) => hub_weight(repository, filename, revision, &options).await?,
        };
        let source = open_weights(&weights, &config).await?;
        ensure!(
            source.is_file_backed(),
            "embedding configuration requires captured file-backed weights"
        );
        Ok(Self {
            config,
            tokenizer,
            source,
            adapter: None,
        })
    }
    /// Attach saved query/value factors to this source, without changing its base
    /// weights. Validate every layer and width before accepting the configuration.
    pub fn with_adapter(mut self, adapter: clumsy_nn::peft::AdapterFile) -> Result<Self> {
        let config = &self.config;
        adapter.validate_linear_shapes(|target| {
            let projection = target
                .strip_prefix("layers.")
                .and_then(|name| name.split_once(".self_attn."));
            let heads = projection
                .and_then(|(layer, projection)| {
                    let index: usize = layer.parse().ok()?;
                    if index >= config.backbone.num_hidden_layers || layer != index.to_string() {
                        return None;
                    }
                    match projection {
                        "q_proj" => Some(config.backbone.num_attention_heads),
                        "v_proj" => Some(config.backbone.num_key_value_heads),
                        _ => None,
                    }
                })
                .with_context(|| format!("unsupported Qwen3-Embedding adapter target: {target}"))?;
            Ok((
                config.embedding.hidden_size,
                heads
                    .checked_mul(config.backbone.head_dim)
                    .context("projection width overflow")?,
            ))
        })?;
        self.adapter = Some(adapter);
        Ok(self)
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    /// Includes checkpoint post-processing (in particular the trained terminal
    /// token). The caller owns the query instruction; no chat template is used.
    pub fn tokenize(&self, input: &str) -> Result<Vec<U24>> {
        ensure!(!input.is_empty(), "embedding input must not be empty");
        let encoding = self
            .tokenizer
            .encode(input, true)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        ensure!(
            !encoding.is_empty() && encoding.len() <= self.config.backbone.max_position_embeddings,
            "embedding input has {} tokens; model capacity is {}",
            encoding.len(),
            self.config.backbone.max_position_embeddings
        );
        encoding
            .get_ids()
            .iter()
            .map(|&id| {
                ensure!(
                    (id as usize) < self.config.embedding.vocab_size,
                    "tokenizer token outside embedding vocabulary"
                );
                U24::checked(id).context("embedding token exceeds U24")
            })
            .collect()
    }
    /// Load against the first batch's complete working set before reading weight
    /// payloads. The returned model may serve later independently admitted batches.
    pub async fn load_for_batch(
        &self,
        inputs: &[Vec<U24>],
        dimensions: Option<usize>,
        device: Device,
        options: LoadOptions,
    ) -> Result<Model> {
        let batch = Batch::new(&self.config, inputs, dimensions, &options)?;
        let mut policy = crate::ModelLoadOptions::default();
        if let Some(adapter) = &self.adapter {
            let (config, factors) = adapter.read().await?;
            policy.lora = Some(config);
            policy.lora_factors = Some(factors);
        }
        Model::from_archive_admitted(
            self.config.clone(),
            self.source.fork(),
            device.clone(),
            options.clone(),
            policy,
            |placement| batch.admit(placement, &device, &options, false),
        )
        .await
    }
    /// Process each sequence independently and preserve input order. The caller
    /// retains admission through accepted file I/O and device drain.
    pub async fn embed(
        &self,
        inputs: &[Vec<U24>],
        dimensions: Option<usize>,
        device: Device,
        options: LoadOptions,
    ) -> Result<Vec<Vec<f32>>> {
        let model = self.load_for_batch(inputs, dimensions, device, options.clone()).await?;
        model.embed(inputs, dimensions, options).await
    }
}

impl Model {
    /// Reuse weights while admitting this batch's actual token/output/workspace
    /// backing. Each input starts independently, without a retained KV state.
    pub async fn embed(
        &self,
        inputs: &[Vec<U24>],
        dimensions: Option<usize>,
        options: LoadOptions,
    ) -> Result<Vec<Vec<f32>>> {
        let batch = Batch::new(&self.config, inputs, dimensions, &options)?;
        batch.admit(&self.placement, &self.device, &options, true)?;
        let mut output = Vec::with_capacity(inputs.len());
        for input in inputs {
            if let Some(progress) = &options.progress {
                progress.stage("embedding");
            }
            output.push(self.embedding(input, Some(batch.dimensions)).await?);
        }
        Ok(output)
    }
}

struct Batch {
    dimensions: usize,
    host_bytes: u64,
    activation_bytes: u64,
}
impl Batch {
    fn new(config: &Config, inputs: &[Vec<U24>], dimensions: Option<usize>, options: &LoadOptions) -> Result<Self> {
        let dimensions = config.dimensions(dimensions)?;
        ensure!(!inputs.is_empty(), "embedding batch must not be empty");
        for input in inputs {
            ensure!(
                !input.is_empty()
                    && input.len() <= config.backbone.max_position_embeddings
                    && input.iter().all(|id| (id.get() as usize) < config.embedding.vocab_size),
                "embedding sequence outside checkpoint bounds"
            );
        }
        let tokens = inputs.iter().try_fold(0usize, |n, input| {
            n.checked_add(input.len())
                .context("embedding batch token extent overflow")
        })?;
        let output_bytes = inputs
            .len()
            .checked_mul(dimensions)
            .and_then(|n| n.checked_mul(4))
            .context("embedding output extent overflow")?;
        let host_bytes = tokens
            .checked_mul(std::mem::size_of::<U24>())
            .and_then(|n| n.checked_add(output_bytes))
            .context("embedding host extent overflow")? as u64;
        let host_bytes = options
            .retained_host_bytes
            .checked_add(host_bytes)
            .context("embedding retained host extent overflow")?;
        let longest = inputs.iter().map(Vec::len).max().unwrap();
        let activation_bytes = config
            .workspace_bytes(longest)?
            .checked_add(options.workspace_bytes)
            .filter(|&n| n <= isize::MAX as u64)
            .context("embedding activation extent overflow")?;
        Ok(Self {
            dimensions,
            host_bytes,
            activation_bytes,
        })
    }
    fn admit(&self, placement: &Placement, device: &Device, options: &LoadOptions, loaded: bool) -> Result<()> {
        admit_resources(
            placement,
            device,
            options,
            loaded,
            self.host_bytes,
            self.activation_bytes,
        )
    }
}

pub(super) fn admit_resources(
    placement: &Placement,
    device: &Device,
    options: &LoadOptions,
    loaded: bool,
    host_bytes: u64,
    activation_bytes: u64,
) -> Result<()> {
    let mut bundle = resident_resources(placement, device)?;
    let mut live = if loaded {
        bundle.all_backings().collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let first = bundle.backings.len();
    bundle.append("peer/", &options.retained_resources)?;
    live.extend(first..bundle.backings.len());
    let host = bundle.backing("embedding/retained_host", Arena::Host { pinned: false }, host_bytes);
    live.push(host);
    let workspace = bundle.backing("embedding/activations", Arena::on(device)?, activation_bytes);
    bundle.component("embedding/request", [host, workspace])?;
    let report = bundle.evaluate(
        &[Phase::new("qwen3_embedding", bundle.all_components())],
        &live,
        options.phase_memory,
        |selector| {
            if selector == device.memory_domain() {
                return placement.resource_capacity(selector);
            }
            for owner in &options.retained_devices {
                if owner.memory_domain() == selector {
                    return owner.allocation_memory();
                }
            }
            anyhow::bail!("retained resource has no execution owner")
        },
    )?;
    if let Some(progress) = &options.progress {
        progress.memory(bundle, report.clone());
    }
    report.require()
}

pub(super) fn resident_resources(placement: &Placement, device: &Device) -> Result<clumsy_nn::resource::Bundle> {
    let mut bundle = placement.resource_bundle()?;
    let staging = bundle.backing(
        "embedding/transfer_staging",
        Arena::Host { pinned: true },
        placement.transfer_staging_bytes(device)?,
    );
    bundle.component("embedding/transfer_staging", [staging])?;
    Ok(bundle)
}

fn read_config(path: &Path) -> Result<Config> {
    let config = Config::from_json(serde_json::from_slice(
        &std::fs::read(path).with_context(|| format!("reading {}", path.display()))?,
    )?)?;
    config.supports()?;
    Ok(config)
}

pub(super) async fn open_local(directory: &Path, weights: Option<&Path>) -> Result<(Config, SourceArchive<'static>)> {
    let config = read_config(&directory.join("config.json"))?;
    let source = open_weights(weights.unwrap_or(directory), &config).await?;
    Ok((config, source))
}

async fn open_weights(path: &Path, config: &Config) -> Result<SourceArchive<'static>> {
    if path.extension().is_some_and(|extension| extension == "gguf") {
        #[cfg(feature = "ggml")]
        {
            use clumsy_nn::MetadataValue;
            let archive = clumsy_nn::GgufArchive::open(path).await?;
            crate::qwen::gguf::TextHeader {
                block_count: config.backbone.num_hidden_layers.try_into()?,
                context_length: config.backbone.max_position_embeddings.try_into()?,
                embedding_length: config.embedding.hidden_size.try_into()?,
                feed_forward_length: config.backbone.intermediate_size.try_into()?,
                heads: config.backbone.num_attention_heads.try_into()?,
                kv_heads: config.backbone.num_key_value_heads.try_into()?,
                rms_epsilon: config.backbone.rms_norm_eps,
                rope_base: config.rope.rope_theta,
            }
            .check(&archive, "qwen3", "embed_tokens.weight", config.embedding.vocab_size)?;
            let metadata = archive.metadata();
            for field in ["attention.key_length", "attention.value_length", "rope.dimension_count"] {
                if let Some(value) = metadata.get(format!("qwen3.{field}").as_str()) {
                    ensure!(
                        matches!(value, MetadataValue::U32(value) if *value as usize == config.backbone.head_dim),
                        "GGUF {field} disagrees with embedding head width"
                    );
                }
            }
            return archive.into_inference_weight_source();
        }
        #[cfg(not(feature = "ggml"))]
        anyhow::bail!("GGUF embedding weights require the ggml feature");
    }
    let _ = config;
    SourceArchive::open(path).await
}

#[cfg(feature = "hf-hub")]
async fn hub_metadata(
    identifier: &str,
    options: &PretrainedOptions,
    acquire_weights: bool,
) -> Result<(Config, PathBuf, PathBuf)> {
    let (hub, path) = crate::pretrained::HubFiles::resolve(identifier, options.clone(), "config.json").await?;
    let config = read_config(&path)?;
    hub.file("tokenizer.json").await?;
    let directory = path.parent().context("embedding config has no parent")?.to_owned();
    let weights = if acquire_weights {
        hub.file("model.safetensors").await?
    } else {
        directory.clone()
    };
    Ok((config, directory, weights))
}
#[cfg(not(feature = "hf-hub"))]
async fn hub_metadata(_: &str, _: &PretrainedOptions, _: bool) -> Result<(Config, PathBuf, PathBuf)> {
    anyhow::bail!("Hub embedding sources require hf-hub; local checkpoint directories also work")
}
#[cfg(feature = "hf-hub")]
async fn hub_weight(repository: &str, filename: &str, revision: &str, options: &PretrainedOptions) -> Result<PathBuf> {
    let mut options = options.clone();
    options.revision = Some(revision.into());
    let hub = crate::pretrained::HubFiles::new(repository, options).await?;
    hub.file(filename).await
}
#[cfg(not(feature = "hf-hub"))]
async fn hub_weight(_: &str, _: &str, _: &str, _: &PretrainedOptions) -> Result<PathBuf> {
    anyhow::bail!("Hub embedding weight overrides require hf-hub")
}
