//! Local interchange for plain LoRA on named Linear projections. File layouts
//! do not select model layers: `read` preserves names; model owners can instead
//! use `read_mapped` to translate them to exact construction scopes.
use crate::{
    DType,
    Device,
    LoraConfig,
    LoraFactors,
    Result,
    SourceArchive,
};
use anyhow::{
    Context,
    bail,
    ensure,
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    path::Path,
    rc::Rc,
};
mod write;
pub use write::{
    save,
    save_component,
};
pub const CONFIG: &str = "adapter_config.json";
pub const WEIGHTS: &str = "adapter_model.safetensors";
#[derive(Clone)]
struct Layout {
    prefix: String,
    factors: [&'static str; 2],
    scalar_alphas: bool,
}
/// Fields this reader gives a meaning.
const INTERPRETED: &[&str] = &[
    "peft_type",
    "r",
    "lora_alpha",
    "use_rslora",
    "bias",
    "init_lora_weights",
];
/// Fields that identify the base model, select modules or configure training.
/// None of them changes what saved factors compute: the factor names already
/// say which modules are adapted, and initializer settings matter only through
/// `init_lora_weights`.
const INERT: &[&str] = &[
    "task_type",
    "auto_mapping",
    "peft_version",
    "base_model_name_or_path",
    "revision",
    "inference_mode",
    "target_modules",
    "exclude_modules",
    "layers_to_transform",
    "layers_pattern",
    "lora_dropout",
    "megatron_core",
    "qalora_group_size",
    "loftq_config",
    "eva_config",
    "corda_config",
    "astra_config",
    "lora_ga_config",
    "runtime_config",
];
/// Initializers that leave the base weights alone and select no LoRA variant.
const PLAIN_INITIALIZERS: &[&str] = &["gaussian", "eva", "orthogonal", "nora"];
/// Mappings PEFT saves as `{}` when they hold nothing. An empty object leaves
/// no other option unset: PEFT builds a variant's default configuration from
/// `{}`, so an object is read as a selection.
const EMPTY_MAPPINGS: &[&str] = &["rank_pattern", "alpha_pattern"];

/// Opened, validated configuration and immutable factor-file generation.
#[derive(Clone)]
pub struct AdapterFile(Rc<Inner>);
struct Inner {
    layout: Layout,
    config: LoraConfig,
    weights: SourceArchive<'static>,
}
impl std::fmt::Debug for AdapterFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdapterFile")
            .field("rank", &self.rank())
            .field("alpha", &self.alpha())
            .field("modules", &self.modules().len())
            .finish()
    }
}
impl AdapterFile {
    /// Open a local PEFT directory or a safetensors file with a sibling adapter_config.json.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            return Self::open_directory(path).await;
        }
        ensure!(
            path.extension().is_some_and(|e| e == "safetensors"),
            "adapter factors are read from safetensors and {} is not a .safetensors file; a pickled adapter_model.bin is not read",
            path.display()
        );
        Self::open_peft_files(path.with_file_name(CONFIG), path).await
    }
    /// Open only the standard PEFT pair in a directory, not a named factor file.
    pub async fn open_directory(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        Self::open_peft_files(directory.join(CONFIG), directory.join(WEIGHTS)).await
    }
    /// Open the configuration and factor files already resolved by a transport.
    pub async fn open_peft_files(config: impl AsRef<Path>, weights: impl AsRef<Path>) -> Result<Self> {
        let (config, weights) = (config.as_ref(), weights.as_ref());
        let json: Value = crate::Sidecar::Config.json(config).with_context(|| {
            format!(
                "a PEFT adapter needs its {CONFIG} beside the factors: {}",
                config.display()
            )
        })?;
        Self::from_peft_config(&json, weights).await
    }
    /// Open plain PEFT factors after the model-specific loader has consumed its
    /// own config extensions. All remaining PEFT options are checked as usual.
    pub async fn from_peft_config(json: &Value, weights: impl AsRef<Path>) -> Result<Self> {
        let weights = weights.as_ref();
        let (rank, alpha) = interpret(
            json.as_object()
                .with_context(|| format!("{CONFIG} must be a JSON object"))?,
        )?;
        ensure!(
            weights.try_exists()?,
            "adapter factors are read from safetensors and {} is missing; a pickled adapter_model.bin is not read",
            weights.display()
        );
        let weights = SourceArchive::open_files([weights]).await?;
        Self::from_weights(
            weights,
            Layout {
                prefix: "base_model.model.".into(),
                factors: ["lora_A", "lora_B"],
                scalar_alphas: false,
            },
            rank,
            alpha,
        )
    }
    /// Read a Diffusers component or plain model-only file. Prefixed files must
    /// belong entirely to `component`; bare keys are exact module names.
    pub async fn open_component(path: impl AsRef<Path>, component: &str) -> Result<Self> {
        ensure!(
            !component.is_empty() && !component.contains('.'),
            "expected one component name"
        );
        let weights = SourceArchive::open_files([path.as_ref()]).await?;
        let prefix = format!("{component}.");
        if let Some(raw) = weights.shards()[0].metadata.get("lora_adapter_metadata") {
            let fields: serde_json::Map<String, Value> =
                serde_json::from_str(raw).context("invalid lora_adapter_metadata")?;
            let config = fields
                .into_iter()
                .map(|(k, v)| {
                    Ok((
                        k.strip_prefix(&prefix)
                            .with_context(|| format!("unsupported adapter metadata {k}; expected {component} only"))?
                            .to_owned(),
                        v,
                    ))
                })
                .collect::<Result<_>>()?;
            let (rank, alpha) = interpret(&config).context("Diffusers component LoRA metadata")?;
            let factors = if weights.tensors().keys().any(|k| k.ends_with(".lora_A.weight")) {
                ["lora_A", "lora_B"]
            } else {
                ["lora.down", "lora.up"]
            };
            return Self::from_weights(
                weights,
                Layout {
                    prefix,
                    factors,
                    scalar_alphas: false,
                },
                rank,
                alpha,
            );
        }
        let prefixed = weights.tensors().keys().any(|k| k.starts_with(&prefix));
        Self::model_only(weights, if prefixed { prefix } else { String::new() }).await
    }
    async fn model_only(mut weights: SourceArchive<'static>, prefix: String) -> Result<Self> {
        let layout = Layout {
            prefix,
            factors: ["lora_A", "lora_B"],
            scalar_alphas: true,
        };
        let (name, a) = weights
            .tensors()
            .iter()
            .find(|(key, _)| key.ends_with(".lora_A.weight"))
            .context(
                "expected a ComfyUI model-only .lora_A.weight tensor or embedded Diffusers lora_adapter_metadata",
            )?;
        let rank = *a
            .shape
            .first()
            .filter(|&&r| r > 0)
            .with_context(|| format!("invalid LoRA rank at {name}"))?;
        let targets = modules(&weights, rank, &layout)?;
        let mut common = None;
        for scope in &targets {
            let key = format!("{}{scope}.alpha", layout.prefix);
            let alpha = if let Some(tensor) = weights.tensors().get(key.as_str()) {
                ensure!(
                    tensor.shape.is_empty() && matches!(tensor.tensor_dtype()?, DType::F16 | DType::BF16 | DType::F32),
                    "{key} must be a floating-point scalar"
                );
                f64::from(
                    weights
                        .load_tensor(&key, &Device::Cpu)
                        .await?
                        .to_dtype(DType::F32)
                        .await?
                        .as_slice::<f32>()?[0],
                )
            } else {
                rank as f64
            };
            ensure!(alpha.is_finite(), "nonfinite alpha for {scope}");
            if let Some(first) = common {
                ensure!(
                    first == alpha,
                    "LoRA alpha {alpha} for {scope} differs from {first}; per-projection scaling is unsupported"
                );
            }
            common = Some(alpha);
        }
        Self::validated(
            weights,
            layout,
            rank,
            common.context("adapter holds no LoRA factors")?,
            targets,
        )
    }
    fn from_weights(weights: SourceArchive<'static>, layout: Layout, rank: usize, alpha: f64) -> Result<Self> {
        let modules = modules(&weights, rank, &layout)?;
        Self::validated(weights, layout, rank, alpha, modules)
    }
    fn validated(
        weights: SourceArchive<'static>,
        layout: Layout,
        rank: usize,
        alpha: f64,
        modules: Box<[Box<str>]>,
    ) -> Result<Self> {
        let config = LoraConfig {
            targets: modules,
            rank,
            alpha,
        };
        config.check()?;
        Ok(Self(Rc::new(Inner {
            layout,
            config,
            weights,
        })))
    }
    /// Exact projection names and scale from the captured header, without reading factors.
    pub fn config(&self) -> &LoraConfig {
        &self.0.config
    }
    pub fn rank(&self) -> usize {
        self.config().rank
    }
    /// The alpha whose ratio to the rank is the adapter's scale. For an rsLoRA
    /// adapter this is not the configured `lora_alpha`: PEFT scales that one by
    /// `1 / sqrt(r)`, so the value here is chosen to give the same F32 scale.
    pub fn alpha(&self) -> f64 {
        self.config().alpha
    }
    /// HF module paths of the adapted projections, as the adapter names them.
    pub fn modules(&self) -> &[Box<str>] {
        &self.config().targets
    }
    /// Check each factor pair against its base Linear's (input, output) widths
    /// using only the captured archive header.
    pub fn validate_linear_shapes(&self, mut widths: impl FnMut(&str) -> Result<(usize, usize)>) -> Result<()> {
        let inner = &*self.0;
        for module in self.modules() {
            let (input, output) = widths(module)?;
            for (factor, expected) in inner
                .layout
                .factors
                .iter()
                .zip(self.config().factor_shapes(input, output))
            {
                let name = format!("{}{module}.{factor}.weight", inner.layout.prefix);
                let shape = inner.weights.tensors()[name.as_str()].shape.as_ref();
                ensure!(
                    shape == expected,
                    "adapter tensor {name} has shape {shape:?}, expected {expected:?}"
                );
            }
        }
        Ok(())
    }
    /// Read F32 factors using exact local model names, without a model registry.
    pub async fn read(&self) -> Result<(LoraConfig, LoraFactors)> {
        Ok((self.config().clone(), self.read_factors().await?))
    }
    /// Read the factors for the exact scopes in [`Self::config`] after admission.
    pub fn read_factors(&self) -> impl Future<Output = Result<LoraFactors>> {
        self.read_targets(self.modules())
    }
    /// Read every factor as an F32 host copy, with each module path mapped by
    /// `scope` onto the projection scope the receiving model declares. Whether
    /// those scopes exist and fit is checked by the load that installs them.
    pub async fn read_mapped(&self, scope: impl Fn(&str) -> Result<String>) -> Result<(LoraConfig, LoraFactors)> {
        let config = LoraConfig {
            targets: self
                .modules()
                .iter()
                .map(|module| scope(module).map(String::into_boxed_str))
                .collect::<Result<_>>()?,
            rank: self.rank(),
            alpha: self.alpha(),
        };
        let factors = self.read_targets(&config.targets).await?;
        Ok((config, factors))
    }
    async fn read_targets(&self, targets: &[Box<str>]) -> Result<LoraFactors> {
        let inner = &*self.0;
        inner
            .weights
            .check_generation()
            .await
            .context("the adapter file changed after it was resolved")?;
        let mut weights = inner.weights.fork();
        let mut factors = LoraFactors::new();
        for (module, target) in self.modules().iter().zip(targets) {
            let mut pair = Vec::with_capacity(2);
            for factor in inner.layout.factors {
                let stored = weights
                    .load_tensor(
                        &format!("{}{module}.{factor}.weight", inner.layout.prefix),
                        &Device::Cpu,
                    )
                    .await?;
                // Widening a half-precision factor is exact.
                pair.push(stored.to_dtype(DType::F32).await?);
            }
            factors
                .insert(target.as_ref(), &pair[0], &pair[1])
                .await
                .with_context(|| format!("adapter module {module}"))?;
        }
        Ok(factors)
    }
    /// Cache compatibility of the interpreted configuration and the captured
    /// factor file generation, in the sense of
    /// [`SourceArchive::file_generation_identity`]: no payload is hashed.
    pub async fn identity(&self) -> Result<Value> {
        Ok(serde_json::json!({
            "rank": self.rank(),
            "alpha": self.alpha(),
            "weights": self.0.weights.file_generation_identity().await?,
        }))
    }
}

/// Rank and effective alpha of a configuration this reader can apply in full.
fn interpret(config: &serde_json::Map<String, Value>) -> Result<(usize, f64)> {
    let field = |name: &str| config.get(name).filter(|value| !value.is_null());
    ensure!(
        field("peft_type").and_then(Value::as_str) == Some("LORA"),
        "{CONFIG} peft_type is {}; only LORA adapters are read",
        field("peft_type").unwrap_or(&Value::Null)
    );
    let rank = field("r")
        .and_then(Value::as_u64)
        .filter(|rank| *rank > 0)
        .and_then(|rank| usize::try_from(rank).ok())
        .with_context(|| format!("{CONFIG} needs a positive integer r"))?;
    let alpha = field("lora_alpha")
        .and_then(Value::as_f64)
        .with_context(|| format!("{CONFIG} needs a numeric lora_alpha"))?;
    if let Some(bias) = field("bias") {
        ensure!(
            bias.as_str() == Some("none"),
            "{CONFIG} sets bias = {bias}; adapters that train base biases are not read"
        );
    }
    if let Some(initializer) = field("init_lora_weights") {
        ensure!(
            initializer.is_boolean()
                || initializer
                    .as_str()
                    .is_some_and(|name| PLAIN_INITIALIZERS.contains(&name)),
            "{CONFIG} sets init_lora_weights = {initializer}, which rewrites the base weights or selects a LoRA \
             variant; convert the adapter to plain LoRA factors first"
        );
    }
    let rslora = match field("use_rslora") {
        None => false,
        Some(Value::Bool(enabled)) => *enabled,
        Some(other) => bail!("{CONFIG} use_rslora must be a boolean, not {other}"),
    };
    for (name, value) in config {
        if INTERPRETED.contains(&name.as_str()) || INERT.contains(&name.as_str()) {
            continue;
        }
        let unset = match value {
            Value::Null => true,
            Value::Bool(enabled) => !enabled,
            Value::String(text) => text.is_empty(),
            Value::Array(items) => items.is_empty(),
            Value::Object(fields) => fields.is_empty() && EMPTY_MAPPINGS.contains(&name.as_str()),
            Value::Number(_) => false,
        };
        ensure!(
            unset,
            "{CONFIG} sets {name} = {value}; only plain LoRA factors with one rank and one alpha are applied, and \
             this option is not known to leave them unchanged"
        );
    }
    let alpha = if rslora {
        // PEFT multiplies by `lora_alpha / sqrt(r)` rounded to the factor dtype.
        // An F32 times a rank is exact in F64, so dividing it by the rank again
        // returns that same F32 scale.
        f64::from((alpha / (rank as f64).sqrt()) as f32) * rank as f64
    } else {
        alpha
    };
    Ok((rank, alpha))
}

/// Module paths of an adapter file that holds nothing but complete Linear
/// factor pairs of the configured rank. Headers only.
fn modules(weights: &SourceArchive<'_>, rank: usize, layout: &Layout) -> Result<Box<[Box<str>]>> {
    let mut found = BTreeMap::<&str, [Option<&[usize]>; 2]>::new();
    for (name, tensor) in weights.tensors() {
        if layout.scalar_alphas
            && name.starts_with(&layout.prefix)
            && let Some(module) = name.strip_suffix(".alpha")
        {
            ensure!(
                weights
                    .tensors()
                    .contains_key(format!("{module}.lora_A.weight").as_str()),
                "adapter scalar {name} has no matching factor pair"
            );
            continue;
        }
        let factor = name.strip_prefix(layout.prefix.as_str()).and_then(|rest| {
            layout.factors.iter().enumerate().find_map(|(slot, factor)| {
                rest.strip_suffix(".weight")?
                    .strip_suffix(factor)?
                    .strip_suffix('.')
                    .filter(|module| !module.is_empty())
                    .map(|module| (module, slot))
            })
        });
        let Some((module, slot)) = factor else {
            bail!(
                "adapter tensor {name} is not a LoRA factor of a Linear module \
                 (expected {}<module>.{}.weight or .{}.weight); adapters with other parameters are not read",
                layout.prefix,
                layout.factors[0],
                layout.factors[1]
            );
        };
        let dtype = tensor
            .tensor_dtype()
            .with_context(|| format!("adapter tensor {name}"))?;
        ensure!(
            matches!(dtype, DType::F32 | DType::F16 | DType::BF16),
            "adapter tensor {name} is stored as {dtype:?}; factors are read from F32, F16 or BF16"
        );
        ensure!(
            tensor.shape.len() == 2,
            "adapter tensor {name} has shape {:?}; only the matrix factors of Linear modules are read",
            tensor.shape
        );
        found.entry(module).or_default()[slot] = Some(&tensor.shape);
    }
    ensure!(!found.is_empty(), "adapter holds no LoRA factors");
    found
        .into_iter()
        .map(|(module, pair)| {
            let [Some(a), Some(b)] = pair else {
                bail!(
                    "adapter module {module} needs both {} and {}",
                    layout.factors[0],
                    layout.factors[1]
                );
            };
            ensure!(
                a[0] == rank && b[1] == rank,
                "adapter module {module} has factors of shape {a:?} and {b:?}; {CONFIG} sets r = {rank}, and \
                 per-module ranks are not read"
            );
            Ok(module.into())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(extra: Value) -> serde_json::Map<String, Value> {
        let mut config = serde_json::json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8});
        for (name, value) in extra.as_object().expect("object") {
            config[name] = value.clone();
        }
        config.as_object().expect("object").clone()
    }

    #[test]
    fn a_saved_peft_configuration_is_plain_lora() -> Result<()> {
        // The fields PEFT 0.22.0 writes for a `LoraConfig`, at their defaults apart from
        // the base identity, module selection, rank, alpha and dropout.
        let saved: Value = serde_json::from_str(
            r#"{
            "alora_invocation_tokens": null, "alpha_pattern": {}, "arrow_config": null, "astra_config": null,
            "auto_mapping": {"base_model_class": "Qwen3_5ForCausalLM", "parent_library": "transformers"},
            "base_model_name_or_path": "base", "bias": "none", "corda_config": null,
            "ensure_weight_tying": false, "eva_config": null, "exclude_modules": null, "fan_in_fan_out": false,
            "inference_mode": true, "init_lora_weights": true, "kasa_config": null, "layer_replication": null,
            "layers_pattern": null, "layers_to_transform": null, "loftq_config": {}, "lora_alpha": 32,
            "lora_bias": false, "lora_dropout": 0.05, "lora_ga_config": null, "megatron_config": null,
            "megatron_core": "megatron.core", "modules_to_save": null, "monteclora_config": null,
            "peft_type": "LORA", "peft_version": "0.22.0", "qalora_group_size": 16, "r": 16, "rank_pattern": {},
            "revision": null, "target_modules": ["q_proj", "v_proj"], "target_parameters": null,
            "task_type": "CAUSAL_LM", "trainable_token_indices": null, "use_bdlora": null, "use_dora": false,
            "use_qalora": false, "use_rslora": false, "velora_config": null
            }"#,
        )?;
        assert_eq!(interpret(saved.as_object().expect("object"))?, (16, 32.));
        Ok(())
    }

    #[test]
    fn rslora_alpha_reproduces_the_f32_scale() -> Result<()> {
        for (rank, alpha) in [(1, 1.), (3, 7.), (8, 16.), (16, 32.), (64, 16.), (768, 0.3)] {
            let (_, effective) = interpret(&config(
                serde_json::json!({"r": rank, "lora_alpha": alpha, "use_rslora": true}),
            ))?;
            assert_eq!(
                (effective / rank as f64) as f32,
                (alpha / (rank as f64).sqrt()) as f32,
                "rank {rank}"
            );
        }
        Ok(())
    }

    #[test]
    fn options_that_change_the_forward_are_refused_by_name() {
        for (extra, named) in [
            (serde_json::json!({"peft_type": "LOHA"}), "peft_type"),
            (serde_json::json!({"peft_type": null}), "peft_type"),
            (serde_json::json!({"r": 0}), "positive integer r"),
            (serde_json::json!({"lora_alpha": "8"}), "lora_alpha"),
            (serde_json::json!({"bias": "all"}), "bias"),
            (serde_json::json!({"init_lora_weights": "pissa"}), "init_lora_weights"),
            (
                serde_json::json!({"init_lora_weights": "pissa_niter_4"}),
                "init_lora_weights",
            ),
            (serde_json::json!({"init_lora_weights": "olora"}), "init_lora_weights"),
            (serde_json::json!({"init_lora_weights": "loftq"}), "init_lora_weights"),
            (serde_json::json!({"init_lora_weights": "corda"}), "init_lora_weights"),
            (serde_json::json!({"init_lora_weights": "astra"}), "init_lora_weights"),
            (serde_json::json!({"init_lora_weights": "mica"}), "init_lora_weights"),
            (serde_json::json!({"use_rslora": "yes"}), "use_rslora"),
            (serde_json::json!({"use_dora": true}), "use_dora"),
            (serde_json::json!({"lora_bias": true}), "lora_bias"),
            (serde_json::json!({"fan_in_fan_out": true}), "fan_in_fan_out"),
            (serde_json::json!({"use_qalora": true}), "use_qalora"),
            (serde_json::json!({"modules_to_save": ["lm_head"]}), "modules_to_save"),
            (serde_json::json!({"rank_pattern": {"q_proj": 8}}), "rank_pattern"),
            (serde_json::json!({"alpha_pattern": {"q_proj": 4}}), "alpha_pattern"),
            (serde_json::json!({"layer_replication": [[0, 2]]}), "layer_replication"),
            (
                serde_json::json!({"trainable_token_indices": [1, 2]}),
                "trainable_token_indices",
            ),
            (
                serde_json::json!({"target_parameters": ["weight"]}),
                "target_parameters",
            ),
            (
                serde_json::json!({"alora_invocation_tokens": [5]}),
                "alora_invocation_tokens",
            ),
            (serde_json::json!({"arrow_config": {"top_k": 3}}), "arrow_config"),
            // PEFT builds each variant's default configuration from an empty object.
            (serde_json::json!({"kasa_config": {}}), "kasa_config"),
            (serde_json::json!({"velora_config": {}}), "velora_config"),
            (serde_json::json!({"arrow_config": {}}), "arrow_config"),
            (serde_json::json!({"use_bdlora": {}}), "use_bdlora"),
            (serde_json::json!({"monteclora_config": {}}), "monteclora_config"),
            (serde_json::json!({"a_later_option": 2}), "a_later_option"),
            (serde_json::json!({"a_later_option": {}}), "a_later_option"),
        ] {
            let error = interpret(&config(extra.clone())).expect_err("refused").to_string();
            assert!(error.contains(named), "{extra}: {error}");
        }
        // A later option left at an empty default does not change the forward.
        interpret(&config(
            serde_json::json!({"a_later_option": null, "another": false, "third": [], "fourth": ""}),
        ))
        .expect("unset options are accepted");
    }
}
