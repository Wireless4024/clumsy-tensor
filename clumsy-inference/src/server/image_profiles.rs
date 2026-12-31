//! Image source intent shares the text profile root; Hub blobs remain in the Hub cache.
use super::*;
use clumsy_nn::resource::MemoryPolicy;
use profiles::{
    media as common,
    store::{
        self,
        Action,
        Payload,
    },
};
#[cfg(test)]
use std::fs;
use std::path::Path;

const PIXEL_MIN: usize = 1024;
const PIXEL_MAX: usize = clumsy_transformer::qwen::image2_1::pipeline::MAX_REFERENCE_SIDE.pow(2);
const STEP_MIN: usize = 2;
const STEP_MAX: usize = 1000;
const TOKEN_MAX: usize = 8192;

#[derive(Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct DenoiserAdapter {
    /// Compatible safetensors LoRA or Diffusers adapter directory on the server.
    /// ComfyUI normally stores these files in models/loras.
    #[schemars(title = "Denoiser LoRA file", extend("x-widget" = "source", "x-source-scope" = "local"))]
    pub path: PathBuf,
    /// Multiplier on the adapter's alpha/rank scale. Zero keeps the base output.
    #[serde(default = "unit_strength")]
    pub strength: f64,
}

fn unit_strength() -> f64 {
    1.0
}

#[derive(Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Settings {
    /// Served image model alias, containing 1–128 UTF-8 bytes.
    pub model: String,
    /// Processor/tokenizer directory on the server, including the chat template.
    /// A built-in recipe supplies these assets with its component configurations.
    #[schemars(title = "Processor and tokenizer", extend("x-widget" = "source", "x-source-scope" = "local"))]
    pub processor: PathBuf,
    /// Matching Qwen3-VL config.json or component directory. Select a separate
    /// ComfyUI text_encoders weight file under Text encoder weights.
    #[schemars(title = "Text encoder configuration", extend("x-widget" = "source", "x-source-scope" = "local"))]
    pub text_encoder: PathBuf,
    /// Matching denoiser config.json or component directory. Select a separate
    /// ComfyUI diffusion_models weight file under Denoiser weights.
    #[schemars(title = "Denoiser configuration", extend("x-widget" = "source", "x-source-scope" = "local"))]
    pub transformer: PathBuf,
    /// Matching VAE config.json/component directory, or a prepared BF16 VAE
    /// archive with embedded configuration. Separate weights go under VAE weights.
    #[schemars(title = "VAE configuration", extend("x-widget" = "source", "x-source-scope" = "local"))]
    pub decoder: PathBuf,
    /// Directory containing scheduler_config.json for the selected pipeline.
    #[schemars(title = "Scheduler configuration", extend("x-widget" = "source", "x-source-scope" = "local"))]
    pub scheduler: PathBuf,
    /// Optional Hub cache root for a preset. Omission uses the ordinary hf-hub cache.
    #[schemars(extend("x-null" = super::schema::null_clear()))]
    pub cache_dir: Option<PathBuf>,
    /// Supported GGUF/native encoder weights, independent of the configuration.
    /// ComfyUI uses models/text_encoders (older installs may use models/clip).
    #[schemars(title = "Text encoder weights", extend("x-null" = super::schema::null_clear(), "x-widget" = "source", "x-source-scope" = "local"))]
    pub text_encoder_weights: Option<PathBuf>,
    /// Local PEFT directory for the Qwen3-VL language backbone, not the denoiser.
    #[schemars(extend("x-null" = super::schema::null_clear(), "x-widget" = "source", "x-source-scope" = "local"))]
    pub text_encoder_adapter: Option<PathBuf>,
    /// Optional dense BF16 Qwen3-VL visual weights required for image edits.
    #[schemars(extend("x-null" = super::schema::null_clear(), "x-widget" = "source", "x-source-scope" = "local"))]
    pub vision_encoder_weights: Option<PathBuf>,
    /// Supported GGUF/native denoiser weights, independent of the configuration.
    /// ComfyUI uses models/diffusion_models (older installs may use models/unet).
    #[schemars(title = "Denoiser weights", extend("x-null" = super::schema::null_clear(), "x-widget" = "source", "x-source-scope" = "local"))]
    pub transformer_weights: Option<PathBuf>,
    /// Optional frozen LoRA for the image denoiser, not the text encoder or VAE.
    #[schemars(extend("x-null" = super::schema::null_clear()))]
    pub denoiser_adapter: Option<DenoiserAdapter>,
    /// Dense BF16 VAE weights, independent of the configuration directory.
    /// ComfyUI uses models/vae. The tensor layout must match this pipeline.
    #[schemars(title = "VAE weights", extend("x-null" = super::schema::null_clear(), "x-widget" = "source", "x-source-scope" = "local"))]
    pub decoder_weights: Option<PathBuf>,
    #[schemars(schema_with = "super::schema::device")]
    pub device: String,
    /// Maximum pixels in either the output or the reference after rounding each side to 32.
    #[schemars(range(min = PIXEL_MIN, max = PIXEL_MAX))]
    pub max_pixels: usize,
    #[schemars(range(min = STEP_MIN, max = STEP_MAX))]
    pub max_steps: usize,
    #[schemars(range(min = 1, max = TOKEN_MAX))]
    pub max_tokens: usize,
    #[schemars(range(min = 1), extend("x-unit" = "bytes"))]
    pub max_prefix_cache_bytes: usize,
    #[schemars(range(max = isize::MAX as u64), extend("x-unit" = "bytes"))]
    pub workspace_bytes: u64,
    #[schemars(range(min = 4), extend("x-unit" = "bytes"))]
    pub max_attention_score_bytes: usize,
    #[schemars(extend("x-widget" = "json"))]
    pub phase_memory: MemoryPolicy,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            model: "qwen-image-2.1".into(),
            processor: PathBuf::new(),
            text_encoder: PathBuf::new(),
            transformer: PathBuf::new(),
            decoder: PathBuf::new(),
            scheduler: PathBuf::new(),
            cache_dir: None,
            text_encoder_weights: None,
            text_encoder_adapter: None,
            vision_encoder_weights: None,
            transformer_weights: None,
            denoiser_adapter: None,
            decoder_weights: None,
            device: "cpu".into(),
            max_pixels: 1024 * 1024,
            max_steps: 100,
            max_tokens: 8192,
            max_prefix_cache_bytes: 256 * 1024 * 1024,
            workspace_bytes: 0,
            max_attention_score_bytes: 64 * 1024 * 1024,
            phase_memory: MemoryPolicy::default(),
        }
    }
}
impl Settings {
    pub(super) async fn resolve_sources(&mut self, controller: &Controller) -> Result<(), ApiError> {
        for path in [
            &mut self.processor,
            &mut self.text_encoder,
            &mut self.transformer,
            &mut self.decoder,
            &mut self.scheduler,
        ] {
            library::resolve_path(controller, path).await?;
        }
        for path in [
            &mut self.text_encoder_weights,
            &mut self.text_encoder_adapter,
            &mut self.vision_encoder_weights,
            &mut self.transformer_weights,
            &mut self.decoder_weights,
        ]
        .into_iter()
        .flatten()
        {
            library::resolve_path(controller, path).await?;
        }
        if let Some(adapter) = &mut self.denoiser_adapter {
            library::resolve_path(controller, &mut adapter.path).await?;
        }
        Ok(())
    }

    fn for_device(device: DeviceSelector) -> Self {
        Self {
            device: device.to_string(),
            ..Self::default()
        }
    }
    pub(super) fn validate(&self) -> Result<DeviceSelector, ApiError> {
        let selector = self.validate_limits()?;
        if self.components().iter().any(|path| path.as_os_str().is_empty()) {
            return Err(ApiError::invalid(
                "configuration",
                "all five component paths are required",
            ));
        }
        Ok(selector)
    }
    fn components(&self) -> [&Path; 5] {
        [
            &self.processor,
            &self.text_encoder,
            &self.transformer,
            &self.decoder,
            &self.scheduler,
        ]
    }
    #[cfg(feature = "image-io")]
    pub(super) fn references_storage(&self, storage: &Path) -> Result<bool> {
        self.paths().references(storage)
    }
    fn validate_limits(&self) -> Result<DeviceSelector, ApiError> {
        common::alias(&self.model, "model")?;
        common::limits(
            self.workspace_bytes,
            &self.phase_memory,
            (PIXEL_MIN..=PIXEL_MAX).contains(&self.max_pixels)
                && (STEP_MIN..=STEP_MAX).contains(&self.max_steps)
                && (1..=TOKEN_MAX).contains(&self.max_tokens)
                && self.max_prefix_cache_bytes > 0
                && self.max_attention_score_bytes >= 4,
            || {
                "invalid image resource limits: pixels 1024–16777216, steps 2–1000, tokens 1–8192, positive prefix/score budgets".into()
            },
        )?;
        super::parse_device(&self.device)
    }
}

#[derive(Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct RequestSettings {
    #[schemars(extend("pattern" = "^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$", "x-hidden" = true))]
    pub profile: Box<str>,
    /// Select a built-in recipe; omit to preserve the saved source, null for local paths.
    #[serde(default, deserialize_with = "configuration::provided")]
    #[schemars(with = "Option<String>", extend("x-hidden" = true))]
    pub preset: Option<Option<Box<str>>>,
    /// Omitted members inherit saved settings. Supplied objects replace that member.
    #[serde(default)]
    #[schemars(with = "Settings", title = "Image settings", extend("x-group" = true))]
    pub overrides: serde_json::Map<String, Value>,
}

pub(super) type Profile = store::Profile<Settings>;
impl Payload for Settings {
    const KIND: store::Kind = store::Kind::Image;
    const FORMAT: &str = "clumsy.inference.image.v1";
    const FILE: &str = "image.json";
    type Recipe = Option<presets::Recipe>;

    fn paths(&self) -> common::Paths<'_> {
        let mut paths = common::Paths::default();
        for path in self.components() {
            paths.add(path);
        }
        for path in [
            &self.text_encoder_weights,
            &self.vision_encoder_weights,
            &self.transformer_weights,
            &self.decoder_weights,
            &self.cache_dir,
        ]
        .into_iter()
        .flatten()
        {
            paths.add(path.as_path());
        }
        paths.adapter(self.text_encoder_adapter.as_deref());
        if let Some(adapter) = &self.denoiser_adapter {
            paths.add(adapter.path.as_path());
            if adapter.path.is_dir() {
                use clumsy_transformer::qwen::image2_1::dit::LoraAdapter;
                paths.add(adapter.path.join(LoraAdapter::DIRECTORY_WEIGHTS));
            }
        }
        paths
    }
    fn check_saved(&self, recipe: &Self::Recipe) -> Result<()> {
        if let Some(recipe) = recipe {
            recipe.validate()?;
        }
        self.validate_limits().map_err(|e| anyhow::anyhow!(e.message))?;
        Ok(())
    }
    fn check_save(&self, recipe: &Self::Recipe) -> Result<()> {
        if recipe.is_none() {
            self.validate().map_err(|e| anyhow::anyhow!(e.message))?;
        }
        Ok(())
    }
    fn extend_snapshot(snapshot: &mut Value, recipe: &Self::Recipe) {
        snapshot["readiness"] = json!(recipe.as_ref().map(presets::Recipe::readiness));
    }
}
impl Profile {
    pub fn resolve(root: Option<&Path>, request: RequestSettings, default_device: DeviceSelector) -> Result<Self> {
        let mut profile = Self::open(root, request.profile, || Settings::for_device(default_device))?;
        let requested = &mut profile.requested;
        if let Some(preset) = request.preset {
            let recipe = preset.map(|id| presets::find(&id)).transpose()?;
            let changed = match (&requested.recipe, &recipe) {
                (Some(previous), Some(next)) => !previous.same_source(next),
                (None, None) => false,
                _ => true,
            };
            requested.recipe = recipe;
            // A new source starts from its own limits; the caller can then apply
            // explicit edits. Merely reopening a saved profile preserves its recipe.
            if changed {
                let device = std::mem::take(&mut requested.settings.device);
                requested.settings = match &requested.recipe {
                    Some(recipe) => recipe.initial_settings(device, recipe.defaults.cache_dir.clone()),
                    None => Settings {
                        device,
                        ..Default::default()
                    },
                };
            }
        }
        profile.merge(request.overrides)?;
        profile
            .requested
            .settings
            .validate_limits()
            .map_err(|e| anyhow::anyhow!(e.message))?;
        Ok(profile)
    }
}

pub(super) async fn handle(
    request: Request<Incoming>,
    controller: &Controller,
    action: Action,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let request =
        serde_json::from_slice(&body(request).await?).map_err(|e| ApiError::invalid("body", e.to_string()))?;
    let mut profile = Profile::resolve(
        controller.profiles_root.as_deref(),
        request,
        controller.discovery.default_device(),
    )
    .map_err(|e| ApiError::invalid("profile", format!("{e:#}")))?;
    profile.requested.settings.resolve_sources(controller).await?;
    match action {
        Action::Save => profile
            .save(true)
            .map_err(|e| ApiError::invalid("profile", format!("{e:#}")))?,
        Action::Load => {
            let settings = if let Some(recipe) = &profile.requested.recipe {
                recipe
                    .resolve_settings(profile.requested.settings.clone())
                    .await
                    .map_err(|e| ApiError::invalid("preset", format!("{e:#}")))?
            } else {
                profile.requested.settings.clone()
            };
            image_generation::configure_settings(settings, controller, Some(&mut profile)).await?;
        }
        Action::Resolve => (),
    }
    Ok(json_response(StatusCode::OK, profile.snapshot()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::fixture::Directory;
    fn request(value: Value) -> RequestSettings {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn discovered_device_is_only_the_unsaved_default() -> Result<()> {
        let directory = Directory::new()?;
        let mut profile = Profile::resolve(
            Some(&directory.0),
            request(json!({"profile":"device-default","overrides":{
                "processor":"/example/processor","text_encoder":"/example/text","transformer":"/example/dit",
                "decoder":"/example/vae","scheduler":"/example/scheduler"
            }})),
            DeviceSelector::Hip(2),
        )?;
        assert_eq!(profile.requested.settings.device, "hip(2)");
        profile.save(true)?;
        let saved = Profile::resolve(
            Some(&directory.0),
            request(json!({"profile":"device-default"})),
            DeviceSelector::Cuda(0),
        )?;
        assert_eq!(saved.requested.settings.device, "hip(2)");
        let changed_source = Profile::resolve(
            Some(&directory.0),
            request(json!({"profile":"device-default","preset":"qwen-image-2.1-q8-gguf"})),
            DeviceSelector::Cuda(0),
        )?;
        assert_eq!(changed_source.requested.settings.device, "hip(2)");
        let explicit = Profile::resolve(
            Some(&directory.0),
            request(json!({"profile":"device-default","overrides":{"device":"cpu"}})),
            DeviceSelector::Cuda(0),
        )?;
        assert_eq!(explicit.requested.settings.device, "cpu");
        Ok(())
    }

    #[cfg(all(unix, feature = "image-io"))]
    #[test]
    fn adapter_lookup_protects_both_link_and_weight_storage() -> Result<()> {
        let root = Directory::new()?;
        let adapter = root.0.join("style");
        let storage = root.0.join("owned");
        fs::create_dir_all(&adapter)?;
        fs::create_dir(&storage)?;
        let blob = storage.join("pytorch_lora_weights.safetensors");
        fs::write(&blob, b"weights")?;
        let links = root.0.join("links");
        fs::create_dir(&links)?;
        let file = links.join("style.safetensors");
        std::os::unix::fs::symlink(&blob, &file)?;
        std::os::unix::fs::symlink(&file, adapter.join("pytorch_lora_weights.safetensors"))?;
        let directory = root.0.join("directory");
        std::os::unix::fs::symlink(&storage, links.join("alias"))?;
        std::os::unix::fs::symlink(links.join("alias/"), &directory)?;
        let settings = |path| Settings {
            denoiser_adapter: Some(DenoiserAdapter { path, strength: 1.0 }),
            ..Default::default()
        };
        for configured in [settings(file), settings(adapter), settings(directory)] {
            assert!(configured.references_storage(&links)?);
            assert!(configured.references_storage(&storage)?);
            assert!(!configured.references_storage(&root.0.join("unrelated"))?);
        }
        Ok(())
    }

    #[test]
    fn image_pixel_limit_allows_native_sizes_and_reference_rounding() -> Result<()> {
        let mut settings = Settings {
            max_pixels: 4_300_800,
            ..Settings::default()
        };
        settings.validate_limits()?;
        settings.max_pixels = 2080 * 2080;
        settings.validate_limits()?;
        settings.max_pixels = 16_777_216;
        settings.validate_limits()?;
        settings.max_pixels += 1;
        assert!(settings.validate_limits().is_err());
        let schema = serde_json::to_value(schemars::schema_for!(Settings))?;
        assert_eq!(schema["properties"]["max_pixels"]["maximum"], 16_777_216);
        Ok(())
    }

    #[test]
    fn image_defaults_share_root_survive_reopen_and_preserve_explicit_resets() -> Result<()> {
        let directory = Directory::new()?;
        let mut profile = Profile::resolve(
            Some(&directory.0),
            request(json!({"profile":"local-image", "overrides":{
                "processor":"/example/processor", "text_encoder":"/example/text", "transformer":"/example/dit",
                "decoder":"/example/vae", "scheduler":"/example/scheduler", "max_steps":40,
                "text_encoder_weights":"/example/q8.safetensors", "vision_encoder_weights":"/example/visual-bf16.safetensors",
                "phase_memory":{"pinned_bytes":2097153}
            }})),
            DeviceSelector::Cpu,
        )?;
        profile.save(true)?;
        let path = directory.0.join("images/local-image/image.json");
        let original = fs::read(&path)?;
        let reopened = Profile::resolve(
            Some(&directory.0),
            request(json!({"profile":"local-image"})),
            DeviceSelector::Cpu,
        )?;
        assert_eq!(reopened.requested.settings.max_steps, 40);
        assert_eq!(reopened.requested.settings.phase_memory.pinned_bytes, Some(2097153));
        assert_eq!(
            reopened.requested.settings.vision_encoder_weights,
            Some(PathBuf::from("/example/visual-bf16.safetensors"))
        );
        let reset = Profile::resolve(
            Some(&directory.0),
            request(json!({"profile":"local-image", "overrides":{
                "text_encoder_weights":null, "vision_encoder_weights":null
            }})),
            DeviceSelector::Cpu,
        )?;
        assert!(reset.requested.settings.text_encoder_weights.is_none());
        assert!(reset.requested.settings.vision_encoder_weights.is_none());
        let saved = reset.saved.unwrap();
        assert_eq!(
            saved.settings.text_encoder_weights,
            Some(PathBuf::from("/example/q8.safetensors"))
        );
        assert_eq!(
            saved.settings.vision_encoder_weights,
            Some(PathBuf::from("/example/visual-bf16.safetensors"))
        );
        for overrides in [
            json!({"max_steps":1}),
            json!({"unknown":true}),
            json!({"device":null}),
            json!({"phase_memory":[]}),
        ] {
            assert!(
                Profile::resolve(
                    Some(&directory.0),
                    request(json!({"profile":"local-image","overrides":overrides})),
                    DeviceSelector::Cpu
                )
                .is_err()
            );
        }
        assert_eq!(fs::read(path)?, original);
        assert_eq!(Profile::discover(Some(&directory.0))?.len(), 1);
        Ok(())
    }
    #[test]
    fn preset_profiles_retain_logical_sources_and_no_profile_is_disposable() -> Result<()> {
        let directory = Directory::new()?;
        let body = json!({"profile":"qwen-preset","preset":"qwen-image-2.1-q8-gguf","overrides":{"device":"cuda(0)"}});
        let mut profile = Profile::resolve(Some(&directory.0), request(body.clone()), DeviceSelector::Cpu)?;
        profile.save(true)?;
        let reopened = Profile::resolve(
            Some(&directory.0),
            request(json!({"profile":"qwen-preset"})),
            DeviceSelector::Cpu,
        )?;
        assert!(reopened.requested.recipe.is_some());
        assert!(reopened.requested.settings.text_encoder.as_os_str().is_empty());
        assert_eq!(reopened.requested.settings.device, "cuda(0)");
        assert_eq!(
            reopened.snapshot()["readiness"]["runnable"],
            cfg!(all(feature = "image-io", feature = "ggml", feature = "hf-hub"))
        );
        let mut disposable = Profile::resolve(None, request(body), DeviceSelector::Cpu)?;
        assert!(disposable.saved.is_none());
        assert!(disposable.save(true).is_err());
        for id in ["../escape", "/absolute", "", ".", "a/b"] {
            assert!(Profile::resolve(Some(&directory.0), request(json!({"profile":id})), DeviceSelector::Cpu).is_err());
        }
        Ok(())
    }

    #[test]
    fn selecting_edit_recipe_resets_source_defaults_only_when_explicitly_changed() -> Result<()> {
        let directory = Directory::new()?;
        let mut generation = Profile::resolve(
            Some(&directory.0),
            request(
                json!({"profile":"qwen-image", "preset":"qwen-image-2.1-q8-gguf", "overrides":{
                    "device":"cuda(0)", "max_tokens":77, "max_pixels":262144,
                    "vision_encoder_weights":"/chosen/old-visual.safetensors"
                }}),
            ),
            DeviceSelector::Cpu,
        )?;
        generation.save(true)?;
        let profile_path = directory.0.join("images/qwen-image/image.json");
        let original = fs::read(&profile_path)?;
        for fields in [json!({}), json!({"preset":"qwen-image-2.1-q8-gguf"})] {
            let mut body = json!({"profile":"qwen-image"});
            body.as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let reopened = Profile::resolve(Some(&directory.0), request(body), DeviceSelector::Cpu)?;
            assert_eq!(
                reopened.requested.recipe.as_ref().unwrap().id.as_ref(),
                "qwen-image-2.1-q8-gguf"
            );
            assert_eq!(reopened.requested.settings.max_tokens, 77);
            assert_eq!(reopened.requested.settings.max_pixels, 512 * 512);
            assert_eq!(
                reopened.requested.settings.vision_encoder_weights,
                Some(PathBuf::from("/chosen/old-visual.safetensors"))
            );
        }

        let raised = Profile::resolve(
            Some(&directory.0),
            request(json!({"profile":"qwen-image", "overrides":{"max_pixels":4300800}})),
            DeviceSelector::Cpu,
        )?;
        assert_eq!(raised.requested.settings.max_pixels, 4_300_800);

        let mut editing = Profile::resolve(
            Some(&directory.0),
            request(
                json!({"profile":"qwen-image", "preset":"qwen-image-2.1-q8-gguf-edit", "overrides":{
                    "device":"cuda(0)", "max_steps":7, "vision_encoder_weights":"/chosen/edit-visual.safetensors"
                }}),
            ),
            DeviceSelector::Cpu,
        )?;
        assert_eq!(
            editing.requested.recipe.as_ref().unwrap().id.as_ref(),
            "qwen-image-2.1-q8-gguf-edit"
        );
        assert_eq!(editing.requested.settings.max_tokens, 1024);
        assert_eq!(editing.requested.settings.max_pixels, 4_300_800);
        assert_eq!(editing.requested.settings.max_prefix_cache_bytes, 1536 * 1024 * 1024);
        assert_eq!(editing.requested.settings.workspace_bytes, 128 * 1024 * 1024);
        assert_eq!(editing.requested.settings.max_steps, 7);
        assert_eq!(editing.requested.settings.device, "cuda(0)");
        assert_eq!(
            editing.requested.settings.vision_encoder_weights,
            Some(PathBuf::from("/chosen/edit-visual.safetensors"))
        );
        assert_eq!(
            fs::read(&profile_path)?,
            original,
            "resolving a new source does not save it"
        );
        editing.save(true)?;
        let reopened = Profile::resolve(
            Some(&directory.0),
            request(json!({"profile":"qwen-image"})),
            DeviceSelector::Cpu,
        )?;
        assert_eq!(
            reopened.requested.recipe.as_ref().unwrap().id.as_ref(),
            "qwen-image-2.1-q8-gguf-edit"
        );
        assert_eq!(reopened.requested.settings.max_tokens, 1024);
        assert_eq!(reopened.requested.settings.max_steps, 7);
        assert!(reopened.requested.settings.text_encoder.as_os_str().is_empty());

        let reset = Profile::resolve(
            Some(&directory.0),
            request(json!({"profile":"qwen-image", "overrides":{"vision_encoder_weights":null}})),
            DeviceSelector::Cpu,
        )?;
        assert_eq!(
            reset.requested.recipe.as_ref().unwrap().id.as_ref(),
            "qwen-image-2.1-q8-gguf-edit"
        );
        assert!(reset.requested.settings.vision_encoder_weights.is_none());
        assert_eq!(
            reset.saved.unwrap().settings.vision_encoder_weights,
            Some(PathBuf::from("/chosen/edit-visual.safetensors"))
        );
        let local = Profile::resolve(
            Some(&directory.0),
            request(json!({"profile":"qwen-image", "preset":null})),
            DeviceSelector::Cpu,
        )?;
        assert!(local.requested.recipe.is_none());
        assert!(local.requested.settings.vision_encoder_weights.is_none());
        assert_eq!(
            local.saved.unwrap().recipe.unwrap().id.as_ref(),
            "qwen-image-2.1-q8-gguf-edit"
        );
        Ok(())
    }
}
