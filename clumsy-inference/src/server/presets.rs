//! Curated acquisition recipes describe Hub identity, never transport URLs.
use super::*;
#[cfg(feature = "hf-hub")]
use std::fs;
use std::{
    collections::BTreeSet,
    path::Path,
};

#[derive(Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Asset {
    path: String,
    role: String,
    bytes: u64,
}
#[derive(Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Repository {
    repository: String,
    revision: String,
    files: Vec<Asset>,
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Recipe {
    pub id: String,
    name: String,
    description: String,
    license: String,
    loader: String,
    repositories: Vec<Repository>,
    pub defaults: image_profiles::Settings,
}
impl Recipe {
    /// Resolve only cached assets. Loading a profile never starts an implicit
    /// download and does not persist machine-specific snapshot paths as intent.
    pub async fn resolve_settings(&self, mut settings: image_profiles::Settings) -> Result<image_profiles::Settings> {
        self.validate()?;
        let selection = Selection {
            preset: self.clone(),
            profile: self.id.clone(),
            cache_dir: settings.cache_dir.clone(),
            offline: true,
            profiles_root: None,
            default_device: settings.device.parse()?,
        };
        let assets = resolve_assets(&selection, LoadProgress::default())
            .await
            .context("preset files are unavailable; download the preset before loading")?;
        let one = |role: &str| -> Result<PathBuf> {
            let matches: Vec<_> = assets.iter().filter(|asset| asset.role == role).collect();
            ensure!(matches.len() == 1, "preset requires exactly one {role} asset");
            Ok(matches[0].path.clone())
        };
        let processors: Vec<_> = assets.iter().filter(|asset| asset.role == "processor").collect();
        let processor = processors
            .first()
            .context("preset has no processor assets")?
            .path
            .parent()
            .context("processor asset has no parent")?
            .to_owned();
        ensure!(
            processors
                .iter()
                .all(|asset| asset.path.parent() == Some(processor.as_path())),
            "preset processor assets must share a directory"
        );
        for (target, path) in [
            (&mut settings.processor, processor),
            (&mut settings.text_encoder, one("text_encoder_config")?),
            (&mut settings.transformer, one("transformer_config")?),
            (&mut settings.decoder, one("decoder_config")?),
            (
                &mut settings.scheduler,
                one("scheduler")?
                    .parent()
                    .context("scheduler asset has no parent")?
                    .to_owned(),
            ),
        ] {
            if target.as_os_str().is_empty() {
                *target = path;
            }
        }
        if settings.text_encoder_weights.is_none() {
            settings.text_encoder_weights = Some(one("text_encoder_weights")?);
        }
        if settings.vision_encoder_weights.is_none()
            && assets.iter().any(|asset| asset.role == "vision_encoder_weights")
        {
            settings.vision_encoder_weights = Some(one("vision_encoder_weights")?);
        }
        if settings.transformer_weights.is_none() {
            settings.transformer_weights = Some(one("transformer_weights")?);
        }
        if settings.decoder_weights.is_none() {
            settings.decoder_weights = Some(one("decoder_weights")?);
        }
        Ok(settings)
    }
    pub fn same_source(&self, other: &Self) -> bool {
        self.id == other.id && self.loader == other.loader && self.repositories == other.repositories
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(self.loader == "qwen-image-2.1-gguf", "unknown preset loader");
        ensure!(!self.repositories.is_empty(), "preset has no repositories");
        let mut repositories = BTreeSet::new();
        for repo in &self.repositories {
            let parts: Vec<_> = repo.repository.split('/').collect();
            ensure!(
                parts.len() == 2
                    && parts.iter().all(|part| !part.is_empty()
                        && *part != "."
                        && *part != ".."
                        && part.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))),
                "invalid preset repository ID"
            );
            ensure!(repositories.insert(&repo.repository), "duplicate preset repository");
            ensure!(
                repo.revision.len() == 40 && repo.revision.bytes().all(|b| b.is_ascii_hexdigit()),
                "preset revision must be an immutable Hub commit"
            );
            let mut files = BTreeSet::new();
            ensure!(!repo.files.is_empty(), "preset repository has no files");
            for file in &repo.files {
                ensure!(
                    !file.path.is_empty()
                        && !file.path.contains('\\')
                        && file.bytes > 0
                        && file.path.split('/').all(|p| !p.is_empty() && p != "." && p != "..")
                        && Path::new(&file.path)
                            .components()
                            .all(|p| matches!(p, std::path::Component::Normal(_)))
                        && files.insert(&file.path),
                    "invalid or duplicate preset file"
                );
            }
        }
        Ok(())
    }
    pub fn readiness(&self) -> Value {
        if cfg!(all(feature = "image-io", feature = "ggml", feature = "hf-hub")) {
            json!({"runnable":true,"state":"supported",
                "reason":"Direct GGUF encoder and denoiser with a BF16 VAE. Download the required files before configuring; components load one at a time."})
        } else {
            json!({"runnable":false,"state":"build_features_required",
                "reason":"This preset requires an executable built with image-io, ggml and hf-hub."})
        }
    }
    fn snapshot(&self) -> Value {
        json!({"recipe":self,"download_bytes":self.repositories.iter().flat_map(|r| &r.files).map(|f| f.bytes).sum::<u64>(),
            "readiness":self.readiness()})
    }
}
fn built_in() -> Result<Vec<Recipe>> {
    [
        include_str!("presets/qwen-image-2.1-q8-gguf.json"),
        include_str!("presets/qwen-image-2.1-q8-gguf-edit.json"),
        include_str!("presets/qwen-image-2.1-turbo-q4-k-m.json"),
    ]
    .into_iter()
    .map(|definition| {
        let recipe: Recipe = serde_json::from_str(definition)?;
        recipe.validate()?;
        Ok(recipe)
    })
    .collect()
}
pub(super) fn find(id: &str) -> Result<Recipe> {
    built_in()?
        .into_iter()
        .find(|recipe| recipe.id == id)
        .with_context(|| format!("unknown built-in preset {id:?}"))
}
pub(super) fn list() -> Value {
    json!(
        built_in()
            .expect("validated built-in recipes")
            .iter()
            .map(Recipe::snapshot)
            .collect::<Vec<_>>()
    )
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestPreset {
    preset: String,
    profile: Option<String>,
    #[serde(default, deserialize_with = "provided_path")]
    cache_dir: Option<Option<PathBuf>>,
    #[serde(default)]
    offline: bool,
}
fn provided_path<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<Option<PathBuf>>, D::Error> {
    Option::<PathBuf>::deserialize(d).map(Some)
}
#[derive(Clone, Serialize)]
pub(super) struct Selection {
    pub preset: Recipe,
    pub profile: String,
    cache_dir: Option<PathBuf>,
    offline: bool,
    #[serde(skip)]
    profiles_root: Option<PathBuf>,
    #[serde(skip)]
    default_device: DeviceSelector,
}
impl Selection {
    fn resolve(root: Option<PathBuf>, request: RequestPreset, default_device: DeviceSelector) -> Result<Self> {
        let mut preset = find(&request.preset)?;
        let profile = request.profile.unwrap_or_else(|| preset.id.clone());
        // Validate the ID and saved record before starting an owned job.
        let resolved = image_profiles::Profile::resolve(
            root.as_deref(),
            image_profiles::RequestSettings {
                profile: profile.clone(),
                preset: None,
                overrides: Default::default(),
            },
            default_device,
        )?;
        let cache_dir = request.cache_dir.unwrap_or(resolved.requested.settings.cache_dir);
        if let Some(saved) = resolved
            .saved
            .and_then(|saved| saved.recipe)
            .filter(|saved| saved.id == request.preset)
        {
            preset = saved;
        }
        Ok(Self {
            preset,
            profile,
            cache_dir,
            offline: request.offline,
            profiles_root: root,
            default_device,
        })
    }
}

#[derive(Serialize)]
struct ResolvedAsset {
    repository: String,
    revision: String,
    file: String,
    role: String,
    bytes: u64,
    path: PathBuf,
}
#[cfg(feature = "hf-hub")]
async fn resolve_assets(selection: &Selection, progress: LoadProgress) -> Result<Vec<ResolvedAsset>> {
    use clumsy_transformer::pretrained::HubFiles;
    let mut assets = Vec::new();
    for repo in &selection.preset.repositories {
        let hub = HubFiles::new(
            &repo.repository,
            PretrainedOptions {
                revision: repo.revision.clone(),
                cache_dir: selection.cache_dir.clone(),
                local_files_only: selection.offline,
                progress: Some(progress.clone()),
                hub_runtime: HubRuntime::CurrentTokio,
                ..Default::default()
            },
        )
        .await?;
        for file in &repo.files {
            let path = hub
                .file(&file.path)
                .await
                .with_context(|| format!("acquire {}/{}", repo.repository, file.path))?;
            ensure!(
                fs::metadata(&path)?.len() == file.bytes,
                "incomplete asset {}/{}: unexpected file length",
                repo.repository,
                file.path
            );
            if file.path.ends_with(".json") {
                let _: Value = serde_json::from_slice(&fs::read(&path)?)
                    .with_context(|| format!("invalid JSON asset {}", file.path))?;
            }
            assets.push(ResolvedAsset {
                repository: repo.repository.clone(),
                revision: repo.revision.clone(),
                file: file.path.clone(),
                role: file.role.clone(),
                bytes: file.bytes,
                path,
            });
        }
    }
    Ok(assets)
}
#[cfg(not(feature = "hf-hub"))]
async fn resolve_assets(_: &Selection, _: LoadProgress) -> Result<Vec<ResolvedAsset>> {
    anyhow::bail!("preset acquisition requires the hf-hub build feature")
}
async fn acquire(selection: &Selection, progress: LoadProgress) -> Result<Value> {
    let assets = resolve_assets(selection, progress).await?;
    Ok(
        json!({"preset":selection.preset.id,"availability":"downloaded","assets":assets,
        "readiness":selection.preset.readiness()}),
    )
}
pub(super) async fn prepare(selection: Selection, progress: LoadProgress) -> Result<Value> {
    let mut result = acquire(&selection, progress).await?;
    if selection.profiles_root.is_some() {
        let mut profile = image_profiles::Profile::resolve(
            selection.profiles_root.as_deref(),
            image_profiles::RequestSettings {
                profile: selection.profile,
                preset: None,
                overrides: Default::default(),
            },
            selection.default_device,
        )?;
        // A completed acquisition initializes an absent source profile only.
        // It must not overwrite deployment preferences or activate a device.
        profile.requested.settings = selection.preset.defaults.clone();
        profile.requested.settings.device = selection.default_device.to_string();
        profile.requested.settings.cache_dir = selection.cache_dir;
        profile.requested.recipe = Some(selection.preset);
        profile.save(false)?;
        result["profile_directory"] = json!(profile.directory);
    }
    Ok(result)
}
pub(super) async fn handle(
    request: Request<Incoming>,
    controller: &Controller,
    inspect: bool,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let request =
        serde_json::from_slice(&body(request).await?).map_err(|e| ApiError::invalid("body", e.to_string()))?;
    let mut selection = Selection::resolve(
        controller.profiles_root.clone(),
        request,
        controller.discovery.default_device(),
    )
    .map_err(|e| ApiError::invalid("preset", format!("{e:#}")))?;
    if inspect {
        selection.offline = true;
        let progress = LoadProgress::default();
        let result = acquire(&selection, progress.clone()).await;
        return Ok(json_response(
            StatusCode::OK,
            match result {
                Ok(value) => value,
                Err(e) => json!({"preset":selection.preset.id,"availability":"missing","error":format!("{e:#}"),
                "progress":progress.snapshot(),"readiness":selection.preset.readiness()}),
            },
        ));
    }
    let job = controller
        .downloads
        .start_preset(controller.id("download"), selection)?;
    Ok(json_response(StatusCode::ACCEPTED, job))
}

#[cfg(all(test, feature = "hf-hub"))]
mod tests {
    use super::*;
    #[test]
    fn cached_recipe_resolves_independent_sources_without_rewriting_intent() -> Result<()> {
        struct Directory(PathBuf);
        impl Drop for Directory {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let root = Directory(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target").join(
            format!("recipe-sources-{}-{}", std::process::id(),
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()),
        ));
        let cache = root.0.join("cache");
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let snapshot = cache.join(format!("models--test--image/snapshots/{revision}"));
        let mut recipe = find("qwen-image-2.1-q8-gguf")?;
        let files: Vec<_> = [
            ("processor/tokenizer.json", "processor"),
            ("processor/tokenizer_config.json", "processor"),
            ("text/config.json", "text_encoder_config"),
            ("dit/config.json", "transformer_config"),
            ("vae/config.json", "decoder_config"),
            ("scheduler/scheduler_config.json", "scheduler"),
            ("weights/text.gguf", "text_encoder_weights"),
            ("weights/dit.gguf", "transformer_weights"),
            ("weights/vae.safetensors", "decoder_weights"),
        ]
        .into_iter()
        .map(|(path, role)| Asset {
            path: path.into(),
            role: role.into(),
            bytes: 2,
        })
        .collect();
        for file in &files {
            let path = snapshot.join(&file.path);
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, b"{}")?;
        }
        recipe.repositories = vec![Repository {
            repository: "test/image".into(),
            revision: revision.into(),
            files,
        }];
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let intent = image_profiles::Settings {
                cache_dir: Some(cache.clone()),
                max_steps: 5,
                ..Default::default()
            };
            let resolved = recipe.resolve_settings(intent.clone()).await?;
            assert!(intent.text_encoder.as_os_str().is_empty());
            assert!(resolved.vision_encoder_weights.is_none());
            assert_eq!(resolved.text_encoder, snapshot.join("text/config.json"));
            assert_eq!(resolved.transformer, snapshot.join("dit/config.json"));
            assert_eq!(resolved.decoder, snapshot.join("vae/config.json"));
            assert_eq!(
                resolved.text_encoder_weights.as_deref(),
                Some(snapshot.join("weights/text.gguf").as_path())
            );
            assert_eq!(
                resolved.decoder_weights.as_deref(),
                Some(snapshot.join("weights/vae.safetensors").as_path())
            );
            assert_eq!(resolved.max_steps, 5);
            let custom = image_profiles::Settings {
                text_encoder: "/chosen/config.json".into(),
                ..intent.clone()
            };
            assert_eq!(
                recipe.resolve_settings(custom).await?.text_encoder,
                PathBuf::from("/chosen/config.json")
            );

            let visual = snapshot.join("weights/visual.safetensors");
            fs::write(&visual, b"{}")?;
            recipe.repositories[0].files.push(Asset {
                path: "weights/visual.safetensors".into(),
                role: "vision_encoder_weights".into(),
                bytes: 2,
            });
            let resolved = recipe.resolve_settings(intent.clone()).await?;
            assert_eq!(resolved.vision_encoder_weights.as_deref(), Some(visual.as_path()));
            assert!(intent.vision_encoder_weights.is_none());
            let custom = image_profiles::Settings {
                vision_encoder_weights: Some("/chosen/visual.safetensors".into()),
                ..intent.clone()
            };
            assert_eq!(
                recipe.resolve_settings(custom.clone()).await?.vision_encoder_weights,
                custom.vision_encoder_weights
            );

            let profiles_root = root.0.join("profiles");
            let mut profile = image_profiles::Profile::resolve(
                Some(&profiles_root),
                serde_json::from_value(json!({"profile":"visual-source"}))?,
                DeviceSelector::Cpu,
            )?;
            profile.requested.recipe = Some(recipe.clone());
            profile.requested.settings = custom;
            profile.save(true)?;
            let profile_path = profiles_root.join("images/visual-source/image.json");
            let saved = fs::read(&profile_path)?;
            let reset = image_profiles::Profile::resolve(
                Some(&profiles_root),
                serde_json::from_value(
                    json!({"profile":"visual-source", "overrides":{"vision_encoder_weights":null}}),
                )?,
                DeviceSelector::Cpu,
            )?;
            assert!(reset.requested.settings.vision_encoder_weights.is_none());
            let frozen = reset.requested.recipe.as_ref().unwrap();
            assert!(frozen.same_source(&recipe));
            let resolved = frozen.resolve_settings(reset.requested.settings).await?;
            assert_eq!(resolved.vision_encoder_weights.as_deref(), Some(visual.as_path()));
            assert_eq!(resolved.max_steps, 5);

            let selection = Selection::resolve(
                Some(profiles_root),
                serde_json::from_value(
                    json!({"preset":"qwen-image-2.1-q8-gguf", "profile":"visual-source", "offline":true}),
                )?,
                DeviceSelector::Cpu,
            )?;
            assert!(selection.preset.same_source(&recipe));
            assert_eq!(selection.cache_dir.as_ref(), Some(&cache));
            prepare(selection.clone(), LoadProgress::default()).await?;
            assert_eq!(fs::read(&profile_path)?, saved);
            fs::remove_file(&visual)?;
            assert!(recipe.resolve_settings(intent.clone()).await.is_err());
            assert!(prepare(selection, LoadProgress::default()).await.is_err());
            assert_eq!(fs::read(&profile_path)?, saved);
            fs::write(&visual, b"{}")?;
            fs::remove_file(snapshot.join("weights/vae.safetensors"))?;
            assert!(recipe.resolve_settings(intent).await.is_err());
            Ok::<_, anyhow::Error>(())
        })?;
        Ok(())
    }

    #[test]
    fn edit_recipe_adds_visual_source_and_qualified_limits_without_changing_generation() -> Result<()> {
        let generation = find("qwen-image-2.1-q8-gguf")?;
        let editing = find("qwen-image-2.1-q8-gguf-edit")?;
        let sources = |recipe: &Recipe| {
            recipe
                .repositories
                .iter()
                .flat_map(|repository| {
                    repository.files.iter().map(move |asset| {
                        (
                            repository.repository.clone(),
                            repository.revision.clone(),
                            asset.path.clone(),
                            asset.role.clone(),
                            asset.bytes,
                        )
                    })
                })
                .collect::<BTreeSet<_>>()
        };
        let generation_sources = sources(&generation);
        let editing_sources = sources(&editing);
        assert_eq!(generation_sources.len(), 17);
        assert!(generation_sources.is_subset(&editing_sources));
        let additional: Vec<_> = editing_sources.difference(&generation_sources).collect();
        assert_eq!(
            additional,
            vec![&(
                "Qwen/Qwen-Image-2.1".to_owned(),
                "d26bb61231c349cf6b7896fa83353113880e1ba3".to_owned(),
                "text_encoder/model-00001-of-00004.safetensors".to_owned(),
                "vision_encoder_weights".to_owned(),
                4_998_056_552,
            )]
        );
        assert_eq!(generation.defaults.max_tokens, 128);
        assert_eq!(generation.defaults.max_prefix_cache_bytes, 128 * 1024 * 1024);
        assert_eq!(generation.defaults.workspace_bytes, 64 * 1024 * 1024);
        assert_eq!(generation.defaults.max_pixels, 4_300_800);
        assert_eq!(editing.defaults.max_pixels, 4_300_800);
        assert_eq!(editing.defaults.max_steps, 40);
        assert_eq!(editing.defaults.max_tokens, 1024);
        assert_eq!(editing.defaults.max_prefix_cache_bytes, 1536 * 1024 * 1024);
        assert_eq!(editing.defaults.workspace_bytes, 128 * 1024 * 1024);
        assert!(editing.defaults.vision_encoder_weights.is_none());
        let catalog = list();
        for recipe in [&generation, &editing] {
            let listed = catalog
                .as_array()
                .unwrap()
                .iter()
                .find(|entry| entry["recipe"]["id"] == recipe.id)
                .expect("both built-in recipes must be selectable");
            assert_eq!(listed["recipe"], serde_json::to_value(recipe)?);
        }
        Ok(())
    }

    #[test]
    fn cache_selection_inherits_saved_location_and_supports_null_reset() -> Result<()> {
        struct Directory(PathBuf);
        impl Drop for Directory {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let root = Directory(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target").join(
            format!("recipe-selection-{}-{}", std::process::id(),
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()),
        ));
        let cache = root.0.join("cache");
        let mut profile = image_profiles::Profile::resolve(
            Some(&root.0),
            serde_json::from_value(json!({"profile":"saved", "preset":"qwen-image-2.1-q8-gguf",
                "overrides":{"cache_dir":cache}}))?,
            DeviceSelector::Cpu,
        )?;
        profile.save(true)?;
        for (fields, expected) in [
            (json!({}), Some(cache.clone())),
            (json!({"cache_dir":null}), None),
            (
                json!({"cache_dir":"/chosen/cache"}),
                Some(PathBuf::from("/chosen/cache")),
            ),
        ] {
            let mut request = json!({"preset":"qwen-image-2.1-q8-gguf", "profile":"saved"});
            request
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let selection = Selection::resolve(
                Some(root.0.clone()),
                serde_json::from_value(request)?,
                DeviceSelector::Cpu,
            )?;
            assert_eq!(selection.cache_dir, expected);
        }
        let reopened = image_profiles::Profile::resolve(
            Some(&root.0),
            serde_json::from_value(json!({"profile":"saved"}))?,
            DeviceSelector::Cpu,
        )?;
        assert_eq!(reopened.requested.settings.cache_dir, Some(cache));
        Ok(())
    }
    #[test]
    fn complete_pinned_assets_are_required_before_publishing_a_profile() -> Result<()> {
        struct Directory(PathBuf);
        impl Drop for Directory {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let root = Directory(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target").join(
            format!("recipe-cache-{}-{}",
            std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()),
        ));
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let mut recipe = find("qwen-image-2.1-q8-gguf")?;
        assert_eq!(
            recipe
                .repositories
                .iter()
                .flat_map(|r| &r.files)
                .map(|f| f.bytes)
                .sum::<u64>(),
            17_037_368_593
        );
        recipe.repositories = ["one", "two"]
            .map(|name| Repository {
                repository: format!("test/{name}"),
                revision: commit.into(),
                files: vec![Asset {
                    path: "config.json".into(),
                    role: "config".into(),
                    bytes: 2,
                }],
            })
            .into();
        let one = root.0.join(format!("cache/models--test--one/snapshots/{commit}"));
        let two = root.0.join(format!("cache/models--test--two/snapshots/{commit}"));
        fs::create_dir_all(&one)?;
        fs::create_dir_all(&two)?;
        fs::write(one.join("config.json"), b"{}")?;
        let selection = Selection {
            preset: recipe,
            profile: "sample".into(),
            cache_dir: Some(root.0.join("cache")),
            offline: true,
            profiles_root: Some(root.0.join("profiles")),
            default_device: DeviceSelector::Cpu,
        };
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            assert!(
                prepare(selection.clone(), LoadProgress::default()).await.is_err(),
                "a snapshot directory alone is not availability"
            );
            assert!(!root.0.join("profiles/images/sample/image.json").exists());
            fs::write(two.join("config.json"), b"{}")?;
            let progress = LoadProgress::default();
            let result = prepare(selection.clone(), progress.clone()).await?;
            assert_eq!(result["availability"], "downloaded");
            assert_eq!(
                result["readiness"]["runnable"],
                cfg!(all(feature = "image-io", feature = "ggml"))
            );
            let assets = progress.snapshot().assets;
            assert_eq!(assets.len(), 2);
            assert_ne!(assets[0].name, assets[1].name);
            let saved = fs::read(root.0.join("profiles/images/sample/image.json"))?;
            fs::remove_file(two.join("config.json"))?;
            assert!(prepare(selection, LoadProgress::default()).await.is_err());
            assert_eq!(fs::read(root.0.join("profiles/images/sample/image.json"))?, saved);
            Ok::<_, anyhow::Error>(())
        })
    }
}
