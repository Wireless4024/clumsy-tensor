//! Editable speech profiles and immutable, model-bound named voices.
//! Checkpoint files remain in their source/cache; voices live beside speech.json.
use super::*;
use crate::synthesize::MAX_WAV_BYTES;
use clumsy_nn::resource::MemoryPolicy;
use clumsy_transformer::qwen::qwen3_tts::{
    ModelIdentity,
    PreparedSpeaker,
    SAMPLE_RATE,
    Synthesizer,
    generator::GenerationOptions,
};
use profiles::{
    media as common,
    store::{
        self,
        Payload,
        bounded_file_size,
        entries,
        read_bounded,
    },
};
use std::{
    fs,
    io::Write,
    path::Path,
};

pub(super) const VOICE_FORMAT: &str = "clumsy.inference.voice.v1";
pub(super) const PREPARATION_VERSION: u32 = 1;
pub(super) const MAX_TEXT_BYTES: usize = 16 * 1024;
pub(super) const MAX_DESCRIPTION_BYTES: usize = 4096;
const MAX_METADATA_BYTES: usize = 64 * 1024;
const MAX_PROFILES: usize = 128;
pub(super) const MAX_VOICES: usize = 64;

#[derive(Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Settings {
    /// Explicit Base or CustomVoice Hub repository or local checkpoint path.
    #[schemars(extend("x-widget" = "source", "x-source-scope" = "all"))]
    pub source: String,
    /// Local Base-to-CustomVoice PEFT package, including its sparse preset rows.
    #[schemars(extend("x-null" = super::schema::null_clear(), "x-widget" = "source", "x-source-scope" = "local"))]
    pub adapter: Option<PathBuf>,
    /// Exact model alias accepted by /v1/audio/speech.
    pub model: String,
    /// Optional explicit VoiceDesign source for creating voice previews.
    #[schemars(extend("x-null" = super::schema::null_clear(), "x-widget" = "source", "x-source-scope" = "all"))]
    pub designer_source: Option<String>,
    pub revision: String,
    pub designer_revision: String,
    #[schemars(schema_with = "super::schema::device")]
    pub device: String,
    /// Normal Hub cache; editable profiles and voice assets must remain outside it.
    #[schemars(extend("x-null" = super::schema::null_clear()))]
    pub cache_dir: Option<PathBuf>,
    pub offline: bool,
    #[schemars(range(min = 1, max = Synthesizer::MAX_FRAMES))]
    pub max_frames: usize,
    #[schemars(range(min = 1, max = MAX_TEXT_BYTES), extend("x-unit" = "bytes"))]
    pub max_text_bytes: usize,
    #[schemars(range(min = 1), extend("x-unit" = "bytes"))]
    pub weight_budget: u64,
    #[schemars(range(max = isize::MAX as u64), extend("x-unit" = "bytes"))]
    pub workspace_bytes: u64,
    #[schemars(extend("x-widget" = "json"))]
    pub phase_memory: MemoryPolicy,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            source: String::new(),
            adapter: None,
            model: "qwen3-tts".into(),
            designer_source: None,
            revision: common::DEFAULT_REVISION.into(),
            designer_revision: common::DEFAULT_REVISION.into(),
            device: "cpu".into(),
            cache_dir: None,
            offline: false,
            max_frames: GenerationOptions::default().max_frames,
            max_text_bytes: MAX_TEXT_BYTES,
            weight_budget: u64::MAX,
            workspace_bytes: 0,
            phase_memory: MemoryPolicy::default(),
        }
    }
}
impl Settings {
    pub(super) async fn resolve_sources(&mut self, controller: &Controller) -> Result<(), ApiError> {
        self.source = library::resolve_reference(controller, &self.source).await?;
        if let Some(source) = &mut self.designer_source {
            *source = library::resolve_reference(controller, source).await?;
        }
        if let Some(path) = &mut self.adapter {
            library::resolve_path(controller, path).await?;
        }
        Ok(())
    }

    pub(super) fn validate(&self) -> Result<()> {
        self.validate_draft()?;
        bounded_text("source", &self.source, pretrained::MAX_SOURCE_BYTES)?;
        Ok(())
    }
    fn validate_draft(&self) -> Result<()> {
        ensure!(
            self.source.len() <= pretrained::MAX_SOURCE_BYTES,
            "source exceeds 4096 bytes"
        );
        bounded_text("model alias", &self.model, common::MAX_ALIAS_BYTES)?;
        bounded_text("revision", &self.revision, pretrained::MAX_REVISION_BYTES)?;
        bounded_text(
            "designer revision",
            &self.designer_revision,
            pretrained::MAX_REVISION_BYTES,
        )?;
        bounded_text("device", &self.device, 64)?;
        if let Some(source) = &self.designer_source {
            bounded_text("designer source", source, pretrained::MAX_SOURCE_BYTES)?;
        }
        common::limits(
            self.workspace_bytes,
            &self.phase_memory,
            (1..=Synthesizer::MAX_FRAMES).contains(&self.max_frames)
                && (1..=MAX_TEXT_BYTES).contains(&self.max_text_bytes)
                && self.weight_budget > 0,
            || {
                format!(
                    "speech requires 1–{} frames, 1–{MAX_TEXT_BYTES} text bytes and a positive weight budget",
                    Synthesizer::MAX_FRAMES
                )
            },
        )
        .map_err(|e| anyhow::anyhow!(e.message))
    }
}

#[derive(Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct RequestSettings {
    #[schemars(extend("pattern" = "^[a-z0-9]+(-[a-z0-9]+)*$", "maxLength" = 64, "x-hidden" = true))]
    pub profile: Box<str>,
    /// Omitted members inherit saved settings. Supplied objects replace that member.
    #[serde(default)]
    #[schemars(with = "Settings", title = "Speech settings", extend("x-group" = true))]
    pub overrides: serde_json::Map<String, Value>,
}
pub(super) type Profile = store::Profile<Settings>;
impl Payload for Settings {
    const KIND: store::Kind = store::Kind::Speech;
    const FORMAT: &str = "clumsy.inference.speech.v1";
    const FILE: &str = "speech.json";
    const LIMITS: Option<store::Limits> = Some(store::Limits {
        bytes: MAX_METADATA_BYTES,
        profiles: MAX_PROFILES,
    });
    type Recipe = ();
    fn validate_id(id: &str) -> Result<()> {
        validate_id(id)
    }
    fn paths(&self) -> common::Paths<'_> {
        let mut paths = common::Paths::default();
        for source in std::iter::once(self.source.as_str()).chain(self.designer_source.as_deref()) {
            paths.source(source, self.cache_dir.as_deref());
        }
        paths.adapter(self.adapter.as_deref());
        if let Some(adapter) = &self.adapter {
            // Qwen3-TTS preset packages also supply the sparse speaker rows.
            paths.add(adapter.join("extra_tensors.safetensors"));
        }
        paths
    }
    fn check_saved(&self, _: &()) -> Result<()> {
        self.validate()
    }
    fn check_save(&self, _: &()) -> Result<()> {
        self.validate()
    }
}

fn bounded_text(name: &str, value: &str, maximum: usize) -> Result<()> {
    ensure!(
        common::nonblank(value, maximum) && !value.contains('\0'),
        "{name} must contain 1–{maximum} bytes"
    );
    Ok(())
}
pub(super) fn validate_id(id: &str) -> Result<()> {
    ensure!(
        (1..=64).contains(&id.len())
            && id
                .split('-')
                .all(|word| !word.is_empty() && word.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())),
        "IDs must contain 1–64 lowercase ASCII letters/digits separated by single hyphens"
    );
    Ok(())
}
impl Profile {
    pub(super) fn resolve(
        root: Option<&Path>,
        profile: &str,
        overrides: serde_json::Map<String, Value>,
        default_device: DeviceSelector,
    ) -> Result<Self> {
        let mut profile = Self::open(root, profile.into(), || Settings {
            device: default_device.to_string(),
            ..Settings::default()
        })?;
        profile.merge(overrides)?;
        profile.requested.settings.validate_draft()?;
        if let Some(directory) = &profile.directory {
            profile.guard_directory(directory)?;
        }
        Ok(profile)
    }
    fn voice_directory(&self, id: &str) -> Result<PathBuf> {
        validate_id(id)?;
        Ok(self.path()?.join("voices").join(id))
    }
    pub(super) fn voices(&self, expected_base: Option<&ModelIdentity>) -> Result<Vec<Value>> {
        let Some(directory) = &self.directory else {
            return Ok(Vec::new());
        };
        self.guard_directory(directory)?;
        let voices = directory.join("voices");
        if !profiles::real_directory(&voices, true)? {
            return Ok(Vec::new());
        }
        let mut found = Vec::new();
        for entry in entries(&voices, MAX_VOICES + 4)? {
            let id = entry.file_name().to_string_lossy().into_owned();
            if validate_id(&id).is_err() {
                continue;
            }
            let value = match inspect_voice(&entry.path()) {
                Ok(metadata) => {
                    let compatible = expected_base.is_some_and(|base| metadata.base == *base);
                    let mut value = serde_json::to_value(metadata)?;
                    value["compatible"] = compatible.into();
                    if !compatible {
                        value["reason"] = if expected_base.is_some() {
                            "Saved voice belongs to a different Base source or revision"
                        } else {
                            "Configure its Base model to use this voice"
                        }
                        .into();
                    }
                    value
                }
                Err(error) => json!({"id":id,"compatible":false,"error":format!("{error:#}")}),
            };
            found.push(value);
        }
        found.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
        Ok(found)
    }
    pub(super) fn load_voice(&self, id: &str, expected_base: &ModelIdentity, width: usize) -> Result<PreparedSpeaker> {
        let directory = self.voice_directory(id)?;
        self.guard_directory(&directory)?;
        profiles::real_directory(directory.parent().context("voices directory")?, false)?;
        let metadata = read_voice_metadata(&directory)?;
        // The sidecar carries the binding. Reject a mismatch before opening either payload.
        metadata.base.check_base(expected_base)?;
        let reference_wav = read_bounded(&directory.join("reference.wav"), MAX_WAV_BYTES)?;
        let prompt = read_bounded(&directory.join("prompt.safetensors"), PreparedSpeaker::MAX_FILE_BYTES)?;
        metadata.validate_assets(&reference_wav, &prompt)?;
        PreparedSpeaker::from_safetensors(&prompt, metadata.base, width)
    }
    pub(super) fn save_voice(
        &self,
        metadata: VoiceMetadata,
        reference_wav: &[u8],
        prompt: &[u8],
    ) -> Result<VoiceMetadata> {
        metadata.validate()?;
        metadata.validate_assets(reference_wav, prompt)?;
        // Settings may have been edited since resolve; guard every write against
        // both source directories and the explicitly selected cache.
        let profile = self.prepare_directory()?;
        let voices = profile.join("voices");
        self.guard_directory(&voices)?;
        if !profiles::real_directory(&voices, true)? {
            fs::create_dir(&voices)?;
        }
        let count = entries(&voices, MAX_VOICES + 4)?
            .iter()
            .filter(|entry| validate_id(&entry.file_name().to_string_lossy()).is_ok())
            .count();
        ensure!(count < MAX_VOICES, "saved voice limit ({MAX_VOICES}) reached");
        let destination = voices.join(metadata.id.as_ref());
        ensure!(
            fs::symlink_metadata(&destination).is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound),
            "voice ID already exists; choose a new ID"
        );
        // The fixed staging name serializes writers for this ID across server
        // processes; a crash leaves an explicit incomplete entry, never a voice.
        let staging = voices.join(format!(".{}.pending", metadata.id));
        fs::create_dir(&staging).with_context(|| {
            format!(
                "create staging directory {}; remove an abandoned staging directory before retrying",
                staging.display()
            )
        })?;
        let publish = (|| {
            write_new(&staging.join("reference.wav"), reference_wav)?;
            write_new(&staging.join("prompt.safetensors"), prompt)?;
            let json = serde_json::to_vec_pretty(&metadata)?;
            ensure!(
                json.len() <= MAX_METADATA_BYTES,
                "voice metadata exceeds its byte limit"
            );
            write_new(&staging.join("voice.json"), &json)?;
            ensure!(
                fs::symlink_metadata(&destination).is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound),
                "voice ID already exists; choose a new ID"
            );
            fs::rename(&staging, &destination).context("publish saved voice")?;
            Ok::<_, anyhow::Error>(())
        })();
        if publish.is_err() {
            let _ = fs::remove_dir_all(&staging);
        }
        publish?;
        Ok(metadata)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum VoiceMode {
    XVectorOnly,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct VoiceMetadata {
    pub format: Box<str>,
    pub id: Box<str>,
    pub name: Box<str>,
    pub description: Box<str>,
    pub input: Box<str>,
    pub language: Box<str>,
    pub seed: u64,
    pub base: ModelIdentity,
    pub designer: ModelIdentity,
    pub mode: VoiceMode,
    pub preparation_version: u32,
    pub embedding_size: usize,
    pub embedding_dtype: Box<str>,
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: usize,
}
impl VoiceMetadata {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(self.format.as_ref() == VOICE_FORMAT, "unsupported saved voice format");
        validate_id(&self.id)?;
        bounded_text("voice name", &self.name, 128)?;
        bounded_text("voice description", &self.description, MAX_DESCRIPTION_BYTES)?;
        bounded_text("preview input", &self.input, MAX_TEXT_BYTES)?;
        bounded_text("preview language", &self.language, 64)?;
        for identity in [&self.base, &self.designer] {
            bounded_text("model source identity", &identity.source, pretrained::MAX_SOURCE_BYTES)?;
            bounded_text("model revision identity", &identity.revision, 4096)?;
        }
        ensure!(
            self.preparation_version == PREPARATION_VERSION,
            "unsupported voice preparation version"
        );
        ensure!(
            (1..=PreparedSpeaker::MAX_DIMENSION).contains(&self.embedding_size)
                && self.embedding_dtype.as_ref() == "F32",
            "saved voice requires a bounded F32 speaker embedding"
        );
        ensure!(
            self.sample_rate == SAMPLE_RATE
                && self.channels == 1
                && (1..=Synthesizer::MAX_SAMPLES).contains(&self.samples),
            "saved reference must be bounded mono 24 kHz audio"
        );
        Ok(())
    }

    fn validate_extents(&self, wav: usize, prompt: usize) -> Result<()> {
        ensure!(
            (12..=MAX_WAV_BYTES).contains(&wav) && self.samples <= wav / size_of::<f32>(),
            "saved reference extent does not fit its WAV file"
        );
        ensure!(
            (1..=PreparedSpeaker::MAX_FILE_BYTES).contains(&prompt),
            "invalid saved prompt extent"
        );
        Ok(())
    }

    fn validate_assets(&self, reference_wav: &[u8], prompt: &[u8]) -> Result<()> {
        self.validate_extents(reference_wav.len(), prompt.len())?;
        ensure!(
            crate::audio_input::is_wave(reference_wav),
            "saved reference must contain WAV bytes"
        );
        Ok(())
    }
}
fn read_voice_metadata(directory: &Path) -> Result<VoiceMetadata> {
    profiles::real_directory(directory, false)?;
    let metadata: VoiceMetadata =
        serde_json::from_slice(&read_bounded(&directory.join("voice.json"), MAX_METADATA_BYTES)?)
            .context("parse saved voice metadata")?;
    metadata.validate()?;
    ensure!(
        directory.file_name().and_then(|name| name.to_str()) == Some(metadata.id.as_ref()),
        "saved voice ID does not match its directory"
    );
    Ok(metadata)
}

// Discovery checks bounded regular files without opening the WAV or speaker prompt.
fn inspect_voice(directory: &Path) -> Result<VoiceMetadata> {
    let metadata = read_voice_metadata(directory)?;
    metadata.validate_extents(
        bounded_file_size(&directory.join("reference.wav"), MAX_WAV_BYTES)?,
        bounded_file_size(&directory.join("prompt.safetensors"), PreparedSpeaker::MAX_FILE_BYTES)?,
    )?;
    Ok(metadata)
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create {}", path.display()))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::fixture::Directory;
    fn profile(directory: &Path) -> Result<Profile> {
        let overrides = serde_json::from_value(json!({
            "source":"Qwen/example-base", "designer_source":"Qwen/example-designer",
            "model":"explicit-base", "max_frames":30
        }))?;
        Profile::resolve(Some(directory), "test-voices", overrides, DeviceSelector::Cpu)
    }

    #[test]
    fn speech_envelope_rejects_image_keys_and_oversized_files() -> Result<()> {
        let root = Directory::new()?;
        let mut saved = profile(&root.0)?;
        saved.save(true)?;
        let path = saved.path()?.join(Settings::FILE);
        let mut record: Value = serde_json::from_slice(&fs::read(&path)?)?;
        assert!(record.get("recipe").is_none());
        record["recipe"] = Value::Null;
        fs::write(&path, record.to_string())?;
        assert!(profile(&root.0).is_err());
        // Whitespace leaves the JSON valid so only the read limit can reject it.
        record.as_object_mut().unwrap().remove("recipe");
        fs::write(&path, record.to_string() + &" ".repeat(MAX_METADATA_BYTES))?;
        assert!(profile(&root.0).err().unwrap().to_string().contains("byte limit"));
        Ok(())
    }

    #[test]
    fn discovered_device_is_only_the_unsaved_default() -> Result<()> {
        let directory = Directory::new()?;
        let overrides = serde_json::from_value(json!({"source":"Qwen/example-base"}))?;
        let mut profile = Profile::resolve(Some(&directory.0), "device-default", overrides, DeviceSelector::Hip(2))?;
        assert_eq!(profile.requested.settings.device, "hip(2)");
        profile.save(true)?;
        let saved = Profile::resolve(
            Some(&directory.0),
            "device-default",
            serde_json::Map::new(),
            DeviceSelector::Cuda(0),
        )?;
        assert_eq!(saved.requested.settings.device, "hip(2)");
        let explicit = Profile::resolve(
            Some(&directory.0),
            "device-default",
            serde_json::from_value(json!({"device":"cpu"}))?,
            DeviceSelector::Cuda(0),
        )?;
        assert_eq!(explicit.requested.settings.device, "cpu");
        Ok(())
    }
    fn metadata(id: &str) -> VoiceMetadata {
        VoiceMetadata {
            format: VOICE_FORMAT.into(),
            id: id.into(),
            name: "Test voice".into(),
            description: "Warm narrator".into(),
            input: "Hello.".into(),
            language: "english".into(),
            seed: 7,
            base: ModelIdentity {
                source: "Qwen/example-base".into(),
                revision: "immutable-base".into(),
            },
            designer: ModelIdentity {
                source: "Qwen/example-designer".into(),
                revision: "immutable-designer".into(),
            },
            mode: VoiceMode::XVectorOnly,
            preparation_version: PREPARATION_VERSION,
            embedding_size: 4,
            embedding_dtype: "F32".into(),
            sample_rate: 24_000,
            channels: 1,
            samples: 4,
        }
    }
    // An opaque prompt suffices for discovery, but not for synthesis.
    fn assets() -> (Vec<u8>, Vec<u8>) {
        let mut wav = vec![0; 56 + 4 * 4];
        wav[..4].copy_from_slice(b"RIFF");
        wav[8..12].copy_from_slice(b"WAVE");
        (wav, b"not-safetensors".to_vec())
    }
    #[test]
    fn speech_profile_and_voice_survive_reopen_without_changing_sources() -> Result<()> {
        let directory = Directory::new()?;
        let mut profile = profile(&directory.0)?;
        profile.save(false)?;
        let voice = metadata("warm-narrator");
        let (wav, _) = assets();
        let prompt = PreparedSpeaker::new(voice.base.clone(), vec![0.5, 0., -0.25, 1.])?.to_safetensors()?;
        profile.save_voice(voice.clone(), &wav, &prompt)?;
        let reopened = Profile::resolve(
            Some(&directory.0),
            "test-voices",
            serde_json::Map::new(),
            DeviceSelector::Cpu,
        )?;
        assert_eq!(reopened.requested.settings.source, "Qwen/example-base");
        assert_eq!(reopened.requested.settings.model, "explicit-base");
        let saved = reopened.load_voice("warm-narrator", &voice.base, voice.embedding_size)?;
        assert_eq!(
            fs::read(reopened.voice_directory("warm-narrator")?.join("reference.wav"))?,
            wav
        );
        assert_eq!(saved.to_safetensors()?, prompt);
        assert_eq!(saved.model(), &voice.base);
        let metadata = read_voice_metadata(&reopened.voice_directory("warm-narrator")?)?;
        assert_eq!(metadata.description, voice.description);
        assert_eq!(metadata.designer, voice.designer);
        assert_eq!(Profile::discover(Some(&directory.0))?.len(), 1);
        assert_eq!(reopened.voices(Some(&voice.base))?[0]["compatible"], true);
        let other = ModelIdentity {
            revision: "different-commit".into(),
            ..voice.base.clone()
        };
        assert!(
            reopened
                .load_voice("warm-narrator", &other, voice.embedding_size)
                .is_err()
        );
        assert!(reopened.load_voice("warm-narrator", &voice.base, 2).is_err());
        assert_eq!(reopened.voices(Some(&other))?[0]["compatible"], false);
        Ok(())
    }
    #[test]
    fn completed_voice_is_immutable_and_incomplete_staging_is_not_listed() -> Result<()> {
        let directory = Directory::new()?;
        let mut profile = profile(&directory.0)?;
        profile.save(false)?;
        let voice = metadata("accepted");
        let (wav, prompt) = assets();
        profile.save_voice(voice.clone(), &wav, &prompt)?;
        let mut changed = voice.clone();
        changed.description = "Changed description".into();
        assert!(profile.save_voice(changed, &wav, &prompt).is_err());
        assert_eq!(
            read_voice_metadata(&profile.voice_directory("accepted")?)?.description,
            voice.description
        );
        let staging = profile.path()?.join("voices/.unfinished.pending");
        fs::create_dir(&staging)?;
        fs::write(staging.join("reference.wav"), &wav)?;
        assert!(profile.save_voice(metadata("unfinished"), &wav, &prompt).is_err());
        assert!(!profile.path()?.join("voices/unfinished").exists());
        assert!(staging.join("reference.wav").exists());
        let listed = profile.voices(Some(&voice.base))?;
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0]["compatible"], true);
        assert!(
            profile
                .load_voice("accepted", &voice.base, voice.embedding_size)
                .is_err()
        );
        fs::remove_file(profile.path()?.join("voices/accepted/prompt.safetensors"))?;
        assert!(profile.voices(Some(&voice.base))?[0]["error"].is_string());
        Ok(())
    }
    #[test]
    fn ids_and_source_guard_are_checked_before_writing() -> Result<()> {
        let directory = Directory::new()?;
        for id in ["", "../escape", "Uppercase", "a/b", "-first", "last-", "a--b", "a_b"] {
            assert!(Profile::resolve(Some(&directory.0), id, serde_json::Map::new(), DeviceSelector::Cpu).is_err());
        }
        let mut profile = profile(&directory.0)?;
        fs::create_dir_all(&directory.0)?;
        profile.requested.settings.source = directory.0.to_string_lossy().into_owned();
        assert!(profile.save(false).is_err());
        let (wav, prompt) = assets();
        assert!(profile.save_voice(metadata("guarded"), &wav, &prompt).is_err());
        assert!(!directory.0.join("speech").exists());
        Ok(())
    }
}
