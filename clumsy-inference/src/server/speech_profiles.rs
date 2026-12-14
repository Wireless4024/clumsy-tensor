//! Editable speech profiles and immutable, model-bound named voices.
//! Checkpoint files remain in their source/cache; voices live beside speech.json.
use super::*;
use clumsy_nn::resource::MemoryPolicy;
use clumsy_transformer::qwen::qwen3_tts::ModelIdentity;
use std::{
    fs,
    io::{
        Read,
        Write,
    },
    path::Path,
};

const FORMAT: &str = "clumsy.inference.speech.v1";
const FILE: &str = "speech.json";
pub(super) const VOICE_FORMAT: &str = "clumsy.inference.voice.v1";
pub(super) const PREPARATION_VERSION: u32 = 1;
pub(super) const MAX_TEXT_BYTES: usize = 16 * 1024;
pub(super) const MAX_DESCRIPTION_BYTES: usize = 4096;
pub(super) const MAX_VOICE_WAV_BYTES: usize = 56 + 300 * 1920 * 4;
pub(super) const MAX_VOICE_PROMPT_BYTES: usize = 64 * 1024;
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
    #[schemars(range(min = 1, max = 300))]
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
            revision: "main".into(),
            designer_revision: "main".into(),
            device: "cpu".into(),
            cache_dir: None,
            offline: false,
            max_frames: 125,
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
        bounded_text("source", &self.source, 4096)?;
        Ok(())
    }
    fn validate_draft(&self) -> Result<()> {
        ensure!(self.source.len() <= 4096, "source exceeds 4096 bytes");
        bounded_text("model alias", &self.model, 128)?;
        bounded_text("revision", &self.revision, 256)?;
        bounded_text("designer revision", &self.designer_revision, 256)?;
        bounded_text("device", &self.device, 64)?;
        if let Some(source) = &self.designer_source {
            bounded_text("designer source", source, 4096)?;
        }
        ensure!(
            (1..=300).contains(&self.max_frames)
                && (1..=MAX_TEXT_BYTES).contains(&self.max_text_bytes)
                && self.weight_budget > 0
                && self.workspace_bytes <= isize::MAX as u64,
            "speech requires 1–300 frames, 1–16384 text bytes and a positive weight budget"
        );
        self.phase_memory.validate()?;
        Ok(())
    }
}

#[derive(Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct RequestSettings {
    #[schemars(extend("pattern" = "^[a-z0-9]+(-[a-z0-9]+)*$", "maxLength" = 64, "x-hidden" = true))]
    pub profile: String,
    /// Omitted members inherit saved settings. Supplied objects replace that member.
    #[serde(default)]
    #[schemars(with = "Settings", title = "Speech settings", extend("x-group" = true))]
    pub overrides: serde_json::Map<String, Value>,
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Saved {
    pub format: String,
    pub settings: Settings,
}
#[derive(Clone)]
pub(super) struct Profile {
    pub id: String,
    pub directory: Option<PathBuf>,
    pub saved: Option<Saved>,
    pub requested: Saved,
}

fn bounded_text(name: &str, value: &str, maximum: usize) -> Result<()> {
    ensure!(
        !value.trim().is_empty() && value.len() <= maximum && !value.contains('\0'),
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
fn profile_directory(root: Option<&Path>, id: &str) -> Result<Option<PathBuf>> {
    validate_id(id)?;
    Ok(root.map(|root| root.join("speech").join(id)))
}
fn require_directory(path: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(path).with_context(|| format!("inspect directory {}", path.display()))?;
    ensure!(
        metadata.is_dir() && !metadata.file_type().is_symlink(),
        "expected a real directory: {}",
        path.display()
    );
    Ok(())
}
fn existing_directory(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            ensure!(
                metadata.is_dir() && !metadata.file_type().is_symlink(),
                "expected a real directory: {}",
                path.display()
            );
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).with_context(|| format!("inspect {}", path.display())),
    }
}
fn bounded_file_size(path: &Path, maximum: usize) -> Result<usize> {
    let metadata = fs::symlink_metadata(path).with_context(|| format!("inspect {}", path.display()))?;
    ensure!(
        metadata.is_file() && !metadata.file_type().is_symlink(),
        "expected a regular file: {}",
        path.display()
    );
    ensure!(
        metadata.len() <= maximum as u64,
        "{} exceeds its byte limit",
        path.display()
    );
    Ok(metadata.len() as usize)
}
fn read_bounded(path: &Path, maximum: usize) -> Result<Vec<u8>> {
    bounded_file_size(path, maximum)?;
    let mut bytes = Vec::new();
    fs::File::open(path)?.take(maximum as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= maximum, "{} exceeds its byte limit", path.display());
    Ok(bytes)
}
fn read_profile(directory: &Path) -> Result<Option<Saved>> {
    if !existing_directory(directory)? {
        return Ok(None);
    }
    let path = directory.join(FILE);
    match fs::symlink_metadata(&path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
        Ok(_) => (),
    }
    let saved: Saved =
        serde_json::from_slice(&read_bounded(&path, MAX_METADATA_BYTES)?).context("parse speech profile")?;
    ensure!(saved.format == FORMAT, "unsupported speech profile format");
    saved.settings.validate()?;
    Ok(Some(saved))
}
// Enumeration is bounded even when a directory contains unrelated or unfinished entries.
fn entries(directory: &Path, maximum: usize) -> Result<Vec<fs::DirEntry>> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut found = Vec::new();
    for entry in entries.take(maximum + 1) {
        found.push(entry?);
    }
    ensure!(found.len() <= maximum, "too many entries in {}", directory.display());
    Ok(found)
}
impl Profile {
    pub(super) fn resolve(
        root: Option<&Path>,
        profile: &str,
        overrides: serde_json::Map<String, Value>,
        default_device: DeviceSelector,
    ) -> Result<Self> {
        let directory = profile_directory(root, profile)?;
        let saved = directory.as_deref().map(read_profile).transpose()?.flatten();
        let mut requested = saved.clone().unwrap_or_else(|| Saved {
            format: FORMAT.into(),
            settings: Settings {
                device: default_device.to_string(),
                ..Settings::default()
            },
        });
        let mut merged = serde_json::to_value(&requested.settings)?;
        merged.as_object_mut().expect("settings object").extend(overrides);
        requested.settings = serde_json::from_value(merged).context("invalid speech settings")?;
        requested.settings.validate_draft()?;
        let profile = Self {
            id: profile.into(),
            directory,
            saved,
            requested,
        };
        if let Some(directory) = &profile.directory {
            profile.guard_directory(directory)?;
        }
        Ok(profile)
    }
    pub(super) fn snapshot(&self) -> Value {
        json!({"profile":self.id, "profile_directory":self.directory,
            "saved":self.saved, "requested":self.requested,
            "form_values":{"profile":self.id,"overrides":self.requested.settings}})
    }
    pub(super) fn path(&self) -> Result<&Path> {
        self.directory
            .as_deref()
            .context("profile saving is disabled by --no-profile")
    }
    fn guard_directory(&self, directory: &Path) -> Result<()> {
        let settings = &self.requested.settings;
        for source in std::iter::once(settings.source.as_str()).chain(settings.designer_source.as_deref()) {
            if !source.is_empty() {
                let path = Path::new(source);
                profiles::ensure_separate_profile(
                    directory,
                    if path.is_file() {
                        path.parent().unwrap_or(path)
                    } else {
                        path
                    },
                )?;
            }
        }
        if let Some(cache) = &settings.cache_dir {
            profiles::ensure_separate_profile(directory, cache)?;
        }
        Ok(())
    }
    fn prepare_directory(&self) -> Result<&Path> {
        let directory = self.path()?;
        self.guard_directory(directory)?;
        let parent = directory.parent().context("speech profile parent")?;
        if !existing_directory(directory)? {
            let count = entries(parent, MAX_PROFILES + 4)?
                .iter()
                .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
                .count();
            ensure!(count < MAX_PROFILES, "speech profile limit ({MAX_PROFILES}) reached");
        }
        fs::create_dir_all(directory)?;
        require_directory(directory)?;
        Ok(directory)
    }
    pub(super) fn save(&mut self, replace: bool) -> Result<()> {
        self.requested.settings.validate()?;
        let directory = self.prepare_directory()?;
        if !replace && directory.join(FILE).try_exists()? {
            self.saved = read_profile(directory)?;
            return Ok(());
        }
        let json = serde_json::to_string_pretty(&self.requested)? + "\n";
        ensure!(
            json.len() <= MAX_METADATA_BYTES,
            "speech profile exceeds its byte limit"
        );
        profiles::write_atomic(&directory.join(FILE), &json)?;
        self.saved = read_profile(directory)?;
        Ok(())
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
        if !existing_directory(&voices)? {
            return Ok(Vec::new());
        }
        let mut found = Vec::new();
        for entry in entries(&voices, MAX_VOICES + 4)? {
            let id = entry.file_name().to_string_lossy().into_owned();
            if validate_id(&id).is_err() {
                continue;
            }
            let value = match read_voice_metadata(&entry.path()) {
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
    pub(super) fn load_voice(&self, id: &str, expected_base: &ModelIdentity) -> Result<SavedVoice> {
        let directory = self.voice_directory(id)?;
        self.guard_directory(&directory)?;
        require_directory(directory.parent().context("voices directory")?)?;
        let metadata = read_voice_metadata(&directory)?;
        ensure!(metadata.id == id, "saved voice ID does not match its directory");
        ensure!(
            metadata.base == *expected_base,
            "saved voice Base source or revision does not match the configured model"
        );
        let reference_wav = read_bounded(&directory.join("reference.wav"), MAX_VOICE_WAV_BYTES)?;
        let prompt = read_bounded(&directory.join("prompt.safetensors"), MAX_VOICE_PROMPT_BYTES)?;
        validate_assets(&metadata, &reference_wav, &prompt)?;
        Ok(SavedVoice { metadata, prompt })
    }
    pub(super) fn save_voice(
        &self,
        metadata: VoiceMetadata,
        reference_wav: &[u8],
        prompt: &[u8],
    ) -> Result<VoiceMetadata> {
        metadata.validate()?;
        validate_assets(&metadata, reference_wav, prompt)?;
        // Settings may have been edited since resolve; guard every write against
        // both source directories and the explicitly selected cache.
        let profile = self.prepare_directory()?;
        let voices = profile.join("voices");
        self.guard_directory(&voices)?;
        if existing_directory(&voices)? {
            require_directory(&voices)?;
        } else {
            fs::create_dir(&voices)?;
        }
        let count = entries(&voices, MAX_VOICES + 4)?
            .iter()
            .filter(|entry| validate_id(&entry.file_name().to_string_lossy()).is_ok())
            .count();
        ensure!(count < MAX_VOICES, "saved voice limit ({MAX_VOICES}) reached");
        let destination = voices.join(&metadata.id);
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
    pub format: String,
    pub id: String,
    pub name: String,
    pub description: String,
    pub input: String,
    pub language: String,
    pub seed: u64,
    pub base: ModelIdentity,
    pub designer: ModelIdentity,
    pub mode: VoiceMode,
    pub preparation_version: u32,
    pub embedding_size: usize,
    pub embedding_dtype: String,
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: usize,
}
impl VoiceMetadata {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(self.format == VOICE_FORMAT, "unsupported saved voice format");
        validate_id(&self.id)?;
        bounded_text("voice name", &self.name, 128)?;
        bounded_text("voice description", &self.description, MAX_DESCRIPTION_BYTES)?;
        bounded_text("preview input", &self.input, MAX_TEXT_BYTES)?;
        bounded_text("preview language", &self.language, 64)?;
        for identity in [&self.base, &self.designer] {
            bounded_text("model source identity", &identity.source, 4096)?;
            bounded_text("model revision identity", &identity.revision, 4096)?;
        }
        ensure!(
            self.preparation_version == PREPARATION_VERSION,
            "unsupported voice preparation version"
        );
        ensure!(
            (1..=8192).contains(&self.embedding_size) && self.embedding_dtype == "F32",
            "saved voice requires a bounded F32 speaker embedding"
        );
        ensure!(
            self.sample_rate == 24_000 && self.channels == 1 && (1..=300 * 1920).contains(&self.samples),
            "saved reference must be bounded mono 24 kHz audio"
        );
        Ok(())
    }
}
pub(super) struct SavedVoice {
    pub metadata: VoiceMetadata,
    pub prompt: Vec<u8>,
}
fn read_voice_metadata(directory: &Path) -> Result<VoiceMetadata> {
    require_directory(directory)?;
    let metadata: VoiceMetadata =
        serde_json::from_slice(&read_bounded(&directory.join("voice.json"), MAX_METADATA_BYTES)?)
            .context("parse saved voice metadata")?;
    metadata.validate()?;
    ensure!(
        directory.file_name().and_then(|name| name.to_str()) == Some(metadata.id.as_str()),
        "saved voice ID does not match its directory"
    );
    let wav_bytes = bounded_file_size(&directory.join("reference.wav"), MAX_VOICE_WAV_BYTES)?;
    ensure!(
        wav_bytes >= 12 && metadata.samples.checked_mul(4).is_some_and(|bytes| bytes <= wav_bytes),
        "saved reference extent does not fit its WAV file"
    );
    ensure!(
        bounded_file_size(&directory.join("prompt.safetensors"), MAX_VOICE_PROMPT_BYTES)? > 0,
        "saved voice prompt is empty"
    );
    Ok(metadata)
}
fn validate_assets(metadata: &VoiceMetadata, reference_wav: &[u8], prompt: &[u8]) -> Result<()> {
    ensure!(
        reference_wav.len() >= 12
            && reference_wav.len() <= MAX_VOICE_WAV_BYTES
            && reference_wav.starts_with(b"RIFF")
            && &reference_wav[8..12] == b"WAVE",
        "saved reference must contain bounded WAV bytes"
    );
    ensure!(
        !prompt.is_empty() && prompt.len() <= MAX_VOICE_PROMPT_BYTES,
        "prepared voice exceeds its byte limit"
    );
    // Native PreparedSpeaker validates the safetensors key, F32 dtype, finite
    // values and exact embedding extent before publishing and after loading.
    ensure!(
        metadata
            .samples
            .checked_mul(4)
            .is_some_and(|bytes| bytes <= reference_wav.len()),
        "saved reference extent does not fit its WAV bytes"
    );
    Ok(())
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
pub(super) fn discover(root: Option<&Path>) -> Result<Vec<Value>> {
    let Some(root) = root else {
        return Ok(Vec::new());
    };
    let directory = root.join("speech");
    if !existing_directory(&directory)? {
        return Ok(Vec::new());
    }
    let mut found = Vec::new();
    for entry in entries(&directory, MAX_PROFILES + 4)? {
        let id = entry.file_name().to_string_lossy().into_owned();
        if validate_id(&id).is_err() {
            continue;
        }
        match read_profile(&entry.path()) {
            Ok(Some(saved)) => found.push(json!({"profile":id,"profile_directory":entry.path(),"saved":saved})),
            Ok(None) => (),
            Err(error) => found.push(json!({"profile":id,"error":format!("{error:#}")})),
        }
    }
    found.sort_by(|a, b| a["profile"].as_str().cmp(&b["profile"].as_str()));
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            Self(
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../target")
                    .join(format!(
                        "speech-profiles-{}-{}",
                        std::process::id(),
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap()
                            .as_nanos()
                    )),
            )
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn profile(directory: &Path) -> Result<Profile> {
        let overrides = serde_json::from_value(json!({
            "source":"Qwen/example-base", "designer_source":"Qwen/example-designer",
            "model":"explicit-base", "max_frames":30
        }))?;
        Profile::resolve(Some(directory), "test-voices", overrides, DeviceSelector::Cpu)
    }

    #[test]
    fn discovered_device_is_only_the_unsaved_default() -> Result<()> {
        let directory = Directory::new();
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
    // Storage sees bytes already checked by the native owner; these tests isolate
    // publication and identity checks rather than reimplementing safetensors.
    fn assets() -> (Vec<u8>, Vec<u8>) {
        let mut wav = vec![0; 56 + 4 * 4];
        wav[..4].copy_from_slice(b"RIFF");
        wav[8..12].copy_from_slice(b"WAVE");
        (wav, b"native-validated-prompt".to_vec())
    }
    #[test]
    fn speech_profile_and_voice_survive_reopen_without_changing_sources() -> Result<()> {
        let directory = Directory::new();
        let mut profile = profile(&directory.0)?;
        profile.save(false)?;
        let voice = metadata("warm-narrator");
        let (wav, prompt) = assets();
        profile.save_voice(voice.clone(), &wav, &prompt)?;
        let reopened = Profile::resolve(
            Some(&directory.0),
            "test-voices",
            serde_json::Map::new(),
            DeviceSelector::Cpu,
        )?;
        assert_eq!(reopened.requested.settings.source, "Qwen/example-base");
        assert_eq!(reopened.requested.settings.model, "explicit-base");
        let saved = reopened.load_voice("warm-narrator", &voice.base)?;
        assert_eq!(
            fs::read(reopened.voice_directory("warm-narrator")?.join("reference.wav"))?,
            wav
        );
        assert_eq!(saved.prompt, prompt);
        assert_eq!(saved.metadata.description, voice.description);
        assert_eq!(saved.metadata.designer, voice.designer);
        assert_eq!(discover(Some(&directory.0))?.len(), 1);
        assert_eq!(reopened.voices(Some(&voice.base))?[0]["compatible"], true);
        let other = ModelIdentity {
            revision: "different-commit".into(),
            ..voice.base.clone()
        };
        assert!(reopened.load_voice("warm-narrator", &other).is_err());
        assert_eq!(reopened.voices(Some(&other))?[0]["compatible"], false);
        Ok(())
    }
    #[test]
    fn completed_voice_is_immutable_and_incomplete_staging_is_not_listed() -> Result<()> {
        let directory = Directory::new();
        let mut profile = profile(&directory.0)?;
        profile.save(false)?;
        let voice = metadata("accepted");
        let (wav, prompt) = assets();
        profile.save_voice(voice.clone(), &wav, &prompt)?;
        let mut changed = voice.clone();
        changed.description = "Changed description".into();
        assert!(profile.save_voice(changed, &wav, &prompt).is_err());
        assert_eq!(
            profile.load_voice("accepted", &voice.base)?.metadata.description,
            voice.description
        );
        let staging = profile.path()?.join("voices/.unfinished.pending");
        fs::create_dir(&staging)?;
        fs::write(staging.join("reference.wav"), &wav)?;
        assert!(profile.save_voice(metadata("unfinished"), &wav, &prompt).is_err());
        assert!(!profile.path()?.join("voices/unfinished").exists());
        assert!(staging.join("reference.wav").exists());
        assert_eq!(profile.voices(Some(&voice.base))?.len(), 1);
        fs::remove_file(profile.path()?.join("voices/accepted/prompt.safetensors"))?;
        assert!(profile.voices(Some(&voice.base))?[0]["error"].is_string());
        Ok(())
    }
    #[test]
    fn ids_and_source_guard_are_checked_before_writing() -> Result<()> {
        let directory = Directory::new();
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
