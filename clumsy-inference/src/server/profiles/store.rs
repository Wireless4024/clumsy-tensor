//! Media profiles share the on-disk protocol, not a flattened settings schema.
use super::*;
use serde::de::DeserializeOwned;
use std::io::Read;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Resolve,
    Save,
    Load,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Image,
    Embedding,
    #[cfg(feature = "audio-io")]
    Speech,
}
impl Kind {
    fn directory(self) -> &'static str {
        match self {
            Self::Image => "images",
            Self::Embedding => "embeddings",
            #[cfg(feature = "audio-io")]
            Self::Speech => "speech",
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Embedding => "embedding",
            #[cfg(feature = "audio-io")]
            Self::Speech => "speech",
        }
    }
    fn json_error(self, error: serde_json::Error, context: impl FnOnce(&str) -> String) -> anyhow::Error {
        // The embedding endpoint reports serde's diagnostic directly.
        if self == Self::Embedding {
            return error.into();
        }
        anyhow::Error::from(error).context(context(self.name()))
    }
}

#[derive(Clone, Copy)]
pub struct Limits {
    pub bytes: usize,
    pub profiles: usize,
}

pub trait Payload: Clone + Serialize + DeserializeOwned {
    const KIND: Kind;
    const FORMAT: &str;
    const FILE: &str;
    // Bounded speech/voice storage also requires real directories and regular files.
    const LIMITS: Option<Limits> = None;
    type Recipe: Clone + Default + Serialize + DeserializeOwned;

    fn validate_id(id: &str) -> Result<()> {
        ensure!(
            id.len() <= 80
                && id.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
                && id.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
            "invalid {} profile ID",
            Self::KIND.name()
        );
        Ok(())
    }

    fn paths(&self) -> media::Paths<'_>;
    fn check_saved(&self, _recipe: &Self::Recipe) -> Result<()> {
        Ok(())
    }
    fn check_save(&self, _recipe: &Self::Recipe) -> Result<()> {
        Ok(())
    }
    fn extend_snapshot(_snapshot: &mut Value, _recipe: &Self::Recipe) {}
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound = "")]
pub struct Saved<S: Payload> {
    format: Box<str>,
    // Image v1 writes even a null recipe. Other kinds must reject the key,
    // including an explicit null, just as they reject any unknown member.
    #[serde(
        default,
        deserialize_with = "Saved::<S>::recipe",
        skip_serializing_if = "Saved::<S>::omit_recipe"
    )]
    pub recipe: S::Recipe,
    pub settings: S,
}
impl<S: Payload> Saved<S> {
    fn omit_recipe(_: &S::Recipe) -> bool {
        S::KIND != Kind::Image
    }
    fn recipe<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<S::Recipe, D::Error> {
        if S::KIND != Kind::Image {
            return Err(serde::de::Error::unknown_field("recipe", &["format", "settings"]));
        }
        S::Recipe::deserialize(deserializer)
    }
    fn read(directory: &Path) -> Result<Option<Self>> {
        if S::LIMITS.is_some() && !real_directory(directory, true)? {
            return Ok(None);
        }
        let name = S::KIND.name();
        let saved = read_versioned::<Self>(
            &directory.join(S::FILE),
            S::FORMAT,
            |s| &s.format,
            S::LIMITS.map(|limits| limits.bytes),
            |e| S::KIND.json_error(e, |name| format!("parse {name} profile")),
            |_| format!("unsupported {name} profile format"),
        )?;
        if let Some(record) = &saved {
            record.settings.check_saved(&record.recipe)?;
        }
        Ok(saved)
    }
}

#[derive(Clone)]
pub struct Profile<S: Payload> {
    pub id: Box<str>,
    pub directory: Option<PathBuf>,
    pub saved: Option<Saved<S>>,
    pub requested: Saved<S>,
}
impl<S: Payload> Profile<S> {
    fn directory(root: Option<&Path>, id: &str) -> Result<Option<PathBuf>> {
        S::validate_id(id)?;
        Ok(root.map(|root| root.join(S::KIND.directory()).join(id)))
    }
    pub fn saved(root: Option<&Path>, id: &str) -> Result<Option<Saved<S>>> {
        Ok(Self::directory(root, id)?
            .as_deref()
            .map(Saved::read)
            .transpose()?
            .flatten())
    }
    pub fn open(root: Option<&Path>, id: String, defaults: impl FnOnce() -> S) -> Result<Self> {
        let directory = Self::directory(root, &id)?;
        let saved = directory.as_deref().map(Saved::read).transpose()?.flatten();
        let requested = saved.clone().unwrap_or_else(|| Saved {
            format: S::FORMAT.into(),
            recipe: Default::default(),
            settings: defaults(),
        });
        Ok(Self {
            id: id.into(),
            directory,
            saved,
            requested,
        })
    }
    pub fn merge(&mut self, overrides: serde_json::Map<String, Value>) -> Result<()> {
        if !overrides.is_empty() {
            let mut settings = serde_json::to_value(&self.requested.settings)?;
            settings.as_object_mut().expect("settings object").extend(overrides);
            self.requested.settings = serde_json::from_value(settings)
                .map_err(|e| S::KIND.json_error(e, |name| format!("invalid {name} settings")))?;
        }
        Ok(())
    }
    pub fn snapshot(&self) -> Value {
        let mut snapshot = json!({"profile":self.id,"profile_directory":self.directory,"saved":self.saved,
            "requested":self.requested, "form_values":{"profile":self.id,"overrides":self.requested.settings}});
        S::extend_snapshot(&mut snapshot, &self.requested.recipe);
        snapshot
    }
    pub fn path(&self) -> Result<&Path> {
        self.directory.as_deref().context(DISABLED)
    }
    pub fn guard_directory(&self, directory: &Path) -> Result<()> {
        self.requested.settings.paths().guard(directory)
    }
    pub fn prepare_directory(&self) -> Result<&Path> {
        let directory = self.path()?;
        self.guard_directory(directory)?;
        if let Some(Limits { profiles: max, .. }) = S::LIMITS
            && !real_directory(directory, true)?
        {
            let parent = directory.parent().context("profile parent")?;
            let count = entries(parent, max + 4)?
                .iter()
                .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
                .count();
            ensure!(count < max, "{} profile limit ({max}) reached", S::KIND.name());
        }
        fs::create_dir_all(directory)?;
        if S::LIMITS.is_some() {
            real_directory(directory, false)?;
        }
        Ok(directory)
    }
    pub fn persist(&self, replace: bool) -> Result<()> {
        self.path()?;
        self.requested.settings.check_save(&self.requested.recipe)?;
        let path = self.prepare_directory()?.join(S::FILE);
        if !replace && path.try_exists()? {
            return Ok(());
        }
        let json = pretty(&self.requested)?;
        if let Some(limits) = S::LIMITS {
            ensure!(
                json.len() <= limits.bytes,
                "{} profile exceeds its byte limit",
                S::KIND.name()
            );
        }
        write_atomic(&path, &json)
    }
    pub fn save(&mut self, replace: bool) -> Result<()> {
        self.persist(replace)?;
        self.saved = Saved::read(self.path()?)?;
        Ok(())
    }
    pub fn discover(root: Option<&Path>) -> Result<Vec<Value>> {
        let Some(root) = root else {
            return Ok(Vec::new());
        };
        let directory = root.join(S::KIND.directory());
        let mut found = Vec::new();
        let mut visit = |entry: fs::DirEntry| -> Result<()> {
            let id = entry.file_name().to_string_lossy().into_owned();
            if S::LIMITS.is_some() {
                if S::validate_id(&id).is_err() {
                    return Ok(());
                }
            } else if !entry.file_type()?.is_dir() {
                return Ok(());
            }
            match Saved::<S>::read(&entry.path()) {
                Ok(Some(saved)) => found.push(json!({"profile":id,"profile_directory":entry.path(),"saved":saved})),
                Ok(None) => (),
                Err(error) => found.push(json!({"profile":id,"error":format!("{error:#}")})),
            }
            Ok(())
        };
        if let Some(Limits { profiles: max, .. }) = S::LIMITS {
            if real_directory(&directory, true)? {
                for entry in entries(&directory, max + 4)? {
                    visit(entry)?;
                }
            }
        } else {
            match fs::read_dir(&directory) {
                Ok(entries) => {
                    for entry in entries {
                        visit(entry?)?;
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
                Err(error) => return Err(error.into()),
            }
        }
        found.sort_by(|a, b| a["profile"].as_str().cmp(&b["profile"].as_str()));
        Ok(found)
    }
}

pub fn bounded_file_size(path: &Path, maximum: usize) -> Result<usize> {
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
pub fn read_bounded(path: &Path, maximum: usize) -> Result<Vec<u8>> {
    bounded_file_size(path, maximum)?;
    let mut bytes = Vec::new();
    fs::File::open(path)?.take(maximum as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= maximum, "{} exceeds its byte limit", path.display());
    Ok(bytes)
}
// Count unrelated and unfinished entries too, before filtering.
pub fn entries(directory: &Path, maximum: usize) -> Result<Vec<fs::DirEntry>> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let found = entries.take(maximum + 1).collect::<std::io::Result<Vec<_>>>()?;
    ensure!(found.len() <= maximum, "too many entries in {}", directory.display());
    Ok(found)
}
