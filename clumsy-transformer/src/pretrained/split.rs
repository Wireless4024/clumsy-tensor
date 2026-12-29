//! Standard numbered GGUF filename metadata and feature-gated acquisition.
//! Never concatenate files: tensor offsets belong to their own shard's data region.
#[cfg(feature = "ggml")]
use super::PretrainedOptions;
use anyhow::{
    Context,
    Result,
    ensure,
};
#[cfg(feature = "ggml")]
use std::collections::BTreeSet;
use std::path::{
    Path,
    PathBuf,
};

#[cfg(feature = "ggml")]
impl super::Source {
    /// Whether admission needs to open a complete numbered set before replacing
    /// the current worker. A local directory can select a part by subfolder.
    pub fn is_split(&self) -> bool {
        use super::Origin;
        match &self.origin {
            Origin::Directory(path) => {
                let selected = path.join(self.options.subfolder());
                !selected.is_dir() && GgufSplit::from_path(&selected).is_some()
            }
            Origin::File(path) => GgufSplit::from_path(path).is_some(),
            Origin::Hub { file, .. } => file.as_deref().and_then(GgufSplit::select).is_some(),
        }
    }

    /// Acquire a selected numbered set without reclassifying the normalized
    /// Hub filename or a local directory's relative selection.
    pub async fn acquire_split(self) -> Result<PreparedGgufSplit> {
        use super::Origin;
        let mut options = self.options;
        let (path, repository) = match self.origin {
            Origin::Directory(path) => (path.join(options.subfolder.take().unwrap_or_default().as_ref()), None),
            Origin::File(path) => (path, None),
            Origin::Hub {
                repository,
                file: Some(file),
            } => (PathBuf::from(file.as_ref()), Some(repository)),
            Origin::Hub { .. } => anyhow::bail!("select a GGUF part by its full path"),
        };
        GgufSplit::from_path(&path)
            .context("invalid GGUF split selector")?
            .acquire_at(repository.as_deref(), options)
            .await
    }
}

pub struct GgufSplit<'a> {
    selected: &'a Path,
    stem: &'a str,
    part: u32,
    count: u32,
}

/// Validated split inventory. `files` are local or cached snapshot paths in
/// numerical order. Success says nothing about inference or tokenizer support.
#[derive(Debug, serde::Serialize)]
#[cfg(feature = "ggml")]
pub struct PreparedGgufSplit {
    pub files: Vec<PathBuf>,
    pub tensors: usize,
    pub resolved_revision: Option<String>,
}

impl<'a> GgufSplit<'a> {
    /// Match a complete `-NNNNN-of-MMMMM.gguf` filename suffix, not arbitrary
    /// files sharing a prefix or a byte stream divided by a generic splitter.
    pub fn select(identifier: &'a str) -> Option<Self> {
        Self::from_path(Path::new(identifier))
    }

    pub(super) fn from_path(selected: &'a Path) -> Option<Self> {
        let file = selected.file_name()?.to_str()?.strip_suffix(".gguf")?;
        let (left, count) = file.rsplit_once("-of-")?;
        let (stem, part) = left.rsplit_once('-')?;
        let number = |s: &str| {
            (s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit()))
                .then(|| s.parse().ok())
                .flatten()
        };
        (!stem.is_empty()).then_some(Self {
            selected,
            stem,
            part: number(part)?,
            count: number(count)?,
        })
    }

    fn parts(&self) -> Result<(u16, u16)> {
        let count = u16::try_from(self.count).context("GGUF split.count exceeds UINT16")?;
        let part = u16::try_from(self.part)?;
        ensure!(part != 0 && part <= count, "invalid GGUF part {} of {count}", self.part);
        Ok((part, count))
    }

    fn filename(&self, part: u16) -> String {
        format!("{}-{part:05}-of-{:05}.gguf", self.stem, self.count)
    }

    /// Enumerate the numbered siblings declared by a split filename, without I/O.
    ///
    /// The chosen part and count receive the same validation as acquisition.
    /// The iterator is lazy so callers can bound a remote listing before allocating
    /// paths. This metadata is available without a decoder. With the `ggml` feature,
    /// `acquire` additionally checks existence, GGUF headers and tensor completeness.
    pub fn filenames(&self) -> Result<impl ExactSizeIterator<Item = PathBuf> + '_> {
        let (_, count) = self.parts()?;
        Ok((1..=count).map(|part| self.selected.with_file_name(self.filename(part))))
    }

    /// Acquire only this set, anchored at the selected part's Hub commit or
    /// alongside the selected local path (without resolving snapshot symlinks).
    #[cfg(feature = "ggml")]
    pub async fn acquire(self, options: PretrainedOptions) -> Result<PreparedGgufSplit> {
        ensure!(options.subfolder().is_empty(), "select a GGUF part by its full path");
        super::Source::parse(self.selected.to_str().context("invalid GGUF identifier")?, options)?
            .acquire_split()
            .await
    }

    #[cfg(feature = "ggml")]
    pub(super) async fn acquire_at(
        self,
        repository: Option<&str>,
        options: PretrainedOptions,
    ) -> Result<PreparedGgufSplit> {
        let (part, count) = self.parts()?;
        let selected = self.selected;
        #[cfg(feature = "hf-hub")]
        let remote = if let Some(repository) = repository {
            let file = selected.to_str().context("invalid Hub filename")?;
            Some(super::HubFiles::resolve(repository, options.clone(), file).await?)
        } else {
            None
        };
        #[cfg(not(feature = "hf-hub"))]
        ensure!(repository.is_none(), "Hub split GGUF requires the hf-hub feature");

        let mut paths = Vec::with_capacity(usize::from(count));
        let mut names = BTreeSet::new();
        let mut expected = None;
        // Verify the chosen header before asking for any siblings.
        for i in std::iter::once(part).chain((1..=count).filter(|&i| i != part)) {
            let filename = self.filename(i);
            let path = selected.with_file_name(&filename);
            #[cfg(feature = "hf-hub")]
            let path = if let Some((hub, anchor)) = &remote {
                if i == part {
                    anchor.clone()
                } else {
                    hub.file(path.to_str().context("invalid Hub filename")?)
                        .await
                        .with_context(|| format!("fetch GGUF part {filename}"))?
                }
            } else {
                path
            };
            let (total, tensors) = clumsy_nn::GgufArchive::split_inventory(&path, i - 1, count)
                .await
                .with_context(|| format!("inspect GGUF part {}", path.display()))?;
            ensure!(
                expected.get_or_insert(total) == &total,
                "inconsistent GGUF split.tensors.count in {filename}"
            );
            for name in tensors {
                ensure!(names.insert(name.clone()), "duplicate GGUF tensor {name} in {filename}");
            }
            ensure!(names.len() <= total, "GGUF set exceeds declared tensor count");
            if repository.is_none()
                && let Some(progress) = &options.progress
            {
                progress.asset(&path.to_string_lossy(), true);
            }
            paths.push((i, path));
        }
        ensure!(Some(names.len()) == expected, "incomplete GGUF tensor inventory");
        paths.sort_unstable_by_key(|(i, _)| *i);
        Ok(PreparedGgufSplit {
            files: paths.into_iter().map(|(_, path)| path).collect(),
            tensors: names.len(),
            #[cfg(feature = "hf-hub")]
            resolved_revision: remote.map(|(hub, _)| hub.revision().to_owned()),
            #[cfg(not(feature = "hf-hub"))]
            resolved_revision: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filename_inventory_is_ordered_and_preserves_the_parent() -> Result<()> {
        let split = GgufSplit::select("owner/repo/weights/model-Q8_0-00002-of-00003.gguf").unwrap();
        let names = split.filenames()?;
        assert_eq!(names.len(), 3);
        assert_eq!(
            names.collect::<Vec<_>>(),
            [
                PathBuf::from("owner/repo/weights/model-Q8_0-00001-of-00003.gguf"),
                PathBuf::from("owner/repo/weights/model-Q8_0-00002-of-00003.gguf"),
                PathBuf::from("owner/repo/weights/model-Q8_0-00003-of-00003.gguf"),
            ]
        );
        for name in [
            "model-00000-of-00002.gguf",
            "model-00003-of-00002.gguf",
            "model-00001-of-65536.gguf",
        ] {
            assert!(GgufSplit::select(name).unwrap().filenames().is_err(), "{name}");
        }
        assert!(GgufSplit::select("model-Q8_0.gguf").is_none());
        Ok(())
    }
}
