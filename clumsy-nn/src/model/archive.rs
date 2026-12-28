//! Validated weight sources. Inventory reads metadata only; one scratch buffer
//! serves resident loading across all shards. No file bytes are executable state.
use super::MODEL_METADATA_KEY;
use crate::checkpoint::{
    Header,
    Manifest,
    SavedState,
    file_dtype,
};
use crate::{
    Result,
    StateInfo,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_runtime::fs::File;
use clumsy_tensor::bytes::from_le_bytes;
use safetensors::tensor::{
    Metadata,
    TensorInfo,
};
use serde::{
    Deserialize,
    Deserializer,
    Serialize,
    de::{
        DeserializeOwned,
        MapAccess,
        Visitor,
    },
};
use std::{
    borrow::Cow,
    cell::OnceCell,
    collections::{
        BTreeMap,
        BTreeSet,
    },
    fmt,
    ops::Range,
    path::{
        Component,
        Path,
    },
    rc::Rc,
    time::SystemTime,
};

mod block;
mod fp8;
#[cfg(feature = "ggml")]
mod gguf;
mod io;
mod metadata;
pub(crate) mod qat;
pub use block::{
    BlockMetadata,
    BlockRegion,
};
pub use fp8::HfFp8Config;
pub(crate) use fp8::{
    ValueSource,
    expand_ue8m0_scales,
};
#[cfg(feature = "ggml")]
pub use gguf::{
    GgufArchive,
    GgufTensor,
};
pub use io::SourceIoStats;
pub use metadata::{
    ArchiveMetadata,
    MetadataArray,
    MetadataError,
    MetadataSizes,
    MetadataSource,
    MetadataValue,
    SamplingHints,
    TransformerCheckpointRecord,
};

mod loading;

pub(crate) const MAX_HEADER: u64 = 100_000_000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShardIndex {
    #[serde(default, deserialize_with = "unique_map")]
    metadata: BTreeMap<String, serde_json::Value>,
    #[serde(deserialize_with = "unique_map")]
    weight_map: BTreeMap<String, String>,
}

/// A checkpoint member denotes exactly one relative path, before any filesystem
/// normalization. In particular, `Path::components` alone hides `a/./b` and `a//b`.
pub fn is_asset_path(name: &str) -> bool {
    !name.contains('\\')
        && !name.chars().any(char::is_control)
        && name
            .split('/')
            .all(|part| !part.is_empty() && !matches!(part, "." | ".."))
        && Path::new(name)
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

impl ShardIndex {
    fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() as u64 <= MAX_HEADER, "shard index exceeds metadata bound");
        let index: Self = serde_json::from_slice(bytes).context("parse shard index")?;
        for name in index.weight_map.values() {
            ensure!(
                is_asset_path(name),
                "shard filename must be relative without parent traversal: {name}"
            );
        }
        Ok(index)
    }
}
/// Physical storage descriptor, not the logical dtype/shape of an encoded weight.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceTensor {
    pub dtype: safetensors::Dtype,
    pub shape: Vec<usize>,
    pub shard: usize,
    pub offset: u64,
    pub length: usize,
}
impl SourceTensor {
    /// Tensor dtype of the physical storage, without decoding or loading payloads.
    pub fn tensor_dtype(&self) -> Result<crate::DType> {
        crate::DType::ALL
            .into_iter()
            .find(|dtype| file_dtype(*dtype).ok() == Some(self.dtype))
            .with_context(|| format!("unsupported physical tensor dtype {:?}", self.dtype))
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceShard {
    pub name: String,
    pub length: u64,
    pub header_bytes: u64,
    pub metadata: BTreeMap<String, String>,
}
/// Bytes inspected/read through this owner, not OS page-cache or disk traffic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ArchiveReadStats {
    pub header_bytes: u64,
    pub index_bytes: u64,
    pub requested_bytes: u64,
    pub payload_bytes: u64,
}
/// A checked physical byte interval tied to one opened source generation.
/// Private fields prevent forging an interval or using another archive's offsets.
#[derive(Clone, Debug)]
pub struct SourceRange {
    owner: Rc<()>,
    shard: usize,
    offset: u64,
    length: usize,
}
impl SourceRange {
    pub fn shard(&self) -> usize {
        self.shard
    }
    pub fn offset(&self) -> u64 {
        self.offset
    }
    pub fn len(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
    /// Select a bounded byte interval from this already checked source range.
    pub fn subrange(&self, bytes: Range<usize>) -> Result<Self> {
        ensure!(
            bytes.start <= bytes.end && bytes.end <= self.length,
            "source subrange out of bounds"
        );
        Ok(Self {
            owner: self.owner.clone(),
            shard: self.shard,
            offset: self
                .offset
                .checked_add(bytes.start as u64)
                .context("source offset overflow")?,
            length: bytes.end - bytes.start,
        })
    }
}

// A streamed export can carry both schemas. Forks share these until their
// inventories or headers diverge. Plain-weight consumers need neither.
#[derive(Default)]
struct NativeSchemas {
    state: OnceCell<Rc<SavedState>>,
    model: OnceCell<(Rc<crate::ModelSpec>, Rc<SavedState>)>,
}

/// Single file, in-memory bytes, explicit shards, a Hugging Face weight_map,
/// or aligned archive blocks.
/// File handles stay open. The caller must keep this source generation immutable:
/// length/mtime checks detect common changes, but do not certify a snapshot.
/// Opening reads headers only; headers never select I/O policy or device allocations.
pub struct SourceArchive<'a> {
    native: Rc<NativeSchemas>,
    block: Option<Rc<BlockMetadata>>,
    metadata: ArchiveMetadata,
    original_gguf_parts: usize,
    hf_fp8: Option<fp8::HfFp8Source>,
    index_metadata: BTreeMap<String, serde_json::Value>,
    tensors: BTreeMap<Rc<str>, SourceTensor>,
    shards: Vec<SourceShard>,
    sources: Vec<Source<'a>>,
    scratch: Vec<u8>,
    owner: Rc<()>,
    stats: ArchiveReadStats,
    io_options: crate::IoOptions,
    io_stats: SourceIoStats,
    io_prepared: bool,
}
/// Archive aliases bind model requests to physical keys. Without an alias the
/// request is itself an exact key; a shadow is rejected when bindings are built.
fn weight_key<'a>(name: &'a str, aliases: &'a crate::StateAliases) -> &'a str {
    aliases.get(name).map_or(name, AsRef::as_ref)
}
enum Source<'a> {
    Bytes(Cow<'a, [u8]>),
    File {
        file: File,
        length: u64,
        modified: Option<SystemTime>,
        failed: bool,
    },
}
impl<'a> SourceArchive<'a> {
    /// Whether every shard retains an opened file. Forking such an archive
    /// shares file handles and copies metadata, without duplicating payloads.
    /// This describes source ownership independently of the selected I/O policy.
    pub fn is_file_backed(&self) -> bool {
        self.sources.iter().all(|source| matches!(source, Source::File { .. }))
    }
    /// Create another reader for the same validated source generation. Opened
    /// files and range identity are shared; paths are never reopened. Scratch,
    /// I/O preparation and read counters belong to the new reader. Owned byte
    /// sources are copied, so file sources are preferable for repeated loading.
    /// The original length/mtime checks and immutable-source contract still apply.
    pub fn fork(&self) -> Self {
        Self {
            native: self.native.clone(),
            block: self.block.clone(),
            metadata: self.metadata.clone(),
            original_gguf_parts: self.original_gguf_parts,
            hf_fp8: self.hf_fp8.clone(),
            index_metadata: self.index_metadata.clone(),
            tensors: self.tensors.clone(),
            shards: self.shards.clone(),
            sources: self
                .sources
                .iter()
                .map(|source| match source {
                    Source::Bytes(bytes) => Source::Bytes(bytes.clone()),
                    Source::File {
                        file,
                        length,
                        modified,
                        failed,
                    } => Source::File {
                        file: file.clone(),
                        length: *length,
                        modified: *modified,
                        failed: *failed,
                    },
                })
                .collect(),
            scratch: Vec::new(),
            owner: self.owner.clone(),
            stats: ArchiveReadStats::default(),
            io_options: self.io_options,
            io_stats: SourceIoStats::default(),
            io_prepared: false,
        }
    }
    /// True for a checked GGUF weight view. Its model-specific conventions are
    /// not interchangeable with an HF/native checkpoint with similar shapes.
    pub fn is_gguf(&self) -> bool {
        self.metadata.source == MetadataSource::Gguf
    }
    /// All backing sources must belong to the GGUF whose bytes identify a QAT base.
    /// Replacements and adopted tensors append sources; split GGUF parts are original.
    pub(crate) fn is_original_gguf(&self) -> bool {
        self.original_gguf_parts != 0 && self.original_gguf_parts == self.sources.len()
    }
    pub(crate) fn weight_bindings(&self) -> Rc<crate::StateAliases> {
        self.metadata.bindings.clone()
    }
    fn empty() -> Self {
        Self {
            native: Rc::default(),
            block: None,
            metadata: ArchiveMetadata::default(),
            original_gguf_parts: 0,
            hf_fp8: None,
            index_metadata: BTreeMap::new(),
            tensors: BTreeMap::new(),
            shards: Vec::new(),
            sources: Vec::new(),
            scratch: Vec::new(),
            owner: Rc::new(()),
            stats: ArchiveReadStats::default(),
            io_options: crate::IoOptions::default(),
            io_stats: SourceIoStats::default(),
            io_prepared: false,
        }
    }
    /// Inspect borrowed bytes without copying or scanning tensor payloads.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self> {
        ensure!(
            !bytes.starts_with(b"GGUF"),
            "GGUF requires the ggml feature and GgufArchive::from_bytes; SourceArchive reads safetensors"
        );
        let length = header_length(
            bytes.get(..8).context("missing safetensors header length")?,
            bytes.len() as u64,
        )?;
        let start = 8 + length;
        let mut archive = Self::empty();
        archive.add(
            &bytes[8..start],
            Source::Bytes(Cow::Borrowed(bytes)),
            "<bytes>".into(),
            bytes.len() as u64,
        )?;
        archive.read_metadata()?;
        Ok(archive)
    }
    /// Own an archive independently of its input lifetime. Borrowed byte sources
    /// are copied once; opened files and mappings move without reading payloads.
    /// Existing ranges, inventory and I/O state remain attached to this generation.
    pub fn into_owned(self) -> SourceArchive<'static> {
        let sources = self
            .sources
            .into_iter()
            .map(|source| match source {
                Source::Bytes(bytes) => Source::Bytes(Cow::Owned(bytes.into_owned())),
                Source::File {
                    file,
                    length,
                    modified,
                    failed,
                } => Source::File {
                    file,
                    length,
                    modified,
                    failed,
                },
            })
            .collect();
        SourceArchive {
            native: self.native,
            block: self.block,
            metadata: self.metadata,
            original_gguf_parts: self.original_gguf_parts,
            hf_fp8: self.hf_fp8,
            index_metadata: self.index_metadata,
            tensors: self.tensors,
            shards: self.shards,
            sources,
            scratch: self.scratch,
            owner: self.owner,
            stats: self.stats,
            io_options: self.io_options,
            io_stats: self.io_stats,
            io_prepared: self.io_prepared,
        }
    }
    /// Open a safetensors file, a .json index, or a directory containing an index
    /// or model.safetensors. Only headers and the optional shard index are read.
    /// Index filenames must be relative without parent traversal. Local symlinks
    /// are followed, including HF snapshot links to blobs outside the directory.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "archive.open"))]
    pub async fn open(path: impl AsRef<Path>) -> Result<SourceArchive<'static>> {
        let path = path.as_ref();
        if path.is_dir() {
            let index = path.join("model.safetensors.index.json");
            return if index.try_exists()? {
                Self::open_index(&index).await
            } else {
                Self::open_files([path.join("model.safetensors")]).await
            };
        }
        ensure!(
            !path.extension().is_some_and(|v| v == "gguf"),
            "GGUF requires the ggml feature and GgufArchive::open; SourceArchive reads safetensors"
        );
        if path.extension().is_some_and(|v| v == "json") {
            return Self::open_index(path).await;
        }
        Self::open_files([path]).await
    }
    /// Explicit files may be outside a common root; the caller chooses every path.
    /// Shard metadata stays local; canonical tensor names must be unique.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "archive.open_files"))]
    pub async fn open_files(paths: impl IntoIterator<Item = impl AsRef<Path>>) -> Result<SourceArchive<'static>> {
        let mut archive = SourceArchive::empty();
        for path in paths {
            archive
                .add_file(path.as_ref(), path.as_ref().to_string_lossy().into_owned())
                .await?;
        }
        ensure!(!archive.sources.is_empty(), "empty shard collection");
        archive.read_metadata()?;
        Ok(archive)
    }
    async fn open_index(path: &Path) -> Result<SourceArchive<'static>> {
        let root = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .canonicalize()?;
        Self::open_index_with_resolver(path, |name| {
            let root = root.clone();
            async move {
                let resolved = root
                    .join(&name)
                    .canonicalize()
                    .with_context(|| format!("missing shard {name}"))?;
                Ok(resolved)
            }
        })
        .await
    }
    /// Inspect a safetensors index without opening or acquiring any shard.
    ///
    /// Returns unique, sorted relative filenames after the same JSON, duplicate
    /// key, size and path checks used by the archive loader. This does not verify
    /// that files exist or that their tensor inventories match the index.
    pub fn shard_filenames(bytes: &[u8]) -> Result<Box<[Box<str>]>> {
        Ok(ShardIndex::parse(bytes)?
            .weight_map
            .into_values()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(String::into_boxed_str)
            .collect())
    }

    /// Open a shard index with explicit resolution of each validated relative name.
    /// The resolver may fetch a shard or return an existing cache file outside the
    /// index directory. Index inventories, assignments and sizes are still checked.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "archive.open_index"))]
    pub async fn open_index_with_resolver<F, Fut>(
        path: impl AsRef<Path>,
        mut resolve: F,
    ) -> Result<SourceArchive<'static>>
    where
        F: FnMut(String) -> Fut,
        Fut: std::future::Future<Output = Result<std::path::PathBuf>>,
    {
        let path = path.as_ref();
        let file = io::open(path).await.context("open shard index")?;
        let length = file.metadata().await?.length;
        ensure!(length <= MAX_HEADER, "shard index exceeds metadata bound");
        let mut bytes = vec![0; usize::try_from(length)?];
        io::read_exact(&file, 0, &mut bytes, length as usize, crate::IoOptions::default())
            .await
            .context("read shard index")?;
        let index = ShardIndex::parse(&bytes)?;
        let mut archive = SourceArchive::empty();
        archive.stats.index_bytes = length;
        let names: BTreeSet<_> = index.weight_map.values().collect();
        let mut ids = BTreeMap::new();
        for name in names {
            let resolved = resolve(name.clone())
                .await
                .with_context(|| format!("resolve shard {name}"))?;
            ids.insert(name, archive.sources.len());
            archive.add_file(&resolved, name.clone()).await?;
        }
        ensure!(
            index.weight_map.len() == archive.tensors.len(),
            "index and shard tensor inventories differ"
        );
        for (name, shard) in &index.weight_map {
            let tensor = archive.tensor(name)?;
            ensure!(
                Some(&tensor.shard) == ids.get(shard),
                "index assigns tensor {name} to the wrong shard"
            );
        }
        if let Some(size) = index.metadata.get("total_size") {
            let actual = archive
                .tensors
                .values()
                .try_fold(0u64, |n, t| n.checked_add(t.length as u64))
                .context("archive size overflow")?;
            ensure!(
                size.as_u64() == Some(actual),
                "index total_size differs from physical tensor bytes"
            );
        }
        archive.index_metadata = index.metadata;
        archive.read_metadata()?;
        Ok(archive)
    }
    async fn add_file(&mut self, path: &Path, name: String) -> Result<()> {
        let file = io::open(path)
            .await
            .with_context(|| format!("open shard {}", path.display()))?;
        let stat = file.metadata().await?;
        ensure!(stat.is_file, "shard is not a regular file");
        let mut length = vec![0u8; 8];
        io::read_exact(&file, 0, &mut length, 8, crate::IoOptions::default())
            .await
            .context("read safetensors header length")?;
        let length = header_length(&length, stat.length)?;
        let mut header = vec![0; length];
        io::read_exact(&file, 8, &mut header, length, crate::IoOptions::default())
            .await
            .context("read safetensors header")?;
        ensure!(
            file.metadata().await? == stat,
            "source generation changed while reading header"
        );
        self.add(
            &header,
            Source::File {
                file,
                length: stat.length,
                modified: stat.modified,
                failed: false,
            },
            name,
            stat.length,
        )
    }
    // Only an explicitly selected own-format consumer interprets a global schema.
    // Parse directly into the selected type so duplicate fields cannot be hidden by a JSON map.
    pub(crate) fn schema<T: DeserializeOwned + Serialize>(&self, key: &str) -> Result<T> {
        let index = self
            .index_metadata
            .get(key)
            .map(|v| v.as_str().context("Clumsy index schema must be a JSON string"))
            .transpose()?;
        let mut schemas = self
            .shards
            .iter()
            .filter_map(|s| s.metadata.get(key).map(String::as_str))
            .chain(index);
        let first = schemas.next().with_context(|| {
            format!("missing {key} schema; plain weights require caller-supplied model configuration")
        })?;
        let parse = |json: &str| serde_json::from_str::<T>(json).with_context(|| format!("parse {key} schema"));
        let value = parse(first)?;
        for json in schemas.filter(|&json| json != first) {
            ensure!(
                serde_json::to_value(&value)? == serde_json::to_value(parse(json)?)?,
                "conflicting shard schema {key}"
            );
        }
        Ok(value)
    }
    fn add(&mut self, header: &[u8], source: Source<'a>, name: String, length: u64) -> Result<()> {
        let metadata = parse_header(header)?;
        let header_bytes = 8 + header.len() as u64;
        ensure!(
            header_bytes.checked_add(metadata.data_len() as u64) == Some(length),
            "safetensors payload extent differs from file length"
        );
        let mut shard = SourceShard {
            name,
            length,
            header_bytes,
            metadata: BTreeMap::new(),
        };
        if let Some(values) = metadata.metadata() {
            shard.metadata = values.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        }
        for (name, info) in metadata.tensors() {
            ensure!(
                !self.tensors.contains_key(name.as_str()),
                "duplicate tensor across shards: {name}"
            );
            let offset = shard
                .header_bytes
                .checked_add(info.data_offsets.0 as u64)
                .context("file offset overflow")?;
            self.tensors.insert(
                name.into(),
                SourceTensor {
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    shard: self.sources.len(),
                    offset,
                    length: info.data_offsets.1 - info.data_offsets.0,
                },
            );
        }
        self.stats.header_bytes = self
            .stats
            .header_bytes
            .checked_add(shard.header_bytes)
            .context("header byte count overflow")?;
        self.sources.push(source);
        self.shards.push(shard);
        Ok(())
    }
    /// Move the selected tensors of `other`, under their destination names,
    /// along with the sources that hold them. Return the count. Both archives are
    /// unread, `other` holds plain dense safetensors, and a name this archive
    /// already has is an error. A schema of this archive does not declare the
    /// tensors; `SourceArchive::adopt` keeps it complete.
    pub(crate) fn take(&mut self, other: SourceArchive<'a>, mut selected: BTreeMap<Rc<str>, Rc<str>>) -> Result<usize> {
        ensure!(
            !other.is_gguf() && other.hf_fp8.is_none(),
            "tensors must come from plain dense safetensors"
        );
        if self.hf_fp8.is_some() {
            ensure!(
                !other.has_schema(MODEL_METADATA_KEY),
                "HF FP8 interpretation conflicts with native checkpoint metadata"
            );
        }
        ensure!(
            !self.io_prepared && !other.io_prepared && self.stats.requested_bytes == 0,
            "tensors move between archives before either is read"
        );
        let taken = other
            .tensors
            .into_iter()
            .filter_map(|(name, tensor)| Some((selected.remove(&name)?, tensor)))
            .collect::<Vec<_>>();
        let used = taken.iter().map(|(_, tensor)| tensor.shard).collect::<BTreeSet<_>>();
        let first = self.sources.len();
        // Checked before the first move, so a refusal leaves this archive whole.
        let mut names = BTreeSet::new();
        for (name, tensor) in &taken {
            if let Some(canonical) = self.metadata.bindings.get(name) {
                anyhow::bail!("ambiguous weight {name}: already bound to {canonical}");
            }
            ensure!(
                !self.tensors.contains_key(name) && names.insert(name.as_ref()),
                "duplicate tensor across sources: {name}"
            );
            // Existing FP8 pairs keep their shard indices. Appended tensors
            // must stay dense under the same interpretation of the inventory.
            if let Some(paired) = &self.hf_fp8 {
                paired.validate_dense_addition(name, tensor.dtype)?;
            }
        }
        let count = taken.len();
        self.native = Rc::default();
        for (name, tensor) in taken {
            let shard = first + used.range(..tensor.shard).count();
            self.tensors.insert(name, SourceTensor { shard, ..tensor });
        }
        for (index, (source, shard)) in other.sources.into_iter().zip(other.shards).enumerate() {
            if used.contains(&index) {
                self.stats.header_bytes = self
                    .stats
                    .header_bytes
                    .checked_add(shard.header_bytes)
                    .context("header byte count overflow")?;
                self.sources.push(source);
                self.shards.push(shard);
            }
        }
        Ok(count)
    }
    /// Whether a shard or the index stores the schema `key`.
    pub fn has_schema(&self, key: &str) -> bool {
        self.index_metadata.contains_key(key) || self.shards.iter().any(|shard| shard.metadata.contains_key(key))
    }
    /// View a parameter-only training snapshot as dense inference weights without
    /// reading or rewriting its payload. Optimizer gradient dtypes are irrelevant
    /// to inference; aliases, encodings and other state are not disposable.
    pub fn into_dense_parameters(mut self) -> Result<Self> {
        ensure!(!self.is_gguf(), "GGUF weights require their logical state schema");
        let key = crate::STATE_METADATA_KEY;
        if self.has_schema(key) {
            let inventory = self.saved_state()?;
            ensure!(
                inventory.metadata.is_empty()
                    && inventory.aliases.is_empty()
                    && inventory
                        .state
                        .iter()
                        .all(|s| s.role == crate::Role::Parameter && s.encoding.is_none() && s.policy.is_none()),
                "inference weight view requires plain dense parameters without aliases or additional state"
            );
            self.native = Rc::default();
            self.index_metadata.remove(key);
            for shard in &mut self.shards {
                shard.metadata.remove(key);
            }
        }
        Ok(self)
    }
    /// Replace the schema `key` in every place this archive stores it.
    pub(crate) fn replace_schema(&mut self, key: &str, schema: String) {
        self.native = Rc::default();
        if let Some(value) = self.index_metadata.get_mut(key) {
            *value = serde_json::Value::String(schema.clone());
        }
        for shard in &mut self.shards {
            if let Some(value) = shard.metadata.get_mut(key) {
                value.clone_from(&schema);
            }
        }
    }
    pub fn index_metadata(&self) -> &BTreeMap<String, serde_json::Value> {
        &self.index_metadata
    }
    /// Record `value` under `key` in the index metadata, where a loader finds
    /// what a component taken from another file needs beside its tensors.
    pub fn set_index_metadata(&mut self, key: impl Into<String>, value: serde_json::Value) {
        let key = key.into();
        if matches!(key.as_str(), crate::STATE_METADATA_KEY | MODEL_METADATA_KEY) {
            self.native = Rc::default();
        }
        self.index_metadata.insert(key, value);
    }
    pub fn tensors(&self) -> &BTreeMap<Rc<str>, SourceTensor> {
        &self.tensors
    }
    pub fn shards(&self) -> &[SourceShard] {
        &self.shards
    }
    /// Stable metadata for immutable file generations, without scanning weight
    /// payloads. This is a cache compatibility key, not a content attestation;
    /// the archive's immutable-source contract still applies.
    pub async fn file_generation_identity(&self) -> Result<serde_json::Value> {
        let mut files = Vec::new();
        for source in &self.sources {
            let Source::File {
                file, length, modified, ..
            } = source
            else {
                anyhow::bail!("persistent cache identity requires immutable file-backed weights")
            };
            io::check_generation(file, *length, *modified).await?;
            let owned = file.try_clone_std().await?;
            let identity = clumsy_runtime::run_blocking(move || -> std::io::Result<_> {
                let metadata = owned.metadata()?;
                let mut identity = serde_json::json!({"length": metadata.len(), "modified": metadata.modified().ok(),
                    "created": metadata.created().ok()});
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    identity["device"] = metadata.dev().into();
                    identity["inode"] = metadata.ino().into();
                    identity["changed"] = serde_json::json!([metadata.ctime(), metadata.ctime_nsec()]);
                }
                Ok(identity)
            })
            .await??;
            files.push(identity);
        }
        Ok(
            serde_json::json!({"files":files, "shards":self.shards, "tensors":self.tensors,
            "metadata":self.index_metadata, "gguf":self.is_gguf()}),
        )
    }
    pub fn stats(&self) -> ArchiveReadStats {
        self.stats
    }
    /// Check retained file metadata; callers must still keep source data immutable.
    pub async fn check_generation(&self) -> Result<()> {
        for source in &self.sources {
            if let Source::File {
                file, length, modified, ..
            } = source
            {
                io::check_generation(file, *length, *modified).await?;
            }
        }
        Ok(())
    }
    pub fn tensor(&self, name: &str) -> Result<&SourceTensor> {
        Ok(self.tensor_entry(name)?.1)
    }
    /// Resolve a model weight request to its canonical physical inventory key, without reading
    /// data. Safetensors uses exact names. Known GGUF text weights also accept HF names;
    /// the stored shape and encoding remain authoritative. Raw tensor and range APIs stay exact.
    pub fn weight_name(&self, name: &str) -> Result<&Rc<str>> {
        let key = weight_key(name, &self.metadata.bindings);
        Ok(self.tensor_entry(key)?.0)
    }
    pub(crate) fn tensor_entry(&self, name: &str) -> Result<(&Rc<str>, &SourceTensor)> {
        self.tensors
            .get_key_value(name)
            .with_context(|| format!("missing tensor {name}"))
    }
    /// Load one physical tensor, preserving its stored dtype and shape.
    /// Conversion is an explicit caller operation (`Tensor::to_dtype`); encoded
    /// weights are not inferred from raw bytes. Each call creates owned storage,
    /// so callers retain/share the returned handle for tied weights.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "archive.load_tensor"))]
    pub async fn load_tensor(&mut self, name: &str, device: &crate::Device) -> Result<crate::Tensor> {
        let info = self.tensor(name)?.clone();
        let dtype = info.tensor_dtype()?;
        from_le_bytes(self.bytes(name).await?, dtype, &info.shape, device).await
    }
    pub fn range(&self, name: &str) -> Result<SourceRange> {
        self.byte_range(name, 0..self.tensor(name)?.length)
    }
    /// Physical bytes only. This makes no claim of valid typed or encoded contents.
    pub fn byte_range(&self, name: &str, bytes: Range<usize>) -> Result<SourceRange> {
        let info = self.tensor(name)?;
        ensure!(
            bytes.start <= bytes.end && bytes.end <= info.length,
            "source byte range out of bounds: {name}"
        );
        let offset = info
            .offset
            .checked_add(bytes.start as u64)
            .context("file offset overflow")?;
        Ok(SourceRange {
            owner: self.owner.clone(),
            shard: info.shard,
            offset,
            length: bytes.end - bytes.start,
        })
    }
    /// A contiguous leading-axis slice of a caller-supplied logical descriptor.
    /// The full descriptor must agree with physical dtype/extent. Equal-size
    /// reshapes are not distinguishable from raw bytes; model inspection supplies
    /// the archive's canonical descriptor. Q8 slices must retain complete blocks.
    pub fn leading_range(&self, info: &StateInfo, rows: Range<usize>) -> Result<SourceRange> {
        validate_info(info, self.tensor(&info.name)?)?;
        let leading = *info.shape.first().context("a scalar has no leading axis")?;
        ensure!(
            rows.start <= rows.end && rows.end <= leading,
            "leading source range out of bounds"
        );
        if let Some(format) = info.encoding
            && format.header_bytes() != 0
        {
            ensure!(
                rows.start == 0 && rows.end == leading,
                "header-bearing encoded source requires complete tensor range"
            );
            return self.range(&info.name);
        }
        let row = info.shape[1..]
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(*d))
            .context("logical row extent overflow")?;
        let begin = rows.start.checked_mul(row).context("logical offset overflow")?;
        let end = rows.end.checked_mul(row).context("logical extent overflow")?;
        let (unit, bytes) = match info.encoding {
            Some(format) => (format.block_values(), format.block_bytes()),
            None => (1, info.dtype.size_in_bytes()),
        };
        ensure!(
            begin.is_multiple_of(unit) && end.is_multiple_of(unit),
            "source slice splits an encoded block"
        );
        let begin = (begin / unit).checked_mul(bytes).context("physical offset overflow")?;
        let end = (end / unit).checked_mul(bytes).context("physical extent overflow")?;
        self.byte_range(&info.name, begin..end)
    }
    /// Read exactly the checked interval into caller-owned host bytes. An error
    /// can leave a partial prefix in the destination; it must not be published.
    /// Runtime reads own the reusable scratch buffer until completion. Dropping a
    /// pending read never leaves I/O accessing the caller's borrowed destination.
    pub async fn read_range(&mut self, range: &SourceRange, destination: &mut [u8]) -> Result<()> {
        ensure!(
            Rc::ptr_eq(&self.owner, &range.owner),
            "range belongs to another source generation"
        );
        ensure!(
            destination.len() == range.length,
            "source/destination range length mismatch"
        );
        read_source(
            &mut self.sources[range.shard],
            range,
            io::Destination::Borrowed(destination, &mut self.scratch),
            &mut self.stats,
            self.io_options,
            &mut self.io_stats,
        )
        .await
    }
    /// Internal staging owners can lend their Vec slot, avoiding a second payload
    /// buffer. Cancellation empties the slot if the runtime still owns its buffer.
    pub(crate) async fn read_owned_range(&mut self, range: &SourceRange, destination: &mut Vec<u8>) -> Result<()> {
        self.read_owned_range_at(range, destination, 0).await
    }
    /// Preserve the full owned buffer while filling one packed destination range.
    pub(crate) async fn read_owned_range_at(
        &mut self,
        range: &SourceRange,
        destination: &mut Vec<u8>,
        offset: usize,
    ) -> Result<()> {
        ensure!(
            Rc::ptr_eq(&self.owner, &range.owner),
            "range belongs to another source generation"
        );
        let end = offset.checked_add(range.length).context("destination range overflow")?;
        ensure!(destination.len() >= end, "source/destination range length mismatch");
        read_source(
            &mut self.sources[range.shard],
            range,
            io::Destination::Owned(destination, offset..end),
            &mut self.stats,
            self.io_options,
            &mut self.io_stats,
        )
        .await
    }
    pub(crate) async fn bytes(&mut self, name: &str) -> Result<&[u8]> {
        let range = self.range(name)?;
        self.range_bytes(&range).await
    }
    pub(crate) async fn range_bytes(&mut self, range: &SourceRange) -> Result<&[u8]> {
        ensure!(
            Rc::ptr_eq(&self.owner, &range.owner),
            "range belongs to another source generation"
        );
        if let Source::Bytes(bytes) = &self.sources[range.shard] {
            self.stats.requested_bytes += range.length as u64;
            self.stats.payload_bytes += range.length as u64;
            self.io_stats
                .record(io::borrowed_report(self.io_options, range.length), false);
            return Ok(&bytes[range.offset as usize..range.offset as usize + range.length]);
        }
        self.resize_scratch(range.length)?;
        read_source(
            &mut self.sources[range.shard],
            range,
            io::Destination::Owned(&mut self.scratch, 0..range.length),
            &mut self.stats,
            self.io_options,
            &mut self.io_stats,
        )
        .await?;
        Ok(&self.scratch)
    }
    fn resize_scratch(&mut self, length: usize) -> Result<()> {
        if self.scratch.len() < length {
            self.scratch.try_reserve_exact(length - self.scratch.len())?;
        }
        self.scratch.resize(length, 0);
        Ok(())
    }
    /// Read and validate the logical state once, without reading tensor payloads.
    /// A retained view describes this generation even after the archive is edited.
    pub fn saved_state(&self) -> Result<Rc<SavedState>> {
        if let Some(saved) = self.native.state.get() {
            return Ok(saved.clone());
        }
        let Manifest { header, mut saved } = self.schema(crate::STATE_METADATA_KEY)?;
        let Header::FormatVersion(version) = header else {
            anyhow::bail!("expected a state schema, not a model")
        };
        ensure!(version == 1, "unsupported state format version {version}");
        validate_state(&mut saved.state, &mut saved.aliases, self)?;
        Ok(self.native.state.get_or_init(|| Rc::new(saved)).clone())
    }
    pub(super) fn model_manifest(&self) -> Result<(Rc<crate::ModelSpec>, Rc<SavedState>)> {
        if let Some(manifest) = self.native.model.get() {
            return Ok(manifest.clone());
        }
        let Manifest { header, mut saved } = self.schema(MODEL_METADATA_KEY)?;
        let Header::Model(model) = header else {
            anyhow::bail!("expected a model schema, not state alone")
        };
        model.check()?;
        validate_state(&mut saved.state, &mut saved.aliases, self)?;
        Ok(self
            .native
            .model
            .get_or_init(|| (Rc::from(model), Rc::new(saved)))
            .clone())
    }
}
fn header_length(bytes: &[u8], file_len: u64) -> Result<usize> {
    let length = u64::from_le_bytes(bytes.try_into()?);
    ensure!(
        length <= MAX_HEADER && length <= file_len.saturating_sub(8),
        "invalid safetensors header length"
    );
    Ok(usize::try_from(length)?)
}
fn parse_header(bytes: &[u8]) -> Result<Metadata> {
    ensure!(
        bytes.first() == Some(&b'{'),
        "safetensors header must begin with an object"
    );
    #[derive(Deserialize)]
    struct Strings(#[serde(deserialize_with = "unique_map")] BTreeMap<String, String>);
    struct Header;
    impl<'de> Visitor<'de> for Header {
        type Value = Metadata;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a safetensors header with unique keys")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Self::Value, A::Error> {
            let mut names = BTreeSet::new();
            let mut metadata = None;
            let mut tensors: Vec<(String, TensorInfo)> = Vec::new();
            while let Some(name) = map.next_key::<String>()? {
                if !names.insert(name.clone()) {
                    return Err(serde::de::Error::custom(format!("duplicate key {name}")));
                }
                if name == "__metadata__" {
                    metadata = Some(map.next_value::<Strings>()?.0.into_iter().collect());
                } else {
                    tensors.push((name, map.next_value()?));
                }
            }
            // Keep TensorInfo's direct field validation. An intermediate JSON
            // Value would silently discard duplicate nested fields.
            tensors.sort_by_key(|(_, info)| info.data_offsets);
            Metadata::new(metadata, tensors).map_err(serde::de::Error::custom)
        }
    }
    let mut parser = serde_json::Deserializer::from_slice(bytes);
    let metadata = (&mut parser).deserialize_map(Header)?;
    parser.end()?;
    Ok(metadata)
}

pub(crate) fn unique_map<'de, D: Deserializer<'de>, V: DeserializeOwned>(
    parser: D,
) -> std::result::Result<BTreeMap<String, V>, D::Error> {
    struct Unique<V>(std::marker::PhantomData<V>);
    impl<'de, V: DeserializeOwned> Visitor<'de> for Unique<V> {
        type Value = BTreeMap<String, V>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("an object with unique keys")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Self::Value, A::Error> {
            let mut values = BTreeMap::new();
            while let Some((key, value)) = map.next_entry::<String, V>()? {
                if values.insert(key.clone(), value).is_some() {
                    return Err(serde::de::Error::custom(format!("duplicate key {key}")));
                }
            }
            Ok(values)
        }
    }
    parser.deserialize_map(Unique(std::marker::PhantomData))
}
#[cfg_attr(feature = "fastrace", fastrace::trace(name = "archive.read"))]
async fn read_source(
    source: &mut Source<'_>,
    range: &SourceRange,
    destination: io::Destination<'_>,
    stats: &mut ArchiveReadStats,
    options: crate::IoOptions,
    io_stats: &mut SourceIoStats,
) -> Result<()> {
    stats.requested_bytes = stats
        .requested_bytes
        .checked_add(range.length as u64)
        .context("requested byte count overflow")?;
    let result = io::read(source, range, destination, options).await;
    let report = match &result {
        Ok(report) => *report,
        Err(error) => io::failure_report(error, options, range.length),
    };
    stats.payload_bytes = stats
        .payload_bytes
        .checked_add(report.completed_bytes)
        .context("payload byte count overflow")?;
    io_stats.record(report, result.is_err());
    result.map(|_| ())
}
fn validate_info(info: &StateInfo, view: &SourceTensor) -> Result<()> {
    if let Some(format) = info.encoding {
        ensure!(
            format.supports_decode(info.dtype) && info.role != crate::Role::Buffer,
            "encoded state requires a supported logical dtype and immutable role: {}",
            info.name
        );
        ensure!(
            view.dtype == safetensors::Dtype::U8 && view.shape == [format.bytes_for_shape(&info.shape)?],
            "encoded physical shape/dtype differs from schema for {}",
            info.name
        );
    } else {
        let (dtype, shape) = crate::checkpoint::file_layout(info.dtype, &info.shape)?;
        ensure!(
            view.dtype == dtype && view.shape == shape,
            "file dtype/shape differs from schema for {}",
            info.name
        );
    }
    Ok(())
}

pub(crate) fn validate_state(
    state: &mut [StateInfo],
    aliases: &mut crate::StateAliases,
    archive: &SourceArchive<'_>,
) -> Result<()> {
    let mut names = BTreeSet::new();
    for info in state.iter_mut() {
        crate::store::valid_name(&info.name)?;
        info.validate_gradient()?;
        if let Some(policy) = &info.policy {
            ensure!(
                info.role == crate::Role::Parameter,
                "only parameters have policies: {}",
                info.name
            );
            policy.validate(&info.shape)?;
        }
        if let Some(held) = &info.held {
            held.check(&info.shape)
                .with_context(|| format!("state {}", info.name))?;
        }
        let (name, view) = archive
            .tensors
            .get_key_value(info.name.as_ref())
            .with_context(|| format!("missing tensor {}", info.name))?;
        ensure!(names.insert(name.as_ref()), "duplicate state declaration {name}");
        validate_info(info, view)?;
        info.name = name.clone();
    }
    ensure!(
        archive.tensors.len() == names.len(),
        "checkpoint has undeclared tensor values"
    );
    for (alias, canonical) in aliases {
        crate::store::valid_name(alias)?;
        ensure!(
            !names.contains(alias.as_ref()) && names.contains(canonical.as_ref()),
            "invalid alias {alias} -> {canonical}"
        );
        *canonical = archive.tensor_entry(canonical)?.0.clone();
    }
    state.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(())
}
