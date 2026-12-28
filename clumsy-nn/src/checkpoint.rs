//! State-only checkpoints share the model's validated container and value codec.
use crate::model::archive::{
    SourceArchive,
    validate_state,
};
use crate::{
    DType,
    Device,
    LoadMode,
    Result,
    Role,
    StateInfo,
    Tensor,
    TensorMut,
    VarStore,
};
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_tensor::bytes::{
    from_le_bytes,
    read_le_bytes,
};
use safetensors::{
    Dtype,
    tensor::TensorView,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    path::Path,
    rc::Rc,
};

pub const STATE_METADATA_KEY: &str = "clumsy.state.v1";
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format_version: u32,
    state: Vec<StateInfo>,
    aliases: crate::StateAliases,
    metadata: BTreeMap<String, Rc<str>>,
    // Pre-correction groups are ignored, never installed or reserialized.
    #[serde(default, skip_serializing, rename = "groups")]
    _legacy_groups: serde::de::IgnoredAny,
}
impl Manifest {
    fn snapshot(store: &VarStore) -> Self {
        Self {
            format_version: 1,
            state: store.info(),
            aliases: store.aliases(),
            metadata: store.metadata().clone(),
            _legacy_groups: serde::de::IgnoredAny,
        }
    }
    fn read(archive: &SourceArchive<'_>) -> Result<Self> {
        let mut manifest: Self = archive.schema(STATE_METADATA_KEY)?;
        ensure!(
            manifest.format_version == 1,
            "unsupported state format version {}",
            manifest.format_version
        );
        validate_state(&mut manifest.state, &mut manifest.aliases, archive)?;
        Ok(manifest)
    }
}
pub(crate) fn immutable_schema(
    state: &[StateInfo],
    aliases: &crate::StateAliases,
    metadata: &BTreeMap<String, Rc<str>>,
) -> Result<String> {
    Ok(serde_json::to_string(&Manifest {
        format_version: 1,
        state: state.to_vec(),
        aliases: aliases.clone(),
        metadata: metadata.clone(),
        _legacy_groups: serde::de::IgnoredAny,
    })?)
}
impl<'a> SourceArchive<'a> {
    /// Add the tensors of `other` that `select` names, with the files that hold
    /// them, and return how many came: `select` returns the name a tensor takes
    /// in this archive, or `None` to leave it. `other` is a plain dense
    /// safetensors source, and a name this archive already has is an error.
    /// If the target has a state schema, extend its in-memory view with dense
    /// parameters of their stored dtype. Its encodings, aliases and metadata
    /// stay intact; neither file is rewritten. A paired HF FP8 target keeps
    /// its weight/scale ranges; adopted tensors must remain dense.
    pub fn adopt(&mut self, other: SourceArchive<'a>, select: impl Fn(&Rc<str>) -> Option<Rc<str>>) -> Result<usize> {
        ensure!(
            !other.has_schema(STATE_METADATA_KEY),
            "tensors come from plain dense safetensors, not a state checkpoint"
        );
        let selected: BTreeMap<_, _> = other
            .tensors()
            .keys()
            .filter_map(|name| Some((name.clone(), select(name)?)))
            .collect();
        // The schema is complete before a tensor moves, so a refusal leaves
        // this archive as it was.
        let schema = if self.has_schema(STATE_METADATA_KEY) {
            let mut manifest = Manifest::read(self)?;
            for (source, name) in &selected {
                crate::store::valid_name(name)?;
                ensure!(
                    !manifest.aliases.contains_key(name.as_ref()),
                    "tensor conflicts with target alias: {name}"
                );
                let tensor = &other.tensors()[source];
                manifest.state.push(StateInfo {
                    name: name.clone(),
                    role: crate::Role::Parameter,
                    dtype: tensor.tensor_dtype()?,
                    encoding: None,
                    shape: tensor.shape.clone(),
                    policy: None,
                    gradient_dtype: None,
                    held: None,
                });
            }
            Some(immutable_schema(
                &manifest.state,
                &manifest.aliases,
                &manifest.metadata,
            )?)
        } else {
            None
        };
        let count = self.take(other, selected)?;
        if let Some(schema) = schema {
            self.replace_schema(STATE_METADATA_KEY, schema);
        }
        Ok(count)
    }
}
impl SourceArchive<'_> {
    /// Read opaque host metadata through the validated native state schema.
    /// This reads no tensor payload; the metadata's consumer owns its interpretation.
    pub fn state_metadata(&self) -> Result<BTreeMap<String, Rc<str>>> {
        Ok(Manifest::read(self)?.metadata)
    }
    /// Inspect the validated native state schema without reading tensor payloads.
    /// Groups and placement remain caller-owned; this does not materialize state.
    pub fn inspect_state(&self) -> Result<crate::PlacementInventory> {
        let manifest = Manifest::read(self)?;
        let mut report = self.inspect()?;
        report.state = manifest.state;
        report.aliases = manifest.aliases;
        Ok(report)
    }
}
impl crate::Placement {
    /// Load dense safetensors or a native state checkpoint through the same
    /// placement owner. Native metadata selects representation and aliases, never
    /// devices or residency; validation reads no tensor payload.
    pub fn from_archive(source: SourceArchive<'static>, owners: Vec<crate::PlacementOwner>) -> Result<Self> {
        if source.has_schema(STATE_METADATA_KEY) {
            let manifest = Manifest::read(&source)?;
            Self::with_state(source, manifest.state, manifest.aliases, owners)
        } else {
            Self::new(source, owners)
        }
    }
}
/// The state an archive was saved from: its values in their order, its aliases, and its
/// host metadata.
pub(crate) struct SavedState {
    pub(crate) state: Vec<StateInfo>,
    pub(crate) aliases: crate::StateAliases,
    pub(crate) metadata: BTreeMap<String, Rc<str>>,
}
/// The state `archive` says it was saved from, checked against what the archive holds.
pub(crate) fn saved_state(archive: &SourceArchive<'_>) -> Result<SavedState> {
    let Manifest {
        state,
        aliases,
        metadata,
        ..
    } = Manifest::read(archive)?;
    Ok(SavedState {
        state,
        aliases,
        metadata,
    })
}
/// The hash a checkpoint keeps of the bytes of a value: XXH3 of 128 bits, which `xxhsum`
/// calls XXH128, in its canonical byte order. It costs a small part of what copying the
/// bytes does.
///
/// It tells a value that decayed where it was kept, or that is not the copy another holds.
/// It is not a cryptographic hash: bytes can be made to collide on purpose.
pub(crate) fn value_hash(bytes: &[u8]) -> [u8; 16] {
    twox_hash::XxHash3_128::oneshot(bytes).to_be_bytes()
}
/// The values of a store, read once: what [`VarStore::to_safetensors`] writes, before it is
/// written.
pub(crate) struct Snapshot {
    header: std::collections::HashMap<String, String>,
    data: Vec<NamedBytes>,
}
impl Snapshot {
    /// The [hash](value_hash) of the bytes of each value, by its name, in the order of the
    /// store.
    pub(crate) fn hashes(&self) -> Vec<(Rc<str>, [u8; 16])> {
        let hash = |value: &NamedBytes| (value.name.clone(), value_hash(&value.bytes));
        self.data.iter().map(hash).collect()
    }
    /// Put one more entry in the header of the file.
    pub(crate) fn describe(&mut self, key: &str, value: String) {
        self.header.insert(key.to_owned(), value);
    }
    /// The buffers the values were read into, for a snapshot that was only hashed.
    pub(crate) fn into_buffers(self) -> impl Iterator<Item = Vec<u8>> {
        self.data.into_iter().map(|value| value.bytes)
    }
    /// The values and the header, free of the store they were read from, for the thread that
    /// writes the file.
    pub(crate) fn into_staged(self) -> Staged {
        let value = |value: NamedBytes| ((*value.name).into(), value.dtype, value.shape, value.bytes);
        Staged {
            header: self.header,
            values: self.data.into_iter().map(value).collect(),
        }
    }
}
/// The buffers that held the values of a checkpoint, for the next one to be read into. A
/// card fills memory that was used before at the rate of its link; new memory has to be
/// given its frames first, which takes longer than the card does.
#[derive(Default)]
pub(crate) struct Room {
    buffers: Vec<Vec<u8>>,
    /// How many of them, from the front, were held before the reading under way began.
    before: usize,
}
impl Room {
    /// The smallest buffer that holds `bytes`, or a new one when none does.
    fn lend(&mut self, bytes: usize) -> Vec<u8> {
        let fits = (self.buffers.iter().enumerate()).filter(|(_, buffer)| buffer.capacity() >= bytes);
        let Some((at, _)) = fits.min_by_key(|(_, buffer)| buffer.capacity()) else {
            return Vec::new();
        };
        self.before -= usize::from(at < self.before);
        self.buffers.remove(at)
    }
    /// Begin the reading of a checkpoint.
    pub(crate) fn begin(&mut self) {
        self.before = self.buffers.len();
    }
    /// End the reading of a checkpoint: the buffers it found here and did not take are
    /// released, so that no more is held than one checkpoint reads.
    pub(crate) fn end(&mut self) {
        self.buffers.drain(..core::mem::take(&mut self.before));
    }
    /// Hold `read` as well, the buffers of values that are needed no more.
    pub(crate) fn keep(&mut self, read: impl IntoIterator<Item = Vec<u8>>) {
        self.buffers.extend(read);
    }
}
/// A file of values that was read and is not yet written.
pub(crate) struct Staged {
    header: std::collections::HashMap<String, String>,
    values: Box<[(Box<str>, Dtype, Vec<usize>, Vec<u8>)]>,
}
impl Staged {
    /// The buffers the values were read into, for a file that is written.
    pub(crate) fn into_buffers(self) -> impl Iterator<Item = Vec<u8>> {
        self.values.into_vec().into_iter().map(|(.., bytes)| bytes)
    }
    /// Write the file at `path` a value at a time, so that no second copy of it is in memory. A
    /// file that is there is replaced, and nothing is synced.
    pub(crate) fn write(&self, path: &std::path::Path) -> Result<()> {
        let views = (self.values.iter())
            .map(|(name, dtype, shape, bytes)| Ok((&**name, TensorView::new(*dtype, shape.clone(), bytes)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(safetensors::serialize_to_file(views, Some(self.header.clone()), path)?)
    }
}
impl VarStore {
    /// Read every value once, with the header [`to_safetensors`](Self::to_safetensors)
    /// writes, into the buffers `room` has for them.
    pub(crate) async fn snapshot(&self, room: &mut Room) -> Result<Snapshot> {
        Ok(Snapshot {
            header: self.safetensors_metadata(STATE_METADATA_KEY, &Manifest::snapshot(self))?,
            data: snapshot_values(self, room).await?,
        })
    }
    pub(crate) fn safetensors_metadata(
        &self,
        key: &str,
        manifest: &impl Serialize,
    ) -> Result<std::collections::HashMap<String, String>> {
        let mut header = std::collections::HashMap::from([(key.to_owned(), serde_json::to_string(manifest)?)]);
        if let Some(encoded) = self.archive_metadata().encode(&self.metadata())? {
            header.insert(crate::ArchiveMetadata::KEY.into(), encoded);
        }
        Ok(header)
    }

    /// Snapshot named parameters/buffers/constants and host metadata without a
    /// forward recipe. A separate optimizer store saves only its own state.
    pub async fn to_safetensors(&self) -> Result<Vec<u8>> {
        let metadata = self.safetensors_metadata(STATE_METADATA_KEY, &Manifest::snapshot(self))?;
        let data = snapshot_values(self, &mut Room::default()).await?;
        Ok(safetensors::serialize(views(&data)?, Some(metadata))?)
    }
    /// Save a complete state snapshot through safetensors' same-directory
    /// temporary-file replacement. Readers holding the old file keep its values;
    /// failure before replacement leaves the destination intact. This snapshots
    /// all selected values in host memory and does not promise crash durability.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "checkpoint.save"))]
    pub async fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let metadata = self.safetensors_metadata(STATE_METADATA_KEY, &Manifest::snapshot(self))?;
        let data = snapshot_values(self, &mut Room::default()).await?;
        safetensors::serialize_to_file(views(&data)?, Some(metadata), path.as_ref()).context("save state safetensors")
    }
    /// Materialize a single-file or sharded state source with its Clumsy schema.
    pub async fn from_archive(archive: SourceArchive<'_>, device: Device, mode: LoadMode) -> Result<Self> {
        let manifest = Manifest::read(&archive)?;
        materialize(
            &manifest.state,
            &manifest.aliases,
            manifest.metadata,
            archive,
            device,
            mode,
        )
        .await
    }
    pub async fn from_safetensors(bytes: &[u8], device: Device, mode: LoadMode) -> Result<Self> {
        let archive = SourceArchive::from_bytes(bytes)?;
        let manifest = Manifest::read(&archive)?;
        materialize(
            &manifest.state,
            &manifest.aliases,
            manifest.metadata,
            archive,
            device,
            mode,
        )
        .await
    }
    /// Safe file loading stages at most one tensor's payload at a time.
    pub async fn load(path: impl AsRef<Path>, device: Device, mode: LoadMode) -> Result<Self> {
        let archive = SourceArchive::open(path.as_ref()).await?;
        let manifest = Manifest::read(&archive)?;
        materialize(
            &manifest.state,
            &manifest.aliases,
            manifest.metadata,
            archive,
            device,
            mode,
        )
        .await
    }
    /// Preflight complete schema/aliases/constants, then restore existing owners.
    /// Metadata is opaque here; its typed consumer validates it before use.
    /// Backend failures may leave partial values; there is no rollback buffer.
    pub async fn restore_safetensors(&self, bytes: &[u8]) -> Result<()> {
        let archive = SourceArchive::from_bytes(bytes)?;
        let manifest = Manifest::read(&archive)?;
        restore(self, &manifest.state, &manifest.aliases, manifest.metadata, archive).await
    }
    pub async fn restore(&self, path: impl AsRef<Path>) -> Result<()> {
        let archive = SourceArchive::open(path.as_ref()).await?;
        let manifest = Manifest::read(&archive)?;
        restore(self, &manifest.state, &manifest.aliases, manifest.metadata, archive).await
    }
}

pub(crate) async fn materialize(
    state: &[StateInfo],
    aliases: &crate::StateAliases,
    metadata: BTreeMap<String, Rc<str>>,
    tensors: SourceArchive<'_>,
    device: Device,
    mode: LoadMode,
) -> Result<VarStore> {
    materialize_selected(state, aliases, metadata, tensors, device, mode, None).await
}
pub(crate) async fn materialize_selected(
    state: &[StateInfo],
    aliases: &crate::StateAliases,
    metadata: BTreeMap<String, Rc<str>>,
    mut tensors: SourceArchive<'_>,
    device: Device,
    mode: LoadMode,
    tracked: Option<&BTreeSet<&str>>,
) -> Result<VarStore> {
    if let Some(names) = tracked {
        for &name in names {
            ensure!(
                state
                    .iter()
                    .any(|info| info.name.as_ref() == name && info.role == Role::Parameter),
                "tracked state must be a canonical parameter: {name}"
            );
        }
    }
    ensure!(
        mode == LoadMode::Inference || state.iter().all(|info| info.encoding.is_none()),
        "encoded checkpoint training is not implemented; load for inference"
    );
    let store = match mode {
        LoadMode::Inference => VarStore::new(),
        LoadMode::Training => VarStore::for_training()?,
    };
    for info in state {
        if let Some(format) = info.encoding {
            let value =
                clumsy_tensor::quantized::from_encoded_format(format, tensors.bytes(&info.name).await?, &device)
                    .await?
                    .reshape(&info.shape)?
                    .with_dequant_dtype(info.dtype)?;
            let entry = match info.role {
                Role::Parameter => crate::store::Entry::EncodedParameter(value),
                Role::Constant => crate::store::Entry::Constant(value),
                Role::Buffer => bail!("encoded mutable buffers are not implemented"),
            };
            store.insert_state(info, entry, false)?;
            continue;
        }
        let value =
            TensorMut::from_le_bytes(tensors.bytes(&info.name).await?, info.dtype, &info.shape, &device).await?;
        let entry = match info.role {
            Role::Constant => crate::store::Entry::Constant(value.into_tensor()),
            Role::Parameter => crate::store::Entry::Parameter(value),
            Role::Buffer => crate::store::Entry::Buffer(value),
        };
        let track = mode == LoadMode::Training
            && info.role == Role::Parameter
            && tracked.is_none_or(|names| names.contains(info.name.as_ref()));
        store.insert_state(info, entry, track)?;
    }
    for (alias, canonical) in aliases {
        store.alias(alias.clone(), canonical)?;
    }
    store.restore_metadata(metadata, tensors.metadata())?;
    Ok(store.into_existing())
}
pub(crate) async fn restore(
    store: &VarStore,
    state: &[StateInfo],
    aliases: &crate::StateAliases,
    metadata: BTreeMap<String, Rc<str>>,
    mut tensors: SourceArchive<'_>,
) -> Result<()> {
    same_state(store, state, aliases)?;
    write_values(store, &mut tensors).await?;
    store.restore_metadata(metadata, tensors.metadata())
}
/// Whether `state` and `aliases`, as they were saved, are those of `store`: the same values
/// in the same order, each with the same role, element type, policy and gradient
/// declaration, what it holds of its value, and the same aliases.
fn same_state(store: &VarStore, state: &[StateInfo], aliases: &crate::StateAliases) -> Result<()> {
    let mut current = store.info();
    // Older archives leave policies undeclared. Retain declarations supplied by
    // current constructors; explicit saved declarations still have to match.
    for (saved, live) in state.iter().zip(&mut current) {
        if saved.policy.is_none() {
            live.policy = None;
        }
    }
    ensure!(state == current, "restore state schema mismatch");
    ensure!(*aliases == store.aliases(), "restore parameter alias mismatch");
    Ok(())
}
/// Where the bytes of saved values come from, by name, in the layout of the store's tensors.
pub(crate) trait SavedValues {
    async fn saved(&mut self, name: &str) -> Result<&[u8]>;
}
impl SavedValues for SourceArchive<'_> {
    async fn saved(&mut self, name: &str) -> Result<&[u8]> {
        self.bytes(name).await
    }
}
/// Replace every value `store` may write with its saved bytes, once every value it may not
/// write is seen to equal them. Backend failures may leave partial values.
pub(crate) async fn write_values(store: &VarStore, tensors: &mut impl SavedValues) -> Result<()> {
    store.check_writable()?;
    let entries = store.entries();
    for (name, entry) in &entries {
        if entry.role() == Role::Constant
            || entry.tensor().quantization().is_some()
            || entry.tensor().storage().is_read_only()
        {
            ensure!(
                state_bytes(entry.tensor(), &mut Room::default()).await? == tensors.saved(name).await?,
                "restore would replace immutable state {name}"
            );
        }
    }
    for (name, entry) in entries {
        if entry.role() == Role::Constant
            || entry.tensor().quantization().is_some()
            || entry.tensor().storage().is_read_only()
        {
            continue;
        }
        let shape: Vec<_> = entry.tensor().layout().dims().collect();
        let value = from_le_bytes(
            tensors.saved(&name).await?,
            entry.tensor().dtype(),
            &shape,
            &entry.tensor().device().to_owned(),
        )
        .await?;
        store.set(&name, &value).await?;
    }
    Ok(())
}

pub(crate) async fn snapshot_values(store: &VarStore, room: &mut Room) -> Result<Vec<NamedBytes>> {
    let entries = store.entries();
    let mut data = Vec::with_capacity(entries.len());
    for (name, entry) in entries {
        data.push(NamedBytes::read(name, entry.tensor(), room).await?);
    }
    Ok(data)
}

/// Write named dense tensors in logical order without a Clumsy manifest.
/// Only dtypes directly representable in safetensors are accepted. Like
/// [`VarStore::save`], this snapshots all values on the host before replacing the file.
pub async fn save_plain_safetensors(
    path: impl AsRef<Path>,
    tensors: impl IntoIterator<Item = (impl Into<Rc<str>>, Tensor)>,
) -> Result<()> {
    let mut names = BTreeSet::new();
    let mut data = Vec::new();
    let mut room = Room::default();
    for (name, tensor) in tensors {
        let name = name.into();
        ensure!(
            name.as_ref() != "__metadata__" && names.insert(name.clone()),
            "reserved or duplicate tensor name: {name}"
        );
        ensure!(
            tensor.quantization().is_none(),
            "encoded tensor requires a manifest: {name}"
        );
        file_dtype(tensor.dtype())?;
        data.push(NamedBytes::read(name, &tensor, &mut room).await?);
    }
    safetensors::serialize_to_file(views(&data)?, None, path.as_ref()).context("save plain safetensors")
}

impl NamedBytes {
    pub(crate) async fn read(name: Rc<str>, tensor: &Tensor, room: &mut Room) -> Result<Self> {
        let bytes = state_bytes(tensor, room).await?;
        let (dtype, shape) = if let Some(format) = tensor.quantization() {
            let shape: Vec<_> = tensor.layout().dims().collect();
            ensure!(
                format.bytes_for_shape(&shape)? == bytes.len(),
                "encoded state has incompatible row layout: {name}"
            );
            (Dtype::U8, vec![bytes.len()])
        } else {
            file_layout(tensor.dtype(), &tensor.layout().dims().collect::<Vec<_>>())?
        };
        Ok(Self {
            name,
            dtype,
            shape,
            bytes,
        })
    }
}
/// The bytes a file keeps of `tensor`. Those of a dense value are read into a buffer of
/// `room`.
async fn state_bytes(tensor: &Tensor, room: &mut Room) -> Result<Vec<u8>> {
    if tensor.quantization().is_some() {
        clumsy_tensor::quantized::encoded_bytes(tensor).await
    } else {
        let bytes = tensor.numel().saturating_mul(tensor.dtype().size_in_bytes());
        read_le_bytes(tensor, room.lend(bytes)).await
    }
}
pub(crate) struct NamedBytes {
    name: Rc<str>,
    dtype: Dtype,
    shape: Vec<usize>,
    pub(crate) bytes: Vec<u8>,
}
pub(crate) fn views(data: &[NamedBytes]) -> Result<Vec<(&str, TensorView<'_>)>> {
    data.iter()
        .map(|value| {
            Ok((
                value.name.as_ref(),
                TensorView::new(value.dtype, value.shape.clone(), &value.bytes)?,
            ))
        })
        .collect()
}
/// Portable primitive component layout; the manifest retains the logical type.
pub(crate) fn file_layout(dtype: DType, shape: &[usize]) -> Result<(Dtype, Vec<usize>)> {
    let layout = clumsy_tensor::DynLayout::contiguous(shape)?;
    dtype
        .storage_bytes(layout.numel())
        .filter(|&n| n <= isize::MAX as usize)
        .context("invalid checkpoint dtype/extent")?;
    let mut shape = shape.to_vec();
    let physical = match dtype {
        DType::FloatExpansion32 { limbs } => {
            shape.push(limbs.get() as usize);
            Dtype::F32
        }
        DType::FloatExpansion64 { limbs } => {
            shape.push(limbs.get() as usize);
            Dtype::F64
        }
        DType::BigDecimal { limbs } => {
            shape.push(
                (limbs.get() as usize)
                    .checked_add(1)
                    .context("decimal component count overflow")?,
            );
            Dtype::U32
        }
        // Safetensors has no 24-bit integer; keep the three little-endian bytes as components.
        DType::U24 => {
            shape.push(3);
            Dtype::U8
        }
        _ => file_dtype(dtype)?,
    };
    Ok((physical, shape))
}
pub(crate) fn file_dtype(dtype: DType) -> Result<Dtype> {
    Ok(match dtype {
        DType::U8 => Dtype::U8,
        DType::I8 => Dtype::I8,
        DType::U16 => Dtype::U16,
        DType::I16 => Dtype::I16,
        DType::U32 => Dtype::U32,
        DType::I32 => Dtype::I32,
        DType::U64 => Dtype::U64,
        DType::I64 => Dtype::I64,
        DType::F32 => Dtype::F32,
        DType::F64 => Dtype::F64,
        DType::F16 => Dtype::F16,
        DType::BF16 => Dtype::BF16,
        DType::F8E4M3FN => Dtype::F8_E4M3,
        DType::F8E5M2 => Dtype::F8_E5M2,
        DType::F8E8M0FNU => Dtype::F8_E8M0,
        DType::F4E2M1FN => {
            bail!("unsupported checkpoint dtype {dtype:?}; padded FP4 requires explicit packing")
        }
        dtype => bail!("unsupported checkpoint dtype {dtype:?}"),
    })
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroU32;
    #[test]
    fn a_room_lends_the_smallest_buffer_and_releases_what_a_reading_left() {
        let held = [64, 16, 32].map(Vec::<u8>::with_capacity);
        let [_, _, middle] = held.each_ref().map(|buffer| buffer.as_ptr());
        let mut room = super::Room::default();
        room.keep(held);
        room.begin();
        let fits = room.lend(20);
        assert_eq!(fits.as_ptr(), middle);
        assert_eq!(room.lend(100).capacity(), 0);
        // What is kept while a checkpoint is read is there for its next value, and after it.
        let hashed = Vec::with_capacity(8);
        let again = hashed.as_ptr();
        room.keep([hashed]);
        let lent = room.lend(8);
        assert_eq!(lent.as_ptr(), again);
        room.keep([lent]);
        room.end();
        // The buffers of 64 and of 16 bytes were found and not taken.
        let left = room.lend(1);
        assert_eq!(left.as_ptr(), again);
        assert_eq!(room.lend(1).capacity(), 0);
    }
    #[test]
    fn safetensors_rejects_composite_descriptors() {
        for dtype in [
            super::DType::FloatExpansion32 {
                limbs: NonZeroU32::new(3).unwrap(),
            },
            super::DType::FloatExpansion64 {
                limbs: NonZeroU32::new(3).unwrap(),
            },
            super::DType::BigInteger {
                limbs: NonZeroU32::new(8).unwrap(),
            },
        ] {
            assert!(super::file_dtype(dtype).is_err());
        }
    }
}
