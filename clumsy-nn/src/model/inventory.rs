//! Explicitly exported planning inputs, never installed from checkpoint headers.
use crate::{
    ArchiveReadStats,
    Model,
    ModelSpec,
    ResidencyGroup,
    Result,
    SourceArchive,
    SourceShard,
    SourceTensor,
    StateInfo,
};
use anyhow::{
    Context,
    ensure,
};
use serde::Serialize;
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    io::Write,
    path::Path,
    rc::Rc,
};

/// Raw source inventory with optional, explicitly supplied construction metadata.
/// No inspection runs constructors or selects devices. Groups are external only.
#[derive(Clone, Debug, Serialize)]
pub struct PlacementInventory {
    pub format: &'static str,
    pub model: Option<ModelSpec>,
    pub state: Vec<StateInfo>,
    pub aliases: crate::StateAliases,
    pub groups: Option<Vec<ResidencyGroup>>,
    pub group_bytes: BTreeMap<Rc<str>, u64>,
    pub unique_group_bytes: u64,
    pub physical_bytes: u64,
    pub ungrouped: Box<[Rc<str>]>,
    pub shards: Vec<SourceShard>,
    pub tensors: BTreeMap<Rc<str>, SourceTensor>,
    #[serde(serialize_with = "inventory_reads")]
    pub reads: ArchiveReadStats,
}
// The versioned inventory records byte counts, not runtime provider diagnostics.
fn inventory_reads<S: serde::Serializer>(
    reads: &ArchiveReadStats,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    use serde::ser::SerializeStruct;
    let mut counts = serializer.serialize_struct("ArchiveReadStats", 4)?;
    counts.serialize_field("header_bytes", &reads.header_bytes)?;
    counts.serialize_field("index_bytes", &reads.index_bytes)?;
    counts.serialize_field("requested_bytes", &reads.requested_bytes)?;
    counts.serialize_field("payload_bytes", &reads.payload_bytes)?;
    counts.end()
}
impl PlacementInventory {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
    /// Explicit report export. Never overwrite an existing report or source file.
    pub async fn write_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let json = self.to_json()?;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .context("create placement inventory report")?;
        file.write_all(json.as_bytes())?;
        file.write_all(b"\n")?;
        Ok(())
    }
    /// Attach completed constructor declarations or explicitly read external data.
    /// Raw sources validate physical names; a selected model schema also checks roles.
    /// This changes only this report, never the checkpoint or live execution policy.
    pub fn with_groups(mut self, mut groups: Vec<ResidencyGroup>) -> Result<Self> {
        if self.model.is_some() {
            crate::groups::validate_groups(&mut groups, &self.state)?;
        }
        let mut ids = BTreeSet::new();
        let mut members = BTreeSet::new();
        let mut group_bytes = BTreeMap::new();
        for group in &mut groups {
            ensure!(
                !group.kind.is_empty() && ids.insert(group.id.clone()),
                "invalid or duplicate residency group {:?}",
                group.id
            );
            group.members.sort();
            ensure!(
                group.members.windows(2).all(|w| w[0] != w[1]),
                "duplicate member in group {:?}",
                group.id
            );
            let mut bytes = 0u64;
            for member in &group.members {
                let tensor = self
                    .tensors
                    .get(member)
                    .with_context(|| format!("unknown canonical group member {member}"))?;
                bytes = bytes
                    .checked_add(tensor.length as u64)
                    .context("group byte count overflow")?;
                members.insert(member.as_ref());
            }
            group_bytes.insert(group.id.clone(), bytes);
        }
        self.unique_group_bytes = members
            .iter()
            .try_fold(0u64, |n, name| n.checked_add(self.tensors[*name].length as u64))
            .context("unique group byte count overflow")?;
        self.ungrouped = self
            .tensors
            .keys()
            .filter(|name| !members.contains(name.as_ref()))
            .cloned()
            .collect();
        groups.sort_by(|a, b| a.id.cmp(&b.id));
        self.groups = Some(groups);
        self.group_bytes = group_bytes;
        Ok(self)
    }
    /// Logical descriptor, available after explicit state or model inspection.
    /// A raw U8 payload never implicitly acquires Q8 interpretation or alias rules.
    pub fn state_info(&self, name: &str) -> Result<&StateInfo> {
        crate::checkpoint::lookup(&self.state, &self.aliases, name)
    }
}
impl SourceArchive<'_> {
    /// Physical header-only inventory for any valid safetensors source. Opaque
    /// metadata (including Clumsy schemas) is not interpreted. No sidecars are read.
    pub fn inspect(&self) -> Result<PlacementInventory> {
        let physical_bytes = self
            .tensors()
            .values()
            .try_fold(0u64, |n, t| n.checked_add(t.length as u64))
            .context("archive byte count overflow")?;
        Ok(PlacementInventory {
            format: "clumsy.placement-inventory.v1",
            model: None,
            state: Vec::new(),
            aliases: BTreeMap::new(),
            groups: None,
            group_bytes: BTreeMap::new(),
            unique_group_bytes: 0,
            physical_bytes,
            ungrouped: self.tensors().keys().cloned().collect(),
            shards: self.shards().to_vec(),
            tensors: self.tensors().clone(),
            reads: self.stats(),
        })
    }
    /// Opt into the portable Clumsy recipe/representation schema. Numerical
    /// payload validation still requires loading.
    pub fn inspect_model(&self) -> Result<PlacementInventory> {
        let (model, saved) = self.model_manifest()?;
        let mut report = self.report(&saved)?;
        report.model = Some((*model).clone());
        Ok(report)
    }
    /// Include the validated state schema in a physical inventory report.
    /// Use [`Self::saved_state`] for logical lookups alone.
    pub fn inspect_state(&self) -> Result<PlacementInventory> {
        self.report(self.saved_state()?.as_ref())
    }
    fn report(&self, saved: &crate::SavedState) -> Result<PlacementInventory> {
        let mut report = self.inspect()?;
        report.state = saved.state.to_vec();
        report.aliases = saved.aliases.clone();
        Ok(report)
    }
}
impl Model {
    /// Physical header-only inventory, also usable for plain third-party weights.
    /// It does not discover a recipe, read placement files or run constructors.
    pub async fn inspect(path: impl AsRef<Path>) -> Result<PlacementInventory> {
        SourceArchive::open(path).await?.inspect()
    }
}
