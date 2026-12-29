//! Construction-time logical store and protected resident/group preparation.
//! Immutable streamed replicas use completion-safe byte admission and local LRU.
use crate::model::archive::ValueSource;
use crate::{
    ArchiveReadStats,
    Backend,
    DType,
    Device,
    Initialization,
    Request,
    ResidencyGroup,
    ResidencyGroups,
    Result,
    Role,
    SourceArchive,
    SourceRange,
    StateInfo,
    Tensor,
    VarBuilder,
};
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_tensor::DynLayout;
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;
use serde::Serialize;
use std::{
    cell::RefCell,
    collections::{
        BTreeMap,
        BTreeSet,
    },
    fmt,
    rc::Rc,
};
mod blocks;
mod cache;
mod streaming;
pub(crate) use cache::AdmissionBlocked;
pub use streaming::{
    ExecutionCluster,
    GroupLoader,
    ResolvedCluster,
    StreamingPlan,
    StreamingReport,
    StreamingUnit,
};
mod loading;
mod lora;
mod resource;
pub use loading::{
    LoadOptions,
    LoadingStats,
    PreparedGroup,
    WeightLoader,
};
mod export;
mod regions;
pub use cache::{
    CacheEntry,
    CacheStats,
    ResidencyState,
};
pub use export::{
    EncodingPolicy,
    ExportCancelled,
    ExportControl,
    ExportDecision,
    ExportObserver,
    ExportOptions,
    ExportPlan,
    ExportReport,
    ExportRequest,
    ExportStage,
    ExportStatus,
    ExportTensorPlan,
    MergedWeight,
    QatExport,
};
#[cfg(test)]
mod memory_tests;
mod profile;
mod training;
mod weight;
pub use lora::PointwiseLora;
pub use profile::{
    PlacementFormat,
    PlacementOwner,
    PlacementProfile,
    PlacementRule,
    PlacementSelector,
    Residency,
    ResolvedBlock,
    ResolvedGroup,
    ResolvedPlacement,
    WeightBlocks,
};
pub use weight::{
    Weight,
    WeightLease,
};

/// A local logical-weight store used as the VarBuilder backend. Construction and
/// resolution read no numerical payload. All operations use caller-owned devices.
#[derive(Clone)]
pub struct Placement {
    inner: Rc<Inner>,
}
struct Inner {
    owners: Vec<PlacementOwner>,
    groups: ResidencyGroups,
    runtime: RefCell<Runtime>,
    lora: RefCell<Option<lora::Declarations>>,
}
struct Runtime {
    qat: Option<crate::model::archive::qat::Layout>,
    /// Destination encoding for selected dense weights; never changes their source schema.
    dense_qat_format: Option<clumsy_compute::encoding::QuantizedFormat>,
    // Training requests use Linear scopes. Declarations consume them and record
    // canonical archive names in the persisted QAT layout.
    pending_qat_scopes: Option<BTreeSet<Box<str>>>,
    source: SourceArchive<'static>,
    // An archive-derived default covers all declared weights, including newly
    // initialized factors. Caller-supplied ceilings are never expanded.
    source_sized_owners: Vec<bool>,
    schema: Option<Rc<crate::SavedState>>,
    regions: BTreeMap<Rc<str>, (StateInfo, SourceRange)>,
    presence: BTreeSet<Rc<str>>,
    names: BTreeMap<Rc<str>, usize>,
    entries: Vec<Entry>,
    blocks: Vec<blocks::Block>,
    group_ids: BTreeMap<String, usize>,
    groups: Vec<Group>,
    resolved: Option<ResolvedPlacement>,
    failure: Option<String>,
    outer_acquisitions: u64,
    nested_acquisitions: u64,
    loaded_groups: u64,
    transfer_bytes: u64,
    cache: cache::Cache,
    units: Vec<usize>,
    rolling_slots: Option<(usize, usize)>,
    // Model ties affect selection, not the alias schema of the archive or its exports.
    selection_aliases: crate::StateAliases,
    full_rank: Option<BTreeSet<Rc<str>>>,
    training: Option<crate::VarStore>,
    loading: Option<Box<loading::Loading>>,
    /// LoRA factor bytes per owner that the resolved layout still has to allocate.
    pending_factor_bytes: Vec<u64>,
}
struct Entry {
    qat_projection: bool,
    master_bytes: Option<usize>,
    info: StateInfo,
    source: ValueSource,
    slots: Vec<Option<blocks::Slot>>,
    /// Weight declarations that resolved to this stored tensor. Above one, layers share it.
    uses: usize,
}
impl Entry {
    fn resident_bytes(&self) -> usize {
        self.master_bytes.unwrap_or_else(|| self.source.len())
    }
}
struct Group {
    members: Vec<usize>,
    blocks: Vec<usize>,
    owner: usize,
    residency: Residency,
    active: usize,
    waiting: usize,
}
#[derive(Clone, Debug, Serialize)]
pub struct PlacementStats {
    pub source: ArchiveReadStats,
    pub resident_weight_bytes: BTreeMap<String, u64>,
    pub cache: CacheStats,
    pub outer_acquisitions: u64,
    pub nested_acquisitions: u64,
    pub loaded_groups: u64,
    pub input_transfer_bytes: u64,
    pub active_leases: usize,
    pub failure: Option<String>,
}
impl fmt::Debug for Placement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Placement")
            .field("owners", &self.inner.owners)
            .finish_non_exhaustive()
    }
}
impl Placement {
    /// Explicit startup routing over one archive and shared execution owners.
    /// The returned profile is resolved after module declarations and before any
    /// payload is read. Native state metadata preserves encoding and aliases.
    /// The default owner is retained, not reopened.
    pub fn from_env(source: SourceArchive<'static>, default: Device) -> Result<(Self, PlacementProfile)> {
        let spec = match std::env::var("CLUMSY_PLACEMENT") {
            Ok(value) => value,
            Err(std::env::VarError::NotPresent) => String::new(),
            Err(error) => return Err(error).context("read CLUMSY_PLACEMENT"),
        };
        Self::from_spec(source, default, &spec)
    }
    /// Programmatic form of from_env. Source bytes bound the per-owner weight
    /// budget; this is not a prediction of activation/gradient/optimizer memory.
    pub fn from_spec(source: SourceArchive<'static>, default: Device, spec: &str) -> Result<(Self, PlacementProfile)> {
        Self::from_spec_with_packing(source, default, spec, None)
    }
    /// Resident routing with optional compact inference blocks. The per-owner
    /// source budget includes conservative alignment headroom when packing is
    /// selected. Block size limits packing, not oversized individual tensors or
    /// host staging. Explicit owner limits remain available through new().
    pub fn from_spec_with_packing(
        source: SourceArchive<'static>,
        default: Device,
        spec: &str,
        block_bytes: Option<u64>,
    ) -> Result<(Self, PlacementProfile)> {
        Self::from_spec_with_budget(source, default, spec, block_bytes, None)
    }
    /// Optional hard weight limit for the supplied default execution device.
    /// Explicitly routed additional devices keep independent source-sized limits.
    pub fn from_spec_with_budget(
        source: SourceArchive<'static>,
        default: Device,
        spec: &str,
        block_bytes: Option<u64>,
        weight_budget: Option<u64>,
    ) -> Result<(Self, PlacementProfile)> {
        let mut profile = PlacementProfile::from_spec(spec)?;
        profile.weight_blocks = block_bytes.map(WeightBlocks::compact).transpose()?;
        let placement = Self::from_profile_with_budget(source, default, &profile, weight_budget)?;
        profile.default_compute = Some(placement.inner.owners[0].id.clone());
        Ok((placement, profile))
    }
    /// Bind a typed policy's compute selectors to execution owners, retaining the
    /// supplied default owner. Aliases use DeviceSelector spelling. Policy/group
    /// validation still happens at resolve(), after model declarations.
    /// Dedicated/compact weights use source-sized owner limits. At resolution,
    /// automatic limits also cover declared LoRA factors and the extra bytes
    /// of dense QAT masters. Caller limits are not expanded. Fixed blocks need
    /// explicit profile caps to bound their unused capacity.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "placement.from_profile"))]
    pub fn from_profile_with_budget(
        source: SourceArchive<'static>,
        default: Device,
        profile: &PlacementProfile,
        weight_budget: Option<u64>,
    ) -> Result<Self> {
        if let Some(blocks) = profile.weight_blocks {
            blocks.capacity()?;
        }
        ensure!(weight_budget != Some(0), "weight budget must be positive");
        let fixed = matches!(profile.weight_blocks, Some(WeightBlocks::Fixed(_)));
        let bytes = if fixed {
            u64::MAX
        } else {
            blocks::source_budget(&source, profile.weight_blocks.is_some())?
        };
        let mut owners = vec![PlacementOwner::new(
            default.to_string(),
            default,
            weight_budget.unwrap_or(bytes),
        )];
        for compute in profile
            .default_compute
            .iter()
            .chain(profile.rules.iter().map(|rule| &rule.compute))
        {
            if !owners.iter().any(|owner| &owner.id == compute) {
                let selector = compute.parse::<clumsy_tensor::DeviceSelector>()?;
                owners.push(PlacementOwner::new(
                    compute.clone(),
                    selector.open_with_env_images()?,
                    bytes,
                ));
            }
        }
        let automatic = (0..owners.len())
            .map(|i| !fixed && (i != 0 || weight_budget.is_none()))
            .collect();
        let placement = Self::from_archive(source, owners)?;
        placement.inner.runtime.borrow_mut().source_sized_owners = automatic;
        Ok(placement)
    }
    pub fn new(source: SourceArchive<'static>, owners: Vec<PlacementOwner>) -> Result<Self> {
        profile::validate_owners(&owners)?;
        let cache = cache::Cache::new(owners.len());
        Ok(Self {
            inner: Rc::new(Inner {
                owners,
                groups: ResidencyGroups::new(),
                lora: RefCell::new(None),
                runtime: RefCell::new(Runtime {
                    qat: None,
                    dense_qat_format: None,
                    pending_qat_scopes: None,
                    source,
                    source_sized_owners: Vec::new(),
                    schema: None,
                    regions: BTreeMap::new(),
                    presence: BTreeSet::new(),
                    names: BTreeMap::new(),
                    entries: Vec::new(),
                    blocks: Vec::new(),
                    group_ids: BTreeMap::new(),
                    groups: Vec::new(),
                    resolved: None,
                    failure: None,
                    outer_acquisitions: 0,
                    nested_acquisitions: 0,
                    loaded_groups: 0,
                    transfer_bytes: 0,
                    cache,
                    units: Vec::new(),
                    rolling_slots: None,
                    selection_aliases: BTreeMap::new(),
                    full_rank: None,
                    training: None,
                    loading: None,
                    pending_factor_bytes: Vec::new(),
                }),
            }),
        })
    }
    /// Load dense safetensors or a native state checkpoint. Native metadata
    /// selects representation and aliases, never devices or residency.
    pub fn from_archive(source: SourceArchive<'static>, owners: Vec<PlacementOwner>) -> Result<Self> {
        if source.has_schema(crate::STATE_METADATA_KEY) {
            let saved = source.saved_state()?;
            Self::with_schema(source, saved, owners)
        } else {
            Self::new(source, owners)
        }
    }
    /// Explicit portable state/representation schema for Q8 and canonical aliases.
    /// It declares numerical meaning, never device policy. Mutable buffers cannot
    /// be requested through the immutable logical-weight path.
    pub fn with_state(
        source: SourceArchive<'static>,
        mut state: Vec<StateInfo>,
        mut aliases: crate::StateAliases,
        owners: Vec<PlacementOwner>,
    ) -> Result<Self> {
        crate::model::archive::validate_state(&mut state, &mut aliases, &source)?;
        let saved = crate::SavedState {
            state: state.into_boxed_slice(),
            aliases,
            metadata: BTreeMap::new(),
        };
        Self::with_schema(source, Rc::new(saved), owners)
    }
    fn with_schema(
        source: SourceArchive<'static>,
        saved: Rc<crate::SavedState>,
        owners: Vec<PlacementOwner>,
    ) -> Result<Self> {
        let placement = Self::new(source, owners)?;
        placement.inner.runtime.borrow_mut().schema = Some(saved);
        Ok(placement)
    }
    pub fn builder(&self, dtype: DType) -> Result<VarBuilder> {
        let runtime = self.inner.runtime.borrow();
        runtime.building()?;
        let mut variables = VarBuilder::new(self.clone(), dtype, self.inner.owners[0].device.clone());
        variables.packed_decode = runtime
            .qat
            .as_ref()
            .map_or_else(|| runtime.source.is_gguf(), |q| q.packed_decode);
        if runtime
            .source
            .hf_fp8_config()
            .is_some_and(crate::HfFp8Config::is_tensorwide)
        {
            variables.with_fp8_compute(crate::Fp8Scale::DynamicRows)
        } else {
            Ok(variables)
        }
    }
    pub fn groups(&self) -> Result<Vec<ResidencyGroup>> {
        self.inner.groups.snapshot()
    }
    /// Require dense source storage of `dtype` for the weights declared so far.
    /// Other components in the same archive need not use that representation.
    pub fn require_dense_weights(&self, dtype: DType) -> Result<()> {
        let runtime = self.inner.runtime.try_borrow().context("placement store is borrowed")?;
        for entry in &runtime.entries {
            let info = &entry.info;
            ensure!(
                info.dtype == dtype && info.encoding.is_none(),
                "weight {} must have dense {dtype:?} storage",
                info.name
            );
        }
        Ok(())
    }
    /// Freeze declarations; reserve protected footprints and check whole streamed groups.
    /// No profile means first supplied owner, resident policy. Validation failure
    /// reads no payload and may be corrected by resolving again before execution.
    pub fn resolve(&self, profile: Option<&PlacementProfile>) -> Result<ResolvedPlacement> {
        Ok(self.resolve_layout(profile, None)?.0)
    }
    fn resolve_layout(
        &self,
        profile: Option<&PlacementProfile>,
        layout: Option<&streaming::Layout>,
    ) -> Result<(ResolvedPlacement, Vec<Vec<usize>>)> {
        let groups = self.groups()?;
        let mut runtime = self
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        runtime.building()?;
        let state: Vec<_> = runtime.entries.iter().map(|e| e.info.clone()).collect();
        if let Some(scope) = runtime.pending_qat_scopes.as_ref().and_then(|scopes| scopes.first()) {
            anyhow::bail!("QAT target {scope:?} was not constructed as a QAT-capable projection");
        }
        if let Some(qat) = &runtime.qat {
            for name in &qat.selected {
                let entry = runtime
                    .names
                    .get(name)
                    .with_context(|| format!("undeclared QAT projection {name}"))?;
                ensure!(
                    runtime.entries[*entry].uses == 1 && runtime.entries[*entry].qat_projection,
                    "QAT target {name} must be an unshared QAT-capable projection"
                );
            }
        }
        let mut checked = groups.clone();
        crate::groups::validate_groups(&mut checked, &state)?;
        let fallback = PlacementProfile::default();
        let profile = profile.unwrap_or(&fallback);
        let factor_bytes = self
            .inner
            .lora
            .borrow()
            .as_ref()
            .map(lora::Declarations::group_bytes)
            .transpose()?
            .unwrap_or_default();
        let allowance = factor_bytes
            .values()
            .try_fold(0u64, |n, v| n.checked_add(*v))
            .context("LoRA storage extent overflow")?;
        let allowance = if runtime.pending_qat_scopes.is_some() {
            // Source bytes already cover the packed projection. Its master
            // replaces that representation; it is not a second resident copy.
            runtime.entries.iter().try_fold(allowance, |n, entry| {
                n.checked_add(entry.resident_bytes().saturating_sub(entry.source.len()) as u64)
                    .context("QAT master storage extent overflow")
            })?
        } else {
            allowance
        };
        let mut owners = self.inner.owners.clone();
        for (owner, &automatic) in owners.iter_mut().zip(&runtime.source_sized_owners) {
            if automatic {
                owner.weight_budget = owner
                    .weight_budget
                    .checked_add(allowance)
                    .context("automatic owner weight budget overflow")?;
            }
        }
        let profile::Policies {
            choices: policies,
            budgets,
        } = profile::policies(profile, &owners, &groups)?;
        let mut base_budgets = budgets.clone();
        let mut unique = vec![BTreeSet::new(); self.inner.owners.len()];
        let mut resolved = Vec::new();
        let mut assignments = Vec::new();
        for (group, (owner, residency)) in groups.iter().zip(policies) {
            let slot = *runtime
                .group_ids
                .get(&group.id)
                .with_context(|| format!("group {} has no logical execution handle", group.id))?;
            let mut members = Vec::new();
            let mut bytes = factor_bytes.get(&slot).copied().unwrap_or(0);
            base_budgets[owner] = base_budgets[owner]
                .checked_sub(bytes)
                .context("LoRA factors exceed owner weight budget")?;
            for name in &group.members {
                let entry = *runtime
                    .names
                    .get(name)
                    .with_context(|| format!("group references undeclared logical weight {name}"))?;
                bytes = bytes
                    .checked_add(runtime.entries[entry].resident_bytes() as u64)
                    .context("group weight extent overflow")?;
                members.push(entry);
                unique[owner].insert(entry);
            }
            ensure!(
                bytes <= budgets[owner],
                "group {} needs {bytes} weight bytes, owner {} budget is {}",
                group.id,
                self.inner.owners[owner].id,
                budgets[owner]
            );
            assignments.push((slot, members, owner, residency));
            resolved.push(ResolvedGroup {
                id: group.id.clone(),
                kind: group.kind.clone(),
                compute: self.inner.owners[owner].id.clone(),
                residency,
                members: group.members.clone().into_boxed_slice(),
                weight_bytes: bytes,
            });
        }
        ensure!(
            assignments.len() == runtime.groups.len(),
            "unfinalized logical execution groups"
        );
        let mut weight_bytes = BTreeMap::new();
        let mut weight_budgets = BTreeMap::new();
        for (i, entries) in unique.iter().enumerate() {
            let bytes = entries
                .iter()
                .try_fold(0u64, |n, &e| n.checked_add(runtime.entries[e].resident_bytes() as u64))
                .context("owner weight extent overflow")?;
            weight_bytes.insert(
                self.inner.owners[i].id.clone(),
                bytes
                    .checked_add(budgets[i] - base_budgets[i])
                    .context("owner weight extent overflow")?,
            );
            weight_budgets.insert(self.inner.owners[i].id.clone(), budgets[i]);
        }
        runtime.pending_factor_bytes = budgets
            .iter()
            .zip(&base_budgets)
            .map(|(all, base)| all - base)
            .collect();
        for (slot, members, owner, residency) in assignments {
            runtime.groups[slot] = Group {
                members,
                blocks: Vec::new(),
                owner,
                residency,
                active: 0,
                waiting: 0,
            };
        }
        let Runtime { entries, groups, .. } = &mut *runtime;
        let (blocks, clusters) = if let Some(layout) = layout {
            ensure!(
                profile.weight_blocks.is_none(),
                "whole-group streaming selects its own compact clusters; explicit block sizes remain available through resolve"
            );
            streaming::plan(entries, groups, self.inner.owners.len(), &budgets, layout)?
        } else {
            (
                blocks::plan(entries, groups, self.inner.owners.len(), profile.weight_blocks)?,
                Vec::new(),
            )
        };
        runtime.blocks = blocks;
        runtime.configure_cache(
            &self.inner.owners,
            &base_budgets,
            profile.host_cache_bytes,
            profile.pin_host_cache,
            profile.staging_bytes,
        )?;
        let blocks = runtime
            .blocks
            .iter()
            .map(|block| ResolvedBlock {
                compute: self.inner.owners[block.owner].id.clone(),
                bytes: block.bytes as u64,
                payload_bytes: block.used as u64,
                members: block
                    .members
                    .iter()
                    .map(|&entry| {
                        (
                            runtime.entries[entry].info.name.clone(),
                            runtime.entries[entry].slots[block.owner]
                                .expect("planned weight")
                                .offset as u64,
                        )
                    })
                    .collect(),
            })
            .collect();
        let report = ResolvedPlacement {
            format: "clumsy.resolved-placement.v1",
            groups: resolved,
            weight_bytes,
            weight_budgets,
            blocks,
        };
        runtime.resolved = Some(report.clone());
        Ok((report, clusters))
    }
    /// Additional physical backing for resolved resident groups, without payload
    /// reads or allocation. Canonical blocks are counted once; ready and pending
    /// backing is already reflected in availability. Exact idle TensorPool reuse
    /// reduces demand, independently of the native driver's reusable pool backing.
    /// LoRA factors count until they are created. Deferred weights, streaming working
    /// sets and other training state are not included.
    pub fn resident_memory_requirements(&self) -> Result<crate::memory::MemoryRequirements> {
        let runtime = self.inner.runtime.try_borrow().context("placement store is borrowed")?;
        runtime.ready()?;
        let blocks = runtime
            .groups
            .iter()
            .filter(|group| group.residency == Residency::Resident)
            .flat_map(|group| group.blocks.iter().copied())
            .collect::<BTreeSet<_>>();
        let mut requirements = crate::memory::MemoryRequirements::default();
        for (index, owner) in self.inner.owners.iter().enumerate() {
            let sizes = blocks
                .iter()
                .filter_map(|&block| {
                    let block = &runtime.blocks[block];
                    (block.owner == index && block.replica.state == ResidencyState::Absent).then_some(block.bytes)
                })
                .collect::<Vec<_>>();
            let bytes = runtime.cache.pools[index].additional_allocation_bytes(&sizes, owner.device.as_ref())?;
            let factors = runtime.pending_factor_bytes.get(index).copied().unwrap_or(0);
            requirements.add(
                &owner.device,
                bytes.checked_add(factors).context("resident backing extent overflow")?,
            )?;
        }
        Ok(requirements)
    }
    /// Complete resident groups only after resolve and memory preflight succeed. Deferred groups stay
    /// absent until acquired. An error never publishes a partially ready group.
    pub async fn materialize_resident(&self) -> Result<()> {
        self.materialize_resident_observed(|_, _, _, _| {}).await
    }
    /// Observe group boundaries outside the placement borrow. The observer stays
    /// on the caller's thread and may inspect completed allocation statistics.
    pub async fn materialize_resident_observed(&self, observe: impl FnMut(&str, bool, usize, usize)) -> Result<()> {
        self.materialize_resident_checked(observe, |requirements| requirements.preflight().map(|_| ()))
            .await
    }
    async fn materialize_resident_checked(
        &self,
        mut observe: impl FnMut(&str, bool, usize, usize),
        check: impl FnOnce(&crate::memory::MemoryRequirements) -> Result<()>,
    ) -> Result<()> {
        check(&self.resident_memory_requirements()?)?;
        let ids = {
            let runtime = self.inner.runtime.try_borrow().context("placement store is borrowed")?;
            runtime.ready()?;
            runtime
                .groups
                .iter()
                .enumerate()
                .filter_map(|(i, g)| (g.residency == Residency::Resident).then_some(i))
                .collect::<Vec<_>>()
        };
        let total = ids.len();
        for (completed, id) in ids.into_iter().enumerate() {
            let name = self
                .inner
                .runtime
                .borrow()
                .group_ids
                .iter()
                .find_map(|(name, &index)| (index == id).then(|| name.clone()))
                .expect("declared group name");
            observe(&name, false, completed, total);
            ExecutionGroup {
                placement: self.clone(),
                id,
            }
            .acquire()
            .await?
            .finish()
            .await?;
            observe(&name, true, completed + 1, total);
            clumsy_runtime::yield_now().await;
        }
        Ok(())
    }
    /// Whether all resolved groups are resident on this execution owner, without
    /// acquiring weights or changing readiness.
    pub fn is_resident_on(&self, owner: &Device) -> Result<bool> {
        let runtime = self.inner.runtime.try_borrow().context("placement store is borrowed")?;
        runtime.ready()?;
        Ok(runtime.groups.iter().all(|group| {
            group.residency == Residency::Resident && self.inner.owners[group.owner].device.same_device(owner)
        }))
    }
    /// Run eager groups with one completion boundary when all their weights
    /// are resident on the same WGPU queue. Other placements keep per-group
    /// completion so a different owner or an eviction can safely follow.
    pub async fn execute_eager<T>(&self, owner: &Device, run: impl Future<Output = Result<T>>) -> Result<T> {
        if !is_wgpu(owner) || !self.is_resident_on(owner)? {
            return run.await;
        }
        let execution = self.prepare_execution(owner).await?;
        let result = run.await;
        execution.finish().await?;
        result
    }
    /// Prepare and hold this placement's groups on one execution owner. Loading
    /// happens here, before numerical execution or native stream capture. Nested
    /// group calls share these leases; finish the scope outside native capture.
    /// This owns readiness and completion, not inference or derivative policy.
    pub async fn prepare_execution(&self, owner: &Device) -> Result<PreparedExecution> {
        let count = {
            let runtime = self.inner.runtime.try_borrow().context("placement store is borrowed")?;
            runtime.ready()?;
            ensure!(
                runtime
                    .groups
                    .iter()
                    .all(|group| self.inner.owners[group.owner].device.same_device(owner)),
                "prepared execution requires groups on one execution owner"
            );
            runtime.groups.len()
        };
        let mut leases = Vec::with_capacity(count);
        for id in 0..count {
            leases.push(
                ExecutionGroup {
                    placement: self.clone(),
                    id,
                }
                .acquire()
                .await?,
            );
        }
        Ok(PreparedExecution { leases })
    }
    pub fn report(&self) -> Result<ResolvedPlacement> {
        self.inner
            .runtime
            .try_borrow()
            .context("placement store is borrowed")?
            .resolved
            .clone()
            .context("placement is not resolved")
    }
    pub fn stats(&self) -> Result<PlacementStats> {
        let runtime = self.inner.runtime.try_borrow().context("placement store is borrowed")?;
        let mut bytes = BTreeMap::new();
        for (i, owner) in self.inner.owners.iter().enumerate() {
            let size = cache::live_bytes(&runtime.blocks, i);
            bytes.insert(owner.id.clone(), size);
        }
        let cache = runtime.cache.snapshot(&runtime.blocks);
        let cache = {
            let mut cache = cache;
            if let Some(loading) = &runtime.loading {
                cache.staging_bytes += loading.allocated_staging() as u64;
            }
            cache
        };
        Ok(PlacementStats {
            source: runtime.source.stats(),
            resident_weight_bytes: bytes,
            cache,
            outer_acquisitions: runtime.outer_acquisitions,
            nested_acquisitions: runtime.nested_acquisitions,
            loaded_groups: runtime.loaded_groups,
            input_transfer_bytes: runtime.transfer_bytes,
            active_leases: runtime.groups.iter().map(|g| g.active).sum(),
            failure: runtime.failure.clone(),
        })
    }
    /// Evict completed, unprotected replicas and free idle pool allocations.
    /// Active groups and escaped Tensor views remain accounted and untouched.
    pub async fn trim_evictable(&self) -> Result<()> {
        let mut runtime = self
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        for (index, owner) in self.inner.owners.iter().enumerate() {
            runtime.trim(index, &owner.device)?;
        }
        Ok(())
    }
    pub fn cache_entries(&self) -> Result<Vec<CacheEntry>> {
        let runtime = self.inner.runtime.try_borrow().context("placement store is borrowed")?;
        runtime.ready()?;
        Ok(runtime
            .entries
            .iter()
            .enumerate()
            .flat_map(|(entry, value)| {
                self.inner
                    .owners
                    .iter()
                    .enumerate()
                    .map(move |(owner, device)| (entry, value, owner, device))
            })
            .map(|(entry, value, owner, device)| CacheEntry {
                name: value.info.name.clone(),
                owner: device.id.clone(),
                state: runtime.entry_state(entry, owner),
                bytes: value.source.len() as u64,
                generation: value.slots[owner].map_or(0, |slot| runtime.blocks[slot.block].replica.generation),
            })
            .collect())
    }
    fn group(&self, name: &str) -> Result<ExecutionGroup> {
        let mut runtime = self
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        runtime.building()?;
        let id = if let Some(&id) = runtime.group_ids.get(name) {
            id
        } else {
            let id = runtime.groups.len();
            runtime.group_ids.insert(name.into(), id);
            runtime.groups.push(Group {
                members: Vec::new(),
                blocks: Vec::new(),
                owner: 0,
                residency: Residency::Resident,
                active: 0,
                waiting: 0,
            });
            id
        };
        Ok(ExecutionGroup {
            placement: self.clone(),
            id,
        })
    }
    fn reject_tensor(&self) -> Result<Tensor> {
        let message = "constructor requires a materialized Tensor during placement discovery; use logical get_weight requests or an ordinary resident builder";
        self.inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?
            .failure = Some(message.into());
        bail!(message)
    }
}
impl Runtime {
    fn building(&self) -> Result<()> {
        ensure!(self.failure.is_none(), "placement failed: {:?}", self.failure);
        ensure!(self.resolved.is_none(), "placement declarations are already frozen");
        Ok(())
    }
    fn ready(&self) -> Result<()> {
        ensure!(self.failure.is_none(), "placement failed: {:?}", self.failure);
        ensure!(self.resolved.is_some(), "resolve placement before acquiring weights");
        Ok(())
    }
    fn canonical<'a>(&'a self, name: &'a str) -> &'a str {
        self.schema
            .as_ref()
            .and_then(|saved| saved.aliases.get(name))
            .map_or(name, AsRef::as_ref)
    }
    fn aliases(&self) -> impl Iterator<Item = (&Rc<str>, &Rc<str>)> {
        self.schema.iter().flat_map(|saved| &saved.aliases)
    }
    fn stored_name(&self, name: &str) -> Option<Rc<str>> {
        let name = self.canonical(name);
        self.regions
            .get_key_value(name)
            .map(|(key, _)| key.clone())
            .or_else(|| self.source.tensors().get_key_value(name).map(|(key, _)| key.clone()))
    }
    fn activate(&mut self, id: usize) -> Result<()> {
        let active = self.groups[id]
            .active
            .checked_add(1)
            .context("group lease count overflow")?;
        if active == 1 {
            self.outer_acquisitions += 1;
        } else {
            self.nested_acquisitions += 1;
        }
        self.groups[id].active = active;
        Ok(())
    }
}
impl crate::BackendInfo for Placement {
    fn weight_bindings(&self) -> Rc<crate::StateAliases> {
        let runtime = self.inner.runtime.borrow();
        let mut bindings = runtime.source.weight_bindings();
        // A replay backend holds canonical leaves, not the original state aliases.
        for (alias, target) in runtime.aliases() {
            if bindings.contains_key(alias) {
                Rc::make_mut(&mut bindings).insert(alias.clone(), target.clone());
            }
        }
        bindings
    }
    fn is_placement(&self) -> bool {
        true
    }
    fn check_group_declaration(&self) -> Result<()> {
        self.inner
            .runtime
            .try_borrow()
            .context("placement store is borrowed")?
            .building()
    }
    fn group_registry(&self) -> ResidencyGroups {
        self.inner.groups.clone()
    }
    fn group_member(&self, name: &str) -> Result<Option<Rc<str>>> {
        let runtime = self.inner.runtime.try_borrow().context("placement store is borrowed")?;
        let name = runtime.canonical(name);
        let (name, _) = runtime
            .names
            .get_key_value(name)
            .with_context(|| format!("undeclared logical weight {name}"))?;
        Ok(Some(name.clone()))
    }
    fn execution_group(&self, name: &str) -> Result<Option<ExecutionGroup>> {
        Ok(Some(self.group(name)?))
    }
    fn contains(&self, name: &str) -> Result<bool> {
        let mut runtime = self
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        runtime.building()?;
        if let Some(name) = runtime.stored_name(name) {
            runtime.presence.insert(name);
            return Ok(true);
        }
        Ok(false)
    }
}
impl Backend for Placement {
    async fn get(&self, _: &Request<'_>, _: Option<Initialization<'_>>) -> Result<Tensor> {
        self.reject_tensor()
    }
    async fn get_existing(&self, _: &str) -> Result<Tensor> {
        self.reject_tensor()
    }
    async fn get_weight(
        &self,
        request: &Request<'_>,
        _: Option<Initialization<'_>>,
        group: Option<&ExecutionGroup>,
    ) -> Result<Weight> {
        let group = group.context("logical weights require an explicit constructor group")?;
        ensure!(
            Rc::ptr_eq(&self.inner, &group.placement.inner),
            "logical group belongs to another placement store"
        );
        ensure!(
            request.device.same_device(&self.inner.owners[0].device),
            "constructor device override conflicts with placement; use the external profile"
        );
        ensure!(
            request.role != Role::Buffer,
            "mutable buffers cannot use immutable logical weights"
        );
        let mut runtime = self
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        runtime.building()?;
        let name = runtime
            .stored_name(request.name)
            .with_context(|| format!("missing tensor {}", request.name))?;
        let region = runtime.regions.get(&name).cloned();
        let hf_fp8 = runtime.source.hf_fp8_weight(&name).cloned();
        let mut info = if let Some((info, _)) = &region {
            info.clone()
        } else if let Some(schema) = &runtime.schema {
            schema.state_info(&name)?.clone()
        } else {
            StateInfo {
                encoding: hf_fp8.as_ref().map(|weight| weight.format),
                ..StateInfo::dense(name.clone(), request.role, request.dtype, request.shape.to_vec())
            }
        };
        info.validate_gradient()?;
        ensure!(
            info.role == request.role && info.dtype == request.dtype && info.shape == request.shape,
            "logical state role/dtype/shape mismatch for {name}"
        );
        if let Some(policy) = &request.policy {
            ensure!(
                info.policy.as_ref().is_none_or(|old| old == policy),
                "conflicting logical parameter policy for {name}"
            );
            info.policy = Some(policy.clone());
        }
        let source = if let Some((_, range)) = &region {
            ValueSource::Contiguous(range.clone())
        } else if let Some(weight) = hf_fp8 {
            ensure!(
                runtime.source.tensor(&name)?.shape.as_ref() == info.shape,
                "HF FP8 weight shape mismatch for {name}"
            );
            ensure!(
                info.encoding == Some(weight.format)
                    && weight.format.supports_decode(info.dtype)
                    && weight.format.bytes_for_shape(&info.shape)? == weight.source.len(),
                "incompatible HF FP8 logical descriptor {name}"
            );
            ensure!(
                !weight.source.ranges().any(|part| runtime
                    .regions
                    .values()
                    .any(|(_, region)| regions::overlaps(region, part))),
                "whole parent and declared source regions overlap"
            );
            weight.source
        } else {
            let physical = runtime.source.tensor(&name)?;
            if let Some(encoding) = info.encoding {
                ensure!(
                    encoding.supports_decode(info.dtype)
                        && physical.dtype == safetensors::Dtype::U8
                        && physical.shape.as_ref() == [encoding.bytes_for_shape(&info.shape)?],
                    "invalid encoded logical descriptor {name}"
                );
            } else {
                let (dtype, shape) = crate::checkpoint::file_layout(info.dtype, &info.shape)?;
                ensure!(
                    physical.dtype == dtype && physical.shape.as_ref() == shape,
                    "plain-weight dtype/shape mismatch for {name}"
                );
            }
            let range = runtime.source.range(&name)?;
            ensure!(
                !runtime
                    .regions
                    .values()
                    .any(|(_, region)| regions::overlaps(region, &range)),
                "whole parent and declared source regions overlap"
            );
            ValueSource::Contiguous(range)
        };
        let layout = DynLayout::contiguous(&info.shape)?;
        let entry = if let Some(&entry) = runtime.names.get(&name) {
            let old = &mut runtime.entries[entry].info;
            ensure!(
                old.dtype == info.dtype
                    && old.shape == info.shape
                    && old.role == info.role
                    && old.encoding == info.encoding
                    && old.gradient_dtype == info.gradient_dtype,
                "incompatible canonical logical state {name}"
            );
            if let Some(policy) = info.policy {
                ensure!(
                    old.policy.as_ref().is_none_or(|p| *p == policy),
                    "conflicting logical policy for {name}"
                );
                old.policy = Some(policy);
            }
            runtime.entries[entry].uses += 1;
            entry
        } else {
            let entry = runtime.entries.len();
            runtime.names.insert(name, entry);
            runtime.entries.push(Entry {
                qat_projection: false,
                master_bytes: None,
                info: info.clone(),
                source,
                slots: vec![None; self.inner.owners.len()],
                uses: 1,
            });
            entry
        };
        Ok(Weight {
            inner: weight::WeightValue::Logical {
                group: group.clone(),
                entry,
                dtype: info.dtype,
                encoding: info.encoding,
                layout,
                transforms: Vec::new(),
            },
        })
    }
}

/// A bound numeric group ID. A layer retains this handle, not a physical replica.
#[derive(Clone)]
pub struct ExecutionGroup {
    placement: Placement,
    id: usize,
}
impl fmt::Debug for ExecutionGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExecutionGroup")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}
impl ExecutionGroup {
    // Protected resident/deferred storage can outlive forward through ordinary
    // saved Tensor owners. Streamed cache slots need a separate backward policy.
    pub(crate) fn check_execution(&self, inputs: &[Tensor], train: bool) -> Result<()> {
        let runtime = self
            .placement
            .inner
            .runtime
            .try_borrow()
            .context("placement store is borrowed")?;
        runtime.ready()?;
        ensure!(
            runtime.groups[self.id].residency != Residency::Streamed
                || (!train && inputs.iter().all(|t| !t.requires_grad())),
            "streamed groups do not support training or tracked inputs; select protected resident/deferred weights"
        );
        clumsy_tensor::capture::reject("placed module execution inside capture")
    }
    pub fn owner(&self) -> Result<Device> {
        let runtime = self
            .placement
            .inner
            .runtime
            .try_borrow()
            .context("placement store is borrowed")?;
        runtime.ready()?;
        Ok(self.placement.inner.owners[runtime.groups[self.id].owner]
            .device
            .clone())
    }
    #[allow(clippy::await_holding_refcell_ref)] // Keep admission, loading and activation exclusive; release before executing the user module.
    async fn acquire(&self) -> Result<GroupLease> {
        clumsy_tensor::capture::reject("placed weight acquisition inside capture")?;
        let mut runtime = self
            .placement
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        runtime.ready()?;
        let owner = runtime.groups[self.id].owner;
        runtime
            .prepare_group(self.id, &self.placement.inner.owners[owner].device)
            .await?;
        runtime.activate(self.id)?;
        Ok(GroupLease {
            group: self.clone(),
            finished: false,
        })
    }
    fn tensor(&self, entry: usize) -> Result<Tensor> {
        let runtime = self
            .placement
            .inner
            .runtime
            .try_borrow()
            .context("placement store is borrowed")?;
        runtime.ready()?;
        let group = &runtime.groups[self.id];
        ensure!(
            group.active > 0,
            "logical Tensor use requires its active execution group"
        );
        ensure!(group.members.contains(&entry), "weight is outside acquired group");
        let value = &runtime.entries[entry];
        let slot = value.slots[group.owner].context("group member has no allocation")?;
        runtime.blocks[slot.block].tensor(value, slot.offset)
    }
    /// Shared preparation boundary. Explicitly move inputs to this group's
    /// concrete owner; standalone Tensor mismatch rules stay unchanged. Nested
    /// children share the active group and only the outermost call waits.
    ///
    /// A group runs as one unit: a model layer, a routed expert or a
    /// loader-run module, each with many dispatches inside. The whole execution
    /// is erased, so the caller's future holds a pointer instead of the unit's
    /// interior. That is one allocation per group execution.
    pub fn execute<'a, T: 'a>(
        &'a self,
        inputs: &'a [Tensor],
        train: bool,
        run: impl AsyncFnOnce(&[Tensor]) -> Result<T> + 'a,
    ) -> LocalBoxFuture<'a, Result<T>> {
        // The span starts on the first poll, as the execution does.
        async move {
            execution_span(async {
                let scope = self.enter(inputs, train).await?;
                let result = run(scope.inputs()).await;
                scope.finish(result).await
            })
            .await
        }
        .boxed_local()
    }
    /// The first half of an execution: admission, the group's lease and the
    /// inputs on its owner. [`GroupScope::finish`] is the second half. The
    /// typed module wrapper awaits its forward between the two, so a module's
    /// future holds the forward beside this scope instead of inside it.
    pub(crate) async fn enter<'a>(&self, inputs: &'a [Tensor], train: bool) -> Result<GroupScope<'a>> {
        log::trace!("group_execute_begin group={}", self.id);
        self.check_execution(inputs, train)?;
        let owner = self.owner()?;
        let lease = self.acquire().await?;
        log::trace!("group_inputs_begin group={} device={owner:?}", self.id);
        let inputs = clumsy_tensor::transfer::prepare_inputs(inputs, &owner).await?;
        if inputs.transferred_bytes() != 0 {
            let mut runtime = self.placement.inner.runtime.borrow_mut();
            runtime.transfer_bytes = runtime
                .transfer_bytes
                .checked_add(inputs.transferred_bytes())
                .context("input transfer byte overflow")?;
        }
        log::trace!("group_compute_begin group={}", self.id);
        Ok(GroupScope { lease, inputs })
    }
}
/// An entered group execution: its lease and the inputs on the group's owner.
/// Dropping it unfinished leaves the lease to its own cleanup.
pub(crate) struct GroupScope<'a> {
    lease: GroupLease,
    inputs: clumsy_tensor::transfer::PreparedInputs<'a>,
}
impl GroupScope<'_> {
    pub(crate) fn inputs(&self) -> &[Tensor] {
        self.inputs.as_ref()
    }
    /// Complete the group after its unit ran. The lease finishes whether or
    /// not the unit succeeded, and its own failure is the one reported.
    pub(crate) async fn finish<T>(self, result: Result<T>) -> Result<T> {
        let id = self.lease.group.id;
        log::trace!("group_compute_done group={id} ok={}", result.is_ok());
        self.lease.finish().await?;
        log::trace!("group_execute_done group={id}");
        result
    }
}
/// The span of one group execution around `scope`, which runs from
/// [`ExecutionGroup::enter`] to [`GroupScope::finish`]. It starts at this
/// call, so call it where the scope is awaited.
#[cfg(feature = "fastrace")]
pub(crate) fn execution_span<F: Future>(scope: F) -> impl Future<Output = F::Output> {
    fastrace::future::FutureExt::in_span(
        scope,
        fastrace::Span::enter_with_local_parent("placement.execute_group"),
    )
}
#[cfg(not(feature = "fastrace"))]
pub(crate) fn execution_span<F: Future>(scope: F) -> F {
    scope
}
/// Prepared group lifetimes with one completion boundary on their shared owner.
/// Dropping an unfinished scope retains ordinary completion-safe lease cleanup.
/// A captured graph's allocation lifetime does not replace this readiness scope
/// or authorize overwriting its inputs before their last reader completes.
pub struct PreparedExecution {
    leases: Vec<GroupLease>,
}
impl PreparedExecution {
    pub async fn finish(mut self) -> Result<()> {
        if let Some(first) = self.leases.first() {
            first.group.owner()?.synchronize().await?;
        }
        for lease in &mut self.leases {
            let mut runtime = lease.group.placement.inner.runtime.borrow_mut();
            ensure!(
                runtime.groups[lease.group.id].active != 0,
                "execution has no active lease"
            );
            runtime.groups[lease.group.id].active -= 1;
            lease.finished = true;
        }
        Ok(())
    }
}
struct GroupLease {
    group: ExecutionGroup,
    finished: bool,
}
impl GroupLease {
    fn complete(&mut self) -> Result<()> {
        self.finished = true;
        let mut runtime = self
            .group
            .placement
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed during completion")?;
        let group = &runtime.groups[self.group.id];
        ensure!(group.active > 0, "group has no active lease");
        if group.active == 1 {
            let owner = &self.group.placement.inner.owners[group.owner].device;
            if let Err(error) = drain_owner(owner) {
                runtime.failure = Some(format!("group completion: {error:#}"));
                return Err(error);
            }
        }
        runtime.groups[self.group.id].active -= 1;
        Ok(())
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "placement.finish_group"))]
    async fn finish(mut self) -> Result<()> {
        if self.group.placement.inner.runtime.borrow().groups[self.group.id].active > 1 {
            return self.complete();
        }
        let device = self.group.owner()?;
        log::trace!("group_synchronize_begin group={} device={device:?}", self.group.id);
        let completed = device.synchronize().await;
        log::trace!(
            "group_synchronize_done group={} ok={}",
            self.group.id,
            completed.is_ok()
        );
        self.finished = true;
        let mut runtime = self.group.placement.inner.runtime.borrow_mut();
        if let Err(error) = completed {
            runtime.failure = Some(format!("group completion: {error:#}"));
            return Err(error);
        }
        ensure!(runtime.groups[self.group.id].active != 0, "group has no active lease");
        runtime.groups[self.group.id].active -= 1;
        Ok(())
    }
}
impl Drop for GroupLease {
    fn drop(&mut self) {
        if !self.finished
            && let Err(error) = self.complete()
        {
            eprintln!("clumsy group cleanup: {error:#}");
        }
    }
}

fn is_wgpu(device: &Device) -> bool {
    match device {
        #[cfg(feature = "wgpu")]
        Device::Dynamic(owner) => owner.erased().backend().name() == "wgpu",
        _ => false,
    }
}

/// Block until the owner's queued work completes. Use this for cancellation
/// or atomic eviction, where a partially released reservation cannot suspend.
/// WGPU polls its own queue; it needs no progress from the outer executor.
pub fn drain_owner(device: &Device) -> Result<()> {
    match device {
        Device::Cpu => Ok(()),
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => Ok(device.stream().synchronize()?),
        #[cfg(feature = "hip")]
        Device::Hip(device) => Ok(device.stream().synchronize()?),
        _ if is_wgpu(device) => clumsy_runtime::block_on_bare(device.synchronize()),
        other => bail!("cannot drain placement on unsupported device {other}"),
    }
}
