//! Retained model groups and explicit workload coordinates over family caches.
//! Construction resolves names to numeric groups. Dispatch observes only the
//! current task-local handle; it never walks a trace or looks up a model path.
use crate::{
    Result,
    TuningPolicy,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_kernels::ProfileProvenance;
use core::{
    future::Future,
    ops::RangeInclusive,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    collections::BTreeMap,
    fmt,
    rc::Rc,
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};

#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
mod packed;
#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
pub(super) use packed::execute_packed;
#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
pub use packed::{
    PackedProfileReport,
    PackedProfileSelection,
    PackedRowsReport,
};
#[cfg(test)]
mod tests;

/// A construction-owned group identity. Capture may retain this small value to
/// connect native axis proofs to the actual owner without runtime node matching.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ProfileSite {
    profile: u64,
    group: usize,
}

/// The numerical path actually reached. `Matmul` includes dense products and
/// other matrix operations without an enrolled packed selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum ProfileFamily {
    Unary,
    Binary,
    Matmul,
    PackedMatmul,
    Reduce,
    Data,
    Other,
}
const FAMILY_COUNT: usize = 7;
const FAMILIES: [ProfileFamily; FAMILY_COUNT] = [
    ProfileFamily::Unary,
    ProfileFamily::Binary,
    ProfileFamily::Matmul,
    ProfileFamily::PackedMatmul,
    ProfileFamily::Reduce,
    ProfileFamily::Data,
    ProfileFamily::Other,
];

/// Successful enabled selections only. Explicit bypass does not access or
/// update the profile. Sparse unavailability supplements a selected exact or
/// heuristic outcome; it is not another numerical invocation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ProfileCounts {
    pub heuristic: u64,
    pub exact_cache: u64,
    pub predicted: u64,
    pub measured: u64,
    pub unenrolled: u64,
    pub sparse_unavailable: u64,
}
impl ProfileCounts {
    fn is_empty(self) -> bool {
        self == Self::default()
    }
    #[cfg(any(feature = "cuda", feature = "hip", test))]
    fn selection(&mut self, provenance: ProfileProvenance) {
        let count = match provenance {
            ProfileProvenance::Heuristic => &mut self.heuristic,
            ProfileProvenance::ExactCache { .. } => &mut self.exact_cache,
            ProfileProvenance::Prediction { .. } => &mut self.predicted,
            ProfileProvenance::Measured { .. } => &mut self.measured,
        };
        *count += 1;
    }
}
#[derive(Clone, Debug)]
pub struct FamilyProfileReport {
    pub family: ProfileFamily,
    pub counts: ProfileCounts,
    /// Actual selection provenance. Interpret a prediction's `measured_at`
    /// using `prediction_coordinate`, especially when an explicit operation
    /// profile overrides the enclosing model's sparse policy.
    pub last: Option<ProfileProvenance>,
    pub prediction_coordinate: Option<PredictionCoordinate>,
}
/// The coordinate of a prediction's original measured sample. Enclosing point
/// reports always identify the current root workload; they do not relabel an
/// overriding standalone packed profile's row-indexed source observations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PredictionCoordinate {
    WorkloadRoot,
    PackedRows,
}
#[derive(Clone, Debug)]
pub struct ProfileGroupReport {
    pub name: String,
    pub families: Vec<FamilyProfileReport>,
}

/// Fixed workload facts, such as phase, batch and existing per-lane KV lengths.
/// Names and values are normalized once when registering a workload, not during
/// dispatch. The caller owns their meaning; different facts never share samples.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WorkloadPartition {
    pub phase: String,
    pub context: Vec<(String, String)>,
}

/// An execution owner's explicit phase and root coordinate. Unequal per-lane
/// lengths may have no scalar coordinate; their owner reports the full shape
/// facts and leaves `axis` unset instead of inventing a sum or flattened row axis.
#[derive(Clone, Debug)]
pub struct WorkloadStep {
    pub partition: WorkloadPartition,
    pub axis: Option<(String, u64)>,
}
impl WorkloadPartition {
    fn normalize(mut self) -> Result<Self> {
        ensure!(!self.phase.is_empty(), "workload phase must be nonempty");
        self.context.sort_by(|lhs, rhs| lhs.0.cmp(&rhs.0));
        for (index, (name, _)) in self.context.iter().enumerate() {
            ensure!(!name.is_empty(), "workload context names must be nonempty");
            ensure!(
                index == 0 || self.context[index - 1].0 != *name,
                "duplicate workload context {name:?}"
            );
        }
        Ok(self)
    }
}

/// An explicit owner declaration that packed matrix rows equal `scale * root`.
/// Native axis analysis may establish this from expressions. Matching observed
/// extents or dividing observed row counts is not a proof. Every use checks the
/// relation against the current invocation; unsupported layouts use exact tuning.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PackedRowBinding {
    pub site: ProfileSite,
    pub scale: u64,
}

#[derive(Clone, Debug)]
pub struct WorkloadPointReport {
    pub extent: u64,
    pub groups: Vec<ProfileGroupReport>,
}
#[derive(Clone, Debug)]
pub struct WorkloadReport {
    pub axis: String,
    pub domain: RangeInclusive<u64>,
    pub partition: WorkloadPartition,
    pub points: Vec<WorkloadPointReport>,
    #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
    pub packed: Vec<PackedProfileReport>,
}
#[derive(Clone, Debug, Default)]
pub struct ModelProfileReport {
    pub groups: Vec<ProfileGroupReport>,
    pub workloads: Vec<WorkloadReport>,
    pub packed_profiles: usize,
    pub packed_observations: usize,
    /// Automatic actual-operation-row profiles, separate from workload roots.
    #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
    pub automatic_packed: Vec<PackedRowsReport>,
    pub automatic_packed_evictions: u64,
    pub automatic_sample_evictions: u64,
}

#[derive(Clone, Copy, Default)]
struct FamilyState {
    counts: ProfileCounts,
    last: Option<ProfileProvenance>,
    prediction_coordinate: Option<PredictionCoordinate>,
}
type GroupCounts = [FamilyState; FAMILY_COUNT];
struct Group {
    name: String,
    counts: GroupCounts,
}
struct State {
    groups: Vec<Group>,
    names: BTreeMap<String, usize>,
    workloads: Vec<Rc<WorkloadState>>,
    workload_evictions: u64,
}
struct Owner {
    id: u64,
    state: RefCell<State>,
    limits: WorkloadLimits,
    point_usage: Rc<Cell<usize>>,
    omitted_points: Cell<u64>,
    #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
    packed_rows: RefCell<packed::RowsBank>,
}

/// Limits on traffic-derived diagnostic metadata. Construction group/site
/// identities live with the model and are not retired. Points are a shared
/// live-allocation budget, including externally held retired workloads/scopes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorkloadLimits {
    /// Indexed workload declarations; caller-held retired handles stay usable.
    pub partitions: usize,
    pub points: usize,
}
impl Default for WorkloadLimits {
    fn default() -> Self {
        Self {
            partitions: 16,
            points: 64,
        }
    }
}

/// Lightweight counts without cloning full reports. Estimated bytes cover
/// indexed model metadata, including known strings and dense point arrays;
/// allocator overhead, exact caches and externally retained retired handles
/// are excluded. `live_points` includes those external handles.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ModelProfileStats {
    pub limits: WorkloadLimits,
    pub groups: usize,
    pub partitions: usize,
    pub indexed_points: usize,
    pub live_points: usize,
    /// Model-lifetime capacity retirements; explicit clear does not reset it.
    pub workload_evictions: u64,
    /// Model-lifetime scope entries omitted because the live point budget was full.
    pub omitted_points: u64,
    pub packed_bindings: usize,
    pub packed_samples: usize,
    pub ranked_candidates: usize,
    /// Histories of currently indexed root banks and the automatic bank.
    /// These totals can decrease when a bank retires or is cleared.
    pub binding_evictions: u64,
    /// Same retained-bank reporting period as `binding_evictions`.
    pub sample_evictions: u64,
    pub estimated_bytes: usize,
}

/// Retained task-local model profiling state. Exact family caches remain owned
/// by their existing execution backends; this handle collects their provenance.
/// Eligible packed operations default to bounded sparse profiles in their
/// actual activation-row coordinate. Explicit workload bindings can supply a
/// proven model-root coordinate instead. It never treats elapsed model time as
/// a kernel observation and never retains activation buffers.
#[derive(Clone)]
pub struct ModelProfile(Rc<Owner>);
impl fmt::Debug for ModelProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ModelProfile").field(&self.0.id).finish()
    }
}
// Trace metadata can cross threads even though retained profile owners cannot.
// A process-wide ID prevents unrelated thread-local owners accepting its sites.
static NEXT_PROFILE: AtomicU64 = AtomicU64::new(1);
impl Default for ModelProfile {
    fn default() -> Self {
        Self::new()
    }
}
impl ModelProfile {
    pub fn new() -> Self {
        Self::with_workload_limits(WorkloadLimits::default())
    }

    /// Configure retention at model construction. Zero partitions disables
    /// index retention; zero points disables per-point reports. Aggregate
    /// coverage and actual selection coordinates remain available.
    pub fn with_workload_limits(limits: WorkloadLimits) -> Self {
        let id = NEXT_PROFILE
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .expect("model profile identities exhausted");
        Self(Rc::new(Owner {
            id,
            limits,
            point_usage: Rc::new(Cell::new(0)),
            omitted_points: Cell::new(0),
            #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
            packed_rows: RefCell::new(packed::RowsBank::default()),
            state: RefCell::new(State {
                groups: vec![Group {
                    name: String::new(),
                    counts: [FamilyState::default(); FAMILY_COUNT],
                }],
                names: BTreeMap::from([(String::new(), 0)]),
                workloads: Vec::new(),
                workload_evictions: 0,
            }),
        }))
    }
    pub fn context(&self) -> ProfileContext {
        ProfileContext {
            model: self.clone(),
            group: 0,
        }
    }

    /// Register a root coordinate and its fixed context outside dispatch. The
    /// same declaration reuses a workload while it remains indexed. Different phase, fixed
    /// facts, domain or proven row relations get separate sparse observations.
    /// A declaration with no row bindings still reports ordinary exact tuning.
    pub fn workload(
        &self,
        axis: impl Into<String>,
        domain: RangeInclusive<u64>,
        partition: WorkloadPartition,
        rows: &[PackedRowBinding],
    ) -> Result<WorkloadProfile> {
        let axis = axis.into();
        ensure!(!axis.is_empty(), "workload axis name must be nonempty");
        ensure!(
            !domain.is_empty() && *domain.start() > 0,
            "workload domain must be positive and nonempty"
        );
        let partition = partition.normalize()?;
        let mut state = self.0.state.borrow_mut();
        let mut bindings = vec![None; state.groups.len()];
        for binding in rows {
            ensure!(
                binding.site.profile == self.0.id,
                "workload row binding belongs to another model profile"
            );
            ensure!(binding.scale > 0, "workload row scale must be positive");
            let slot = bindings
                .get_mut(binding.site.group)
                .context("workload row binding has an invalid group")?;
            ensure!(
                slot.is_none_or(|scale| scale == binding.scale),
                "workload group has conflicting row relations"
            );
            *slot = Some(binding.scale);
        }
        if let Some(existing) = state.workloads.iter().find(|workload| {
            workload.axis == axis
                && workload.domain == domain
                && workload.partition == partition
                && workload.rows == bindings
        }) {
            return Ok(WorkloadProfile {
                model: self.clone(),
                workload: Rc::clone(existing),
            });
        }
        let workload = Rc::new(WorkloadState {
            axis,
            domain,
            partition,
            rows: bindings,
            points: RefCell::new(BTreeMap::new()),
            #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
            packed: RefCell::new(packed::Bank::default()),
        });
        if self.0.limits.partitions > 0 {
            if state.workloads.len() == self.0.limits.partitions {
                state.workloads.remove(0);
                state.workload_evictions = state.workload_evictions.saturating_add(1);
            }
            state.workloads.push(Rc::clone(&workload));
        }
        Ok(WorkloadProfile {
            model: self.clone(),
            workload,
        })
    }

    /// Release indexed runtime data and reset aggregate selection counts while
    /// preserving construction groups and captured sites. Live scopes and
    /// previously retired workload handles remain usable; their point leases
    /// release only when their final owner drops. Exact caches are separate.
    /// Bank histories clear with their banks; model-lifetime workload retirement
    /// and point-omission counters remain cumulative.
    pub fn clear(&self) {
        let mut state = self.0.state.borrow_mut();
        for group in &mut state.groups {
            group.counts = [FamilyState::default(); FAMILY_COUNT];
        }
        for workload in &state.workloads {
            *workload.points.borrow_mut() = BTreeMap::new();
            #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
            {
                *workload.packed.borrow_mut() = packed::Bank::default();
            }
        }
        state.workloads = Vec::new();
        #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
        {
            *self.0.packed_rows.borrow_mut() = packed::RowsBank::default();
        }
    }

    pub fn stats(&self) -> ModelProfileStats {
        use core::mem::size_of;
        let state = self.0.state.borrow();
        let mut stats = ModelProfileStats {
            limits: self.0.limits,
            groups: state.groups.len(),
            partitions: state.workloads.len(),
            live_points: self.0.point_usage.get(),
            workload_evictions: state.workload_evictions,
            omitted_points: self.0.omitted_points.get(),
            estimated_bytes: size_of::<Owner>()
                + state.groups.capacity() * size_of::<Group>()
                + state.groups.iter().map(|group| group.name.capacity()).sum::<usize>()
                + state
                    .names
                    .keys()
                    .map(|name| size_of::<(String, usize)>() + 3 * size_of::<usize>() + name.capacity())
                    .sum::<usize>()
                + state.workloads.capacity() * size_of::<Rc<WorkloadState>>(),
            ..ModelProfileStats::default()
        };
        for workload in &state.workloads {
            stats.estimated_bytes += size_of::<WorkloadState>()
                + workload.axis.capacity()
                + workload.partition.phase.capacity()
                + workload.partition.context.capacity() * size_of::<(String, String)>()
                + workload
                    .partition
                    .context
                    .iter()
                    .map(|(name, value)| name.capacity() + value.capacity())
                    .sum::<usize>()
                + workload.rows.capacity() * size_of::<Option<u64>>();
            let points = workload.points.borrow();
            stats.indexed_points += points.len();
            stats.estimated_bytes += points
                .values()
                .map(|point| {
                    size_of::<PointState>()
                        + size_of::<(u64, Rc<RefCell<PointState>>)>()
                        + 3 * size_of::<usize>()
                        + point.borrow().groups.capacity() * size_of::<GroupCounts>()
                })
                .sum::<usize>();
            #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
            {
                workload.packed.borrow().add_stats(&mut stats);
            }
        }
        #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
        {
            self.0.packed_rows.borrow().add_stats(&mut stats);
        }
        stats
    }

    /// Snapshot cumulative successful enabled calls. Reports allocate only when
    /// requested; runtime updates use numeric family/group indexes. Point reports
    /// retain exact-cache and predicted provenance separately from measurements.
    pub fn report(&self) -> ModelProfileReport {
        let state = self.0.state.borrow();
        let names: Vec<_> = state.groups.iter().map(|group| group.name.as_str()).collect();
        let mut report = ModelProfileReport {
            groups: group_reports(&names, state.groups.iter().map(|group| &group.counts)),
            ..ModelProfileReport::default()
        };
        for workload in &state.workloads {
            report.workloads.push(WorkloadReport {
                axis: workload.axis.clone(),
                domain: workload.domain.clone(),
                partition: workload.partition.clone(),
                points: workload
                    .points
                    .borrow()
                    .iter()
                    .map(|(&extent, point)| WorkloadPointReport {
                        extent,
                        groups: group_reports(&names, point.borrow().groups.iter()),
                    })
                    .collect(),
                #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
                packed: workload.packed.borrow().reports(),
            });
            #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
            {
                let bank = workload.packed.borrow();
                let (profiles, observations) = bank.counts();
                report.packed_profiles += profiles;
                report.packed_observations += observations;
            }
        }
        #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
        {
            let bank = self.0.packed_rows.borrow();
            report.automatic_packed = bank.reports();
            report.packed_profiles += report.automatic_packed.len();
            report.packed_observations += report
                .automatic_packed
                .iter()
                .map(|entry| entry.observations.len())
                .sum::<usize>();
            report.automatic_packed_evictions = bank.evictions;
            report.automatic_sample_evictions = bank.sample_evictions;
        }
        report
    }
}

/// One retained construction group. Child names resolve only during model
/// construction; every forward uses this numeric handle. Nested groups inherit
/// the current workload coordinate when they belong to the same model profile.
#[derive(Clone)]
pub struct ProfileContext {
    model: ModelProfile,
    group: usize,
}
impl fmt::Debug for ProfileContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ProfileContext").field(&self.site()).finish()
    }
}
impl ProfileContext {
    pub fn site(&self) -> ProfileSite {
        ProfileSite {
            profile: self.model.0.id,
            group: self.group,
        }
    }
    pub fn root(&self) -> Self {
        self.model.context()
    }
    /// Register an execution owner's proven row relationships after its child
    /// groups have been constructed. Sites must belong to this model profile.
    pub fn workload(
        &self,
        axis: impl Into<String>,
        domain: RangeInclusive<u64>,
        partition: WorkloadPartition,
        rows: &[PackedRowBinding],
    ) -> Result<WorkloadProfile> {
        self.model.workload(axis, domain, partition, rows)
    }
    pub fn child(&self, component: impl Into<String>) -> Self {
        let component = component.into();
        if component.is_empty() {
            return self.clone();
        }
        let mut state = self.model.0.state.borrow_mut();
        let parent = &state.groups[self.group].name;
        let name = if parent.is_empty() {
            component
        } else {
            format!("{parent}.{component}")
        };
        let group = match state.names.get(&name) {
            Some(&group) => group,
            None => {
                let group = state.groups.len();
                state.groups.push(Group {
                    name: name.clone(),
                    counts: [FamilyState::default(); FAMILY_COUNT],
                });
                state.names.insert(name, group);
                group
            }
        };
        Self {
            model: self.model.clone(),
            group,
        }
    }
    pub fn scope<F: Future>(&self, forward: impl FnOnce() -> F) -> impl Future<Output = F::Output> {
        CONTEXT.scope(self.clone(), async move { forward().await })
    }
}

struct WorkloadState {
    axis: String,
    domain: RangeInclusive<u64>,
    partition: WorkloadPartition,
    rows: Vec<Option<u64>>,
    points: RefCell<BTreeMap<u64, Rc<RefCell<PointState>>>>,
    #[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
    packed: RefCell<packed::Bank>,
}
struct PointState {
    groups: Vec<GroupCounts>,
    usage: Rc<Cell<usize>>,
}
impl Drop for PointState {
    fn drop(&mut self) {
        self.usage.set(self.usage.get() - 1);
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
enum ScopeOrigin {
    Explicit,
    Step,
    Automatic,
}
#[derive(Clone)]
struct WorkloadScope {
    profile: u64,
    origin: ScopeOrigin,
    #[cfg(any(all(feature = "ggml", any(feature = "cuda", feature = "hip")), test))]
    workload: Rc<WorkloadState>,
    point: Option<Rc<RefCell<PointState>>>,
    #[cfg(any(all(feature = "ggml", any(feature = "cuda", feature = "hip")), test))]
    extent: u64,
}

/// A retained, explicit root workload coordinate. The caller supplies the
/// actual root extent, phase and fixed facts. Native `AxisSweep` additionally
/// validates actual root metadata before entering this scope. Family preparation
/// always uses current resources and independently checks the bound row relation.
#[derive(Clone)]
pub struct WorkloadProfile {
    model: ModelProfile,
    workload: Rc<WorkloadState>,
}
impl fmt::Debug for WorkloadProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkloadProfile")
            .field("profile", &self.model)
            .field("axis", &self.workload.axis)
            .field("partition", &self.workload.partition)
            .finish()
    }
}
impl WorkloadProfile {
    pub async fn scope_at<T, F: Future<Output = Result<T>>>(
        &self,
        extent: u64,
        forward: impl FnOnce() -> F,
    ) -> Result<T> {
        self.scope(extent, ScopeOrigin::Explicit, forward).await
    }

    async fn scope<T, F: Future<Output = Result<T>>>(
        &self,
        extent: u64,
        origin: ScopeOrigin,
        forward: impl FnOnce() -> F,
    ) -> Result<T> {
        // Bypass is stronger than collection: no point, bank or counters are
        // created, even when this is a workload's first numerical invocation.
        if matches!(super::requested_policy(), TuningPolicy::Bypass) {
            // An inner explicit tuning scope may re-enable selection. It must
            // not inherit a different outer point that this call superseded.
            return self
                .model
                .context()
                .scope(|| WORKLOAD.scope(None, async { forward().await }))
                .await;
        }
        ensure!(
            self.workload.domain.contains(&extent),
            "workload extent is outside its declared domain"
        );
        let point = {
            let mut points = self.workload.points.borrow_mut();
            if let Some(point) = points.get(&extent) {
                Some(Rc::clone(point))
            } else if self.model.0.point_usage.get() >= self.model.0.limits.points {
                self.model
                    .0
                    .omitted_points
                    .set(self.model.0.omitted_points.get().saturating_add(1));
                None
            } else {
                let group_count = self.model.0.state.borrow().groups.len();
                let point = Rc::new(RefCell::new(PointState {
                    groups: vec![[FamilyState::default(); FAMILY_COUNT]; group_count],
                    usage: Rc::clone(&self.model.0.point_usage),
                }));
                self.model.0.point_usage.set(self.model.0.point_usage.get() + 1);
                points.insert(extent, Rc::clone(&point));
                Some(point)
            }
        };
        let scope = WorkloadScope {
            profile: self.model.0.id,
            origin,
            #[cfg(any(all(feature = "ggml", any(feature = "cuda", feature = "hip")), test))]
            workload: Rc::clone(&self.workload),
            point,
            #[cfg(any(all(feature = "ggml", any(feature = "cuda", feature = "hip")), test))]
            extent,
        };
        self.model
            .context()
            .scope(|| WORKLOAD.scope(Some(scope), async { forward().await }))
            .await
    }
}

/// Use a retained execution-owner workload unless the caller has explicitly
/// scoped the same model. Descriptive preparation steps may be replaced by the
/// owner's proven binding. Pass `None` at an unsupported execution boundary to
/// suspend any inherited automatic coordinate; explicit caller scopes remain.
/// The resolved workload stays with this future across polls and destruction,
/// even if a pending future later resumes under a different caller scope.
///
/// All scope origins share the model's live point-report budget (64 by default).
/// Later extents still update aggregate model coverage and use the actual root
/// coordinate for selection, without allocating another diagnostic point.
/// This is not a traffic histogram. Measured anchors remain under the caller's
/// explicit preparation budget; ordinary Heuristic execution adds none.
pub async fn with_default_workload<T, F: Future<Output = Result<T>>>(
    workload: Option<(&WorkloadProfile, u64)>,
    forward: impl FnOnce() -> F,
) -> Result<T> {
    if matches!(super::requested_policy(), TuningPolicy::Bypass) {
        return match workload {
            Some((workload, extent)) => workload.scope(extent, ScopeOrigin::Automatic, forward).await,
            None => WORKLOAD.scope(None, async { forward().await }).await,
        };
    }
    let inherited = WORKLOAD.try_with(Clone::clone).flatten();
    if inherited.as_ref().is_some_and(|scope| {
        scope.origin == ScopeOrigin::Explicit
            && workload.is_none_or(|(workload, _)| workload.model.0.id == scope.profile)
    }) {
        let context = CONTEXT.try_with(Clone::clone);
        let context = match workload {
            Some((workload, _)) => Some(
                context
                    .filter(|context| context.model.0.id == workload.model.0.id)
                    .unwrap_or_else(|| workload.model.context()),
            ),
            None => context,
        };
        let forward = || WORKLOAD.scope(inherited, async { forward().await });
        if let Some(context) = context {
            return context.scope(forward).await;
        }
        return forward().await;
    }
    match workload {
        Some((workload, extent)) => workload.scope(extent, ScopeOrigin::Automatic, forward).await,
        None => {
            let inherited = inherited.filter(|scope| scope.origin != ScopeOrigin::Automatic);
            let context = inherited.as_ref().and_then(|_| CONTEXT.try_with(Clone::clone));
            let forward = || WORKLOAD.scope(inherited, async { forward().await });
            match context {
                Some(context) => context.scope(forward).await,
                None => forward().await,
            }
        }
    }
}

/// Sparse selection at a model execution boundary. This does not change tuning
/// effort: only an explicitly measured policy can time candidates.
#[derive(Clone, Copy, Debug, Default)]
pub enum ModelTuning<'a> {
    /// Use eligible operations' actual axes, without a special model-root binding.
    #[default]
    Automatic,
    /// Prefer a retained, proven root binding for this execution.
    Workload(&'a WorkloadProfile, u64),
    /// Disable automatic sparse selection for this execution. Explicit caller
    /// operation/root profiles and ordinary exact/heuristic tuning remain valid.
    Exact,
}
impl ModelTuning<'_> {
    /// Enter only while this future is polled. An unsupported automatic root is
    /// cleared; explicit caller scopes retain the existing precedence.
    /// Nested boundaries choose their own policy and restore the enclosing one
    /// on return or cancellation. These choices never override `without_tuning`;
    /// explicitly nested effort scopes retain their existing precedence.
    pub async fn scope<T, F: Future<Output = Result<T>>>(self, forward: impl FnOnce() -> F) -> Result<T> {
        let workload = match self {
            Self::Workload(profile, extent) => Some((profile, extent)),
            _ => None,
        };
        let enabled = !matches!(self, Self::Exact);
        AUTOMATIC_ROWS
            .scope(enabled, with_default_workload(workload, forward))
            .await
    }
}

clumsy_runtime::task_local! { static AUTOMATIC_ROWS: bool; }

#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
fn automatic_rows_enabled() -> bool {
    AUTOMATIC_ROWS.try_with(|enabled| *enabled).unwrap_or(true)
}

/// Attach actual execution-owner workload facts at a preparation step. Metadata
/// construction is lazy and skipped without an enabled model profile. This
/// records exact-family outcomes; it does not invent sparse row relationships.
/// An absent scalar axis suspends any inherited coordinate for the step, while
/// retaining aggregate model coverage. The preparation owner reports its full
/// per-lane facts separately.
pub async fn with_workload_step<T, F: Future<Output = Result<T>>>(
    step: impl FnOnce() -> WorkloadStep,
    forward: impl FnOnce() -> F,
) -> Result<T> {
    let Some(context) = CONTEXT.try_with(Clone::clone) else {
        return forward().await;
    };
    if matches!(super::requested_policy(), TuningPolicy::Bypass) {
        return WORKLOAD.scope(None, async { forward().await }).await;
    }
    let step = step();
    match step.axis {
        Some((axis, extent)) => {
            let workload = context.model.workload(axis, 1..=u64::MAX, step.partition, &[])?;
            workload.scope(extent, ScopeOrigin::Step, forward).await
        }
        None => WORKLOAD.scope(None, async { forward().await }).await,
    }
}

clumsy_runtime::task_local! { static CONTEXT: ProfileContext; }
clumsy_runtime::task_local! { static WORKLOAD: Option<WorkloadScope>; }
struct Invocation {
    family: ProfileFamily,
    selection: Cell<Option<ProfileFamily>>,
}
clumsy_runtime::task_local! { static INVOCATION: Invocation; }

pub(crate) fn current_profile_site() -> Option<ProfileSite> {
    CONTEXT.try_with(ProfileContext::site)
}
fn active_context() -> Option<ProfileContext> {
    CONTEXT
        .try_with(|context| (!matches!(super::requested_policy(), TuningPolicy::Bypass)).then(|| context.clone()))
        .flatten()
}
fn current_workload(context: &ProfileContext) -> Option<WorkloadScope> {
    WORKLOAD
        .try_with(Clone::clone)
        .flatten()
        .filter(|scope| scope.profile == context.model.0.id)
}
fn update(context: &ProfileContext, family: ProfileFamily, change: impl Fn(&mut FamilyState)) {
    {
        let mut state = context.model.0.state.borrow_mut();
        change(&mut state.groups[context.group].counts[family as usize]);
    }
    if let Some(workload) = current_workload(context)
        && let Some(point) = workload.point
    {
        let mut point = point.borrow_mut();
        if point.groups.len() <= context.group {
            point
                .groups
                .resize(context.group + 1, [FamilyState::default(); FAMILY_COUNT]);
        }
        change(&mut point.groups[context.group][family as usize]);
    }
}
fn mark_selection(family: ProfileFamily) {
    INVOCATION.try_with(|invocation| {
        if invocation.family == family
            || (invocation.family == ProfileFamily::Matmul && family == ProfileFamily::PackedMatmul)
        {
            invocation.selection.set(Some(family));
        }
    });
}
#[cfg(any(feature = "cuda", feature = "hip", test))]
fn record_selection(context: &ProfileContext, family: ProfileFamily, provenance: ProfileProvenance) {
    record_selection_at(context, family, provenance, PredictionCoordinate::WorkloadRoot);
}
#[cfg(any(feature = "cuda", feature = "hip", test))]
fn record_selection_at(
    context: &ProfileContext,
    family: ProfileFamily,
    provenance: ProfileProvenance,
    coordinate: PredictionCoordinate,
) {
    update(context, family, |state| {
        state.counts.selection(provenance);
        state.last = Some(provenance);
        state.prediction_coordinate = matches!(provenance, ProfileProvenance::Prediction { .. }).then_some(coordinate);
    });
    mark_selection(family);
}
#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) fn dense_outcome(provenance: ProfileProvenance) {
    if let Some(context) = active_context() {
        record_selection(&context, ProfileFamily::Matmul, provenance);
    }
}
#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
pub(super) fn packed_outcome(provenance: ProfileProvenance) {
    if let Some(context) = active_context() {
        record_selection_at(
            &context,
            ProfileFamily::PackedMatmul,
            provenance,
            PredictionCoordinate::PackedRows,
        );
    }
}
pub(crate) fn unenrolled(family: ProfileFamily) {
    if let Some(context) = active_context() {
        update(&context, family, |state| state.counts.unenrolled += 1);
    }
}

/// Observe a numerical owner without inferring coverage from global counters.
/// The marker follows this future, so interleaved forwards cannot mark each
/// other as enrolled. No marker or state is constructed when the scope is absent.
pub(crate) async fn observe<T, F: Future<Output = Result<T>>>(
    family: ProfileFamily,
    forward: impl FnOnce() -> F,
) -> Result<T> {
    let Some(context) = active_context() else {
        return forward().await;
    };
    let (result, selection) = INVOCATION
        .scope(
            Invocation {
                family,
                selection: Cell::new(None),
            },
            async {
                let result = forward().await;
                let mut selection = INVOCATION.with(|invocation| invocation.selection.get());
                if result.is_ok() && selection.is_none() {
                    update(&context, family, |state| state.counts.unenrolled += 1);
                    // A nested re-entry may already have reported this ordinary path.
                    // Propagate that fact without turning it into measured provenance.
                    selection = Some(family);
                }
                (result, selection)
            },
        )
        .await;
    if let Some(selection) = selection {
        mark_selection(selection);
    }
    result
}

fn group_reports<'a>(names: &[&str], groups: impl IntoIterator<Item = &'a GroupCounts>) -> Vec<ProfileGroupReport> {
    groups
        .into_iter()
        .enumerate()
        .filter_map(|(index, group)| {
            let families: Vec<_> = FAMILIES
                .into_iter()
                .zip(group)
                .filter_map(|(family, state)| {
                    (!state.counts.is_empty()).then_some(FamilyProfileReport {
                        family,
                        counts: state.counts,
                        last: state.last,
                        prediction_coordinate: state.prediction_coordinate,
                    })
                })
                .collect();
            (!families.is_empty()).then(|| ProfileGroupReport {
                name: names[index].into(),
                families,
            })
        })
        .collect()
}

#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) unsafe fn execute<I>(
    family: ProfileFamily,
    runtime: &mut clumsy_kernels::ModuleRuntime<'_>,
    cache: &Rc<RefCell<clumsy_kernels::autotune::TuningCache<I>>>,
    args: &I::Args,
    level: crate::TuningLevel,
) -> Result<I>
where
    I: for<'a> clumsy_kernels::autotune::AutotunableImpl<Runtime<'a> = clumsy_kernels::ModuleRuntime<'a>> + 'static,
    I::Key: 'static,
{
    use clumsy_kernels::autotune::TuningOptions;
    let Some(context) = active_context() else {
        // SAFETY: the caller retains the same current family invocation guards.
        return unsafe { runtime.execute_tuned(cache, args, TuningOptions::new(level)) };
    };
    // SAFETY: the ordinary family scheduler and current bindings are unchanged.
    let outcome = unsafe { runtime.execute_observed(cache, args, TuningOptions::new(level))? };
    record_selection(&context, family, outcome.provenance);
    Ok(outcome.parameters)
}
