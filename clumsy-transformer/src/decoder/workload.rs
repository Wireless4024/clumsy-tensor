//! Bounded traffic geometry, separate from hardware-specific tuning records.
use super::{
    DecoderConfig,
    PreparationCase,
    ReplayStats,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Result,
    U24,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    cell::RefCell,
    num::{
        NonZeroU64,
        NonZeroUsize,
    },
    rc::Rc,
};

/// Maximum number of lanes the workload observer can record in a single shape.
pub const MAX_LANES: usize = 64;
const MAX_ENTRIES: usize = 256;
/// Upper bound for a serialized workload snapshot. Read one extra byte to detect truncation.
pub const MAX_JSON_BYTES: usize = 2 * 1024 * 1024;

fn check_json_size(json: &str) -> Result<()> {
    ensure!(json.len() <= MAX_JSON_BYTES, "workload snapshot exceeds 2 MiB");
    Ok(())
}

/// Collection costs are bounded independently of request count and context size.
/// Sampling is a deterministic stride over successful appends. Every decay
/// interval halves retained sample counts; lifetime counters are not decayed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadConfig {
    pub max_entries: usize,
    pub max_lanes: usize,
    pub sample_every: u64,
    pub decay_interval: u64,
}
impl Default for WorkloadConfig {
    fn default() -> Self {
        Self {
            max_entries: 64,
            max_lanes: 16,
            sample_every: 1,
            decay_interval: 4096,
        }
    }
}
impl WorkloadConfig {
    fn validate(self) -> Result<()> {
        ensure!(
            (1..=MAX_ENTRIES).contains(&self.max_entries),
            "workload entry limit must be 1..=256"
        );
        ensure!(
            (1..=MAX_LANES).contains(&self.max_lanes),
            "workload lane limit must be 1..=64"
        );
        ensure!(
            self.sample_every > 0 && self.decay_interval > 0,
            "workload intervals must be positive"
        );
        Ok(())
    }
}

/// An application-selected identity for the resolved model, formats and runtime
/// preferences. It must change when those inputs change. Geometry observations
/// only propose experiments: they never authorize sharing measured recipes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadIdentity {
    pub model: Box<str>,
    pub lane_count: u32,
    pub max_seq_len: u32,
    pub block_size: u32,
}
impl WorkloadIdentity {
    pub fn new(model: impl Into<Box<str>>, decoder: DecoderConfig) -> Self {
        Self {
            model: model.into(),
            lane_count: decoder.lane_count,
            max_seq_len: decoder.max_seq_len,
            block_size: decoder.block_size,
        }
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            !self.model.is_empty() && self.model.len() <= 512,
            "workload model identity must contain 1..=512 bytes"
        );
        ensure!(
            self.lane_count > 0 && self.max_seq_len > 0 && self.block_size > 0,
            "invalid workload layout"
        );
        Ok(())
    }
}

/// Supplied includes prompt tails and manual appends, even when Q=1. Only the
/// scheduler can identify generated feedback; B>1 feedback uses the batch route.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkloadRole {
    #[default]
    Supplied,
    Generated,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkloadRoute {
    Append,
    Generated,
    Forward,
}
impl WorkloadRole {
    /// Only a single feedback lane takes the generated-token entry. For a
    /// mixed batch the first role suffices: every multi-lane call is batched.
    pub(super) fn route(self, lanes: usize) -> WorkloadRoute {
        if self == Self::Generated && lanes == 1 {
            WorkloadRoute::Generated
        } else {
            WorkloadRoute::Append
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadLane {
    pub role: WorkloadRole,
    pub context_tokens: u32,
    pub new_tokens: u32,
}
/// Physical binding and conditioning are execution facts, not snapshot keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenLane {
    pub lane: u32,
    pub shape: WorkloadLane,
    pub conditioned: bool,
}
impl TokenLane {
    pub(super) fn new(
        lane: u32,
        role: WorkloadRole,
        context_tokens: u32,
        new_tokens: usize,
        conditioned: bool,
    ) -> Self {
        Self {
            lane,
            shape: WorkloadLane {
                role,
                context_tokens,
                new_tokens: new_tokens as u32,
            },
            conditioned,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadShape {
    pub route: WorkloadRoute,
    pub all_logits: bool,
    /// A prepared/conditioned input cannot be reconstructed from text lengths.
    pub conditioned: bool,
    /// Preserve pairings and execution order, without physical lane/request IDs.
    pub lanes: Box<[WorkloadLane]>,
}

impl WorkloadShape {
    fn validate(&self, identity: &WorkloadIdentity, max_lanes: usize) -> Result<()> {
        ensure!(
            !self.lanes.is_empty() && self.lanes.len() <= max_lanes && self.lanes.len() <= identity.lane_count as usize,
            "invalid workload lane count"
        );
        for lane in &self.lanes {
            ensure!(
                lane.new_tokens > 0
                    && lane
                        .context_tokens
                        .checked_add(lane.new_tokens)
                        .is_some_and(|end| end <= identity.max_seq_len),
                "invalid workload context"
            );
            ensure!(
                lane.role != WorkloadRole::Generated || lane.new_tokens == 1,
                "generated workload must append one token"
            );
        }
        ensure!(
            self.route != WorkloadRoute::Generated
                || (self.lanes[0].role.route(self.lanes.len()) == self.route && !self.all_logits),
            "invalid generated route"
        );
        ensure!(
            self.route != WorkloadRoute::Forward
                || (self.lanes.len() == 1
                    && self.lanes[0].context_tokens == 0
                    && self.lanes[0].role == WorkloadRole::Supplied),
            "invalid full-forward route"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadCounts {
    pub eager: u64,
    pub captures: u64,
    pub replays: u64,
}
impl WorkloadCounts {
    pub fn samples(self) -> u64 {
        self.eager.saturating_add(self.captures).saturating_add(self.replays)
    }
    fn decay(&mut self) {
        self.eager /= 2;
        self.captures /= 2;
        self.replays /= 2;
    }
    fn record(&mut self, before: ReplayStats, after: ReplayStats) {
        let count = if after.captures > before.captures {
            &mut self.captures
        } else if after.replays > before.replays {
            &mut self.replays
        } else {
            &mut self.eager
        };
        *count = count.saturating_add(1);
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadEntry {
    /// Latest actual member of this joint logarithmic bucket, never a Cartesian
    /// combination of independent marginal distributions.
    pub shape: WorkloadShape,
    pub counts: WorkloadCounts,
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadTotals {
    pub steps: u64,
    /// Committed input tokens, not sampled output tokens.
    pub appended_tokens: u64,
    pub sampled_steps: u64,
    pub oversized_steps: u64,
    pub evictions: u64,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadSnapshot {
    pub version: u32,
    pub identity: WorkloadIdentity,
    pub config: WorkloadConfig,
    pub totals: WorkloadTotals,
    pub entries: Vec<WorkloadEntry>,
}
impl WorkloadSnapshot {
    /// Serialize a snapshot for later restoration by [`WorkloadObserver::from_json`].
    pub fn to_json(&self) -> Result<String> {
        self.validate()?;
        let json = serde_json::to_string(self)?;
        check_json_size(&json)?;
        Ok(json)
    }
    fn validate(&self) -> Result<()> {
        ensure!(self.version == 1, "unsupported workload snapshot version");
        self.config.validate()?;
        self.identity.validate()?;
        ensure!(
            self.entries.len() <= self.config.max_entries,
            "too many workload entries"
        );
        ensure!(
            self.totals.sampled_steps <= self.totals.steps && self.totals.oversized_steps <= self.totals.steps,
            "invalid workload totals"
        );
        for (index, entry) in self.entries.iter().enumerate() {
            let shape = &entry.shape;
            shape.validate(&self.identity, self.config.max_lanes)?;
            ensure!(
                entry.counts.samples() > 0 && entry.counts.samples() <= self.totals.sampled_steps,
                "invalid workload frequency"
            );
            ensure!(
                !self.entries[..index].iter().any(|old| same_bucket(
                    &old.shape,
                    shape.route,
                    shape.all_logits,
                    shape.conditioned,
                    &shape.lanes
                )),
                "duplicate workload bucket"
            );
        }
        Ok(())
    }

    /// Choose frequent representable cases before allocating prompt buffers.
    /// Unsupported joint shapes remain in the snapshot and are counted separately.
    pub fn plan(&self, budget: PreparationBudget) -> Result<WorkloadPlan> {
        self.plan_with_seeds(budget, &[], None)
    }

    /// Reserve part of the existing case/token budget for explicit experiments,
    /// then fill remaining capacity from observed frequency. Seeds are visited
    /// in caller order; exact duplicate shapes consume no additional work.
    /// At most 256 seed inputs with at most 64 lanes each are accepted, subject
    /// to the decoder identity. Collection limits do not restrict seed coverage.
    ///
    /// `None` disables seed priority, not validation or coverage accounting. A matching observation
    /// can cover another seed in the frequency pass, preserving its real counts.
    /// Synthetic cases never enter the snapshot or acquire observed frequency.
    /// No operation M is converted to model Q: callers supply complete shapes.
    pub fn plan_with_seeds(
        &self,
        budget: PreparationBudget,
        seeds: &[WorkloadShape],
        reservation: Option<SeedReservation>,
    ) -> Result<WorkloadPlan> {
        self.validate()?;
        ensure!(
            budget.max_cases > 0 && budget.max_tokens > 0 && budget.max_lanes > 0,
            "preparation budgets must be positive"
        );
        ensure!(
            reservation
                .is_none_or(|r| r.max_cases.get() <= budget.max_cases && r.max_tokens.get() <= budget.max_tokens),
            "seed reservation must fit the preparation budget"
        );
        ensure!(
            seeds.len() <= MAX_ENTRIES,
            "preparation accepts at most 256 seed inputs"
        );
        let mut unique = Vec::new();
        let mut plan = WorkloadPlan::default();
        for seed in seeds {
            seed.validate(&self.identity, MAX_LANES)?;
            if unique.contains(&seed) {
                plan.seeds.duplicates += 1;
            } else {
                unique.push(seed);
            }
        }
        let mut reserved_cases = 0;
        let mut reserved_tokens = 0;
        for &shape in &unique {
            let Some(mut case) = PlannedWorkload::lower(shape, budget.prefill_chunk_size) else {
                plan.seeds.unsupported += 1;
                continue;
            };
            let Some(reservation) = reservation else { continue };
            let tokens = case.tokens();
            if reserved_cases >= reservation.max_cases.get()
                || tokens > reservation.max_tokens.get().saturating_sub(reserved_tokens)
                || !plan.fits(&case, budget)
            {
                continue;
            }
            if let Some(entry) = self.entries.iter().find(|entry| &entry.shape == shape) {
                case.counts = entry.counts;
                case.origin = PlannedWorkloadOrigin::ObservedAndSeed;
            }
            plan.push(case);
            reserved_cases += 1;
            reserved_tokens += tokens;
        }
        let mut entries = self.entries.iter().collect::<Vec<_>>();
        entries.sort_by_key(|entry| std::cmp::Reverse(entry.counts.samples()));
        for entry in entries {
            if plan.cases.iter().any(|case| case.shape == entry.shape) {
                continue;
            }
            let Some(mut case) = PlannedWorkload::lower(&entry.shape, budget.prefill_chunk_size) else {
                plan.unsupported_entries += 1;
                continue;
            };
            if !plan.fits(&case, budget) {
                plan.budget_skipped_entries += 1;
                continue;
            }
            case.counts = entry.counts;
            case.origin = if unique.contains(&&entry.shape) {
                PlannedWorkloadOrigin::ObservedAndSeed
            } else {
                PlannedWorkloadOrigin::Observed
            };
            plan.push(case);
        }
        plan.seeds.covered = unique
            .iter()
            .filter(|shape| plan.cases.iter().any(|case| &case.shape == **shape))
            .count();
        plan.seeds.budget_skipped = unique.len() - plan.seeds.covered - plan.seeds.unsupported;
        Ok(plan)
    }
}

/// Bounds actual prompt-plus-feedback work, not a wall-clock or byte estimate.
/// The existing decoder still enforces live cache capacity and model limits.
#[derive(Clone, Copy, Debug)]
pub struct PreparationBudget {
    pub max_cases: usize,
    pub max_tokens: u64,
    pub max_lanes: usize,
    pub prefill_chunk_size: NonZeroUsize,
}
/// Caps on the seed-priority pass within the global preparation budget.
/// Unused capacity is available to observations.
#[derive(Clone, Copy, Debug)]
pub struct SeedReservation {
    pub max_cases: NonZeroUsize,
    pub max_tokens: NonZeroU64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannedWorkloadOrigin {
    Observed,
    Seed,
    ObservedAndSeed,
}
#[derive(Clone, Debug)]
pub struct PlannedWorkload {
    pub shape: WorkloadShape,
    pub origin: PlannedWorkloadOrigin,
    /// Original decayed bucket counts for observed cases; zero for seed-only
    /// cases. Seed selection never changes or invents observed frequency.
    pub counts: WorkloadCounts,
    pub prompt_lengths: Box<[u32]>,
    pub prefill_chunk_size: NonZeroUsize,
    pub decode_steps: u32,
}
impl PlannedWorkload {
    fn lower(shape: &WorkloadShape, chunk: NonZeroUsize) -> Option<Self> {
        let initial = shape.route == WorkloadRoute::Append
            && shape
                .lanes
                .iter()
                .all(|lane| lane.role == WorkloadRole::Supplied && lane.context_tokens == 0);
        // Preparation routes single feedback through Generated, and multiple
        // lanes through Append. Preserve that distinction in a proposed case.
        let decode = shape.route == WorkloadRole::Generated.route(shape.lanes.len())
            && shape
                .lanes
                .iter()
                .all(|lane| lane.role == WorkloadRole::Generated && lane.context_tokens > 0 && lane.new_tokens == 1);
        if shape.conditioned || shape.all_logits || !(initial || decode) {
            return None;
        }
        let prompt_lengths = shape
            .lanes
            .iter()
            .map(|lane| if initial { lane.new_tokens } else { lane.context_tokens })
            .collect::<Box<[_]>>();
        Some(Self {
            shape: shape.clone(),
            origin: PlannedWorkloadOrigin::Seed,
            counts: WorkloadCounts::default(),
            prefill_chunk_size: NonZeroUsize::new(*prompt_lengths.iter().max()? as usize)?.min(chunk),
            prompt_lengths,
            decode_steps: u32::from(decode),
        })
    }
    fn tokens(&self) -> u64 {
        self.prompt_lengths
            .iter()
            .map(|&length| u64::from(length) + u64::from(self.decode_steps))
            .sum()
    }
}
/// Counts unique seed targets after both selection passes. Covered targets can
/// exceed the priority reservation when observations cover them independently.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SeedPlanReport {
    pub covered: usize,
    pub duplicates: usize,
    pub unsupported: usize,
    pub budget_skipped: usize,
}
#[derive(Clone, Debug, Default)]
pub struct WorkloadPlan {
    pub cases: Vec<PlannedWorkload>,
    pub tokens: u64,
    pub unsupported_entries: usize,
    pub budget_skipped_entries: usize,
    pub seeds: SeedPlanReport,
}
impl WorkloadPlan {
    fn fits(&self, case: &PlannedWorkload, budget: PreparationBudget) -> bool {
        self.cases.len() < budget.max_cases
            && case.prompt_lengths.len() <= budget.max_lanes
            && case.tokens() <= budget.max_tokens.saturating_sub(self.tokens)
            && (case.decode_steps > 0
                || case
                    .prompt_lengths
                    .iter()
                    .all(|&length| length as usize <= budget.prefill_chunk_size.get()))
    }
    fn push(&mut self, case: PlannedWorkload) {
        self.tokens += case.tokens();
        self.cases.push(case);
    }
    /// Materialize fresh model-valid inputs supplied by the application. No
    /// original traffic payload is stored. The decoder validates vocabulary and
    /// capacity before invalidation; tuning still requires an explicit effort.
    pub fn materialize(&self, mut prompt: impl FnMut(usize) -> Result<Vec<U24>>) -> Result<Vec<PreparationCase>> {
        self.cases
            .iter()
            .map(|case| {
                let prompts = case
                    .prompt_lengths
                    .iter()
                    .map(|&length| {
                        let tokens = prompt(length as usize)?;
                        ensure!(
                            tokens.len() == length as usize,
                            "preparation materializer returned the wrong length"
                        );
                        Ok(tokens)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(PreparationCase {
                    prompts,
                    prefill_chunk_size: case.prefill_chunk_size,
                    decode_steps: case.decode_steps,
                })
            })
            .collect()
    }
}

/// A local shared handle retained by a decoder and its generator. Collection is
/// opt-in and independent of tuning effort, including explicit tuning bypass.
/// Snapshot/serialization are explicit; the record path never performs I/O,
/// device synchronization, measurement, graph capture or token-content hashing.
#[derive(Clone)]
pub struct WorkloadObserver(Rc<RefCell<WorkloadSnapshot>>);
impl WorkloadObserver {
    pub fn new(identity: WorkloadIdentity, config: WorkloadConfig) -> Result<Self> {
        identity.validate()?;
        config.validate()?;
        Ok(Self(Rc::new(RefCell::new(WorkloadSnapshot {
            version: 1,
            identity,
            config,
            totals: WorkloadTotals::default(),
            entries: Vec::with_capacity(config.max_entries),
        }))))
    }
    /// Validate a bounded sidecar against the application's current identity.
    /// Save/load outside the token path; this method does not access a filesystem.
    pub fn from_json(expected: &WorkloadIdentity, config: WorkloadConfig, json: &str) -> Result<Self> {
        check_json_size(json)?;
        let mut snapshot: WorkloadSnapshot = serde_json::from_str(json).context("invalid workload snapshot")?;
        snapshot.validate()?;
        ensure!(&snapshot.identity == expected, "workload snapshot identity mismatch");
        ensure!(snapshot.config == config, "workload collection policy mismatch");
        snapshot
            .entries
            .reserve(snapshot.config.max_entries - snapshot.entries.len());
        Ok(Self(Rc::new(RefCell::new(snapshot))))
    }
    pub fn snapshot(&self) -> WorkloadSnapshot {
        self.0.borrow().clone()
    }
    pub(crate) fn check_layout(&self, decoder: DecoderConfig) -> Result<()> {
        let snapshot = self.0.borrow();
        let identity = &snapshot.identity;
        ensure!(
            identity.lane_count == decoder.lane_count
                && identity.max_seq_len == decoder.max_seq_len
                && identity.block_size == decoder.block_size,
            "workload observer layout mismatch"
        );
        Ok(())
    }
    pub(crate) fn record(
        &self,
        route: WorkloadRoute,
        all_logits: bool,
        conditioned: bool,
        lanes: impl ExactSizeIterator<Item = WorkloadLane>,
        execution: (ReplayStats, ReplayStats),
    ) {
        let mut state = self.0.borrow_mut();
        let count = lanes.len();
        let mut values = [WorkloadLane::default(); MAX_LANES];
        let mut tokens = 0u64;
        let mut valid = count <= state.identity.lane_count as usize;
        for (index, lane) in lanes.enumerate() {
            tokens = tokens.saturating_add(u64::from(lane.new_tokens));
            valid &= lane.new_tokens > 0
                && lane
                    .context_tokens
                    .checked_add(lane.new_tokens)
                    .is_some_and(|end| end <= state.identity.max_seq_len);
            if index < MAX_LANES {
                values[index] = lane;
            }
        }
        state.totals.steps = state.totals.steps.saturating_add(1);
        state.totals.appended_tokens = state.totals.appended_tokens.saturating_add(tokens);
        if state.totals.steps.is_multiple_of(state.config.decay_interval) {
            for entry in &mut state.entries {
                entry.counts.decay();
            }
            state.entries.retain(|entry| entry.counts.samples() > 0);
        }
        if !valid || count == 0 || count > state.config.max_lanes {
            state.totals.oversized_steps = state.totals.oversized_steps.saturating_add(1);
            return;
        }
        if !(state.totals.steps - 1).is_multiple_of(state.config.sample_every) {
            return;
        }
        state.totals.sampled_steps = state.totals.sampled_steps.saturating_add(1);
        let lanes = &values[..count];
        let index = state
            .entries
            .iter()
            .position(|entry| same_bucket(&entry.shape, route, all_logits, conditioned, lanes));
        let index = index.unwrap_or_else(|| {
            if state.entries.len() == state.config.max_entries {
                let index = state
                    .entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, entry)| entry.counts.samples())
                    .unwrap()
                    .0;
                state.entries.swap_remove(index);
                state.totals.evictions = state.totals.evictions.saturating_add(1);
            }
            state.entries.push(WorkloadEntry {
                shape: WorkloadShape {
                    route,
                    all_logits,
                    conditioned,
                    lanes: lanes.into(),
                },
                counts: WorkloadCounts::default(),
            });
            state.entries.len() - 1
        });
        let entry = &mut state.entries[index];
        entry.shape.lanes.copy_from_slice(lanes);
        entry.counts.record(execution.0, execution.1);
    }
    pub(crate) fn forward(&self, count: usize, all_logits: bool, conditioned: bool) {
        if let Ok(new_tokens) = u32::try_from(count) {
            self.record(
                WorkloadRoute::Forward,
                all_logits,
                conditioned,
                std::iter::once(WorkloadLane {
                    new_tokens,
                    ..Default::default()
                }),
                (ReplayStats::default(), ReplayStats::default()),
            );
        }
    }
}

fn bucket(value: u32) -> u32 {
    if value == 0 { 0 } else { value.ilog2() + 1 }
}
fn same_bucket(
    shape: &WorkloadShape,
    route: WorkloadRoute,
    all_logits: bool,
    conditioned: bool,
    lanes: &[WorkloadLane],
) -> bool {
    shape.route == route
        && shape.all_logits == all_logits
        && shape.conditioned == conditioned
        && shape.lanes.len() == lanes.len()
        && shape.lanes.iter().zip(lanes).all(|(a, b)| {
            a.role == b.role
                && bucket(a.context_tokens) == bucket(b.context_tokens)
                && bucket(a.new_tokens) == bucket(b.new_tokens)
        })
}

pub(super) enum Traffic<'a> {
    Supplied,
    Scheduled(&'a dyn Fn(usize) -> WorkloadRole),
    Preparation(WorkloadRole),
    Drafted(usize),
}
impl Traffic<'_> {
    pub fn collect(&self) -> bool {
        matches!(self, Self::Scheduled(_) | Self::Supplied)
    }
    pub fn role(&self, index: usize) -> WorkloadRole {
        match self {
            Self::Scheduled(role) => role(index),
            Self::Preparation(role) => *role,
            Self::Drafted(_) => WorkloadRole::Generated,
            Self::Supplied => WorkloadRole::Supplied,
        }
    }
}

#[cfg(test)]
mod tests;
