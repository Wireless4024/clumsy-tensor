//! Whole execution units over the existing allocation, admission and lease owners.
//! Models supply numerical order; no weight payload is read during planning.
use super::{
    Entry,
    ExecutionGroup,
    Group,
    Placement,
    PlacementProfile,
    Residency,
    ResolvedPlacement,
    blocks::{
        self,
        Block,
    },
};
use crate::{
    Result,
    Tensor,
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
    rc::Rc,
};

#[derive(Clone, Debug, Serialize)]
pub struct ResolvedCluster {
    pub groups: Vec<String>,
    pub capacity_bytes: u64,
    pub payload_bytes: u64,
}
#[derive(Clone, Debug, Serialize)]
pub struct StreamingReport {
    pub placement: ResolvedPlacement,
    pub resident_bytes: BTreeMap<String, u64>,
    pub host_payload_bytes: u64,
    pub slots: usize,
    pub slot_allowance: Option<u64>,
    pub clusters: Vec<ResolvedCluster>,
}
/// Aggregate admission and protection without replacing constituent group IDs.
#[derive(Clone, Debug)]
pub struct ExecutionCluster {
    // Read by the concurrent loader.
    group: ExecutionGroup,
    members: Vec<ExecutionGroup>,
}
impl ExecutionCluster {
    pub fn groups(&self) -> &[ExecutionGroup] {
        &self.members
    }
}
#[derive(Clone, Debug)]
pub struct StreamingPlan {
    pub report: StreamingReport,
    pub clusters: Vec<ExecutionCluster>,
}
/// Ordered executable boundaries. A sequence may be packed together or split
/// into its children; a Group is indivisible. The caller executes the leaves in
/// this order, without acquiring an aggregate parent when it has been split.
#[derive(Clone, Debug)]
pub enum StreamingUnit {
    Group(ExecutionGroup),
    Sequence(Vec<StreamingUnit>),
}
impl StreamingPlan {
    /// Execute through the placement's configured weight loader, preserving its
    /// lookahead and cluster leases. The callback owns numerical order and state.
    /// A placement without a configured weight loader fails before the callback
    /// runs; this does not substitute synchronous acquisition for a streaming policy.
    pub fn run(
        &self,
        input: Tensor,
        wrap: bool,
        run: impl AsyncFnMut(usize, Tensor) -> Result<Tensor>,
    ) -> impl Future<Output = Result<Tensor>> {
        GroupLoader::run_schedule(None, &self.clusters, input, wrap, run)
    }
}
pub(super) enum Unit {
    Group(usize, String),
    Sequence(Vec<Unit>),
}
impl Unit {
    fn groups(&self) -> Vec<usize> {
        match self {
            Self::Group(id, _) => vec![*id],
            Self::Sequence(children) => children.iter().flat_map(Self::groups).collect(),
        }
    }
}
pub(super) enum Layout {
    Explicit(Vec<Vec<usize>>),
    Rolling {
        groups: Vec<usize>,
        slots: usize,
        lengths: Vec<usize>,
    },
    Budgeted {
        units: Vec<Unit>,
        slots: usize,
    },
}

fn union(groups: &[Group], ids: &[usize]) -> BTreeSet<usize> {
    ids.iter().flat_map(|&id| groups[id].blocks.iter().copied()).collect()
}
fn protected(blocks: &[Block], owner: usize) -> u64 {
    blocks
        .iter()
        .filter(|b| b.owner == owner && b.replica.protected)
        .map(|b| b.bytes as u64)
        .sum()
}
fn reusable_capacities(blocks: &mut [Block], groups: &[Group], units: &[Vec<usize>]) {
    let backings = units
        .iter()
        .map(|unit| {
            union(groups, unit)
                .into_iter()
                .filter(|&id| !blocks[id].replica.protected)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut uses = BTreeMap::<usize, usize>::new();
    for unit in &backings {
        for &id in unit {
            *uses.entry(id).or_default() += 1;
        }
    }
    let selected = units.iter().flatten().copied().collect::<BTreeSet<_>>();
    for (_, group) in groups.iter().enumerate().filter(|(index, _)| !selected.contains(index)) {
        for &id in &group.blocks {
            if !blocks[id].replica.protected {
                *uses.entry(id).or_default() += 1;
            }
        }
    }
    let mut private = Vec::new();
    let mut capacities = BTreeMap::<Vec<usize>, usize>::new();
    for unit in backings {
        let own = unit.iter().copied().filter(|id| uses[id] == 1).collect::<Vec<_>>();
        // plan_units supplies one private packed block per unit. Canonical
        // shared backings stay separate and are never padded or duplicated.
        if let [id] = own.as_slice() {
            let shared = unit.into_iter().filter(|id| uses[id] > 1).collect::<Vec<_>>();
            let capacity = capacities.entry(shared.clone()).or_default();
            *capacity = (*capacity).max(blocks[*id].used);
            private.push((*id, shared));
        }
    }
    // Equal shared footprints admit the same maximum private capacity. Dense
    // layers have no shared backings, so both rolling slots reuse the largest
    // cluster size. Shape/host retention/uploads still use only Block.used.
    for (id, shared) in private {
        blocks[id].bytes = capacities[&shared];
    }
}
pub(super) fn plan(
    entries: &mut [Entry],
    groups: &mut [Group],
    owners: usize,
    budgets: &[u64],
    layout: &Layout,
) -> Result<(Vec<Block>, Vec<Vec<usize>>)> {
    match layout {
        Layout::Explicit(units) => {
            for unit in units {
                ensure!(
                    unit.iter().all(|&i| groups[i].owner == groups[unit[0]].owner),
                    "one cluster cannot span execution owners"
                );
            }
            let blocks = blocks::plan_units(entries, groups, owners, units)?;
            for unit in units {
                let owner = groups[unit[0]].owner;
                let extra = union(groups, unit)
                    .into_iter()
                    .filter(|&i| !blocks[i].replica.protected)
                    .map(|i| blocks[i].bytes as u64)
                    .sum::<u64>();
                ensure!(
                    protected(&blocks, owner)
                        .checked_add(extra)
                        .is_some_and(|n| n <= budgets[owner]),
                    "complete cluster plus resident backbone exceeds owner budget"
                );
            }
            Ok((blocks, units.clone()))
        }
        Layout::Rolling {
            groups: ordered,
            slots,
            lengths,
        } => {
            ensure!(*slots >= 2, "overlapped rolling requires at least two GPU slots");
            let owner = groups[ordered[0]].owner;
            ensure!(
                ordered
                    .iter()
                    .all(|&i| groups[i].owner == owner && groups[i].residency == Residency::Streamed),
                "rolling layers must be streamed on one execution owner"
            );
            let mut failure = String::new();
            for &length in lengths {
                let units = ordered.chunks(length).map(<[usize]>::to_vec).collect::<Vec<_>>();
                let mut blocks = blocks::plan_units(entries, groups, owners, &units)?;
                let resident = protected(&blocks, owner);
                ensure!(
                    resident <= budgets[owner],
                    "resident backbone needs {resident} bytes, weight budget is {}",
                    budgets[owner]
                );
                let allowance = (budgets[owner] - resident) / (*slots as u64);
                let largest = units
                    .iter()
                    .map(|unit| {
                        union(groups, unit)
                            .into_iter()
                            .filter(|&i| !blocks[i].replica.protected)
                            .map(|i| blocks[i].bytes as u64)
                            .sum::<u64>()
                    })
                    .max()
                    .unwrap_or(0);
                if largest <= allowance {
                    reusable_capacities(&mut blocks, groups, &units);
                    return Ok((blocks, units));
                }
                failure = format!(
                    "resident backbone {resident} bytes leaves {allowance} bytes per slot; a complete {length}-layer cluster needs {largest}; required weight budget is at least {} bytes",
                    resident.saturating_add(largest.saturating_mul(*slots as u64))
                );
            }
            anyhow::bail!("{failure}; layers cannot be split")
        }
        Layout::Budgeted { units, slots } => {
            ensure!(*slots >= 2, "overlapped streaming requires at least two GPU slots");
            let ordered = units.iter().flat_map(Unit::groups).collect::<Vec<_>>();
            let owner = groups[ordered[0]].owner;
            ensure!(
                ordered
                    .iter()
                    .all(|&id| groups[id].owner == owner && groups[id].residency == Residency::Streamed),
                "budgeted streaming groups must be streamed on one execution owner"
            );
            let mut frontier = units.iter().collect::<Vec<_>>();
            let (mut selected, allowance) = loop {
                let selected = frontier.iter().map(|unit| unit.groups()).collect::<Vec<_>>();
                let blocks = blocks::plan_units(entries, groups, owners, &selected)?;
                let resident = protected(&blocks, owner);
                ensure!(
                    resident <= budgets[owner],
                    "resident backbone needs {resident} bytes, weight budget is {}",
                    budgets[owner]
                );
                let allowance = (budgets[owner] - resident) / (*slots as u64);
                let oversized = selected.iter().enumerate().find_map(|(index, unit)| {
                    let bytes = union(groups, unit)
                        .iter()
                        .filter(|&&id| !blocks[id].replica.protected)
                        .map(|&id| blocks[id].bytes as u64)
                        .sum::<u64>();
                    (bytes > allowance).then_some((index, bytes))
                });
                let Some((index, bytes)) = oversized else {
                    break (selected, allowance);
                };
                match frontier[index] {
                    Unit::Sequence(children) => {
                        frontier.splice(index..=index, children.iter());
                    }
                    Unit::Group(_, name) => anyhow::bail!(
                        "indivisible streaming group {name} needs {bytes} bytes; resident backbone {resident} leaves {allowance} bytes per slot; required weight budget is at least {} bytes",
                        resident.saturating_add(bytes.saturating_mul(*slots as u64))
                    ),
                }
            };
            // Greedily pack consecutive fitting units, including odd layer
            // counts. Re-plan candidate boundaries so aliases and alignment are
            // charged by the actual allocator, not an estimate of tensor bytes.
            let mut index = 0;
            while index + 1 < selected.len() {
                let mut candidate = selected.clone();
                let next = candidate.remove(index + 1);
                candidate[index].extend(next);
                let blocks = blocks::plan_units(entries, groups, owners, &candidate)?;
                let bytes = union(groups, &candidate[index])
                    .iter()
                    .filter(|&&id| !blocks[id].replica.protected)
                    .map(|&id| blocks[id].bytes as u64)
                    .sum::<u64>();
                if bytes <= allowance {
                    selected = candidate;
                } else {
                    index += 1;
                }
            }
            let mut blocks = blocks::plan_units(entries, groups, owners, &selected)?;
            reusable_capacities(&mut blocks, groups, &selected);
            Ok((blocks, selected))
        }
    }
}
impl Placement {
    /// Select streamed residency for these execution boundaries while preserving
    /// each group's explicit compute routing. Other groups keep their policy.
    pub fn stream_groups(&self, profile: &mut PlacementProfile, selected: &[ExecutionGroup]) -> Result<()> {
        let ids = self.cluster_ids(selected)?;
        let groups = self.groups()?;
        let policies = super::profile::policies(profile, &self.inner.owners, &groups)?;
        let runtime = self.inner.runtime.borrow();
        for (group, (owner, _)) in groups.iter().zip(policies.choices) {
            let id = runtime
                .group_ids
                .get(&group.id)
                .with_context(|| format!("group {} has no logical execution handle", group.id))?;
            if !ids.contains(id) {
                continue;
            }
            let select = super::PlacementSelector::Group(group.id.clone());
            profile.rules.retain(|rule| rule.select != select);
            profile.rules.push(super::PlacementRule {
                select,
                compute: self.inner.owners[owner].id.clone(),
                residency: Residency::Streamed,
            });
        }
        Ok(())
    }
    fn cluster_ids(&self, groups: &[ExecutionGroup]) -> Result<Vec<usize>> {
        ensure!(!groups.is_empty(), "streaming needs at least one complete group");
        let mut seen = BTreeSet::new();
        groups
            .iter()
            .map(|group| {
                ensure!(
                    Rc::ptr_eq(&self.inner, &group.placement.inner),
                    "streaming group belongs to another placement"
                );
                ensure!(seen.insert(group.id), "streaming order repeats a group");
                Ok(group.id)
            })
            .collect()
    }
    /// Prefer larger consecutive whole-layer windows, falling back only to the
    /// supplied lengths (ending at one). Resident capacity is subtracted first.
    pub fn resolve_rolling(
        &self,
        profile: &PlacementProfile,
        groups: &[ExecutionGroup],
        slots: usize,
        lengths: &[usize],
    ) -> Result<StreamingPlan> {
        ensure!(
            lengths.last() == Some(&1) && lengths.iter().all(|&n| n != 0) && lengths.windows(2).all(|v| v[0] > v[1]),
            "cluster preferences must decrease to one whole layer"
        );
        let ids = self.cluster_ids(groups)?;
        self.resolve_streaming(
            profile,
            Layout::Rolling {
                groups: ids,
                slots,
                lengths: lengths.to_vec(),
            },
        )
    }
    /// Fill each slot with consecutive whole units. Oversized sequences descend
    /// recursively to declared children; an oversized leaf fails before reads.
    pub fn resolve_budgeted(
        &self,
        profile: &PlacementProfile,
        units: &[StreamingUnit],
        slots: usize,
    ) -> Result<StreamingPlan> {
        fn convert(unit: &StreamingUnit, leaves: &mut Vec<ExecutionGroup>) -> Result<Unit> {
            Ok(match unit {
                StreamingUnit::Group(group) => {
                    leaves.push(group.clone());
                    let runtime = group.placement.inner.runtime.borrow();
                    let name = runtime
                        .group_ids
                        .iter()
                        .find(|(_, id)| **id == group.id)
                        .map(|(name, _)| name.clone())
                        .unwrap_or_else(|| group.id.to_string());
                    Unit::Group(group.id, name)
                }
                StreamingUnit::Sequence(children) => {
                    ensure!(!children.is_empty(), "empty streaming sequence");
                    Unit::Sequence(
                        children
                            .iter()
                            .map(|child| convert(child, leaves))
                            .collect::<Result<_>>()?,
                    )
                }
            })
        }
        let mut leaves = Vec::new();
        let units = units
            .iter()
            .map(|unit| convert(unit, &mut leaves))
            .collect::<Result<Vec<_>>>()?;
        self.cluster_ids(&leaves)?;
        self.resolve_streaming(profile, Layout::Budgeted { units, slots })
    }
    /// Explicit whole-group windows serve selective dense swapping and independent
    /// expert LRU. Each unlisted streamed group remains an independent unit.
    pub fn resolve_clusters(
        &self,
        profile: &PlacementProfile,
        clusters: &[Vec<ExecutionGroup>],
    ) -> Result<StreamingPlan> {
        let all = clusters.iter().flatten().cloned().collect::<Vec<_>>();
        self.cluster_ids(&all)?;
        ensure!(clusters.iter().all(|c| !c.is_empty()), "empty execution cluster");
        self.resolve_streaming(
            profile,
            Layout::Explicit(clusters.iter().map(|c| c.iter().map(|g| g.id).collect()).collect()),
        )
    }
    fn resolve_streaming(&self, profile: &PlacementProfile, layout: Layout) -> Result<StreamingPlan> {
        let (report, units) = self.resolve_layout(Some(profile), Some(&layout))?;
        let mut runtime = self.inner.runtime.borrow_mut();
        let mut resident_bytes = BTreeMap::new();
        for (owner, value) in self.inner.owners.iter().enumerate() {
            resident_bytes.insert(value.id.clone(), protected(&runtime.blocks, owner));
        }
        let (slots, slot_allowance) = match layout {
            Layout::Rolling { slots, .. } | Layout::Budgeted { slots, .. } => {
                let owner = runtime.groups[units[0][0]].owner;
                runtime.rolling_slots = Some((owner, slots));
                (
                    slots,
                    Some((runtime.cache.budgets[owner] - protected(&runtime.blocks, owner)) / (slots as u64)),
                )
            }
            Layout::Explicit(_) => (0, None),
        };
        let names = runtime
            .group_ids
            .iter()
            .map(|(name, &id)| (id, name.clone()))
            .collect::<BTreeMap<_, _>>();
        let listed = units.iter().flatten().copied().collect::<BTreeSet<_>>();
        runtime.units = (0..runtime.groups.len()).filter(|id| !listed.contains(id)).collect();
        let mut clusters = Vec::new();
        let mut descriptions = Vec::new();
        for ids in units {
            let owner = runtime.groups[ids[0]].owner;
            let blocks = union(&runtime.groups, &ids).into_iter().collect::<Vec<_>>();
            let members = ids
                .iter()
                .flat_map(|&id| runtime.groups[id].members.iter().copied())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            descriptions.push(ResolvedCluster {
                groups: ids.iter().map(|id| names[id].clone()).collect(),
                capacity_bytes: blocks
                    .iter()
                    .filter(|&&i| !runtime.blocks[i].replica.protected)
                    .map(|&i| runtime.blocks[i].bytes as u64)
                    .sum(),
                payload_bytes: blocks
                    .iter()
                    .filter(|&&i| !runtime.blocks[i].replica.protected)
                    .map(|&i| runtime.blocks[i].used as u64)
                    .sum(),
            });
            let id = runtime.groups.len();
            runtime.units.push(id);
            runtime.groups.push(Group {
                members,
                blocks,
                owner,
                residency: Residency::Streamed,
                active: 0,
                waiting: 0,
            });
            clusters.push(ExecutionCluster {
                group: ExecutionGroup {
                    placement: self.clone(),
                    id,
                },
                members: ids
                    .into_iter()
                    .map(|id| ExecutionGroup {
                        placement: self.clone(),
                        id,
                    })
                    .collect(),
            });
        }
        let host_payload_bytes = runtime.blocks.iter().map(|b| b.used as u64).sum();
        Ok(StreamingPlan {
            report: StreamingReport {
                placement: report,
                resident_bytes,
                host_payload_bytes,
                slots,
                slot_allowance,
                clusters: descriptions,
            },
            clusters,
        })
    }
}

mod asynchronous {
    use super::super::{
        AdmissionBlocked,
        GroupLease,
        PreparedExecution,
        WeightLoader,
    };
    use super::*;
    use std::{
        future::{
            Future,
            poll_fn,
        },
        pin::pin,
        task::Poll,
    };

    /// Cluster scheduling over the same shared weight loader.
    #[derive(Clone)]
    pub struct GroupLoader {
        inner: WeightLoader,
    }
    impl WeightLoader {
        pub fn groups(&self) -> GroupLoader {
            GroupLoader { inner: self.clone() }
        }
    }
    impl GroupLoader {
        pub async fn prepare(&self, cluster: &ExecutionCluster) -> Result<PreparedExecution> {
            let mut prepared = self.inner.prepare(&cluster.group).await?;
            let mut leases = vec![prepared.lease.take().context("prepared cluster lease is absent")?];
            {
                let mut runtime = cluster.group.placement.inner.runtime.borrow_mut();
                for group in &cluster.members {
                    runtime.activate(group.id)?;
                    leases.push(GroupLease {
                        group: group.clone(),
                        finished: false,
                    });
                }
            }
            Ok(PreparedExecution { leases })
        }
        /// One lookahead, admitted before current compute submission. Explicit
        /// selective schedules may reuse the outgoing unit when it has completed.
        /// `wrap` warms the first cluster during the final cluster for the next pass.
        pub fn run(
            &self,
            clusters: &[ExecutionCluster],
            input: Tensor,
            wrap: bool,
            run: impl AsyncFnMut(usize, Tensor) -> Result<Tensor>,
        ) -> impl Future<Output = Result<Tensor>> {
            Self::run_schedule(Some(self), clusters, input, wrap, run)
        }

        pub(super) async fn run_schedule(
            loader: Option<&Self>,
            clusters: &[ExecutionCluster],
            mut input: Tensor,
            wrap: bool,
            mut run: impl AsyncFnMut(usize, Tensor) -> Result<Tensor>,
        ) -> Result<Tensor> {
            let first = clusters.first().context("empty streaming schedule")?;
            // Resolve the plan's loader on first poll, just like an explicit
            // loader's first acquisition. Both use the same lookahead loop.
            let configured;
            let loader = match loader {
                Some(loader) => loader,
                None => {
                    configured = WeightLoader::configured(&first.group.placement)?.groups();
                    &configured
                }
            };
            let mut ready = None;
            for (index, current) in clusters.iter().enumerate() {
                let prepared = match ready.take() {
                    Some(value) => value,
                    None => loader.prepare(current).await?,
                };
                let execute = async {
                    let result = run(index, input).await;
                    prepared.finish().await?;
                    result
                };
                let next = clusters.get(index + 1).or(wrap.then_some(first));
                input = if let Some(next) = next {
                    let mut loading = pin!(loader.prepare(next));
                    #[cfg(feature = "fastrace")]
                    let phase = fastrace::Span::enter_with_local_parent("placement.lookahead")
                        .with_property(|| ("placement.current_cluster_index", index.to_string()));
                    #[cfg(feature = "fastrace")]
                    let mut loading = pin!(poll_fn(|cx| {
                        let _parent = phase.set_local_parent();
                        fastrace::local::LocalSpan::add_event(fastrace::Event::new("lookahead.poll"));
                        loading.as_mut().poll(cx)
                    }));
                    #[cfg(feature = "fastrace")]
                    let mut compute = pin!(execute);
                    #[cfg(feature = "fastrace")]
                    let execute = poll_fn(|cx| {
                        // Measure the sibling's host poll without reparenting its GPU
                        // operations into the next cluster's loading subtree.
                        let _poll = fastrace::Span::enter_with_parent("placement.compute_poll", &phase);
                        compute.as_mut().poll(cx)
                    });
                    match poll_fn(|cx| Poll::Ready(loading.as_mut().poll(cx))).await {
                        Poll::Ready(Err(error)) if error.downcast_ref::<AdmissionBlocked>().is_some() => {
                            execute.await?
                        }
                        Poll::Ready(Err(error)) => return Err(error),
                        Poll::Ready(Ok(value)) => {
                            ready = Some(value);
                            execute.await?
                        }
                        Poll::Pending => {
                            let (value, output) = futures_util::future::try_join(loading, execute).await?;
                            ready = Some(value);
                            output
                        }
                    }
                } else {
                    execute.await?
                };
            }
            if let Some(value) = ready {
                value.finish().await?;
            }
            Ok(input)
        }
    }
}
pub use asynchronous::GroupLoader;
