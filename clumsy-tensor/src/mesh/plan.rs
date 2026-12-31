//! The plan row: the steps of one region and the exchanges they owe, as data.
//!
//! A row names no coordinate. Every coordinate that runs the region derives it from the same
//! labels, so two rows can be compared before anything is exchanged.

use std::collections::BinaryHeap;
use std::sync::Arc;

use clumsy_compute::ops::Operation;
use sha2::{
    Digest as _,
    Sha256,
};

use super::canon::{
    Canon,
    Sink,
};
use super::refusal::{
    Algorithm,
    Cause,
    InputFault,
    Lowering,
    Refusal,
    RefusedAt,
    Rule,
};
use super::rules::{
    adjoint,
    cotangent_exchanges,
    declared_cotangent,
    slot,
};
use super::{
    MeshAxis,
    MeshLayout,
    MeshShape,
    OpClass,
    ReduceKind,
    Spread,
    Transition,
    TransitionKind,
    ValueLabel,
};

/// Bump when the encoding of an existing row changes: reassigning a tag,
/// reordering fields, changing the magic or what is derived beside the row.
/// A fresh tag leaves existing rows unchanged. Like a new operation, it
/// affects the digest through the content of rows that use it.
const ENCODING: u32 = 5;

/// The identity of an operation: its key and the version of its numerical contract.
///
/// A step that is one versioned tensor operation carries that operation's key and version. A
/// step with no versioned operation of its own, and every transition, carries a key the mesh
/// declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpKey {
    pub key: &'static str,
    pub version: u32,
}

impl OpKey {
    pub const fn of<Op: Operation>() -> Self {
        Self {
            key: Op::KEY,
            version: Op::VERSION,
        }
    }

    pub const fn transition(kind: TransitionKind) -> Self {
        let key = match kind {
            TransitionKind::AllReduce => "clumsy.mesh.all_reduce",
            TransitionKind::AllGather => "clumsy.mesh.all_gather",
            TransitionKind::ReduceScatter => "clumsy.mesh.reduce_scatter",
            TransitionKind::TakeShard => "clumsy.mesh.take_shard",
            TransitionKind::BroadcastFrom => "clumsy.mesh.broadcast_from",
        };
        Self { key, version: 1 }
    }
}

/// Where a named input's gradient is assembled and who steps the weight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GradientPlacement {
    Frozen,
    /// Visit this view on the way back to storage. The storage owner steps
    /// the weight (including when both views are the same ZeRO-3 shard).
    Via(MeshLayout),
    /// ZeRO-1: retain the full sum on each replica; cut it only at commit.
    Replicated {
        update: MeshLayout,
    },
    /// ZeRO-2: reduce directly to the owners of the update and moments.
    Sharded {
        update: MeshLayout,
    },
}

impl GradientPlacement {
    /// Complete gradient before any return to storage.
    pub fn layout<'a>(&'a self, storage: &'a MeshLayout) -> Option<&'a MeshLayout> {
        match self {
            Self::Frozen => None,
            Self::Via(layout) | Self::Sharded { update: layout } => Some(layout),
            Self::Replicated { .. } => Some(storage),
        }
    }

    /// A cut of a replicated weight, independent of the sample split.
    pub fn update_shard(&self) -> Option<&MeshLayout> {
        match self {
            Self::Replicated { update } | Self::Sharded { update } => Some(update),
            Self::Frozen | Self::Via(_) => None,
        }
    }

    fn reduction_shard(&self) -> Option<&MeshLayout> {
        match self {
            Self::Sharded { update } => Some(update),
            _ => None,
        }
    }

    pub(super) fn via(&self) -> Option<&MeshLayout> {
        match self {
            Self::Via(layout) => Some(layout),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputBinding {
    /// Canonical name of the stored input, unique within the row.
    pub name: Box<str>,
    pub gradient: GradientPlacement,
    /// The view passed to the region, not necessarily the view in storage.
    pub compute: MeshLayout,
}

impl InputBinding {
    // Only the replica cut differs from storage. A pin on another axis may
    // still feed compute by broadcast.
    pub(super) fn valid_update(&self, storage: &MeshLayout, update: &MeshLayout) -> bool {
        let axis = MeshAxis::Replica;
        storage.spread(axis) == Some(&Spread::Replica)
            && self.compute.spread(axis) == Some(&Spread::Replica)
            && matches!(update.spread(axis), Some(Spread::Shard { .. }))
            && MeshAxis::ALL.into_iter().all(|at| {
                at == axis
                    || (slot(storage, at) == slot(update, at)
                        && (slot(storage, at) == slot(&self.compute, at)
                            || (storage.pinned(at).is_some() && self.compute.spread(at) == Some(&Spread::Replica))))
            })
    }
}

/// A value of a region. The inputs come first, then the result of each step in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub u32);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedValue {
    pub label: ValueLabel,
    /// Whether a cotangent can flow back to it.
    pub tracked: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub op: OpKey,
    pub class: OpClass,
    pub operands: Box<[ValueId]>,
}

// A binding can put several changes of placement between a stored input
// and its uses. The view is still named; the result of arithmetic is not.
fn named_view<'a>(inputs: &'a [Option<InputBinding>], steps: &[Step], mut value: ValueId) -> Option<&'a InputBinding> {
    while let Some(step) = (value.0 as usize).checked_sub(inputs.len()) {
        let step = &steps[step];
        match step.class {
            OpClass::Transition(
                Transition::BroadcastFrom { .. } | Transition::AllGather { .. } | Transition::TakeShard { .. },
            ) => value = step.operands[0],
            _ => return None,
        }
    }
    inputs[value.0 as usize].as_ref()
}

/// One operand slot of one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Use {
    pub step: u32,
    pub operand: usize,
}

/// One exchange between coordinates. Its index in the row is the entry of an
/// [`ExchangeKey`](super::ExchangeKey).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExchangeEntry {
    /// The transition this step performs.
    Forward { step: u32 },
    /// Materialize the named `shard` just for this operand, in forward or
    /// again for its local VJP. Each use has its own exchange key.
    Gather { used: Use, shard: ValueId },
    /// One hop of a cotangent exchange. Consecutive entries with the same `uses`
    /// carry a single sum from the layout those uses contribute through each
    /// intermediate layout to the one `value` declares.
    Backward {
        value: ValueId,
        transition: Transition,
        uses: Arc<[Use]>,
    },
}

/// What one region does, derived from labels alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemanticPlan {
    mesh: MeshShape,
    inputs: Box<[Option<InputBinding>]>,
    values: Box<[PlannedValue]>,
    steps: Box<[Step]>,
    entries: Box<[ExchangeEntry]>,
    // One incoming layout per backward entry. Mesh extents affect the labels, not the schedule.
    incoming: Box<[MeshLayout]>,
    pub(super) backward: Box<[ValueId]>,
    outputs: Box<[ValueId]>,
}

impl SemanticPlan {
    pub fn mesh(&self) -> MeshShape {
        self.mesh
    }

    /// How many of the values are inputs of the region.
    pub fn inputs(&self) -> usize {
        self.inputs.len()
    }

    /// The binding of a named state input. An ordinary operand has none.
    pub fn binding(&self, input: usize) -> Option<&InputBinding> {
        self.inputs.get(input)?.as_ref()
    }

    pub(super) fn named_view(&self, value: ValueId) -> bool {
        named_view(&self.inputs, &self.steps, value).is_some()
    }

    pub(super) fn reduction_shard(&self, input: usize) -> Option<&MeshLayout> {
        self.binding(input)?.gradient.reduction_shard()
    }

    /// For a replicated input updated in parts, the weight layout stepped by
    /// the owners. Other inputs are updated where stored, or are not trained.
    pub fn update_shard(&self, input: usize) -> Option<ValueLabel> {
        let layout = self.binding(input)?.gradient.update_shard()?.clone();
        let label = &self.values[input].label;
        Some(ValueLabel {
            layout,
            dims: label.dims.clone(),
            format: label.format,
        })
    }

    /// Pack the weight and gradient for this owner after the commit decision.
    /// Keep the writable copy independent of the model until the gather succeeds.
    pub async fn pack_update(
        &self,
        input: usize,
        coord: super::MeshCoord,
        weight: &crate::Tensor,
        gradient: &crate::Tensor,
    ) -> crate::Result<(crate::TensorMut, crate::Tensor)> {
        let Some(shard) = self.update_shard(input) else {
            anyhow::bail!("input {input} has no sharded update");
        };
        self.mesh.check(coord)?;
        let label = &self.values[input].label;
        anyhow::ensure!(
            label.local_dims(coord).is_some_and(|dims| *dims == *weight.shape()) && label.format == weight.format(),
            "wrong replicated weight for input {input} at {coord}"
        );
        let axis = MeshAxis::Replica;
        let Some(Spread::Shard { tensor_axis, pieces }) = shard.layout.spread(axis) else {
            unreachable!()
        };
        let held = pieces.held_by(coord.index(axis));
        let replicated = self.reduction_shard(input).is_none();
        let expected = if replicated { label } else { &shard };
        anyhow::ensure!(
            expected
                .local_dims(coord)
                .is_some_and(|dims| *dims == *gradient.shape())
                && gradient.device().same_device(&weight.device()),
            "wrong update gradient for input {input} at {coord}"
        );
        let gradient = if replicated {
            super::transit::take(&gradient.detach(), *tensor_axis, &held)
                .await?
                .contiguous()
                .await?
        } else {
            gradient.clone()
        };
        let part = super::transit::take(&weight.detach(), *tensor_axis, &held).await?;
        Ok((crate::TensorMut::copy(&part).await?, gradient))
    }

    pub fn values(&self) -> &[PlannedValue] {
        &self.values
    }

    pub fn value(&self, id: ValueId) -> Option<&PlannedValue> {
        self.values.get(id.0 as usize)
    }

    /// Step `s` produces value `inputs() + s`.
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }

    /// The forward entries in step order, then the backward entries in the order the backward
    /// pass reaches their values.
    pub fn entries(&self) -> &[ExchangeEntry] {
        &self.entries
    }

    fn backward_start(&self) -> usize {
        self.entries.len() - self.incoming.len()
    }

    pub fn forward_entries(&self) -> &[ExchangeEntry] {
        &self.entries[..self.backward_start()]
    }

    pub fn backward_entries(&self) -> &[ExchangeEntry] {
        &self.entries[self.backward_start()..]
    }

    /// First exchange performed at `step`. A local operation can gather several
    /// weights; its gathers are consecutive, in the same order on replay.
    pub fn forward_entry(&self, step: u32) -> Option<u32> {
        let entry = self.forward_entries().iter().position(|entry| match entry {
            ExchangeEntry::Forward { step: at } => *at == step,
            ExchangeEntry::Gather { used, .. } => used.step == step,
            ExchangeEntry::Backward { .. } => unreachable!(),
        })?;
        Some(entry as u32)
    }

    pub fn outputs(&self) -> &[ValueId] {
        &self.outputs
    }

    /// The label of the cotangent of `id`, or `None` when no cotangent flows back to it.
    pub fn cotangent(&self, id: ValueId) -> Option<ValueLabel> {
        let value = self.value(id)?;
        if !value.tracked {
            return None;
        }
        let mut label = value.label.cotangent()?;
        if let Some(shard) = self.reduction_shard(id.0 as usize) {
            label.layout = shard.clone();
        }
        Some(label)
    }

    /// The first entry of the exchange that collects what `used` sends back.
    pub fn backward_entry(&self, used: Use) -> Option<u32> {
        let lists =
            |entry: &ExchangeEntry| matches!(entry, ExchangeEntry::Backward { uses, .. } if uses.contains(&used));
        Some(self.entries.iter().position(lists)? as u32)
    }

    /// A digest of the row and of the cotangent labels the rulebook derives from it.
    ///
    /// Coordinates whose digests agree follow the same steps on the same labels, owe the same
    /// exchanges and expect the same shapes and element types in them, forward and backward.
    /// The digest is SHA-256 over the canonical bytes of both, so it does not depend on the
    /// process that computes it.
    pub fn digest(&self) -> [u8; 32] {
        Sha256::digest(self.canonical()).into()
    }

    fn canonical(&self) -> Vec<u8> {
        let Self {
            mesh,
            inputs,
            values,
            steps,
            entries,
            incoming,
            backward,
            outputs,
        } = self;
        let mut out = Sink::default();
        out.bytes(b"clumsy.mesh.plan");
        out.u32(ENCODING);
        out.put(mesh);
        out.put(&inputs[..]);
        out.put(&values[..]);
        out.put(&steps[..]);
        out.put(&entries[..]);
        out.put(&incoming[..]);
        out.put(&backward[..]);
        out.put(&outputs[..]);
        // What the rulebook reads out of the row. Two builds that derive another cotangent
        // from the same row then differ here.
        for value in 0..values.len() as u32 {
            out.put(&self.cotangent(ValueId(value)));
        }
        out.into_bytes()
    }

    /// The incoming label of this hop, including the effects of any earlier hops.
    pub fn contribution(&self, entry: u32) -> Option<ValueLabel> {
        let ExchangeEntry::Backward { value, .. } = self.entries.get(entry as usize)? else {
            return None;
        };
        Some(ValueLabel {
            layout: self.incoming[entry as usize - self.backward_start()].clone(),
            ..self.cotangent(*value)?
        })
    }
}

/// The row of a region while it is being recorded.
pub(super) struct PlanBuilder {
    mesh: MeshShape,
    inputs: Box<[Option<InputBinding>]>,
    values: Vec<PlannedValue>,
    steps: Vec<Step>,
}

// A ZeRO-2 weight lives on every replica and has a separate update cut.
// A ZeRO-3 weight lives on the cut itself and needs a gather before use.
struct WeightUse<'a> {
    used: Use,
    shard: ValueId,
    contribution: MeshLayout,
    update: Option<&'a MeshLayout>,
}

impl WeightUse<'_> {
    fn gather(&self) -> Option<ExchangeEntry> {
        self.update.is_none().then_some(ExchangeEntry::Gather {
            used: self.used,
            shard: self.shard,
        })
    }
}

impl PlanBuilder {
    pub(super) fn new(mesh: MeshShape, inputs: Box<[Option<InputBinding>]>, values: Vec<PlannedValue>) -> Self {
        Self {
            mesh,
            inputs,
            values,
            steps: Vec::new(),
        }
    }

    pub(super) fn mesh(&self) -> MeshShape {
        self.mesh
    }

    pub(super) fn next_step(&self) -> u32 {
        self.steps.len() as u32
    }

    /// Whether a step of the row so far draws with `site`.
    pub(super) fn draws(&self, site: u64) -> bool {
        let same = |step: &Step| matches!(&step.class, OpClass::Draw { site: drawn, .. } if *drawn == site);
        self.steps.iter().any(same)
    }

    pub(super) fn value(&self, id: ValueId) -> &PlannedValue {
        &self.values[id.0 as usize]
    }

    pub(super) fn push(&mut self, step: Step, value: PlannedValue) -> ValueId {
        let id = ValueId(self.values.len() as u32);
        self.steps.push(step);
        self.values.push(value);
        id
    }

    /// Close the row: list the forward exchanges, then walk the steps backward and derive every
    /// exchange the cotangents owe.
    pub(super) fn finish(&self, outputs: Box<[ValueId]>) -> Result<SemanticPlan, Refusal> {
        let mut reached = vec![false; self.values.len()];
        for output in &outputs {
            reached[output.0 as usize] = true;
        }
        // Outputs and operands used outside the backward walk need an
        // ordinary forward value. They cannot rely on a scheduled replay.
        let mut materialize = reached.clone();
        let mut contributions: Vec<Vec<(Use, MeshLayout)>> = vec![Vec::new(); self.values.len()];
        for value in (0..self.values.len()).rev() {
            let Some(index) = value.checked_sub(self.inputs.len()) else {
                continue;
            };
            if !(reached[value] && self.values[value].tracked) {
                for operand in &self.steps[index].operands {
                    materialize[operand.0 as usize] = true;
                }
                continue;
            }
            let step = &self.steps[index];
            let labels: Vec<&ValueLabel> = step
                .operands
                .iter()
                .map(|&operand| &self.value(operand).label)
                .collect();
            let at = Some(RefusedAt {
                step: index as u32,
                op: step.op,
            });
            let cotangents = adjoint(&step.class, &labels).map_err(|refusal| Refusal { at, ..refusal })?;
            for ((operand, source), cotangent) in step.operands.iter().enumerate().zip(cotangents) {
                if self.value(*source).tracked {
                    reached[source.0 as usize] = true;
                    let used = Use {
                        step: index as u32,
                        operand,
                    };
                    contributions[source.0 as usize].push((used, cotangent));
                }
            }
        }
        let mut entries = Vec::new();
        let mut incoming = Vec::new();
        let mut pending: Vec<_> = contributions.iter().map(Vec::len).collect();
        let mut returns: Vec<Vec<WeightUse<'_>>> = self.steps.iter().map(|_| Vec::new()).collect();
        // Only ZeRO-2 reduces directly to the update cut after each use
        // (including tied uses). ZeRO-1 follows the ordinary adjoint.
        // A broadcast of a pinned weight doesn't add copies of its gradient.
        let mut owners = vec![None; self.values.len()];
        for (input, binding) in self.inputs.iter().enumerate() {
            if let Some(layout) = binding.as_ref().and_then(|b| b.gradient.reduction_shard()) {
                owners[input] = Some((input, layout));
            }
        }
        for value in 0..self.values.len() {
            let Some((input, layout)) = owners[value] else { continue };
            let invalid = || {
                Refusal::from(Cause::Input {
                    input: input as u32,
                    fault: InputFault::Placement,
                })
            };
            if outputs.contains(&ValueId(value as u32)) {
                return Err(invalid());
            }
            for (used, sent) in contributions[value].drain(..) {
                let step = used.step as usize;
                if matches!(
                    self.steps[step].class,
                    OpClass::Transition(Transition::BroadcastFrom { .. })
                ) {
                    owners[self.inputs.len() + step] = Some((input, layout));
                } else if self.partial_weight(used, &sent, &self.values[value].label.layout) {
                    returns[step].push(WeightUse {
                        used,
                        shard: ValueId(input as u32),
                        contribution: sent,
                        update: Some(layout),
                    });
                } else {
                    return Err(invalid());
                }
            }
        }
        for (index, step) in self.steps.iter().enumerate() {
            let value = self.inputs.len() + index;
            if !materialize[value]
                && self.values[value].tracked
                && let Some(shard) = self.borrowed(step, &contributions[value])
            {
                // The gather is a logical view. Its uses will send each sum
                // straight to the shard, not through a whole cotangent here.
                for (used, layout) in contributions[value].drain(..) {
                    returns[used.step as usize].push(WeightUse {
                        used,
                        shard,
                        contribution: layout,
                        update: None,
                    });
                }
            } else if matches!(&step.class, OpClass::Transition(t) if t.exchanges()) {
                entries.push(ExchangeEntry::Forward { step: index as u32 });
            }
            // A local operation can take several weights. Gather them all before
            // the VJP, then return their gradients before any ZeRO-2 operands.
            let weights = &mut returns[index];
            weights.sort_unstable_by_key(|w| (w.update.is_some(), w.used.operand));
            entries.extend(weights.iter().filter_map(WeightUse::gather));
        }
        // Seed all outputs first. Each operand is ready as soon as its last
        // reachable use has run, even when it is an input (or a chain of
        // placement transitions) numbered before the rest of the model.
        // Drain those returns before computing another local VJP. Break ties
        // in reverse row order, independently of local seeds and ownership.
        let priority = |value: usize| {
            let local = value
                .checked_sub(self.inputs.len())
                .is_some_and(|step| !matches!(self.steps[step].class, OpClass::Transition(_)));
            (!local, value)
        };
        let mut ready = BinaryHeap::new();
        for (value, &count) in pending.iter().enumerate() {
            if count == 0 && self.values[value].tracked && (reached[value] || value < self.inputs.len()) {
                ready.push(priority(value));
            }
        }
        let mut backward = Vec::new();
        while let Some((_, value)) = ready.pop() {
            backward.push(ValueId(value as u32));
            for (entry, layout) in self.backward(value, core::mem::take(&mut contributions[value]))? {
                entries.push(entry);
                incoming.push(layout);
            }
            if let Some(step) = value.checked_sub(self.inputs.len()) {
                let weights = &mut returns[step];
                for weight in weights.iter() {
                    if let Some(entry) = weight.gather() {
                        entries.push(entry);
                        incoming.push(self.value(weight.shard).label.layout.clone());
                    }
                }
                for WeightUse {
                    used,
                    shard,
                    contribution,
                    update,
                } in weights.drain(..)
                {
                    let stored = update.unwrap_or(&self.value(shard).label.layout);
                    let axis = MeshAxis::Replica;
                    let Some(Spread::Shard { tensor_axis, pieces }) = stored.spread(axis) else {
                        unreachable!()
                    };
                    entries.push(ExchangeEntry::Backward {
                        value: shard,
                        transition: Transition::ReduceScatter {
                            axis,
                            tensor_axis: *tensor_axis,
                            pieces: pieces.clone(),
                        },
                        uses: Arc::from([used]),
                    });
                    incoming.push(contribution);
                }
                for operand in &self.steps[step].operands {
                    let index = operand.0 as usize;
                    if self.values[index].tracked {
                        pending[index] -= 1;
                        if pending[index] == 0 {
                            ready.push(priority(index));
                        }
                    }
                }
            }
        }
        Ok(SemanticPlan {
            mesh: self.mesh,
            inputs: self.inputs.clone(),
            values: self.values.as_slice().into(),
            steps: self.steps.as_slice().into(),
            entries: entries.into(),
            incoming: incoming.into(),
            backward: backward.into(),
            outputs,
        })
    }

    // Keep the ordinary gather for a view handed out as a result or used
    // by anything we cannot replay from its row and local ports alone.
    fn borrowed(&self, step: &Step, contributions: &[(Use, MeshLayout)]) -> Option<ValueId> {
        let axis = MeshAxis::Replica;
        // A sole replica already holds the whole weight. Keep its local leaf
        // for both halves of a split backward instead of gathering per use.
        if self.mesh.extent(axis) == 1 || step.class != OpClass::Transition(Transition::AllGather { axis }) {
            return None;
        }
        let shard = step.operands[0];
        let layout = &self.value(shard).label.layout;
        let gradient = named_view(&self.inputs, &self.steps, shard)?.gradient.via()?;
        let matches = |other: &MeshLayout, at| slot(other, at) == slot(layout, at);
        if !MeshAxis::ALL.into_iter().all(|at| matches(gradient, at)) {
            return None;
        }
        contributions
            .iter()
            .all(|(used, sent)| self.partial_weight(*used, sent, layout))
            .then_some(shard)
    }

    fn partial_weight(&self, used: Use, sent: &MeshLayout, layout: &MeshLayout) -> bool {
        matches!(
            self.steps[used.step as usize].class,
            OpClass::Add | OpClass::Mul | OpClass::MatMul { rhs_transposed: true } | OpClass::Local(_)
        ) && sent.spread(MeshAxis::Replica) == Some(&Spread::Partial(ReduceKind::Sum))
            && MeshAxis::ALL
                .into_iter()
                .all(|at| at == MeshAxis::Replica || slot(sent, at) == slot(layout, at))
    }

    /// The exchanges one value's cotangent needs. Uses whose contribution is spread like the
    /// value's own cotangent add it where it is. The others are grouped by how theirs is spread,
    /// so the members of a group add locally before crossing any axis.
    fn backward(
        &self,
        value: usize,
        mut uses: Vec<(Use, MeshLayout)>,
    ) -> Result<Vec<(ExchangeEntry, MeshLayout)>, Refusal> {
        uses.sort_by_key(|(used, _)| *used);
        let Some(&(first, _)) = uses.first() else {
            return Ok(Vec::new());
        };
        let refuse = |used: Use, cause| Refusal {
            at: Some(RefusedAt {
                step: used.step,
                op: self.steps[used.step as usize].op,
            }),
            cause,
        };
        let declared =
            declared_cotangent(&self.values[value].label.layout).map_err(|error| refuse(first, error.into()))?;
        let mut groups: Vec<(MeshLayout, Vec<Use>)> = Vec::new();
        for (used, contributed) in uses {
            match groups.iter_mut().find(|(layout, _)| *layout == contributed) {
                Some((_, members)) => members.push(used),
                None => groups.push((contributed, vec![used])),
            }
        }
        let mut entries = Vec::new();
        for (mut layout, members) in groups {
            let used = members[0];
            let hops = cotangent_exchanges(&layout, &declared).map_err(|axis| {
                let cause = Cause::Illegal {
                    rule: Rule::CotangentSpreads,
                    operand: used.operand,
                    axis,
                    lowering: Lowering::Missing(Algorithm::Reshard),
                };
                refuse(used, cause)
            })?;
            let uses: Arc<[Use]> = members.into();
            for transition in hops {
                let axis = transition.axis();
                let next = layout
                    .clone()
                    .placed_like(axis, &declared)
                    .map_err(|error| refuse(used, error.into()))?;
                let entry = ExchangeEntry::Backward {
                    value: ValueId(value as u32),
                    transition,
                    uses: uses.clone(),
                };
                entries.push((entry, layout));
                layout = next;
            }
        }
        Ok(entries)
    }
}

impl Canon for InputBinding {
    fn canon(&self, out: &mut Sink) {
        let Self {
            name,
            gradient,
            compute,
        } = self;
        out.bytes(name.as_bytes());
        match gradient {
            GradientPlacement::Frozen => out.u8(0),
            GradientPlacement::Via(layout) => {
                out.u8(1);
                out.put(layout);
            }
            GradientPlacement::Replicated { update } => {
                out.u8(2);
                out.put(update);
            }
            GradientPlacement::Sharded { update } => {
                out.u8(3);
                out.put(update);
            }
        }
        out.put(compute);
    }
}

impl Canon for OpKey {
    fn canon(&self, out: &mut Sink) {
        let Self { key, version } = self;
        out.bytes(key.as_bytes());
        out.u32(*version);
    }
}

impl Canon for ValueId {
    fn canon(&self, out: &mut Sink) {
        let Self(id) = self;
        out.u32(*id);
    }
}

impl Canon for PlannedValue {
    fn canon(&self, out: &mut Sink) {
        let Self { label, tracked } = self;
        out.put(label);
        out.bool(*tracked);
    }
}

impl Canon for Step {
    fn canon(&self, out: &mut Sink) {
        let Self { op, class, operands } = self;
        out.put(op);
        out.put(class);
        out.put(&operands[..]);
    }
}

impl Canon for Use {
    fn canon(&self, out: &mut Sink) {
        let Self { step, operand } = self;
        out.u32(*step);
        out.size(*operand);
    }
}

impl Canon for ExchangeEntry {
    fn canon(&self, out: &mut Sink) {
        match self {
            Self::Forward { step } => {
                out.u8(0);
                out.u32(*step);
            }
            Self::Gather { used, shard } => {
                out.u8(2);
                out.put(used);
                out.put(shard);
            }
            Self::Backward {
                value,
                transition,
                uses,
            } => {
                out.u8(1);
                out.put(value);
                out.put(transition);
                out.put(&uses[..]);
            }
        }
    }
}
