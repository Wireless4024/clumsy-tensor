//! The backward pass of a run: local tapes cut where the row says, and joined by its entries.
//!
//! What is tracked is the row's to say, never the caller's tensors or the recording mode around
//! the run. A fresh leaf at each step keeps one local VJP from chasing a whole
//! model through Tensor autograd. After the last use the row collects the
//! contributions and releases the local history. A split stage can replay
//! a checkpoint separately for its activation and weight gradients.

use core::cell::RefCell;
use std::rc::Rc;

use anyhow::Context as _;
use futures_util::future::{
    FutureExt,
    LocalBoxFuture,
};

use super::handoff::Underway;
use super::refusal::{
    Cause,
    Refusal,
    RefusedAt,
};
use super::scope::Seat;
use super::{
    ExchangeEntry,
    LocalOperation,
    MeshAxis,
    MeshCoord,
    OpClass,
    PieceSet,
    ReduceKind,
    RegionInputs,
    SemanticPlan,
    Spread,
    Transition,
    Use,
    ValueId,
    ValueLabel,
    transit,
    value::evaluate,
};
use crate::bytes::from_le_bytes;
use crate::{
    GradStore,
    Result,
    StorageFormat,
    Tensor,
};

/// What one coordinate keeps of a run for its backward pass.
#[derive(Default)]
pub(super) struct Tape {
    /// By value: the local tensor of a tracked value that lives here. A cotangent of the value
    /// is pushed into it.
    locals: Box<[Option<Tensor>]>,
    /// By step: the recorded computation up to (but not through) the result leaf.
    producers: Box<[Option<Producer>]>,
    /// By backward entry: the leaf the entry's operand slots computed on.
    ports: Box<[Option<Tensor>]>,
}

enum Producer {
    Recorded(Tensor),
    Replay(Replay),
    Weights(Replay, Tensor),
}

// Only the declared ports survive forward, with shards instead of their
// gathered views. Erase a whole local operation, not each of its kernels.
enum Replay {
    Binary([Tensor; 2]),
    Local(Box<[Tensor]>, Box<dyn LocalMath>),
}

trait LocalMath {
    fn apply<'a>(&'a self, inputs: &'a [Tensor]) -> LocalBoxFuture<'a, Result<Tensor>>;
}

impl<Op: LocalOperation> LocalMath for (Op, Box<[PieceSet]>) {
    fn apply<'a>(&'a self, inputs: &'a [Tensor]) -> LocalBoxFuture<'a, Result<Tensor>> {
        async move {
            let op = Op::from_config(self.0.config())?;
            crate::cast::wide_bf16_cotangent(op.forward(inputs, &self.1).await?)
        }
        .boxed_local()
    }
}

impl Producer {
    // A split row has whole weights. Their leaves and placement ports are
    // available until the second walk, just like the activation leaves here.
    async fn split(
        self,
        plan: &SemanticPlan,
        step: usize,
        locals: &[Option<Tensor>],
        ports: &[Option<Tensor>],
        store: &mut GradStore,
        seed: &Tensor,
    ) -> Result<Self> {
        let op = &plan.steps()[step];
        let tracked = |id: ValueId| plan.values()[id.0 as usize].tracked;
        let weight = |id| tracked(id) && plan.named_view(id);
        if !op.operands.iter().copied().any(weight) {
            return Ok(self);
        }
        let operand = |operand| -> Result<Tensor> {
            if let Some(entry) = plan.backward_entry(Use {
                step: step as u32,
                operand,
            }) {
                ports[entry as usize - plan.forward_entries().len()]
                    .clone()
                    .context("missing backward port")
            } else {
                local(locals, op.operands[operand]).cloned()
            }
        };
        let mut replay = match self {
            Self::Replay(replay) => replay,
            // Both operands of a tracked binary are already available as
            // leaves when it connects an activation to a named weight.
            Self::Recorded(_)
                if matches!(
                    op.class,
                    OpClass::MatMul { .. } | OpClass::Add | OpClass::Mul | OpClass::WeightedSum { .. }
                ) && op.operands.iter().copied().all(tracked) =>
            {
                Replay::Binary([operand(0)?, operand(1)?])
            }
            _ => return Ok(self),
        };
        // Differentiate only the activation ports now. The second replay
        // needs their values, but must not accumulate into those leaves again.
        for (x, &id) in replay.inputs().iter_mut().zip(&op.operands) {
            if weight(id) {
                *x = x.detach();
            }
        }
        if replay.inputs().iter().any(Tensor::requires_grad) {
            replay.accumulate(&op.class, seed, store).await?;
        }
        for (i, (x, &id)) in replay.inputs().iter_mut().zip(&op.operands).enumerate() {
            if weight(id) {
                *x = operand(i)?;
            } else if x.requires_grad() {
                *x = x.detach();
            }
        }
        Ok(Self::Weights(replay, seed.clone()))
    }
}

impl Replay {
    async fn accumulate(&self, class: &OpClass, seed: &Tensor, store: &mut GradStore) -> Result<()> {
        let result = crate::recording::in_mode(true, self.apply(class)).await?;
        store.accumulate(&result, Some(seed)).await
    }

    fn inputs(&mut self) -> &mut [Tensor] {
        match self {
            Self::Binary(inputs) => inputs,
            Self::Local(inputs, _) => inputs,
        }
    }

    async fn apply(&self, class: &OpClass) -> Result<Tensor> {
        match self {
            Self::Binary([lhs, rhs]) => evaluate(class, lhs, rhs).await,
            Self::Local(inputs, op) => op.apply(inputs).await,
        }
    }
}

impl Tape {
    pub(super) fn new(plan: &SemanticPlan) -> Rc<RefCell<Self>> {
        Rc::new(RefCell::new(Self {
            locals: vec![None; plan.values().len()].into(),
            producers: (0..plan.steps().len()).map(|_| None).collect(),
            ports: vec![None; plan.backward_entries().len()].into(),
        }))
    }
}

/// A fresh leaf over the values of `local`, whose cotangent has the element type `cotangent`
/// names.
fn leaf(local: &Tensor, cotangent: &ValueLabel) -> Result<Tensor> {
    local.detach().with_grad_dtype(cotangent.format.value_dtype())
}

impl Seat {
    fn tracked(&self, id: ValueId) -> Result<ValueLabel> {
        self.plan
            .cotangent(id)
            .context("a tracked value of a row has a cotangent")
    }

    /// The local tensor of output `id` as the caller gets it: a leaf of its own when the row
    /// tracks it, so a gradient taken from it stops there and can be read there.
    pub(super) fn hand_out(&self, id: ValueId, local: &Tensor) -> Result<Tensor> {
        match self.plan.cotangent(id) {
            Some(cotangent) => leaf(local, &cotangent),
            None => Ok(local.detach()),
        }
    }

    /// The local tensor of value `id` as the run computes on it: without the history `local`
    /// came with, and a leaf of a new one when the row tracks the value.
    pub(super) fn cut(&self, id: ValueId, local: &Tensor) -> Result<Tensor> {
        if !self.plan.values()[id.0 as usize].tracked {
            return Ok(local.detach());
        }
        let cut = leaf(local, &self.tracked(id)?)?;
        self.tape.borrow_mut().locals[id.0 as usize] = Some(cut.clone());
        Ok(cut)
    }

    /// The tensor operand slot `operand` of step `step` computes on. A slot a backward entry
    /// lists computes on the entry's port, so what the slots of one entry send back piles up
    /// there and nowhere else.
    pub(super) fn operand(&self, step: u32, operand: usize, local: &Tensor) -> Result<Tensor> {
        let Some(entry) = self.plan.backward_entry(Use { step, operand }) else {
            return Ok(local.clone());
        };
        let port = entry as usize - self.plan.forward_entries().len();
        if let Some(port) = &self.tape.borrow().ports[port] {
            return Ok(port.clone());
        }
        let value = self.plan.steps()[step as usize].operands[operand];
        let made = leaf(local, &self.tracked(value)?)?;
        self.tape.borrow_mut().ports[port] = Some(made.clone());
        Ok(made)
    }

    /// Run the arithmetic of local step `step` recorded or not as its row says, and refuse a
    /// result that is not tracked that way.
    pub(super) async fn compute(&self, step: u32, work: impl Future<Output = Result<Tensor>>) -> Result<Tensor> {
        let id = ValueId(self.plan.inputs() as u32 + step);
        let planned = &self.plan.values()[id.0 as usize];
        let result = crate::recording::in_mode(planned.tracked, work).await?;
        self.finish(step, result, None)
    }

    fn finish(&self, step: u32, result: Tensor, replay: Option<Replay>) -> Result<Tensor> {
        let id = ValueId(self.plan.inputs() as u32 + step);
        let planned = &self.plan.values()[id.0 as usize];
        let expected = self
            .plan
            .cotangent(id)
            .filter(|_| replay.is_none())
            .map(|cotangent| cotangent.format.value_dtype());
        let taped = result.gradient_spec().map(|spec| spec.dtype());
        if result.device() != self.device.as_ref()
            || planned.label.local_dims(self.coord).as_deref() != Some(result.shape().as_slice())
            || result.format() != planned.label.format
            || taped != expected
        {
            let op = self.plan.steps()[step as usize].op;
            let at = Some(RefusedAt { step, op });
            return Err(Refusal { at, cause: Cause::Tape }.into());
        }
        if planned.tracked {
            let cut = self.cut(id, &result)?;
            self.tape.borrow_mut().producers[step as usize] = Some(match replay {
                Some(replay) => Producer::Replay(replay),
                None => Producer::Recorded(result),
            });
            return Ok(cut);
        }
        Ok(result)
    }

    async fn gather(&self, entry: u32, used: Use, shard: ValueId, part: &Tensor) -> Result<Tensor> {
        let weight = self.plan.steps()[used.step as usize].operands[used.operand];
        transit::exchange(
            self,
            entry,
            &Transition::AllGather {
                axis: MeshAxis::Replica,
            },
            &self.plan.values()[shard.0 as usize].label,
            &self.plan.values()[weight.0 as usize].label,
            Some(part),
        )
        .await?
        .context("a local use needs its weight")
    }

    // The plan lists the borrowed ports in operand order. A missing port is
    // a shard only if its use is explicitly a gather in this row.
    fn gathers(&self, step: u32) -> impl Iterator<Item = (u32, Use, ValueId)> + Clone {
        let entries = self.plan.forward_entries();
        let first = self.plan.forward_entry(step).map_or(entries.len(), |i| i as usize);
        entries[first..]
            .iter()
            .enumerate()
            .map_while(move |(i, entry)| match entry {
                ExchangeEntry::Gather { used, shard } if used.step == step => Some(((first + i) as u32, *used, *shard)),
                _ => None,
            })
    }

    pub(super) async fn borrow_weight(&self, step: u32, inputs: [Option<&Tensor>; 2]) -> Result<Tensor> {
        let gathers = self.gathers(step);
        let (_, used, shard) = gathers.clone().next().context("missing local operand or gather")?;
        let other = 1 - used.operand;
        let other = self.operand(step, other, inputs[other].context("missing activation")?)?;
        let part = local(&self.tape.borrow().locals, shard)?.clone();
        let operands = if used.operand == 0 {
            [part, other]
        } else {
            [other, part]
        };
        self.checkpoint(step, Replay::Binary(operands), gathers).await
    }

    pub(super) async fn local<'a, Op: LocalOperation>(
        &self,
        step: u32,
        op: Op,
        units: Box<[PieceSet]>,
        inputs: impl Iterator<Item = Option<&'a Tensor>>,
    ) -> Result<Tensor> {
        let gathers = self.gathers(step);
        let mut borrowed = gathers.clone();
        let tensors = inputs
            .enumerate()
            .map(|(i, input)| {
                if let Some(tensor) = input {
                    return self.operand(step, i, tensor);
                }
                let (_, _, shard) = borrowed
                    .next()
                    .filter(|(_, used, _)| used.operand == i)
                    .context("missing local operand or gather")?;
                local(&self.tape.borrow().locals, shard).cloned()
            })
            .collect::<Result<Box<[_]>>>()?;
        let tracked = self.plan.values()[self.plan.inputs() + step as usize].tracked;
        if tracked && (Op::CHECKPOINT || gathers.clone().next().is_some()) {
            self.checkpoint(step, Replay::Local(tensors, Box::new((op, units))), gathers)
                .await
        } else {
            self.compute(step, async {
                crate::cast::wide_bf16_cotangent(op.forward(&tensors, &units).await?)
            })
            .await
        }
    }

    async fn checkpoint(
        &self,
        step: u32,
        mut replay: Replay,
        gathers: impl Iterator<Item = (u32, Use, ValueId)> + Clone,
    ) -> Result<Tensor> {
        for (entry, used, shard) in gathers.clone() {
            let input = &mut replay.inputs()[used.operand];
            *input = self.gather(entry, used, shard, input).await?;
        }
        let class = &self.plan.steps()[step as usize].class;
        let result = crate::recording::in_mode(false, replay.apply(class)).await?;
        for (_, used, shard) in gathers {
            replay.inputs()[used.operand] = local(&self.tape.borrow().locals, shard)?.clone();
        }
        self.finish(step, result.detach(), Some(replay))
    }

    // A resident weight (ZeRO-2) and a borrowed one (ZeRO-3) owe the same
    // per-use exchange, even when their output received no seed.
    async fn scatter(&self, entry: u32, from: &ValueLabel, term: Option<Tensor>) -> Result<Option<Tensor>> {
        let ExchangeEntry::Backward { value, transition, .. } = &self.plan.entries()[entry as usize] else {
            unreachable!()
        };
        let to = self.tracked(*value)?;
        // Only the source of a broadcast owes the replicated term.
        if !to.layout.holds(self.coord) {
            return Ok(None);
        }
        let term = match term {
            Some(term) => term,
            None => {
                zeros(
                    &from.local_dims(self.coord).expect("local use"),
                    from.format.value_dtype(),
                    self,
                )
                .await?
            }
        };
        transit::exchange(self, entry, transition, from, &to, Some(&term)).await
    }

    /// The result of transition `step` as the run computes on it.
    pub(super) fn arrived(&self, step: u32, result: &Tensor) -> Result<Tensor> {
        self.cut(ValueId(self.plan.inputs() as u32 + step), result)
    }
}

/// A region run at one coordinate: its local outputs, and what its backward pass needs.
pub struct Run<I, const O: usize> {
    pub(super) inputs: core::marker::PhantomData<I>,
    pub(super) seat: Seat,
    pub(super) outputs: [Option<Tensor>; O],
}

impl<I, const O: usize> core::fmt::Debug for Run<I, O> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Run")
            .field("coord", &self.seat.coord)
            .field("pass", &self.seat.pass)
            .field("outputs", &self.outputs)
            .finish_non_exhaustive()
    }
}

impl<I: RegionInputs, const O: usize> Run<I, O> {
    /// The agreed row, including the storage labels and names of the inputs that receive
    /// cotangents. A caller need not describe them a second time for backward.
    pub fn plan(&self) -> &SemanticPlan {
        &self.seat.plan
    }

    /// Whether a tracked input was cut from this exact view. The tape starts a fresh
    /// history, but does not copy the weight or change its layout.
    pub fn tracks_input(&self, input: usize, tensor: &Tensor) -> bool {
        input < self.plan().inputs()
            && self.seat.tape.borrow().locals[input].as_ref().is_some_and(|local| {
                local.shares_storage(tensor)
                    && local.start_offset() == tensor.start_offset()
                    && local.layout() == tensor.layout()
                    && local.format() == tensor.format()
            })
    }

    pub fn coord(&self) -> MeshCoord {
        self.seat.coord
    }

    pub fn pass(&self) -> u64 {
        self.seat.pass
    }

    /// This coordinate's local tensors of the outputs: a replica whole, a shard as the held
    /// pieces, `None` for a value that does not live here. An output the row tracks is a leaf,
    /// so a caller that computes on it and takes a gradient reads the output's cotangent
    /// there.
    pub fn outputs(&self) -> &[Option<Tensor>; O] {
        &self.outputs
    }

    /// The outputs of [`Self::outputs`], for a caller that runs no backward pass.
    pub fn into_outputs(self) -> [Option<Tensor>; O] {
        self.outputs
    }

    /// Take `cotangents`, one per output, back to the inputs.
    ///
    /// A cotangent is a local tensor spread as [`SemanticPlan::cotangent`] says for its value:
    /// a whole sum for a replica or partial, just the owned pieces for a shard. A replicated
    /// input with a sharded update returns only its reduced shard. `None` adds nothing. The
    /// result includes zeros and has `None` for inputs that are untracked or not held here.
    ///
    /// Every coordinate that ran the region calls this. The exchanges are the backward entries
    /// of the row under the pass number of the run, and a coordinate with nothing to send for
    /// one sends zeros.
    ///
    /// A pass that has started and is then refused, fails or is dropped before it ends poisons
    /// the exchange of the run, as [`follow`](super::follow) does.
    pub async fn backward(self, cotangents: [Option<Tensor>; O]) -> Result<I::Ports<Option<Tensor>>> {
        let mut results = vec![None; self.plan().inputs()];
        self.backward_with(cotangents, async |input, gradient| {
            results[input] = Some(gradient);
            Ok(())
        })
        .await?;
        results.try_into().ok().context("wrong cotangent arity")
    }

    /// As [`Self::backward`], handing off each locally held, tracked input
    /// once its cotangent is complete (including zeros). The callback can
    /// overlap the walk to the next input. It must not mutate the model:
    /// other VJPs may still read it, and a later failure invalidates the pass.
    pub async fn backward_with(
        self,
        cotangents: [Option<Tensor>; O],
        consume: impl AsyncFnMut(usize, Tensor) -> Result<()>,
    ) -> Result<()> {
        let underway = Underway::new(self.seat.exchange.clone());
        #[cfg(feature = "fastrace")]
        let (pass, coord) = (self.seat.pass, self.seat.coord);
        let returned = async { self.backward_state(cotangents).await?.walk(Walk::All, consume).await };
        #[cfg(feature = "fastrace")]
        let returned = super::tracing::pass("mesh.backward", pass, coord, returned);
        underway.end(returned.await)
    }

    /// Split a single stage's backward pass at its upstream activation. Input 0 is
    /// the only unnamed input that may be tracked. No other rank may participate in
    /// the row. Return its cotangent before computing the named gradients of
    /// checkpointed operations and matrix products. Non-replayable local rules
    /// remain indivisible. With no tracked activation, defer the whole backward.
    ///
    /// Keep the weights unchanged until [`WeightGradients::finish`] completes.
    pub async fn backward_input(self, cotangents: [Option<Tensor>; O]) -> Result<(Option<Tensor>, WeightGradients)> {
        let guard = Underway::new(self.seat.exchange.clone());
        let plan = self.plan();
        let stage = MeshAxis::Stage;
        anyhow::ensure!(
            plan.mesh().extent(MeshAxis::Slice) == 1
                && plan.mesh().extent(MeshAxis::Replica) == 1
                && plan
                    .values()
                    .iter()
                    .all(|v| v.label.layout.pinned(stage) == Some(self.coord().index(stage)))
                && plan.inputs() > 0
                && plan.binding(0).is_none()
                && (1..plan.inputs()).all(|i| plan.binding(i).is_some() || !plan.values()[i].tracked)
                && (0..plan.inputs()).all(|i| plan.update_shard(i).is_none()),
            "split backward requires a local stage with a single activation input and whole updates"
        );
        let split = plan.values()[0].tracked;
        let mut state = self.backward_state(cotangents).await?;
        let mut input = None;
        if split {
            state
                .walk(Walk::Input, async |_, gradient| {
                    input = Some(gradient);
                    Ok(())
                })
                .await?;
        }
        Ok((input, WeightGradients { guard, state, split }))
    }

    async fn backward_state(self, cotangents: [Option<Tensor>; O]) -> Result<Backward> {
        drop(self.outputs);
        let seat = &self.seat;
        let plan = &seat.plan;
        let tape = core::mem::take(&mut *seat.tape.borrow_mut());
        let own = |label: &ValueLabel| {
            label
                .local_dims(seat.coord)
                .map(|dims| (dims, label.format.value_dtype()))
        };

        // Every cotangent is checked before anything is sent.
        for (output, cotangent) in cotangents.iter().enumerate() {
            let Some(cotangent) = cotangent else { continue };
            let label = plan.cotangent(plan.outputs()[output]);
            let fits = label.as_ref().and_then(own).is_some_and(|(dims, dtype)| {
                cotangent.device() == seat.device.as_ref()
                    && *cotangent.shape() == *dims
                    && cotangent.format() == StorageFormat::Dense(dtype)
            });
            if !fits {
                let output = output as u32;
                return Err(Refusal::from(Cause::Cotangent { output }).into());
            }
        }

        // Nor does a pass start that an entry would stop halfway.
        for entry in plan.backward_entries() {
            if let ExchangeEntry::Backward {
                transition: transition @ Transition::TakeShard { .. },
                ..
            } = entry
            {
                anyhow::bail!("no rule sends a cotangent back through {:?}", transition.kind());
            }
        }

        let mut store = GradStore::new();
        for (output, cotangent) in cotangents.into_iter().enumerate() {
            if let Some(cotangent) = cotangent {
                store
                    .accumulate(local(&tape.locals, plan.outputs()[output])?, Some(&cotangent))
                    .await?;
            }
        }

        Ok(Backward {
            sent_back: vec![None; plan.backward_entries().len()].into(),
            seat: self.seat,
            tape,
            store,
        })
    }
}

/// The remaining work of [`Run::backward_input`]. Owns saved activations and seeds;
/// dropping it unfinished cancels the pass, including between the two walks.
#[must_use]
pub struct WeightGradients {
    guard: Underway,
    state: Backward,
    split: bool,
}

impl WeightGradients {
    /// Emit the named input gradients with the same contract as [`Run::backward_with`].
    pub async fn finish(mut self, consume: impl AsyncFnMut(usize, Tensor) -> Result<()>) -> Result<()> {
        let walk = if self.split { Walk::Weights } else { Walk::All };
        self.guard.end(self.state.walk(walk, consume).await)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Walk {
    All,
    Input,
    Weights,
}

struct Backward {
    seat: Seat,
    tape: Tape,
    store: GradStore,
    // First hop: terms from forward transitions. Later hops: the preceding sum.
    sent_back: Box<[Option<Tensor>]>,
}

impl Backward {
    async fn walk(&mut self, walk: Walk, mut consume: impl AsyncFnMut(usize, Tensor) -> Result<()>) -> Result<()> {
        let seat = &self.seat;
        let plan = &seat.plan;
        let Tape {
            locals,
            producers,
            ports,
        } = &mut self.tape;
        let store = &mut self.store;
        let sent_back = &mut self.sent_back;
        let own = |label: &ValueLabel| {
            label
                .local_dims(seat.coord)
                .map(|dims| (dims, label.format.value_dtype()))
        };
        let forward = plan.forward_entries().len();
        // The autograd leaves of replicated weights are whole. Their completed
        // shards cannot be accumulated into those leaves (different shapes).
        let mut reduced = std::collections::BTreeMap::new();
        let mut order = plan.backward.iter().copied();
        let mut next_port = 0;
        let mut next = async || -> Result<Option<(usize, Tensor)>> {
            for id in order.by_ref() {
                let value = id.0 as usize;
                // A split row has no per-use gathers or sharded updates. Keep the
                // weight placement chains (and their ports) intact for the second walk.
                if walk != Walk::All && plan.named_view(id) != (walk == Walk::Weights) {
                    while matches!(plan.backward_entries().get(next_port), Some(ExchangeEntry::Backward { value, .. }) if *value == id)
                    {
                        next_port += 1;
                    }
                    if walk == Walk::Weights
                        && let Some(step) = value.checked_sub(plan.inputs())
                        && let Some(Producer::Weights(replay, seed)) = producers[step].take()
                    {
                        replay.accumulate(&plan.steps()[step].class, &seed, store).await?;
                    }
                    continue;
                }
                let declared = seat.tracked(id)?;

                // Entries are grouped in the same order as the walk.
                while let Some(ExchangeEntry::Backward {
                    value: at,
                    transition,
                    uses,
                }) = plan.backward_entries().get(next_port)
                {
                    if *at != id {
                        break;
                    }
                    let port = next_port;
                    next_port += 1;
                    let entry = (forward + port) as u32;
                    let contributed = plan
                        .contribution(entry)
                        .context("a backward entry has a contribution")?;
                    let mine = match own(&contributed) {
                        Some((dims, dtype)) => {
                            let piled = match ports[port].take() {
                                Some(port) => store.finish_leaf(&port)?,
                                None => None,
                            };
                            Some(match (piled, sent_back[port].take()) {
                                (Some(piled), Some(sent)) => piled.add(&sent).await?,
                                (Some(only), None) | (None, Some(only)) => only,
                                // Nothing reached this coordinate's share, and a zero is not silence.
                                (None, None) => zeros(&dims, dtype, seat).await?,
                            })
                        }
                        None => None,
                    };
                    let next = match plan.backward_entries().get(port + 1) {
                        Some(ExchangeEntry::Backward { uses: more, .. }) if more == uses => {
                            plan.contribution(entry + 1)
                        }
                        _ => None,
                    };
                    let to = next.as_ref().unwrap_or(&declared);
                    let total = transit::exchange(seat, entry, transition, &contributed, to, mine.as_ref()).await?;
                    if next.is_some() {
                        sent_back[port + 1] = total;
                    } else if let Some(total) = total {
                        store.accumulate(local(locals, id)?, Some(&total)).await?;
                    }
                }

                // Consume a step's per-use entries even on nonparticipants.
                // Each borrowed port has a matching scatter after the gathers.
                let entries = plan.backward_entries();
                let first = next_port;
                while matches!(entries.get(next_port), Some(ExchangeEntry::Gather { used, .. })
                    if plan.inputs() + used.step as usize == value)
                {
                    next_port += 1;
                }
                let scatter = next_port;
                next_port += scatter - first;
                while matches!(entries.get(next_port), Some(ExchangeEntry::Backward { value: input, uses, .. })
                    if plan.inputs() + uses[0].step as usize == value && plan.reduction_shard(input.0 as usize).is_some())
                {
                    next_port += 1;
                }
                let Some(result) = locals[value].take() else { continue };
                let cotangent = store.finish_leaf(&result)?;
                let Some(step) = value.checked_sub(plan.inputs()) else {
                    let gradient = match reduced.remove(&id).or(cotangent) {
                        Some(gradient) => gradient,
                        None => {
                            zeros(
                                &declared.local_dims(seat.coord).expect("local input"),
                                declared.format.value_dtype(),
                                seat,
                            )
                            .await?
                        }
                    };
                    return Ok(Some((value, gradient)));
                };
                let planned = &plan.steps()[step];
                let OpClass::Transition(transition) = &planned.class else {
                    let seed = cotangent.as_ref();
                    let mut producer = producers[step].take().context("missing local producer")?;
                    if walk == Walk::Input
                        && let Some(seed) = seed
                    {
                        producer = producer.split(plan, step, locals, ports, store, seed).await?;
                    }
                    match producer {
                        Producer::Weights(..) => {
                            producers[step] = Some(producer);
                            continue;
                        }
                        Producer::Recorded(result) => {
                            if seed.is_some() {
                                store.accumulate(&result, seed).await?;
                            }
                        }
                        Producer::Replay(mut replay) => {
                            // Even a seat without a seed must supply its shards.
                            for (i, port) in (first..scatter).enumerate() {
                                let ExchangeEntry::Gather { used, shard } = entries[port] else {
                                    unreachable!()
                                };
                                let input = &mut replay.inputs()[used.operand];
                                let weight = seat.gather((forward + port) as u32, used, shard, input).await?;
                                *input = leaf(&weight, &seat.tracked(shard)?)?;
                                ports[scatter + i] = Some(input.clone());
                            }
                            if let Some(seed) = seed {
                                replay.accumulate(&planned.class, seed, store).await?;
                            }
                        }
                    }
                    for port in scatter..next_port {
                        let entry = (forward + port) as u32;
                        let ExchangeEntry::Backward { value: input, .. } = entries[port] else {
                            unreachable!()
                        };
                        let port = ports[port].take().context("missing weight port")?;
                        let term = store.finish_leaf(&port)?;
                        drop(port);
                        let from = plan.contribution(entry).context("missing weight gradient")?;
                        if let Some(part) = seat.scatter(entry, &from, term).await? {
                            if plan.reduction_shard(input.0 as usize).is_some() {
                                let sum = transit::add(reduced.remove(&input), part).await?;
                                reduced.insert(input, sum);
                            } else {
                                store.accumulate(local(locals, input)?, Some(&part)).await?;
                            }
                        }
                    }
                    continue;
                };
                let Some(cotangent) = cotangent else { continue };
                let source = planned.operands[0];
                let source_local = || local(locals, source);
                let axis = transition.axis();
                let index = seat.coord.index(axis);
                match transition {
                    Transition::AllReduce { .. } => {
                        let from = &plan.values()[source.0 as usize].label;
                        // Collected candidates lie along the last axis in index order, and each
                        // coordinate is owed the cotangent of its own. It differs by coordinate under
                        // a replica's label, which holds because it is never exchanged or handed out.
                        let cotangent = match from.layout.spread(axis) {
                            Some(Spread::Partial(ReduceKind::MaxWithIndex)) => {
                                cotangent.narrow(-1, index as usize, 1)?
                            }
                            _ => cotangent,
                        };
                        store.accumulate(source_local()?, Some(&cotangent)).await?;
                    }
                    Transition::BroadcastFrom { root, .. } => {
                        if index == *root {
                            store.accumulate(source_local()?, Some(&cotangent)).await?;
                        }
                    }
                    Transition::AllGather { .. } => {
                        let from = &plan.values()[source.0 as usize].label;
                        let Some(Spread::Shard { tensor_axis, pieces }) = from.layout.spread(axis) else {
                            anyhow::bail!("step {step} gathers a value that is not sharded along its axis");
                        };
                        let held = transit::take(&cotangent, *tensor_axis, &pieces.held_by(index)).await?;
                        store.accumulate(source_local()?, Some(&held)).await?;
                    }
                    Transition::TakeShard { .. } | Transition::ReduceScatter { .. } => {
                        let used = Use {
                            step: step as u32,
                            operand: 0,
                        };
                        // A result no output depends on sends nothing back.
                        if let Some(entry) = plan.backward_entry(used) {
                            let slot = &mut sent_back[entry as usize - forward];
                            *slot = Some(match slot.take() {
                                Some(sum) => sum.add(&cotangent).await?,
                                None => cotangent,
                            });
                        }
                    }
                }
            }

            Ok(None)
        };
        // Backpressure after one handoff, not an unbounded queue of transfers.
        let mut ready = next().await?;
        while let Some((input, gradient)) = ready {
            ((), ready) = futures_util::future::try_join(consume(input, gradient), next()).await?;
        }
        Ok(())
    }
}

fn local(locals: &[Option<Tensor>], value: ValueId) -> Result<&Tensor> {
    locals[value.0 as usize]
        .as_ref()
        .context("a tracked value that lives here has a local tensor")
}

async fn zeros(dims: &[usize], dtype: crate::DType, seat: &Seat) -> Result<Tensor> {
    let bytes = vec![0; StorageFormat::Dense(dtype).bytes_for_shape(dims)?];
    from_le_bytes(&bytes, dtype, dims, &seat.device).await
}
