//! The backward pass of a run: local tapes cut where the row says, and joined by its entries.
//!
//! What is tracked is the row's to say, never the caller's tensors or the recording mode around
//! the run. A fresh leaf at each step keeps one local VJP from chasing a whole
//! model through Tensor autograd. After the last use the row collects the
//! contributions, runs that step's VJP once, and releases its local history.

use core::cell::RefCell;
use std::rc::Rc;

use anyhow::Context as _;

use super::handoff::Underway;
use super::refusal::{
    Cause,
    Refusal,
    RefusedAt,
};
use super::scope::Seat;
use super::{
    ExchangeEntry,
    MeshAxis,
    MeshCoord,
    OpClass,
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

#[derive(Clone)]
enum Producer {
    Recorded(Tensor),
    // Only the other operand. Saving the result's history here would also
    // save the whole weight, defeating the point of gathering it on demand.
    Replay(Tensor),
}

impl Tape {
    pub(super) fn new(plan: &SemanticPlan) -> Rc<RefCell<Self>> {
        Rc::new(RefCell::new(Self {
            locals: vec![None; plan.values().len()].into(),
            producers: vec![None; plan.steps().len()].into(),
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

    fn finish(&self, step: u32, result: Tensor, replay: Option<Tensor>) -> Result<Tensor> {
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
                Some(other) => Producer::Replay(other),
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

    pub(super) async fn borrow_weight(&self, step: u32, inputs: [Option<&Tensor>; 2]) -> Result<Tensor> {
        let entry = self
            .plan
            .forward_entry(step)
            .context("missing local operand or gather")?;
        let ExchangeEntry::Gather { used, shard } = self.plan.entries()[entry as usize] else {
            unreachable!()
        };
        let other = 1 - used.operand;
        let other = self.operand(step, other, inputs[other].context("missing activation")?)?;
        let part = local(&self.tape.borrow().locals, shard)?.clone();
        let weight = self.gather(entry, used, shard, &part).await?;
        let result = crate::recording::in_mode(false, self.apply(used, &weight, &other)).await?;
        self.finish(step, result, Some(other))
    }

    fn apply<'a>(
        &'a self,
        used: Use,
        weight: &'a Tensor,
        other: &'a Tensor,
    ) -> impl Future<Output = Result<Tensor>> + 'a {
        let (lhs, rhs) = if used.operand == 0 {
            (weight, other)
        } else {
            (other, weight)
        };
        evaluate(&self.plan.steps()[used.step as usize].class, lhs, rhs)
    }

    // Both exchanges are unconditional, even if this replica has no seed.
    // Only the VJP needs a history, and it dies before the next step runs.
    async fn replay(
        &self,
        entry: u32,
        locals: &[Option<Tensor>],
        other: &Tensor,
        seed: Option<&Tensor>,
        store: &mut GradStore,
    ) -> Result<()> {
        let ExchangeEntry::Gather { used, shard } = self.plan.entries()[entry as usize] else {
            unreachable!()
        };
        let part = local(locals, shard)?;
        let send = entry + 1;
        let from = self.plan.contribution(send).context("a weight has a gradient")?;
        let weight = self.gather(entry, used, shard, part).await?;
        let term = if let Some(seed) = seed {
            let weight = leaf(&weight, &from)?;
            let producer = crate::recording::in_mode(true, self.apply(used, &weight, other)).await?;
            store.accumulate(&producer, Some(seed)).await?;
            store.finish_leaf(&weight)?
        } else {
            None
        };
        drop(weight);
        let reduced = self.scatter(send, &from, term).await?;
        store.accumulate(part, reduced.as_ref()).await
    }

    // A recorded use (ZeRO-2) and a replayed one (ZeRO-3) owe the same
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
        let returned = self.send_back(cotangents, consume);
        #[cfg(feature = "fastrace")]
        let returned = super::tracing::pass("mesh.backward", pass, coord, returned);
        underway.end(returned.await)
    }

    async fn send_back(
        self,
        cotangents: [Option<Tensor>; O],
        mut consume: impl AsyncFnMut(usize, Tensor) -> Result<()>,
    ) -> Result<()> {
        drop(self.outputs);
        let seat = &self.seat;
        let plan = &seat.plan;
        let Tape {
            mut locals,
            mut producers,
            mut ports,
        } = core::mem::take(&mut *seat.tape.borrow_mut());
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
                    .accumulate(local(&locals, plan.outputs()[output])?, Some(&cotangent))
                    .await?;
            }
        }

        let forward = plan.forward_entries().len();
        // First hop: terms from forward transitions. Later hops: the preceding sum.
        let mut sent_back: Box<[Option<Tensor>]> = vec![None; plan.backward_entries().len()].into();
        // The autograd leaves of replicated weights are whole. Their completed
        // shards cannot be accumulated into those leaves (different shapes).
        let mut reduced = std::collections::BTreeMap::new();
        let mut order = plan.backward.iter().copied();
        let mut next_port = 0;
        let mut next = async || -> Result<Option<(usize, Tensor)>> {
            for id in order.by_ref() {
                let value = id.0 as usize;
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
                        store.accumulate(local(&locals, id)?, Some(&total)).await?;
                    }
                }

                let entry = (forward + next_port) as u32;
                let scatter = match plan.backward_entries().get(next_port) {
                    Some(ExchangeEntry::Gather { used, .. }) if plan.inputs() + used.step as usize == value => {
                        next_port += 2; // replay: gather and reduce-scatter, also on nonparticipants
                        None
                    }
                    Some(ExchangeEntry::Backward { value: input, uses, .. })
                        if plan.inputs() + uses[0].step as usize == value
                            && plan.reduction_shard(input.0 as usize).is_some() =>
                    {
                        let port = next_port;
                        next_port += 1;
                        Some((*input, port))
                    }
                    _ => None,
                };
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
                let producer = producers[step].take();
                if let Some(Producer::Replay(other)) = producer {
                    seat.replay(entry, &locals, &other, cotangent.as_ref(), &mut store)
                        .await?;
                    continue;
                }
                let planned = &plan.steps()[step];
                let OpClass::Transition(transition) = &planned.class else {
                    let Some(Producer::Recorded(result)) = producer else {
                        anyhow::bail!("missing local producer")
                    };
                    if let Some(cotangent) = cotangent {
                        store.accumulate(&result, Some(&cotangent)).await?;
                    }
                    if let Some((input, port)) = scatter {
                        let port = ports[port].take().context("missing weight port")?;
                        let term = store.finish_leaf(&port)?;
                        let from = plan.contribution(entry).context("missing weight gradient")?;
                        if let Some(part) = seat.scatter(entry, &from, term).await? {
                            let sum = transit::add(reduced.remove(&input), part).await?;
                            reduced.insert(input, sum);
                        }
                    }
                    continue;
                };
                let Some(cotangent) = cotangent else { continue };
                let source = planned.operands[0];
                let source_local = || local(&locals, source);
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
