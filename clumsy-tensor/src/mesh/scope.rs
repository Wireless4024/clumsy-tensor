//! Regions: one member function, recorded as a plan row and then run by following that row.

use core::cell::{
    Cell,
    RefCell,
};
use core::sync::atomic::{
    AtomicU64,
    Ordering,
};
use std::rc::Rc;

use anyhow::Context as _;

use super::handoff::Underway;
use super::local::{
    LocalLayout,
    LocalOperation,
    LocalStep,
};
use super::plan::PlanBuilder;
use super::refusal::{
    Cause,
    DrawFault,
    InputFault,
    Refusal,
    RefusedAt,
};
use super::rules::{
    Slot,
    compose,
    slot,
};
use super::tape::Tape;
use super::value::Handle;
use super::{
    Exchange,
    InputBinding,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    MeshShape,
    MeshValue,
    OpClass,
    OpKey,
    PlannedValue,
    RegionOutput,
    Run,
    SemanticPlan,
    Step,
    ValueId,
    ValueLabel,
};
use crate::{
    Device,
    Tensor,
};

clumsy_runtime::task_local! { static SCOPE: Scope; }

static NEXT_SCOPE: AtomicU64 = AtomicU64::new(0);

/// The region the current task is in.
struct Scope {
    id: u64,
    mode: Mode,
}

enum Mode {
    /// A dry run: each step is checked against the rulebook and recorded.
    Record(RefCell<PlanBuilder>),
    /// A run: each step is checked against the row, then computed.
    Follow { seat: Seat, next: Cell<u32> },
}

/// One coordinate's place in one run of a plan.
#[derive(Clone)]
pub(super) struct Seat {
    pub(super) plan: Rc<SemanticPlan>,
    pub(super) coord: MeshCoord,
    pub(super) pass: u64,
    pub(super) device: Device,
    pub(super) exchange: Rc<dyn Exchange>,
    pub(super) tape: Rc<RefCell<Tape>>,
}

/// A step that passed its check.
pub(super) struct Recorded {
    pub(super) handle: Handle,
    /// In a run, where it runs and which step of the row it is.
    pub(super) run: Option<(Seat, u32)>,
}

/// An input of a region as its author declares it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Declared {
    /// The value as supplied to [`follow`] and returned by [`Run::backward`].
    pub label: ValueLabel,
    /// Whether a cotangent flows back to it.
    pub tracked: bool,
    /// Named state may have different storage, reduction and compute layouts.
    pub binding: Option<InputBinding>,
}

impl Declared {
    /// An ordinary operand, used where it is supplied.
    pub fn new(label: ValueLabel, tracked: bool) -> Self {
        Self {
            label,
            tracked,
            binding: None,
        }
    }

    /// Validate one declaration independently of the other inputs of the row.
    pub fn check(&self) -> Result<(), InputFault> {
        let Self {
            label,
            tracked,
            binding,
        } = self;
        let check = |layout: &MeshLayout| {
            if layout.mesh() != label.layout.mesh() {
                Err(InputFault::OtherMesh)
            } else if !layout.shards_fit(&label.dims) {
                Err(InputFault::Shape)
            } else if layout.partial_kind().is_some() {
                Err(InputFault::Partial)
            } else if binding.is_some()
                && let Some(axis) = layout.empty_shard()
            {
                Err(InputFault::EmptyShard(axis))
            } else {
                Ok(())
            }
        };
        check(&label.layout)?;
        if matches!(label.format, crate::StorageFormat::Encoded(_)) {
            if !label.local_format() || label.format.bytes_for_shape(&label.dims).is_err() {
                return Err(InputFault::Shape);
            }
            if binding.as_ref().is_some_and(|binding| binding.compute != label.layout) {
                return Err(InputFault::Placement);
            }
        }
        if *tracked && label.cotangent().is_none() {
            return Err(InputFault::Cotangent);
        }
        if let Some(binding) = binding {
            if binding.name.is_empty() || binding.gradient.layout(&label.layout).is_some() != *tracked {
                return Err(InputFault::Binding);
            }
            let mut from = &label.layout;
            for to in binding.gradient.via().into_iter().chain([&binding.compute]) {
                check(to)?;
                // A broadcast can leave a pin, but no transition moves a value onto one.
                if MeshAxis::ALL
                    .into_iter()
                    .any(|axis| matches!(slot(to, axis), Slot::At(root) if slot(from, axis) != Slot::At(root)))
                {
                    return Err(InputFault::Placement);
                }
                from = to;
            }
            // A cut owns the update, not just an intermediate reduction. A
            // broadcast may replicate its compute view but not its owners.
            if let Some(update) = binding.gradient.update_shard() {
                check(update)?;
                if !binding.valid_update(&label.layout, update) {
                    return Err(InputFault::Placement);
                }
                if let Some(axis) = update.replicated_axis() {
                    return Err(InputFault::ReplicatedUpdate(axis));
                }
            }
        }
        Ok(())
    }
}

impl InputBinding {
    // For ordinary placements, lower both edges so their adjoints visit
    // the gradient view before returning the stored pieces.
    async fn present(&self, value: &mut MeshValue, storage: &MeshLayout) -> crate::Result<()> {
        let mut from = storage;
        for to in self.gradient.via().into_iter().chain([&self.compute]) {
            let changed = |&axis: &MeshAxis| slot(from, axis) != slot(to, axis);
            // Free every changing tensor axis before cutting any of them: two mesh axes
            // can trade the tensor axes they cut.
            for axis in MeshAxis::ALL.into_iter().filter(changed) {
                match slot(from, axis) {
                    Slot::At(root) => *value = value.broadcast_from(axis, root).await?,
                    Slot::Shard { .. } => *value = value.all_gather(axis).await?,
                    _ => {}
                }
            }
            for axis in MeshAxis::ALL.into_iter().filter(changed) {
                if let Slot::Shard { tensor_axis, pieces } = slot(to, axis) {
                    *value = value.take_shard(axis, tensor_axis, pieces.clone()).await?;
                }
            }
            from = to;
        }
        Ok(())
    }
}

// Conversion must preserve port order, including at the optimizer boundary.
mod sealed {
    pub trait Inputs<T> {}
    impl<T, const N: usize> Inputs<T> for [T; N] {}
    impl<T> Inputs<T> for Box<[T]> {}
}

/// A region can bind a fixed list (`[MeshValue; N]`) or an inventory whose
/// length comes from the model (`Box<[MeshValue]>`). Declarations, local
/// payloads and returned cotangents have the same arity as the handles.
pub trait RegionInputs<T = MeshValue>: sealed::Inputs<T> + TryFrom<Vec<T>> + AsRef<[T]> + AsMut<[T]> {
    type Ports<U>: RegionInputs<U>;
}

impl<T, const N: usize> RegionInputs<T> for [T; N] {
    type Ports<U> = [U; N];
}

impl<T> RegionInputs<T> for Box<[T]> {
    type Ports<U> = Box<[U]>;
}

/// Derive the plan row of `region` from the labels of its inputs. Nothing is computed: each
/// operation checks the rulebook and records its step.
///
/// The row depends on no coordinate. Every coordinate of the mesh derives the same one, also
/// for a value it does not hold, so the sender and the receiver of an exchange agree on its
/// entry. A step is tracked when recording is on, one of its operands is tracked and its
/// result has a cotangent, so a region under [`no_grad`](crate::no_grad) owes no backward
/// exchange and an index is never tracked.
///
/// A region takes its steps one at a time: it awaits each before it starts the next. The row
/// lists them in that order, and a run that starts two at once may meet them in another one and
/// be refused.
pub async fn dry_run<I: RegionInputs, const O: usize>(
    mesh: MeshShape,
    inputs: I::Ports<Declared>,
    region: impl AsyncFnOnce(I) -> crate::Result<[RegionOutput; O]>,
) -> crate::Result<SemanticPlan> {
    let inputs = inputs.as_ref();
    let mut names = std::collections::BTreeSet::new();
    for (input, declared) in inputs.iter().enumerate() {
        let fault = if declared.label.layout.mesh() != mesh {
            Some(InputFault::OtherMesh)
        } else if declared
            .binding
            .as_ref()
            .is_some_and(|binding| !names.insert(&binding.name))
        {
            Some(InputFault::Binding)
        } else {
            declared.check().err()
        };
        if let Some(fault) = fault {
            let input = input as u32;
            return Err(Refusal::from(Cause::Input { input, fault }).into());
        }
    }
    let bindings = inputs.iter().map(|input| input.binding.clone()).collect();
    let values = inputs
        .iter()
        .map(|input| PlannedValue {
            label: input.label.clone(),
            tracked: input.tracked,
        })
        .collect();
    let id = NEXT_SCOPE.fetch_add(1, Ordering::Relaxed);
    let scope = Scope {
        id,
        mode: Mode::Record(RefCell::new(PlanBuilder::new(mesh, bindings, values))),
    };
    let handles = (0..inputs.len())
        .map(|input| MeshValue::input(id, ValueId(input as u32), None))
        .collect::<Vec<_>>();
    let mut handles = I::try_from(handles).ok().context("wrong region arity")?;
    SCOPE
        .scope(scope, async move {
            for (value, input) in handles.as_mut().iter_mut().zip(inputs) {
                if let Some(binding) = &input.binding {
                    binding.present(value, &input.label.layout).await?;
                }
            }
            let outputs = region(handles).await?;
            SCOPE.with(|scope| scope.close(&outputs)?.context("a dry run closes with its row"))
        })
        .await
}

/// Run `region` at `coord` by following `plan`, the row a dry run of the same region gave.
///
/// `inputs` are this coordinate's local tensors on `device`: a replica whole, a shard as the
/// pieces the coordinate holds, and `None` for a value that does not live here. Each step is
/// checked against the row before it computes, and a run that leaves the row is refused. The
/// outputs of the [`Run`] are local tensors in the same sense.
///
/// All coordinates participating in a communicating row follow the same region
/// with the same `pass` and an `exchange` that reaches the others. Independent
/// communicating runs in flight on that exchange need distinct pass numbers.
/// Received values are decoded on `device`.
///
/// An ordered pipeline can reuse a pass across microbatches. All replicas and
/// slices of a stage issue its forwards and backwards in the same order, one
/// at a time. No row exchanges across stages: those routes and their keys
/// belong to the schedule. Retained tapes alone do not occupy a route.
///
/// What is tracked is the row's to say. The history of every input ends at the run, the
/// recording mode around the call is not read, and a step records exactly when its row tracks
/// its result. [`Run::backward`] is the way back to the inputs.
///
/// A run that has started and is then refused, fails or is dropped before it ends poisons
/// `exchange`, so the other coordinates end with its cause instead of waiting for it. A run
/// starts at the first poll of this future. The poison is the exchange's and stays: every
/// other pass in flight on it ends as well and no later one is carried, so trying again takes
/// a new exchange.
pub async fn follow<I: RegionInputs, const O: usize>(
    plan: &Rc<SemanticPlan>,
    coord: MeshCoord,
    pass: u64,
    device: &Device,
    exchange: Rc<dyn Exchange>,
    inputs: I::Ports<Option<Tensor>>,
    region: impl AsyncFnOnce(I) -> crate::Result<[RegionOutput; O]>,
) -> crate::Result<Run<I, O>> {
    let underway = Underway::new(exchange.clone());
    let run = seat_and_run(plan, coord, pass, device, exchange, inputs, region);
    #[cfg(feature = "fastrace")]
    let run = super::tracing::pass("mesh.forward", pass, coord, run);
    underway.end(run.await)
}

async fn seat_and_run<I: RegionInputs, const O: usize>(
    plan: &Rc<SemanticPlan>,
    coord: MeshCoord,
    pass: u64,
    device: &Device,
    exchange: Rc<dyn Exchange>,
    inputs: I::Ports<Option<Tensor>>,
    region: impl AsyncFnOnce(I) -> crate::Result<[RegionOutput; O]>,
) -> crate::Result<Run<I, O>> {
    let inputs = inputs.as_ref();
    let mesh = plan.mesh();
    mesh.check(coord)?;
    for (value, planned) in plan.values().iter().enumerate() {
        if let Some(axis) = planned.label.layout.empty_shard() {
            let value = value as u32;
            return Err(Refusal::from(Cause::EmptyShard { value, axis }).into());
        }
    }
    let refuse = |input: usize, fault| {
        let input = input as u32;
        Refusal::from(Cause::Input { input, fault })
    };
    if plan.inputs() != inputs.len() {
        return Err(refuse(plan.inputs().min(inputs.len()), InputFault::Count).into());
    }
    for (input, local) in inputs.iter().enumerate() {
        let label = &plan.values()[input].label;
        let fits = match (label.local_dims(coord), local) {
            (None, None) => true,
            (Some(dims), Some(local)) => {
                local.device() == device.as_ref() && *local.shape() == *dims && local.format() == label.format
            }
            _ => false,
        };
        if !fits {
            return Err(refuse(input, InputFault::Payload).into());
        }
        // A caller's leaf takes its cotangent back in the element type it declared.
        let declared = local.as_ref().and_then(Tensor::gradient_spec);
        let given = plan.cotangent(ValueId(input as u32));
        if let (Some(declared), Some(given)) = (declared, given)
            && declared.dtype() != given.format.value_dtype()
        {
            return Err(refuse(input, InputFault::Cotangent).into());
        }
    }
    let id = NEXT_SCOPE.fetch_add(1, Ordering::Relaxed);
    let seat = Seat {
        plan: plan.clone(),
        coord,
        pass,
        device: device.clone(),
        exchange,
        tape: Tape::new(plan),
    };
    let mut handles = Vec::with_capacity(inputs.len());
    for (input, local) in inputs.iter().enumerate() {
        let local = match local {
            Some(local) => Some(seat.cut(ValueId(input as u32), local)?),
            None => None,
        };
        handles.push(MeshValue::input(id, ValueId(input as u32), local));
    }
    let mut handles = I::try_from(handles).map_err(|_| refuse(0, InputFault::Count))?;
    let scope = Scope {
        id,
        mode: Mode::Follow {
            seat: seat.clone(),
            next: Cell::new(0),
        },
    };
    let mut outputs = SCOPE
        .scope(scope, async move {
            for (input, value) in handles.as_mut().iter_mut().enumerate() {
                if let Some(binding) = plan.binding(input) {
                    binding.present(value, &plan.values()[input].label.layout).await?;
                }
            }
            let outputs = region(handles).await?;
            SCOPE.with(|scope| scope.close(&outputs))?;
            Ok::<_, anyhow::Error>(outputs.map(RegionOutput::into_local))
        })
        .await?;
    for (output, local) in outputs.iter_mut().enumerate() {
        if let Some(tensor) = local {
            *tensor = seat.hand_out(plan.outputs()[output], tensor)?;
        }
    }
    Ok(Run {
        seat,
        outputs,
        inputs: core::marker::PhantomData,
    })
}

/// Check one operation of the current region and record it as the next step. `partial` is the
/// outcome the caller's return type states.
pub(super) fn record(op: OpKey, class: OpClass, operands: &[Handle], partial: bool) -> Result<Recorded, Refusal> {
    SCOPE
        .try_with(|scope| {
            let at = scope.at(op);
            let operands = scope.operands(at, operands)?;
            scope.record(at, class, operands, Outcome::Typed(partial))
        })
        .unwrap_or_else(|| Err(Cause::NoPlan.into()))
}

/// Build the same signature in both modes. Nothing from the current coordinate
/// (not even whether it holds an input) enters the operation's declaration.
pub(super) fn record_local<Op: LocalOperation>(
    operation: &Op,
    operands: &[Handle],
) -> Result<(Recorded, Op, LocalLayout), Refusal> {
    let op = OpKey::of::<Op>();
    SCOPE
        .try_with(|scope| {
            let at = scope.at(op);
            let operands = scope.operands(at, operands)?;
            let bind = |labels: Vec<&ValueLabel>| {
                let (step, bound) = LocalStep::bind(operation, &labels)?;
                let resolved = step.resolve(&labels)?;
                Ok((step, bound, resolved))
            };
            let (step, bound, resolved) = match &scope.mode {
                Mode::Record(plan) => {
                    let plan = plan.borrow();
                    bind(operands.iter().map(|&id| &plan.value(id).label).collect())
                }
                Mode::Follow { seat, .. } => bind(
                    operands
                        .iter()
                        .map(|id| &seat.plan.values()[id.0 as usize].label)
                        .collect(),
                ),
            }
            .map_err(|cause| Refusal { at: Some(at), cause })?;
            let recorded = scope.record(at, OpClass::Local(step), operands, Outcome::Local(&resolved.label))?;
            Ok((recorded, bound, resolved))
        })
        .unwrap_or_else(|| Err(Cause::NoPlan.into()))
}

// Built-ins ask for a whole value or a partial by return type. A local operation
// derives its label together with the unit maps it needs to execute.
enum Outcome<'a> {
    Typed(bool),
    Local(&'a ValueLabel),
}

impl Outcome<'_> {
    fn check(&self, label: &ValueLabel) -> Result<(), Cause> {
        match self {
            Self::Typed(partial) if label.layout.partial_kind().is_some() != *partial => Err(Cause::WrongOutcome {
                expected_partial: *partial,
            }),
            Self::Local(expected) if *expected != label => Err(Cause::Strayed),
            _ => Ok(()),
        }
    }
}

impl Scope {
    fn own(&self, handle: Handle) -> Result<ValueId, Refusal> {
        if handle.scope == self.id {
            Ok(handle.id)
        } else {
            Err(Cause::ForeignValue.into())
        }
    }

    fn at(&self, op: OpKey) -> RefusedAt {
        let step = match &self.mode {
            Mode::Record(plan) => plan.borrow().next_step(),
            Mode::Follow { next, .. } => next.get(),
        };
        RefusedAt { step, op }
    }

    fn operands(&self, at: RefusedAt, operands: &[Handle]) -> Result<Box<[ValueId]>, Refusal> {
        operands
            .iter()
            .map(|&operand| self.own(operand))
            .collect::<Result<Box<[_]>, _>>()
            .map_err(|error| Refusal { at: Some(at), ..error })
    }

    fn record(
        &self,
        at: RefusedAt,
        class: OpClass,
        operands: Box<[ValueId]>,
        outcome: Outcome<'_>,
    ) -> Result<Recorded, Refusal> {
        let RefusedAt { op, step } = at;
        let refuse = |error: Refusal| Refusal { at: Some(at), ..error };
        match &self.mode {
            Mode::Record(plan) => {
                let mut plan = plan.borrow_mut();
                if let OpClass::Draw { site, label, .. } = &class {
                    let fault = if label.layout.mesh() != plan.mesh() {
                        Some(DrawFault::OtherMesh)
                    } else if plan.draws(*site) {
                        Some(DrawFault::Site)
                    } else {
                        None
                    };
                    if let Some(fault) = fault {
                        return Err(refuse(Cause::Draw(fault).into()));
                    }
                }
                let label = match outcome {
                    Outcome::Typed(_) => {
                        let labels: Vec<_> = operands.iter().map(|&operand| &plan.value(operand).label).collect();
                        let label = compose(&class, &labels).map_err(refuse)?;
                        outcome.check(&label).map_err(|cause| refuse(cause.into()))?;
                        label
                    }
                    Outcome::Local(label) => label.clone(),
                };
                // A step is on the tape when recording is on, its result can have a cotangent
                // and one can reach an operand.
                let tracked = crate::recording::enabled()
                    && label.cotangent().is_some()
                    && operands.iter().any(|&operand| plan.value(operand).tracked);
                let id = plan.push(Step { op, class, operands }, PlannedValue { label, tracked });
                Ok(Recorded {
                    handle: Handle { scope: self.id, id },
                    run: None,
                })
            }
            Mode::Follow { seat, next } => {
                let plan = &seat.plan;
                if plan.steps().get(step as usize) != Some(&Step { op, class, operands }) {
                    return Err(refuse(Cause::Strayed.into()));
                }
                let id = ValueId(plan.inputs() as u32 + step);
                outcome
                    .check(&plan.values()[id.0 as usize].label)
                    .map_err(|cause| refuse(cause.into()))?;
                next.set(step + 1);
                Ok(Recorded {
                    handle: Handle { scope: self.id, id },
                    run: Some((seat.clone(), step)),
                })
            }
        }
    }

    /// End the region. A dry run gives its row. A run must have taken every step of its row and
    /// hand back the row's outputs.
    fn close(&self, outputs: &[RegionOutput]) -> Result<Option<SemanticPlan>, Refusal> {
        let outputs = outputs
            .iter()
            .map(|output| self.own(output.handle()))
            .collect::<Result<Box<[_]>, _>>()?;
        match &self.mode {
            Mode::Record(plan) => Ok(Some(plan.borrow().finish(outputs)?)),
            Mode::Follow { seat, next } => {
                if next.get() as usize != seat.plan.steps().len() || *outputs != *seat.plan.outputs() {
                    return Err(Cause::Strayed.into());
                }
                Ok(None)
            }
        }
    }
}
