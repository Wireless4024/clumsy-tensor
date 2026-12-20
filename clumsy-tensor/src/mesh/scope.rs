//! Regions: one member function, recorded as a plan row before anything is computed.

use core::cell::RefCell;
use core::sync::atomic::{
    AtomicU64,
    Ordering,
};

use super::plan::PlanBuilder;
use super::refusal::{
    Cause,
    InputFault,
    Refusal,
    RefusedAt,
};
use super::rules::{
    compose,
    fits,
};
use super::value::Handle;
use super::{
    MeshAxis,
    MeshCoord,
    MeshShape,
    MeshValue,
    OpClass,
    OpKey,
    PlannedValue,
    RegionOutput,
    SemanticPlan,
    Spread,
    Step,
    ValueId,
    ValueLabel,
};

clumsy_runtime::task_local! { static SCOPE: Scope; }

static NEXT_SCOPE: AtomicU64 = AtomicU64::new(0);

/// The region the current task is recording.
struct Scope {
    id: u64,
    plan: RefCell<PlanBuilder>,
}

/// An input of a region as its author declares it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Declared {
    pub label: ValueLabel,
    /// Whether a cotangent flows back to it.
    pub tracked: bool,
}

/// Derive the plan row of `region` at `coord` from the labels of its inputs. Nothing is
/// computed: each operation checks the rulebook and records its step.
///
/// Every coordinate that holds the inputs runs the same region and derives the same row. A
/// step is tracked when recording is on and one of its operands is tracked, so a region under
/// [`no_grad`](crate::no_grad) owes no backward exchange.
pub async fn dry_run<const I: usize, const O: usize>(
    mesh: MeshShape,
    coord: MeshCoord,
    inputs: [Declared; I],
    region: impl AsyncFnOnce([MeshValue; I]) -> crate::Result<[RegionOutput; O]>,
) -> crate::Result<SemanticPlan> {
    mesh.check(coord).map_err(|error| Refusal::from(Cause::from(error)))?;
    let mut values = Vec::with_capacity(I);
    for (input, Declared { label, tracked }) in inputs.into_iter().enumerate() {
        let fault = if label.layout.mesh() != mesh {
            Some(InputFault::OtherMesh)
        } else if !shards_fit(&label) {
            Some(InputFault::Shape)
        } else if label.layout.partial_kind().is_some() {
            Some(InputFault::Partial)
        } else if !label.layout.holds(coord) {
            Some(InputFault::NotHeld)
        } else {
            None
        };
        if let Some(fault) = fault {
            let input = input as u32;
            return Err(Refusal::from(Cause::Input { input, fault }).into());
        }
        values.push(PlannedValue { label, tracked });
    }
    let id = NEXT_SCOPE.fetch_add(1, Ordering::Relaxed);
    let scope = Scope {
        id,
        plan: RefCell::new(PlanBuilder::new(mesh, values)),
    };
    let handles = core::array::from_fn(|input| MeshValue::new(id, ValueId(input as u32)));
    SCOPE
        .scope(scope, async move {
            let outputs = region(handles).await?;
            SCOPE.with(|scope| {
                let outputs = outputs
                    .iter()
                    .map(|output| scope.own(output.handle()))
                    .collect::<Result<Box<[_]>, _>>()?;
                Ok(scope.plan.borrow().finish(outputs)?)
            })
        })
        .await
}

/// Check one operation of the current region against the rulebook and record its step.
/// `partial` is the outcome the caller's return type states.
pub(super) fn record(op: OpKey, class: OpClass, operands: &[Handle], partial: bool) -> Result<Handle, Refusal> {
    SCOPE
        .try_with(|scope| scope.record(op, class, operands, partial))
        .unwrap_or_else(|| Err(Cause::NoPlan.into()))
}

impl Scope {
    fn own(&self, handle: Handle) -> Result<ValueId, Refusal> {
        if handle.scope == self.id {
            Ok(handle.id)
        } else {
            Err(Cause::ForeignValue.into())
        }
    }

    fn record(&self, op: OpKey, class: OpClass, operands: &[Handle], partial: bool) -> Result<Handle, Refusal> {
        let mut plan = self.plan.borrow_mut();
        let at = Some(RefusedAt {
            step: plan.next_step(),
            op,
        });
        let refuse = |refusal: Refusal| Refusal { at, ..refusal };
        let operands = operands
            .iter()
            .map(|&operand| self.own(operand))
            .collect::<Result<Box<[_]>, _>>()
            .map_err(refuse)?;
        let labels: Vec<&ValueLabel> = operands.iter().map(|&operand| &plan.value(operand).label).collect();
        let label = compose(&class, &labels).map_err(refuse)?;
        if label.layout.partial_kind().is_some() != partial {
            return Err(refuse(
                Cause::WrongOutcome {
                    expected_partial: partial,
                }
                .into(),
            ));
        }
        // A step is on the tape when recording is on and a cotangent can reach an operand.
        let tracked = crate::recording::enabled() && operands.iter().any(|&operand| plan.value(operand).tracked);
        let id = plan.push(Step { op, class, operands }, PlannedValue { label, tracked });
        Ok(Handle { scope: self.id, id })
    }
}

fn shards_fit(label: &ValueLabel) -> bool {
    MeshAxis::ALL.into_iter().all(|axis| match label.layout.spread(axis) {
        Some(Spread::Shard { tensor_axis, pieces }) => fits(&label.dims, *tensor_axis, pieces),
        _ => true,
    })
}
