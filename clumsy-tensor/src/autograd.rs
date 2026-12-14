//! Producer-based reverse-mode traversal, independent of numerical derivative rules.
//!
//! See the [autograd guide and runnable examples](https://github.com/Wireless4024/clumsy-tensor/blob/main/docs/src/tensors/autograd.md#higher-order-derivatives-and-examples)
//! and the [Taylor guide](https://github.com/Wireless4024/clumsy-tensor/blob/main/docs/src/tensors/taylor.md)
//! for the shared F32/F64/DECIMAL128/DECIMAL512 transforms and their operation limits.
//!
//! Cotangent services are independent of primal storage. Existing family adapters
//! retain their declared numerical signatures. TensorMut values are live shared values: do not update saved
//! operands between forward and backward. There is intentionally no snapshot,
//! version counter, or copy-on-write. Output nodes retain parents, never themselves.
//! <https://github.com/huggingface/candle/issues/1241>
use crate::operation::{
    Contribution,
    record::{
        PreparedVjp,
        Recorded,
    },
    sink::{
        DestinationWriter,
        Targets,
    },
};
use crate::{
    LocalFuture,
    Result,
    Tensor,
    TensorError,
};
use std::{
    collections::{
        HashMap,
        HashSet,
    },
    rc::Rc,
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};
pub(crate) mod builtin;
pub(crate) use builtin::binary;
pub(crate) mod leaf;
mod store;
mod unary;
pub use store::GradStore;
mod functional;
pub use functional::{
    ConstantOutputs,
    grad,
    grad_graph,
    hvp,
    hvp_forward_many,
    hvp_forward_many_graph,
    hvp_graph,
    hvp_many,
    hvp_many_graph,
    vjp,
    vjp_graph,
    vjp_many,
    vjp_many_graph,
};
pub(crate) use functional::{
    domain as derivative_domain,
    seed as derivative_seed,
};
mod jvp;
pub(crate) use jvp::prepare_boundary as prepare_jvp_boundary;
pub use jvp::{
    jvp,
    jvp_graph,
    jvp_many,
    jvp_many_graph,
};
mod jacobian;
pub use jacobian::{
    jacfwd,
    jacfwd_graph,
    jacrev,
    jacrev_graph,
};
mod jet;
pub use jet::{
    jet,
    jet_graph,
};
mod taylor;
pub(crate) use taylor::prepare_boundary as prepare_taylor_boundary;
pub use taylor::{
    TaylorRows,
    direction_coefficients,
    taylor,
    taylor_graph,
    taylor_graph_with,
    taylor_with,
};
mod series;
use crate::spec::GradientServices;
pub(crate) use series::degree_scale;
pub use series::{
    TanhSeries,
    TaylorSeries,
};
use store::Gradient;
#[cfg(test)]
mod tests;
pub(crate) use unary::prepare as unary_rule;
pub(crate) use unary::record_adjacent as record_adjacent_coefficient;

pub use crate::no_grad;
pub(crate) use crate::recording::{
    enabled as recording,
    in_mode,
};
pub(crate) fn with_recording<F: core::future::Future>(work: F) -> impl core::future::Future<Output = F::Output> {
    in_mode(true, work)
}

/// Identity of a tracked value. Inference-only tensors allocate no ID or node.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TensorId(u64);

#[derive(Debug)]
pub(crate) enum Op {
    Leaf,
    Produced(Rc<dyn Recorded>, usize),
}
impl Op {
    fn inputs<'a>(&'a self, mut visit: impl FnMut(&'a Tensor)) {
        match self {
            Self::Leaf => {}
            Self::Produced(producer, _) => {
                for input in producer.inputs() {
                    visit(input);
                }
            }
        }
    }
    fn dependencies<'a>(&'a self, mut visit: impl FnMut(&'a Tensor)) {
        self.inputs(&mut visit);
        if let Self::Produced(producer, _) = self {
            producer.saved_values(&mut visit);
        }
    }
}
#[derive(Debug)]
pub(crate) struct Backprop {
    pub id: TensorId,
    op: Op,
    pub gradient: &'static GradientServices,
}
impl TensorId {
    pub(crate) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(
            NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .expect("autograd identity space exhausted"),
        )
    }
}
impl Backprop {
    pub(crate) fn new(op: Op, gradient: &'static GradientServices) -> Self {
        Self {
            id: TensorId::new(),
            op,
            gradient,
        }
    }
    pub(crate) fn produced(producer: Rc<dyn Recorded>, slot: usize, gradient: &'static GradientServices) -> Self {
        Self {
            id: producer.slots()[slot].id,
            op: Op::Produced(producer, slot),
            gradient,
        }
    }
    fn producer_id(&self) -> TensorId {
        match &self.op {
            Op::Produced(p, _) => p.slots()[0].id,
            _ => self.id,
        }
    }
}

fn sorted_nodes<'a>(roots: impl Iterator<Item = &'a Tensor>, boundary: &HashSet<TensorId>) -> Vec<&'a Tensor> {
    let mut seen = HashSet::new();
    let mut stack: Vec<_> = roots.collect();
    let mut nodes = Vec::new();
    while let Some(tensor) = stack.pop() {
        let Some(node) = tensor.backprop() else {
            continue;
        };
        let cut = boundary.contains(&node.id);
        // A cut slot is terminal while its producer's other slots still expand, so
        // the two kinds of node never share a key.
        if !seen.insert((cut, if cut { node.id } else { node.producer_id() })) {
            continue;
        }
        nodes.push(tensor);
        if !cut {
            node.op.inputs(|input| stack.push(input));
        }
    }
    // Producer identities are allocated after every input. Descending creation
    // order is therefore topological and matches PyTorch's newest-ready priority.
    // DFS branch order would change BF16 rounding at shared-input joins (Q/K/V).
    nodes.sort_unstable_by_key(|tensor| std::cmp::Reverse(tensor.backprop().unwrap().producer_id().0));
    nodes
}

fn terminal(node: &Backprop, boundary: &HashSet<TensorId>) -> bool {
    matches!(node.op, Op::Leaf) || boundary.contains(&node.id)
}
fn validate_boundary(nodes: &[&Tensor], boundary: &HashSet<TensorId>) -> Result<()> {
    for value in nodes {
        let node = value.backprop().expect("sorted tracked value");
        if matches!(node.op, Op::Leaf) && !boundary.contains(&node.id) {
            anyhow::bail!(
                "checkpoint replay reached a hidden tracked value; pass every dependency as a boundary input"
            );
        }
    }
    Ok(())
}
pub(crate) struct PreparedBackwards(HashMap<TensorId, Box<dyn PreparedVjp>>);
async fn prepare_graph(nodes: &[&Tensor], boundary: &HashSet<TensorId>) -> Result<PreparedBackwards> {
    let mut prepared = HashMap::new();
    for tensor in nodes {
        let node = tensor.backprop().expect("sorted tracked node");
        if terminal(node, boundary) {
            continue;
        }
        if let Op::Produced(producer, _) = &node.op
            && !producer.supports_graph()
        {
            return Err(TensorError::HigherOrderNotSupported {
                operation: producer.key(),
            }
            .into());
        }
    }
    for tensor in nodes {
        let node = tensor.backprop().expect("sorted tracked node");
        if !terminal(node, boundary)
            && let Op::Produced(producer, _) = &node.op
            && let Some(state) = producer.prepare_graph().await?
        {
            prepared.insert(node.producer_id(), state);
        }
    }
    Ok(PreparedBackwards(prepared))
}
pub(crate) async fn prepare_backward_boundary<'a>(
    outputs: impl Iterator<Item = &'a Tensor>,
    inputs: &[Tensor],
) -> Result<PreparedBackwards> {
    let boundary = inputs.iter().filter_map(Tensor::id).collect();
    let nodes = sorted_nodes(outputs, &boundary);
    validate_boundary(&nodes, &boundary)?;
    for tensor in &nodes {
        derivative_domain(tensor)?;
        let node = tensor.backprop().expect("sorted tracked node");
        if !boundary.contains(&node.id)
            && let Op::Produced(producer, _) = &node.op
        {
            for input in producer.inputs() {
                if input.requires_grad() {
                    derivative_domain(input)?;
                }
            }
        }
    }
    prepare_graph(&nodes, &boundary).await
}

// Detached leaves write directly to persistent storage, not a per-pass staging
// tensor. Other nodes (and graph-building gradients) retain the existing store.
fn destination<'a>(
    input: &Tensor,
    pending: &'a mut GradStore,
    leaves: &'a mut GradStore,
    detach: bool,
    boundary: &HashSet<TensorId>,
) -> &'a mut GradStore {
    if detach && input.backprop().is_some_and(|node| terminal(node, boundary)) {
        leaves
    } else {
        pending
    }
}

pub(crate) fn validate_gradient(value: &Tensor, gradient: &Tensor) -> Result<()> {
    let node = value.backprop().ok_or(TensorError::NoGradient)?;
    gradient.storage().require_dense("cotangent")?;
    if node.gradient.dtype != gradient.dtype() {
        return Err(TensorError::DType {
            expected: node.gradient.dtype,
            actual: gradient.dtype(),
        }
        .into());
    }
    if !value.layout().dims().eq(gradient.layout().dims()) {
        return Err(TensorError::ShapeMismatch.into());
    }
    if !value.device().same_device(&gradient.device()) {
        return Err(TensorError::BackendMismatch.into());
    }
    Ok(())
}

// None is an internal structural-zero seed, not the public implicit-ones spelling.
async fn run(root: &Tensor, seed: Option<&Tensor>, leaves: &mut GradStore, detach: bool) -> Result<()> {
    run_roots(&[(root, seed)], leaves, detach).await
}

// One request for all seeded outputs: a shared producer must not run once per
// output. The ordinary single-root entry keeps its stack-sized seed collection.
async fn run_roots(roots: &[(&Tensor, Option<&Tensor>)], leaves: &mut GradStore, detach: bool) -> Result<()> {
    run_roots_at(roots, leaves, detach, &HashSet::new(), None).await
}
async fn run_roots_at(
    roots: &[(&Tensor, Option<&Tensor>)],
    leaves: &mut GradStore,
    detach: bool,
    boundary: &HashSet<TensorId>,
    prepared: Option<PreparedBackwards>,
) -> Result<()> {
    let pool = if detach { leaves.pool.clone() } else { None };
    crate::pool::in_scope(pool, run_roots_scoped(roots, leaves, detach, boundary, prepared)).await
}

async fn run_roots_scoped(
    roots: &[(&Tensor, Option<&Tensor>)],
    leaves: &mut GradStore,
    detach: bool,
    boundary: &HashSet<TensorId>,
    prepared: Option<PreparedBackwards>,
) -> Result<()> {
    // Public entry points reject capture before constructing a seed.
    for &(root, seed) in roots {
        if !root.requires_grad() {
            return Err(TensorError::NoGradient.into());
        }
        if let Some(seed) = seed {
            validate_gradient(root, seed)?;
        }
    }
    let nodes = sorted_nodes(roots.iter().map(|(root, _)| *root), boundary);
    // Each operation declares its derivative mode. Preflight before accumulation
    // rather than silently detaching an unsupported branch of a derivative graph.
    let mut prepared = if detach {
        None
    } else {
        Some(match prepared {
            Some(state) => state,
            None => prepare_graph(&nodes, boundary).await?,
        })
    };
    // A retained gradient may have been explicitly reused as a forward operand.
    // Do not silently overwrite a saved value before a later rule reads it.
    // These are transient storage identities, not version/uniqueness tracking.
    let reused: HashSet<_> = if detach {
        nodes
            .iter()
            .filter(|tensor| terminal(tensor.backprop().expect("sorted tracked node"), boundary))
            .filter_map(|tensor| leaves.slots.get(&tensor.id().expect("tracked leaf")))
            .filter_map(|slot| match &slot.value {
                Gradient::Detached(value) if value.storage_may_be_aliased() => {
                    Some(core::ptr::from_ref(value.storage()))
                }
                _ => None,
            })
            .collect()
    } else {
        HashSet::new()
    };
    if !reused.is_empty() {
        for tensor in &nodes {
            let mut aliases = reused.contains(&core::ptr::from_ref(tensor.storage()));
            tensor
                .backprop()
                .expect("sorted tracked node")
                .op
                .dependencies(|input| aliases |= reused.contains(&core::ptr::from_ref(input.storage())));
            if aliases {
                return Err(TensorError::AliasedMutation.into());
            }
        }
    }
    // Fail on currently held destination borrows before any contribution in this
    // request changes the previous window. Owner-thread execution has no race here.
    for tensor in &nodes {
        if let Some(slot) = leaves.slots.get(&tensor.id().expect("tracked value")) {
            match &slot.value {
                Gradient::Detached(value) => drop(value.storage().write()?),
                Gradient::Recorded(value) => drop(value.storage().read()?),
                Gradient::Zero => {}
            }
        }
    }
    // The root cotangent is read-only: do not allocate a pending copy merely to
    // read it once. A caller may explicitly use an old leaf gradient as the seed;
    // snapshot only that alias before direct writes can change its values.
    let snapshot = async |seed: Option<&Tensor>| -> Result<Option<Tensor>> {
        match seed {
            Some(seed) => Ok(Some(if reused.contains(&core::ptr::from_ref(seed.storage())) {
                seed.copy().await?
            } else {
                seed.clone()
            })),
            None => Ok(None),
        }
    };
    let single;
    let multiple;
    let seeds = if let [(_, seed)] = roots {
        single = [snapshot(*seed).await?];
        single.as_slice()
    } else {
        let mut values = Vec::with_capacity(roots.len());
        for (_, seed) in roots {
            values.push(snapshot(*seed).await?);
        }
        multiple = values;
        multiple.as_slice()
    };
    let mut pending = GradStore::new();
    if detach {
        pending.pool = leaves.pool.clone();
    }
    for ((root, _), seed) in roots.iter().zip(seeds) {
        let root_leaf = detach && terminal(root.backprop().expect("tracked root"), boundary);
        let target = if root_leaf { &mut *leaves } else { &mut pending };
        if let Some(seed) = seed {
            target.accumulate(root, seed.clone(), root_leaf).await?;
        } else {
            target.zero(root, root_leaf).await?;
        }
    }
    for tensor in nodes {
        let node = tensor.backprop().expect("sorted tracked node");
        let leaf = terminal(node, boundary);
        if detach && leaf {
            continue;
        }
        if !leaf && let Op::Produced(producer, slot) = &node.op {
            debug_assert_eq!(producer.slots()[*slot].id, node.id);
            let state = prepared.as_mut().and_then(|p| p.0.remove(&node.producer_id()));
            let invoke = async |gradients: &[Option<Tensor>], pending: &mut GradStore| {
                let mut targets = ProducerTargets {
                    inputs: producer.inputs(),
                    pending,
                    leaves,
                    detach,
                    boundary,
                };
                if let Some(state) = state {
                    state.backward(gradients, &mut targets).await
                } else {
                    producer
                        .backward(producer, tensor, gradients, &mut targets, !detach)
                        .await
                }
            };
            if let [slot] = producer.slots() {
                let gradients = [pending.take_id(slot.id).and_then(Gradient::into_tensor)];
                invoke(&gradients, &mut pending).await?;
            } else {
                // A cut slot keeps its cotangent for its own terminal step; the producer
                // sees a structural zero there.
                let gradients = producer
                    .slots()
                    .iter()
                    .map(|slot| {
                        if boundary.contains(&slot.id) {
                            None
                        } else {
                            pending.take_id(slot.id).and_then(Gradient::into_tensor)
                        }
                    })
                    .collect::<Vec<_>>();
                invoke(&gradients, &mut pending).await?;
            }
            continue;
        }
        debug_assert!(leaf);
        match pending
            .take(tensor)
            .expect("reachable leaf receives a contribution")
            .into_tensor()
        {
            Some(grad) => leaves.accumulate(tensor, grad, detach).await?,
            None => leaves.zero(tensor, true).await?,
        }
    }
    Ok(())
}

/// Use the same walker with distinct per-port cut points. Graph ports retain
/// identity edges to originals, followed only by later derivative requests.
pub(crate) async fn backward_roots(
    roots: &[(&Tensor, Option<&Tensor>)],
    boundary: &[Tensor],
    graph: bool,
    prepared: Option<PreparedBackwards>,
) -> Result<GradStore> {
    let allowed: HashSet<_> = boundary.iter().filter_map(Tensor::id).collect();
    validate_boundary(&sorted_nodes(roots.iter().map(|(root, _)| *root), &allowed), &allowed)?;
    let mut gradients = GradStore::new();
    in_mode(
        graph,
        gradients.window(async |store| run_roots_at(roots, store, !graph, &allowed, prepared).await),
    )
    .await?;
    Ok(gradients)
}

struct ProducerTargets<'a> {
    inputs: &'a [Tensor],
    pending: &'a mut GradStore,
    leaves: &'a mut GradStore,
    detach: bool,
    boundary: &'a HashSet<TensorId>,
}
impl Targets for ProducerTargets<'_> {
    fn needed(&self, input: usize) -> bool {
        self.inputs[input].requires_grad()
    }
    fn contribute(&mut self, input: usize, value: Contribution) -> LocalFuture<'_, Result<()>> {
        Box::pin(async move {
            let tensor = &self.inputs[input];
            match value {
                Contribution::Unrequested => Ok(()),
                Contribution::Zero => {
                    let leaf = self.detach && terminal(tensor.backprop().expect("requested input"), self.boundary);
                    destination(tensor, self.pending, self.leaves, self.detach, self.boundary)
                        .zero(tensor, leaf)
                        .await
                }
                Contribution::Value(value) => {
                    // A returned contribution must not read any destination this
                    // producer may overwrite, including a repeated parameter slot.
                    for other in self.inputs {
                        if self.detach
                            && let Some(id) = other.id()
                        {
                            for store in [&*self.pending, &*self.leaves] {
                                if store.slots.get(&id).is_some_and(|slot|matches!(&slot.value,Gradient::Detached(target) if target.shares_storage(&value))) {
                            return Err(TensorError::AliasedMutation.into());
                        }
                            }
                        }
                    }
                    destination(tensor, self.pending, self.leaves, self.detach, self.boundary)
                        .accumulate(tensor, value, self.detach)
                        .await
                }
            }
        })
    }
    fn write<'a>(&'a mut self, input: usize, writer: &'a mut dyn DestinationWriter) -> LocalFuture<'a, Result<()>> {
        Box::pin(async move {
            if !self.detach {
                return Err(TensorError::HigherOrderNotSupported {
                    operation: "direct gradient destination",
                }
                .into());
            }
            let tensor = &self.inputs[input];
            destination(tensor, self.pending, self.leaves, true, self.boundary)
                .write(tensor, async |target, mode| {
                    // Mutable payload access is not permission to replace the store's
                    // destination handle, even with an otherwise matching specification.
                    let destination = ProducerDestination {
                        original: target.clone(),
                        target,
                    };
                    writer.write(destination.target, mode).await?;
                    anyhow::ensure!(
                        destination.original.same_handle(destination.target),
                        "direct VJP replaced its supplied gradient destination"
                    );
                    Ok(())
                })
                .await
        })
    }
}

// Preserve the engine-owned handle even on errors/unwinds so reset can reuse its
// declared domain. This restores ownership, not numerical values or a window.
struct ProducerDestination<'a> {
    original: crate::TensorMut,
    target: &'a mut crate::TensorMut,
}
impl Drop for ProducerDestination<'_> {
    fn drop(&mut self) {
        if !self.original.same_handle(self.target) {
            *self.target = self.original.clone();
        }
    }
}

impl Tensor {
    pub fn id(&self) -> Option<TensorId> {
        self.backprop().map(|node| node.id)
    }

    /// The fixed logical cotangent contract for this tracked value. Metadata is
    /// independent of primal representation; requesting it does not read payloads.
    pub fn gradient_spec(&self) -> Option<crate::GradientSpec> {
        let gradient = self.backprop()?.gradient;
        // The logical domain and owner are validated at leaf/operation creation.
        Some(
            crate::GradientSpec::with_services(
                &self.layout().dims().collect::<Vec<_>>(),
                self.device().to_owned(),
                gradient,
            )
            .expect("validated recorded cotangent extent"),
        )
    }
    /// First-order reverse mode, seeding every output component with one in its
    /// declared cotangent dtype. Numerical gradients use reusable mutable buffers.
    pub async fn backward(&self) -> Result<GradStore> {
        self.backward_mode(None, false).await
    }
    /// First-order VJP with an exact cotangent shape/dtype/owner-matched seed.
    pub async fn backward_with(&self, seed: &Tensor) -> Result<GradStore> {
        self.backward_mode(Some(seed), false).await
    }
    /// Record the derivative graph for supported rules, regardless of ambient
    /// no_grad. This cannot restore a forward graph that was never recorded.
    pub async fn backward_graph(&self) -> Result<GradStore> {
        self.backward_mode(None, true).await
    }
    pub async fn backward_graph_with(&self, seed: &Tensor) -> Result<GradStore> {
        self.backward_mode(Some(seed), true).await
    }
    async fn backward_mode(&self, seed: Option<&Tensor>, graph: bool) -> Result<GradStore> {
        crate::reject_capture("backward execution inside forward capture")?;
        let mut grads = GradStore::new();
        in_mode(graph, async {
            let owned;
            let seed = if let Some(seed) = seed {
                seed
            } else {
                owned = self
                    .backprop()
                    .ok_or(TensorError::NoGradient)?
                    .gradient
                    .ones_on(self.layout(), &self.device().to_owned())
                    .await?;
                &owned
            };
            grads
                .window(async |grads| run(self, Some(seed), grads, !graph).await)
                .await
        })
        .await?;
        Ok(grads)
    }
    /// Accumulate first-order gradients until reset. None supplies cotangent ones.
    /// Preflight errors preserve the prior window; failure after destination access
    /// invalidates all of it. Reset and redo every loss before consuming gradients.
    pub async fn backward_into(&self, seed: Option<&Tensor>, grads: &mut GradStore) -> Result<()> {
        crate::reject_capture("backward execution inside forward capture")?;
        grads.check_valid()?;
        in_mode(false, async {
            let owned;
            let seed = if let Some(seed) = seed {
                seed
            } else {
                owned = self
                    .backprop()
                    .ok_or(TensorError::NoGradient)?
                    .gradient
                    .ones_on(self.layout(), &self.device().to_owned())
                    .await?;
                &owned
            };
            grads
                .window(async |grads| run(self, Some(seed), grads, true).await)
                .await
        })
        .await
    }
}
