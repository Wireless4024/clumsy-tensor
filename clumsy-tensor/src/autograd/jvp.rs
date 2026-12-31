//! Direct forward propagation over the existing recorded producer DAG.
use super::{
    ConstantOutputs,
    Op,
    functional::{
        domain,
        seed,
        targets,
        validate_directions,
    },
    in_mode,
    sorted_nodes,
    validate_boundary,
};
use crate::{
    Result,
    Tensor,
    TensorError,
    operation::record::PreparedJvp,
};
use anyhow::{
    Context,
    ensure,
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;
use std::collections::{
    HashMap,
    HashSet,
};

// Owned representatives allow opaque producers to retain this request's replay
// through global preflight. Each prepared invocation is consumed once by the sweep.
struct Plan {
    inputs: Vec<Tensor>,
    outputs: Vec<Option<Tensor>>,
    steps: Vec<(Tensor, Option<Box<dyn PreparedJvp>>)>,
    graph: bool,
}
impl Plan {
    async fn prepare(outputs: Vec<Option<Tensor>>, inputs: &[Tensor], cut: bool, graph: bool) -> Result<Self> {
        // Selected inputs are independent variables: the walk stops at them, so a
        // nonleaf input's producer is neither checked nor replayed.
        let boundary: HashSet<_> = inputs.iter().filter_map(Tensor::id).collect();
        let nodes = sorted_nodes(outputs.iter().filter_map(Option::as_ref), &boundary);
        if cut {
            validate_boundary(&nodes, &boundary)?;
        }
        // Check every other tracked branch before any tangent callback, including
        // inactive paths. Replayed regions recursively make their interiors visible.
        for tensor in &nodes {
            domain(tensor)?;
            let node = tensor.backprop().expect("sorted tracked node");
            if boundary.contains(&node.id) {
                continue;
            }
            if let Op::Produced(producer, _) = &node.op {
                for input in producer.inputs() {
                    if input.requires_grad() {
                        domain(input)?;
                    }
                }
                ensure!(
                    producer.supports_jvp(graph),
                    TensorError::JvpNotSupported {
                        operation: producer.key(),
                        graph
                    }
                );
            }
        }
        let mut steps = Vec::new();
        for tensor in nodes {
            let node = tensor.backprop().expect("sorted tracked node");
            if !boundary.contains(&node.id)
                && let Op::Produced(producer, _) = &node.op
            {
                steps.push((
                    tensor.clone(),
                    producer.prepare_jvp(graph).await.with_context(|| producer.key())?,
                ));
            }
        }
        Ok(Self {
            inputs: inputs.to_vec(),
            outputs,
            steps,
            graph,
        })
    }
    async fn evaluate(self, directions: &[Option<&Tensor>]) -> Result<Vec<Option<Tensor>>> {
        ensure!(self.inputs.len() == directions.len(), "JVP input arity mismatch");
        in_mode(self.graph, async {
            let mut tangents = HashMap::new();
            for (input, &direction) in self.inputs.iter().zip(directions) {
                if let Some(direction) = direction {
                    seed(input, direction)?;
                    tangents.insert(input.id().ok_or(TensorError::NoGradient)?, direction.clone());
                }
            }
            // Directions are seeds, never additional traversal roots. Cut-port
            // identity edges remain in returned graphs for later derivatives.
            for (tensor, prepared) in self.steps.into_iter().rev() {
                let Op::Produced(producer, _) = &tensor.backprop().expect("tracked producer").op else {
                    unreachable!();
                };
                let incoming = producer
                    .inputs()
                    .iter()
                    .map(|input| input.id().and_then(|id| tangents.get(&id)))
                    .collect::<Vec<_>>();
                for (input, tangent) in producer.inputs().iter().zip(&incoming) {
                    if let Some(tangent) = tangent {
                        seed(input, tangent)?;
                    }
                }
                if incoming.iter().all(Option::is_none) {
                    continue;
                }
                let values = if let Some(prepared) = prepared {
                    prepared.tangents(&incoming).await
                } else {
                    producer.tangents(producer, &tensor, &incoming, self.graph).await
                }
                .with_context(|| producer.key())?;
                ensure!(values.len() == producer.slots().len(), "JVP output arity mismatch");
                for (slot, value) in producer.slots().iter().zip(values) {
                    if let Some(value) = value {
                        ensure!(
                            slot.gradient.is_some(),
                            "JVP supplied a tangent for a nondifferentiable output"
                        );
                        tangents.insert(slot.id, value);
                    }
                }
            }
            self.outputs
                .iter()
                .map(|output| {
                    let Some(output) = output else {
                        return Ok(None);
                    };
                    output
                        .id()
                        .and_then(|id| tangents.get(&id))
                        .map(|value| {
                            seed(output, value)?;
                            Ok(if self.graph { value.clone() } else { value.detach() })
                        })
                        .transpose()
                })
                .collect()
        })
        .await
    }
}
impl PreparedJvp for Plan {
    fn tangents<'a>(self: Box<Self>, tangents: &'a [Option<&Tensor>]) -> LocalBoxFuture<'a, Result<Vec<Option<Tensor>>>>
    where
        Self: 'a,
    {
        (*self).evaluate(tangents).boxed_local()
    }
}
pub(crate) async fn prepare_boundary(
    outputs: Vec<Option<Tensor>>,
    inputs: &[Tensor],
    graph: bool,
) -> Result<Box<dyn PreparedJvp>> {
    Ok(Box::new(Plan::prepare(outputs, inputs, true, graph).await?))
}

fn validate(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    directions: &[&[&Tensor]],
    constants: ConstantOutputs,
) -> Result<()> {
    crate::reject_capture("functional JVP execution inside forward capture")?;
    targets(inputs)?;
    ensure!(!outputs.is_empty(), "functional JVP requires outputs");
    validate_directions(inputs, directions)?;
    for &output in outputs {
        domain(output)?;
        ensure!(
            output.requires_grad() || constants == ConstantOutputs::Allow,
            TensorError::NoGradient
        );
    }
    Ok(())
}
async fn evaluate(outputs: &[&Tensor], inputs: &[&Tensor], directions: &[&Tensor], graph: bool) -> Result<Vec<Tensor>> {
    let plan = Plan::prepare(
        outputs.iter().map(|&v| Some(v.clone())).collect(),
        &inputs.iter().map(|&v| v.clone()).collect::<Vec<_>>(),
        false,
        graph,
    )
    .await?;
    in_mode(graph, async {
        let values = plan
            .evaluate(&directions.iter().copied().map(Some).collect::<Vec<_>>())
            .await?;
        let mut results = Vec::with_capacity(outputs.len());
        for (output, value) in outputs.iter().zip(values) {
            let value = if let Some(value) = value {
                value
            } else {
                crate::data::scalar_like(output, 0u8)
                    .await?
                    .broadcast_as(&output.layout().dims().collect::<crate::ShapeVec>())?
            };
            results.push(if graph { value } else { value.detach() });
        }
        Ok(results)
    })
    .await
}

/// Direct Jacobian-vector products in output order over an already recorded DAG.
/// Inputs are unique tracked values not computed from one another, each treated as
/// an independent variable, with one same-shape/dtype/owner direction each. Dense F32/F64 or registered decimal values
/// require matching primal/cotangent domains. Unselected leaves have structural-zero tangents; constant outputs require
/// Allow. Unsupported reachable rules reject even on zero paths. Results are detached
/// logical values and may share a supplied direction's storage or view layout.
pub async fn jvp(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    directions: &[&Tensor],
    constants: ConstantOutputs,
) -> Result<Vec<Tensor>> {
    validate(outputs, inputs, &[directions], constants)?;
    evaluate(outputs, inputs, directions, false).await
}
/// Direct JVP retaining primal and direction history for later differentiation.
/// Directions are held fixed during this sweep, even when input-dependent. A later
/// derivative of the returned composition includes their chain-rule terms.
/// Explicitly enables recording inside no_grad; it cannot recover missing history.
pub async fn jvp_graph(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    directions: &[&Tensor],
    constants: ConstantOutputs,
) -> Result<Vec<Tensor>> {
    validate(outputs, inputs, &[directions], constants)?;
    evaluate(outputs, inputs, directions, true).await
}

pub(super) async fn evaluate_many(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    directions: &[&[&Tensor]],
    constants: ConstantOutputs,
    graph: bool,
) -> Result<Vec<Vec<Tensor>>> {
    validate(outputs, inputs, directions, constants)?;
    // Prepared producer/checkpoint state is consumed by evaluate. Keep every
    // plan request-local, after all external direction metadata has passed.
    let mut results = Vec::with_capacity(directions.len());
    for direction in directions {
        results.push(evaluate(outputs, inputs, direction, graph).await?);
    }
    Ok(results)
}
/// Multiple direct JVPs, in direction-major then output order.
/// Each tuple follows jvp's ordinary per-input shape/dtype/owner contract. Every
/// tuple is validated before replay or tangent callbacks; empty collections reject.
/// Sweeps are sequential with fresh plans, including fresh checkpoint preparation.
/// This groups requests; it does not fuse kernels or add a tangent tensor axis.
pub async fn jvp_many(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    directions: &[&[&Tensor]],
    constants: ConstantOutputs,
) -> Result<Vec<Vec<Tensor>>> {
    evaluate_many(outputs, inputs, directions, constants, false).await
}
/// Multiple JVPs retaining each actual direction's history for later derivatives.
/// Uses jvp_graph's fixed-current, differentiable-later seed semantics. Results
/// retain their separate derivative graphs, including any replay-created values.
pub async fn jvp_many_graph(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    directions: &[&[&Tensor]],
    constants: ConstantOutputs,
) -> Result<Vec<Vec<Tensor>>> {
    evaluate_many(outputs, inputs, directions, constants, true).await
}
