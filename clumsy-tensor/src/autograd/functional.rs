//! Functional selected-input derivatives over the ordinary multi-root reverse walk.
use super::{
    GradStore,
    Op,
    TensorId,
    in_mode,
    run_roots_at,
    validate_gradient,
};
use crate::{
    DType,
    Result,
    Tensor,
    TensorError,
};
use anyhow::{
    Context,
    ensure,
};
use std::collections::HashSet;

/// Untracked outputs have no history. Allow them explicitly when a previously
/// computed derivative became constant; this never recovers an unrecorded graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConstantOutputs {
    Reject,
    Allow,
}

pub(crate) fn domain(value: &Tensor) -> Result<()> {
    value.storage().require_dense("functional derivative")?;
    ensure!(
        matches!(
            value.dtype(),
            DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512
        ),
        "functional derivatives require dense F32/F64/registered decimal values"
    );
    if let Some(spec) = value.gradient_spec() {
        ensure!(
            spec.dtype() == value.dtype(),
            "functional derivatives require matching primal and cotangent dtypes"
        );
    }
    Ok(())
}
/// Selected inputs are independent variables: unique tracked values, leaf or not,
/// none of which is computed from another. Transforms seed or collect at the
/// selected value itself and never traverse its producer.
pub(super) fn targets(inputs: &[&Tensor]) -> Result<()> {
    ensure!(!inputs.is_empty(), "functional derivatives require selected inputs");
    let mut seen = HashSet::new();
    for input in inputs {
        domain(input)?;
        let node = input.backprop().ok_or(TensorError::NoGradient)?;
        ensure!(seen.insert(node.id), "duplicate functional derivative input");
    }
    independent(inputs, &seen)
}
// A value computed from another selected input has two derivatives, holding that
// input fixed or not; reject the selection instead of choosing one silently.
fn independent(inputs: &[&Tensor], selected: &HashSet<TensorId>) -> Result<()> {
    for (i, input) in inputs.iter().enumerate() {
        let Op::Produced(producer, _) = &input.backprop().expect("validated selected input").op else {
            continue;
        };
        let mut seen = HashSet::new();
        let mut stack = producer.inputs().iter().collect::<Vec<_>>();
        while let Some(tensor) = stack.pop() {
            let Some(node) = tensor.backprop() else {
                continue;
            };
            if !seen.insert(node.id) {
                continue;
            }
            ensure!(
                !selected.contains(&node.id),
                "selected input {i} is computed from another selected input; select values that do not depend on one another"
            );
            node.op.inputs(|input| stack.push(input));
        }
    }
    Ok(())
}
pub(crate) fn seed(output: &Tensor, gradient: &Tensor) -> Result<()> {
    domain(output)?;
    domain(gradient)?;
    if output.requires_grad() {
        return validate_gradient(output, gradient);
    }
    if output.dtype() != gradient.dtype() {
        return Err(TensorError::DType {
            expected: output.dtype(),
            actual: gradient.dtype(),
        }
        .into());
    }
    if !output.layout().dims().eq(gradient.layout().dims()) {
        return Err(TensorError::ShapeMismatch.into());
    }
    if !output.device().same_device(&gradient.device()) {
        return Err(TensorError::BackendMismatch.into());
    }
    Ok(())
}
pub(super) fn validate_directions(inputs: &[&Tensor], directions: &[&[&Tensor]]) -> Result<()> {
    ensure!(
        !directions.is_empty(),
        "functional derivatives require at least one direction tuple"
    );
    for (i, direction) in directions.iter().enumerate() {
        ensure!(
            inputs.len() == direction.len(),
            "direction tuple {i} requires one direction per selected input"
        );
        for (j, (&input, &value)) in inputs.iter().zip(*direction).enumerate() {
            seed(input, value).with_context(|| format!("direction tuple {i}, input {j}"))?;
        }
    }
    Ok(())
}
fn scalar_loss(loss: &Tensor) -> Result<()> {
    domain(loss)?;
    ensure!(
        loss.layout().dims().next().is_none(),
        "functional gradient requires a scalar loss"
    );
    ensure!(loss.requires_grad(), TensorError::NoGradient);
    Ok(())
}
fn vjp_seed(output: &Tensor, gradient: &Tensor, constants: ConstantOutputs) -> Result<()> {
    seed(output, gradient)?;
    ensure!(
        output.requires_grad() || constants == ConstantOutputs::Allow,
        TensorError::NoGradient
    );
    Ok(())
}
async fn evaluate_vjp(outputs: &[(&Tensor, &Tensor)], inputs: &[&Tensor], graph: bool) -> Result<Vec<Tensor>> {
    let roots = outputs
        .iter()
        .filter(|(output, _)| output.requires_grad())
        .map(|&(output, gradient)| (output, Some(gradient)))
        .collect::<Vec<_>>();
    in_mode(graph, async {
        // Detached results can share store storage. A fresh store per row keeps
        // subsequent sweeps from overwriting previously returned values.
        let mut store = if graph {
            GradStore::new()
        } else {
            crate::pool::current()
                .filter(|_| {
                    outputs
                        .iter()
                        .all(|(output, _)| crate::pool::current_for(output.device()).is_some())
                })
                .map_or_else(GradStore::new, GradStore::with_pool)
        };
        // Selected inputs cut the walk: their cotangents are collected there and
        // their producers are not traversed. Unselected leaves remain reachable.
        let boundary = inputs.iter().filter_map(|input| input.id()).collect::<HashSet<_>>();
        if !roots.is_empty() {
            store
                .window(async |store| run_roots_at(&roots, store, !graph, &boundary, None).await)
                .await?;
        }
        let mut values = Vec::with_capacity(inputs.len());
        for input in inputs {
            values.push(match store.get(input)? {
                Some(value) => value.clone(),
                None => input
                    .gradient_spec()
                    .expect("validated selected input")
                    .zeros(None)
                    .await?
                    .into_tensor(),
            });
        }
        Ok(values)
    })
    .await
}
async fn vjp_mode(
    outputs: &[(&Tensor, &Tensor)],
    inputs: &[&Tensor],
    constants: ConstantOutputs,
    graph: bool,
) -> Result<Vec<Tensor>> {
    crate::reject_capture("functional backward execution inside forward capture")?;
    targets(inputs)?;
    ensure!(!outputs.is_empty(), "functional VJP requires seeded outputs");
    for &(output, gradient) in outputs {
        vjp_seed(output, gradient, constants)?;
    }
    evaluate_vjp(outputs, inputs, graph).await
}
/// Sum seeded output VJPs and return detached gradients in selected input order.
/// Inputs are unique tracked values not computed from one another; a nonleaf input
/// is differentiated as an independent variable. Disconnected inputs return zero.
/// All functional helpers require matching primal/cotangent dtypes, including
/// tracked seeds and directions; explicitly detach unused seed history if needed.
pub async fn vjp(
    outputs: &[(&Tensor, &Tensor)],
    inputs: &[&Tensor],
    constants: ConstantOutputs,
) -> Result<Vec<Tensor>> {
    vjp_mode(outputs, inputs, constants, false).await
}
/// A functional VJP retaining both primal and supplied-seed dependencies.
/// Seeds are cotangents during this request; their history remains in the result
/// for a later derivative. Unsupported tracked rules are errors, never constants.
pub async fn vjp_graph(
    outputs: &[(&Tensor, &Tensor)],
    inputs: &[&Tensor],
    constants: ConstantOutputs,
) -> Result<Vec<Tensor>> {
    vjp_mode(outputs, inputs, constants, true).await
}
async fn vjp_many_mode(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    cotangents: &[&[&Tensor]],
    constants: ConstantOutputs,
    graph: bool,
) -> Result<Vec<Vec<Tensor>>> {
    crate::reject_capture("functional backward execution inside forward capture")?;
    targets(inputs)?;
    ensure!(!outputs.is_empty(), "functional VJP requires seeded outputs");
    ensure!(
        !cotangents.is_empty(),
        "functional VJP requires at least one cotangent tuple"
    );
    for (i, row) in cotangents.iter().enumerate() {
        ensure!(
            outputs.len() == row.len(),
            "cotangent tuple {i} requires one seed per output"
        );
        for (j, (&output, &gradient)) in outputs.iter().zip(*row).enumerate() {
            vjp_seed(output, gradient, constants).with_context(|| format!("cotangent tuple {i}, output {j}"))?;
        }
    }
    let mut values = Vec::with_capacity(cotangents.len());
    for row in cotangents {
        values.push(
            evaluate_vjp(
                &outputs.iter().copied().zip(row.iter().copied()).collect::<Vec<_>>(),
                inputs,
                graph,
            )
            .await?,
        );
    }
    Ok(values)
}
/// Joint seeded VJPs, in seed-major then selected-input order, with detached values.
/// Each tuple supplies one cotangent per output; repeated output positions sum.
/// All tuples are validated before callbacks or replay; an empty collection rejects.
/// Every row uses a fresh reverse store and consumes its own checkpoint preparation.
pub async fn vjp_many(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    cotangents: &[&[&Tensor]],
    constants: ConstantOutputs,
) -> Result<Vec<Vec<Tensor>>> {
    vjp_many_mode(outputs, inputs, cotangents, constants, false).await
}
/// Multiple VJPs retaining primal and actual cotangent history, even inside no_grad.
/// Seeds are fixed during each current sweep and remain live for later derivatives.
/// A later-row failure returns no prefix; earlier callback side effects are not undone.
pub async fn vjp_many_graph(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    cotangents: &[&[&Tensor]],
    constants: ConstantOutputs,
) -> Result<Vec<Vec<Tensor>>> {
    vjp_many_mode(outputs, inputs, cotangents, constants, true).await
}
async fn grad_mode(loss: &Tensor, inputs: &[&Tensor], graph: bool) -> Result<Vec<Tensor>> {
    crate::reject_capture("functional backward execution inside forward capture")?;
    targets(inputs)?;
    scalar_loss(loss)?;
    let ones = loss.gradient_spec().expect("validated loss").ones().await?;
    vjp_mode(&[(loss, &ones)], inputs, ConstantOutputs::Reject, graph).await
}
/// Selected gradients of a tracked real scalar loss, with detached final values.
pub async fn grad(loss: &Tensor, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
    grad_mode(loss, inputs, false).await
}
/// Selected gradients retaining history for subsequent seeded differentiation.
/// A constant derivative can be differentiated again with vjp_graph and
/// ConstantOutputs::Allow; an unrecorded initial loss is still rejected here.
pub async fn grad_graph(loss: &Tensor, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
    grad_mode(loss, inputs, true).await
}

async fn hvp_mode(loss: &Tensor, inputs: &[&Tensor], directions: &[&Tensor], graph: bool) -> Result<Vec<Tensor>> {
    crate::reject_capture("functional backward execution inside forward capture")?;
    targets(inputs)?;
    scalar_loss(loss)?;
    ensure!(
        inputs.len() == directions.len(),
        "HVP requires one direction per selected input"
    );
    for (input, direction) in inputs.iter().zip(directions) {
        domain(direction)?;
        validate_gradient(input, direction)?;
    }
    let gradients = grad_mode(loss, inputs, true).await?;
    let outputs: Vec<_> = gradients.iter().zip(directions.iter().copied()).collect();
    // Seed the whole gradient tuple once, including off-diagonal parameter blocks.
    // Differentiating a dot product instead would also differentiate directions now.
    vjp_mode(&outputs, inputs, ConstantOutputs::Allow, graph).await
}
/// Hessian-vector product for a smooth scalar loss, returned in selected input order.
/// Uses a recorded first gradient and a joint seeded VJP. This evaluates H^T v,
/// equal to H v when the scalar loss has a symmetric Hessian.
pub async fn hvp(loss: &Tensor, inputs: &[&Tensor], directions: &[&Tensor]) -> Result<Vec<Tensor>> {
    hvp_mode(loss, inputs, directions, false).await
}
/// HVP retaining history for further derivatives, including direction dependencies.
/// Input-dependent directions are held as seeds during this VJP; later derivatives
/// of the returned composition include their chain-rule terms.
pub async fn hvp_graph(loss: &Tensor, inputs: &[&Tensor], directions: &[&Tensor]) -> Result<Vec<Tensor>> {
    hvp_mode(loss, inputs, directions, true).await
}

async fn hvp_many_mode(
    loss: &Tensor,
    inputs: &[&Tensor],
    directions: &[&[&Tensor]],
    graph: bool,
) -> Result<Vec<Vec<Tensor>>> {
    crate::reject_capture("functional Hessian execution inside forward capture")?;
    targets(inputs)?;
    scalar_loss(loss)?;
    validate_directions(inputs, directions)?;
    // One joint first gradient, then a joint reverse sweep for each direction.
    // Seed the tuple directly: a dot product would differentiate directions now.
    let gradients = grad_graph(loss, inputs).await?;
    vjp_many_mode(
        &gradients.iter().collect::<Vec<_>>(),
        inputs,
        directions,
        ConstantOutputs::Allow,
        graph,
    )
    .await
}
/// Reverse-over-reverse Hessian products H^T v, in direction-major then input order.
/// Records one joint gradient, then runs a fresh VJP per validated direction tuple.
/// Results are detached. The scalar loss must be tracked and graph-VJP capable;
/// no JVP support is required. H^T v equals H v for a smooth symmetric Hessian.
pub async fn hvp_many(loss: &Tensor, inputs: &[&Tensor], directions: &[&[&Tensor]]) -> Result<Vec<Vec<Tensor>>> {
    hvp_many_mode(loss, inputs, directions, false).await
}
/// Reverse Hessian products retaining primal and actual direction history.
/// Directions are fixed in the current sweep; later derivatives include their
/// chain-rule terms. Recording is enabled even inside no_grad, like vjp_graph.
pub async fn hvp_many_graph(loss: &Tensor, inputs: &[&Tensor], directions: &[&[&Tensor]]) -> Result<Vec<Vec<Tensor>>> {
    hvp_many_mode(loss, inputs, directions, true).await
}

async fn hvp_forward_many_mode(
    loss: &Tensor,
    inputs: &[&Tensor],
    directions: &[&[&Tensor]],
    graph: bool,
) -> Result<Vec<Vec<Tensor>>> {
    crate::reject_capture("functional Hessian execution inside forward capture")?;
    targets(inputs)?;
    scalar_loss(loss)?;
    validate_directions(inputs, directions)?;
    // One joint first gradient retains cross-parameter blocks. Each subsequent
    // forward sweep holds its actual directions fixed until a later transform.
    let gradients = grad_graph(loss, inputs).await?;
    super::jvp::evaluate_many(
        &gradients.iter().collect::<Vec<_>>(),
        inputs,
        directions,
        ConstantOutputs::Allow,
        graph,
    )
    .await
}
/// Forward-over-reverse Hessian products H v, in direction-major then input order.
/// Records one joint loss gradient, then runs a fresh JVP per direction tuple.
/// All tuples are validated before that first gradient; an empty collection rejects.
/// The loss must be tracked and scalar, and its first gradient must support JVP.
/// Results are detached logical values; the existing hvp computes H^T v instead.
pub async fn hvp_forward_many(
    loss: &Tensor,
    inputs: &[&Tensor],
    directions: &[&[&Tensor]],
) -> Result<Vec<Vec<Tensor>>> {
    hvp_forward_many_mode(loss, inputs, directions, false).await
}
/// Forward-over-reverse products retaining primal and actual direction history.
/// Directions are fixed for each current sweep; later derivatives include their
/// chain-rule terms. Enables recording even inside no_grad, like jvp_graph.
pub async fn hvp_forward_many_graph(
    loss: &Tensor,
    inputs: &[&Tensor],
    directions: &[&[&Tensor]],
) -> Result<Vec<Vec<Tensor>>> {
    hvp_forward_many_mode(loss, inputs, directions, true).await
}
