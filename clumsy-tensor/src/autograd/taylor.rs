//! Explicit coefficient propagation over one existing recorded Tensor DAG.
//! Supported producers compute whole series directly, without repeated JVPs.
use super::{
    ConstantOutputs,
    Op,
    TaylorSeries,
    functional::{
        domain,
        seed,
        targets,
    },
    in_mode,
    series::degree_scale,
    sorted_nodes,
    validate_boundary,
};
use crate::operation::creation;
use crate::{
    Result,
    Tensor,
    TensorError,
    operation::record::PreparedTaylor,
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

fn validate(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    coefficients: &[&[&Tensor]],
    constants: ConstantOutputs,
) -> Result<usize> {
    crate::reject_capture("automatic Taylor execution inside forward capture")?;
    targets(inputs)?;
    ensure!(!outputs.is_empty(), "Taylor propagation requires outputs");
    ensure!(
        inputs.len() == coefficients.len(),
        "Taylor input and coefficient arity mismatch"
    );
    let order = coefficients[0].len();
    order.checked_add(1).context("Taylor degree overflow")?;
    for (&input, row) in inputs.iter().zip(coefficients) {
        ensure!(row.len() == order, "Taylor coefficient lists require one common order");
        for &value in *row {
            seed(input, value)?;
        }
    }
    for &output in outputs {
        domain(output)?;
        ensure!(
            output.requires_grad() || constants == ConstantOutputs::Allow,
            TensorError::NoGradient
        );
    }
    Ok(order)
}
// Replay is request-local and prepared along every active path before coefficient
// callbacks. Optional ports preserve frozen integer masks/indices at boundaries.
struct Plan {
    inputs: Vec<Tensor>,
    outputs: Vec<Option<Tensor>>,
    steps: Vec<(Tensor, Option<Box<dyn PreparedTaylor>>)>,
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
        // Only producers on a path from a selected input are propagated; branches that
        // are constant along the path need neither a rule nor a prepared replay.
        let mut active: HashSet<_> = inputs.iter().filter_map(Tensor::id).collect();
        for tensor in nodes.iter().rev() {
            let node = tensor.backprop().expect("sorted tracked node");
            if boundary.contains(&node.id) {
                continue;
            }
            let Op::Produced(producer, _) = &node.op else {
                continue;
            };
            if !producer
                .inputs()
                .iter()
                .any(|input| input.id().is_some_and(|id| active.contains(&id)))
            {
                continue;
            }
            domain(tensor)?;
            for input in producer.inputs() {
                if input.requires_grad() {
                    domain(input)?;
                }
            }
            ensure!(
                producer.supports_taylor(graph),
                "automatic Taylor propagation unsupported for {} (graph={graph}){}",
                producer.key(),
                producer.taylor_hint().map_or(String::new(), |hint| format!("; {hint}"))
            );
            for slot in producer.slots() {
                active.insert(slot.id);
            }
        }
        let mut steps = Vec::new();
        for tensor in nodes {
            let node = tensor.backprop().expect("sorted tracked node");
            if !boundary.contains(&node.id)
                && let Op::Produced(producer, _) = &node.op
                && producer.slots().iter().any(|slot| active.contains(&slot.id))
            {
                steps.push((
                    tensor.clone(),
                    producer.prepare_taylor(graph).await.with_context(|| producer.key())?,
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
    async fn evaluate(self, coefficients: &[Option<&TaylorSeries>], order: usize) -> Result<Vec<Option<TaylorSeries>>> {
        ensure!(self.inputs.len() == coefficients.len(), "Taylor input arity mismatch");
        in_mode(self.graph, async {
            let mut mapped = HashMap::new();
            for (input, &series) in self.inputs.iter().zip(coefficients) {
                if let Some(series) = series {
                    let mut values = vec![input.clone()];
                    for k in 1..=order {
                        let value = series.coefficient(k).await?;
                        seed(input, &value)?;
                        values.push(value);
                    }
                    mapped.insert(input.id().ok_or(TensorError::NoGradient)?, TaylorSeries::new(values)?);
                }
            }
            // Actual coefficients retain their histories but are never traversal roots.
            for (tensor, prepared) in self.steps.into_iter().rev() {
                let Op::Produced(producer, _) = &tensor.backprop().expect("tracked producer").op else {
                    unreachable!();
                };
                let incoming = producer
                    .inputs()
                    .iter()
                    .map(|input| input.id().and_then(|id| mapped.get(&id)))
                    .collect::<Vec<_>>();
                if incoming.iter().all(Option::is_none) {
                    continue;
                }
                let produced = if let Some(prepared) = prepared {
                    prepared.coefficients(&incoming, order).await
                } else {
                    let incoming = producer
                        .inputs()
                        .iter()
                        .zip(incoming)
                        .map(|(input, value)| {
                            value
                                .cloned()
                                .map(Ok)
                                .unwrap_or_else(|| TaylorSeries::constant(input.clone()))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    producer.taylor(producer, &tensor, &incoming, order).await
                }
                .with_context(|| producer.key())?;
                ensure!(produced.len() == producer.slots().len(), "Taylor output arity mismatch");
                for (slot, value) in producer.slots().iter().zip(produced) {
                    if let Some(value) = value {
                        ensure!(
                            slot.gradient.is_some(),
                            "Taylor coefficient on nondifferentiable output"
                        );
                        ensure!(value.order() == order, "Taylor rule returned incomplete coefficients");
                        if slot.id == tensor.id().expect("tracked representative") {
                            for coefficient in &value.coefficients()[1..] {
                                seed(&tensor, coefficient)?;
                            }
                        }
                        mapped.insert(slot.id, value);
                    }
                }
            }
            let mut results = Vec::with_capacity(self.outputs.len());
            for output in &self.outputs {
                let Some(output) = output else {
                    results.push(None);
                    continue;
                };
                let Some(result) = output.id().and_then(|id| mapped.get(&id)) else {
                    results.push(None);
                    continue;
                };
                let mut values = vec![if self.graph { output.clone() } else { output.detach() }];
                for k in 1..=order {
                    let value = result.coefficient(k).await?;
                    // Validate every replay output, including nonrepresentative slots.
                    seed(output, &value)?;
                    values.push(if self.graph { value } else { value.detach() });
                }
                results.push(Some(TaylorSeries::new(values)?));
            }
            Ok(results)
        })
        .await
    }
}
impl PreparedTaylor for Plan {
    fn coefficients<'a>(
        self: Box<Self>,
        coefficients: &'a [Option<&TaylorSeries>],
        order: usize,
    ) -> LocalBoxFuture<'a, Result<Vec<Option<TaylorSeries>>>>
    where
        Self: 'a,
    {
        (*self).evaluate(coefficients, order).boxed_local()
    }
}
pub(crate) async fn prepare_boundary(
    outputs: Vec<Option<Tensor>>,
    inputs: &[Tensor],
    graph: bool,
) -> Result<Box<dyn PreparedTaylor>> {
    Ok(Box::new(Plan::prepare(outputs, inputs, true, graph).await?))
}
async fn evaluate(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    coefficients: &[&[&Tensor]],
    order: usize,
    graph: bool,
) -> Result<Vec<Vec<Tensor>>> {
    // Degree zero neither replays an opaque producer nor requires a Taylor rule.
    if order == 0 {
        return Ok(vec![
            outputs
                .iter()
                .map(|&value| if graph { value.clone() } else { value.detach() })
                .collect(),
        ]);
    }
    let plan = Plan::prepare(
        outputs.iter().map(|&v| Some(v.clone())).collect(),
        &inputs.iter().map(|&v| v.clone()).collect::<Vec<_>>(),
        false,
        graph,
    )
    .await?;
    let incoming = inputs
        .iter()
        .zip(coefficients)
        .map(|(&input, row)| {
            let mut values = vec![input.clone()];
            values.extend(row.iter().map(|&value| value.clone()));
            TaylorSeries::new(values)
        })
        .collect::<Result<Vec<_>>>()?;
    let results = plan
        .evaluate(&incoming.iter().map(Some).collect::<Vec<_>>(), order)
        .await?;
    let mut rows = (0..=order)
        .map(|_| Vec::with_capacity(outputs.len()))
        .collect::<Vec<_>>();
    for (output, result) in outputs.iter().zip(results) {
        if let Some(result) = result {
            for (row, value) in rows.iter_mut().zip(result.into_coefficients()) {
                row.push(value);
            }
        } else {
            // Keep absent replay series structural until the public return boundary.
            rows[0].push(if graph { (*output).clone() } else { output.detach() });
            for row in &mut rows[1..] {
                row.push(
                    crate::data::scalar_like(output, 0.)
                        .await?
                        .broadcast_as(&output.layout().dims().collect::<crate::ShapeVec>())?,
                );
            }
        }
    }
    Ok(rows)
}

/// Fast automatic directional Taylor coefficients through a recorded Tensor DAG.
/// Inputs are distinct tracked values not computed from one another, each expanded
/// as an independent variable; their coefficient rows describe
/// `x_i(t)=x_i+sum_{k=1}^P a_i[k]*t^k`, using ordinary coefficients.
/// Unlike `jet`, this API accepts already-recorded outputs, visits each producer
/// once and dispatches whole-series rules. Its supported operator set is
/// intentionally narrower than the first-order JVP set; an unsupported producer
/// on a path from a selected input fails preflight, while branches that are
/// constant along the path are neither propagated nor checked. No JVP fallback
/// is performed.
/// Unselected inputs are treated as constants. Output rows are degree-major and
/// detached; the original input/output numerical values are not recomputed.
pub async fn taylor(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    coefficients: &[&[&Tensor]],
    constants: ConstantOutputs,
) -> Result<Vec<Vec<Tensor>>> {
    let order = validate(outputs, inputs, coefficients, constants)?;
    evaluate(outputs, inputs, coefficients, order, false).await
}
/// As `taylor`, but retains original parameter/input/coefficient histories,
/// enabling subsequent gradients through the propagated Taylor coefficients.
/// Graph recording is forced during propagation and restored on exit/error.
pub async fn taylor_graph(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    coefficients: &[&[&Tensor]],
    constants: ConstantOutputs,
) -> Result<Vec<Vec<Tensor>>> {
    let order = validate(outputs, inputs, coefficients, constants)?;
    evaluate(outputs, inputs, coefficients, order, true).await
}
/// Coefficient row of the straight path `x + t*direction` for one input: the direction
/// followed by `order-1` dense zeros of its shape, dtype and owner, ready for `taylor`,
/// `taylor_graph` or `jet`. The direction keeps its own history; the zeros have none.
pub async fn direction_coefficients(direction: &Tensor, order: usize) -> Result<Vec<Tensor>> {
    ensure!(order >= 1, "a direction path needs order at least one");
    let mut row = Vec::with_capacity(order);
    row.push(direction.clone());
    if order > 1 {
        row.extend(std::iter::repeat_n(dense_zeros(direction).await?, order - 1));
    }
    Ok(row)
}
/// Untracked dense zeros with the shape, dtype and owner of `like`.
async fn dense_zeros(like: &Tensor) -> Result<Tensor> {
    creation::full_like(like, 0.).await?.contiguous().await
}

async fn with_mode(
    primals: &[&Tensor],
    coefficients: &[&[&Tensor]],
    constants: ConstantOutputs,
    graph: bool,
    function: impl AsyncFnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Vec<Vec<Tensor>>> {
    crate::reject_capture("automatic Taylor execution inside forward capture")?;
    ensure!(!primals.is_empty(), "Taylor expansion requires primal inputs");
    ensure!(
        primals.len() == coefficients.len(),
        "Taylor expansion requires one coefficient list per primal"
    );
    // Check every coefficient against its primal before any path value or callback exists.
    let order = coefficients[0].len();
    for (&primal, row) in primals.iter().zip(coefficients) {
        ensure!(row.len() == order, "Taylor coefficient lists require one common order");
        for &value in *row {
            seed(primal, value)?;
        }
    }
    in_mode(true, async {
        // Expand along a tracked zero shift added to each primal: the primal keeps its own
        // history and may be a nonleaf or detached value, exactly as in `jet`.
        let mut shifts = Vec::with_capacity(primals.len());
        let mut paths = Vec::with_capacity(primals.len());
        for &primal in primals {
            let shift = dense_zeros(primal).await?.with_grad()?;
            paths.push(primal.add(&shift).await?);
            shifts.push(shift);
        }
        let outputs = function(&paths).await?;
        ensure!(!outputs.is_empty(), "Taylor expansion callback requires outputs");
        let outputs = outputs.iter().collect::<Vec<_>>();
        let shifts = shifts.iter().collect::<Vec<_>>();
        if graph {
            taylor_graph(&outputs, &shifts, coefficients, constants).await
        } else {
            taylor(&outputs, &shifts, coefficients, constants).await
        }
    })
    .await
}
/// Callback form of `taylor`, with `jet`'s calling convention: the callback runs once on
/// the path values `primal_i + shift_i`, and the coefficients are propagated through
/// the recorded graph in one walk. Primals may be detached, nonleaf, repeated or
/// aliased; `coefficients[i][k-1]` is a_k of `x_i(t)=primal_i+sum(a_k*t^k)`, checked
/// against its primal before the callback runs. Path construction and the callback
/// record even inside `no_grad`. Rows are detached and degree-major, including degree zero.
pub async fn taylor_with(
    primals: &[&Tensor],
    coefficients: &[&[&Tensor]],
    constants: ConstantOutputs,
    function: impl AsyncFnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Vec<Vec<Tensor>>> {
    with_mode(primals, coefficients, constants, false, function).await
}
/// Callback form of `taylor_graph`: as `taylor_with`, retaining the primals',
/// coefficients' and callback's histories for later derivatives. Graph rows also keep
/// one dense zero shift leaf per primal alive for as long as they are.
pub async fn taylor_graph_with(
    primals: &[&Tensor],
    coefficients: &[&[&Tensor]],
    constants: ConstantOutputs,
    function: impl AsyncFnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Vec<Vec<Tensor>>> {
    with_mode(primals, coefficients, constants, true, function).await
}

/// Degree-major coefficient rows, as returned by `taylor`, `taylor_graph`, `taylor_with`
/// and `jet`, with per-output accessors. `rows[k][i]` is output i's coefficient of t^k.
pub struct TaylorRows {
    rows: Vec<Vec<Tensor>>,
}
impl TaylorRows {
    /// Adopt rows; every degree must hold one value per output.
    pub fn new(rows: Vec<Vec<Tensor>>) -> Result<Self> {
        let outputs = rows.first().context("Taylor rows require degree zero")?.len();
        ensure!(
            rows.iter().all(|row| row.len() == outputs),
            "Taylor rows must hold one value per output at every degree"
        );
        Ok(Self { rows })
    }
    /// Highest stored degree.
    pub fn order(&self) -> usize {
        self.rows.len() - 1
    }
    pub fn outputs(&self) -> usize {
        self.rows[0].len()
    }
    pub fn rows(&self) -> &[Vec<Tensor>] {
        &self.rows
    }
    pub fn into_rows(self) -> Vec<Vec<Tensor>> {
        self.rows
    }
    /// Ordinary coefficient of t^degree for one output.
    pub fn coefficient(&self, degree: usize, output: usize) -> Result<&Tensor> {
        self.rows
            .get(degree)
            .and_then(|row| row.get(output))
            .with_context(|| format!("Taylor rows have no degree {degree} for output {output}"))
    }
    /// All coefficients c_0..c_order of one output, in degree order.
    pub fn output(&self, output: usize) -> Result<Vec<Tensor>> {
        ensure!(output < self.outputs(), "Taylor rows have no output {output}");
        Ok(self.rows.iter().map(|row| row[output].clone()).collect())
    }
    /// The degree-th derivative along the path, `degree! * c_degree`, with the factorial
    /// applied in the coefficient's dtype and the coefficient's history retained even
    /// inside `no_grad`.
    pub async fn derivative(&self, degree: usize, output: usize) -> Result<Tensor> {
        let mut value = self.coefficient(degree, output)?.clone();
        super::with_recording(async {
            for factor in 2..=degree {
                value = degree_scale(&value, factor, false).await?;
            }
            Ok(value)
        })
        .await
    }
}
impl core::ops::Index<usize> for TaylorRows {
    type Output = [Tensor];
    fn index(&self, degree: usize) -> &[Tensor] {
        &self.rows[degree]
    }
}
