//! Activation recomputation using the ordinary producer, VJPs and gradient store.
//! No RNG snapshot, hidden parameter discovery, archive I/O or second graph walker.
use crate::{
    OutputSpec,
    Result,
    Tensor,
};
use anyhow::{
    Context,
    ensure,
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;

fn matching_domain(inputs: &[Tensor], outputs: &[OutputSpec]) -> bool {
    let inputs = inputs
        .iter()
        .filter(|v| v.requires_grad())
        .all(|v| crate::autograd::derivative_domain(v).is_ok());
    inputs
        && outputs.iter().all(|s| {
            s.cotangent.as_ref().is_none_or(|g| {
                matches!(
                    s.value.dtype,
                    crate::DType::F32 | crate::DType::F64 | crate::DType::DECIMAL128 | crate::DType::DECIMAL512
                ) && s.value.format == crate::StorageFormat::Dense(s.value.dtype)
                    && g.dtype() == s.value.dtype
            })
        })
}

/// Retain boundary inputs instead of the interior forward tape. Supply the
/// region's output specifications explicitly: an unrecorded forward cannot infer
/// an operation's cotangent precision from its storage dtype.
///
/// `replay` runs once for forward and once per required first-order backward. Graph
/// VJP and JVP modes prepare each reachable region once, even on inactive paths, to
/// preflight its interior before derivative callbacks; nonzero-order Taylor mode
/// prepares only regions on a path from a selected input. The callable
/// must be repeatable with unchanged values/policy: no hidden Tensor captures,
/// mutation, changing RNG, owner changes, or branching on recording/identity.
/// Create fresh owned custom operations inside it; they need not be Clone/Copy.
/// All input dependencies (including frozen weights) are explicit. Output slots
/// use the declared cotangents; a requested input disconnected in replay has a
/// structural zero. Repeated input positions accumulate into the original value.
///
/// First-order CPU/CUDA/HIP replay retains its declared cotangent contracts.
/// CPU/CUDA/HIP graph VJP, JVP and Taylor additionally support matching registered
/// decimal domains.
/// Boundary values are shared, not snapshotted; do not mutate them before reuse.
/// Graph derivatives may retain replay-created values. Capture is unsupported.
/// Metadata checks detect incompatible results, not arbitrary nondeterminism.
pub fn region<'a, const I: usize, const O: usize>(
    inputs: &'a [Tensor; I],
    outputs: [OutputSpec; O],
    replay: impl AsyncFn(&[Tensor; I]) -> Result<[Tensor; O]> + 'static,
) -> LocalBoxFuture<'a, Result<[Tensor; O]>> {
    run_region(inputs, Some(outputs), async move |ports| {
        replay(ports.try_into().expect("unchanged boundary arity")).await
    })
    .boxed_local()
}

/// Checkpoint a module whose installed parameters determine both the input
/// arity and output cotangent precision. Run its ordinary forward, inspect the
/// actual output contracts, then drop its interior tape before the next block.
/// The repeatability and explicit dependency requirements of [`region`] apply.
pub fn inferred_region<'a, const O: usize>(
    inputs: &'a [Tensor],
    replay: impl AsyncFn(&[Tensor]) -> Result<[Tensor; O]> + 'static,
) -> LocalBoxFuture<'a, Result<[Tensor; O]>> {
    run_region(inputs, None, replay).boxed_local()
}

fn validate_inputs<const O: usize>(inputs: &[Tensor]) -> Result<()> {
    crate::reject_capture("activation checkpoint region has no serialized replay recipe")?;
    ensure!(
        !inputs.is_empty() && O != 0,
        "checkpoint needs boundary inputs and output slots"
    );
    let owner = inputs[0].device();
    for (i, input) in inputs.iter().enumerate() {
        ensure!(
            input.device().same_device(&owner),
            "checkpoint input {i} has a different owner; prepare the boundary first"
        );
    }
    Ok(())
}

fn validate_outputs(owner: crate::DeviceRef<'_>, outputs: &[OutputSpec]) -> Result<()> {
    for (i, output) in outputs.iter().enumerate() {
        ensure!(
            output.value.owner.as_ref().same_device(&owner),
            "checkpoint output {i} has a different owner"
        );
        if let Some(g) = &output.cotangent {
            g.validate_domain(&output.value)?;
        }
    }
    Ok(())
}

// A region is a whole block of the model. Both entry points erase this future,
// so the block's interior stays out of the layout of the future that awaits the
// region; the eager forward beside it in a caller is then the deeper of the two
// arms.
async fn run_region<const O: usize>(
    inputs: &[Tensor],
    declared: Option<[OutputSpec; O]>,
    replay: impl AsyncFn(&[Tensor]) -> Result<[Tensor; O]> + 'static,
) -> Result<[Tensor; O]> {
    const LABEL: &str = "clumsy.checkpoint";
    validate_inputs::<O>(inputs).context(LABEL)?;
    let owner = inputs[0].device();
    let (result, outputs) = if let Some(outputs) = declared {
        validate_outputs(owner, &outputs).context(LABEL)?;
        (crate::no_grad(replay(inputs)).await.context(LABEL)?, outputs)
    } else {
        let result = replay(inputs).await.context(LABEL)?;
        let outputs = result.each_ref().map(|t| OutputSpec {
            value: crate::ValueSpec::of(t),
            cotangent: t.gradient_spec(),
        });
        validate_outputs(owner, &outputs).context(LABEL)?;
        (result.map(|t| t.detach()), outputs)
    };
    for (i, (value, spec)) in result.iter().zip(&outputs).enumerate() {
        spec.value
            .validate(value)
            .with_context(|| format!("checkpoint forward output {i}"))
            .context(LABEL)?;
    }
    if crate::autograd::recording()
        && inputs.iter().any(Tensor::requires_grad)
        && outputs.iter().any(|s| s.cotangent.is_some())
    {
        use super::record::{
            OutputSlot,
            Recorded,
            attach_outputs,
        };
        let slots = core::array::from_fn(|i| OutputSlot::new(outputs[i].cotangent.as_ref().map(|g| g.services)));
        let producer: std::rc::Rc<dyn Recorded> = std::rc::Rc::new(Region {
            inputs: inputs.to_vec(),
            outputs,
            slots,
            replay,
        });
        return attach_outputs::<_, O>(result, producer).context(LABEL);
    }
    Ok(result.map(|value| value.detach()))
}

struct Region<F, const O: usize> {
    inputs: Vec<Tensor>,
    outputs: [OutputSpec; O],
    slots: [super::record::OutputSlot; O],
    replay: F,
}
impl<F, const O: usize> core::fmt::Debug for Region<F, O> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("clumsy.checkpoint")
    }
}
impl<F: AsyncFn(&[Tensor]) -> Result<[Tensor; O]> + 'static, const O: usize> Region<F, O> {
    fn graph_domain(&self) -> bool {
        matching_domain(&self.inputs, &self.outputs)
    }
    async fn replay(&self, history: bool, needed: impl Fn(usize) -> bool) -> Result<Replay<O>> {
        async {
            // A fresh identity per port separates repeated/aliased arguments.
            // Cuts stop this request; identity edges preserve later chain rules.
            let inputs = self
                .inputs
                .iter()
                .enumerate()
                .map(|(i, input)| {
                    let value = input.detach();
                    if !needed(i) {
                        return Ok(value);
                    }
                    if history {
                        crate::autograd::builtin::shape(value, input, crate::autograd::builtin::Shape::Copy)
                    } else {
                        value.record_gradient(
                            crate::autograd::Op::Leaf,
                            input.backprop().expect("requested boundary").gradient,
                        )
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let outputs = crate::autograd::with_recording((self.replay)(&inputs)).await?;
            for (i, (value, spec)) in outputs.iter().zip(&self.outputs).enumerate() {
                spec.value
                    .validate(value)
                    .with_context(|| format!("checkpoint replay output {i}"))?;
                if history && spec.cotangent.is_some() {
                    crate::autograd::derivative_domain(value)?;
                }
            }
            Ok::<_, crate::Error>(Replay {
                inputs,
                outputs,
                specifications: self.outputs.clone(),
            })
        }
        .await
        .context("clumsy.checkpoint replay")
    }
}
struct Replay<const O: usize> {
    inputs: Vec<Tensor>,
    outputs: [Tensor; O],
    specifications: [OutputSpec; O],
}
async fn zero_inputs(count: usize, targets: &mut dyn super::sink::Targets) -> Result<()> {
    for i in 0..count {
        targets
            .contribute(
                i,
                if targets.needed(i) {
                    super::Contribution::Zero
                } else {
                    super::Contribution::Unrequested
                },
            )
            .await?;
    }
    Ok(())
}
impl<const O: usize> Replay<O> {
    async fn backward(
        self,
        gradients: &[Option<Tensor>],
        targets: &mut dyn super::sink::Targets,
        graph: bool,
        prepared: Option<crate::autograd::PreparedBackwards>,
    ) -> Result<()> {
        use super::Contribution;
        async {
            ensure!(gradients.len() == O, "checkpoint cotangent arity mismatch");
            if gradients.iter().all(Option::is_none) {
                return zero_inputs(self.inputs.len(), targets).await;
            }
            let Self {
                inputs,
                outputs,
                specifications,
            } = self;
            let mut roots = Vec::new();
            for (i, ((value, spec), seed)) in outputs.iter().zip(&specifications).zip(gradients).enumerate() {
                if let Some(seed) = seed {
                    spec.cotangent
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("cotangent for nondifferentiable checkpoint output {i}"))?
                        .validate(seed)?;
                    // Check actual seed history even for a locally constant output.
                    if graph {
                        crate::autograd::derivative_seed(value, seed)?;
                    }
                    if value.requires_grad() {
                        crate::autograd::validate_gradient(value, seed)
                            .with_context(|| format!("checkpoint replay cotangent {i}"))?;
                        roots.push((value, Some(seed)));
                    }
                }
            }
            let computed = crate::autograd::backward_roots(&roots, &inputs, graph, prepared).await?;
            drop(roots);
            drop(outputs); // Terminal replay saves die before outer accumulation.
            for (i, input) in inputs.iter().enumerate() {
                let value = if !targets.needed(i) {
                    Contribution::Unrequested
                } else {
                    computed
                        .get(input)?
                        .map_or(Contribution::Zero, |g| Contribution::Value(g.clone()))
                };
                targets.contribute(i, value).await?;
            }
            Ok(())
        }
        .await
        .context("clumsy.checkpoint replay")
    }
}
struct GraphReplay<const O: usize> {
    replay: Replay<O>,
    prepared: crate::autograd::PreparedBackwards,
}
impl<const O: usize> super::record::PreparedVjp for GraphReplay<O> {
    fn backward<'a>(
        self: Box<Self>,
        gradients: &'a [Option<Tensor>],
        targets: &'a mut dyn super::sink::Targets,
    ) -> LocalBoxFuture<'a, Result<()>>
    where
        Self: 'a,
    {
        let Self { replay, prepared } = *self;
        replay.backward(gradients, targets, true, Some(prepared)).boxed_local()
    }
}
impl<F: AsyncFn(&[Tensor]) -> Result<[Tensor; O]> + 'static, const O: usize> super::record::Recorded for Region<F, O> {
    fn key(&self) -> &'static str {
        "clumsy.checkpoint"
    }
    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
    fn slots(&self) -> &[super::record::OutputSlot] {
        &self.slots
    }
    fn supports_graph(&self) -> bool {
        self.graph_domain()
    }
    fn supports_jvp(&self, _: bool) -> bool {
        self.graph_domain()
    }
    fn supports_taylor(&self, _: bool) -> bool {
        self.graph_domain()
    }
    fn prepare_taylor(
        &self,
        graph: bool,
    ) -> LocalBoxFuture<'_, Result<Option<Box<dyn super::record::PreparedTaylor>>>> {
        async move {
            let replay = self.replay(true, |i| self.inputs[i].requires_grad()).await?;
            let outputs = replay
                .outputs
                .into_iter()
                .zip(replay.specifications)
                .map(|(value, spec)| spec.cotangent.map(|_| value))
                .collect();
            Ok(Some(
                crate::autograd::prepare_taylor_boundary(outputs, &replay.inputs, graph).await?,
            ))
        }
        .boxed_local()
    }
    fn prepare_graph(&self) -> LocalBoxFuture<'_, Result<Option<Box<dyn super::record::PreparedVjp>>>> {
        async {
            let replay = self.replay(true, |i| self.inputs[i].requires_grad()).await?;
            let prepared = crate::autograd::prepare_backward_boundary(
                replay
                    .outputs
                    .iter()
                    .zip(&replay.specifications)
                    .filter_map(|(value, spec)| spec.cotangent.as_ref().map(|_| value)),
                &replay.inputs,
            )
            .await?;
            Ok(Some(
                Box::new(GraphReplay { replay, prepared }) as Box<dyn super::record::PreparedVjp>
            ))
        }
        .boxed_local()
    }
    fn prepare_jvp(&self, graph: bool) -> LocalBoxFuture<'_, Result<Option<Box<dyn super::record::PreparedJvp>>>> {
        async move {
            let replay = self.replay(true, |i| self.inputs[i].requires_grad()).await?;
            let outputs = replay
                .outputs
                .into_iter()
                .zip(replay.specifications)
                .map(|(value, spec)| spec.cotangent.map(|_| value))
                .collect();
            Ok(Some(
                crate::autograd::prepare_jvp_boundary(outputs, &replay.inputs, graph).await?,
            ))
        }
        .boxed_local()
    }
    fn backward<'a>(
        &'a self,
        _: &'a std::rc::Rc<dyn super::record::Recorded>,
        _: &'a Tensor,
        gradients: &'a [Option<Tensor>],
        targets: &'a mut dyn super::sink::Targets,
        graph: bool,
    ) -> LocalBoxFuture<'a, Result<()>> {
        async move {
            ensure!(!graph, "checkpoint graph replay was not prepared");
            ensure!(gradients.len() == O, "checkpoint cotangent arity mismatch");
            if gradients.iter().all(Option::is_none) {
                return zero_inputs(self.inputs.len(), targets).await;
            }
            self.replay(false, |i| targets.needed(i))
                .await?
                .backward(gradients, targets, false, None)
                .await
        }
        .boxed_local()
    }
}
