//! Export ordinary forward calls through the ambient Tensor recorder.
//! Returned recipes execute without an active capture. Named values remain references;
//! captured anonymous constants accompany the recipe when packaging later weights.
use crate::{
    DType,
    Device,
    DynModule,
    Graph,
    GraphConfig,
    GraphNode,
    InputSpec,
    Model,
    ModelSpec,
    ModuleImpl,
    ModuleOutput,
    ModuleRegistry,
    ModuleSpec,
    Result,
    Rng,
    Tensor,
    ValueRef,
    VarBuilder,
    VarStore,
};
use anyhow::{
    Context,
    ensure,
};
pub use clumsy_tensor::TensorOutputs;
use clumsy_tensor::capture as recording;
pub use recording::{
    CapturedState,
    if_capture,
    input,
    is_active,
    output,
    scope,
    state,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    collections::{
        BTreeMap,
        BTreeSet,
    },
    path::Path,
};
#[cfg(test)]
mod tests;

#[derive(Default)]
struct CaptureContext {
    module_depth: Cell<usize>,
    adapted_models: Cell<usize>,
    frozen_state: RefCell<Option<BTreeSet<std::rc::Rc<str>>>>,
}
impl CaptureContext {
    fn recording() -> Self {
        Self {
            frozen_state: RefCell::new(Some(BTreeSet::new())),
            ..Self::default()
        }
    }
}
clumsy_runtime::task_local! { static CONTEXT: CaptureContext; }
async fn in_context<F: core::future::Future>(work: impl FnOnce() -> F) -> F::Output {
    if CONTEXT.try_with(|_| ()).is_some() {
        work().await
    } else {
        CONTEXT.scope(CaptureContext::default(), work()).await
    }
}
pub(crate) struct AdaptationScope(Option<usize>);
impl Drop for AdaptationScope {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            CONTEXT.with(|context| context.adapted_models.set(previous));
        }
    }
}
impl AdaptationScope {
    pub(crate) async fn complete<T>(
        &self,
        plan: Option<&crate::LoraPlan>,
        store: &VarStore,
        result: Result<T>,
    ) -> Result<T> {
        if self.0.is_none() {
            return result;
        }
        recording::scope("lora_state", async {
            let output = result?;
            let plan = plan.context("missing adapted capture plan")?;
            // Register actual handles after forward so automatic root input
            // discovery is unchanged. Unused frozen names cannot match another
            // model's different Tensor without a recorder identity error.
            for info in plan
                .retained_state()
                .iter()
                .filter(|info| info.role == crate::Role::Parameter)
            {
                state(&info.name, &store.get(&info.name)?)?;
            }
            CONTEXT.with(|context| {
                let mut state = context
                    .frozen_state
                    .try_borrow_mut()
                    .context("frozen capture state is borrowed")?;
                let state = state.as_mut().context("missing NN capture session")?;
                state.extend(
                    plan.retained_state()
                        .iter()
                        .filter(|info| info.role == crate::Role::Parameter)
                        .map(|info| info.name.clone()),
                );
                Ok::<_, crate::Error>(())
            })?;
            Ok(output)
        })
        .await
    }
}
pub(crate) fn adaptation_scope(plan: Option<&crate::LoraPlan>) -> Result<AdaptationScope> {
    if plan.is_none() || !is_active() {
        return Ok(AdaptationScope(None));
    }
    recording::if_capture(|| {
        CONTEXT
            .try_with(|context| {
                ensure!(
                    context
                        .frozen_state
                        .try_borrow()
                        .context("frozen capture state is borrowed")?
                        .is_some(),
                    "automatic LoRA requires clumsy_nn::capture so frozen state is preserved"
                );
                let previous = context.adapted_models.get();
                let next = previous
                    .checked_add(1)
                    .context("adapted model capture depth overflow")?;
                context.adapted_models.set(next);
                Ok(AdaptationScope(Some(previous)))
            })
            .context("automatic LoRA requires clumsy_nn::capture so frozen state is preserved")?
    })?
    .context("adapted model capture is not recording")
}
// The typed wrapper, not model authors, supplies boundaries and nested scopes.
// No recorder borrow spans the user's forward, and no state callback runs when off.
pub(crate) fn typed_forward<M: ModuleImpl, F: core::future::Future<Output = Result<M::Output>>>(
    module: &M,
    inputs: &[Tensor],
    train: bool,
    forward: impl FnOnce() -> F,
) -> impl core::future::Future<Output = Result<M::Output>> {
    // Construct the numerical future at its await site, not in each enclosing scope's initial state.
    in_context(move || {
        recording::scope(M::module_name(), async move {
            recording::evaluation(train)?;
            let previous = CONTEXT.with(|context| context.module_depth.get());
            let root = previous == 0 && !recording::has_boundary()?;
            let next = previous.checked_add(1).context("module capture depth overflow")?;
            struct Depth(usize);
            impl Drop for Depth {
                fn drop(&mut self) {
                    CONTEXT.with(|context| context.module_depth.set(self.0));
                }
            }
            CONTEXT.with(|context| context.module_depth.set(next));
            let _depth = Depth(previous);
            ensure!(
                inputs.len() == M::parameter_count(),
                "{} expects {} inputs {:?}, got {}",
                M::module_name(),
                M::parameter_count(),
                M::parameter_names(),
                inputs.len()
            );
            if root {
                for (name, value) in M::parameter_names().iter().zip(inputs) {
                    input(name, value)?;
                }
            }
            if let Some(store) = module.var_store() {
                variables(store)?;
            }
            let value = forward().await?;
            if root {
                for (name, tensor) in M::output_names().iter().zip(value.as_tensors()) {
                    output(name, tensor)?;
                }
            }
            Ok(value)
        })
    })
}

/// An observed forward recipe and independent snapshots of its anonymous constants.
/// The recipe alone contains state references; use the packaging helpers to include
/// anonymous values alongside the caller's current named state.
pub struct Captured<T> {
    pub output: T,
    pub spec: ModelSpec,
    /// Original forward metadata, including intermediate layouts and operation
    /// shape rules. This retains no activations. Anonymous state here describes
    /// the observed source layout; the exported recipe uses its canonical snapshot.
    pub trace: recording::Trace,
    unnamed_state: Vec<CapturedState>,
}
impl<T> Captured<T> {
    /// Anonymous constants in first-use order. Snapshots preserve logical values,
    /// not the original storage aliases, strides or offsets.
    pub fn unnamed_state(&self) -> &[CapturedState] {
        &self.unnamed_state
    }
    /// Package this recipe and its anonymous constants with current named values.
    /// Generated names avoid both canonical names and aliases in the supplied store.
    /// The supplied store and this capture's names remain unchanged.
    pub async fn save_with_state(&self, store: &VarStore, path: impl AsRef<Path>) -> Result<()> {
        let (spec, store) = self.prepare(store)?;
        spec.save_with_state(&store, path).await
    }
    /// Construct a replay model with anonymous constants and shared named handles.
    /// Its name, metadata and residency registries are independent of the source
    /// store; existing named parameter updates remain visible through shared handles.
    pub async fn into_model(
        self,
        store: VarStore,
        device: Device,
        registry: &ModuleRegistry,
        rng: Rng,
    ) -> Result<Model> {
        let (spec, store) = self.prepare(&store)?;
        Model::build(spec, store, device, registry, rng).await
    }
    fn prepare(&self, store: &VarStore) -> Result<(ModelSpec, VarStore)> {
        let mut spec = self.spec.clone();
        let store = store.clone_registry()?;
        if self.unnamed_state.is_empty() {
            return Ok((spec, store));
        }
        ensure!(
            spec.root.kind == "clumsy.graph" && spec.root.version == 1,
            "anonymous capture state requires its captured graph recipe"
        );
        let mut graph: GraphConfig = serde_json::from_value(spec.root.config.clone())?;
        let anonymous: BTreeSet<_> = self.unnamed_state.iter().map(|value| value.name.as_str()).collect();
        let mut names: BTreeSet<std::rc::Rc<str>> = store.info().into_iter().map(|info| info.name).collect();
        names.extend(store.aliases().into_keys());
        names.extend(spec.root.bindings.values().cloned());
        // Reuse construction's scope/binding rules without loading any values or
        // running module factories. The device is unused by name resolution.
        let variables = VarBuilder::from_existing(store.clone(), spec.dtype, Device::Cpu)
            .pp(&spec.root.scope)
            .with_bindings(&spec.root.bindings)?;
        for node in &graph.nodes {
            reserve_explicit_state(&node.module, &variables, &mut names)?;
        }
        for state in &graph.state {
            if !anonymous.contains(state.name.as_str()) {
                names.insert(variables.resolve(&state.name)?);
            }
        }
        for value in graph.nodes.iter().flat_map(|node| &node.inputs).chain(&graph.outputs) {
            if let ValueRef::State { name } = value
                && !anonymous.contains(name.as_str())
            {
                names.insert(variables.resolve(name)?);
            }
        }
        let mut renamed = BTreeMap::new();
        let mut next = 0usize;
        for value in &self.unnamed_state {
            ensure!(
                graph.state.iter().filter(|state| state.name == value.name).count() == 1,
                "anonymous capture state {} is missing or duplicated in the recipe",
                value.name
            );
            let name = loop {
                let name = format!("unnamed.{next}");
                next = next.checked_add(1).context("anonymous capture names exhausted")?;
                if names.insert(name.as_str().into()) {
                    break name;
                }
            };
            // Insertion labels its handle. A fresh view keeps the reusable snapshot
            // unnamed when another supplied store needs a different generated name.
            let tensor = value
                .tensor
                .view(value.tensor.layout().clone(), value.tensor.start_offset())?;
            store.insert_constant(&name, tensor)?;
            renamed.insert(value.name.clone(), name);
        }
        for state in &mut graph.state {
            if let Some(name) = renamed.get(&state.name) {
                state.name.clone_from(name);
            }
        }
        for value in graph
            .nodes
            .iter_mut()
            .flat_map(|node| &mut node.inputs)
            .chain(&mut graph.outputs)
        {
            if let ValueRef::State { name } = value
                && let Some(replacement) = renamed.get(name)
            {
                name.clone_from(replacement);
            }
        }
        spec.root.config = serde_json::to_value(graph)?;
        Ok((spec, store))
    }
}
fn reserve_explicit_state(
    module: &ModuleSpec,
    variables: &VarBuilder,
    names: &mut BTreeSet<std::rc::Rc<str>>,
) -> Result<()> {
    names.extend(module.bindings.values().cloned());
    let variables = variables.pp(&module.scope).with_bindings(&module.bindings)?;
    match (module.kind.as_str(), module.version) {
        ("clumsy.control.no_grad", 1) => {
            let inner: ModuleSpec = serde_json::from_value(module.config.clone())?;
            reserve_explicit_state(&inner, &variables, names)?;
        }
        ("clumsy.graph", 1) => {
            let graph: GraphConfig = serde_json::from_value(module.config.clone())?;
            for state in &graph.state {
                names.insert(variables.resolve(&state.name)?);
            }
            for value in graph.nodes.iter().flat_map(|node| &node.inputs).chain(&graph.outputs) {
                if let ValueRef::State { name } = value {
                    names.insert(variables.resolve(name)?);
                }
            }
            for node in &graph.nodes {
                reserve_explicit_state(&node.module, &variables, names)?;
            }
        }
        _ => {}
    }
    Ok(())
}
/// Capture one evaluation future, then snapshot anonymous external constants.
/// Example inputs and intermediate activations are not retained in the recipe.
/// Anonymous snapshots use canonical logical storage; explicitly named state and
/// input boundaries retain their observed layout contracts. Encoded constants
/// retain the checkpoint codec's contiguous whole-block export requirements.
/// Keep source values stable until this future completes, including while their
/// snapshots are copied after recording ends.
pub async fn with_capture<T: TensorOutputs>(
    forward: impl core::future::Future<Output = Result<T>>,
) -> Result<Captured<T>> {
    CONTEXT
        .scope(CaptureContext::recording(), async {
            let recording::Captured {
                output,
                mut trace,
                mut unnamed_state,
            } = recording::with_capture(forward).await?;
            let observed = trace.clone();
            for value in &mut unnamed_state {
                let tensor = &value.tensor;
                let snapshot = if let Some(format) = tensor.quantization() {
                    clumsy_tensor::quantized::from_encoded_format(
                        format,
                        &clumsy_tensor::quantized::encoded_bytes(tensor).await?,
                        &tensor.device().to_owned(),
                    )
                    .await?
                    .reshape(&tensor.layout().dims().collect::<Vec<_>>())?
                    .with_dequant_dtype(tensor.dtype())?
                } else {
                    tensor.copy().await?
                };
                let boundary = trace
                    .state
                    .iter()
                    .find(|boundary| boundary.name == value.name)
                    .context("anonymous capture state has no boundary")?;
                trace.values[boundary.value] = recording::ValueInfo {
                    dtype: snapshot.dtype(),
                    shape: snapshot.layout().dims().collect(),
                    strides: snapshot.layout().strides().collect(),
                    offset: snapshot.start_offset(),
                };
                value.tensor = snapshot;
            }
            let dtype = trace
                .inputs
                .first()
                .or(trace.state.first())
                .or(trace.outputs.first())
                .map(|value| trace.values[value.value].dtype)
                .unwrap_or(DType::F32);
            let frozen = CONTEXT.with(|context| context.frozen_state.take().unwrap_or_default());
            let spec = ModelSpec::new(ModuleSpec::typed::<Graph>(graph(trace, &frozen)?)?, dtype);
            Ok(Captured {
                output,
                spec,
                trace: observed,
                unnamed_state,
            })
        })
        .await
}
/// Register canonical store handles once. Explicit aliases already share their
/// provenance, so they must not be registered again as independent parameters.
pub fn variables(store: &VarStore) -> Result<()> {
    if !is_active() {
        return Ok(());
    }
    for (name, entry) in store.entries() {
        state(&name, entry.tensor())?;
    }
    Ok(())
}
/// Capture a native module with boundary names from its signature. Its ordinary
/// forward implementation is traced through; no SerializableModule impl is needed.
pub async fn module<M: crate::Module + ?Sized>(
    module: &M,
    inputs: &[Tensor],
    store: &VarStore,
) -> Result<Captured<M::Output>>
where
    M::Output: TensorOutputs,
{
    let signature = module.signature();
    signature.validate()?;
    ensure!(inputs.len() == signature.inputs.len(), "capture input count mismatch");
    with_capture(async {
        for (name, value) in signature.inputs.iter().zip(inputs) {
            input(name, value)?;
        }
        variables(store)?;
        let values = module.forward(inputs).await?;
        ensure!(
            values.as_tensors().len() == signature.outputs.len(),
            "capture output count mismatch"
        );
        for (name, value) in signature.outputs.iter().zip(values.as_tensors()) {
            output(name, value)?;
        }
        Ok(values)
    })
    .await
}
/// Opt-in pure native boundary: one module event, not its internal Tensor events.
/// The supplied spec must reconstruct this actual module; factories are trusted code.
pub async fn opaque(spec: &ModuleSpec, module: &DynModule, inputs: &[Tensor], train: bool) -> Result<Vec<Tensor>> {
    recording::evaluation(train)?;
    recording::opaque(|| {
        ensure!(CONTEXT.try_with(|context| context.adapted_models.get()).unwrap_or(0) == 0,
            "opaque capture inside automatic LoRA cannot preserve the model-level adaptation plan; use transparent capture or merge first");
        let signature = module.signature(); signature.validate()?;
        let inputs: Vec<_> = signature.inputs.iter().collect();
        let outputs: Vec<_> = signature.outputs.iter().collect();
        let mut description = recording::Description::new(&spec.kind, spec.version, spec.config.clone(), &inputs, &outputs);
        description.scope = spec.scope.clone(); description.bindings = spec.bindings.clone();
        Ok(description)
    }, inputs, module.forward(inputs, train)).await
}
fn constraint(boundary: &recording::Boundary, trace: &recording::Trace) -> InputSpec {
    let value = &trace.values[boundary.value];
    InputSpec {
        name: boundary.name.clone(),
        dtype: Some(value.dtype),
        shape: Some(value.shape.iter().copied().map(Some).collect()),
        strides: Some(value.strides.clone()),
        offset: Some(value.offset),
    }
}
fn graph(trace: recording::Trace, frozen: &BTreeSet<std::rc::Rc<str>>) -> Result<GraphConfig> {
    let mut references = vec![None; trace.values.len()];
    for (index, boundary) in trace.inputs.iter().enumerate() {
        references[boundary.value] = Some(ValueRef::input(index));
    }
    for boundary in &trace.state {
        references[boundary.value] = Some(ValueRef::state(&boundary.name));
    }
    let inputs = trace.inputs.iter().map(|input| constraint(input, &trace)).collect();
    let state = trace.state.iter().map(|value| constraint(value, &trace)).collect();
    let mut nodes = Vec::with_capacity(trace.nodes.len());
    let mut names: std::collections::BTreeSet<_> = trace.nodes.iter().map(|node| node.name.clone()).collect();
    for (index, boundary) in trace
        .state
        .iter()
        .enumerate()
        .filter(|(_, boundary)| frozen.contains(boundary.name.as_str()))
    {
        let mut name = format!("__lora_detach_{index}");
        while !names.insert(name.clone()) {
            name.push('_');
        }
        nodes.push(GraphNode {
            name: name.clone(),
            module: ModuleSpec::typed::<crate::builtin::Detach>(crate::builtin::Empty {})?,
            inputs: vec![ValueRef::state(&boundary.name)],
        });
        references[boundary.value] = Some(ValueRef::node(name));
    }
    for node in trace.nodes {
        let mut module = ModuleSpec {
            kind: node.operation.kind,
            version: node.operation.version,
            config: node.operation.config,
            scope: node.operation.scope,
            bindings: node.operation.bindings,
        };
        if !node.gradients {
            module = ModuleSpec::new("clumsy.control.no_grad", 1, module)?;
        }
        let inputs = node
            .inputs
            .into_iter()
            .map(|id| {
                references[id]
                    .clone()
                    .context("capture input has no serialized producer")
            })
            .collect::<Result<Vec<_>>>()?;
        for (output, id) in node.outputs.into_iter().enumerate() {
            ensure!(references[id].is_none(), "duplicate capture producer");
            references[id] = Some(ValueRef::Node {
                name: node.name.clone(),
                output,
            });
        }
        nodes.push(GraphNode {
            name: node.name,
            module,
            inputs,
        });
    }
    let outputs = trace
        .outputs
        .iter()
        .map(|output| {
            references[output.value]
                .clone()
                .context("capture output has no serialized producer")
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(GraphConfig {
        inputs,
        nodes,
        outputs,
        output_names: trace.outputs.into_iter().map(|output| output.name).collect(),
        state,
        evaluation_only: true,
    })
}
