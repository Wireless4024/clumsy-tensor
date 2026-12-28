//! An acyclic module composed from registered modules, including nested Graphs.
use crate::{
    DType,
    Device,
    Module,
    ModuleRegistry,
    ModuleSpec,
    Result,
    SerializableModule,
    Signature,
    Tensor,
    VarBuilder,
};
use anyhow::{
    Context,
    ensure,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    cell::RefCell,
    collections::{
        BTreeMap,
        BTreeSet,
        VecDeque,
    },
    ops::Range,
};

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<DType>,
    /// None dimensions accept dynamic extents; an absent shape accepts any rank.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<Vec<Option<usize>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strides: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<usize>,
}
impl InputSpec {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            dtype: None,
            shape: None,
            strides: None,
            offset: None,
        }
    }
    fn check(&self, tensor: &Tensor) -> Result<()> {
        if let Some(dtype) = self.dtype {
            ensure!(tensor.dtype() == dtype, "graph input {} dtype mismatch", self.name);
        }
        if let Some(shape) = &self.shape {
            ensure!(
                shape.len() == tensor.layout().rank(),
                "graph input {} rank mismatch",
                self.name
            );
            ensure!(
                shape
                    .iter()
                    .zip(tensor.layout().dims())
                    .all(|(wanted, got)| wanted.is_none_or(|wanted| wanted == got)),
                "graph input {} shape mismatch",
                self.name
            );
        }
        if let Some(strides) = &self.strides {
            ensure!(
                tensor.layout().strides().eq(strides.iter().copied()),
                "graph boundary {} stride mismatch",
                self.name
            );
        }
        if let Some(offset) = self.offset {
            ensure!(
                tensor.start_offset() == offset,
                "graph boundary {} offset mismatch",
                self.name
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum ValueRef {
    Input {
        index: usize,
    },
    Node {
        name: String,
        #[serde(default)]
        output: usize,
    },
    State {
        name: String,
    },
    NodePort {
        name: String,
        port: String,
    },
}
impl ValueRef {
    pub const fn input(index: usize) -> Self {
        Self::Input { index }
    }
    pub fn node(name: impl Into<String>) -> Self {
        Self::Node {
            name: name.into(),
            output: 0,
        }
    }
    pub fn state(name: impl Into<String>) -> Self {
        Self::State { name: name.into() }
    }
    pub fn port(name: impl Into<String>, port: impl Into<String>) -> Self {
        Self::NodePort {
            name: name.into(),
            port: port.into(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphNode {
    pub name: String,
    pub module: ModuleSpec,
    pub inputs: Vec<ValueRef>,
}
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphConfig {
    pub inputs: Vec<InputSpec>,
    pub nodes: Vec<GraphNode>,
    pub outputs: Vec<ValueRef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output_names: Vec<String>,
    /// Optional named-state contracts, populated by observed forward capture.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub state: Vec<InputSpec>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub evaluation_only: bool,
}

struct Node {
    name: String,
    module: crate::DynModule,
    inputs: Vec<usize>,
    outputs: Range<usize>,
    release: Vec<usize>,
}
struct Workspace {
    values: Vec<Option<Tensor>>,
    arguments: Vec<Tensor>,
    outputs: Vec<Tensor>,
}
impl Workspace {
    fn clear(&mut self) {
        self.arguments.clear();
        self.outputs.clear();
        for value in &mut self.values {
            *value = None;
        }
    }
}
struct Run<'a>(&'a mut Workspace);
impl Drop for Run<'_> {
    fn drop(&mut self) {
        self.0.clear();
    }
}

/// Prepared names/ports and one reusable workspace. The model is intentionally
/// local and non-reentrant; returned Tensors and their tapes retain their own data.
pub struct Graph {
    signature: Signature,
    config: GraphConfig,
    nodes: Vec<Node>,
    outputs: Vec<usize>,
    state: Vec<(usize, Tensor)>,
    device: Device,
    placed: bool,
    workspace: RefCell<Workspace>,
}
impl Graph {
    /// Loading checks ownership in `get_existing`. A snapshot has no execution
    /// device, but must resolve the same scoped names and check the same layouts.
    pub(crate) async fn check_snapshot(spec: &crate::ModelSpec, store: &crate::VarStore) -> Result<()> {
        let root = &spec.root;
        if root.kind == Self::KEY
            && root.version == Self::VERSION
            && let Some(state) = root.config.get("state")
        {
            let state: Vec<InputSpec> = serde_json::from_value(state.clone())?;
            let names = VarBuilder::from_existing(store.clone(), spec.dtype, Device::Cpu)
                .pp(&root.scope)
                .with_bindings(&root.bindings)?;
            Self::check_state(&state, async |name| store.get(&names.resolve(name)?)).await?;
        }
        Ok(())
    }

    async fn check_state(state: &[InputSpec], get: impl AsyncFn(&str) -> Result<Tensor>) -> Result<()> {
        for expected in state {
            expected.check(&get(&expected.name).await?)?;
        }
        Ok(())
    }
}
impl SerializableModule for Graph {
    type Config = GraphConfig;
    const KEY: &'static str = "clumsy.graph";
    fn config(&self) -> &Self::Config {
        &self.config
    }
    async fn load(config: GraphConfig, registry: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        let output_names = if config.output_names.is_empty() {
            (0..config.outputs.len()).map(|i| format!("output{i}")).collect()
        } else {
            config.output_names.clone()
        };
        ensure!(
            output_names.len() == config.outputs.len(),
            "graph output name count mismatch"
        );
        let signature = Signature::owned(config.inputs.iter().map(|input| &input.name), output_names);
        signature.validate()?;
        Self::check_state(&config.state, async |name| variables.get_existing(name).await).await?;
        let mut names = BTreeMap::new();
        for (index, node) in config.nodes.iter().enumerate() {
            ensure!(!node.name.is_empty(), "empty graph node name");
            ensure!(
                names.insert(node.name.clone(), index).is_none(),
                "duplicate graph node {}",
                node.name
            );
            ensure!(
                registry.contains(&node.module.kind, node.module.version),
                "unregistered module {}@{}",
                node.module.kind,
                node.module.version
            );
        }
        let input_names: BTreeSet<_> = config.inputs.iter().map(|input| input.name.as_str()).collect();
        ensure!(
            input_names.len() == config.inputs.len() && !input_names.contains(""),
            "graph input names must be nonempty and unique"
        );
        let reference = |value: &ValueRef| -> Result<Option<usize>> {
            match value {
                ValueRef::Input { index } => {
                    ensure!(*index < config.inputs.len(), "unknown graph input {index}");
                    Ok(None)
                }
                ValueRef::Node { name, .. } | ValueRef::NodePort { name, .. } => Ok(Some(
                    *names.get(name).with_context(|| format!("unknown graph node {name}"))?,
                )),
                ValueRef::State { name } => {
                    crate::store::valid_name(name)?;
                    Ok(None)
                }
            }
        };
        // Topology is validated before any node factory runs. Duplicate edges
        // have matching indegree/decrement counts, not a special runtime case.
        let mut incoming = vec![0usize; config.nodes.len()];
        let mut consumers = vec![Vec::new(); config.nodes.len()];
        for (index, node) in config.nodes.iter().enumerate() {
            for input in &node.inputs {
                if let Some(parent) = reference(input)? {
                    incoming[index] += 1;
                    consumers[parent].push(index);
                }
            }
        }
        for output in &config.outputs {
            reference(output)?;
        }
        let mut ready: VecDeque<_> = incoming
            .iter()
            .enumerate()
            .filter_map(|(i, &n)| (n == 0).then_some(i))
            .collect();
        let mut order = Vec::with_capacity(config.nodes.len());
        while let Some(index) = ready.pop_front() {
            order.push(index);
            for &next in &consumers[index] {
                incoming[next] -= 1;
                if incoming[next] == 0 {
                    ready.push_back(next);
                }
            }
        }
        ensure!(order.len() == config.nodes.len(), "graph contains a dependency cycle");

        let mut starts: Vec<Option<(Range<usize>, Signature)>> = vec![None; config.nodes.len()];
        let mut state_names = BTreeMap::new();
        let mut state = Vec::new();
        let mut slots = config.inputs.len();
        let mut nodes = Vec::with_capacity(order.len());
        for index in order {
            let spec = &config.nodes[index];
            let module = registry
                .load(&spec.module, variables.clone())
                .await
                .with_context(|| format!("node {}", spec.name))?;
            let signature = module.signature();
            ensure!(
                spec.inputs.len() == signature.inputs.len(),
                "node {} expects {} inputs, got {}",
                spec.name,
                signature.inputs.len(),
                spec.inputs.len()
            );
            let mut inputs = Vec::with_capacity(spec.inputs.len());
            for value in &spec.inputs {
                inputs.push(
                    resolve(
                        value,
                        &names,
                        &starts,
                        &variables,
                        &mut state_names,
                        &mut state,
                        &mut slots,
                    )
                    .await?,
                );
            }
            let end = slots
                .checked_add(signature.outputs.len())
                .context("graph value count overflow")?;
            let outputs = slots..end;
            slots = end;
            starts[index] = Some((outputs.clone(), signature.clone()));
            nodes.push(Node {
                name: spec.name.clone(),
                module,
                inputs,
                outputs,
                release: Vec::new(),
            });
        }
        let mut outputs = Vec::with_capacity(config.outputs.len());
        for value in &config.outputs {
            outputs.push(
                resolve(
                    value,
                    &names,
                    &starts,
                    &variables,
                    &mut state_names,
                    &mut state,
                    &mut slots,
                )
                .await?,
            );
        }
        let mut last = vec![None; slots];
        for (step, node) in nodes.iter().enumerate() {
            for slot in node.outputs.clone() {
                last[slot] = Some(step);
            }
            for &slot in &node.inputs {
                last[slot] = Some(step);
            }
        }
        for &slot in &outputs {
            last[slot] = Some(nodes.len());
        }
        for (slot, step) in last.into_iter().enumerate() {
            if let Some(step) = step
                && step < nodes.len()
            {
                nodes[step].release.push(slot);
            }
        }
        let arguments = Vec::with_capacity(nodes.iter().map(|node| node.inputs.len()).max().unwrap_or(0));
        let output_work = Vec::with_capacity(nodes.iter().map(|node| node.outputs.len()).max().unwrap_or(0));
        let values = (0..slots).map(|_| None).collect();
        Ok(Self {
            signature,
            config,
            nodes,
            outputs,
            state,
            device: variables.device().clone(),
            placed: variables.is_placement(),
            workspace: RefCell::new(Workspace {
                values,
                arguments,
                outputs: output_work,
            }),
        })
    }
}

async fn resolve(
    value: &ValueRef,
    names: &BTreeMap<String, usize>,
    starts: &[Option<(Range<usize>, Signature)>],
    variables: &VarBuilder,
    state_names: &mut BTreeMap<String, usize>,
    state: &mut Vec<(usize, Tensor)>,
    slots: &mut usize,
) -> Result<usize> {
    match value {
        ValueRef::Input { index } => Ok(*index),
        ValueRef::Node { name, output } => {
            let (range, _) = starts[names[name]]
                .as_ref()
                .context("node is not topologically available")?;
            ensure!(*output < range.len(), "unknown output {output} of node {name}");
            Ok(range.start + output)
        }
        ValueRef::NodePort { name, port } => {
            let (range, signature) = starts[names[name]]
                .as_ref()
                .context("node is not topologically available")?;
            let output = signature
                .outputs
                .position(port)
                .with_context(|| format!("unknown output port {port} of node {name}"))?;
            Ok(range.start + output)
        }
        ValueRef::State { name } => {
            if let Some(slot) = state_names.get(name) {
                return Ok(*slot);
            }
            let tensor = variables.get_existing(name).await?;
            let slot = *slots;
            *slots = slots.checked_add(1).context("graph value count overflow")?;
            state_names.insert(name.clone(), slot);
            state.push((slot, tensor));
            Ok(slot)
        }
    }
}

impl Module for Graph {
    type Output = Vec<Tensor>;
    fn signature(&self) -> Signature {
        self.signature.clone()
    }
    #[allow(clippy::await_holding_refcell_ref)] // The reusable workspace enforces Graph's non-reentrant contract through node execution.
    async fn forward_into(&self, inputs: &[Tensor], outputs: &mut Vec<Tensor>, train: bool) -> Result<()> {
        ensure!(
            !train || !self.config.evaluation_only,
            "captured graph specializes evaluation-mode execution"
        );
        ensure!(inputs.len() == self.config.inputs.len(), "graph input count mismatch");
        if self.placed {
            ensure!(
                !train && inputs.iter().all(|t| !t.requires_grad()),
                "placed graphs are inference-only"
            );
            clumsy_tensor::capture::reject("placed graph execution inside capture")?;
        }
        for (spec, input) in self.config.inputs.iter().zip(inputs) {
            // Each placed node explicitly prepares to its resolved group owner.
            // The graph boundary still validates all numerical/layout contracts.
            ensure!(
                self.placed || input.device().same_device(&self.device.as_ref()),
                "graph input {} has a different execution owner",
                spec.name
            );
            spec.check(input)?;
        }
        let mut workspace = self
            .workspace
            .try_borrow_mut()
            .context("graph execution is already active")?;
        let run = Run(&mut workspace);
        for (slot, input) in inputs.iter().enumerate() {
            run.0.values[slot] = Some(input.clone());
        }
        for (slot, tensor) in &self.state {
            run.0.values[*slot] = Some(tensor.clone());
        }
        for node in &self.nodes {
            for &slot in &node.inputs {
                run.0
                    .arguments
                    .push(run.0.values[slot].as_ref().expect("prepared live input").clone());
            }
            node.module
                .forward_into(&run.0.arguments, &mut run.0.outputs, train)
                .await
                .with_context(|| format!("node {}", node.name))?;
            run.0.arguments.clear();
            for (slot, tensor) in node.outputs.clone().zip(run.0.outputs.drain(..)) {
                run.0.values[slot] = Some(tensor);
            }
            for &slot in &node.release {
                run.0.values[slot] = None;
            }
        }
        for &slot in &self.outputs {
            outputs.push(run.0.values[slot].as_ref().expect("prepared graph output").clone());
        }
        Ok(())
    }
}
