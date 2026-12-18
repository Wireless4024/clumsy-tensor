//! Persisted native LoRA construction and independent dense export.
use crate::{
    DType,
    Device,
    LinearConfig,
    LoraState,
    ModelSpec,
    ModuleRegistry,
    Request,
    Result,
    Role,
    StateInfo,
    TensorMut,
    VarBuilder,
    VarStore,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::ops::UMul;
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    cell::RefCell,
    collections::{
        BTreeMap,
        BTreeSet,
    },
    rc::Rc,
};

/// Exact construction scopes, including an empty string for a root Linear.
/// Fresh startup calls the supplied initializer for A; B is always zero.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoraConfig {
    pub targets: Vec<String>,
    pub rank: usize,
    pub alpha: f64,
}
impl LoraConfig {
    pub fn check(&self) -> Result<()> {
        ensure!(!self.targets.is_empty(), "LoRA targets must not be empty");
        ensure!(
            self.targets.iter().collect::<BTreeSet<_>>().len() == self.targets.len(),
            "duplicate LoRA target scope"
        );
        crate::lora::scaling(self.rank, self.alpha)?;
        Ok(())
    }
}

/// Resolved canonical names, not suffix guesses or process-local tensor IDs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoraBinding {
    pub scope: String,
    pub linear: LinearConfig,
    pub weight: Rc<str>,
    pub bias: Option<Rc<str>>,
    pub a: Rc<str>,
    pub b: Rc<str>,
    pub scale: f64,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StateUse {
    path: String,
    lookup: String,
    name: Rc<str>,
    count: usize,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StatePresence {
    path: String,
    lookup: String,
    name: Option<Rc<str>>,
}

/// The root ModelSpec stays dense. This record describes its optional adaptation
/// and the model-owned state discovered through participating VarBuilder calls.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoraPlan {
    version: u32,
    config: LoraConfig,
    layers: Vec<LoraBinding>,
    state: Vec<StateInfo>,
    aliases: crate::StateAliases,
    metadata: Vec<String>,
    absent_metadata: Vec<String>,
    uses: Vec<StateUse>,
    presence: Vec<StatePresence>,
}
impl LoraPlan {
    pub fn config(&self) -> &LoraConfig {
        &self.config
    }
    pub fn layers(&self) -> &[LoraBinding] {
        &self.layers
    }
    pub fn retained_state(&self) -> &[StateInfo] {
        &self.state
    }
    pub fn retained_metadata(&self) -> &[String] {
        &self.metadata
    }
    pub(crate) fn adapter_names(&self) -> BTreeSet<&str> {
        self.layers
            .iter()
            .flat_map(|layer| [layer.a.as_ref(), layer.b.as_ref()])
            .collect()
    }
    pub(crate) fn check(&self, dtype: DType) -> Result<()> {
        ensure!(self.version == 1, "unsupported LoRA plan version {}", self.version);
        ensure!(dtype == DType::F32, "automatic LoRA currently requires F32");
        self.config.check()?;
        let targets: BTreeSet<_> = self.config.targets.iter().map(String::as_str).collect();
        ensure!(
            self.layers.len() == targets.len()
                && self
                    .layers
                    .iter()
                    .map(|layer| layer.scope.as_str())
                    .collect::<BTreeSet<_>>()
                    == targets,
            "LoRA bindings do not match the requested scopes"
        );
        let state: BTreeMap<_, _> = self.state.iter().map(|info| (info.name.as_ref(), info)).collect();
        ensure!(state.len() == self.state.len(), "duplicate retained model state");
        let mut adapters = BTreeSet::new();
        for layer in &self.layers {
            ensure!(
                layer.linear.in_features > 0 && layer.linear.out_features > 0,
                "LoRA target {} has an empty feature dimension",
                layer.scope
            );
            ensure!(
                layer.scale == crate::lora::scaling(self.config.rank, self.config.alpha)?,
                "LoRA scaling record mismatch"
            );
            ensure!(layer.linear.bias == layer.bias.is_some(), "LoRA bias record mismatch");
            for (name, shape) in
                std::iter::once((&layer.weight, vec![layer.linear.out_features, layer.linear.in_features]))
                    .chain(layer.bias.iter().map(|name| (name, vec![layer.linear.out_features])))
            {
                let info = state
                    .get(name.as_ref())
                    .with_context(|| format!("missing retained base parameter {name}"))?;
                ensure!(
                    info.role == Role::Parameter && info.dtype == dtype && info.shape == shape,
                    "LoRA base schema mismatch for {name}"
                );
            }
            for name in [&layer.a, &layer.b] {
                crate::store::valid_name(name)?;
                ensure!(
                    !state.contains_key(name.as_ref()),
                    "LoRA adapter {name} overlaps pretrained model state"
                );
                ensure!(
                    adapters.insert(name.as_ref()),
                    "LoRA adapters must have distinct canonical names: {name}"
                );
            }
        }
        for (alias, target) in &self.aliases {
            ensure!(
                !state.contains_key(alias.as_ref()) && state.contains_key(target.as_ref()),
                "invalid retained alias {alias}"
            );
        }
        ensure!(
            self.metadata.iter().collect::<BTreeSet<_>>().len() == self.metadata.len(),
            "duplicate retained metadata key"
        );
        ensure!(
            self.absent_metadata.iter().collect::<BTreeSet<_>>().len() == self.absent_metadata.len()
                && self.absent_metadata.iter().all(|key| !self.metadata.contains(key)),
            "invalid absent metadata queries"
        );
        let mut uses = BTreeSet::new();
        for usage in &self.uses {
            ensure!(
                usage.count > 0 && state.contains_key(usage.name.as_ref()),
                "invalid retained state use"
            );
            ensure!(
                uses.insert((&usage.path, &usage.lookup, &usage.name)),
                "duplicate retained state use"
            );
            ensure!(
                usage.lookup == usage.name.as_ref() || self.aliases.get(usage.lookup.as_str()) == Some(&usage.name),
                "retained lookup alias mismatch for {}",
                usage.lookup
            );
        }
        let mut queries = BTreeSet::new();
        for query in &self.presence {
            ensure!(
                queries.insert((&query.path, &query.lookup)),
                "duplicate retained presence query"
            );
            if let Some(name) = &query.name {
                ensure!(
                    state.contains_key(name.as_ref())
                        && (query.lookup == name.as_ref() || self.aliases.get(query.lookup.as_str()) == Some(name)),
                    "retained presence query mismatch"
                );
            } else {
                ensure!(
                    !state.contains_key(query.lookup.as_str())
                        && !self.aliases.contains_key(query.lookup.as_str())
                        && !adapters.contains(query.lookup.as_str()),
                    "LoRA factors would change an absent-state construction query"
                );
            }
        }
        ensure!(
            self.uses
                .iter()
                .map(|usage| usage.name.as_ref())
                .chain(self.presence.iter().filter_map(|query| query.name.as_deref()))
                .collect::<BTreeSet<_>>()
                == state.keys().copied().collect::<BTreeSet<_>>(),
            "retained model state has no construction use"
        );
        Ok(())
    }
    pub(crate) fn check_snapshot(
        &self,
        state: &[StateInfo],
        aliases: &crate::StateAliases,
        metadata: &BTreeMap<String, Rc<str>>,
    ) -> Result<()> {
        self.check(DType::F32)?;
        for expected in &self.state {
            ensure!(
                state.iter().any(|info| info == expected),
                "retained model schema mismatch for {}",
                expected.name
            );
        }
        for layer in &self.layers {
            for (name, shape) in [
                (&layer.a, vec![self.config.rank, layer.linear.in_features]),
                (&layer.b, vec![layer.linear.out_features, self.config.rank]),
            ] {
                ensure!(
                    state.iter().any(|info| info.name == *name
                        && info.role == Role::Parameter
                        && info.dtype == DType::F32
                        && info.shape == shape),
                    "missing or incompatible LoRA factor {name}"
                );
            }
        }
        let adapters = self.adapter_names();
        for info in state.iter().filter(|info| info.role == Role::Parameter) {
            ensure!(
                adapters.contains(info.name.as_ref()) || self.state.iter().any(|base| base.name == info.name),
                "unregistered parameter in LoRA checkpoint: {}",
                info.name
            );
        }
        for (alias, target) in &self.aliases {
            ensure!(
                aliases.get(alias) == Some(target),
                "retained model alias mismatch for {alias}"
            );
        }
        for query in &self.presence {
            let name = aliases
                .get(query.lookup.as_str())
                .map_or(query.lookup.as_str(), AsRef::as_ref);
            let actual = state
                .iter()
                .find(|info| info.name.as_ref() == name)
                .map(|info| &info.name);
            ensure!(
                actual == query.name.as_ref(),
                "state presence changed for {}",
                query.lookup
            );
        }
        for key in &self.metadata {
            ensure!(metadata.contains_key(key), "missing retained model metadata {key}");
        }
        for key in &self.absent_metadata {
            ensure!(!metadata.contains_key(key), "absent model metadata appeared: {key}");
        }
        Ok(())
    }
    pub(crate) fn check_store(&self, store: &VarStore) -> Result<()> {
        self.check_snapshot(&store.info(), &store.aliases(), &store.metadata())?;
        for info in self.state.iter().filter(|info| info.role == Role::Parameter) {
            ensure!(
                !store.get(&info.name)?.requires_grad(),
                "LoRA base parameter {} must be loaded untracked",
                info.name
            );
        }
        for name in self.adapter_names() {
            ensure!(
                store.get(name)?.requires_grad() == store.tracks_gradients(),
                "LoRA factor tracking mismatch for {name}"
            );
        }
        Ok(())
    }
    fn finish_store(&self, source: &VarStore, output: &VarStore) -> Result<()> {
        for (alias, target) in &self.aliases {
            output.alias(alias.clone(), target)?;
        }
        for key in &self.metadata {
            let value = source
                .get_metadata(key)
                .with_context(|| format!("missing retained model metadata {key}"))?;
            output.put_metadata(key, value.as_ref())?;
        }
        Ok(())
    }
    fn training_store(&self, source: &VarStore) -> Result<VarStore> {
        let output = VarStore::for_training()?;
        // The discovery store is private to startup. Transfer its retained owners;
        // no active user model or optimizer can observe this temporary store.
        for info in &self.state {
            let entry = match info.role {
                Role::Parameter => crate::store::Entry::Parameter(source.get_mutable(&info.name)?),
                Role::Buffer => crate::store::Entry::Buffer(source.get_mutable(&info.name)?),
                Role::Constant => crate::store::Entry::Constant(source.get(&info.name)?),
            };
            output.insert_state(info, entry, false)?;
        }
        self.finish_store(source, &output)?;
        Ok(output)
    }
    pub(crate) async fn merged_store(&self, source: &VarStore) -> Result<VarStore> {
        self.check_store(source)?;
        for layer in &self.layers {
            let count = self
                .uses
                .iter()
                .filter(|usage| usage.name == layer.weight)
                .try_fold(0usize, |count, usage| {
                    count.checked_add(usage.count).context("state use count overflow")
                })?;
            ensure!(
                count == 1,
                "cannot merge shared base weight {} at scope {:?}: {count} construction uses; export currently requires untied target weights",
                layer.weight,
                layer.scope
            );
        }
        let output = VarStore::new();
        for info in &self.state {
            let value = source.get(&info.name)?;
            let value = if let Some(layer) = self.layers.iter().find(|layer| layer.weight == info.name) {
                let a = source.get(&layer.a)?.detach();
                let b = source.get(&layer.b)?.detach();
                let delta = b.matmul(&a, None).await?.apply(UMul(layer.scale as f32)).await?;
                let merged = value.detach().add_same_shape(&delta).await?;
                ensure!(
                    merged
                        .to_device(&Device::Cpu)
                        .await?
                        .as_slice::<f32>()?
                        .iter()
                        .all(|value| value.is_finite()),
                    "non-finite merged weight {}",
                    info.name
                );
                merged
            } else {
                value.detach()
            };
            let entry = match info.role {
                Role::Parameter => crate::store::Entry::Parameter(TensorMut::copy(&value).await?),
                Role::Buffer => crate::store::Entry::Buffer(TensorMut::copy(&value).await?),
                Role::Constant => crate::store::Entry::Constant(value.copy().await?),
            };
            output.insert_state(info, entry, false)?;
        }
        self.finish_store(source, &output)?;
        Ok(output)
    }
}

#[derive(Default)]
struct BuildReport {
    layers: BTreeMap<String, LoraBinding>,
    uses: BTreeMap<(String, String, Rc<str>), usize>,
    presence: BTreeMap<(String, String), Option<Rc<str>>>,
    metadata: BTreeSet<String>,
    absent_metadata: BTreeSet<String>,
}
pub(crate) struct BuildContext {
    store: VarStore,
    config: LoraConfig,
    expected: Option<LoraPlan>,
    report: RefCell<BuildReport>,
}
impl BuildContext {
    fn new(store: VarStore, config: LoraConfig, expected: Option<LoraPlan>) -> Rc<Self> {
        Rc::new(Self {
            store,
            config,
            expected,
            report: RefCell::new(BuildReport::default()),
        })
    }
    pub(crate) fn replay(store: VarStore, plan: &LoraPlan) -> Result<Rc<Self>> {
        plan.check_store(&store)?;
        Ok(Self::new(store, plan.config.clone(), Some(plan.clone())))
    }
    pub(crate) fn builder(self: &Rc<Self>, dtype: DType, device: Device) -> VarBuilder {
        VarBuilder::from_existing(self.store.clone(), dtype, device).with_adaptation(self.clone())
    }
    pub(crate) fn record_state(&self, path: String, lookup: &str) -> Result<()> {
        let name = self.store.canonical_name(lookup)?;
        let mut report = self
            .report
            .try_borrow_mut()
            .context("LoRA construction report is borrowed")?;
        let count = report.uses.entry((path, lookup.into(), name)).or_default();
        *count = count.checked_add(1).context("state use count overflow")?;
        Ok(())
    }
    pub(crate) fn record_metadata(&self, key: &str, present: bool) -> Result<()> {
        let mut report = self
            .report
            .try_borrow_mut()
            .context("LoRA construction report is borrowed")?;
        if present {
            report.metadata.insert(key.into());
        } else {
            report.absent_metadata.insert(key.into());
        }
        Ok(())
    }
    pub(crate) fn record_metadata_write(&self, key: &str) -> Result<()> {
        let mut report = self
            .report
            .try_borrow_mut()
            .context("LoRA construction report is borrowed")?;
        report.metadata.insert(key.into());
        report.absent_metadata.remove(key);
        Ok(())
    }
    pub(crate) fn record_presence(&self, path: String, lookup: &str, present: bool) -> Result<()> {
        let name = present.then(|| self.store.canonical_name(lookup)).transpose()?;
        let mut report = self
            .report
            .try_borrow_mut()
            .context("LoRA construction report is borrowed")?;
        if let Some(previous) = report.presence.insert((path, lookup.into()), name.clone()) {
            ensure!(
                previous == name,
                "state presence changed during construction for {lookup}"
            );
        }
        Ok(())
    }
    pub(crate) fn linear(&self, config: &LinearConfig, variables: &VarBuilder) -> Result<Option<LoraState>> {
        if !self.config.targets.iter().any(|target| target == variables.prefix()) {
            return Ok(None);
        }
        ensure!(
            variables.dtype() == DType::F32,
            "automatic LoRA target {} requires F32",
            variables.prefix()
        );
        ensure!(
            config.in_features > 0 && config.out_features > 0,
            "LoRA target has an empty feature dimension"
        );
        let resolve_factor = |name: &str| -> Result<Rc<str>> {
            let name = variables.resolve(name)?;
            if self.expected.is_some() {
                self.store.canonical_name(&name)
            } else {
                ensure!(
                    !self.store.contains(&name)?,
                    "fresh LoRA factor {name} already exists; use strict resume for an adapted checkpoint"
                );
                Ok(name)
            }
        };
        let binding = LoraBinding {
            scope: variables.prefix().into(),
            linear: config.clone(),
            weight: self.store.canonical_name(&variables.resolve("weight")?)?,
            bias: if config.bias {
                Some(self.store.canonical_name(&variables.resolve("bias")?)?)
            } else {
                None
            },
            a: resolve_factor("lora.a.weight")?,
            b: resolve_factor("lora.b.weight")?,
            scale: crate::lora::scaling(self.config.rank, self.config.alpha)?,
        };
        let mut report = self
            .report
            .try_borrow_mut()
            .context("LoRA construction report is borrowed")?;
        ensure!(
            !report.layers.contains_key(&binding.scope),
            "LoRA scope {:?} was constructed more than once",
            binding.scope
        );
        report.layers.insert(binding.scope.clone(), binding.clone());
        drop(report);
        let Some(expected) = &self.expected else {
            return Ok(None);
        };
        ensure!(
            expected.layers.iter().any(|saved| saved == &binding),
            "LoRA binding changed at scope {:?}",
            binding.scope
        );
        let a = self.store.get(&binding.a)?;
        let b = self.store.get(&binding.b)?;
        for (name, value) in [(&binding.a, &a), (&binding.b, &b)] {
            ensure!(
                value.device().same_device(&variables.device().as_ref()),
                "execution owner mismatch for {name}"
            );
        }
        Ok(Some(LoraState::new(a, b, binding.scale)))
    }
    pub(crate) fn finish(&self) -> Result<LoraPlan> {
        let report = self
            .report
            .try_borrow()
            .context("LoRA construction report is mutably borrowed")?;
        for target in &self.config.targets {
            ensure!(
                report.layers.contains_key(target),
                "unmatched LoRA target scope {target:?}"
            );
        }
        let names: BTreeSet<_> = report
            .uses
            .keys()
            .map(|(_, _, name)| name.clone())
            .chain(report.presence.values().flatten().cloned())
            .collect();
        let all_aliases = self.store.aliases();
        let aliases = report
            .uses
            .keys()
            .map(|(_, lookup, _)| lookup)
            .chain(report.presence.keys().map(|(_, lookup)| lookup))
            .filter_map(|lookup| {
                all_aliases
                    .get_key_value(lookup.as_str())
                    .map(|(alias, target)| (alias.clone(), target.clone()))
            })
            .collect();
        let plan = LoraPlan {
            version: 1,
            config: self.config.clone(),
            layers: report.layers.values().cloned().collect(),
            state: self
                .store
                .info()
                .into_iter()
                .filter(|info| names.contains(&info.name))
                .collect(),
            aliases,
            metadata: report.metadata.iter().cloned().collect(),
            absent_metadata: report.absent_metadata.iter().cloned().collect(),
            uses: report
                .uses
                .iter()
                .map(|((path, lookup, name), count)| StateUse {
                    path: path.clone(),
                    lookup: lookup.clone(),
                    name: name.clone(),
                    count: *count,
                })
                .collect(),
            presence: report
                .presence
                .iter()
                .map(|((path, lookup), name)| StatePresence {
                    path: path.clone(),
                    lookup: lookup.clone(),
                    name: name.clone(),
                })
                .collect(),
        };
        plan.check(DType::F32)?;
        if let Some(expected) = &self.expected {
            ensure!(&plan == expected, "LoRA construction or retained model state changed");
            plan.check_store(&self.store)?;
        }
        Ok(plan)
    }
}

pub(crate) async fn prepare(
    mut spec: ModelSpec,
    source: VarStore,
    device: Device,
    registry: &ModuleRegistry,
    config: LoraConfig,
    mut init_a: impl AsyncFnMut(&Request<'_>) -> Result<TensorMut>,
) -> Result<(ModelSpec, VarStore)> {
    ensure!(
        spec.lora.is_none(),
        "fresh LoRA startup requires a dense recipe; use Model::load to resume"
    );
    ensure!(spec.dtype == DType::F32, "fresh LoRA training requires F32");
    config.check()?;
    let context = BuildContext::new(source.clone(), config, None);
    let discovery = registry
        .load(&spec.root, context.builder(spec.dtype, device.clone()))
        .await?;
    let plan = context.finish()?;
    drop(discovery);
    drop(context);
    let store = plan.training_store(&source)?;
    for layer in &plan.layers {
        let shape = [plan.config.rank, layer.linear.in_features];
        let request = Request {
            name: &layer.a,
            shape: &shape,
            dtype: DType::F32,
            device: &device,
            role: Role::Parameter,
            policy: None,
        };
        let a = init_a(&request)
            .await
            .with_context(|| format!("initialize LoRA A at scope {:?}", layer.scope))?;
        crate::store::validate(a.as_tensor(), &request)?;
        ensure!(
            !a.requires_grad(),
            "LoRA initializer must return a fresh untracked owner"
        );
        {
            let host = a.to_device(&Device::Cpu).await?;
            let values = host.as_slice::<f32>()?;
            ensure!(
                values.iter().all(|value| value.is_finite()) && values.iter().any(|value| *value != 0.),
                "LoRA A initializer must be finite and nonzero"
            );
        }
        store.insert_parameter(&layer.a, a)?;
        store.insert_parameter(
            &layer.b,
            TensorMut::full(0f32, &[layer.linear.out_features, plan.config.rank], &device).await?,
        )?;
    }
    plan.check_store(&store)?;
    spec.lora = Some(plan);
    Ok((spec, store))
}
