//! Typed optimizers over frozen selections of canonical parameter handles.
use crate::{
    DType,
    DTypeCapabilities,
    Device,
    Held,
    Init,
    NamedVar,
    ParameterPolicy,
    Parameters,
    Result,
    Tensor,
    TensorMut,
    TransferLimits,
    TransferQueue,
    VarBuilder,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::mesh::{
    MeshCoord,
    SemanticPlan,
    World,
};
pub use clumsy_tensor::optim::{
    AdamWConfig,
    SgdConfig,
};
use clumsy_tensor::optim::{
    Bnb8AdamWUpdate,
    Bnb8Moments,
    OptimizerElement,
    TypedAdamWUpdate as AdamWUpdate,
};
use serde::de::DeserializeOwned;
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    collections::BTreeMap,
    marker::PhantomData,
    rc::Rc,
};
mod sgd;
pub use sgd::Sgd;
mod schedule;
pub use schedule::{
    Schedule,
    SchedulePoint,
    StepControls,
    StepSchedules,
};
mod muon;
pub use muon::{
    Muon,
    MuonConfig,
};
mod policy;
pub use policy::{
    AdamWOptions,
    MasterWeights,
    MomentFormat,
    MomentPolicy,
};
mod gradients;
pub(crate) use gradients::all_finite;
pub use gradients::{
    ClippedGradients,
    clip_grad_norm,
};

const STATE: &str = "adamw";
const ALGORITHM: &str = "clumsy.optim.adamw";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    name: Rc<str>,
    /// The dims of the whole value, which are those of the tensor unless it
    /// [holds a part](crate::Held) of a larger one. Every holder of a value writes one record.
    shape: Vec<usize>,
    dtype: DType,
    gradient_dtype: Option<DType>,
    policy: ParameterPolicy,
    first_moment: Option<Rc<str>>,
    second_moment: Option<Rc<str>>,
    moment_format: MomentFormat,
    first_scale: Option<Rc<str>>,
    second_scale: Option<Rc<str>>,
    master: Option<Rc<str>>,
}
#[derive(PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record<T> {
    algorithm: String,
    version: u32,
    working_dtype: DType,
    config: AdamWConfig<T>,
    schedules: StepSchedules<T>,
    last_controls: Option<StepControls<T>>,
    options: AdamWOptions,
    step: u64,
    updates: Vec<u64>,
    parameters: Vec<Binding>,
    aliases: crate::StateAliases,
    in_progress: bool,
}
impl<T: OptimizerElement + Serialize + DeserializeOwned> Record<T> {
    async fn next_controls(&self) -> Result<StepControls<T>> {
        self.schedules
            .value_at(
                StepControls {
                    learning_rate: self.config.learning_rate,
                    weight_decay: self.config.weight_decay,
                },
                self.step,
            )
            .await
    }

    fn validate(&self, parameters: &[Binding], aliases: &crate::StateAliases) -> Result<()> {
        ensure!(
            self.algorithm == ALGORITHM && self.version == 3 && self.working_dtype == T::DTYPE,
            "unsupported AdamW state algorithm/version/working dtype"
        );
        ensure!(
            !self.in_progress,
            "AdamW state contains an incomplete update or initialization; restore a complete checkpoint"
        );
        self.config.validate()?;
        self.schedules.validate()?;
        ensure!(
            self.last_controls.is_some() == (self.step != 0),
            "AdamW effective-control history mismatch"
        );
        if let Some(value) = self.last_controls {
            value.validate()?;
        }
        ensure!(
            self.parameters == parameters && self.aliases == *aliases,
            "AdamW parameter selection, policy or state binding mismatch"
        );
        ensure!(
            self.updates.len() == parameters.len(),
            "AdamW update counter count mismatch"
        );
        for (binding, &updates) in parameters.iter().zip(&self.updates) {
            ensure!(
                updates <= self.step && (binding.policy.enabled || updates == 0),
                "invalid AdamW update count for {}",
                binding.name
            );
            if binding.policy.enabled {
                let mut config = self.config;
                config.weight_decay = binding.policy.decay.resolve_typed(config.weight_decay)?;
                config.validate()?;
            }
        }
        Ok(())
    }
}
enum Moments {
    Dense { first: TensorMut, second: TensorMut },
    Bnb8(Bnb8Moments),
}
struct Slot {
    variable: NamedVar,
    /// Input and owned ranges when the named parameter itself is replicated.
    shard: Option<(usize, Held)>,
    moments: Moments,
    master: Option<TensorMut>,
    record_index: usize,
}
impl Slot {
    fn owners(&self) -> Vec<&Tensor> {
        let mut values = vec![self.variable.tensor()];
        match &self.moments {
            Moments::Dense { first, second } => values.extend([first.as_tensor(), second.as_tensor()]),
            Moments::Bnb8(value) => values.extend(value.components()),
        }
        if let Some(master) = &self.master {
            values.push(master.as_tensor());
        }
        values
    }
}
enum Prepared<T: OptimizerElement> {
    Dense(AdamWUpdate<T>),
    Bnb8(Bnb8AdamWUpdate),
}

/// Logical payload of a seat's prepared gradients, excluding optimizer metadata.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GradientBytes {
    /// CPU gradients and gradients staged off their owners.
    pub host: usize,
    /// Gradients retained on their CUDA or HIP owner.
    pub gpu: usize,
}

/// One read-only preflight. Only commit publishes counts or touches a slot.
pub(crate) struct PreparedStep<T: OptimizerElement> {
    record: Record<T>,
    controls: StepControls<T>,
    updates: Box<[Option<(Tensor, Prepared<T>)>]>,
    spill: Option<TransferQueue>,
}

impl<T: OptimizerElement> PreparedStep<T> {
    fn new(record: Record<T>, controls: StepControls<T>, slots: usize) -> Self {
        Self {
            record,
            controls,
            updates: (0..slots).map(|_| None).collect(),
            spill: None,
        }
    }

    pub(crate) fn gradient_bytes(&self) -> GradientBytes {
        let mut bytes = GradientBytes::default();
        for (value, _) in self.updates.iter().flatten() {
            let size = value.numel() * value.dtype().size_in_bytes();
            if matches!(value.device(), crate::DeviceRef::Cpu) {
                bytes.host += size;
            } else {
                bytes.gpu += size;
            }
        }
        bytes
    }

    async fn park(&mut self, owner: &Device, value: Tensor, remaining: &mut u64) -> Result<Tensor> {
        if matches!(owner, Device::Cpu) {
            return Ok(value);
        }
        if owner.as_ref().native_gpu().is_none() {
            // Providers do not support native range leases.
            return value.to_device(&Device::Cpu).await;
        }
        // A contiguous view can keep a much larger allocation alive. Charge the
        // whole backing, even if another gradient happens to share it.
        if *remaining != 0
            && let Some(left) = remaining.checked_sub(clumsy_tensor::memory::retained_bytes([&value])?)
        {
            *remaining = left;
            return Ok(value);
        }
        // Only the first spill opens a copy stream. The walk awaits each copy;
        // commit reuses the same registered slot in the opposite direction.
        let queue = match &self.spill {
            Some(queue) => queue,
            None => self.spill.insert(TransferQueue::new(
                std::slice::from_ref(owner),
                TransferLimits {
                    jobs: 1,
                    retained_bytes: 0,
                    staging_bytes: 8 << 20,
                    staging_slots: 1,
                },
            )?),
        };
        let bytes = value.numel() * value.dtype().size_in_bytes();
        let lease = value.lease_read_bytes(std::slice::from_ref(&(0..bytes)))?;
        queue.download_value(&lease).await
    }
}

/// AdamW with typed coefficients and automatic BNB8/dense moments on supported CPU/GPU owners. Gradients
/// can come from Tensor's supported autograd operations or explicit step_with.
///
/// Construction consumes a selection snapshot. Excluded parameters get no
/// moment allocations or updates. Missing gradients skip weight decay, moments
/// and the parameter-local bias-correction counter; present zeros update normally.
/// All-missing calls are no-ops. Nonempty successful calls advance `step` once.
///
/// Named moments are Buffer entries. One versioned host record is published
/// automatically, with an in-progress marker around mutation. Shared metadata is
/// reread before each event, so an existing optimizer observes live restoration.
/// Backend failures can leave partial tensors; the marker rejects continuation
/// until a complete checkpoint is restored. There is no manual metadata flush.
///
/// ```
/// use clumsy_nn::*;
/// # clumsy_runtime::block_on(async {
/// let model = VarStore::new();
/// model.insert_parameter("weight", TensorMut::from_slice(&[2f32], &[1])?)?;
/// let state = VarStore::new();
/// let mut adam = AdamW::new(model.parameters(), AdamWConfig::default(),
///     VarBuilder::from_store(state.clone(), DType::F32, Device::Cpu).pp("optimizer")).await?;
/// let gradient = Tensor::from_slice(&[3f32], &[1])?;
/// adam.step_with(async |_| Ok(Some(gradient.clone()))).await?;
/// assert_eq!(adam.parameter_update_count("weight")?, 1);
/// let checkpoint = state.to_safetensors().await?; // No model recipe or flush needed.
/// assert!(!checkpoint.is_empty());
/// # Ok::<(), clumsy_nn::Error>(())
/// # })?;
/// # Ok::<(), clumsy_nn::Error>(())
/// ```
pub struct AdamW<T = f32> {
    parameters: Parameters,
    bindings: Vec<Binding>,
    aliases: crate::StateAliases,
    slots: Vec<Slot>,
    variables: VarBuilder,
    options: AdamWOptions,
    scalar: PhantomData<T>,
}
impl AdamW<f32> {
    /// F32 working precision with BNB8 moments for native F32/BF16 parameters,
    /// dense moments otherwise, and no separate master weights for fresh state.
    /// A [held](crate::VarStore::declare_held) parameter must keep each BNB8 block
    /// intact in storage. Use [`MomentPolicy::Dense`] for cuts inside a block.
    pub async fn new(parameters: Parameters, config: AdamWConfig, variables: VarBuilder) -> Result<Self> {
        Self::new_typed(parameters, config, variables).await
    }
}
impl<T: OptimizerElement + Serialize + DeserializeOwned> AdamW<T> {
    /// Fresh state needs an initializing builder and no partial optimizer state.
    /// Existing metadata always forces strict moment lookup, even on an otherwise
    /// initializing builder. Saved storage options are retained on resume.
    /// A strict builder also requires the host record.
    ///
    /// Resume validates the algorithm/version, working and gradient precision,
    /// configuration, schedules, canonical names/aliases, policies, shapes and
    /// physical moment/master bindings. Missing or incompatible state and an
    /// incomplete-update marker are errors; old schemas are not migrated.
    /// Recreate the selection first and restore model and optimizer state from
    /// the same completed update. Live restore preserves the retained owners.
    pub async fn new_typed(parameters: Parameters, config: AdamWConfig<T>, variables: VarBuilder) -> Result<Self> {
        Self::new_scheduled(parameters, config, StepSchedules::default(), variables).await
    }
    pub async fn new_scheduled(
        parameters: Parameters,
        config: AdamWConfig<T>,
        schedules: StepSchedules<T>,
        variables: VarBuilder,
    ) -> Result<Self> {
        let options = variables
            .get_metadata::<Record<T>>(STATE)?
            .map_or_else(AdamWOptions::default, |record| record.options);
        Self::new_with_options(parameters, config, schedules, options, variables).await
    }
    /// Physical moments and master weights are independent of gradient precision.
    /// BNB8 uses F32 arithmetic with native F32/BF16 weights; its exact resolved
    /// per-parameter format, codebook identity and buffers are checkpointed.
    pub async fn new_with_options(
        parameters: Parameters,
        config: AdamWConfig<T>,
        schedules: StepSchedules<T>,
        options: AdamWOptions,
        variables: VarBuilder,
    ) -> Result<Self> {
        ensure!(
            parameters.active_len() != 0,
            "AdamW requires a nonempty active parameter selection"
        );
        Self::for_seat(parameters, config, schedules, options, variables).await
    }

    /// Build the local part of a mesh optimizer. A compute-only seat may own
    /// no updates: it keeps the schedule and committed step, but no moments.
    pub fn for_seat(
        parameters: Parameters,
        config: AdamWConfig<T>,
        schedules: StepSchedules<T>,
        options: AdamWOptions,
        variables: VarBuilder,
    ) -> impl Future<Output = Result<Self>> {
        Self::build(parameters, config, schedules, options, variables, None)
    }

    /// Build a seat's optimizer from the training row. A ZeRO-2 weight stays
    /// in the model; only its update ranges get moments. Use [`MomentPolicy::Dense`]
    /// and [`MasterWeights::Parameter`] for these weights. Each cut needs an
    /// active updater. Step through [`crate::mesh::Trainer`] so that every
    /// replica receives the committed ranges.
    pub fn for_mesh(
        parameters: Parameters,
        config: AdamWConfig<T>,
        schedules: StepSchedules<T>,
        options: AdamWOptions,
        variables: VarBuilder,
        plan: &SemanticPlan,
        coord: MeshCoord,
    ) -> impl Future<Output = Result<Self>> {
        Self::build(parameters, config, schedules, options, variables, Some((plan, coord)))
    }

    async fn build(
        parameters: Parameters,
        config: AdamWConfig<T>,
        schedules: StepSchedules<T>,
        options: AdamWOptions,
        variables: VarBuilder,
        mesh: Option<(&SemanticPlan, MeshCoord)>,
    ) -> Result<Self> {
        reject_capture()?;
        config.validate()?;
        schedules.validate()?;
        parameters.validate()?;
        let mut shards = BTreeMap::new();
        if let Some((plan, coord)) = mesh {
            plan.mesh().check(coord)?;
            for input in 0..plan.inputs() {
                if let Some(shard) = plan.update_shard(input)
                    && shard.layout.holds(coord)
                {
                    let name = &*plan.binding(input).unwrap().name;
                    ensure!(
                        parameters.get(name)?.options().enabled,
                        "no updater for {name} at {coord}"
                    );
                    shards.insert(name, (input, crate::mesh::held(&shard, coord)?));
                }
            }
        }
        ensure!(
            variables.dtype() == T::DTYPE,
            "AdamW state builder must match working dtype {:?}",
            T::DTYPE
        );
        let mut selected: Vec<_> = parameters.iter().collect();
        selected.sort_by(|a, b| a.name().cmp(b.name()));
        let mut bindings = Vec::with_capacity(selected.len());
        let mut active = Vec::with_capacity(parameters.active_len());
        for p in selected {
            let variable = p.variable();
            let value = variable.tensor();
            let policy = p.resolved_policy();
            let bnb8_supported = value
                .format()
                .supports_optimizer_state(T::DTYPE, clumsy_tensor::OptimizerStateFormat::Bnb8);
            let moment_format = options.moments.resolve(variable, bnb8_supported);
            let encoded = matches!(moment_format, MomentFormat::Bnb8 { .. });
            if policy.enabled {
                ensure!(
                    value.format().supports_optimizer_dtype(T::DTYPE),
                    "AdamW parameter {} has an incompatible working dtype",
                    p.name()
                );
                ensure!(
                    value.device().same_device(&variables.device().as_ref()),
                    "AdamW execution owner mismatch for {}",
                    p.name()
                );
                let mut resolved = config;
                resolved.weight_decay = policy.decay.resolve_typed(config.weight_decay)?;
                resolved.validate()?;
                // Check every cut before writing the record or allocating any state. Only
                // the buffers carry local ranges; the binding is the same on every owner.
                let blocks = if encoded {
                    ensure!(
                        bnb8_supported,
                        "BNB8 moments require F32 arithmetic and a registered native parameter kernel"
                    );
                    variable
                        .held()
                        .map(|held| held.block_ranges(Bnb8Moments::BLOCK))
                        .transpose()
                        .with_context(|| format!("BNB8 storage for {}", p.name()))?
                } else {
                    None
                };
                let shard = shards.remove(p.name());
                ensure!(
                    shard.is_none() || (!encoded && options.master_weights == MasterWeights::Parameter),
                    "a replicated weight with a sharded update needs dense AdamW moments and no master copy"
                );
                active.push((bindings.len(), variable, blocks, shard));
            }
            let (first, second) = if encoded {
                ("first_codes", "second_codes")
            } else {
                ("first_moment", "second_moment")
            };
            bindings.push(Binding {
                name: variable.shared_name(),
                shape: variable.whole_dims(),
                dtype: value.dtype(),
                gradient_dtype: p.resolved_gradient_dtype()?,
                policy: policy.clone(),
                first_moment: policy
                    .enabled
                    .then(|| variables.resolve(&moment(p.name(), first)))
                    .transpose()?,
                second_moment: policy
                    .enabled
                    .then(|| variables.resolve(&moment(p.name(), second)))
                    .transpose()?,
                moment_format,
                first_scale: (policy.enabled && encoded)
                    .then(|| variables.resolve(&moment(p.name(), "first_scale")))
                    .transpose()?,
                second_scale: (policy.enabled && encoded)
                    .then(|| variables.resolve(&moment(p.name(), "second_scale")))
                    .transpose()?,
                master: (policy.enabled && options.master_weights == MasterWeights::Working)
                    .then(|| variables.resolve(&moment(p.name(), "master")))
                    .transpose()?,
            });
        }
        let aliases = parameters.aliases();
        let existing = variables.get_metadata::<Record<T>>(STATE)?;
        let fresh = existing.is_none();
        let mut record = if let Some(record) = existing {
            record.validate(&bindings, &aliases)?;
            ensure!(
                serde_json::to_string(&record.config)? == serde_json::to_string(&config)?,
                "AdamW configuration differs from saved state"
            );
            ensure!(
                record.options == options,
                "AdamW storage options differ from saved state"
            );
            ensure!(
                serde_json::to_string(&record.schedules)? == serde_json::to_string(&schedules)?,
                "AdamW schedules differ from saved state"
            );
            record
        } else {
            ensure!(
                variables.allows_initialization(),
                "strict AdamW loading requires host metadata"
            );
            for binding in bindings.iter().filter(|p| p.policy.enabled) {
                for suffix in [
                    "first_moment",
                    "second_moment",
                    "first_codes",
                    "second_codes",
                    "first_scale",
                    "second_scale",
                    "master",
                ] {
                    ensure!(
                        !variables.contains(&moment(&binding.name, suffix))?,
                        "partial AdamW state exists for {}",
                        binding.name
                    );
                }
            }
            Record {
                algorithm: ALGORITHM.into(),
                version: 3,
                working_dtype: T::DTYPE,
                config,
                schedules,
                options,
                last_controls: None,
                step: 0,
                updates: vec![0; bindings.len()],
                parameters: bindings.clone(),
                aliases: aliases.clone(),
                in_progress: true,
            }
        };
        // Test write capability before creating buffers. On later failure, retain
        // the incomplete marker instead of silently initializing a partial resume.
        variables.set_metadata(STATE, &record)?;
        let mut slots = Vec::with_capacity(active.len());
        for (record_index, variable, blocks, shard) in active {
            let buffer = async |suffix: &str, dtype: DType, shape: &[usize], held: Option<&Held>| {
                let name = moment(variable.name(), suffix);
                let buffer = variables
                    .with_dtype(dtype)
                    .request_buffer_mut(shape, &name, fresh.then_some(Init::Zeros))
                    .await?;
                if let Some(held) = held {
                    variables.declare_held(&name, held)?;
                }
                anyhow::Ok(buffer)
            };
            let held = shard.as_ref().map(|(_, held)| held).or(variable.held());
            let shape = held.map_or_else(|| variable.tensor().layout().dims().collect(), Held::dims);
            let dense = |suffix| buffer(suffix, T::DTYPE, &shape, held);
            let moments = match &bindings[record_index].moment_format {
                MomentFormat::Dense => Moments::Dense {
                    first: dense("first_moment").await?,
                    second: dense("second_moment").await?,
                },
                MomentFormat::Bnb8 { .. } => {
                    let numel = variable.tensor().numel();
                    let count = numel.div_ceil(Bnb8Moments::BLOCK);
                    let (codes, scales) = blocks.as_ref().map(|(codes, scales)| (codes, scales)).unzip();
                    let first = buffer("first_codes", DType::U8, &[numel], codes).await?;
                    if fresh {
                        first.clone().fill(127u8).await?;
                    }
                    Moments::Bnb8(Bnb8Moments {
                        first,
                        second: buffer("second_codes", DType::U8, &[numel], codes).await?,
                        first_scale: buffer("first_scale", DType::F32, &[count], scales).await?,
                        second_scale: buffer("second_scale", DType::F32, &[count], scales).await?,
                    })
                }
            };
            let master = if bindings[record_index].master.is_some() {
                let mut value = dense("master").await?;
                if fresh {
                    clumsy_tensor::no_grad(async {
                        value.set(&variable.tensor().detach().to_dtype(T::DTYPE).await?).await
                    })
                    .await?;
                }
                Some(value)
            } else {
                None
            };
            slots.push(Slot {
                variable: variable.clone(),
                shard,
                moments,
                master,
                record_index,
            });
        }
        let mut owners: Vec<_> = parameters.iter().map(|p| p.variable().tensor()).collect();
        for slot in &slots {
            for value in slot.owners().into_iter().skip(1) {
                ensure!(
                    !owners.iter().any(|old| old.shares_storage(value)),
                    "AdamW moments share parameter or moment storage"
                );
                owners.push(value);
            }
        }
        record.in_progress = false;
        variables.set_metadata(STATE, &record)?;
        Ok(Self {
            parameters,
            bindings,
            aliases,
            slots,
            variables,
            options,
            scalar: PhantomData,
        })
    }
    pub fn parameters(&self) -> &Parameters {
        &self.parameters
    }
    fn record(&self) -> Result<Record<T>> {
        let record = self
            .variables
            .get_metadata::<Record<T>>(STATE)?
            .context("missing AdamW host metadata")?;
        ensure!(
            record.options == self.options,
            "AdamW storage options differ from retained state owners"
        );
        record.validate(&self.bindings, &self.aliases)?;
        Ok(record)
    }
    pub(crate) fn record_key(&self) -> String {
        self.variables.path(STATE)
    }

    /// A mesh checkpoint has one AdamW record. Only the bindings, their counters
    /// and aliases are local. Keep the counters paired with their canonical names
    /// while merging; an index in one seat's record says nothing about another's.
    pub(crate) fn combined_record<'a>(records: impl IntoIterator<Item = &'a str>, version: u64) -> Result<Rc<str>> {
        let mut common = None;
        let mut bindings = BTreeMap::new();
        let mut aliases = crate::StateAliases::new();
        for text in records {
            let mut record: Record<T> = serde_json::from_str(text)?;
            record.validate(&record.parameters, &record.aliases)?;
            ensure!(
                record.step == version,
                "AdamW step {} differs from checkpoint version {version}",
                record.step
            );
            for (alias, name) in core::mem::take(&mut record.aliases) {
                ensure!(
                    aliases.entry(alias.clone()).or_insert_with(|| name.clone()) == &name,
                    "conflicting AdamW alias {alias}"
                );
            }
            for (binding, updates) in record.parameters.drain(..).zip(record.updates.drain(..)) {
                let name = binding.name.clone();
                let pair = (binding, updates);
                match bindings.entry(name.clone()) {
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert(pair);
                    }
                    std::collections::btree_map::Entry::Occupied(entry) => {
                        ensure!(entry.get() == &pair, "AdamW binding or update count differs for {name}");
                    }
                }
            }
            if let Some(first) = &common {
                ensure!(first == &record, "AdamW settings or controls differ between owners");
            } else {
                common = Some(record);
            }
        }
        let mut record = common.context("no AdamW record")?;
        for alias in aliases.keys() {
            ensure!(!bindings.contains_key(alias), "conflicting AdamW alias {alias}");
        }
        (record.parameters, record.updates) = bindings.into_values().unzip();
        record.aliases = aliases;
        Ok(serde_json::to_string(&record)?.into())
    }

    /// Resolve the saved selection against the model, not the requested optimizer
    /// subset: dropping a trained leaf must not silently drop its update history.
    pub(crate) fn local_record(text: &str, model: &[crate::StateInfo]) -> Result<Rc<str>> {
        let mut record: Record<T> = serde_json::from_str(text)?;
        record.validate(&record.parameters, &record.aliases)?;
        let here: std::collections::BTreeSet<_> = model.iter().map(|info| &info.name).collect();
        record.aliases.retain(|_, name| here.contains(name));
        (record.parameters, record.updates) = record
            .parameters
            .into_iter()
            .zip(record.updates)
            .filter(|(binding, _)| here.contains(&binding.name))
            .unzip();
        Ok(serde_json::to_string(&record)?.into())
    }

    pub(crate) fn accepts(&self, text: &str) -> Result<u64> {
        let record: Record<T> = serde_json::from_str(text)?;
        ensure!(
            record.options == self.options,
            "AdamW storage options differ from retained state owners"
        );
        record.validate(&self.bindings, &self.aliases)?;
        Ok(record.step)
    }
    pub fn config(&self) -> Result<AdamWConfig<T>> {
        Ok(self.record()?.config)
    }
    pub fn options(&self) -> Result<AdamWOptions> {
        Ok(self.record()?.options)
    }
    pub fn schedules(&self) -> Result<StepSchedules<T>> {
        Ok(self.record()?.schedules)
    }
    pub fn last_controls(&self) -> Result<Option<StepControls<T>>> {
        Ok(self.record()?.last_controls)
    }
    pub async fn next_controls(&self) -> Result<StepControls<T>> {
        self.record()?.next_controls().await
    }
    pub fn set_schedules(&mut self, schedules: StepSchedules<T>) -> Result<()> {
        reject_capture()?;
        let mut record = self.record()?;
        record.schedules = schedules;
        record.validate(&self.bindings, &self.aliases)?;
        self.variables.set_metadata(STATE, &record)
    }
    pub fn step_count(&self) -> Result<u64> {
        Ok(self.record()?.step)
    }
    pub fn parameter_update_count(&self, name: &str) -> Result<u64> {
        let name = self.parameters.get(name)?.name();
        let index = self
            .bindings
            .binary_search_by(|p| p.name.as_ref().cmp(name))
            .expect("retained canonical parameter");
        Ok(self.record()?.updates[index])
    }
    pub fn moments(&self, name: &str) -> Result<(&Tensor, &Tensor)> {
        let name = self.parameters.get(name)?.name();
        let slot = self
            .slots
            .iter()
            .find(|s| s.variable.name() == name)
            .context("excluded parameter has no AdamW moments")?;
        match &slot.moments {
            Moments::Dense { first, second } => Ok((first.as_tensor(), second.as_tensor())),
            Moments::Bnb8(_) => {
                anyhow::bail!("moments are encoded; use encoded_moments or decode explicitly")
            }
        }
    }
    pub fn encoded_moments(&self, name: &str) -> Result<&Bnb8Moments> {
        let name = self.parameters.get(name)?.name();
        let slot = self
            .slots
            .iter()
            .find(|s| s.variable.name() == name)
            .context("excluded parameter has no AdamW moments")?;
        match &slot.moments {
            Moments::Bnb8(value) => Ok(value),
            Moments::Dense { .. } => anyhow::bail!("moments are dense"),
        }
    }
    pub fn master_weight(&self, name: &str) -> Result<Option<&Tensor>> {
        let name = self.parameters.get(name)?.name();
        Ok(self
            .slots
            .iter()
            .find(|s| s.variable.name() == name)
            .context("excluded parameter has no AdamW state")?
            .master
            .as_ref()
            .map(TensorMut::as_tensor))
    }
    pub fn moment_format(&self, name: &str) -> Result<&MomentFormat> {
        let name = self.parameters.get(name)?.name();
        Ok(&self
            .bindings
            .iter()
            .find(|binding| binding.name.as_ref() == name)
            .expect("retained canonical parameter")
            .moment_format)
    }
    pub fn set_learning_rate(&mut self, learning_rate: T) -> Result<()> {
        reject_capture()?;
        let mut record = self.record()?;
        ensure!(
            record.schedules.learning_rate.is_none(),
            "learning rate is scheduled; replace or clear its schedule"
        );
        record.config.learning_rate = learning_rate;
        record.validate(&self.bindings, &self.aliases)?;
        self.variables.set_metadata(STATE, &record)
    }
    pub fn set_weight_decay(&mut self, weight_decay: T) -> Result<()> {
        reject_capture()?;
        let mut record = self.record()?;
        ensure!(
            record.schedules.weight_decay.is_none(),
            "weight decay is scheduled; replace or clear its schedule"
        );
        record.config.weight_decay = weight_decay;
        record.validate(&self.bindings, &self.aliases)?;
        self.variables.set_metadata(STATE, &record)
    }
    /// Look up gradients by the retained parameters' actual TensorIds. This does
    /// not clear GradStore; call reset explicitly between accumulation windows.
    pub async fn step(&mut self, gradients: &clumsy_tensor::GradStore) -> Result<usize> {
        gradients.check_valid()?;
        self.step_with(async |parameter| Ok(gradients.get(parameter.tensor())?.cloned()))
            .await
    }
    /// Supply gradients explicitly on the selected execution owner.
    /// The callback is called once for each active parameter during preflight.
    /// Shape/type/device/alias/borrow/count errors precede all parameter writes.
    /// Strided gradients are explicitly copied to dense temporary storage; dense
    /// gradients retain their existing backing. Returns parameters updated.
    pub async fn step_with(
        &mut self,
        mut gradient: impl AsyncFnMut(&NamedVar) -> Result<Option<Tensor>>,
    ) -> Result<usize> {
        if self.slots.is_empty() {
            return Ok(0);
        }
        reject_capture()?;
        let record = self.record()?;
        let mut incoming = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            incoming.push(gradient(&slot.variable).await?);
        }
        if incoming.iter().all(Option::is_none) {
            return Ok(0);
        }
        let controls = record.next_controls().await?;
        let mut batch = PreparedStep::new(record, controls, self.slots.len());
        for (position, value) in incoming.into_iter().enumerate() {
            if let Some(value) = value {
                batch.updates[position] = Some(self.prepare(&batch, position, &value).await?);
            }
        }
        self.commit(batch, None).await
    }

    pub(crate) fn check_shard(&self, name: &str, plan: &SemanticPlan, coord: MeshCoord, input: usize) -> Result<()> {
        let asked = plan
            .update_shard(input)
            .map(|label| crate::mesh::held(&label, coord))
            .transpose()?;
        let held = self
            .slots
            .binary_search_by(|slot| slot.variable.name().cmp(name))
            .ok()
            .and_then(|i| self.slots[i].shard.as_ref());
        ensure!(
            held.map(|(i, h)| (*i, h)) == asked.as_ref().map(|h| (input, h)),
            "optimizer and plan disagree about the update ranges of {name} at {coord}"
        );
        Ok(())
    }

    pub(crate) fn prepare_step(&self, controls: StepControls<T>) -> Result<PreparedStep<T>> {
        reject_capture()?;
        Ok(PreparedStep::new(self.record()?, controls, self.slots.len()))
    }

    pub(crate) async fn stage(
        &self,
        batch: &mut PreparedStep<T>,
        name: &str,
        gradient: &Tensor,
        remaining: &mut u64,
    ) -> Result<()> {
        let position = self
            .slots
            .binary_search_by(|slot| slot.variable.name().cmp(name))
            .ok()
            .context("no active AdamW slot for mesh parameter")?;
        let (value, update) = self.prepare(batch, position, gradient).await?;
        let gradient = batch.park(self.variables.device(), value, remaining).await?;
        batch.updates[position] = Some((gradient, update));
        Ok(())
    }

    pub(crate) fn missing(&self, batch: &PreparedStep<T>) -> Option<&str> {
        self.slots
            .iter()
            .zip(&batch.updates)
            .find(|(_, update)| update.is_none())
            .map(|(slot, _)| slot.variable.name())
    }

    async fn prepare(&self, batch: &PreparedStep<T>, position: usize, value: &Tensor) -> Result<(Tensor, Prepared<T>)> {
        let slot = &self.slots[position];
        let record = &batch.record;
        let controls = batch.controls;
        ensure!(
            self.bindings[slot.record_index]
                .gradient_dtype
                .is_none_or(|dtype| dtype == value.dtype()),
            "AdamW input gradient dtype differs from its declared policy"
        );
        let held = slot
            .shard
            .as_ref()
            .map_or_else(|| slot.variable.tensor().layout().dims().collect(), |(_, h)| h.dims());
        crate::store::validate(
            value,
            &crate::Request {
                name: slot.variable.name(),
                shape: &held,
                dtype: value.dtype(),
                device: self.variables.device(),
                role: crate::Role::Buffer,
                policy: None,
            },
        )
        .context("AdamW gradient")?;
        for target in &self.slots {
            ensure!(
                !target.owners().iter().any(|owner| owner.shares_storage(value)),
                "AdamW gradient aliases writable optimizer state"
            );
        }
        let index = slot.record_index;
        let count = record.updates[index]
            .checked_add(1)
            .context("AdamW parameter update count overflow")?;
        let mut config = record.config;
        config.learning_rate = controls.learning_rate;
        config.weight_decay = self.bindings[index].policy.decay.resolve_typed(controls.weight_decay)?;
        match &slot.moments {
            Moments::Dense { first, second } => {
                let update = AdamWUpdate::new(&config, count)?;
                let parameter = slot.variable.mutable();
                if slot.shard.is_some() {
                    let value = update.prepare_shard(&parameter, first, second, value).await?;
                    return Ok((value, Prepared::Dense(update)));
                }
                let value = clumsy_tensor::optim::prepare_gradient::<T>(slot.variable.tensor(), value).await?;
                if slot.master.is_some() {
                    clumsy_tensor::optim::validate_dense_state::<T>(&parameter, &[first, second], &value)?;
                }
                update.validate(slot.master.as_ref().unwrap_or(&parameter), first, second, &value)?;
                Ok((value, Prepared::Dense(update)))
            }
            Moments::Bnb8(moments) => {
                let value = clumsy_tensor::no_grad(async {
                    let value = if matches!(value.dtype(), DType::F32 | DType::BF16) {
                        value.detach()
                    } else {
                        value.detach().to_dtype(DType::F32).await?
                    };
                    value.contiguous().await
                })
                .await?;
                let update = Bnb8AdamWUpdate::new(&config, count)?;
                update.validate(&slot.variable.mutable(), slot.master.as_ref(), moments, &value)?;
                Ok((value, Prepared::Bnb8(update)))
            }
        }
    }

    // Even a seat with no updates advances its clock on a committed window.
    pub(crate) async fn commit(
        &mut self,
        batch: PreparedStep<T>,
        mesh: Option<(&World, &SemanticPlan, MeshCoord, u64)>,
    ) -> Result<usize> {
        reject_capture()?;
        ensure!(
            mesh.is_some() || self.slots.iter().all(|slot| slot.shard.is_none()),
            "sharded updates of replicated weights require a mesh Trainer"
        );
        let PreparedStep {
            mut record,
            controls,
            updates,
            spill,
        } = batch;
        ensure!(self.record()? == record, "AdamW state changed during step preparation");
        let mut count = 0;
        for (slot, update) in self.slots.iter().zip(&updates) {
            if update.is_some() {
                // Preflight checked the increment against this exact record.
                record.updates[slot.record_index] += 1;
                count += 1;
            }
        }
        record.step = record.step.checked_add(1).context("AdamW step count overflow")?;
        record.last_controls = Some(controls);
        record.in_progress = true;
        self.variables.set_metadata(STATE, &record)?;
        for (slot, update) in self.slots.iter_mut().zip(updates) {
            if let Some((gradient, update)) = update {
                let device = self.variables.device();
                let gradient = &if gradient.device() == device.as_ref() {
                    gradient
                } else if let Some(queue) = &spill {
                    queue.upload_value(&gradient, device).await?
                } else {
                    gradient.to_device(device).await?
                };
                match (update, &mut slot.moments) {
                    (Prepared::Dense(update), Moments::Dense { first, second }) => {
                        if let Some((input, _)) = slot.shard {
                            let (world, plan, coord, pass) = mesh.expect("checked before mutation");
                            let mut part = plan.pack_update(input, coord, slot.variable.tensor()).await?;
                            update.apply(&mut part, first, second, gradient).await?;
                            let whole = world.gather_update(pass, plan, coord, input, &part).await?;
                            slot.variable.mutable().set(&whole).await?;
                        } else if let Some(master) = &mut slot.master {
                            update.apply(master, first, second, gradient).await?;
                            clumsy_tensor::no_grad(async {
                                slot.variable
                                    .mutable()
                                    .set(&master.to_dtype(slot.variable.tensor().dtype()).await?)
                                    .await
                            })
                            .await?;
                        } else {
                            update
                                .apply(&mut slot.variable.mutable(), first, second, gradient)
                                .await?;
                        }
                    }
                    (Prepared::Bnb8(update), Moments::Bnb8(moments)) => {
                        update
                            .apply(&mut slot.variable.mutable(), slot.master.as_mut(), moments, gradient)
                            .await?
                    }
                    _ => unreachable!("prepared storage format"),
                }
            }
        }
        record.in_progress = false;
        self.variables.set_metadata(STATE, &record)?;
        Ok(count)
    }
}
fn moment(name: &str, suffix: &str) -> String {
    format!("parameters.{name}.{suffix}")
}
fn reject_capture() -> Result<()> {
    clumsy_tensor::capture::reject("optimizer state mutation")?;
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA"]
async fn spilled_view_leaves_room_for_an_exact_fit() -> Result<()> {
    let device = clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?;
    let model = crate::VarStore::new();
    for name in ["view", "small"] {
        model.insert_parameter(name, TensorMut::full(0f32, &[2], &device).await?)?;
    }
    let mut adam = AdamW::new_with_options(
        model.parameters(),
        AdamWConfig {
            beta1: 0f32,
            ..Default::default()
        },
        StepSchedules::default(),
        AdamWOptions {
            moments: MomentPolicy::Dense,
            ..Default::default()
        },
        VarBuilder::from_store(crate::VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    let mut step = adam.prepare_step(adam.next_controls().await?)?;
    let mut budget = 8;
    let view = Tensor::from_slice_on(&[1f32, 2., 3.], &[3], &device)
        .await?
        .narrow(0, 1, 2)?;
    adam.stage(&mut step, "view", &view, &mut budget).await?;
    assert_eq!(step.gradient_bytes(), GradientBytes { host: 8, gpu: 0 });
    let small = Tensor::from_slice_on(&[4f32, 5.], &[2], &device).await?;
    adam.stage(&mut step, "small", &small, &mut budget).await?;
    assert_eq!(step.gradient_bytes(), GradientBytes { host: 8, gpu: 8 });
    assert_eq!(adam.step_count()?, 0);
    assert_eq!(adam.commit(step, None).await?, 2);
    // With beta1 zero the first moment records the exact gradient applied.
    for (name, expected) in [("view", [2f32, 3.]), ("small", [4., 5.])] {
        let first = adam.moments(name)?.0.to_device(&Device::Cpu).await?;
        assert_eq!(first.as_slice::<f32>()?, expected);
    }
    Ok(())
}
