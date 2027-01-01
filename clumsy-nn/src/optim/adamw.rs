use super::*;
use crate::{
    Device,
    TransferLimits,
};

#[cfg(not(target_arch = "wasm32"))]
type Record<T> = state::Record<T, AdamWConfig<T>, Binding>;

binding! {
    first_moment: Option<Rc<str>>,
    second_moment: Option<Rc<str>>,
    moment_format: MomentFormat,
    first_scale: Option<Rc<str>>,
    second_scale: Option<Rc<str>>,
    master: Option<Rc<str>>,
}
enum Moments {
    Dense { first: TensorMut, second: TensorMut },
    Bnb8(Bnb8Moments),
}
pub(super) struct Plan {
    blocks: Option<(Held, Held)>,
    shard: Option<UpdateShard>,
}
pub(super) struct Buffers {
    shard: Option<UpdateShard>,
    moments: Moments,
    master: Option<TensorMut>,
}
pub(super) enum Prepared<T: OptimizerElement> {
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
    batch: state::Batch<T, AdamWConfig<T>, Binding, (Tensor, Prepared<T>)>,
    spill: Option<TransferQueue>,
}

impl<T: OptimizerElement> PreparedStep<T> {
    pub(crate) fn gradient_bytes(&self) -> GradientBytes {
        let mut bytes = GradientBytes::default();
        for (value, _) in self.batch.updates.iter().flatten() {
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
/// The default uses BNB8 moments for supported F32/BF16 parameters and dense
/// moments otherwise. A [held](crate::VarStore::declare_held) parameter must
/// keep each BNB8 block intact; use [`MomentPolicy::Dense`] for finer cuts.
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
pub struct AdamW<T = f32>(State<T, AdamWConfig<T>, Binding, Buffers>);
optimizer!(AdamW, AdamWConfig);
impl<T: OptimizerElement + Serialize + DeserializeOwned> AdamW<T> {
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
        State::new(parameters, config, schedules, variables, Some(options), None)
            .await
            .map(Self)
    }

    /// Build the local part of a mesh optimizer. A compute-only seat may own
    /// no updates: it keeps the schedule and committed step, but no moments.
    pub async fn for_seat(
        parameters: Parameters,
        config: AdamWConfig<T>,
        schedules: StepSchedules<T>,
        options: AdamWOptions,
        variables: VarBuilder,
    ) -> Result<Self> {
        State::new(
            parameters,
            config,
            schedules,
            variables,
            Some(options),
            Some(BTreeMap::new()),
        )
        .await
        .map(Self)
    }

    /// Build a seat's optimizer from the training row. A ZeRO-1 or ZeRO-2 weight stays
    /// in the model; only its update ranges get moments. Use [`MomentPolicy::Dense`]
    /// and [`MasterWeights::Parameter`] for these weights. Each cut needs an
    /// active updater. Step through [`crate::mesh::Trainer`] so that every
    /// replica receives the committed ranges.
    pub async fn for_mesh(
        parameters: Parameters,
        config: AdamWConfig<T>,
        schedules: StepSchedules<T>,
        options: AdamWOptions,
        variables: VarBuilder,
        plan: &SemanticPlan,
        coord: MeshCoord,
    ) -> Result<Self> {
        plan.mesh().check(coord)?;
        let mut shards = BTreeMap::new();
        for input in 0..plan.inputs() {
            if let Some(shard) = UpdateShard::local(plan, input, coord)? {
                let name = &*plan.binding(input).unwrap().name;
                ensure!(
                    parameters.get(name)?.options().enabled,
                    "no updater for {name} at {coord}"
                );
                shards.insert(name, shard);
            }
        }
        State::new(parameters, config, schedules, variables, Some(options), Some(shards))
            .await
            .map(Self)
    }

    pub fn options(&self) -> Result<AdamWOptions> {
        Ok(self.0.record()?.options.expect("validated AdamW options"))
    }
    pub fn moments(&self, name: &str) -> Result<(&Tensor, &Tensor)> {
        match &self.0.buffers(name)?.moments {
            Moments::Dense { first, second } => Ok((first.as_tensor(), second.as_tensor())),
            Moments::Bnb8(_) => {
                anyhow::bail!("moments are encoded; use encoded_moments or decode explicitly")
            }
        }
    }
    pub fn encoded_moments(&self, name: &str) -> Result<&Bnb8Moments> {
        match &self.0.buffers(name)?.moments {
            Moments::Bnb8(value) => Ok(value),
            Moments::Dense { .. } => anyhow::bail!("moments are dense"),
        }
    }
    pub fn master_weight(&self, name: &str) -> Result<Option<&Tensor>> {
        Ok(self.0.buffers(name)?.master.as_ref().map(TensorMut::as_tensor))
    }
    pub fn moment_format(&self, name: &str) -> Result<&MomentFormat> {
        Ok(&self.0.bindings[self.0.index(name)?].moment_format)
    }
}

// Only the mesh trainer prepares a step separately from committing it.
impl<T: OptimizerElement + Serialize + DeserializeOwned> AdamW<T> {
    pub(crate) fn check_shard(&self, name: &str, plan: &SemanticPlan, coord: MeshCoord, input: usize) -> Result<()> {
        let asked = UpdateShard::local(plan, input, coord)?;
        let held = self
            .0
            .position(name)
            .ok()
            .and_then(|i| self.0.slots[i].state.shard.as_ref());
        ensure!(
            held == asked.as_ref(),
            "optimizer and plan disagree about the update ranges or gradient of {name} at {coord}"
        );
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: OptimizerElement + Serialize + DeserializeOwned> AdamW<T> {
    pub(crate) fn record_key(&self) -> String {
        self.0.variables.path(AdamWConfig::<T>::KEY)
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
        self.0.validate(&record)?;
        Ok(record.step)
    }
}

impl<T: OptimizerElement + Serialize + DeserializeOwned> AdamW<T> {
    pub(crate) fn prepare_step(&self, controls: StepControls<T>) -> Result<PreparedStep<T>> {
        reject_capture()?;
        Ok(PreparedStep {
            batch: self.0.batch(self.0.record()?, controls),
            spill: None,
        })
    }

    pub(crate) fn admit<'a>(&self, name: &str, gradient: &'a Tensor) -> Result<state::Gradient<'a>> {
        // A mesh cotangent must also admit the window's finite scan, even on
        // a replica with no samples of its own.
        ensure!(
            gradients::scannable(gradient.dtype()),
            "a cotangent is an F32, an F64 or a BF16 tensor, got {:?}",
            gradient.dtype()
        );
        self.0.admit(self.0.position(name)?, gradient)
    }

    pub(crate) async fn stage(
        &self,
        step: &mut PreparedStep<T>,
        gradient: state::Gradient<'_>,
        remaining: &mut u64,
    ) -> Result<()> {
        let position = gradient.position;
        let (value, update) = self.0.prepare(&step.batch, gradient).await?;
        let gradient = step.park(self.0.variables.device(), value, remaining).await?;
        step.batch.updates[position] = Some((gradient, update));
        Ok(())
    }

    pub(crate) fn missing(&self, step: &PreparedStep<T>) -> Option<&str> {
        self.0
            .slots
            .iter()
            .zip(&step.batch.updates)
            .find(|(_, update)| update.is_none())
            .map(|(slot, _)| slot.variable.name())
    }

    pub(crate) async fn commit(&mut self, step: PreparedStep<T>, mesh: Option<state::MeshStep<'_>>) -> Result<usize> {
        self.0.commit(step.batch, step.spill.as_ref(), mesh).await
    }
}

impl<T: OptimizerElement + Serialize + DeserializeOwned> Algorithm<T> for AdamWConfig<T> {
    const KEY: &'static str = "adamw";
    const NAME: &'static str = "AdamW";
    const ID: &'static str = "clumsy.optim.adamw";
    const VERSION: u32 = 3;
    const SUFFIXES: &'static [&'static str] = &[
        "first_moment",
        "second_moment",
        "first_codes",
        "second_codes",
        "first_scale",
        "second_scale",
        "master",
    ];
    type Binding = Binding;
    type Plan = Plan;
    type Buffers = Buffers;
    type Update = (Tensor, Prepared<T>);
    controls!();

    fn default_options() -> Option<AdamWOptions> {
        Some(AdamWOptions::default())
    }

    fn bind(
        p: &crate::SelectedParameter,
        variables: &VarBuilder,
        options: Option<AdamWOptions>,
        shard: Option<UpdateShard>,
    ) -> Result<(Binding, Self::Plan)> {
        let options = options.expect("AdamW storage options");
        let variable = p.variable();
        let value = variable.tensor();
        let policy = p.resolved_policy();
        let bnb8_supported = value
            .format()
            .supports_optimizer_state(T::DTYPE, clumsy_tensor::OptimizerStateFormat::Bnb8);
        let moment_format = options.moments.resolve(variable, bnb8_supported);
        let encoded = matches!(moment_format, MomentFormat::Bnb8 { .. });
        ensure!(
            shard.is_none() || (!encoded && options.master_weights == MasterWeights::Parameter),
            "a replicated weight with a sharded update needs dense AdamW moments and no master copy"
        );
        // Validate cuts before publishing a record. Only the physical buffers
        // carry local ranges; every owner writes the same whole-value binding.
        let blocks = if policy.enabled && encoded {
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
        let (first, second) = if encoded {
            ("first_codes", "second_codes")
        } else {
            ("first_moment", "second_moment")
        };
        Ok((
            Binding {
                name: variable.shared_name(),
                shape: variable.whole_dims().into(),
                dtype: value.dtype(),
                gradient_dtype: p.resolved_gradient_dtype()?,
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
                policy,
            },
            Plan { blocks, shard },
        ))
    }

    async fn load(
        variable: &NamedVar,
        binding: &Binding,
        Plan { blocks, shard }: Self::Plan,
        variables: &VarBuilder,
        fresh: bool,
    ) -> Result<Buffers> {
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
        let held = shard.as_ref().map(|s| &s.held).or(variable.held());
        let shape = held.map_or_else(|| variable.tensor().layout().dims().collect(), Held::dims);
        let dense = |suffix| buffer(suffix, T::DTYPE, &shape, held);
        let moments = match &binding.moment_format {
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
        let master = if binding.master.is_some() {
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
        Ok(Buffers { shard, moments, master })
    }

    fn mesh_gradient(slot: &Slot<Buffers>) -> Option<&Tensor> {
        if slot.state.shard.as_ref()?.replicated_gradient {
            return Some(slot.variable.tensor());
        }
        let Moments::Dense { first, .. } = &slot.state.moments else {
            unreachable!("sharded updates require dense moments")
        };
        Some(first.as_tensor())
    }

    fn buffers(state: &Buffers) -> impl Iterator<Item = &Tensor> {
        let moments = match &state.moments {
            Moments::Dense { first, second } => [Some(first.as_tensor()), Some(second.as_tensor()), None, None],
            Moments::Bnb8(value) => value.components().map(Some),
        };
        moments
            .into_iter()
            .flatten()
            .chain(state.master.as_ref().map(TensorMut::as_tensor))
    }

    async fn prepare(&self, slot: &Slot<Buffers>, value: &Tensor, count: u64) -> Result<Self::Update> {
        match &slot.state.moments {
            Moments::Dense { first, second } => {
                let update = AdamWUpdate::new(self, count)?;
                let parameter = slot.variable.mutable();
                if slot.state.shard.is_some() {
                    let value = update.prepare_shard(&parameter, first, second, value).await?;
                    return Ok((value, Prepared::Dense(update)));
                }
                let value = clumsy_tensor::optim::prepare_gradient::<T>(slot.variable.tensor(), value).await?;
                if slot.state.master.is_some() {
                    clumsy_tensor::optim::validate_dense_state::<T>(&parameter, &[first, second], &value)?;
                }
                update.validate(slot.state.master.as_ref().unwrap_or(&parameter), first, second, &value)?;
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
                let update = Bnb8AdamWUpdate::new(self, count)?;
                update.validate(&slot.variable.mutable(), slot.state.master.as_ref(), moments, &value)?;
                Ok((value, Prepared::Bnb8(update)))
            }
        }
    }

    async fn apply(
        slot: &mut Slot<Buffers>,
        (gradient, update): Self::Update,
        spill: Option<&TransferQueue>,
        mesh: Option<state::MeshStep<'_>>,
    ) -> Result<()> {
        let device = slot.variable.tensor().device();
        let gradient = &if gradient.device() == device {
            gradient
        } else if let Some(queue) = spill {
            queue.upload_value(&gradient, &device.to_owned()).await?
        } else {
            gradient.to_device(&device.to_owned()).await?
        };
        match (update, &mut slot.state.moments) {
            (Prepared::Dense(update), Moments::Dense { first, second }) => {
                if let Some(UpdateShard { input, .. }) = slot.state.shard {
                    let (world, plan, coord, pass) = mesh.expect("checked before mutation");
                    let (mut part, local) = plan.pack_update(input, coord, slot.variable.tensor(), gradient).await?;
                    update.apply(&mut part, first, second, &local).await?;
                    let whole = world.gather_update(pass, plan, coord, input, &part).await?;
                    slot.variable.mutable().set(&whole).await?;
                } else if let Some(master) = &mut slot.state.master {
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
                    .apply(
                        &mut slot.variable.mutable(),
                        slot.state.master.as_mut(),
                        moments,
                        gradient,
                    )
                    .await?
            }
            _ => unreachable!("prepared storage format"),
        }
        Ok(())
    }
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
    adam.stage(&mut step, adam.admit("view", &view)?, &mut budget).await?;
    assert_eq!(step.gradient_bytes(), GradientBytes { host: 8, gpu: 0 });
    let small = Tensor::from_slice_on(&[4f32, 5.], &[2], &device).await?;
    adam.stage(&mut step, adam.admit("small", &small)?, &mut budget).await?;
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
