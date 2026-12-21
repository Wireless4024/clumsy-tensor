use super::*;
use clumsy_tensor::optim::SgdUpdate;
const STATE: &str = "sgd";
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    name: Rc<str>,
    shape: Vec<usize>,
    dtype: DType,
    gradient_dtype: Option<DType>,
    policy: ParameterPolicy,
    velocity: Option<Rc<str>>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record<T> {
    algorithm: String,
    version: u32,
    working_dtype: DType,
    config: SgdConfig<T>,
    step: u64,
    updates: Vec<u64>,
    schedules: StepSchedules<T>,
    last_controls: Option<StepControls<T>>,
    parameters: Vec<Binding>,
    aliases: crate::StateAliases,
    in_progress: bool,
}
impl<T: OptimizerElement + Serialize + DeserializeOwned> Record<T> {
    fn validate(&self, bindings: &[Binding], aliases: &crate::StateAliases) -> Result<()> {
        ensure!(
            self.algorithm == "clumsy.optim.sgd" && self.version == 2 && self.working_dtype == T::DTYPE,
            "unsupported SGD state algorithm/version/working dtype"
        );
        ensure!(
            !self.in_progress,
            "SGD state contains an incomplete update or initialization; restore a complete checkpoint"
        );
        self.config.validate()?;
        self.schedules.validate()?;
        ensure!(
            self.last_controls.is_some() == (self.step != 0),
            "SGD effective-control history mismatch"
        );
        if let Some(value) = self.last_controls {
            value.validate()?;
        }
        ensure!(
            self.parameters == bindings && self.aliases == *aliases,
            "SGD parameter selection, policy or state binding mismatch"
        );
        ensure!(
            self.updates.len() == bindings.len(),
            "SGD update counter count mismatch"
        );
        for (binding, &updates) in bindings.iter().zip(&self.updates) {
            ensure!(
                updates <= self.step && (binding.policy.enabled || updates == 0),
                "invalid SGD update count for {}",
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
struct Slot {
    variable: NamedVar,
    velocity: TensorMut,
    record_index: usize,
}
/// Momentum SGD with coupled weight decay, exact typed configuration, and named
/// velocity buffers. Missing gradients skip all state and decay; present zeros
/// update normally. State/counters restore into retained owners just as in AdamW.
/// Momentum zero is ordinary SGD; dampening and Nesterov are not part of this API.
pub struct Sgd<T = f32> {
    parameters: Parameters,
    bindings: Vec<Binding>,
    aliases: crate::StateAliases,
    slots: Vec<Slot>,
    variables: VarBuilder,
    scalar: PhantomData<T>,
}
impl Sgd<f32> {
    pub async fn new(parameters: Parameters, config: SgdConfig, variables: VarBuilder) -> Result<Self> {
        Self::new_typed(parameters, config, variables).await
    }
}
impl<T: OptimizerElement + Serialize + DeserializeOwned> Sgd<T> {
    pub async fn new_typed(parameters: Parameters, config: SgdConfig<T>, variables: VarBuilder) -> Result<Self> {
        Self::new_scheduled(parameters, config, StepSchedules::default(), variables).await
    }
    pub async fn new_scheduled(
        parameters: Parameters,
        config: SgdConfig<T>,
        schedules: StepSchedules<T>,
        variables: VarBuilder,
    ) -> Result<Self> {
        reject_capture()?;
        config.validate()?;
        schedules.validate()?;
        parameters.validate()?;
        ensure!(
            parameters.active_len() != 0,
            "SGD requires a nonempty active parameter selection"
        );
        ensure!(
            variables.dtype() == T::DTYPE,
            "SGD state builder must match working dtype {:?}",
            T::DTYPE
        );
        let mut selected: Vec<_> = parameters.iter().collect();
        selected.sort_by(|a, b| a.name().cmp(b.name()));
        let mut bindings = Vec::with_capacity(selected.len());
        for p in &selected {
            let value = p.variable().tensor();
            // The record keeps the dims of the tensor, which is the whole value everywhere else.
            ensure!(
                !p.variable().held().is_some_and(crate::Held::is_cut),
                "SGD parameter {} holds a part of a larger value, which SGD is not offered for",
                p.name()
            );
            let policy = p.resolved_policy();
            if policy.enabled {
                ensure!(
                    value.format().supports_optimizer_dtype(T::DTYPE),
                    "SGD parameter {} has an incompatible working dtype",
                    p.name()
                );
                ensure!(
                    value.device().same_device(&variables.device().as_ref()),
                    "SGD execution owner mismatch for {}",
                    p.name()
                );
            }
            if policy.enabled {
                let mut resolved = config;
                resolved.weight_decay = policy.decay.resolve_typed(config.weight_decay)?;
                resolved.validate()?;
            }
            let velocity = policy
                .enabled
                .then(|| variables.resolve(&moment(p.name(), "velocity")))
                .transpose()?;
            bindings.push(Binding {
                name: p.variable().shared_name(),
                shape: value.layout().dims().collect(),
                dtype: value.dtype(),
                gradient_dtype: p.resolved_gradient_dtype()?,
                policy,
                velocity,
            });
        }
        let aliases = parameters.aliases();
        let existing = variables.get_metadata::<Record<T>>(STATE)?;
        let fresh = existing.is_none();
        let mut record = if let Some(record) = existing {
            record.validate(&bindings, &aliases)?;
            ensure!(
                serde_json::to_string(&record.config)? == serde_json::to_string(&config)?,
                "SGD configuration differs from saved state"
            );
            ensure!(
                serde_json::to_string(&record.schedules)? == serde_json::to_string(&schedules)?,
                "SGD schedules differ from saved state"
            );
            record
        } else {
            ensure!(
                variables.allows_initialization(),
                "strict SGD loading requires host metadata"
            );
            for binding in bindings.iter().filter(|b| b.policy.enabled) {
                ensure!(
                    !variables.contains(&moment(&binding.name, "velocity"))?,
                    "partial SGD state exists for {}",
                    binding.name
                );
            }
            Record {
                algorithm: "clumsy.optim.sgd".into(),
                version: 2,
                working_dtype: T::DTYPE,
                config,
                schedules,
                last_controls: None,
                step: 0,
                updates: vec![0; bindings.len()],
                parameters: bindings.clone(),
                aliases: aliases.clone(),
                in_progress: true,
            }
        };
        variables.set_metadata(STATE, &record)?;
        let mut slots = Vec::with_capacity(parameters.active_len());
        for (record_index, p) in selected.iter().enumerate().filter(|(_, p)| p.options().enabled) {
            let velocity = variables
                .request_buffer_mut(
                    &bindings[record_index].shape,
                    &moment(p.name(), "velocity"),
                    fresh.then_some(Init::Zeros),
                )
                .await?;
            slots.push(Slot {
                variable: p.variable().clone(),
                velocity,
                record_index,
            });
        }
        let mut owners: Vec<_> = parameters.iter().map(|p| p.variable().tensor()).collect();
        for slot in &slots {
            ensure!(
                !owners.iter().any(|old| old.shares_storage(&slot.velocity)),
                "SGD velocity shares parameter or velocity storage"
            );
            owners.push(slot.velocity.as_tensor());
        }
        record.in_progress = false;
        variables.set_metadata(STATE, &record)?;
        Ok(Self {
            parameters,
            bindings,
            aliases,
            slots,
            variables,
            scalar: PhantomData,
        })
    }
    fn record(&self) -> Result<Record<T>> {
        let record = self
            .variables
            .get_metadata::<Record<T>>(STATE)?
            .context("missing SGD host metadata")?;
        record.validate(&self.bindings, &self.aliases)?;
        Ok(record)
    }
    pub fn parameters(&self) -> &Parameters {
        &self.parameters
    }
    pub fn config(&self) -> Result<SgdConfig<T>> {
        Ok(self.record()?.config)
    }
    pub fn schedules(&self) -> Result<StepSchedules<T>> {
        Ok(self.record()?.schedules)
    }
    pub fn last_controls(&self) -> Result<Option<StepControls<T>>> {
        Ok(self.record()?.last_controls)
    }
    pub async fn next_controls(&self) -> Result<StepControls<T>> {
        let record = self.record()?;
        record
            .schedules
            .value_at(
                StepControls {
                    learning_rate: record.config.learning_rate,
                    weight_decay: record.config.weight_decay,
                },
                record.step,
            )
            .await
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
    pub fn velocity(&self, name: &str) -> Result<&Tensor> {
        let name = self.parameters.get(name)?.name();
        Ok(self
            .slots
            .iter()
            .find(|s| s.variable.name() == name)
            .context("excluded parameter has no SGD velocity")?
            .velocity
            .as_tensor())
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
    pub async fn step(&mut self, gradients: &clumsy_tensor::GradStore) -> Result<usize> {
        gradients.check_valid()?;
        self.step_with(async |parameter| Ok(gradients.get(parameter.tensor())?.cloned()))
            .await
    }
    pub async fn step_with(
        &mut self,
        mut gradient: impl AsyncFnMut(&NamedVar) -> Result<Option<Tensor>>,
    ) -> Result<usize> {
        reject_capture()?;
        let mut record = self.record()?;
        let mut incoming = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            incoming.push(gradient(&slot.variable).await?);
        }
        if incoming.iter().all(Option::is_none) {
            return Ok(0);
        }
        let controls = record
            .schedules
            .value_at(
                StepControls {
                    learning_rate: record.config.learning_rate,
                    weight_decay: record.config.weight_decay,
                },
                record.step,
            )
            .await?;
        let mut prepared = Vec::with_capacity(self.slots.len());
        for (slot, value) in self.slots.iter().zip(incoming) {
            let entry = if let Some(value) = value {
                let index = slot.record_index;
                ensure!(
                    self.bindings[index]
                        .gradient_dtype
                        .is_none_or(|dtype| dtype == value.dtype()),
                    "SGD input gradient dtype differs from its declared policy"
                );
                crate::store::validate(
                    &value,
                    &crate::Request {
                        name: slot.variable.name(),
                        shape: &self.bindings[index].shape,
                        dtype: value.dtype(),
                        device: self.variables.device(),
                        role: crate::Role::Buffer,
                        policy: None,
                    },
                )
                .context("SGD gradient")?;
                for target in &self.slots {
                    ensure!(
                        ![target.variable.tensor(), target.velocity.as_tensor()]
                            .iter()
                            .any(|owner| owner.shares_storage(&value)),
                        "SGD gradient aliases writable optimizer state"
                    );
                }
                let value = clumsy_tensor::optim::prepare_gradient::<T>(slot.variable.tensor(), &value).await?;
                record.updates[index] = record.updates[index]
                    .checked_add(1)
                    .context("SGD parameter update count overflow")?;
                let mut config = record.config;
                config.learning_rate = controls.learning_rate;
                config.weight_decay = self.bindings[index].policy.decay.resolve_typed(controls.weight_decay)?;
                let update = SgdUpdate::new(&config)?;
                update.validate(&slot.variable.mutable(), &slot.velocity, &value)?;
                Some((value, update))
            } else {
                None
            };
            prepared.push(entry);
        }
        let count = prepared.iter().filter(|value| value.is_some()).count();
        if count == 0 {
            return Ok(0);
        }
        record.step = record.step.checked_add(1).context("SGD step count overflow")?;
        record.last_controls = Some(controls);
        record.in_progress = true;
        self.variables.set_metadata(STATE, &record)?;
        for (slot, value) in self.slots.iter_mut().zip(prepared) {
            if let Some((gradient, update)) = value {
                update
                    .apply(&mut slot.variable.mutable(), &mut slot.velocity, &gradient)
                    .await?;
            }
        }
        record.in_progress = false;
        self.variables.set_metadata(STATE, &record)?;
        Ok(count)
    }
}
