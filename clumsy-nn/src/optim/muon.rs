//! Muon's EMA and quintic iteration, adapted from Keller Jordan's implementation.
//! See THIRD_PARTY_NOTICES.md and licenses/Muon-MIT.txt for provenance/licensing.
use super::*;
use clumsy_tensor::optim::{
    OptimizerScalar,
    prepare_gradient,
    validate_dense_state,
};
const STATE: &str = "muon";

/// Working-precision Muon. Momentum, normalization and Newton-Schulz products
/// use T throughout; there is no implicit BF16 conversion. Normalization is
/// sqrt(sum(x*x)) + epsilon, followed by the original aspect-ratio scaling.
/// This defines a typed variant, not bit parity with upstream's BF16 iteration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MuonConfig<T = f32> {
    pub learning_rate: T,
    pub weight_decay: T,
    pub momentum: T,
    pub epsilon: T,
    pub nesterov: bool,
    pub ns_steps: u32,
    pub coefficients: [T; 3],
}
impl<T: OptimizerScalar> Default for MuonConfig<T> {
    fn default() -> Self {
        let ratio = |n, d| {
            T::from_u64(n)
                .and_then(|n| T::from_u64(d).and_then(|d| n.try_div(d)))
                .expect("Muon defaults are representable in optimizer arithmetic")
        };
        Self {
            learning_rate: ratio(2, 100),
            weight_decay: T::ZERO,
            momentum: ratio(95, 100),
            epsilon: ratio(1, 10_000_000),
            nesterov: true,
            ns_steps: 5,
            coefficients: [ratio(34445, 10000), T::ZERO - ratio(4775, 1000), ratio(20315, 10000)],
        }
    }
}
impl<T: OptimizerScalar> MuonConfig<T> {
    pub fn validate(&self) -> Result<()> {
        StepControls {
            learning_rate: self.learning_rate,
            weight_decay: self.weight_decay,
        }
        .validate()?;
        ensure!(
            self.momentum.finite() && self.momentum >= T::ZERO && self.momentum < T::ONE,
            "Muon momentum must be in [0,1)"
        );
        ensure!(
            self.epsilon.finite() && self.epsilon > T::ZERO,
            "Muon epsilon must be finite and positive"
        );
        ensure!(
            self.coefficients.iter().all(|value| value.finite()),
            "Muon polynomial coefficients must be finite"
        );
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    name: Rc<str>,
    shape: Vec<usize>,
    dtype: DType,
    gradient_dtype: Option<DType>,
    policy: ParameterPolicy,
    momentum: Option<Rc<str>>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record<T> {
    algorithm: String,
    version: u32,
    working_dtype: DType,
    config: MuonConfig<T>,
    schedules: StepSchedules<T>,
    step: u64,
    updates: Vec<u64>,
    last_controls: Option<StepControls<T>>,
    parameters: Vec<Binding>,
    aliases: crate::StateAliases,
    in_progress: bool,
}
impl<T: OptimizerElement + Serialize + DeserializeOwned> Record<T> {
    fn validate(&self, bindings: &[Binding], aliases: &crate::StateAliases) -> Result<()> {
        ensure!(
            self.algorithm == "clumsy.optim.muon.working" && self.version == 1 && self.working_dtype == T::DTYPE,
            "unsupported Muon state algorithm/version/working dtype"
        );
        ensure!(
            !self.in_progress,
            "Muon state contains an incomplete update or initialization; restore a complete checkpoint"
        );
        self.config.validate()?;
        self.schedules.validate()?;
        ensure!(
            self.last_controls.is_some() == (self.step != 0),
            "Muon effective-control history mismatch"
        );
        if let Some(value) = self.last_controls {
            value.validate()?;
        }
        ensure!(
            self.parameters == bindings && self.aliases == *aliases,
            "Muon parameter selection, policy or state binding mismatch"
        );
        ensure!(
            self.updates.len() == bindings.len(),
            "Muon update counter count mismatch"
        );
        for (binding, &updates) in bindings.iter().zip(&self.updates) {
            ensure!(
                updates <= self.step && (binding.policy.enabled || updates == 0),
                "invalid Muon update count for {}",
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
    momentum: TensorMut,
    record_index: usize,
}
/// Selects only parameters explicitly declared DenseMatrix in ParameterPolicy.
/// Standard geometry (including embeddings/heads) is left for another optimizer.
/// Missing gradients skip momentum and decay. Empty matrices with a present
/// gradient count as an update without evaluating an undefined aspect ratio.
/// Named state and scheduled controls resume into retained owners as in AdamW.
pub struct Muon<T = f32> {
    parameters: Parameters,
    bindings: Vec<Binding>,
    aliases: crate::StateAliases,
    slots: Vec<Slot>,
    variables: VarBuilder,
    scalar: PhantomData<T>,
}
impl Muon<f32> {
    pub async fn new(parameters: Parameters, config: MuonConfig, variables: VarBuilder) -> Result<Self> {
        Self::new_typed(parameters, config, variables).await
    }
}
impl<T: OptimizerElement + Serialize + DeserializeOwned> Muon<T> {
    pub async fn new_typed(parameters: Parameters, config: MuonConfig<T>, variables: VarBuilder) -> Result<Self> {
        Self::new_scheduled(parameters, config, StepSchedules::default(), variables).await
    }
    pub async fn new_scheduled(
        parameters: Parameters,
        config: MuonConfig<T>,
        schedules: StepSchedules<T>,
        variables: VarBuilder,
    ) -> Result<Self> {
        reject_capture()?;
        config.validate()?;
        schedules.validate()?;
        parameters.validate()?;
        let supplied_owners: Vec<_> = parameters.iter().map(|p| p.variable().tensor().clone()).collect();
        let parameters =
            parameters.select(|p| p.resolved_policy().geometry == crate::ParameterGeometry::DenseMatrix)?;
        ensure!(
            parameters.active_len() != 0,
            "Muon requires an active DenseMatrix parameter selection"
        );
        ensure!(
            variables.dtype() == T::DTYPE,
            "Muon state builder must match working dtype {:?}",
            T::DTYPE
        );
        let mut selected: Vec<_> = parameters.iter().collect();
        selected.sort_by(|a, b| a.name().cmp(b.name()));
        let mut bindings = Vec::with_capacity(selected.len());
        for p in &selected {
            let value = p.variable().tensor();
            // The update is a function of the whole matrix: that of a part is another update.
            ensure!(
                !p.variable().held().is_some_and(crate::Held::is_cut),
                "Muon parameter {} holds a part of a larger value, and Muon updates a whole matrix",
                p.name()
            );
            let policy = p.resolved_policy();
            if policy.enabled {
                ensure!(
                    value.format().supports_optimizer_dtype(T::DTYPE),
                    "Muon parameter {} has an incompatible working dtype",
                    p.name()
                );
                ensure!(
                    value.device().same_device(&variables.device().as_ref()),
                    "Muon execution owner mismatch for {}",
                    p.name()
                );
                let mut resolved = config;
                resolved.weight_decay = policy.decay.resolve_typed(config.weight_decay)?;
                resolved.validate()?;
            }
            let momentum = policy
                .enabled
                .then(|| variables.resolve(&moment(p.name(), "momentum")))
                .transpose()?;
            bindings.push(Binding {
                name: p.variable().shared_name(),
                shape: value.layout().dims().collect(),
                dtype: value.dtype(),
                gradient_dtype: p.resolved_gradient_dtype()?,
                policy,
                momentum,
            });
        }
        let aliases = parameters.aliases();
        let existing = variables.get_metadata::<Record<T>>(STATE)?;
        let fresh = existing.is_none();
        let mut record = if let Some(record) = existing {
            record.validate(&bindings, &aliases)?;
            ensure!(
                serde_json::to_string(&record.config)? == serde_json::to_string(&config)?,
                "Muon configuration differs from saved state"
            );
            ensure!(
                serde_json::to_string(&record.schedules)? == serde_json::to_string(&schedules)?,
                "Muon schedules differ from saved state"
            );
            record
        } else {
            ensure!(
                variables.allows_initialization(),
                "strict Muon loading requires host metadata"
            );
            for binding in bindings.iter().filter(|b| b.policy.enabled) {
                ensure!(
                    !variables.contains(&moment(&binding.name, "momentum"))?,
                    "partial Muon state exists for {}",
                    binding.name
                );
            }
            Record {
                algorithm: "clumsy.optim.muon.working".into(),
                version: 1,
                working_dtype: T::DTYPE,
                config,
                schedules,
                step: 0,
                updates: vec![0; bindings.len()],
                last_controls: None,
                parameters: bindings.clone(),
                aliases: aliases.clone(),
                in_progress: true,
            }
        };
        variables.set_metadata(STATE, &record)?;
        let mut slots = Vec::with_capacity(parameters.active_len());
        for (record_index, p) in selected.iter().enumerate().filter(|(_, p)| p.options().enabled) {
            let momentum = variables
                .request_buffer_mut(
                    &bindings[record_index].shape,
                    &moment(p.name(), "momentum"),
                    fresh.then_some(Init::Zeros),
                )
                .await?;
            slots.push(Slot {
                variable: p.variable().clone(),
                momentum,
                record_index,
            });
        }
        let mut owners: Vec<_> = supplied_owners.iter().collect();
        for slot in &slots {
            ensure!(
                !owners.iter().any(|old| old.shares_storage(&slot.momentum)),
                "Muon momentum aliases writable state"
            );
            owners.push(slot.momentum.as_tensor());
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
            .context("missing Muon host metadata")?;
        record.validate(&self.bindings, &self.aliases)?;
        Ok(record)
    }
    pub fn parameters(&self) -> &Parameters {
        &self.parameters
    }
    pub fn config(&self) -> Result<MuonConfig<T>> {
        Ok(self.record()?.config)
    }
    pub fn schedules(&self) -> Result<StepSchedules<T>> {
        Ok(self.record()?.schedules)
    }
    pub fn last_controls(&self) -> Result<Option<StepControls<T>>> {
        Ok(self.record()?.last_controls)
    }
    pub fn step_count(&self) -> Result<u64> {
        Ok(self.record()?.step)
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
    pub fn parameter_update_count(&self, name: &str) -> Result<u64> {
        let name = self.parameters.get(name)?.name();
        let index = self
            .bindings
            .binary_search_by(|p| p.name.as_ref().cmp(name))
            .expect("retained canonical parameter");
        Ok(self.record()?.updates[index])
    }
    pub fn momentum(&self, name: &str) -> Result<&Tensor> {
        let name = self.parameters.get(name)?.name();
        Ok(self
            .slots
            .iter()
            .find(|s| s.variable.name() == name)
            .context("excluded parameter has no Muon momentum")?
            .momentum
            .as_tensor())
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
        for (slot, gradient) in self.slots.iter().zip(incoming) {
            let next = if let Some(gradient) = gradient {
                let index = slot.record_index;
                ensure!(
                    self.bindings[index]
                        .gradient_dtype
                        .is_none_or(|dtype| dtype == gradient.dtype()),
                    "Muon input gradient dtype differs from its declared policy"
                );
                for target in &self.slots {
                    ensure!(
                        ![target.variable.tensor(), target.momentum.as_tensor()]
                            .iter()
                            .any(|owner| owner.shares_storage(&gradient)),
                        "Muon gradient aliases writable optimizer state"
                    );
                }
                let gradient = prepare_gradient::<T>(slot.variable.tensor(), &gradient).await?;
                validate_dense_state::<T>(&slot.variable.mutable(), &[&slot.momentum], &gradient)?;
                record.updates[index] = record.updates[index]
                    .checked_add(1)
                    .context("Muon parameter update count overflow")?;
                let mut config = record.config;
                config.learning_rate = controls.learning_rate;
                config.weight_decay = self.bindings[index].policy.decay.resolve_typed(controls.weight_decay)?;
                config.validate()?;
                Some(clumsy_tensor::no_grad(prepare(slot, &gradient, &config)).await?)
            } else {
                None
            };
            prepared.push(next);
        }
        record.step = record.step.checked_add(1).context("Muon step count overflow")?;
        record.last_controls = Some(controls);
        record.in_progress = true;
        self.variables.set_metadata(STATE, &record)?;
        let mut count = 0;
        for (slot, value) in self.slots.iter_mut().zip(prepared) {
            if let Some((momentum, parameter)) = value {
                slot.momentum.set(&momentum).await?;
                slot.variable.mutable().set(&parameter).await?;
                count += 1;
            }
        }
        record.in_progress = false;
        self.variables.set_metadata(STATE, &record)?;
        Ok(count)
    }
}
async fn prepare<T: OptimizerElement>(slot: &Slot, gradient: &Tensor, c: &MuonConfig<T>) -> Result<(Tensor, Tensor)> {
    let next = slot
        .momentum
        .add(
            &gradient
                .sub(&slot.momentum)
                .await?
                .mul_scalar(T::ONE.try_sub(c.momentum)?)
                .await?,
        )
        .await?;
    let parameter = slot.variable.tensor();
    if parameter.numel() == 0 {
        return Ok((next, parameter.detach()));
    }
    let shape: Vec<_> = parameter.layout().dims().collect();
    let transpose = shape[0] > shape[1];
    let mut x = if c.nesterov {
        gradient
            .add(&next.sub(gradient).await?.mul_scalar(c.momentum).await?)
            .await?
    } else {
        next.clone()
    };
    if transpose {
        x = x.permute(&[1, 0])?;
    }
    x = x
        .div(
            &x.mul(&x)
                .await?
                .sum(.., false)
                .await?
                .sqrt()
                .await?
                .add_scalar(c.epsilon)
                .await?,
        )
        .await?;
    // Quintic computation strategy credited upstream to @jxbz, @leloykun and
    // @YouJiacheng. This rank-two path does not import the batched implementation.
    let [a, b, c2] = c.coefficients;
    for _ in 0..c.ns_steps {
        let gram = x.matmul(&x.permute(&[1, 0])?, None).await?;
        let polynomial = gram
            .mul_scalar(b)
            .await?
            .add(&gram.mul_scalar(c2).await?.matmul(&gram, None).await?)
            .await?;
        x = x.mul_scalar(a).await?.add(&polynomial.matmul(&x, None).await?).await?;
    }
    if transpose {
        x = x.permute(&[1, 0])?;
    }
    let scale = if transpose {
        T::from_u64(shape[0].try_into()?)?
            .try_div(T::from_u64(shape[1].try_into()?)?)?
            .try_sqrt()?
    } else {
        T::ONE
    };
    let decay = T::ONE.try_sub(c.learning_rate.try_mul(c.weight_decay)?)?;
    let parameter = parameter
        .to_dtype(T::DTYPE)
        .await?
        .mul_scalar(decay)
        .await?
        .sub(&x.mul_scalar(scale).await?.mul_scalar(c.learning_rate).await?)
        .await?
        .to_dtype(parameter.dtype())
        .await?;
    Ok((next, parameter))
}
