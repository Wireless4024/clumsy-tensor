//! The serialized selection includes excluded parameters. Only active ones own slots.
use super::*;

pub(super) type MeshStep<'a> = (&'a World, &'a SemanticPlan, MeshCoord, u64);

// Placement belongs to this seat and row, not the portable optimizer record.
#[derive(PartialEq)]
pub(super) struct UpdateShard {
    pub input: usize,
    pub held: Held,
    pub replicated_gradient: bool,
}

impl UpdateShard {
    pub fn local(plan: &SemanticPlan, input: usize, coord: MeshCoord) -> Result<Option<Self>> {
        let Some(label) = plan.update_shard(input).filter(|label| label.layout.holds(coord)) else {
            return Ok(None);
        };
        Ok(Some(Self {
            input,
            held: crate::mesh::held(&label, coord)?,
            replicated_gradient: matches!(
                plan.binding(input).unwrap().gradient,
                GradientPlacement::Replicated { .. }
            ),
        }))
    }
}

pub(super) struct Slot<S> {
    pub variable: NamedVar,
    pub state: S,
    index: usize,
}

pub(super) trait Binding: Clone + PartialEq + Serialize + DeserializeOwned {
    fn name(&self) -> &str;
    fn policy(&self) -> &ParameterPolicy;
    fn gradient_dtype(&self) -> Option<DType>;
}

pub(super) trait Algorithm<T: OptimizerElement>: Copy + PartialEq + Serialize + DeserializeOwned {
    const NAME: &'static str;
    const KEY: &'static str;
    const ID: &'static str;
    const VERSION: u32;
    const SUFFIXES: &'static [&'static str];
    type Binding: Binding;
    type Plan;
    type Buffers;
    type Update;

    fn controls(&self) -> StepControls<T>;
    fn configured(self, controls: StepControls<T>) -> Result<Self>;
    fn default_options() -> Option<AdamWOptions> {
        None
    }
    fn select(_: &Parameters) -> Result<Option<Parameters>> {
        Ok(None)
    }
    fn bind(
        parameter: &crate::SelectedParameter,
        variables: &VarBuilder,
        options: Option<AdamWOptions>,
        shard: Option<UpdateShard>,
    ) -> Result<(Self::Binding, Self::Plan)>;
    async fn load(
        variable: &NamedVar,
        binding: &Self::Binding,
        plan: Self::Plan,
        variables: &VarBuilder,
        fresh: bool,
    ) -> Result<Self::Buffers>;
    fn buffers(state: &Self::Buffers) -> impl Iterator<Item = &Tensor>;
    /// Shape witness for a gradient whose update needs a mesh exchange.
    fn mesh_gradient(_: &Slot<Self::Buffers>) -> Option<&Tensor> {
        None
    }
    async fn prepare(&self, slot: &Slot<Self::Buffers>, value: &Tensor, count: u64) -> Result<Self::Update>;
    async fn apply(
        slot: &mut Slot<Self::Buffers>,
        update: Self::Update,
        spill: Option<&TransferQueue>,
        mesh: Option<MeshStep<'_>>,
    ) -> Result<()>;
}

// AdamW requires a real options object. The other records have no such field,
// not even a null one. Keep strict decoding without flattening the wire schema.
fn options<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<AdamWOptions>, D::Error> {
    AdamWOptions::deserialize(d).map(Some)
}

#[derive(PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Record<T, C, B> {
    algorithm: Box<str>,
    version: u32,
    working_dtype: DType,
    pub config: C,
    pub schedules: StepSchedules<T>,
    pub last_controls: Option<StepControls<T>>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "options")]
    pub options: Option<AdamWOptions>,
    pub step: u64,
    pub updates: Vec<u64>,
    pub parameters: Vec<B>,
    pub aliases: crate::StateAliases,
    in_progress: bool,
}

impl<T, C, B> Record<T, C, B>
where
    T: OptimizerElement + Serialize + DeserializeOwned,
    B: Binding,
    C: Algorithm<T, Binding = B>,
{
    pub fn next_controls(&self) -> impl Future<Output = Result<StepControls<T>>> {
        self.schedules.value_at(self.config.controls(), self.step)
    }

    pub fn validate(&self, parameters: &[B], aliases: &crate::StateAliases) -> Result<()> {
        let name = C::NAME;
        ensure!(
            &*self.algorithm == C::ID && self.version == C::VERSION && self.working_dtype == T::DTYPE,
            "unsupported {name} state algorithm/version/working dtype"
        );
        ensure!(
            self.options.is_some() == C::default_options().is_some(),
            "invalid {name} storage options"
        );
        ensure!(
            !self.in_progress,
            "{name} state contains an incomplete update or initialization; restore a complete checkpoint"
        );
        self.config.configured(self.config.controls())?;
        self.schedules.validate()?;
        ensure!(
            self.last_controls.is_some() == (self.step != 0),
            "{name} effective-control history mismatch"
        );
        if let Some(value) = self.last_controls {
            value.validate()?;
        }
        ensure!(
            self.parameters == parameters && self.aliases == *aliases,
            "{name} parameter selection, policy or state binding mismatch"
        );
        ensure!(
            self.updates.len() == parameters.len(),
            "{name} update counter count mismatch"
        );
        for (binding, &updates) in parameters.iter().zip(&self.updates) {
            ensure!(
                updates <= self.step && (binding.policy().enabled || updates == 0),
                "invalid {name} update count for {}",
                binding.name()
            );
            if binding.policy().enabled {
                configured(self.config, self.config.controls(), binding.policy())?;
            }
        }
        Ok(())
    }
}

fn configured<T, C>(config: C, mut controls: StepControls<T>, policy: &ParameterPolicy) -> Result<C>
where
    T: OptimizerElement + DeserializeOwned,
    C: Algorithm<T>,
{
    controls.weight_decay = policy.decay.resolve_typed(controls.weight_decay)?;
    config.configured(controls)
}

pub(super) struct State<T, C, B, S> {
    pub parameters: Parameters,
    pub bindings: Box<[B]>,
    aliases: crate::StateAliases,
    pub slots: Box<[Slot<S>]>,
    pub variables: VarBuilder,
    options: Option<AdamWOptions>,
    marker: PhantomData<(T, C)>,
}

pub(super) struct Batch<T, C, B, U> {
    record: Record<T, C, B>,
    controls: StepControls<T>,
    pub updates: Box<[Option<U>]>,
}

pub(crate) struct Gradient<'a> {
    pub(super) position: usize,
    value: &'a Tensor,
}

impl<T, C, B, S> State<T, C, B, S>
where
    T: OptimizerElement + Serialize + DeserializeOwned,
    B: Binding,
    C: Algorithm<T, Binding = B, Buffers = S>,
{
    pub async fn new(
        parameters: Parameters,
        config: C,
        schedules: StepSchedules<T>,
        variables: VarBuilder,
        requested: Option<AdamWOptions>,
        // A seat may have no updates, or own cuts of otherwise replicated parameters.
        mut seat: Option<BTreeMap<&str, UpdateShard>>,
    ) -> Result<Self> {
        let name = C::NAME;
        reject_capture()?;
        config.configured(config.controls())?;
        schedules.validate()?;
        parameters.validate()?;
        // Even parameters left to a different optimizer must not alias a new buffer.
        let selection = C::select(&parameters)?;
        let retained = selection.as_ref().unwrap_or(&parameters);
        ensure!(
            seat.is_some() || retained.active_len() != 0,
            "{name} requires a nonempty active parameter selection"
        );
        ensure!(
            variables.dtype() == T::DTYPE,
            "{name} state builder must match working dtype {:?}",
            T::DTYPE
        );
        let existing = variables.get_metadata::<Record<T, C, B>>(C::KEY)?;
        let options = requested
            .or_else(|| existing.as_ref().and_then(|r| r.options))
            .or_else(C::default_options);
        let mut selected: Vec<_> = retained.iter().collect();
        selected.sort_by(|a, b| a.name().cmp(b.name()));
        let mut bindings = Vec::with_capacity(selected.len());
        let mut active = Vec::with_capacity(retained.active_len());
        for p in selected {
            let shard = seat.as_mut().and_then(|shards| shards.remove(p.name()));
            let (binding, plan) = C::bind(p, &variables, options, shard)?;
            if binding.policy().enabled {
                let value = p.variable().tensor();
                ensure!(
                    value.format().supports_optimizer_dtype(T::DTYPE),
                    "{name} parameter {} has an incompatible working dtype",
                    p.name()
                );
                ensure!(
                    value.device().same_device(&variables.device().as_ref()),
                    "{name} execution owner mismatch for {}",
                    p.name()
                );
                configured(config, config.controls(), binding.policy())?;
                active.push((bindings.len(), p.variable(), plan));
            }
            bindings.push(binding);
        }
        let aliases = retained.aliases();
        let fresh = existing.is_none();
        let mut record = if let Some(record) = existing {
            record.validate(&bindings, &aliases)?;
            ensure!(
                serde_json::to_string(&record.config)? == serde_json::to_string(&config)?,
                "{name} configuration differs from saved state"
            );
            ensure!(
                record.options == options,
                "{name} storage options differ from saved state"
            );
            ensure!(
                serde_json::to_string(&record.schedules)? == serde_json::to_string(&schedules)?,
                "{name} schedules differ from saved state"
            );
            record
        } else {
            ensure!(
                variables.allows_initialization(),
                "strict {name} loading requires host metadata"
            );
            for (_, variable, _) in &active {
                for suffix in C::SUFFIXES {
                    ensure!(
                        !variables.contains(&moment(variable.name(), suffix))?,
                        "partial {name} state exists for {}",
                        variable.name()
                    );
                }
            }
            Record {
                algorithm: C::ID.into(),
                version: C::VERSION,
                working_dtype: T::DTYPE,
                config,
                schedules,
                last_controls: None,
                options,
                step: 0,
                updates: vec![0; bindings.len()],
                parameters: bindings,
                aliases,
                in_progress: true,
            }
        };
        // Establish write access before allocating buffers. An interrupted fresh
        // initialization must never look like a resumable checkpoint.
        variables.set_metadata(C::KEY, &record)?;
        let mut slots = Vec::with_capacity(active.len());
        for (index, variable, plan) in active {
            let state = C::load(variable, &record.parameters[index], plan, &variables, fresh).await?;
            slots.push(Slot {
                variable: variable.clone(),
                state,
                index,
            });
        }
        let mut owners: Vec<_> = parameters.iter().map(|p| p.variable().tensor()).collect();
        for slot in &slots {
            for value in C::buffers(&slot.state) {
                let kind = match C::SUFFIXES {
                    [suffix] => *suffix,
                    _ => "buffer",
                };
                ensure!(
                    !owners.iter().any(|old| old.shares_storage(value)),
                    "{name} {kind} aliases writable state"
                );
                owners.push(value);
            }
        }
        if fresh {
            record.in_progress = false;
            variables.set_metadata(C::KEY, &record)?;
        }
        Ok(Self {
            parameters: selection.unwrap_or(parameters),
            bindings: record.parameters.into(),
            aliases: record.aliases,
            slots: slots.into(),
            variables,
            options,
            marker: PhantomData,
        })
    }

    pub fn validate(&self, record: &Record<T, C, B>) -> Result<()> {
        ensure!(
            record.options == self.options,
            "{} storage options differ from retained state owners",
            C::NAME
        );
        record.validate(&self.bindings, &self.aliases)
    }

    pub fn record(&self) -> Result<Record<T, C, B>> {
        let record = self
            .variables
            .get_metadata(C::KEY)?
            .with_context(|| format!("missing {} host metadata", C::NAME))?;
        self.validate(&record)?;
        Ok(record)
    }

    pub fn change(&mut self, edit: impl FnOnce(&mut Record<T, C, B>) -> Result<()>) -> Result<()> {
        reject_capture()?;
        let mut record = self.record()?;
        edit(&mut record)?;
        self.validate(&record)?;
        self.variables.set_metadata(C::KEY, &record)
    }

    pub fn index(&self, name: &str) -> Result<usize> {
        let name = self.parameters.get(name)?.name();
        Ok(self
            .bindings
            .binary_search_by(|b| b.name().cmp(name))
            .expect("retained canonical parameter"))
    }

    pub fn position(&self, name: &str) -> Result<usize> {
        self.slots
            .binary_search_by(|s| s.variable.name().cmp(name))
            .ok()
            .with_context(|| format!("excluded parameter has no {} state", C::NAME))
    }

    pub fn buffers(&self, name: &str) -> Result<&S> {
        Ok(&self.slots[self.position(self.parameters.get(name)?.name())?].state)
    }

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
        let mut batch = self.batch(record, controls);
        for (position, value) in incoming.into_iter().enumerate() {
            if let Some(value) = value {
                let gradient = self.admit(position, &value)?;
                batch.updates[position] = Some(self.prepare(&batch, gradient).await?);
            }
        }
        self.commit(batch, None, None).await
    }

    pub fn batch(&self, record: Record<T, C, B>, controls: StepControls<T>) -> Batch<T, C, B, C::Update> {
        Batch {
            record,
            controls,
            updates: (0..self.slots.len()).map(|_| None).collect(),
        }
    }

    // Check the original input, before a conversion, contiguous copy or spill
    // could conceal a wrong owner or an alias of another parameter's state.
    pub fn admit<'a>(&self, position: usize, value: &'a Tensor) -> Result<Gradient<'a>> {
        let slot = &self.slots[position];
        let name = C::NAME;
        let parameter = slot.variable.tensor();
        let target = C::mesh_gradient(slot).unwrap_or(parameter);
        let declared = self.bindings[slot.index].gradient_dtype();
        ensure!(
            value.layout().dims().eq(target.layout().dims()),
            "{name} gradient shape mismatch for {}",
            slot.variable.name()
        );
        ensure!(
            declared.is_none_or(|dtype| dtype == value.dtype()),
            "{name} input gradient dtype {:?} differs from its declared policy {declared:?}",
            value.dtype()
        );
        ensure!(
            value.device().same_device(&parameter.device()),
            "{name} gradient execution owner mismatch for {}",
            slot.variable.name()
        );
        for target in &self.slots {
            ensure!(
                !target.variable.tensor().shares_storage(value)
                    && !C::buffers(&target.state).any(|owner| owner.shares_storage(value)),
                "{name} gradient aliases writable optimizer state"
            );
        }
        Ok(Gradient { position, value })
    }

    pub async fn prepare(&self, batch: &Batch<T, C, B, C::Update>, gradient: Gradient<'_>) -> Result<C::Update> {
        let slot = &self.slots[gradient.position];
        let count = batch.record.updates[slot.index]
            .checked_add(1)
            .with_context(|| format!("{} parameter update count overflow", C::NAME))?;
        let config = configured(batch.record.config, batch.controls, self.bindings[slot.index].policy())?;
        config.prepare(slot, gradient.value, count).await
    }

    // Even a compute-only seat advances its clock on a committed window.
    pub async fn commit(
        &mut self,
        batch: Batch<T, C, B, C::Update>,
        spill: Option<&TransferQueue>,
        mesh: Option<MeshStep<'_>>,
    ) -> Result<usize> {
        reject_capture()?;
        ensure!(
            mesh.is_some() || self.slots.iter().all(|slot| C::mesh_gradient(slot).is_none()),
            "sharded updates of replicated weights require a mesh Trainer"
        );
        let Batch {
            mut record,
            controls,
            updates,
        } = batch;
        ensure!(
            self.record()? == record,
            "{} state changed during step preparation",
            C::NAME
        );
        let mut count = 0;
        for (slot, update) in self.slots.iter().zip(&updates) {
            if update.is_some() {
                record.updates[slot.index] += 1;
                count += 1;
            }
        }
        record.step = record
            .step
            .checked_add(1)
            .with_context(|| format!("{} step count overflow", C::NAME))?;
        record.last_controls = Some(controls);
        record.in_progress = true;
        self.variables.set_metadata(C::KEY, &record)?;
        for (slot, update) in self.slots.iter_mut().zip(updates) {
            if let Some(update) = update {
                C::apply(slot, update, spill, mesh).await?;
            }
        }
        record.in_progress = false;
        self.variables.set_metadata(C::KEY, &record)?;
        Ok(count)
    }
}
