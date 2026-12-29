//! Placed projection declarations bind their factors, fresh or saved, on their weight owner after resolution.
use super::{
    AdmittedResident,
    ExecutionGroup,
    Placement,
    Residency,
    ResidencyState,
};
use crate::{
    DType,
    Init,
    LoraConfig,
    LoraFactors,
    LoraState,
    Result,
    Rng,
    Tensor,
    TensorMut,
    VarStore,
    Weight,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::bytes::to_le_bytes;
use std::{
    cell::OnceCell,
    collections::BTreeMap,
    rc::Rc,
};

type Slot = Rc<OnceCell<LoraState>>;
struct Target {
    group: usize,
    input: usize,
    output: usize,
    slot: Slot,
    /// Stored entry behind the adapted projection, and whether the projection
    /// reads it whole and untransformed. Absent for a weight outside the placement.
    base: Option<(usize, bool)>,
}
impl Target {
    /// A and B shapes of this projection's factors.
    fn factor_shapes(&self, rank: usize) -> [[usize; 2]; 2] {
        [[rank, self.input], [self.output, rank]]
    }
    /// Saved factors must have exactly the shapes this projection's factors take.
    fn check_saved(&self, scope: &str, rank: usize, saved: [&Tensor; 2]) -> Result<()> {
        for (value, shape) in saved.into_iter().zip(self.factor_shapes(rank)) {
            ensure!(
                value.shape() == shape,
                "a saved LoRA factor of {scope} has shape {:?}; the projection needs {shape:?}",
                value.shape()
            );
        }
        Ok(())
    }
}
pub(super) struct Declarations {
    config: LoraConfig,
    targets: BTreeMap<String, Target>,
    /// Saved values that replace the fresh initialization, held until the factors exist.
    saved: Option<LoraFactors>,
    store: Option<VarStore>,
}
impl Declarations {
    pub(super) fn materialized(&self) -> bool {
        self.store.is_some()
    }
    /// Name, shape and owning group of every factor the resolved load creates.
    pub(super) fn factors(&self) -> impl Iterator<Item = (String, [usize; 2], usize)> + '_ {
        self.targets.iter().flat_map(|(scope, target)| {
            let [a, b] = target.factor_shapes(self.config.rank);
            [
                (format!("{scope}.lora.a.weight"), a, target.group),
                (format!("{scope}.lora.b.weight"), b, target.group),
            ]
        })
    }
    pub(super) fn group_bytes(&self) -> Result<BTreeMap<usize, u64>> {
        let mut groups = BTreeMap::new();
        for target in &self.config.targets {
            let projection = self.targets.get(target).with_context(|| {
                format!("LoRA target {target:?} was not constructed as an adapter-capable projection")
            })?;
            let extent = projection
                .input
                .checked_add(projection.output)
                .and_then(|v| v.checked_mul(self.config.rank))
                .and_then(|v| v.checked_mul(4))
                .context("LoRA factor extent overflow")?;
            let total = groups.entry(projection.group).or_insert(0u64);
            *total = total
                .checked_add(u64::try_from(extent)?)
                .context("LoRA group extent overflow")?;
        }
        Ok(groups)
    }
    /// Installed factors keyed by the stored entry they adapt. Folding B·A into a
    /// stored tensor is only that projection's update when the projection reads
    /// the tensor as stored and no other target reads it too.
    pub(super) fn merge_targets(&self) -> Result<BTreeMap<usize, (String, LoraState)>> {
        let mut merges = BTreeMap::new();
        for (scope, target) in &self.targets {
            let state = target
                .slot
                .get()
                .with_context(|| format!("LoRA factors of {scope} have not been materialized"))?;
            let (entry, whole) = target
                .base
                .with_context(|| format!("LoRA target {scope} has no stored base weight"))?;
            ensure!(
                whole,
                "cannot merge LoRA target {scope}: its projection reads a transformed view of the stored weight"
            );
            ensure!(
                merges.insert(entry, (scope.clone(), state.clone())).is_none(),
                "cannot merge LoRA target {scope}: another target adapts the same stored weight"
            );
        }
        Ok(merges)
    }
}

impl Placement {
    /// The exact adapter scopes and scaling used to construct this placement.
    pub fn lora_config(&self) -> Option<LoraConfig> {
        self.inner.lora.borrow().as_ref().map(|setup| setup.config.clone())
    }

    /// Select exact Linear or explicitly declared pointwise convolution scopes before declaring weights.
    /// Normal builders from this placement keep reading base weights strictly
    /// from the archive; only the selected adapter factors are initialized.
    pub fn configure_lora(&self, config: &LoraConfig) -> Result<()> {
        let runtime = self.inner.runtime.borrow();
        runtime.building()?;
        ensure!(
            runtime.entries.is_empty(),
            "configure LoRA before declaring model weights"
        );
        config.check()?;
        let mut setup = self.inner.lora.borrow_mut();
        ensure!(setup.is_none(), "LoRA is already configured");
        *setup = Some(Declarations {
            config: config.clone(),
            targets: BTreeMap::new(),
            saved: None,
            store: None,
        });
        Ok(())
    }

    /// Supply saved values for the configured factors, after `configure_lora` and
    /// before materialization. Exactly the configured targets must be present, at
    /// the configured rank; a partial match installs nothing. Factors of
    /// projections that are already declared must fit them, so a loader that
    /// calls this after building its layers refuses a mismatched set before any
    /// weight is read. Training materialization then starts from these values,
    /// and `materialize_frozen_lora` requires them.
    pub fn set_lora_factors(&self, factors: LoraFactors) -> Result<()> {
        let mut setup = self.inner.lora.try_borrow_mut().context("adapter state is busy")?;
        let setup = setup.as_mut().context("saved LoRA factors need a LoRA configuration")?;
        ensure!(
            setup.store.is_none() && setup.saved.is_none(),
            "LoRA factors are already supplied"
        );
        for target in &setup.config.targets {
            ensure!(
                factors.get(target).is_some(),
                "no saved LoRA factors for target {target}"
            );
        }
        for (scope, a, b) in factors.iter() {
            ensure!(
                setup.config.targets.iter().any(|target| target == scope),
                "saved LoRA factors for {scope}, which is not a LoRA target"
            );
            ensure!(
                a.layout().dim(0) == setup.config.rank,
                "saved LoRA factors of {scope} have rank {}; the configuration selects {}",
                a.layout().dim(0),
                setup.config.rank
            );
            if let Some(target) = setup.targets.get(scope) {
                target.check_saved(scope, setup.config.rank, [a, b])?;
            }
        }
        setup.saved = Some(factors);
        Ok(())
    }

    /// Install the saved factors as frozen values beside resident weights. The
    /// selected projections then add their residual in every forward, cached
    /// decoding included, and nothing is tracked for gradients. Call after
    /// resident materialization; requires `set_lora_factors`. Repeating the call
    /// changes nothing.
    pub async fn materialize_frozen_lora(&self) -> Result<()> {
        self.frozen_lora(Materialization::Frozen).await
    }

    #[allow(clippy::await_holding_refcell_ref)] // One exclusive materialization owns the adapter state until the factors are published.
    async fn frozen_lora(&self, mode: Materialization) -> Result<()> {
        clumsy_tensor::reject_capture("adapter materialization inside capture")?;
        self.inner
            .lora
            .try_borrow_mut()
            .context("adapter materialization is busy")?
            .as_mut()
            .context("frozen LoRA factors need a LoRA configuration")?
            .materialize(self, mode)
            .await
            .map(|_| ())
    }
}

impl AdmittedResident<'_> {
    /// Load the base and install saved factors under the same admission.
    pub async fn materialize_frozen_lora(self, observe: impl FnMut(&str, bool, usize, usize)) -> Result<()> {
        let placement = self.placement;
        self.materialize(observe).await?;
        placement.frozen_lora(Materialization::AdmittedFrozen).await
    }
}

pub(super) enum Materialization {
    Training,
    Frozen,
    AdmittedFrozen,
}

impl Declarations {
    /// Create the factors on their projection owners, from the saved values when the
    /// load supplied them and from the fresh initialization otherwise. A trainable
    /// materialization registers them as tracked parameters. A frozen one keeps them
    /// out of gradient tracking and requires saved values: fresh factors would leave
    /// every projection unchanged.
    pub(super) async fn materialize(&mut self, placement: &Placement, mode: Materialization) -> Result<VarStore> {
        let trainable = matches!(mode, Materialization::Training);
        if let Some(store) = &self.store {
            ensure!(
                store.tracks_gradients() == trainable,
                "LoRA factors are already materialized {}",
                if trainable { "frozen" } else { "for training" }
            );
            return Ok(store.clone());
        }
        ensure!(
            trainable || self.saved.is_some(),
            "frozen LoRA factors need saved values"
        );
        let (owners, load_base) = {
            let runtime = placement
                .inner
                .runtime
                .try_borrow()
                .context("placement store is borrowed")?;
            runtime.ready()?;
            ensure!(runtime.fully_resident(), "LoRA requires resident groups");
            let owners = runtime
                .groups
                .iter()
                .map(|g| &placement.inner.owners[g.owner].device)
                .collect::<Vec<_>>();
            (
                owners,
                runtime
                    .blocks
                    .iter()
                    .any(|block| block.replica.state != ResidencyState::Ready),
            )
        };
        // An ordinary group acquisition can make the base ready without
        // ever checking capacity for the factors.
        if !matches!(mode, Materialization::AdmittedFrozen) {
            let admitted = placement.plan_with_adapters(Some(self))?.admit_weights()?;
            if load_base {
                admitted.materialize(|_, _, _, _| {}).await?;
            }
        }
        let store = if trainable {
            VarStore::for_training()?
        } else {
            VarStore::new()
        };
        let rng = Rng::new(0);
        let config = &self.config;
        let scale = crate::lora::scaling(config.rank, config.alpha)?;
        let mut initialized = Vec::new();
        for (scope, target) in &self.targets {
            let owner = owners[target.group];
            let shapes = target.factor_shapes(config.rank);
            let (a, b) = if let Some(saved) = &self.saved {
                let values = saved
                    .get(scope)
                    .with_context(|| format!("no saved LoRA factors for target {scope}"))?;
                target.check_saved(scope, config.rank, [&values[0], &values[1]])?;
                let mut placed = Vec::with_capacity(2);
                for (value, shape) in values.iter().zip(&shapes) {
                    placed.push(TensorMut::from_le_bytes(&to_le_bytes(value).await?, DType::F32, shape, owner).await?);
                }
                let b = placed.pop().expect("B factor");
                (placed.pop().expect("A factor"), b)
            } else {
                let bound = 1. / (target.input as f64).sqrt();
                (
                    Init::Uniform {
                        min: -bound,
                        max: bound,
                    }
                    .tensor(&shapes[0], DType::F32, owner, &rng)
                    .await?,
                    Init::Zeros.tensor(&shapes[1], DType::F32, owner, &rng).await?,
                )
            };
            let a = store.insert_parameter(&format!("{scope}.lora.a.weight"), a)?;
            let b = store.insert_parameter(&format!("{scope}.lora.b.weight"), b)?;
            initialized.push((&target.slot, LoraState::new(a, b, scale)));
        }
        for (slot, state) in initialized {
            slot.set(state).expect("unpublished factors");
        }
        self.saved = None;
        self.store = Some(store.clone());
        Ok(store)
    }
}

impl ExecutionGroup {
    /// Collect this active resident group's base weights and installed factors
    /// as explicit checkpoint ports. The returned constructor retains only
    /// metadata and resolves names against the supplied replay-local tensors.
    pub fn lora_replay_inputs(
        &self,
        variables: &crate::VarBuilder,
    ) -> Result<(Vec<Tensor>, impl Fn(&[Tensor]) -> Result<crate::VarBuilder> + use<>)> {
        let runtime = self.placement.inner.runtime.try_borrow()?;
        let group = &runtime.groups[self.id];
        ensure!(
            group.active > 0 && group.residency == Residency::Resident,
            "replay needs an active resident group"
        );
        let mut ports = Vec::new();
        let mut names = BTreeMap::new();
        for &entry in &group.members {
            names.insert(runtime.entries[entry].info.name.clone(), ports.len());
            ports.push(self.tensor(entry)?);
        }
        for (alias, canonical) in runtime.aliases() {
            if let Some(&slot) = names.get(canonical) {
                names.insert(alias.clone(), slot);
            }
        }
        let setup = self.placement.inner.lora.try_borrow()?;
        let mut adapters = Vec::new();
        for (scope, target) in &setup.as_ref().context("replay requires a LoRA load")?.targets {
            if target.group == self.id {
                let state = target.slot.get().context("unmaterialized replay factors")?;
                adapters.push((scope.clone(), ports.len(), state.scaling()));
                ports.extend([state.a().clone(), state.b().clone()]);
            }
        }
        let bind = variables.rebinder(self.owner()?);
        let count = ports.len();
        Ok((ports, move |values: &[Tensor]| {
            ensure!(values.len() == count, "resident group replay arity changed");
            let weights = names
                .iter()
                .map(|(name, &i)| (name.clone(), values[i].clone()))
                .collect();
            let factors = adapters
                .iter()
                .map(|(scope, i, scale)| {
                    (
                        scope.clone(),
                        LoraState::new(values[*i].clone(), values[i + 1].clone(), *scale),
                    )
                })
                .collect();
            Ok(bind(weights, factors))
        }))
    }

    pub(crate) fn declare_lora(
        &self,
        scope: &str,
        input: usize,
        output: usize,
        weight: &Weight,
    ) -> Result<Option<Slot>> {
        let mut setup = self.placement.inner.lora.borrow_mut();
        let Some(setup) = setup.as_mut() else {
            return Ok(None);
        };
        if !setup.config.targets.iter().any(|target| target == scope) {
            return Ok(None);
        }
        ensure!(input > 0 && output > 0, "empty LoRA projection {scope}");
        ensure!(
            !setup.targets.contains_key(scope),
            "duplicate LoRA projection scope {scope}"
        );
        let base = match &weight.inner {
            super::weight::WeightValue::Logical { entry, transforms, .. } => Some((*entry, transforms.is_empty())),
            super::weight::WeightValue::Direct(_) => None,
        };
        let slot = Slot::default();
        setup.targets.insert(
            scope.to_owned(),
            Target {
                group: self.id,
                input,
                output,
                slot: slot.clone(),
                base,
            },
        );
        Ok(Some(slot))
    }
}

/// Channel-wise residual for a named, dense, ungrouped, unit-stride 1×1 convolution.
/// The caller computes the original convolution and bias with their normal dtype policy.
#[derive(Debug)]
pub struct PointwiseLora {
    slot: Slot,
    rank: usize,
}
impl PointwiseLora {
    /// Bind an opted-in `[out,in,1]` or `[out,in,1,1]` weight at its model constructor
    /// scope. Checkpoint aliases may give the underlying storage a different name.
    /// Ordinary inference, direct weights and unselected scopes have no residual.
    /// The shape shows the unit kernel but not the stride or the group count: declare
    /// only a convolution the caller runs with unit stride and one group.
    pub fn declare(scope: &str, weight: &Weight) -> Result<Option<Self>> {
        let dims = weight.layout().dims().collect::<Vec<_>>();
        let (out, input) = match dims.as_slice() {
            [out, input, 1] | [out, input, 1, 1] if weight.quantization().is_none() => (*out, *input),
            _ => anyhow::bail!("pointwise LoRA requires a dense 1×1 convolution weight"),
        };
        let super::weight::WeightValue::Logical { group, transforms, .. } = &weight.inner else {
            return Ok(None);
        };
        ensure!(
            transforms.is_empty(),
            "pointwise LoRA requires an untransformed convolution weight"
        );
        Ok(group
            .declare_lora(scope, input, out, weight)?
            .map(|slot| Self { slot, rank: dims.len() }))
    }
    /// Add the low-rank channel update at each spatial position in NCL or NCHW layout.
    pub async fn apply(&self, input: &Tensor, base: Tensor) -> Result<Tensor> {
        ensure!(
            input.layout().rank() == self.rank,
            "pointwise LoRA expects a batched channels-first input"
        );
        let last = self.rank - 1;
        let state = self.slot.get().context("LoRA factors have not been materialized")?;
        let update = state.residual(&input.transpose(1, last)?).await?;
        crate::lora::add_residual(base, &update.transpose(1, last)?).await
    }
}
