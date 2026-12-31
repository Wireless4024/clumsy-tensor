//! Canonical handles and editable, construction-time optimizer selections.
use crate::{
    DType,
    DTypeCapabilities,
    Held,
    Result,
    Tensor,
    TensorMut,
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
    collections::BTreeMap,
    rc::Rc,
};
mod exact_decay;
mod full_rank;
use clumsy_tensor::optim::OptimizerScalar;
pub use exact_decay::ExactDecayMultiplier;
pub use full_rank::{
    FullRank,
    WeightKinds,
};
use serde::de::DeserializeOwned;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParameterGeometry {
    #[default]
    Standard,
    DenseMatrix,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case", deny_unknown_fields)]
pub enum ParameterDecay {
    /// Use global decay, after any schedule has selected the update's value.
    #[default]
    Inherit,
    /// Suppress decay independently of update eligibility and geometry.
    Disabled,
    /// Multiply global decay by a finite, nonnegative value of the exact
    /// working scalar type; constructing a multiplier does not cast it.
    Exact(ExactDecayMultiplier),
}
impl ParameterDecay {
    pub fn resolve(&self, weight_decay: f32) -> Result<f32> {
        self.resolve_typed(weight_decay)
    }
    pub fn exact<T: clumsy_compute::Scalar + Serialize>(value: T) -> Result<Self> {
        Ok(Self::Exact(ExactDecayMultiplier::new(value)?))
    }
    pub fn resolve_typed<T: OptimizerScalar + DeserializeOwned>(&self, weight_decay: T) -> Result<T> {
        ensure!(
            weight_decay.finite() && weight_decay >= T::ZERO,
            "weight decay must be finite and nonnegative"
        );
        let multiplier = match self {
            Self::Inherit => return Ok(weight_decay),
            Self::Disabled => return Ok(T::ZERO),
            Self::Exact(value) => value.value::<T>()?,
        };
        Ok(weight_decay.try_mul(multiplier)?)
    }
}

/// Independent layer defaults. Optimizer selection overrides never change these.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParameterPolicy {
    pub geometry: ParameterGeometry,
    pub decay: ParameterDecay,
    pub enabled: bool,
}
impl Default for ParameterPolicy {
    fn default() -> Self {
        Self {
            geometry: ParameterGeometry::Standard,
            decay: ParameterDecay::Inherit,
            enabled: true,
        }
    }
}
impl ParameterPolicy {
    pub(crate) fn bias() -> Self {
        Self {
            decay: ParameterDecay::Disabled,
            ..Self::default()
        }
    }

    pub(crate) fn validate(&self, shape: &[usize]) -> Result<()> {
        ensure!(
            self.geometry != ParameterGeometry::DenseMatrix || shape.len() == 2,
            "dense-matrix policy requires rank two"
        );
        Ok(())
    }
}

/// Retains the canonical mutable owner and name, without retaining a VarStore.
/// Clones share values and the exact autograd identity; they are not snapshots.
#[derive(Clone, Debug)]
pub struct NamedVar {
    name: Rc<str>,
    value: TensorMut,
    policy: ParameterPolicy,
    gradient_dtype: Option<DType>,
    held: Option<Held>,
}
impl NamedVar {
    pub(crate) fn new(
        name: Rc<str>,
        value: TensorMut,
        policy: ParameterPolicy,
        gradient_dtype: Option<DType>,
        held: Option<Held>,
    ) -> Self {
        Self {
            name,
            value,
            policy,
            gradient_dtype,
            held,
        }
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub(crate) fn shared_name(&self) -> Rc<str> {
        self.name.clone()
    }
    pub fn tensor(&self) -> &Tensor {
        self.value.as_tensor()
    }
    pub fn policy(&self) -> ParameterPolicy {
        self.policy.clone()
    }
    pub fn gradient_dtype(&self) -> Option<DType> {
        self.gradient_dtype
    }
    /// What the tensor holds of its value, when its store [was told](crate::VarStore::declare_held).
    pub fn held(&self) -> Option<&Held> {
        self.held.as_ref()
    }
    /// The dims of the whole value: those of the tensor unless it holds a part of a larger one.
    pub fn whole_dims(&self) -> Vec<usize> {
        match &self.held {
            Some(held) => held.whole().to_vec(),
            None => self.value.as_tensor().layout().dims().collect(),
        }
    }
    /// Explicit shared writable handle; replacing the returned handle does not
    /// replace this named association or the module's canonical parameter.
    pub fn mutable(&self) -> TensorMut {
        self.value.clone()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParameterOptions {
    /// Whether the optimizer allocates state and updates this parameter.
    /// This does not change the tensor's autograd tracking.
    pub enabled: bool,
    /// `None` retains the layer's declaration. An explicit `Inherit` instead
    /// uses global decay, including for a layer whose default disables it.
    pub decay: Option<ParameterDecay>,
    /// Explicit input precision for step_with. A tracked leaf's recorded
    /// cotangent contract must agree; optimizer arithmetic stays independent.
    pub gradient_dtype: Option<DType>,
}

#[derive(Clone, Debug)]
pub struct SelectedParameter {
    variable: NamedVar,
    options: ParameterOptions,
}
impl SelectedParameter {
    pub fn variable(&self) -> &NamedVar {
        &self.variable
    }
    pub fn name(&self) -> &str {
        self.variable.name()
    }
    pub fn options(&self) -> ParameterOptions {
        self.options.clone()
    }
    pub fn resolved_gradient_dtype(&self) -> Result<Option<DType>> {
        let value = self.variable.tensor();
        let tracked = value.gradient_spec().map(|spec| spec.dtype());
        let dtype = self
            .options
            .gradient_dtype
            .or(tracked)
            .or(self.variable.gradient_dtype)
            .or_else(|| value.format().default_gradient_dtype());
        if let Some(dtype) = dtype {
            ensure!(
                value.format().supports_gradient_dtype(dtype),
                "unsupported input gradient dtype for {}",
                self.name()
            );
            ensure!(
                tracked.is_none_or(|recorded| recorded == dtype),
                "input gradient policy conflicts with the tracked leaf for {}",
                self.name()
            );
        }
        Ok(dtype)
    }
    pub fn resolved_policy(&self) -> ParameterPolicy {
        ParameterPolicy {
            enabled: self.options.enabled,
            decay: self
                .options
                .decay
                .clone()
                .unwrap_or_else(|| self.variable.policy.decay.clone()),
            ..self.variable.policy.clone()
        }
    }
}

/// A snapshot of canonical handles and local update options. Membership and
/// options are resolved before optimization; later store insertions are not live.
/// Exclusion skips optimizer writes/decay/state, and does not change autograd.
/// Clones share numerical owners; they do not copy parameter values.
///
/// Aliases select the canonical entry. Repeated canonical names, including a
/// name selected through both its alias and original spelling, are rejected,
/// as are independent names sharing writable storage. Named/prefix selectors
/// reject empty or unmatched selections; partitions need two nonempty sides.
#[derive(Clone, Debug, Default)]
pub struct Parameters {
    values: Vec<SelectedParameter>,
    aliases: crate::StateAliases,
}
impl Parameters {
    pub fn from_vars(values: impl IntoIterator<Item = NamedVar>) -> Result<Self> {
        let result = Self::from_store(values.into_iter().collect(), BTreeMap::new());
        result.validate()?;
        Ok(result)
    }
    pub(crate) fn from_store(values: Vec<NamedVar>, aliases: crate::StateAliases) -> Self {
        Self::from_selected(
            values
                .into_iter()
                .map(|variable| SelectedParameter {
                    options: ParameterOptions {
                        enabled: variable.policy.enabled,
                        decay: None,
                        gradient_dtype: None,
                    },
                    variable,
                })
                .collect(),
            aliases,
        )
    }
    fn from_selected(values: Vec<SelectedParameter>, mut aliases: crate::StateAliases) -> Self {
        // Omitted aliases must not later attach to an unrelated parameter with
        // the same canonical text when selections from different stores merge.
        aliases.retain(|_, canonical| values.iter().any(|p| p.name() == canonical.as_ref()));
        Self { values, aliases }
    }
    /// All selected entries, including excluded ones; see [`Self::active_len`].
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    pub fn active_len(&self) -> usize {
        self.active().count()
    }
    /// Canonical variables in optimizer order, skipping excluded parameters.
    pub fn active(&self) -> impl Iterator<Item = &NamedVar> {
        self.values.iter().filter(|p| p.options.enabled).map(|p| &p.variable)
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &SelectedParameter> {
        self.values.iter()
    }
    pub fn aliases(&self) -> crate::StateAliases {
        self.aliases.clone()
    }
    /// Only options are mutable; names and retained Tensor identities stay fixed.
    pub fn options_mut(&mut self) -> impl Iterator<Item = (&NamedVar, &mut ParameterOptions)> {
        self.values.iter_mut().map(|p| (&p.variable, &mut p.options))
    }
    fn index(&self, name: &str) -> Result<usize> {
        let canonical = self.aliases.get(name).map_or(name, AsRef::as_ref);
        self.values
            .iter()
            .position(|p| p.name() == canonical)
            .with_context(|| format!("unmatched parameter {name:?}"))
    }
    pub fn get(&self, name: &str) -> Result<&SelectedParameter> {
        Ok(&self.values[self.index(name)?])
    }
    pub fn options_for(&mut self, name: &str) -> Result<&mut ParameterOptions> {
        let index = self.index(name)?;
        Ok(&mut self.values[index].options)
    }
    pub fn exclude_names(&mut self, names: &[&str]) -> Result<()> {
        ensure!(!names.is_empty(), "parameter selector is empty");
        let indices: Vec<_> = names.iter().map(|name| self.index(name)).collect::<Result<_>>()?;
        for index in indices {
            self.values[index].options.enabled = false;
        }
        Ok(())
    }
    /// Prefix matching uses canonical path boundaries: `encoder` also selects
    /// `encoder.weight`, but does not select `encoder2.weight`.
    pub fn exclude_prefix(&mut self, prefix: &str) -> Result<()> {
        ensure!(!prefix.is_empty(), "parameter prefix is empty");
        ensure!(
            self.values.iter().any(|p| in_scope(p.name(), prefix)),
            "unmatched parameter prefix {prefix:?}"
        );
        for p in &mut self.values {
            if in_scope(p.name(), prefix) {
                p.options.enabled = false;
            }
        }
        Ok(())
    }
    pub fn select_names(&self, names: &[&str]) -> Result<Self> {
        ensure!(!names.is_empty(), "parameter selector is empty");
        let mut values = Vec::with_capacity(names.len());
        for name in names {
            values.push(self.get(name)?.clone());
        }
        let result = Self::from_selected(values, self.aliases.clone());
        result.validate()?;
        Ok(result)
    }
    pub fn select_prefix(&self, prefix: &str) -> Result<Self> {
        ensure!(!prefix.is_empty(), "parameter prefix is empty");
        self.select(|p| in_scope(p.name(), prefix))
            .with_context(|| format!("parameter prefix {prefix:?}"))
    }
    pub fn select(&self, mut predicate: impl FnMut(&SelectedParameter) -> bool) -> Result<Self> {
        let values: Vec<_> = self.values.iter().filter(|p| predicate(p)).cloned().collect();
        ensure!(!values.is_empty(), "parameter selection is empty");
        Ok(Self::from_selected(values, self.aliases.clone()))
    }
    /// Partition canonical handles by execution owner without copying parameters
    /// or changing options/aliases. Each result can use an ordinary local optimizer.
    pub fn by_device(&self) -> Vec<(crate::Device, Self)> {
        let mut groups: Vec<(crate::Device, Vec<SelectedParameter>)> = Vec::new();
        for parameter in &self.values {
            let device = parameter.variable.tensor().device().to_owned();
            if let Some((_, values)) = groups.iter_mut().find(|(owner, _)| owner.same_device(&device)) {
                values.push(parameter.clone());
            } else {
                groups.push((device, vec![parameter.clone()]));
            }
        }
        groups
            .into_iter()
            .map(|(owner, values)| (owner, Self::from_selected(values, self.aliases.clone())))
            .collect()
    }
    pub fn partition(&self, mut predicate: impl FnMut(&SelectedParameter) -> bool) -> Result<(Self, Self)> {
        let (left, right): (Vec<_>, Vec<_>) = self.values.iter().cloned().partition(|p| predicate(p));
        ensure!(
            !left.is_empty() && !right.is_empty(),
            "parameter partition has an empty side"
        );
        Ok((
            Self::from_selected(left, self.aliases.clone()),
            Self::from_selected(right, self.aliases.clone()),
        ))
    }
    /// Validate the entire merge before changing either selection. Repeated names
    /// and shared mutable backing are errors, including duplicates across stores.
    pub fn extend(&mut self, other: Self) -> Result<()> {
        let mut merged = self.clone();
        merged.values.extend(other.values);
        for (alias, canonical) in other.aliases {
            ensure!(
                merged.aliases.get(&alias).is_none_or(|old| old == &canonical),
                "conflicting parameter alias {alias}"
            );
            merged.aliases.insert(alias, canonical);
        }
        merged.validate()?;
        *self = merged;
        Ok(())
    }
    pub(crate) fn validate(&self) -> Result<()> {
        for (i, p) in self.values.iter().enumerate() {
            p.resolved_gradient_dtype()?;
            p.resolved_policy()
                .validate(&p.variable.tensor().layout().dims().collect::<Vec<_>>())?;
            for old in &self.values[..i] {
                ensure!(old.name() != p.name(), "duplicate canonical parameter {}", p.name());
                ensure!(
                    !old.variable.tensor().shares_storage(p.variable.tensor()),
                    "parameters {} and {} share mutable backing",
                    old.name(),
                    p.name()
                );
            }
            ensure!(
                self.aliases
                    .get(p.name())
                    .is_none_or(|canonical| canonical.as_ref() == p.name()),
                "parameter name {} conflicts with an alias",
                p.name()
            );
        }
        Ok(())
    }
}
impl<'a> IntoIterator for &'a Parameters {
    type Item = &'a SelectedParameter;
    type IntoIter = std::slice::Iter<'a, SelectedParameter>;
    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}
fn in_scope(name: &str, prefix: &str) -> bool {
    name == prefix || name.strip_prefix(prefix).is_some_and(|rest| rest.starts_with('.'))
}
