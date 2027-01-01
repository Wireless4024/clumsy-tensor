//! Canonical named state. Lookups share handles; updates never replace live parameters.
use crate::{
    DType,
    DTypeCapabilities,
    Held,
    Initialization,
    NamedVar,
    ParameterPolicy,
    Parameters,
    Request,
    Result,
    Tensor,
    TensorMut,
};
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_tensor::StorageFormat;
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    cell::{
        Ref,
        RefCell,
    },
    collections::BTreeMap,
    rc::Rc,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Parameter,
    Buffer,
    Constant,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateInfo {
    pub name: Rc<str>,
    pub role: Role,
    pub dtype: DType,
    pub shape: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding: Option<clumsy_tensor::QuantizedFormat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<ParameterPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_dtype: Option<DType>,
    /// What `shape` holds of a larger value. `shape` is always that of the tensor in the file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<Held>,
}
impl StateInfo {
    #[cfg(not(target_arch = "wasm32"))]
    /// Mesh owners can hold different cuts of a declared whole. An ordinary
    /// tensor must still match an ordinary tensor of exactly the same shape.
    pub(crate) fn same_value(&self, other: &Self) -> bool {
        let Self {
            name,
            role,
            dtype,
            shape,
            encoding,
            policy,
            gradient_dtype,
            held,
        } = self;
        name == &other.name
            && role == &other.role
            && dtype == &other.dtype
            && encoding == &other.encoding
            && policy == &other.policy
            && gradient_dtype == &other.gradient_dtype
            && match (held, &other.held) {
                (Some(a), Some(b)) => a.whole() == b.whole(),
                (None, None) => shape == &other.shape,
                _ => false,
            }
    }

    /// A whole dense tensor without training policy or gradient declarations.
    pub fn dense(name: Rc<str>, role: Role, dtype: DType, shape: Vec<usize>) -> Self {
        Self {
            name,
            role,
            dtype,
            shape,
            encoding: None,
            policy: None,
            gradient_dtype: None,
            held: None,
        }
    }
    /// Physical representation, independent of the decoded dtype of encoded weights.
    pub fn storage_format(&self) -> StorageFormat {
        self.encoding
            .map_or(StorageFormat::Dense(self.dtype), StorageFormat::Encoded)
    }
    pub(crate) fn validate_gradient(&self) -> Result<()> {
        if let Some(dtype) = self.gradient_dtype {
            ensure!(
                self.role == Role::Parameter,
                "only parameters have gradient declarations: {}",
                self.name
            );
            ensure!(
                self.storage_format().supports_gradient_dtype(dtype),
                "unsupported gradient declaration for {}: {:?}",
                self.name,
                dtype
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Entry {
    Parameter(TensorMut),
    Buffer(TensorMut),
    Constant(Tensor),
    EncodedParameter(Tensor),
}
impl Entry {
    pub(crate) fn tensor(&self) -> &Tensor {
        match self {
            Self::Parameter(value) | Self::Buffer(value) => value.as_tensor(),
            Self::Constant(value) | Self::EncodedParameter(value) => value,
        }
    }
    pub(crate) fn role(&self) -> Role {
        match self {
            Self::Parameter(_) | Self::EncodedParameter(_) => Role::Parameter,
            Self::Buffer(_) => Role::Buffer,
            Self::Constant(_) => Role::Constant,
        }
    }
    fn mutable(&self) -> Result<TensorMut> {
        match self {
            Self::Parameter(value) | Self::Buffer(value) => Ok(value.clone()),
            Self::Constant(_) => bail!("constant state is not mutable"),
            Self::EncodedParameter(_) => {
                bail!("encoded parameters have no mutable optimizer owner; no packed-weight update is implemented")
            }
        }
    }
}
/// Alternate tensor names mapped directly to the canonical entry's shared name.
pub type StateAliases = BTreeMap<Rc<str>, Rc<str>>;

#[derive(Clone, Debug)]
struct Record {
    value: Entry,
    policy: Option<ParameterPolicy>,
    gradient_dtype: Option<DType>,
    held: Option<Held>,
}
impl Record {
    fn parameter(&self, name: &Rc<str>, track_gradients: bool) -> Option<NamedVar> {
        let Entry::Parameter(value) = &self.value else {
            return None;
        };
        let mut policy = self.policy.clone().unwrap_or_default();
        // Ordinary untracked stores accept explicit gradients.
        if track_gradients {
            policy.enabled &= value.requires_grad();
        }
        Some(NamedVar::new(
            name.clone(),
            value.clone(),
            policy,
            self.gradient_dtype,
            self.held.clone(),
        ))
    }
}

#[derive(Clone, Default, Debug)]
struct State {
    entries: BTreeMap<Rc<str>, Record>,
    aliases: StateAliases,
    metadata: BTreeMap<String, Rc<str>>,
    archive_metadata: crate::ArchiveMetadata,
}
impl State {
    fn resolve<'a>(aliases: &'a StateAliases, name: &'a str) -> &'a str {
        aliases.get(name).map_or(name, AsRef::as_ref)
    }
    fn canonical(&self, name: &str) -> Option<(&Rc<str>, &Record)> {
        self.entries.get_key_value(Self::resolve(&self.aliases, name))
    }
    fn canonical_mut<'a>(&'a mut self, name: &'a str) -> Option<(&'a str, &'a mut Record)> {
        let key = Self::resolve(&self.aliases, name);
        Some((key, self.entries.get_mut(key)?))
    }
    fn entry(&self, name: &str) -> Result<(&Rc<str>, &Entry)> {
        let (key, record) = self.canonical(name).with_context(|| format!("unknown state {name}"))?;
        Ok((key, &record.value))
    }
}

/// Names are consulted during construction, not during the model's forward loop.
/// Cloning shares state; an alias names the same canonical parameter, never a copy.
/// Checkpoint-loaded handles reject initialization on missing names. Existing
/// values remain mutable; explicit insertion is not an initialization fallback.
#[derive(Clone, Debug, Default)]
pub struct VarStore {
    state: Rc<RefCell<State>>,
    track_gradients: bool,
    lookup_only: bool,
    groups: crate::ResidencyGroups,
}
impl VarStore {
    pub fn new() -> Self {
        Self::default()
    }
    /// Share existing value handles while copying their name and metadata maps.
    /// Reconstructed modules declare their own independent residency groups.
    pub(crate) fn clone_registry(&self) -> Result<Self> {
        let state = self.read()?.clone();
        Ok(Self {
            state: Rc::new(RefCell::new(state)),
            track_gradients: self.track_gradients,
            lookup_only: self.lookup_only,
            groups: crate::ResidencyGroups::new(),
        })
    }
    pub(crate) fn into_existing(mut self) -> Self {
        self.lookup_only = true;
        self
    }
    pub fn for_training() -> Result<Self> {
        Ok(Self {
            track_gradients: true,
            ..Self::default()
        })
    }
    /// Default tracking for newly inserted parameters; selective loading may
    /// retain untracked base parameters in a training-capable store.
    pub fn tracks_gradients(&self) -> bool {
        self.track_gradients
    }
    pub fn len(&self) -> usize {
        self.state.borrow().entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn read(&self) -> Result<Ref<'_, State>> {
        self.state.try_borrow().context("named state is mutably borrowed")
    }
    pub fn get(&self, name: &str) -> Result<Tensor> {
        Ok(self.read()?.entry(name)?.1.tensor().clone())
    }
    pub fn get_mutable(&self, name: &str) -> Result<TensorMut> {
        self.read()?
            .entry(name)?
            .1
            .mutable()
            .with_context(|| format!("state {name}"))
    }
    pub fn contains(&self, name: &str) -> Result<bool> {
        Ok(self.read()?.canonical(name).is_some())
    }
    pub async fn set(&self, name: &str, value: &Tensor) -> Result<()> {
        self.get_mutable(name)?
            .set(value)
            .await
            .with_context(|| format!("restore {name}"))
    }

    pub fn insert_parameter(&self, name: &str, value: TensorMut) -> Result<Tensor> {
        self.insert_mutable(name.into(), value, Role::Parameter)
    }
    /// A first-class parameter with immutable encoded storage. It retains its
    /// parameter role/aliases, but is excluded from mutable optimizer enumeration.
    /// A training store can retain an explicitly tracked logical-weight leaf;
    /// untracked encoded weights stay frozen even in a training store.
    pub fn insert_quantized_parameter(&self, name: &str, value: Tensor) -> Result<Tensor> {
        ensure!(value.quantization().is_some(), "expected an encoded weight");
        ensure!(
            self.track_gradients || !value.requires_grad(),
            "tracked encoded weights require a training store"
        );
        self.insert(name.into(), Entry::EncodedParameter(value))
    }
    pub fn insert_buffer(&self, name: &str, value: TensorMut) -> Result<Tensor> {
        self.insert_mutable(name.into(), value, Role::Buffer)
    }
    pub fn insert_constant(&self, name: &str, value: Tensor) -> Result<Tensor> {
        self.insert_named_constant(name.into(), value)
    }
    pub(crate) fn insert_named_constant(&self, name: Rc<str>, value: Tensor) -> Result<Tensor> {
        ensure!(
            !value.requires_grad(),
            "a constant must be explicitly detached before registration"
        );
        self.insert(name, Entry::Constant(value))
    }
    fn insert_mutable(&self, name: Rc<str>, value: TensorMut, role: Role) -> Result<Tensor> {
        let value = if role == Role::Parameter && self.track_gradients {
            value.with_grad()?
        } else {
            value
        };
        ensure!(
            (role == Role::Parameter && self.track_gradients) || !value.requires_grad(),
            "untracked state cannot retain a tracked value"
        );
        let entry = match role {
            Role::Parameter => Entry::Parameter(value),
            Role::Buffer => Entry::Buffer(value),
            Role::Constant => bail!("use insert_constant"),
        };
        self.insert(name, entry)
    }
    fn insert(&self, name: Rc<str>, value: Entry) -> Result<Tensor> {
        let gradient_dtype = value.tensor().gradient_spec().map(|spec| spec.dtype());
        self.insert_declared(
            name,
            Record {
                value,
                gradient_dtype,
                policy: None,
                held: None,
            },
        )
    }
    /// Reconstruct the declaration independently of tracking. A saved None must
    /// stay None even when training creates a default-gradient leaf.
    pub(crate) fn insert_state(&self, info: &StateInfo, value: Entry, tracked: bool) -> Result<Tensor> {
        info.validate_gradient()?;
        ensure!(
            value.role() == info.role
                && value.tensor().dtype() == info.dtype
                && value.tensor().layout().dims().eq(info.shape.iter().copied())
                && value.tensor().quantization() == info.encoding,
            "state descriptor mismatch for {}",
            info.name
        );
        if let Some(policy) = &info.policy {
            ensure!(info.role == Role::Parameter, "only parameters have policies");
            policy.validate(&info.shape)?;
        }
        if let Some(held) = &info.held {
            held.check(&info.shape)
                .with_context(|| format!("state {}", info.name))?;
        }
        ensure!(
            !tracked || (self.track_gradients && info.role == Role::Parameter),
            "tracked state requires a training parameter"
        );
        let value = if tracked {
            match value {
                Entry::Parameter(value) => Entry::Parameter(match info.gradient_dtype {
                    Some(dtype) => value.with_grad_dtype(dtype)?,
                    None => value.with_grad()?,
                }),
                Entry::EncodedParameter(value) => Entry::EncodedParameter(match info.gradient_dtype {
                    Some(dtype) => value.with_grad_dtype(dtype)?,
                    None => value.with_grad()?,
                }),
                _ => bail!("read-only state cannot become a mutable training parameter"),
            }
        } else {
            value
        };
        ensure!(
            tracked || !value.tensor().requires_grad(),
            "untracked reconstruction cannot retain a tracked value"
        );
        self.insert_declared(
            info.name.clone(),
            Record {
                value,
                gradient_dtype: info.gradient_dtype,
                policy: info.policy.clone(),
                held: info.held.clone(),
            },
        )
    }
    fn insert_declared(&self, name: Rc<str>, record: Record) -> Result<Tensor> {
        valid_name(&name)?;
        let mut state = self.state.try_borrow_mut().context("named state is borrowed")?;
        ensure!(state.canonical(&name).is_none(), "state {name} already exists");
        let value = &record.value;
        ensure!(
            !state.entries.values().any(
                |old| (old.value.role() != Role::Constant || value.role() != Role::Constant)
                    && old.value.tensor().shares_storage(value.tensor())
            ),
            "shared mutable state must use an explicit name alias"
        );
        clumsy_tensor::capture::name_state(name.clone(), value.tensor())?;
        let result = value.tensor().clone();
        state.entries.insert(name, record);
        Ok(result)
    }
    /// Give an existing canonical entry another name. Alias chains are flattened.
    pub fn alias(&self, name: impl Into<Rc<str>>, target: &str) -> Result<()> {
        let name = name.into();
        valid_name(&name)?;
        let mut state = self.state.try_borrow_mut().context("named state is borrowed")?;
        ensure!(state.canonical(&name).is_none(), "state {name} already exists");
        let (target, _) = state
            .canonical(target)
            .with_context(|| format!("unknown alias target {target}"))?;
        let target = target.clone();
        state.aliases.insert(name, target);
        Ok(())
    }
    pub fn aliases(&self) -> StateAliases {
        self.state.borrow().aliases.clone()
    }
    /// Completed constructor declarations, independent of current resident owners.
    pub fn residency_groups(&self) -> Result<Vec<crate::ResidencyGroup>> {
        let mut groups = self.groups.snapshot()?;
        crate::groups::validate_groups(&mut groups, &self.info())?;
        Ok(groups)
    }
    pub(crate) fn canonical_name(&self, name: &str) -> Result<Rc<str>> {
        Ok(self.read()?.entry(name)?.0.clone())
    }
    #[cfg(not(target_arch = "wasm32"))]
    /// Bind an immutable mesh parameter by canonical name and exact ranges,
    /// without manufacturing a mutable optimizer owner for it.
    pub(crate) fn frozen_encoded(&self, name: &str, held: &Held) -> Result<Tensor> {
        let state = self.read()?;
        let Some(Record {
            value: Entry::EncodedParameter(value),
            policy,
            held: declared,
            ..
        }) = state.entries.get(name)
        else {
            bail!("expected an encoded parameter {name}");
        };
        ensure!(
            !value.requires_grad() && policy.as_ref().is_some_and(|p| !p.enabled) && declared.as_ref() == Some(held),
            "frozen parameter mismatch for {name}"
        );
        Ok(value.clone())
    }

    /// Canonical mutable parameters only; encoded weights are excluded.
    /// Aliases cannot make an optimizer update twice.
    /// In training stores, frozen leaves are disabled in both collection and
    /// individual lookups, without changing the declaration saved by the store.
    pub fn parameters(&self) -> Parameters {
        let state = self.state.borrow();
        let values = state
            .entries
            .iter()
            .filter_map(|(name, record)| record.parameter(name, self.track_gradients))
            .collect();
        Parameters::from_store(values, state.aliases.clone())
    }
    pub fn named_parameter(&self, name: &str) -> Result<NamedVar> {
        let state = self.read()?;
        let (name, record) = state
            .canonical(name)
            .with_context(|| format!("unknown parameter {name}"))?;
        record
            .parameter(name, self.track_gradients)
            .with_context(|| format!("state {name} is not a mutable parameter"))
    }
    /// A raw parameter may acquire a declaration once; conflicting declarations
    /// are errors on both fresh and loaded lookup paths, including aliases.
    pub fn declare_parameter_policy(&self, name: &str, policy: ParameterPolicy) -> Result<()> {
        let mut state = self.state.try_borrow_mut().context("named state is borrowed")?;
        let (name, record) = state
            .canonical_mut(name)
            .with_context(|| format!("unknown parameter {name}"))?;
        ensure!(
            record.value.role() == Role::Parameter,
            "policy requires a parameter: {name}"
        );
        policy.validate(&record.value.tensor().layout().dims().collect::<Vec<_>>())?;
        ensure!(
            record.policy.as_ref().is_none_or(|old| *old == policy),
            "conflicting parameter policy for {name}"
        );
        record.policy = Some(policy);
        Ok(())
    }
    /// Say what the tensor under `name` holds of its value: a part of a larger one, or all of
    /// a value that other holders have a part of. The tensor must have the dims the
    /// description gives its part. A value is described once; saying the same again is not an
    /// error, and saying something else is.
    ///
    /// A described value is saved with its description, and a checkpoint is restored only
    /// into a store that holds the same part of every value. An optimizer keeps the dims of
    /// the whole value in its record. For AdamW, the storage cut must respect the
    /// chosen [moment policy](crate::MomentPolicy).
    pub fn declare_held(&self, name: &str, held: Held) -> Result<()> {
        let mut state = self.state.try_borrow_mut().context("named state is borrowed")?;
        let (name, record) = state
            .canonical_mut(name)
            .with_context(|| format!("unknown state {name}"))?;
        let dims: Vec<_> = record.value.tensor().layout().dims().collect();
        held.check(&dims).with_context(|| format!("state {name}"))?;
        ensure!(
            record.held.as_ref().is_none_or(|old| *old == held),
            "state {name} is already described as holding something else"
        );
        record.held = Some(held);
        Ok(())
    }
    pub fn info(&self) -> Vec<StateInfo> {
        let state = self.state.borrow();
        state
            .entries
            .iter()
            .map(|(name, record)| StateInfo {
                name: name.clone(),
                role: record.value.role(),
                dtype: record.value.tensor().dtype(),
                encoding: record.value.tensor().quantization(),
                shape: record.value.tensor().layout().dims().collect(),
                policy: record.policy.clone(),
                gradient_dtype: record.gradient_dtype,
                held: record.held.clone(),
            })
            .collect()
    }
    /// Borrow metadata without copying its map or strings. Release the guard
    /// before writes; clone an Rc value when it must outlive this short borrow.
    pub fn metadata(&self) -> Ref<'_, BTreeMap<String, Rc<str>>> {
        Ref::map(self.state.borrow(), |state| &state.metadata)
    }
    pub fn get_metadata(&self, key: &str) -> Option<Ref<'_, Rc<str>>> {
        Ref::filter_map(self.state.borrow(), |state| state.metadata.get(key)).ok()
    }
    pub fn put_metadata(&self, key: impl Into<String>, value: impl Into<String>) -> Result<()> {
        let key = key.into();
        let value: String = value.into();
        self.state
            .try_borrow_mut()
            .context("named state is borrowed")?
            .metadata
            .insert(key, Rc::from(value));
        Ok(())
    }
    pub(crate) fn check_writable(&self) -> Result<()> {
        drop(self.state.try_borrow_mut().context("named state is borrowed")?);
        Ok(())
    }
    /// Source conventions and typed documents retained independently of opaque host state.
    pub fn archive_metadata(&self) -> Ref<'_, crate::ArchiveMetadata> {
        Ref::map(self.state.borrow(), |state| &state.archive_metadata)
    }
    /// Add a new typed document to native state and model snapshots. Unlike
    /// `put_metadata`, this retains numeric widths and rejects overrides.
    pub fn attach_typed_metadata(&self, name: &str, value: crate::MetadataValue) -> Result<()> {
        let mut state = self.state.try_borrow_mut().context("named state is borrowed")?;
        let State {
            metadata,
            archive_metadata,
            ..
        } = &mut *state;
        Ok(archive_metadata.attach_typed(name, value, metadata)?)
    }
    pub(crate) fn restore_metadata(
        &self,
        metadata: BTreeMap<String, Rc<str>>,
        archive: &crate::ArchiveMetadata,
    ) -> Result<()> {
        let mut state = self.state.try_borrow_mut().context("named state is borrowed")?;
        state.metadata = metadata;
        state.archive_metadata = archive.clone();
        Ok(())
    }

    pub fn get_or_init(&self, request: &Request<'_>, init: Initialization<'_>) -> impl Future<Output = Result<Tensor>> {
        self.get_or_init_with(request, move || {
            init.recipe
                .tensor(request.shape, request.dtype, request.device, init.rng)
        })
    }
    pub(crate) fn existing(&self, request: &Request<'_>) -> Result<Option<Tensor>> {
        validate_policy(request)?;
        let state = self.read()?;
        let Some((_, record)) = state.canonical(request.name) else {
            return Ok(None);
        };
        let entry = &record.value;
        ensure!(entry.role() == request.role, "state role mismatch for {}", request.name);
        validate(entry.tensor(), request)?;
        let value = entry.tensor().clone();
        drop(state);
        if let Some(policy) = &request.policy {
            self.declare_parameter_policy(request.name, policy.clone())?;
        }
        Ok(Some(value))
    }
    /// Call user initialization only on a miss and outside the registry borrow.
    /// A conflicting reentrant insertion is an error, never silently replaced.
    pub async fn get_or_init_with(
        &self,
        request: &Request<'_>,
        init: impl AsyncFnOnce() -> Result<TensorMut>,
    ) -> Result<Tensor> {
        valid_name(request.name)?;
        if let Some(tensor) = self.existing(request)? {
            return Ok(tensor);
        }
        ensure!(!self.lookup_only, "missing checkpoint value {}", request.name);
        ensure!(
            request.role != Role::Constant,
            "constant lookup cannot initialize a missing value"
        );
        let value = init().await.with_context(|| format!("initialize {}", request.name))?;
        self.insert_requested(request.name.into(), value, request)
    }
    pub(crate) fn insert_requested(&self, name: Rc<str>, value: TensorMut, request: &Request<'_>) -> Result<Tensor> {
        validate(value.as_tensor(), request)?;
        let value = self.insert_mutable(name, value, request.role)?;
        if let Some(policy) = &request.policy {
            self.declare_parameter_policy(request.name, policy.clone())?;
        }
        Ok(value)
    }
    pub(crate) fn entries(&self) -> Vec<(Rc<str>, Entry)> {
        self.state
            .borrow()
            .entries
            .iter()
            .map(|(name, record)| (name.clone(), record.value.clone()))
            .collect()
    }
}

pub(crate) fn valid_name(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty() && name != "__metadata__",
        "invalid state name {name:?}"
    );
    Ok(())
}
pub(crate) fn validate_policy(request: &Request<'_>) -> Result<()> {
    if let Some(policy) = &request.policy {
        ensure!(
            request.role == Role::Parameter,
            "only parameters have optimizer policies"
        );
        policy.validate(request.shape)?;
    }
    Ok(())
}
pub(crate) fn validate(value: &Tensor, request: &Request<'_>) -> Result<()> {
    ensure!(
        value.layout().dims().eq(request.shape.iter().copied()),
        "shape mismatch for {}",
        request.name
    );
    ensure!(
        value.dtype() == request.dtype,
        "dtype mismatch for {}: {:?} versus {:?}",
        request.name,
        value.dtype(),
        request.dtype
    );
    ensure!(
        value.device().same_device(&request.device.as_ref()),
        "execution owner mismatch for {}",
        request.name
    );
    Ok(())
}

impl crate::BackendInfo for VarStore {
    fn weight_bindings(&self) -> Rc<crate::StateAliases> {
        self.archive_metadata().bindings.clone()
    }
    fn group_registry(&self) -> crate::ResidencyGroups {
        self.groups.clone()
    }
    fn group_member(&self, name: &str) -> Result<Option<Rc<str>>> {
        let state = self.read()?;
        let (name, entry) = state.entry(name)?;
        Ok((entry.role() != Role::Buffer).then(|| name.clone()))
    }
    fn allows_initialization(&self) -> bool {
        !self.lookup_only
    }
    fn contains(&self, name: &str) -> Result<bool> {
        self.contains(name)
    }
    fn get_metadata(&self, key: &str) -> Result<Option<Rc<str>>> {
        Ok(self.read()?.metadata.get(key).cloned())
    }
    fn set_metadata(&self, key: &str, value: String) -> Result<()> {
        self.put_metadata(key, value)
    }
    fn declare_held(&self, name: &str, held: &Held) -> Result<()> {
        self.declare_held(name, held.clone())
    }
}
impl crate::Backend for VarStore {
    async fn get(&self, request: &Request<'_>, init: Option<Initialization<'_>>) -> Result<Tensor> {
        if let Some(init) = init.filter(|_| !self.lookup_only) {
            return self.get_or_init(request, init).await;
        }
        self.existing(request)?
            .with_context(|| format!("unknown state {}", request.name))
    }
    async fn get_existing(&self, name: &str) -> Result<Tensor> {
        self.get(name)
    }
    async fn get_mutable(&self, request: &Request<'_>, init: Option<Initialization<'_>>) -> Result<TensorMut> {
        crate::Backend::get(self, request, init).await?;
        self.get_mutable(request.name)
    }
}

#[cfg(test)]
mod capture_tests {
    use super::*;
    #[clumsy_compute_macros::test]
    async fn a_named_weight_does_not_retain_its_registry() -> Result<()> {
        let store = VarStore::new();
        let weak = Rc::downgrade(&store.state);
        let vb = crate::VarBuilder::from_store(store, DType::F32, crate::Device::Cpu);
        let weight = vb.get(&[], "gain", crate::Init::Const(3f32.into()).into()).await?;
        vb.get(&[257], "unused", Default::default()).await?;
        drop(vb);
        assert!(weak.upgrade().is_none());
        assert_eq!(clumsy_tensor::capture::state_name(&weight), Some("gain"));
        assert_eq!(weight.as_slice::<f32>()?, [3.]);
        Ok(())
    }
}
