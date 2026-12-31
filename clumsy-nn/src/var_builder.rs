//! Construction-time lookup policy. No backend or string lookup belongs in forward.
use crate::{
    DType,
    Device,
    Init,
    ParameterPolicy,
    Result,
    Rng,
    Role,
    Tensor,
    TensorMut,
    VarStore,
};
use anyhow::{
    Context,
    bail,
    ensure,
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;
use std::{
    collections::BTreeMap,
    fmt,
    rc::Rc,
};

pub struct Request<'a> {
    pub name: &'a str,
    pub shape: &'a [usize],
    pub dtype: DType,
    pub device: &'a Device,
    pub role: Role,
    pub policy: Option<ParameterPolicy>,
}
/// A recipe bound to the construction sequence, passed only to creation backends.
#[derive(Clone, Copy)]
pub struct Initialization<'a> {
    pub recipe: Init,
    pub rng: &'a Rng,
}
/// Parameter creation and optimizer declarations travel together. Constants
/// come from the source, never from a recipe (including `VarBuilder::with_init`).
#[derive(Clone, Debug)]
pub enum WeightOptions {
    Parameter {
        init: Init,
        policy: Option<ParameterPolicy>,
    },
    Constant,
}
impl Default for WeightOptions {
    fn default() -> Self {
        Init::Zeros.into()
    }
}
impl From<Init> for WeightOptions {
    fn from(init: Init) -> Self {
        Self::Parameter { init, policy: None }
    }
}

/// Synchronous capabilities of a [`Backend`]. Implement this trait even if the
/// default (lookup-only, no aliases, groups local to the builder) is sufficient.
pub trait BackendInfo {
    /// Fallback names for requests absent from this backend. A backend providing
    /// fallbacks must support exact `contains` queries. Explicit module bindings win.
    fn weight_bindings(&self) -> Rc<crate::StateAliases> {
        Rc::default()
    }
    fn execution_group(&self, _: &str) -> Result<Option<crate::ExecutionGroup>> {
        Ok(None)
    }
    fn is_placement(&self) -> bool {
        false
    }
    fn check_group_declaration(&self) -> Result<()> {
        Ok(())
    }

    /// Share declarations across builders over this owner. The default keeps a
    /// registry local to each root builder; VarStore supplies its shared registry.
    fn group_registry(&self) -> crate::ResidencyGroups {
        crate::ResidencyGroups::new()
    }
    /// Canonical weight dependency after a successful lookup. Read-only backends
    /// without aliases use the default; stateful backends must exclude buffers.
    fn group_member(&self, name: &str) -> Result<Option<Rc<str>>> {
        Ok(Some(name.into()))
    }
    /// Whether a missing request may consume its initializer. Checkpoint sources
    /// remain lookup-only even when a layer supplies or overrides a recipe.
    fn allows_initialization(&self) -> bool {
        false
    }
    fn contains(&self, _: &str) -> Result<bool> {
        bail!("backend does not support presence queries")
    }
    fn get_metadata(&self, _: &str) -> Result<Option<Rc<str>>> {
        bail!("backend does not support metadata reads")
    }
    fn set_metadata(&self, _: &str, _: String) -> Result<()> {
        bail!("backend does not support metadata writes")
    }
    /// Say what the value under `name` holds of a larger one, as
    /// [`VarStore::declare_held`](crate::VarStore::declare_held) does.
    fn declare_held(&self, _: &str, _: &crate::Held) -> Result<()> {
        bail!("backend does not describe values that are held in part")
    }
}
/// Read-only backends ignore initialization hints and fail on missing tensors.
/// Returned values must match the request; no implicit conversion or transfer.
pub trait Backend: BackendInfo {
    /// Ordinary backends return direct resident weights. Placement backends bind
    /// logical descriptors and reject callers that require Tensors during discovery.
    async fn get_weight(
        &self,
        request: &Request<'_>,
        init: Option<Initialization<'_>>,
        _: Option<&crate::ExecutionGroup>,
    ) -> Result<crate::Weight> {
        Ok(self.get(request, init).await?.into())
    }
    async fn get(&self, request: &Request<'_>, init: Option<Initialization<'_>>) -> Result<Tensor>;
    async fn get_existing(&self, name: &str) -> Result<Tensor>;
    async fn get_mutable(&self, _: &Request<'_>, _: Option<Initialization<'_>>) -> Result<TensorMut> {
        bail!("backend does not support mutable buffers")
    }
}
impl BackendInfo for BTreeMap<Rc<str>, Tensor> {
    fn group_member(&self, name: &str) -> Result<Option<Rc<str>>> {
        Ok(self.get_key_value(name).map(|(name, _)| name.clone()))
    }
    fn contains(&self, name: &str) -> Result<bool> {
        Ok(self.contains_key(name))
    }
}
impl Backend for BTreeMap<Rc<str>, Tensor> {
    async fn get(&self, request: &Request<'_>, _: Option<Initialization<'_>>) -> Result<Tensor> {
        map_value(self, request.name, Some(request))
    }
    async fn get_existing(&self, name: &str) -> Result<Tensor> {
        map_value(self, name, None)
    }
}

fn map_value(map: &BTreeMap<Rc<str>, Tensor>, name: &str, request: Option<&Request<'_>>) -> Result<Tensor> {
    let (key, value) = map
        .get_key_value(name)
        .with_context(|| format!("missing checkpoint value {name}"))?;
    if let Some(request) = request {
        crate::store::validate(value, request)?;
    }
    name_value(key, value)?;
    Ok(value.clone())
}

// Only builder storage erases backend futures; author implementations remain
// concrete and may borrow request fields, initialization state and the owner.
trait ErasedBackend: BackendInfo {
    fn get_weight<'a>(
        &'a self,
        request: &'a Request<'_>,
        init: Option<Initialization<'a>>,
        group: Option<&'a crate::ExecutionGroup>,
    ) -> LocalBoxFuture<'a, Result<crate::Weight>>;
    fn get<'a>(
        &'a self,
        request: &'a Request<'_>,
        init: Option<Initialization<'a>>,
    ) -> LocalBoxFuture<'a, Result<Tensor>>;
    fn get_existing<'a>(&'a self, name: &'a str) -> LocalBoxFuture<'a, Result<Tensor>>;
    fn get_mutable<'a>(
        &'a self,
        request: &'a Request<'_>,
        init: Option<Initialization<'a>>,
    ) -> LocalBoxFuture<'a, Result<TensorMut>>;
}
impl<B: Backend> ErasedBackend for B {
    fn get_weight<'a>(
        &'a self,
        request: &'a Request<'_>,
        init: Option<Initialization<'a>>,
        group: Option<&'a crate::ExecutionGroup>,
    ) -> LocalBoxFuture<'a, Result<crate::Weight>> {
        Backend::get_weight(self, request, init, group).boxed_local()
    }
    fn get<'a>(
        &'a self,
        request: &'a Request<'_>,
        init: Option<Initialization<'a>>,
    ) -> LocalBoxFuture<'a, Result<Tensor>> {
        Backend::get(self, request, init).boxed_local()
    }
    fn get_existing<'a>(&'a self, name: &'a str) -> LocalBoxFuture<'a, Result<Tensor>> {
        Backend::get_existing(self, name).boxed_local()
    }
    fn get_mutable<'a>(
        &'a self,
        request: &'a Request<'_>,
        init: Option<Initialization<'a>>,
    ) -> LocalBoxFuture<'a, Result<TensorMut>> {
        Backend::get_mutable(self, request, init).boxed_local()
    }
}

#[derive(Clone)]
pub struct VarBuilder {
    backend: Rc<dyn ErasedBackend>,
    prefix: Rc<str>,
    bindings: Rc<crate::StateAliases>,
    fallbacks: Rc<crate::StateAliases>,
    dtype: DType,
    device: Device,
    init: Option<Init>,
    projection_policy: Option<crate::linear::ProjectionPolicy>,
    pub(crate) packed_decode: bool,
    rng: Rng,
    adaptation: Option<Rc<crate::adaptation::BuildContext>>,
    pub(crate) rebound_lora: Option<Rc<BTreeMap<String, crate::LoraState>>>,
    groups: crate::ResidencyGroups,
    group: Option<Rc<crate::groups::GroupScope>>,
    tuning: Option<crate::tuning::ProfileContext>,
}
impl VarBuilder {
    pub fn new(backend: impl Backend + 'static, dtype: DType, device: Device) -> Self {
        let groups = backend.group_registry();
        let fallbacks = backend.weight_bindings();
        Self {
            backend: Rc::new(backend),
            prefix: Rc::from(""),
            bindings: Rc::default(),
            fallbacks,
            dtype,
            device,
            init: None,
            projection_policy: None,
            packed_decode: false,
            rng: Rng::new(0),
            adaptation: None,
            rebound_lora: None,
            groups,
            group: None,
            tuning: crate::tuning::construction_context(),
        }
    }
    /// Retain name resolution and compute policy, but not the placement backend,
    /// its tensors, or a group lease. Each replay supplies its own local leaves.
    pub(crate) fn rebinder(
        &self,
        owner: Device,
    ) -> impl Fn(BTreeMap<Rc<str>, Tensor>, BTreeMap<String, crate::LoraState>) -> Self + use<> {
        let (prefix, bindings, tuning) = (self.prefix.clone(), self.bindings.clone(), self.tuning.clone());
        let fallbacks = self.fallbacks.clone();
        let (dtype, projection_policy, packed_decode) = (self.dtype, self.projection_policy, self.packed_decode);
        move |weights, factors| Self {
            prefix: prefix.clone(),
            bindings: bindings.clone(),
            fallbacks: fallbacks.clone(),
            tuning: tuning.clone(),
            projection_policy,
            packed_decode,
            rebound_lora: Some(Rc::new(factors)),
            ..Self::new(weights, dtype, owner.clone())
        }
    }
    /// Strict dense inference weights from unmodified single-file or sharded sources.
    /// Caller constructors provide geometry, bindings and roles; this device is the
    /// only owner. Each requested value is loaded once and retained, not evicted.
    /// Missing values never initialize. Shape-free first access defaults to Parameter.
    /// No implicit dtype conversion, encoded-format guess or placement-file lookup.
    pub fn from_archive(source: crate::SourceArchive<'static>, dtype: DType, device: Device) -> Self {
        Self::new(
            crate::weights::Weights::new(source, VarStore::new(), device.clone()),
            dtype,
            device,
        )
    }
    /// Strict resident weights with mutable training ownership and cotangents in
    /// the parameter dtype. The returned store owns the same leaves used by the
    /// builder, for optimizer selection and checkpointing; tied requests load once.
    pub fn from_archive_for_training(
        source: crate::SourceArchive<'static>,
        dtype: DType,
        device: Device,
    ) -> Result<(Self, VarStore)> {
        ensure!(
            crate::DTypeCapabilities::supports_gradient_dtype(dtype, dtype),
            "parameter dtype does not support native cotangents"
        );
        let store = VarStore::for_training()?;
        let variables = Self::new(
            crate::weights::Weights::new(source, store.clone(), device.clone()),
            dtype,
            device,
        );
        Ok((variables, store))
    }
    /// Plain weights accepting either the requested dtype or one explicitly
    /// declared source dtype. Conversion uses Tensor's CPU cast before one final
    /// device upload; other dtypes, missing values and shape mismatches still fail.
    /// Scoped names and bindings retain canonical sharing in the same backend.
    pub fn from_archive_with_cast(
        source: crate::SourceArchive<'static>,
        source_dtype: DType,
        dtype: DType,
        device: Device,
    ) -> Self {
        Self::new(
            crate::weights::Weights::new(source, VarStore::new(), device.clone()).with_cast(source_dtype, dtype),
            dtype,
            device,
        )
    }
    /// Fresh stores initialize missing values from layer hints. Stores returned
    /// by checkpoint loading remain lookup-only, including through clones.
    pub fn from_store(store: VarStore, dtype: DType, device: Device) -> Self {
        Self::new(store, dtype, device)
    }
    /// Bind an intentionally complete in-memory store without filling gaps.
    /// Checkpoint-loaded stores already have this behavior with from_store.
    pub fn from_existing(store: VarStore, dtype: DType, device: Device) -> Self {
        Self::new(store.into_existing(), dtype, device)
    }
    /// Bind alternative values for a functional evaluation of a resident module.
    ///
    /// Supply one tensor per [`crate::Parameters::active`] variable, in that order.
    /// The strict builder retains those handles (including their autograd history)
    /// and the selection's aliases. Excluded parameters are fixed at their detached
    /// values. No missing weights are initialized and no live parameters are set.
    /// All selected parameters must have one dtype and device.
    pub fn from_parameters(parameters: &crate::Parameters, values: &[Tensor]) -> Result<Self> {
        let first = parameters
            .iter()
            .next()
            .context("empty parameter selection")?
            .variable()
            .tensor();
        let mut weights = BTreeMap::new();
        let mut values = values.iter();
        for parameter in parameters {
            let variable = parameter.variable();
            let original = variable.tensor();
            ensure!(
                original.dtype() == first.dtype() && original.device().same_device(&first.device()),
                "functional parameters must share dtype and device"
            );
            let value = if parameter.options().enabled {
                let value = values
                    .next()
                    .with_context(|| format!("missing value for {}", variable.name()))?;
                ensure!(
                    value.format() == original.format()
                        && value.device().same_device(&original.device())
                        && value.layout().dims().eq(original.layout().dims()),
                    "functional parameter mismatch for {}",
                    variable.name()
                );
                value.clone()
            } else {
                original.detach()
            };
            weights.insert(variable.shared_name(), value);
        }
        ensure!(values.next().is_none(), "too many functional parameter values");
        let mut builder = Self::new(weights, first.dtype(), first.device().to_owned());
        builder.fallbacks = Rc::new(parameters.aliases());
        Ok(builder)
    }
    pub(crate) fn with_adaptation(mut self, context: Rc<crate::adaptation::BuildContext>) -> Self {
        self.adaptation = Some(context);
        self
    }
    pub(crate) fn adaptation(&self) -> Option<&Rc<crate::adaptation::BuildContext>> {
        self.adaptation.as_ref()
    }
    /// Retain an optional model tuning context through derived builders. Paths
    /// resolve during construction; forward calls retain numeric context handles.
    /// Tuning effort remains controlled by Tensor's `do_tuning` scope. Sparse
    /// prediction additionally requires an explicitly bound workload coordinate.
    pub fn with_tuning_profile(mut self, profile: &crate::tuning::ModelProfile) -> Self {
        let context = profile.context();
        self.tuning = Some(if self.prefix.is_empty() {
            context
        } else {
            context.child(self.prefix.to_string())
        });
        self
    }
    /// A composite retains this handle and exposes it through
    /// `ModuleImpl::tuning_context` so direct operations share its forward scope.
    pub fn tuning_context(&self) -> Option<&crate::tuning::ProfileContext> {
        self.tuning.as_ref()
    }
    /// Select AbsMax/Value for tensorwide FP8 Linear weights, DynamicRows for
    /// tensorwide E4M3FN with per-token activation scales, or DynamicGroups for
    /// block-scaled E4M3FN. HF tensorwide placement builders select DynamicRows
    /// automatically. Other weights retain their existing dispatch, including dense
    /// tied output heads. Derived builders inherit the policy across prefixes,
    /// bindings and groups. This execution choice is not serialized with state;
    /// reapply it when constructing a model from a checkpoint.
    pub fn with_fp8_compute(mut self, activation_scale: crate::Fp8Scale) -> Result<Self> {
        self.projection_policy = Some(crate::linear::ProjectionPolicy::encoded(activation_scale)?);
        Ok(self)
    }
    /// Prepare FP8 Linear weights from dense BF16/F32 canonical parameters on
    /// every forward, retaining their optimizer ownership and tied identities.
    /// All constructed Linear weights must be dense BF16/F32. Existing encoded
    /// or other weight types fail construction. The selected format and scale
    /// policies use the existing logical-value STE and replace any prior FP8
    /// execution policy on this builder. Reapply the policy after loading state.
    pub fn with_fp8_training(
        mut self,
        format: clumsy_tensor::QuantizedFormat,
        activation_scale: crate::Fp8Scale,
        weight_scale: crate::Fp8Scale,
    ) -> Result<Self> {
        self.projection_policy = Some(crate::linear::ProjectionPolicy::training(
            format,
            activation_scale,
            weight_scale,
        )?);
        Ok(self)
    }
    pub(crate) fn projection_policy(&self) -> Option<crate::linear::ProjectionPolicy> {
        self.projection_policy
    }
    /// Use the specified direct GGML encoder on each Linear weight at forward
    /// time. Activations stay dense and the optimizer owns the BF16/F32 weight.
    /// Scope this builder to projections whose rows fit the format's blocks;
    /// other shapes are rejected rather than trained with different arithmetic.
    #[cfg(feature = "ggml")]
    pub fn with_weight_qat(mut self, format: clumsy_tensor::QuantizedFormat) -> Result<Self> {
        clumsy_tensor::Direct::validate(format)?;
        self.projection_policy = Some(crate::linear::ProjectionPolicy::WeightTraining(format));
        Ok(self)
    }
    /// Train Linear layers through temporary block-scaled E4M3FN operands while
    /// retaining their dense BF16/F32 canonical parameters and optimizer state.
    pub fn with_fp8_block_training(mut self) -> Result<Self> {
        self.projection_policy = Some(crate::linear::ProjectionPolicy::Fp8BlockTraining);
        Ok(self)
    }
    /// Override parameter recipes only. Buffer defaults and the source's
    /// permission to initialize missing state are unchanged.
    /// This includes Linear bias and takes precedence over with_linear_init.
    /// Use crate::with_linear_init for matrix-only recipes such as Kaiming.
    pub fn with_init(mut self, init: Init) -> Self {
        self.init = Some(init);
        self
    }
    /// Resolve an override at the layer when its storage axes differ from `Init`'s.
    pub(crate) fn take_init(&mut self) -> Option<Init> {
        self.init.take()
    }
    /// A fresh builder starts at seed zero. Supply a shared handle for seeded
    /// construction; all derived builders retain it, including prefix changes.
    pub fn with_rng(mut self, rng: Rng) -> Self {
        self.rng = rng;
        self
    }
    pub fn rng(&self) -> &Rng {
        &self.rng
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn prefix(&self) -> &str {
        &self.prefix
    }
    pub fn allows_initialization(&self) -> bool {
        self.backend.allows_initialization()
    }
    pub(crate) fn is_placement(&self) -> bool {
        self.backend.is_placement()
    }
    /// Declare a co-residency group before requesting state. An inherited parent
    /// wins; sibling builders from the original ungrouped builder stay independent.
    /// Membership publishes only after the callback succeeds. Escaped scoped
    /// builders reject subsequent state requests. This does not acquire memory.
    ///
    /// Builders nest a group inside a group all the way down a model, and each
    /// runs once, at construction. The whole future is erased, so a model's
    /// load future holds one pointer per nested module instead of that
    /// module's builder.
    pub fn with_group<'a, T: 'a>(
        self,
        kind: impl Into<Rc<str>> + 'a,
        build: impl AsyncFnOnce(Self) -> Result<T> + 'a,
    ) -> LocalBoxFuture<'a, Result<T>> {
        async move {
            if self.group.is_some() {
                return self.group_work(build(self.clone())).await;
            }
            self.backend.check_group_declaration()?;
            let declaration = self.groups.begin(self.prefix.clone(), kind.into())?;
            let variables = Self {
                group: Some(declaration.scope.clone()),
                ..self
            };
            let result = build(variables).await?;
            declaration.complete()?;
            Ok(result)
        }
        .boxed_local()
    }
    pub fn residency_groups(&self) -> Result<Vec<crate::ResidencyGroup>> {
        self.groups.snapshot()
    }
    /// Retain this handle in a grouped custom module's ModuleImpl::execution_group
    /// hook. Ordinary resident builders need no preparation handle.
    pub fn execution_group(&self) -> Result<Option<crate::ExecutionGroup>> {
        self.group_request(|| {
            self.group
                .as_ref()
                .map(|group| self.backend.execution_group(group.id()))
                .transpose()
                .map(Option::flatten)
        })
    }
    fn group_request<T>(&self, action: impl FnOnce() -> Result<T>) -> Result<T> {
        if let Some(group) = &self.group {
            group.check_open()?;
        }
        let result = action();
        if result.is_err()
            && let Some(group) = &self.group
        {
            group.poison();
        }
        result
    }
    async fn group_work<T>(&self, work: impl core::future::Future<Output = Result<T>>) -> Result<T> {
        self.group_request(|| Ok(()))?;
        let result = work.await;
        self.group_request(|| result)
    }
    pub fn with_dtype(&self, dtype: DType) -> Self {
        Self { dtype, ..self.clone() }
    }
    pub fn with_device(&self, device: Device) -> Self {
        Self { device, ..self.clone() }
    }
    pub fn root(&self) -> Self {
        Self {
            prefix: Rc::from(""),
            tuning: self.tuning.as_ref().map(crate::tuning::ProfileContext::root),
            ..self.clone()
        }
    }
    pub fn pp(&self, component: impl fmt::Display) -> Self {
        let component = component.to_string();
        if component.is_empty() {
            return self.clone();
        }
        Self {
            prefix: self.path(&component).into(),
            tuning: self.tuning.as_ref().map(|context| context.child(component)),
            ..self.clone()
        }
    }
    /// Bind module-local names to canonical store names. Bindings are resolved
    /// once during construction; a node's diagnostic name is not a parameter name.
    pub fn with_bindings(&self, bindings: &BTreeMap<String, Rc<str>>) -> Result<Self> {
        if bindings.is_empty() {
            return Ok(self.clone());
        }
        let mut merged = (*self.bindings).clone();
        for (local, canonical) in bindings {
            crate::store::valid_name(local)?;
            crate::store::valid_name(canonical)?;
            merged.insert(self.path(local).into(), canonical.clone());
        }
        Ok(Self {
            bindings: Rc::new(merged),
            ..self.clone()
        })
    }
    pub(crate) fn path(&self, name: &str) -> String {
        if self.prefix.is_empty() {
            name.into()
        } else if name.is_empty() {
            self.prefix.to_string()
        } else {
            format!("{}.{name}", self.prefix)
        }
    }
    pub(crate) fn resolve(&self, name: &str) -> Result<Rc<str>> {
        let path = self.path(name);
        if let Some(key) = self.bindings.get(path.as_str()) {
            return Ok(key.clone());
        }
        if let Some(key) = self.fallbacks.get(path.as_str())
            && !self.backend.contains(&path)?
        {
            return Ok(key.clone());
        }
        Ok(path.into())
    }
    /// Bind a resident or logical weight. The default is a parameter with a
    /// zero initializer and no policy declaration. Use `init.into()` for a recipe.
    pub fn get_weight(
        &self,
        shape: &[usize],
        name: &str,
        options: WeightOptions,
    ) -> impl Future<Output = Result<crate::Weight>> {
        self.request(shape, name, StateOptions::Weight(options))
    }
    /// Like [`Self::get_weight`], but require a resident tensor. Placement
    /// discovery rejects this request rather than binding a logical descriptor.
    pub fn get(&self, shape: &[usize], name: &str, options: WeightOptions) -> impl Future<Output = Result<Tensor>> {
        self.request(shape, name, StateOptions::Weight(options))
    }
    pub fn get_buffer(&self, shape: &[usize], name: &str, init: Init) -> impl Future<Output = Result<Tensor>> {
        self.request(shape, name, StateOptions::Buffer(Some(init)))
    }
    /// Retain a mutable Buffer owner. Read-only backends cannot upgrade a Tensor.
    /// Initialization is lazy and strict builders still reject missing buffers.
    pub fn get_buffer_mut(&self, shape: &[usize], name: &str, init: Init) -> impl Future<Output = Result<TensorMut>> {
        self.request_buffer_mut(shape, name, Some(init))
    }
    // Existing optimizer metadata requires complete moments even in a fresh store.
    pub(crate) fn request_buffer_mut(
        &self,
        shape: &[usize],
        name: &str,
        init: Option<Init>,
    ) -> impl Future<Output = Result<TensorMut>> {
        self.request(shape, name, StateOptions::Buffer(init))
    }
    /// Describe the buffer under `name` as holding what a parameter holds of its value.
    pub(crate) fn declare_held(&self, name: &str, held: &crate::Held) -> Result<()> {
        self.backend.declare_held(&self.resolve(name)?, held)
    }
    pub fn contains(&self, name: &str) -> Result<bool> {
        let resolved = self.resolve(name)?;
        let present = self.backend.contains(&resolved)?;
        if let Some(context) = &self.adaptation {
            context.record_presence(self.path(name), &resolved, present)?;
        }
        Ok(present)
    }
    /// Metadata uses the prefix only; tensor bindings never redirect host state.
    /// Serialization happens before entering the backend's registry borrow.
    pub fn set_metadata<T: serde::Serialize + ?Sized>(&self, key: &str, value: &T) -> Result<()> {
        let value = serde_json::to_string(value)?;
        let key = self.path(key);
        self.backend.set_metadata(&key, value)?;
        if let Some(context) = &self.adaptation {
            context.record_metadata_write(&key)?;
        }
        Ok(())
    }
    pub fn get_metadata<T: serde::de::DeserializeOwned>(&self, key: &str) -> Result<Option<T>> {
        let key = self.path(key);
        let value = self.backend.get_metadata(&key)?;
        if let Some(context) = &self.adaptation {
            context.record_metadata(&key, value.is_some())?;
        }
        value
            .map(|value| serde_json::from_str(&value).with_context(|| format!("metadata {key}")))
            .transpose()
    }
    /// Shape/dtype-free lookup for explicit graph edges; still enforces the target
    /// execution owner. An absent value cannot be initialized without a shape.
    pub fn get_existing(&self, name: &str) -> impl Future<Output = Result<Tensor>> {
        self.lookup(name, None, async move |resolved| {
            let tensor = self.backend.get_existing(resolved).await?;
            ensure!(
                tensor.device().same_device(&self.device.as_ref()),
                "execution owner mismatch for {resolved}"
            );
            Ok(tensor)
        })
    }
    async fn request<T: Requested>(&self, shape: &[usize], name: &str, options: StateOptions) -> Result<T> {
        let (role, init, policy) = match options {
            StateOptions::Weight(WeightOptions::Parameter { init, policy }) => {
                (Role::Parameter, Some(self.init.unwrap_or(init)), policy)
            }
            StateOptions::Weight(WeightOptions::Constant) => (Role::Constant, None, None),
            StateOptions::Buffer(init) => (Role::Buffer, init, None),
        };
        // Resolving a fallback can record source presence for later imports.
        // Reject bad declarations before that first backend query.
        if let Some(policy) = &policy {
            self.group_request(|| policy.validate(shape))?;
        }
        self.lookup(name, Some(role), async |resolved| {
            let request = Request {
                name: resolved,
                shape,
                dtype: self.dtype,
                device: &self.device,
                role,
                policy,
            };
            let value = T::load(self, &request, self.initialization(init)).await?;
            if let Some(tensor) = value.resident() {
                crate::store::validate(tensor, &request)?;
                ensure!(
                    role != Role::Constant || !tensor.requires_grad(),
                    "constant {resolved} must not require gradients"
                );
            }
            Ok(value)
        })
        .await
    }
    fn lookup<T: Requested>(
        &self,
        name: &str,
        role: Option<Role>,
        load: impl AsyncFnOnce(&str) -> Result<T>,
    ) -> impl Future<Output = Result<T>> {
        self.group_work(async move {
            let resolved = self.resolve(name)?;
            let value = load(&resolved).await?;
            if let Some(context) = &self.adaptation {
                context.record_state(self.path(name), &resolved)?;
            }
            if let Some(tensor) = value.resident() {
                name_value(&resolved, tensor)?;
            }
            // A raw map has no stored roles. For shape-free reads only the
            // backend knows whether the resolved name denotes a buffer.
            if role != Some(Role::Buffer)
                && let Some(group) = &self.group
                && let Some(member) = self.backend.group_member(&resolved)?
            {
                group.member(member)?;
            }
            Ok(value)
        })
    }
    fn initialization(&self, init: Option<Init>) -> Option<Initialization<'_>> {
        if self.backend.allows_initialization() {
            init.map(|recipe| Initialization { recipe, rng: &self.rng })
        } else {
            None
        }
    }
}

enum StateOptions {
    Weight(WeightOptions),
    Buffer(Option<Init>),
}

// The requested handle selects the backend call before discovery has side
// effects. In particular a TensorMut cannot be recovered from a Weight.
trait Requested: Sized {
    async fn load<'a>(
        builder: &'a VarBuilder,
        request: &'a Request<'_>,
        init: Option<Initialization<'a>>,
    ) -> Result<Self>;
    fn resident(&self) -> Option<&Tensor>;
}
impl Requested for Tensor {
    fn load<'a>(
        builder: &'a VarBuilder,
        request: &'a Request<'_>,
        init: Option<Initialization<'a>>,
    ) -> impl Future<Output = Result<Self>> {
        builder.backend.get(request, init)
    }
    fn resident(&self) -> Option<&Tensor> {
        Some(self)
    }
}
impl Requested for TensorMut {
    async fn load<'a>(
        builder: &'a VarBuilder,
        request: &'a Request<'_>,
        init: Option<Initialization<'a>>,
    ) -> Result<Self> {
        let value = builder.backend.get_mutable(request, init).await?;
        ensure!(!value.requires_grad(), "optimizer buffers must be untracked");
        Ok(value)
    }
    fn resident(&self) -> Option<&Tensor> {
        Some(self.as_tensor())
    }
}
impl Requested for crate::Weight {
    async fn load<'a>(
        builder: &'a VarBuilder,
        request: &'a Request<'_>,
        init: Option<Initialization<'a>>,
    ) -> Result<Self> {
        let group = builder.execution_group()?;
        let value = builder.backend.get_weight(request, init, group.as_ref()).await?;
        if value.is_logical() {
            ensure!(
                value.layout().dims().eq(request.shape.iter().copied()) && value.dtype() == request.dtype,
                "logical weight shape/dtype mismatch for {}",
                request.name
            );
        }
        Ok(value)
    }
    fn resident(&self) -> Option<&Tensor> {
        self.direct()
    }
}

// VarStore already supplies canonical names, including aliases and bindings.
// Read-only/custom backends can return unnamed values; label those on retrieval.
#[inline]
fn name_value(name: &Rc<str>, value: &Tensor) -> Result<()> {
    if clumsy_tensor::capture::state_name(value).is_none() {
        clumsy_tensor::capture::name_state(name.clone(), value)?;
    }
    Ok(())
}
