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
/// Read-only backends ignore initialization hints and fail on missing tensors.
/// Returned values must match the request; no implicit conversion or transfer.
pub trait Backend {
    /// Fallback names for requests absent from this backend. A backend providing
    /// fallbacks must support exact `contains` queries. Explicit module bindings win.
    fn weight_bindings(&self) -> Rc<crate::StateAliases> {
        Rc::default()
    }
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
    async fn get(&self, request: &Request<'_>, init: Option<Initialization<'_>>) -> Result<Tensor>;
    async fn get_existing(&self, name: &str) -> Result<Tensor>;
    async fn get_mutable(&self, _: &Request<'_>, _: Option<Initialization<'_>>) -> Result<TensorMut> {
        bail!("backend does not support mutable buffers")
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
impl Backend for BTreeMap<Rc<str>, Tensor> {
    fn group_member(&self, name: &str) -> Result<Option<Rc<str>>> {
        Ok(self.get_key_value(name).map(|(name, _)| name.clone()))
    }
    async fn get(&self, request: &Request<'_>, _: Option<Initialization<'_>>) -> Result<Tensor> {
        map_value(self, request.name, Some(request))
    }
    async fn get_existing(&self, name: &str) -> Result<Tensor> {
        map_value(self, name, None)
    }
    fn contains(&self, name: &str) -> Result<bool> {
        Ok(self.contains_key(name))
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
trait ErasedBackend {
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
    fn execution_group(&self, name: &str) -> Result<Option<crate::ExecutionGroup>>;
    fn is_placement(&self) -> bool;
    fn check_group_declaration(&self) -> Result<()>;
    fn group_member(&self, name: &str) -> Result<Option<Rc<str>>>;
    fn allows_initialization(&self) -> bool;
    fn contains(&self, name: &str) -> Result<bool>;
    fn get_metadata(&self, name: &str) -> Result<Option<Rc<str>>>;
    fn set_metadata(&self, name: &str, value: String) -> Result<()>;
    fn declare_held(&self, name: &str, held: &crate::Held) -> Result<()>;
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
    fn execution_group(&self, name: &str) -> Result<Option<crate::ExecutionGroup>> {
        Backend::execution_group(self, name)
    }
    fn is_placement(&self) -> bool {
        Backend::is_placement(self)
    }
    fn check_group_declaration(&self) -> Result<()> {
        Backend::check_group_declaration(self)
    }
    fn group_member(&self, name: &str) -> Result<Option<Rc<str>>> {
        Backend::group_member(self, name)
    }
    fn allows_initialization(&self) -> bool {
        Backend::allows_initialization(self)
    }
    fn contains(&self, name: &str) -> Result<bool> {
        Backend::contains(self, name)
    }
    fn get_metadata(&self, name: &str) -> Result<Option<Rc<str>>> {
        Backend::get_metadata(self, name)
    }
    fn set_metadata(&self, name: &str, value: String) -> Result<()> {
        Backend::set_metadata(self, name, value)
    }
    fn declare_held(&self, name: &str, held: &crate::Held) -> Result<()> {
        Backend::declare_held(self, name, held)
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
        let groups = Backend::group_registry(&backend);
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
    pub async fn with_group<T>(
        &self,
        kind: impl Into<String>,
        build: impl AsyncFnOnce(Self) -> Result<T>,
    ) -> Result<T> {
        if self.group.is_some() {
            return self.group_work(build(self.clone())).await;
        }
        self.backend.check_group_declaration()?;
        let declaration = self.groups.begin(&self.prefix, kind.into())?;
        let variables = Self {
            group: Some(declaration.scope.clone()),
            ..self.clone()
        };
        let result = build(variables).await?;
        declaration.complete()?;
        Ok(result)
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
    pub async fn get_weight(&self, shape: &[usize], name: &str) -> Result<crate::Weight> {
        self.get_weight_with_hints(shape, name, Init::Zeros).await
    }
    pub async fn get_weight_with_hints(&self, shape: &[usize], name: &str, init: Init) -> Result<crate::Weight> {
        self.request_weight(shape, name, init, None, Role::Parameter).await
    }
    /// Look up immutable checkpoint state through the ordinary residency and
    /// placement path. Constants are never initialized from parameter recipes,
    /// tracked as trainable leaves, or exposed as mutable buffers.
    pub async fn get_constant_weight(&self, shape: &[usize], name: &str) -> Result<crate::Weight> {
        self.request_weight(shape, name, Init::Zeros, None, Role::Constant)
            .await
    }
    pub async fn get_weight_with_hints_and_policy(
        &self,
        shape: &[usize],
        name: &str,
        init: Init,
        policy: ParameterPolicy,
    ) -> Result<crate::Weight> {
        self.request_weight(shape, name, init, Some(policy), Role::Parameter)
            .await
    }
    async fn request_weight(
        &self,
        shape: &[usize],
        name: &str,
        init: Init,
        policy: Option<ParameterPolicy>,
        role: Role,
    ) -> Result<crate::Weight> {
        self.group_work(async {
            if let Some(policy) = &policy {
                policy.validate(shape)?;
            }
            let resolved = self.resolve(name)?;
            let group = self.execution_group()?;
            let request = Request {
                name: &resolved,
                shape,
                dtype: self.dtype,
                device: &self.device,
                role,
                policy,
            };
            let value = self
                .backend
                .get_weight(
                    &request,
                    if role == Role::Constant {
                        None
                    } else {
                        self.initialization(Some(self.init.unwrap_or(init)))
                    },
                    group.as_ref(),
                )
                .await?;
            ensure!(
                value.layout().dims().eq(shape.iter().copied()) && value.dtype() == self.dtype,
                "logical weight shape/dtype mismatch for {resolved}"
            );
            if !value.is_logical() {
                crate::store::validate(value.as_tensor()?, &request)?;
                ensure!(
                    role != Role::Constant || !value.as_tensor()?.requires_grad(),
                    "constant {resolved} must not require gradients"
                );
                name_value(&resolved, value.as_tensor()?)?;
            }
            if let Some(context) = &self.adaptation {
                context.record_state(self.path(name), &resolved)?;
            }
            self.record_group(&resolved)?;
            Ok(value)
        })
        .await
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
    fn record_group(&self, name: &str) -> Result<()> {
        if let Some(group) = &self.group
            && let Some(member) = self.backend.group_member(name)?
        {
            group.member(member)?;
        }
        Ok(())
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
    pub async fn get(&self, shape: &[usize], name: &str) -> Result<Tensor> {
        self.request(
            shape,
            name,
            Role::Parameter,
            Some(self.init.unwrap_or(Init::Zeros)),
            None,
        )
        .await
    }
    pub async fn get_with_policy(&self, shape: &[usize], name: &str, policy: ParameterPolicy) -> Result<Tensor> {
        self.request(
            shape,
            name,
            Role::Parameter,
            Some(self.init.unwrap_or(Init::Zeros)),
            Some(policy),
        )
        .await
    }
    pub async fn get_with_hints(&self, shape: &[usize], name: &str, init: Init) -> Result<Tensor> {
        self.request(shape, name, Role::Parameter, Some(self.init.unwrap_or(init)), None)
            .await
    }
    pub async fn get_with_hints_and_policy(
        &self,
        shape: &[usize],
        name: &str,
        init: Init,
        policy: ParameterPolicy,
    ) -> Result<Tensor> {
        self.request(
            shape,
            name,
            Role::Parameter,
            Some(self.init.unwrap_or(init)),
            Some(policy),
        )
        .await
    }
    pub async fn get_buffer(&self, shape: &[usize], name: &str, init: Init) -> Result<Tensor> {
        self.request(shape, name, Role::Buffer, Some(init), None).await
    }
    /// Retain a mutable Buffer owner. Read-only backends cannot upgrade a Tensor.
    /// Initialization is lazy and strict builders still reject missing buffers.
    pub async fn get_buffer_mut(&self, shape: &[usize], name: &str, init: Init) -> Result<TensorMut> {
        self.request_buffer_mut(shape, name, Some(init)).await
    }
    // Existing optimizer metadata requires complete moments even in a fresh store.
    pub(crate) async fn request_buffer_mut(
        &self,
        shape: &[usize],
        name: &str,
        init: Option<Init>,
    ) -> Result<TensorMut> {
        self.group_work(async {
            let resolved = self.resolve(name)?;
            let request = Request {
                name: &resolved,
                shape,
                dtype: self.dtype,
                device: &self.device,
                role: Role::Buffer,
                policy: None,
            };
            let value = self.backend.get_mutable(&request, self.initialization(init)).await?;
            crate::store::validate(value.as_tensor(), &request)?;
            ensure!(!value.requires_grad(), "optimizer buffers must be untracked");
            if let Some(context) = &self.adaptation {
                context.record_state(self.path(name), &resolved)?;
            }
            name_value(&resolved, value.as_tensor())?;
            Ok(value)
        })
        .await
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
    pub async fn get_existing(&self, name: &str) -> Result<Tensor> {
        self.group_work(async {
            let resolved = self.resolve(name)?;
            let tensor = self.backend.get_existing(&resolved).await?;
            ensure!(
                tensor.device().same_device(&self.device.as_ref()),
                "execution owner mismatch for {resolved}"
            );
            if let Some(context) = &self.adaptation {
                context.record_state(self.path(name), &resolved)?;
            }
            name_value(&resolved, &tensor)?;
            self.record_group(&resolved)?;
            Ok(tensor)
        })
        .await
    }
    async fn request(
        &self,
        shape: &[usize],
        name: &str,
        role: Role,
        init: Option<Init>,
        policy: Option<ParameterPolicy>,
    ) -> Result<Tensor> {
        self.group_work(async {
            if let Some(policy) = &policy {
                policy.validate(shape)?;
            }
            let resolved = self.resolve(name)?;
            let request = Request {
                name: &resolved,
                shape,
                dtype: self.dtype,
                device: &self.device,
                role,
                policy,
            };
            let value = self.backend.get(&request, self.initialization(init)).await?;
            crate::store::validate(&value, &request)?;
            if let Some(context) = &self.adaptation {
                context.record_state(self.path(name), &resolved)?;
            }
            name_value(&resolved, &value)?;
            if role != Role::Buffer {
                self.record_group(&resolved)?;
            }
            Ok(value)
        })
        .await
    }
    fn initialization(&self, init: Option<Init>) -> Option<Initialization<'_>> {
        if self.backend.allows_initialization() {
            init.map(|recipe| Initialization { recipe, rng: &self.rng })
        } else {
            None
        }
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
