//! Typed construction, erased whole-module execution. No manual vtable or unsafe Send/Sync.
use crate::{
    Result,
    Signature,
    Tensor,
    VarBuilder,
};
use anyhow::{
    Context,
    ensure,
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;
use serde::{
    Deserialize,
    Serialize,
    de::DeserializeOwned,
};
use serde_json::Value;
use std::collections::BTreeMap;
pub(crate) mod typed;
pub use typed::{
    ModuleImpl,
    ModuleOutput,
    ModuleParameters,
};

/// User-facing forward returns the concrete result, not an output-vector protocol.
/// `#[module]` implements ModuleImpl and obtains this interface automatically.
/// Dynamic graph implementations may override forward_into to reuse workspace.
pub trait Module {
    type Output: ModuleOutput;
    fn signature(&self) -> Signature;
    /// Validate inputs without numerical reads and identify one constructor group.
    /// Ungrouped containers retain explicit scheduling of their child modules.
    fn placement_group(&self, _inputs: &[Tensor]) -> Result<Option<crate::ExecutionGroup>> {
        Ok(None)
    }
    async fn forward(&self, inputs: &[Tensor]) -> Result<Self::Output> {
        self.forward_t(inputs, false).await
    }
    async fn forward_t(&self, inputs: &[Tensor], train: bool) -> Result<Self::Output> {
        let signature = self.signature();
        ensure!(
            inputs.len() == signature.inputs.len(),
            "module expects inputs {:?}, got {}",
            signature.inputs,
            inputs.len()
        );
        let mut outputs = Vec::with_capacity(signature.outputs.len());
        self.forward_into(inputs, &mut outputs, train).await?;
        ensure!(
            outputs.len() == signature.outputs.len(),
            "module expects outputs {:?}, got {}",
            signature.outputs,
            outputs.len()
        );
        Self::Output::from_vec(outputs)
    }
    /// Evaluate one borrowed input, preserving this module's output type.
    /// Return the forward future directly rather than nesting another async state machine.
    #[inline]
    fn forward_single(&self, input: &Tensor) -> impl std::future::Future<Output = Result<Self::Output>> {
        self.forward(std::slice::from_ref(input))
    }
    /// Forward one borrowed input with an explicit training mode.
    #[inline]
    async fn forward_single_t(&self, input: &Tensor, train: bool) -> Result<Self::Output> {
        self.forward_t(std::slice::from_ref(input), train).await
    }
    async fn forward_into(&self, inputs: &[Tensor], outputs: &mut Vec<Tensor>, train: bool) -> Result<()>;
    /// Export this forward using its automatic typed boundary and optional state.
    async fn capture(&self, inputs: &[Tensor]) -> Result<crate::capture::Captured<Self::Output>>
    where
        Self::Output: clumsy_tensor::TensorOutputs,
    {
        crate::capture::with_capture(self.forward(inputs)).await
    }
}

// Only this private boundary boxes the borrowed execution future. No temporary
// Vec is introduced for a Tensor/[Tensor; N] result or unsafe cast involved.
trait ErasedModule {
    fn invoke<'a>(
        &'a self,
        inputs: &'a [Tensor],
        outputs: &'a mut Vec<Tensor>,
        train: bool,
    ) -> LocalBoxFuture<'a, Result<()>>;
    fn placement_group(&self, inputs: &[Tensor]) -> Result<Option<crate::ExecutionGroup>>;
}
impl<M: Module> ErasedModule for M {
    fn invoke<'a>(
        &'a self,
        inputs: &'a [Tensor],
        outputs: &'a mut Vec<Tensor>,
        train: bool,
    ) -> LocalBoxFuture<'a, Result<()>> {
        self.forward_into(inputs, outputs, train).boxed_local()
    }
    fn placement_group(&self, inputs: &[Tensor]) -> Result<Option<crate::ExecutionGroup>> {
        Module::placement_group(self, inputs)
    }
}
pub struct DynModule {
    module: Box<dyn ErasedModule>,
    signature: Signature,
}
impl DynModule {
    pub fn new(module: impl Module + 'static) -> Self {
        let signature = module.signature();
        Self {
            module: Box::new(module),
            signature,
        }
    }
    pub fn signature(&self) -> &Signature {
        &self.signature
    }
    pub async fn forward_into(&self, inputs: &[Tensor], outputs: &mut Vec<Tensor>, train: bool) -> Result<()> {
        outputs.clear();
        clumsy_tensor::capture::evaluation(train)?;
        ensure!(
            inputs.len() == self.signature().inputs.len(),
            "module expects {} inputs {:?}, got {}",
            self.signature().inputs.len(),
            self.signature().inputs,
            inputs.len()
        );
        let result = self.module.invoke(inputs, outputs, train).await.and_then(|()| {
            ensure!(
                outputs.len() == self.signature().outputs.len(),
                "module returned {} outputs, expected {}",
                outputs.len(),
                self.signature().outputs.len()
            );
            Ok(())
        });
        if result.is_err() {
            outputs.clear();
        }
        result
    }
    pub async fn forward(&self, inputs: &[Tensor], train: bool) -> Result<Vec<Tensor>> {
        let mut outputs = Vec::with_capacity(self.signature().outputs.len());
        self.forward_into(inputs, &mut outputs, train).await?;
        Ok(outputs)
    }
    /// Evaluate one borrowed input; the module may return multiple outputs.
    pub async fn forward_single(&self, input: &Tensor) -> Result<Vec<Tensor>> {
        self.forward(std::slice::from_ref(input), false).await
    }
    /// Forward one borrowed input with an explicit training mode.
    pub async fn forward_single_t(&self, input: &Tensor, train: bool) -> Result<Vec<Tensor>> {
        self.forward(std::slice::from_ref(input), train).await
    }
}
impl std::fmt::Debug for DynModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynModule")
            .field("signature", &self.signature())
            .finish_non_exhaustive()
    }
}
impl Module for DynModule {
    type Output = Vec<Tensor>;
    fn signature(&self) -> Signature {
        self.signature.clone()
    }
    async fn forward_into(&self, inputs: &[Tensor], outputs: &mut Vec<Tensor>, train: bool) -> Result<()> {
        DynModule::forward_into(self, inputs, outputs, train).await
    }
    fn placement_group(&self, inputs: &[Tensor]) -> Result<Option<crate::ExecutionGroup>> {
        self.module.placement_group(inputs)
    }
}

/// A stable namespaced key/version plus typed JSON configuration. The name of a
/// Rust type is never used as a persistent identity. Only registered native code runs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModuleSpec {
    pub kind: String,
    pub version: u32,
    pub config: Value,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub scope: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub bindings: BTreeMap<String, std::rc::Rc<str>>,
}
impl ModuleSpec {
    pub fn new(kind: impl Into<String>, version: u32, config: impl Serialize) -> Result<Self> {
        Ok(Self {
            kind: kind.into(),
            version,
            config: serde_json::to_value(config)?,
            scope: String::new(),
            bindings: BTreeMap::new(),
        })
    }
    pub fn typed<M: SerializableModule>(config: M::Config) -> Result<Self> {
        Self::new(M::KEY, M::VERSION, config)
    }
    pub fn scoped(mut self, scope: impl Into<String>) -> Self {
        self.scope = scope.into();
        self
    }
    pub fn bind(mut self, local: impl Into<String>, canonical: impl Into<std::rc::Rc<str>>) -> Self {
        self.bindings.insert(local.into(), canonical.into());
        self
    }
}

/// Registry-free construction of a known module from its configuration.
/// Serializable modules may delegate to this constructor; dynamically described
/// composites can retain their registry-aware loader without implementing it.
pub trait ModuleConfiguration: Sized {
    type Module: Module;
    async fn load(self, variables: VarBuilder) -> Result<Self::Module>;
}

pub trait SerializableModule: Module + Sized + 'static {
    type Config: Serialize + DeserializeOwned;
    const KEY: &'static str;
    const VERSION: u32 = 1;
    /// The construction configuration, preserving the values supplied to load.
    /// Prepared execution state and mutable tensors are not configuration.
    fn config(&self) -> &Self::Config;
    /// A module-relative construction recipe; callers attach scopes and bindings.
    fn spec(&self) -> Result<ModuleSpec> {
        ModuleSpec::new(Self::KEY, Self::VERSION, self.config())
    }
    async fn load(config: Self::Config, registry: &ModuleRegistry, variables: VarBuilder) -> Result<Self>;
}
type Factory = for<'a> fn(Value, &'a ModuleRegistry, VarBuilder) -> LocalBoxFuture<'a, Result<DynModule>>;
#[derive(Default)]
pub struct ModuleRegistry {
    factories: BTreeMap<(String, u32), Factory>,
}
impl ModuleRegistry {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_builtins() -> Result<Self> {
        let mut registry = Self::new();
        registry.register::<crate::Graph>()?;
        crate::builtin::register(&mut registry)?;
        Ok(registry)
    }
    pub fn register<M: SerializableModule>(&mut self) -> Result<()> {
        fn load<M: SerializableModule>(
            config: Value,
            registry: &ModuleRegistry,
            variables: VarBuilder,
        ) -> LocalBoxFuture<'_, Result<DynModule>> {
            async move {
                let config = serde_json::from_value(config)
                    .with_context(|| format!("configuration for {}@{}", M::KEY, M::VERSION))?;
                Ok(DynModule::new(M::load(config, registry, variables).await?))
            }
            .boxed_local()
        }
        self.register_factory(M::KEY, M::VERSION, load::<M>)
    }
    pub fn register_factory(&mut self, key: &str, version: u32, factory: Factory) -> Result<()> {
        ensure!(
            !key.is_empty() && version != 0,
            "module key and version must be explicit"
        );
        let id = (key.into(), version);
        ensure!(
            !self.factories.contains_key(&id),
            "duplicate module registration {key}@{version}"
        );
        self.factories.insert(id, factory);
        Ok(())
    }
    pub fn contains(&self, key: &str, version: u32) -> bool {
        self.factories.contains_key(&(key.into(), version))
    }
    pub async fn load(&self, spec: &ModuleSpec, variables: VarBuilder) -> Result<DynModule> {
        let factory = self
            .factories
            .get(&(spec.kind.clone(), spec.version))
            .with_context(|| format!("unregistered module {}@{}", spec.kind, spec.version))?;
        let variables = variables.pp(&spec.scope).with_bindings(&spec.bindings)?;
        let module = factory(spec.config.clone(), self, variables)
            .await
            .with_context(|| format!("load {}@{}", spec.kind, spec.version))?;
        module.signature().validate()?;
        Ok(module)
    }
}
