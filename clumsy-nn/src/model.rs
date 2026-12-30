//! Own-format JSON construction data inside standard safetensors string metadata.
//! File bytes never become executable pointers, borrowed typed slices, or graph IDs.
use crate::checkpoint::{
    Header,
    Manifest,
    NamedBytes,
    SavedState,
    snapshot_values,
    views,
};
use crate::{
    DType,
    Device,
    DynModule,
    ModuleRegistry,
    ModuleSpec,
    Result,
    StateInfo,
    Tensor,
    VarBuilder,
    VarStore,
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
    path::Path,
    rc::Rc,
};
pub(crate) mod archive;
mod inventory;
mod sidecar;
use archive::SourceArchive;
pub use inventory::PlacementInventory;
pub use sidecar::Sidecar;

pub const MODEL_METADATA_KEY: &str = "clumsy.model.v1";
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LoadMode {
    #[default]
    Inference,
    Training,
}

/// The forward recipe, not a tape. Serialize it independently or embed it beside
/// values. Arithmetic policies travel in the operation configurations, not in the
/// spec; supplied cubins must still match the host build's arithmetic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    pub format_version: u32,
    pub dtype: DType,
    pub root: ModuleSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<crate::LoraPlan>,
}
impl ModelSpec {
    pub fn new(root: ModuleSpec, dtype: DType) -> Self {
        Self {
            format_version: 2,
            dtype,
            root,
            lora: None,
        }
    }
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
    pub fn from_json(json: &str) -> Result<Self> {
        let spec: Self = serde_json::from_str(json)?;
        spec.check()?;
        Ok(spec)
    }
    /// Package a recipe with current named values without an active capture, registry lookup,
    /// module construction or forward execution. Values are snapshotted in host memory,
    /// then safetensors replaces the destination through a same-directory temporary file.
    /// Failure before replacement preserves the previous file; crash durability is not promised.
    pub async fn save_with_state(&self, store: &VarStore, path: impl AsRef<Path>) -> Result<()> {
        let (manifest, data) = snapshot(self, store).await?;
        let views = views(&data)?;
        let metadata = store.safetensors_metadata(MODEL_METADATA_KEY, &manifest)?;
        safetensors::serialize_to_file(views, Some(metadata), path.as_ref()).context("save model safetensors")
    }
    fn check(&self) -> Result<()> {
        ensure!(
            self.format_version == 2,
            "unsupported model format version {}",
            self.format_version
        );
        if let Some(plan) = &self.lora {
            plan.check(self.dtype)?;
        }
        Ok(())
    }
}

pub struct Model {
    spec: ModelSpec,
    store: VarStore,
    root: DynModule,
}
impl Model {
    /// Initialize a registered native module and own its trainable named state.
    ///
    /// The supplied registry remains the authority for `M::KEY` and `M::VERSION`;
    /// this helper does not register or replace factories. Register a custom
    /// module once in the application's registry, then reuse that registry for
    /// checkpoint loading. Builtin modules work with `ModuleRegistry::with_builtins`.
    /// Module constructors receive their ordinary scoped [`VarBuilder`].
    ///
    /// ```
    /// use clumsy_nn::*;
    /// # clumsy_runtime::block_on(async {
    /// let registry = ModuleRegistry::with_builtins()?;
    /// let model = Model::for_training::<Linear>(
    ///     LinearConfig { in_features: 4, out_features: 2, bias: true, activation: Activation::Linear },
    ///     DType::F32, Device::Cpu, &registry, Rng::new(42),
    /// ).await?;
    /// assert_eq!(model.parameters().len(), 2);
    /// # Ok::<(), clumsy_nn::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_nn::Error>(())
    /// ```
    pub async fn for_training<M: crate::SerializableModule>(
        config: M::Config,
        dtype: DType,
        device: Device,
        registry: &ModuleRegistry,
        rng: crate::Rng,
    ) -> Result<Self> {
        Self::build(
            ModelSpec::new(ModuleSpec::typed::<M>(config)?, dtype),
            VarStore::for_training()?,
            device,
            registry,
            rng,
        )
        .await
    }

    /// Construct missing state with layer defaults and an explicit shared RNG.
    pub fn build(
        spec: ModelSpec,
        store: VarStore,
        device: Device,
        registry: &ModuleRegistry,
        rng: crate::Rng,
    ) -> impl Future<Output = Result<Self>> {
        Self::construct(spec, store, device, registry, Some(rng))
    }
    async fn construct(
        spec: ModelSpec,
        store: VarStore,
        device: Device,
        registry: &ModuleRegistry,
        rng: Option<crate::Rng>,
    ) -> Result<Self> {
        spec.check()?;
        let context = spec
            .lora
            .as_ref()
            .map(|plan| crate::adaptation::BuildContext::replay(store.clone(), plan))
            .transpose()?;
        let variables = if let Some(context) = &context {
            context.builder(spec.dtype, device)
        } else if rng.is_some() {
            VarBuilder::from_store(store.clone(), spec.dtype, device)
        } else {
            VarBuilder::from_existing(store.clone(), spec.dtype, device)
        };
        let variables = if let Some(rng) = rng {
            variables.with_rng(rng)
        } else {
            variables
        };
        let root = registry.load(&spec.root, variables).await?;
        if let Some(context) = context {
            context.finish()?;
        }
        store.residency_groups()?;
        Ok(Self { spec, store, root })
    }
    pub async fn from_json(
        json: &str,
        store: VarStore,
        device: Device,
        registry: &ModuleRegistry,
        rng: crate::Rng,
    ) -> Result<Self> {
        Self::build(ModelSpec::from_json(json)?, store, device, registry, rng).await
    }
    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    pub fn store(&self) -> &VarStore {
        &self.store
    }
    /// Select canonical mutable parameters for an optimizer. Aliases do not
    /// duplicate updates; encoded weights are excluded. The returned selection
    /// shares live values but snapshots membership and update options.
    pub fn parameters(&self) -> crate::Parameters {
        self.store.parameters()
    }
    pub fn signature(&self) -> &crate::Signature {
        self.root.signature()
    }
    /// Exact canonical adapter selection; aliases or bindings cannot relocate a
    /// factor out of this selection. Load with Training before automatic backward.
    pub fn adapter_parameters(&self) -> Result<crate::Parameters> {
        let plan = self.spec.lora.as_ref().context("model has no automatic LoRA plan")?;
        plan.check_store(&self.store)?;
        self.store
            .parameters()
            .select_names(&plan.adapter_names().into_iter().collect::<Vec<_>>())
    }
    /// Build an independent inference model with W + scale * B * A and the dense
    /// root recipe. Source model/optimizer state is unchanged. Shared target
    /// weights are rejected; no adapter or optimizer state enters the result.
    /// Native constructors must consume selected weights through their Linear
    /// forward only; separate raw-weight uses or derived caches cannot be inferred.
    pub async fn merge_lora(&self, registry: &ModuleRegistry) -> Result<Self> {
        ensure!(!crate::capture::is_active(), "LoRA export is not a captured forward");
        let plan = self.spec.lora.as_ref().context("model has no automatic LoRA plan")?;
        let store = plan.merged_store(&self.store).await?;
        let mut spec = self.spec.clone();
        spec.lora = None;
        let device = self.store.get(&plan.layers()[0].weight)?.device().to_owned();
        Self::construct(spec, store, device, registry, None).await
    }
    pub fn forward(&self, inputs: &[Tensor]) -> impl Future<Output = Result<Vec<Tensor>>> {
        self.forward_t(inputs, false)
    }
    pub async fn forward_t(&self, inputs: &[Tensor], train: bool) -> Result<Vec<Tensor>> {
        let scope = crate::capture::adaptation_scope(self.spec.lora.as_ref())?;
        let result = self.root.forward(inputs, train).await;
        scope.complete(self.spec.lora.as_ref(), &self.store, result).await
    }
    /// Evaluate one borrowed input; the model may return multiple outputs.
    pub fn forward_single(&self, input: &Tensor) -> impl Future<Output = Result<Vec<Tensor>>> {
        self.forward_t(std::slice::from_ref(input), false)
    }
    /// Forward one borrowed input with an explicit training mode.
    pub fn forward_single_t(&self, input: &Tensor, train: bool) -> impl Future<Output = Result<Vec<Tensor>>> {
        self.forward_t(std::slice::from_ref(input), train)
    }
    /// Reuse the caller's result-vector capacity. Numerical output allocations
    /// and autograd recording are the existing Tensor operations' responsibility.
    pub async fn forward_into(&self, inputs: &[Tensor], outputs: &mut Vec<Tensor>, train: bool) -> Result<()> {
        let scope = crate::capture::adaptation_scope(self.spec.lora.as_ref())?;
        let result = self.root.forward_into(inputs, outputs, train).await;
        scope.complete(self.spec.lora.as_ref(), &self.store, result).await
    }

    pub async fn to_safetensors(&self) -> Result<Vec<u8>> {
        let (manifest, data) = snapshot(&self.spec, &self.store).await?;
        let views = views(&data)?;
        let metadata = self.store.safetensors_metadata(MODEL_METADATA_KEY, &manifest)?;
        Ok(safetensors::serialize(views, Some(metadata))?)
    }
    /// Save the canonical recipe and a logical, bit-preserving snapshot of values.
    /// No model downcast, pointer serialization, or per-module config rediscovery.
    pub fn save(&self, path: impl AsRef<Path>) -> impl Future<Output = Result<()>> {
        self.spec.save_with_state(&self.store, path)
    }
    /// Read a validated header and one tensor at a time, not the whole file.
    /// Scratch is bounded by the largest stored tensor; final weights are owned.
    pub async fn load(
        path: impl AsRef<Path>,
        device: Device,
        mode: LoadMode,
        registry: &ModuleRegistry,
    ) -> Result<Self> {
        Self::from_archive(SourceArchive::open(path).await?, device, mode, registry).await
    }
    /// Fresh F32 LoRA startup on a supported owner from a dense checkpoint. Constructors run once
    /// for strict discovery and once with adapters. Only discovered model state
    /// is retained. The borrowed initializer supplies A; the library zeros B.
    /// Use ordinary load with Training to resume, without any initializer.
    pub async fn load_with_lora(
        path: impl AsRef<Path>,
        device: Device,
        registry: &ModuleRegistry,
        config: crate::LoraConfig,
        init_a: impl AsyncFnMut(&crate::Request<'_>) -> Result<crate::TensorMut>,
    ) -> Result<Self> {
        Self::materialize_with_lora(SourceArchive::open(path).await?, device, registry, config, init_a).await
    }
    /// Byte-source equivalent of load_with_lora; fresh adaptation only.
    pub async fn from_safetensors_with_lora(
        bytes: &[u8],
        device: Device,
        registry: &ModuleRegistry,
        config: crate::LoraConfig,
        init_a: impl AsyncFnMut(&crate::Request<'_>) -> Result<crate::TensorMut>,
    ) -> Result<Self> {
        Self::materialize_with_lora(SourceArchive::from_bytes(bytes)?, device, registry, config, init_a).await
    }
    async fn materialize_with_lora(
        tensors: SourceArchive<'_>,
        device: Device,
        registry: &ModuleRegistry,
        config: crate::LoraConfig,
        init_a: impl AsyncFnMut(&crate::Request<'_>) -> Result<crate::TensorMut>,
    ) -> Result<Self> {
        let (model, saved) = tensors.model_manifest()?;
        ensure!(
            model.lora.is_none(),
            "fresh LoRA startup requires a dense recipe; use Model::load to resume"
        );
        let store = crate::checkpoint::materialize(&saved, tensors, device.clone(), LoadMode::Inference, None).await?;
        let (spec, store) = crate::adaptation::prepare(
            Rc::unwrap_or_clone(model),
            store,
            device.clone(),
            registry,
            config,
            init_a,
        )
        .await?;
        Self::construct(spec, store, device, registry, None).await
    }
    /// Construct an inference model from a caller-supplied recipe and plain dense
    /// weights. Only requested values are loaded, into the caller's concrete owner.
    /// Bindings in the recipe tie names without copying. Source annotations and
    /// neighboring placement files are never interpreted; no archive rewrite.
    pub async fn from_weights(
        spec: ModelSpec,
        source: SourceArchive<'static>,
        device: Device,
        registry: &ModuleRegistry,
    ) -> Result<Self> {
        spec.check()?;
        ensure!(
            spec.lora.is_none(),
            "adapted training checkpoints require the explicit model-schema loader"
        );
        let store = VarStore::new();
        let weights = crate::weights::Weights::new(source, store.clone(), device.clone());
        let variables = VarBuilder::new(weights.clone(), spec.dtype, device);
        let root = registry.load(&spec.root, variables).await?;
        weights.retain_presence().await?;
        store.residency_groups()?;
        Ok(Self {
            spec,
            store: store.into_existing(),
            root,
        })
    }
    /// Materialize a validated single-file or sharded source on one concrete owner.
    /// The source must carry the ordinary Clumsy model schema, not just raw weights.
    pub async fn from_archive(
        tensors: SourceArchive<'_>,
        device: Device,
        mode: LoadMode,
        registry: &ModuleRegistry,
    ) -> Result<Self> {
        let (model, saved) = tensors.model_manifest()?;
        if let Some(plan) = &model.lora {
            plan.check_snapshot(&saved.state, &saved.aliases, &saved.metadata)?;
        }
        let tracked = model.lora.as_ref().map(crate::LoraPlan::adapter_names);
        let store = crate::checkpoint::materialize(&saved, tensors, device.clone(), mode, tracked.as_ref()).await?;
        // Strict loading: native module initialization hints cannot hide a missing weight.
        Self::construct(Rc::unwrap_or_clone(model), store, device, registry, None).await
    }
    pub async fn from_safetensors(
        bytes: &[u8],
        device: Device,
        mode: LoadMode,
        registry: &ModuleRegistry,
    ) -> Result<Self> {
        Self::from_archive(SourceArchive::from_bytes(bytes)?, device, mode, registry).await
    }
    pub async fn restore(&self, path: impl AsRef<Path>) -> Result<()> {
        self.restore_archive(SourceArchive::open(path).await?).await
    }
    /// Preflight schema/shape/dtype/constants before mutation. Existing mutable
    /// identities survive. Backend failures may leave partial updates; no rollback
    /// buffer or safe mutation of still-needed forward values is promised.
    pub async fn restore_safetensors(&self, bytes: &[u8]) -> Result<()> {
        self.restore_archive(SourceArchive::from_bytes(bytes)?).await
    }
    async fn restore_archive(&self, tensors: SourceArchive<'_>) -> Result<()> {
        let (model, saved) = tensors.model_manifest()?;
        ensure!(*model == self.spec, "restore architecture mismatch");
        if let Some(plan) = &self.spec.lora {
            plan.check_store(&self.store)?;
            plan.check_snapshot(&saved.state, &saved.aliases, &saved.metadata)?;
        }
        crate::checkpoint::restore(&self.store, &saved, tensors).await
    }
}
pub(crate) fn immutable_schema(spec: &ModelSpec, state: &[StateInfo], aliases: &crate::StateAliases) -> Result<String> {
    spec.check()?;
    ensure!(
        spec.lora.is_none(),
        "streamed export does not serialize a mutable adapter plan"
    );
    Ok(serde_json::to_string(&Manifest {
        header: Header::Model(Box::new(spec.clone())),
        saved: SavedState {
            state: state.into(),
            aliases: aliases.clone(),
            metadata: BTreeMap::new(),
        },
    })?)
}
async fn snapshot(spec: &ModelSpec, store: &VarStore) -> Result<(Manifest, Vec<NamedBytes>)> {
    spec.check()?;
    crate::Graph::check_snapshot(spec, store).await?;
    if let Some(plan) = &spec.lora {
        plan.check_store(store)?;
    }
    let data = snapshot_values(store, &mut crate::checkpoint::Room::default()).await?;
    Ok((
        Manifest {
            header: Header::Model(Box::new(spec.clone())),
            saved: SavedState::snapshot(store),
        },
        data,
    ))
}
