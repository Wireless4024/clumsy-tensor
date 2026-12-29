//! Upload policies over model-declared groups, independent of architecture.
pub(crate) mod text;
pub(crate) mod tower;
use super::ModelLoadOptions;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    LoadMode,
    Placement,
    PlacementProfile,
    Result,
    SourceArchive,
    VarStore,
};

/// Single-owner resident loading. The memory policy covers declared backing,
/// not temporary execution workspace. Training keeps mutable, unpacked weights.
#[derive(Clone, Debug)]
pub struct ResidentOptions {
    pub weight_budget: u64,
    pub weight_block_bytes: Option<u64>,
    pub phase_memory: clumsy_nn::resource::MemoryPolicy,
    /// Caller-owned backing that remains live during this load.
    pub retained_host_bytes: u64,
    pub progress: Option<crate::progress::LoadProgress>,
}
impl Default for ResidentOptions {
    fn default() -> Self {
        Self {
            weight_budget: u64::MAX,
            weight_block_bytes: (!cfg!(feature = "unpacked-weights")).then_some(256 << 20),
            phase_memory: Default::default(),
            retained_host_bytes: 0,
            progress: None,
        }
    }
}

pub(super) fn weight_blocks(bytes: Option<u64>) -> Result<Option<clumsy_nn::WeightBlocks>> {
    bytes
        .map(clumsy_nn::WeightBlocks::compact)
        .transpose()
        .context("invalid weight_block_bytes")
}

/// A transcriber checks its immutable, dense checkpoint once at resolution.
/// Only standalone inference can opt into one packed projection.
pub(crate) struct TranscriptionSource<'a> {
    source: SourceArchive<'a>,
    dense: Option<DType>,
}
impl<'a> TranscriptionSource<'a> {
    pub(crate) fn new(source: SourceArchive<'a>) -> Self {
        Self { source, dense: None }
    }
    pub(crate) fn resolve(source: SourceArchive<'a>, model: &str, dtype: DType) -> Result<Self> {
        ensure!(source.is_file_backed(), "{model} requires file-backed weights");
        let source = Self::new(source).checked(model, dtype, |_| false)?;
        Ok(Self {
            source,
            dense: Some(dtype),
        })
    }
    pub(crate) fn fork(&self) -> Self {
        Self {
            source: self.source.fork(),
            dense: self.dense,
        }
    }
    pub(crate) fn checked(self, model: &str, dtype: DType, packed: impl Fn(&str) -> bool) -> Result<SourceArchive<'a>> {
        let source = self.source;
        if self.dense == Some(dtype) {
            return Ok(source);
        }
        ensure!(
            !source.is_gguf() && !source.tensors().is_empty(),
            "{model} requires nonempty native safetensors"
        );
        let mut seen_packed = false;
        for (name, tensor) in source.tensors() {
            if tensor.tensor_dtype()? == dtype {
                continue;
            }
            ensure!(
                !seen_packed && name.strip_suffix(".weight").is_some_and(&packed),
                "{model} tensor {name} must have dense {dtype:?} storage"
            );
            let inventory = source.saved_state()?;
            let info = inventory.state_info(name)?;
            ensure!(
                info.dtype == dtype
                    && info
                        .encoding
                        .is_some_and(|f| clumsy_nn::QuantizedType::has_decoder(f, dtype)),
                "{model} requires a decodable {dtype:?} deployment weight for {name}"
            );
            ensure!(
                !inventory.aliases.values().any(|target| target == name),
                "packed {model} projection {name} must not be shared with another weight"
            );
            seen_packed = true;
        }
        Ok(source)
    }
}

/// The component, not the caller, knows which projections can be adapted or packed.
#[derive(Default)]
pub(crate) struct ComponentWeights {
    pub mode: LoadMode,
    pub lora: Option<clumsy_nn::LoraConfig>,
    pub lora_factors: Option<clumsy_nn::LoraFactors>,
    pub adapter: Option<clumsy_nn::peft::AdapterFile>,
    pub weight_qat: Box<[Box<str>]>,
    pub weight_qat_format: Option<clumsy_compute::encoding::QuantizedFormat>,
}
impl ComponentWeights {
    pub(crate) fn speech(
        mode: LoadMode,
        lora: Option<clumsy_nn::LoraConfig>,
        adapter: Option<clumsy_nn::peft::AdapterFile>,
    ) -> Result<Self> {
        ensure!(
            lora.is_none() || mode == LoadMode::Training,
            "LoRA requires training mode"
        );
        ensure!(
            adapter.is_none() || mode == LoadMode::Inference,
            "a saved adapter requires inference mode"
        );
        Ok(Self {
            mode,
            lora,
            adapter,
            ..Default::default()
        })
    }
    pub(crate) fn lora(&self) -> Option<&clumsy_nn::LoraConfig> {
        self.adapter.as_ref().map(|file| file.config()).or(self.lora.as_ref())
    }

    #[cfg(feature = "ggml")]
    pub(crate) fn qat(
        mut self,
        scope: impl Into<Box<str>>,
        format: clumsy_compute::encoding::QuantizedFormat,
    ) -> Result<Self> {
        ensure!(
            self.mode == LoadMode::Training && self.lora.is_none(),
            "QAT requires training without LoRA"
        );
        self.weight_qat = Box::new([scope.into()]);
        self.weight_qat_format = Some(format);
        Ok(self)
    }
}

/// Only the upload and admission inputs survive declaration. Auto owns decoder
/// state and peer accounting; neither is an option on standalone components.
#[derive(Default)]
struct ResidentPolicy<'a> {
    mode: LoadMode,
    full_rank: Option<&'a clumsy_nn::FullRank>,
    adapted: bool,
    lora_factors: Option<&'a clumsy_nn::LoraFactors>,
    adapter: Option<&'a clumsy_nn::peft::AdapterFile>,
    weight_block_bytes: Option<u64>,
    lanes: Option<super::DecoderConfig>,
    phase_memory: clumsy_nn::resource::MemoryPolicy,
    retained_host_bytes: u64,
    retained_peer: Option<&'a crate::pretrained::RetainedPeer>,
    progress: Option<&'a crate::progress::LoadProgress>,
}
impl ModelLoadOptions {
    fn resident_policy(&self) -> ResidentPolicy<'_> {
        ResidentPolicy {
            mode: self.mode,
            full_rank: self.full_rank.as_ref(),
            adapted: self.lora.is_some(),
            lora_factors: self.lora_factors.as_ref(),
            adapter: None,
            weight_block_bytes: self.weight_block_bytes,
            lanes: self.lanes,
            phase_memory: self.phase_memory,
            retained_host_bytes: self.retained_host_bytes,
            retained_peer: self.retained_peer.as_ref(),
            progress: self.progress.as_ref(),
        }
    }
}

pub(crate) struct ResidentLoad<'a>(&'a ResidentOptions);
pub(crate) struct Component<'a> {
    options: &'a ResidentOptions,
    execution: Device,
    supports_async: bool,
    pub placement: Placement,
}
impl ResidentOptions {
    pub(crate) fn reset(&self) {
        if let Some(progress) = &self.progress {
            progress.clear_memory();
        }
    }
    pub(crate) fn begin(&self, mode: LoadMode) -> Result<ResidentLoad<'_>> {
        self.reset();
        self.phase_memory.validate()?;
        ensure!(
            mode == LoadMode::Inference || self.phase_memory == Default::default(),
            "phase memory policy requires resident inference loading"
        );
        ensure!(
            self.retained_host_bytes <= isize::MAX as u64,
            "retained host usage exceeds addressable byte extent"
        );
        Ok(ResidentLoad(self))
    }
}
impl<'a> ResidentLoad<'a> {
    pub(crate) fn component(
        self,
        owner: &'static str,
        source: SourceArchive<'_>,
        device: &Device,
    ) -> Result<Component<'a>> {
        Ok(Component {
            options: self.0,
            execution: device.clone(),
            supports_async: source.supports_async_loading(),
            placement: Placement::from_archive(
                source.into_owned(),
                vec![clumsy_nn::PlacementOwner::new(
                    owner,
                    device.clone(),
                    self.0.weight_budget,
                )],
            )?,
        })
    }
}
impl Component<'_> {
    pub(crate) fn load<M>(
        self,
        weights: &ComponentWeights,
        admit: impl FnOnce(&Placement) -> Result<()>,
        declare: impl AsyncFnOnce(Placement) -> Result<M>,
        training: fn(&mut M) -> &mut Option<VarStore>,
    ) -> impl Future<Output = Result<M>> {
        self.load_with(weights, admit, declare, async move |mut model, store| {
            *training(&mut model) = store;
            Ok(model)
        })
    }

    /// Some adapters need the resolved namespace before any weights are bound.
    /// After declaration, admit all backing before the first payload read. Ready
    /// includes post-admission setup such as the speaker frontend.
    pub(crate) async fn load_with<M, T>(
        self,
        weights: &ComponentWeights,
        admit: impl FnOnce(&Placement) -> Result<()>,
        declare: impl AsyncFnOnce(Placement) -> Result<M>,
        finish: impl AsyncFnOnce(M, Option<VarStore>) -> Result<T>,
    ) -> Result<T> {
        let options = self.options;
        let policy = ResidentPolicy {
            mode: weights.mode,
            adapted: weights.lora().is_some(),
            lora_factors: weights.lora_factors.as_ref(),
            adapter: weights.adapter.as_ref(),
            weight_block_bytes: options.weight_block_bytes,
            phase_memory: options.phase_memory,
            retained_host_bytes: options.retained_host_bytes,
            progress: options.progress.as_ref(),
            ..Default::default()
        };
        let loading = ResidentLoading::for_source(self.supports_async, self.execution, policy);
        let placement = self.placement;
        if let Some(config) = weights.lora() {
            placement.configure_lora(config)?;
        }
        if !weights.weight_qat.is_empty() {
            placement.configure_qat_projections(&weights.weight_qat, weights.weight_qat_format)?;
        }
        let model = declare(placement.clone()).await?;
        let training = loading
            .materialize_admitted(&placement, None, || Ok(Default::default()), admit)
            .await?;
        let result = finish(model, training).await?;
        if let Some(progress) = &options.progress {
            progress.stage(crate::progress::LoadStage::Ready);
        }
        Ok(result)
    }
}

pub(crate) struct ResidentLoading<'a> {
    options: ResidentPolicy<'a>,
    execution: Device,
    asynchronous: bool,
}

/// Models supply their executable groups and window policy. Both schedulers
/// use the same source retention, staging, admission and progress boundaries.
pub(crate) struct StreamingLoad<'a> {
    placement: &'a Placement,
    execution: &'a Device,
    profile: PlacementProfile,
    options: &'a ModelLoadOptions,
    transfer: clumsy_nn::LoadOptions,
}
impl StreamingLoad<'_> {
    pub(crate) async fn materialize(
        self,
        groups: &[clumsy_nn::ExecutionGroup],
        plan: impl FnOnce(&Placement, &PlacementProfile, usize) -> Result<clumsy_nn::StreamingPlan>,
        state: impl FnOnce() -> Result<crate::decoder::StateSpec>,
    ) -> Result<clumsy_nn::StreamingPlan> {
        let Self {
            placement,
            execution,
            mut profile,
            options,
            transfer,
        } = self;
        let streaming = options.weight_streaming.expect("streaming policy");
        profile.weight_blocks = None;
        (profile.host_cache_bytes, profile.pin_host_cache) = match streaming.source {
            super::WeightSource::Pinned { budget } => (budget, true),
            super::WeightSource::Disk => (0, false),
        };
        placement.stream_groups(&mut profile, groups)?;
        let loader = clumsy_nn::WeightLoader::new(placement.clone(), transfer).await?;
        loader.enable_copy_stream()?;
        let plan = plan(placement, &profile, streaming.slots)?;
        preflight(placement, execution, &options.resident_policy(), state)?;
        log::info!(
            "weight_streaming budget_bytes={} slots={} slot_allowance={:?} clusters={} resident_bytes={:?} host_payload_bytes={} source={:?}",
            streaming.budget_bytes,
            streaming.slots,
            plan.report.slot_allowance,
            plan.clusters.len(),
            plan.report.resident_bytes,
            plan.report.host_payload_bytes,
            streaming.source
        );
        if let Some(progress) = &options.progress {
            progress.placement(&plan.report.placement);
        }
        loader.materialize_host().await?;
        loader
            .materialize_resident_observed(|name, ready, completed, total| {
                if let Some(progress) = &options.progress {
                    progress.group(name, ready, completed, total, placement);
                }
            })
            .await?;
        Ok(plan)
    }
}
impl<'a> ResidentLoading<'a> {
    pub(crate) fn new(source: &SourceArchive<'_>, device: &Device, options: &'a ModelLoadOptions) -> Self {
        Self::for_source(
            source.supports_async_loading(),
            device.clone(),
            options.resident_policy(),
        )
    }
    fn for_source(supports_async: bool, device: Device, options: ResidentPolicy<'a>) -> Self {
        Self {
            asynchronous: options.mode == LoadMode::Inference
                && match device {
                    #[cfg(feature = "cuda")]
                    Device::Cuda(_) => true,
                    #[cfg(feature = "hip")]
                    Device::Hip(_) => true,
                    _ => false,
                }
                && supports_async,
            execution: device,
            options,
        }
    }
    /// Preserve explicit owner/routing profiles. Models with one owner can use
    /// the shared resident profile directly. Loader setup precedes resolve so
    /// its bounded staging participates in admission; training stays mutable.
    /// Saved LoRA factors start a training load, and an inference load installs
    /// them frozen once its resident weights are ready.
    pub(crate) async fn materialize(
        &self,
        placement: &Placement,
        profile: Option<&PlacementProfile>,
        state: impl FnOnce() -> Result<crate::decoder::StateSpec>,
    ) -> Result<Option<VarStore>> {
        self.materialize_admitted(placement, profile, state, |_| Ok(())).await
    }
    /// Additional caller-owned backing is admitted after resolution and the
    /// ordinary model check, before either loader reads weight payloads.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "model.materialize"))]
    pub(crate) async fn materialize_admitted(
        &self,
        placement: &Placement,
        profile: Option<&PlacementProfile>,
        state: impl FnOnce() -> Result<crate::decoder::StateSpec>,
        admit: impl FnOnce(&Placement) -> Result<()>,
    ) -> Result<Option<VarStore>> {
        let options = &self.options;
        let fallback = PlacementProfile {
            weight_blocks: if profile.is_none() && options.mode == LoadMode::Inference {
                weight_blocks(options.weight_block_bytes)?
            } else {
                None
            },
            ..Default::default()
        };
        let profile = profile.unwrap_or(&fallback);
        // Explicit lazy profiles use ordinary group acquisition. Concurrent
        // streaming instead owns preparation through materialize_streaming/rolling.
        let loader = if self.asynchronous && profile.fully_resident() {
            Some(clumsy_nn::WeightLoader::new(placement.clone(), Default::default()).await?)
        } else {
            None
        };
        if let Some(factors) = options.lora_factors {
            placement.set_lora_factors(factors.clone())?;
        }
        let report = placement.resolve(Some(profile))?;
        if options.mode == LoadMode::Inference {
            preflight(placement, &self.execution, options, state)?;
        }
        admit(placement)?;
        if let Some(adapter) = options.adapter {
            placement.set_lora_factors(adapter.read_factors().await?)?;
        }
        log::info!(
            "weight_layout blocks={} payload_bytes={} allocation_bytes={} block_limit_bytes={:?}",
            report.blocks.len(),
            report.weight_bytes.values().sum::<u64>(),
            report.blocks.iter().map(|block| block.bytes).sum::<u64>(),
            profile.weight_blocks
        );
        if let Some(progress) = &options.progress {
            progress.placement(&report);
        }
        match options.mode {
            LoadMode::Inference => {
                let observe = |name: &str, ready: bool, completed: usize, total: usize| {
                    if let Some(progress) = &options.progress {
                        progress.group(name, ready, completed, total, placement);
                    }
                };
                if let Some(loader) = &loader {
                    loader.materialize_host().await?;
                    loader.materialize_resident_observed(observe).await?;
                } else {
                    placement.materialize_resident_observed(observe).await?;
                }
                if options.adapted {
                    placement.materialize_frozen_lora().await?;
                }
                Ok(None)
            }
            LoadMode::Training => {
                if let Some(selection) = options.full_rank {
                    placement.select_full_rank(selection)?;
                }
                Ok(Some(placement.materialize_training().await?))
            }
        }
    }
}

/// Weight devices are known after resolution, before either loader touches
/// payloads. State declarations are shared with actual cache allocation. Only
/// resident weights, configured persistent state, declared loader backing and
/// ordinary-transfer cache capacity are included. Execution workspace remains
/// an explicit caller declaration.
fn preflight(
    placement: &Placement,
    execution: &Device,
    options: &ResidentPolicy<'_>,
    state: impl FnOnce() -> Result<crate::decoder::StateSpec>,
) -> Result<()> {
    let mut requirements = placement.resident_memory_requirements()?;
    let mut bundle = placement.resource_bundle()?;
    let staging = placement.transfer_staging_bytes(execution)?;
    if staging != 0 {
        let backing = bundle.backing(
            "execution/transfer_staging",
            clumsy_nn::resource::Arena::Host { pinned: true },
            staging,
        );
        bundle.component("transfer_staging", [backing])?;
    }
    if let Some(config) = options.lanes {
        let plan = state()?.plan(config.cache_layout()?)?;
        requirements.extend(plan.requirements())?;
        let mut backings = Vec::new();
        for (index, entry) in plan.requirements().entries().iter().enumerate() {
            backings.push(bundle.backing(
                format!("decoder/{index}"),
                clumsy_nn::resource::Arena::on(&entry.device)?,
                entry.bytes,
            ));
        }
        bundle.component("decoder_state", backings)?;
        let (copies, copy_requirements) = plan.host_resources(config)?;
        requirements.extend(&copy_requirements)?;
        bundle.append("", &copies)?;
    }
    let resident = placement
        .report()?
        .groups
        .iter()
        .all(|group| group.residency == clumsy_nn::Residency::Resident);
    anyhow::ensure!(
        resident || (options.phase_memory == Default::default() && options.retained_peer.is_none()),
        "phase memory policy requires fully resident placement"
    );
    if resident {
        let mut combined = bundle.clone();
        let host = combined.backing(
            "caller_host",
            clumsy_nn::resource::Arena::Host { pinned: false },
            options.retained_host_bytes,
        );
        combined.component("caller_host", [host])?;
        let mut policy = options.phase_memory;
        if let Some(peer) = &options.retained_peer {
            combined.append("peer/", &peer.resources)?;
            policy = policy.combined(peer.policy);
        }
        // Caller and peer backing follows the model's own declaration. Only
        // those existing allocations receive live credit, not reservations.
        let live = (host..combined.backings.len()).collect::<Vec<_>>();
        let report = combined.evaluate(
            &[clumsy_nn::resource::Phase::new("load_model", combined.all_components())],
            &live,
            policy,
            |domain| {
                if domain != execution.memory_domain()
                    && let Some(peer) = &options.retained_peer
                    && peer.device.memory_domain() == domain
                {
                    return peer.device.allocation_memory();
                }
                placement.resource_capacity(domain)
            },
        )?;
        if let Some(progress) = &options.progress {
            progress.memory(bundle, report.clone());
        }
        report.require()?;
    }
    let report = requirements.preflight()?;
    log::debug!("persistent_memory_preflight {report:?}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[clumsy_compute_macros::test]
    async fn caller_admission_sees_resolved_geometry_before_payload() -> Result<()> {
        let weight = [1f32, 2., 3., 4.].map(f32::to_le_bytes);
        let bytes = safetensors::serialize(
            [(
                "weight",
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], weight.as_flattened())?,
            )],
            None,
        )?;
        let source = SourceArchive::from_bytes(&bytes)?;
        let progress = crate::progress::LoadProgress::default();
        let options = ResidentOptions {
            weight_budget: 16,
            progress: Some(progress.clone()),
            ..Default::default()
        };
        let component = options
            .begin(LoadMode::Inference)?
            .component("cpu", source, &Device::Cpu)?;
        let placement = component.placement.clone();
        let Err(error) = component
            .load_with(
                &Default::default(),
                |placement| {
                    assert_eq!(placement.resource_bundle()?.backings[0].bytes, 16);
                    anyhow::bail!("caller phase denied")
                },
                async |placement| clumsy_nn::linear_b(2, 2, false, placement.builder(clumsy_nn::DType::F32)?).await,
                async |_, _| Ok(()),
            )
            .await
        else {
            panic!("caller admission must reject");
        };
        assert_eq!(error.to_string(), "caller phase denied");
        assert_ne!(progress.snapshot().stage, crate::progress::LoadStage::Ready);
        let stats = placement.stats()?;
        assert_eq!(stats.source.requested_bytes, 0);
        assert_eq!(stats.source.payload_bytes, 0);
        assert_eq!(stats.cache.allocated_bytes, [0]);
        for fail_setup in [true, false] {
            let component = options.begin(LoadMode::Inference)?.component(
                "cpu",
                SourceArchive::from_bytes(&bytes)?,
                &Device::Cpu,
            )?;
            let placement = component.placement.clone();
            let result = component
                .load_with(
                    &Default::default(),
                    |_| Ok(()),
                    async |placement| clumsy_nn::linear_b(2, 2, false, placement.builder(clumsy_nn::DType::F32)?).await,
                    async |_, _| {
                        assert_eq!(placement.stats()?.source.payload_bytes, 16);
                        assert_ne!(progress.snapshot().stage, crate::progress::LoadStage::Ready);
                        ensure!(!fail_setup, "frontend failed");
                        Ok(())
                    },
                )
                .await;
            assert_eq!(result.is_ok(), !fail_setup);
            assert_eq!(
                progress.snapshot().stage == crate::progress::LoadStage::Ready,
                !fail_setup
            );
        }
        let invalid = ResidentOptions {
            retained_host_bytes: u64::MAX,
            ..options
        };
        assert!(invalid.begin(LoadMode::Inference).is_err());
        assert_eq!(progress.current_stage(), crate::progress::LoadStage::Pending);
        Ok(())
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    #[clumsy_compute_macros::test]
    #[ignore = "select a native CLUMSY_DEVICE to exercise resident asynchronous loading"]
    async fn native_resident_load_materializes_retained_source() -> Result<()> {
        let device = Device::from_env()?;
        anyhow::ensure!(!matches!(device, Device::Cpu), "expected a native execution device");
        let path = std::env::temp_dir().join(format!("clumsy-resident-host-{}.safetensors", std::process::id()));
        let weight = [1f32, 2., 3., 4.].map(f32::to_le_bytes);
        std::fs::write(
            &path,
            safetensors::serialize(
                [(
                    "weight",
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], weight.as_flattened())?,
                )],
                None,
            )?,
        )?;
        let source = SourceArchive::open(&path).await;
        // The archive retains the open shard, not its pathname.
        std::fs::remove_file(path)?;
        let source = source?;
        let options = ModelLoadOptions::default();
        let loading = ResidentLoading::new(&source, &device, &options);
        let placement = Placement::new(
            source,
            vec![clumsy_nn::PlacementOwner::new("weights", device.clone(), 16)],
        )?;
        let _layer = clumsy_nn::linear_b(2, 2, false, placement.builder(clumsy_nn::DType::F32)?).await?;
        let profile = PlacementProfile {
            host_cache_bytes: 16,
            pin_host_cache: true,
            ..Default::default()
        };
        loading
            .materialize(&placement, Some(&profile), || unreachable!())
            .await?;
        let stats = placement.stats()?;
        assert_eq!(stats.source.payload_bytes, 16);
        assert_eq!(stats.cache.host_bytes, 16);
        assert_eq!(stats.cache.allocated_bytes, [16]);
        device.synchronize().await?;
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn host_policy_includes_caller_and_execution_staging_before_payload() -> Result<()> {
        let weight = [1f32, 2., 3., 4.].map(f32::to_le_bytes);
        let bytes = safetensors::serialize(
            [(
                "weight",
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], weight.as_flattened())?,
            )],
            None,
        )?;
        let source = SourceArchive::from_bytes(&bytes)?;
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![clumsy_nn::PlacementOwner::new("cpu", Device::Cpu, 16)],
        )?;
        let _layer = clumsy_nn::linear_b(2, 2, false, placement.builder(clumsy_nn::DType::F32)?).await?;
        placement.resolve(None)?;
        let execution = Device::from_env()?;
        let staging = execution.transfer_staging_bytes();
        let weights = placement.resource_bundle()?;
        let weights_only = weights.evaluate(
            &[clumsy_nn::resource::Phase::new("weights", weights.all_components())],
            &[],
            Default::default(),
            |device| placement.resource_capacity(device),
        )?;
        assert_eq!(weights_only.peak_host_bytes, 32);
        assert_eq!(weights_only.peak_pinned_bytes, 0);
        let progress = crate::progress::LoadProgress::default();
        let mut options = ModelLoadOptions {
            phase_memory: clumsy_nn::resource::MemoryPolicy {
                host_bytes: Some(35 + staging),
                pinned_bytes: Some(staging),
                ..Default::default()
            },
            retained_host_bytes: 4,
            progress: Some(progress.clone()),
            ..Default::default()
        };
        let error = preflight(&placement, &execution, &options.resident_policy(), || unreachable!()).unwrap_err();
        assert!(error.downcast_ref::<clumsy_nn::resource::Denied>().is_some());
        let snapshot = progress.snapshot();
        let report = snapshot.memory_admission.unwrap();
        assert_eq!(report.peak_host_bytes, 36 + staging);
        assert_eq!(report.peak_pinned_bytes, staging);
        let bundle = snapshot.resource_bundle.unwrap();
        assert_eq!(bundle.backings[0].bytes, 16);
        assert_eq!(
            bundle
                .backings
                .iter()
                .filter(|backing| backing.name == "execution/transfer_staging")
                .map(|backing| backing.bytes)
                .collect::<Vec<_>>(),
            if staging == 0 { vec![] } else { vec![staging] }
        );
        let stats = placement.stats()?;
        assert_eq!(stats.source.requested_bytes, 0);
        assert_eq!(stats.source.payload_bytes, 0);
        assert_eq!(stats.cache.allocated_bytes, [0]);
        assert!(stats.failure.is_none());
        options.phase_memory.host_bytes = Some(36 + staging);
        if staging != 0 {
            options.phase_memory.pinned_bytes = Some(staging - 1);
            let error = preflight(&placement, &execution, &options.resident_policy(), || unreachable!()).unwrap_err();
            assert!(error.downcast_ref::<clumsy_nn::resource::Denied>().is_some());
            assert_eq!(placement.stats()?.source.payload_bytes, 0);
            options.phase_memory.pinned_bytes = Some(staging);
        }
        let mut resources = clumsy_nn::resource::Bundle::default();
        let weights = resources.backing("weights", clumsy_nn::resource::Arena::on(&Device::Cpu)?, 8);
        resources.component("peer_weights", [weights])?;
        options.retained_peer = Some(crate::pretrained::RetainedPeer {
            resources,
            device: Device::Cpu,
            policy: Default::default(),
        });
        let error = preflight(&placement, &execution, &options.resident_policy(), || unreachable!()).unwrap_err();
        let denied = error.downcast_ref::<clumsy_nn::resource::Denied>().unwrap();
        assert_eq!(denied.report.peak_host_bytes, 44 + staging);
        assert_eq!(denied.report.phases[0].additional_host_bytes, 32 + staging);
        assert_eq!(placement.stats()?.source.payload_bytes, 0);
        options.retained_peer = None;
        preflight(&placement, &execution, &options.resident_policy(), || unreachable!())?;
        placement.materialize_resident().await?;
        assert_eq!(placement.stats()?.cache.allocated_bytes, [16]);
        assert_eq!(placement.resident_memory_requirements()?.total_bytes(), 0);
        assert_eq!(placement.resource_bundle()?.backings[0].bytes, 16);
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn state_plan_rejection_precedes_resident_payload_loading() -> Result<()> {
        let weight = [1f32, 2., 3., 4.].map(f32::to_le_bytes);
        let bytes = safetensors::serialize(
            [(
                "weight",
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], weight.as_flattened())?,
            )],
            None,
        )?;
        let source = SourceArchive::from_bytes(&bytes)?;
        let options = ModelLoadOptions {
            lanes: Some(crate::decoder::DecoderConfig {
                max_cache_bytes: 0,
                ..Default::default()
            }),
            ..Default::default()
        };
        let device = Device::Cpu;
        let loading = ResidentLoading::new(&source, &device, &options);
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![clumsy_nn::PlacementOwner::new("cpu", device, u64::MAX)],
        )?;
        let layer = clumsy_nn::linear_b(2, 2, false, placement.builder(clumsy_nn::DType::F32)?).await?;
        let declare = || {
            let mut spec = crate::decoder::StateSpec::default();
            spec.history(layer.weight().device()?, 1, 8, None);
            Ok(spec)
        };
        let error = loading.materialize(&placement, None, declare).await.unwrap_err();
        assert!(error.to_string().contains("cache budget"), "{error:#}");
        let stats = placement.stats()?;
        assert_eq!(stats.source.requested_bytes, 0);
        assert_eq!(stats.source.payload_bytes, 0);
        assert_eq!(stats.cache.allocated_bytes, [0]);
        assert!(stats.failure.is_none());
        let mut combined = placement.resident_memory_requirements()?;
        let state = declare()?.plan(crate::decoder::DecoderConfig::default().cache_layout()?)?;
        combined.extend(state.requirements())?;
        assert_eq!(combined.total_bytes(), 16 + state.total_bytes());
        Ok(())
    }
}
