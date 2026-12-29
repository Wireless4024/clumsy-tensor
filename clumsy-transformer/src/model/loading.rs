//! Upload policies over model-declared groups, independent of architecture.
use super::ModelLoadOptions;
use clumsy_nn::{
    Device,
    LoadMode,
    Placement,
    PlacementProfile,
    Result,
    SourceArchive,
    VarStore,
};

/// Models declare their normal layer/group members first. This policy resolves
/// those declarations and materializes them; it never supplies tensor-name lists.
pub(crate) struct ResidentLoading<'a> {
    options: &'a ModelLoadOptions,
    execution: Device,
    asynchronous: bool,
}

pub(crate) async fn materialize_streaming(
    placement: &Placement,
    execution: &Device,
    mut profile: PlacementProfile,
    units: &[clumsy_nn::StreamingUnit],
    options: &ModelLoadOptions,
    state: impl FnOnce() -> Result<crate::decoder::StateSpec>,
) -> Result<clumsy_nn::StreamingPlan> {
    let streaming = options.weight_streaming.expect("streaming policy");
    profile.weight_blocks = None;
    (profile.host_cache_bytes, profile.pin_host_cache) = match streaming.source {
        super::WeightSource::Pinned { budget } => (budget, true),
        super::WeightSource::Disk => (0, false),
    };
    let loader = clumsy_nn::WeightLoader::new(
        placement.clone(),
        clumsy_nn::LoadOptions {
            slot_bytes: 16 * 1024 * 1024,
            slots_per_owner: 2,
        },
    )
    .await?;
    loader.enable_copy_stream()?;
    let plan = placement.resolve_budgeted(&profile, units, streaming.slots)?;
    preflight(placement, execution, options, state)?;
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
impl<'a> ResidentLoading<'a> {
    pub(crate) fn new(source: &SourceArchive<'_>, device: &Device, options: &'a ModelLoadOptions) -> Self {
        Self::for_source(source.supports_async_loading(), device, options)
    }
    /// The source capability can be retained before transferring its archive to placement.
    pub(crate) fn for_source(supports_async: bool, device: &Device, options: &'a ModelLoadOptions) -> Self {
        Self {
            options,
            execution: device.clone(),
            asynchronous: options.mode == LoadMode::Inference
                && match device {
                    #[cfg(feature = "cuda")]
                    Device::Cuda(_) => true,
                    #[cfg(feature = "hip")]
                    Device::Hip(_) => true,
                    _ => false,
                }
                && supports_async,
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
        let options = self.options;
        let fallback = PlacementProfile {
            weight_blocks: options.resident_blocks()?,
            ..Default::default()
        };
        let profile = profile.unwrap_or(&fallback);
        // Explicit lazy profiles use ordinary group acquisition. Concurrent
        // streaming instead owns preparation through materialize_streaming/rolling.
        let loader = if self.asynchronous && profile.fully_resident() {
            Some(
                clumsy_nn::WeightLoader::new(
                    placement.clone(),
                    clumsy_nn::LoadOptions {
                        slot_bytes: 16 * 1024 * 1024,
                        slots_per_owner: 2,
                    },
                )
                .await?,
            )
        } else {
            None
        };
        if let Some(factors) = &options.lora_factors {
            placement.set_lora_factors(factors.clone())?;
        }
        let report = placement.resolve(Some(profile))?;
        if options.mode == LoadMode::Inference {
            preflight(placement, &self.execution, options, state)?;
        }
        admit(placement)?;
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
                if options.lora.is_some() {
                    placement.materialize_frozen_lora().await?;
                }
                Ok(None)
            }
            LoadMode::Training => {
                if let Some(selection) = &options.full_rank {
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
    options: &ModelLoadOptions,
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
        let options = ModelLoadOptions::default();
        let loading = ResidentLoading::new(&source, &Device::Cpu, &options);
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![clumsy_nn::PlacementOwner::new("cpu", Device::Cpu, 16)],
        )?;
        let _layer = clumsy_nn::linear_b(2, 2, false, placement.builder(clumsy_nn::DType::F32)?).await?;
        let Err(error) = loading
            .materialize_admitted(
                &placement,
                None,
                || Ok(crate::decoder::StateSpec::default()),
                |placement| {
                    assert_eq!(placement.resource_bundle()?.backings[0].bytes, 16);
                    anyhow::bail!("caller phase denied")
                },
            )
            .await
        else {
            panic!("caller admission must reject");
        };
        assert_eq!(error.to_string(), "caller phase denied");
        let stats = placement.stats()?;
        assert_eq!(stats.source.requested_bytes, 0);
        assert_eq!(stats.source.payload_bytes, 0);
        assert_eq!(stats.cache.allocated_bytes, [0]);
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
        let error = preflight(&placement, &execution, &options, || unreachable!()).unwrap_err();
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
            let error = preflight(&placement, &execution, &options, || unreachable!()).unwrap_err();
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
        let error = preflight(&placement, &execution, &options, || unreachable!()).unwrap_err();
        let denied = error.downcast_ref::<clumsy_nn::resource::Denied>().unwrap();
        assert_eq!(denied.report.peak_host_bytes, 44 + staging);
        assert_eq!(denied.report.phases[0].additional_host_bytes, 32 + staging);
        assert_eq!(placement.stats()?.source.payload_bytes, 0);
        options.retained_peer = None;
        preflight(&placement, &execution, &options, || unreachable!())?;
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
