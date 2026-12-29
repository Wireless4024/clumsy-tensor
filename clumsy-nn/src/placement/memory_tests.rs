use super::*;
use crate::memory::AllocationMemory;
use clumsy_tensor::DeviceMemory;

struct File(std::path::PathBuf);
impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[clumsy_compute_macros::test]
async fn transfer_staging_counts_execution_owners_without_materializing() -> Result<()> {
    let weight = [1f32, 2., 3., 4.].map(f32::to_le_bytes);
    let bytes = safetensors::serialize(
        [(
            "weight",
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], weight.as_flattened())?,
        )],
        None,
    )?;
    let device = Device::from_env()?;
    let reserve = device.transfer_staging_bytes();
    let placement = Placement::from_archive(
        SourceArchive::from_bytes(&bytes)?.into_owned(),
        vec![PlacementOwner::new("weights", device.clone(), 16)],
    )?;
    assert_eq!(placement.transfer_staging_bytes(&device)?, reserve);
    assert_eq!(placement.transfer_staging_bytes(&Device::Cpu)?, reserve);
    let stats = placement.stats()?;
    assert_eq!(stats.source.requested_bytes, 0);
    assert_eq!(stats.source.payload_bytes, 0);
    assert_eq!(stats.cache.allocated_bytes, [0]);
    if !matches!(device, Device::Cpu) {
        let separate = Device::from_env()?;
        if device.provider_owner().is_none() {
            assert_eq!(separate.selector()?, device.selector()?);
        }
        assert!(!separate.same_device(&device));
        let combined = reserve + separate.transfer_staging_bytes();
        assert_eq!(placement.transfer_staging_bytes(&separate)?, combined);
        let placement = Placement::from_archive(
            SourceArchive::from_bytes(&bytes)?.into_owned(),
            vec![
                PlacementOwner::new("first", device.clone(), 16),
                PlacementOwner::new("second", separate, 16),
            ],
        )?;
        assert_eq!(placement.transfer_staging_bytes(&device)?, combined);
        assert_eq!(placement.transfer_staging_bytes(&Device::Cpu)?, combined);
    }
    Ok(())
}

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "requires WGPU hardware"]
async fn wgpu_placement_preserves_owners_and_checks_shared_capacity() -> Result<()> {
    use crate::{
        memory::{
            Capacity,
            MemoryDomain,
        },
        resource::{
            Arena,
            Phase,
        },
    };
    let first = Device::from_env()?;
    let second = Device::from_env()?;
    let owner = first.provider_owner().context("select a WGPU adapter")?;
    assert_ne!(first.provider_owner(), second.provider_owner());
    assert_ne!(Arena::on(&first)?, Arena::on(&second)?);
    assert_eq!(first.provider_owner(), first.clone().provider_owner());
    eprintln!("WGPU_MEMORY first={owner:?} second={:?}", second.provider_owner());
    let weight = [1f32, 2., 3., 4.].map(f32::to_le_bytes);
    let bytes = safetensors::serialize(
        [(
            "weight",
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], weight.as_flattened())?,
        )],
        None,
    )?;
    let placement = Placement::from_archive(
        SourceArchive::from_bytes(&bytes)?.into_owned(),
        vec![PlacementOwner::new("weights", first.clone(), 16)],
    )?;
    let _layer = crate::linear_b(2, 2, false, placement.builder(DType::F32)?).await?;
    placement.resolve(None)?;
    let bundle = placement.resource_bundle()?;
    assert!(bundle.backings.iter().any(|backing| backing.arena
        == Arena::Provider {
            owner: owner.id,
            domain: owner.domain
        }));
    let report = bundle.evaluate(
        &[Phase::new("load", bundle.all_components())],
        &[],
        Default::default(),
        |domain| placement.resource_capacity(domain),
    )?;
    assert!(report.accepted && !report.verified_fit);
    assert_eq!(report.phases[0].devices[0].shortfall_bytes, None);
    let mut extras = crate::resource::Bundle::default();
    let a = extras.backing("a", Arena::on(&first)?, 4);
    let b = extras.backing("b", Arena::on(&second)?, 12);
    extras.component("extra", [a, b])?;
    let combined = || -> Result<_> {
        let mut load = placement.resident_plan()?;
        load.append(&extras)?;
        Ok(load)
    };
    let mut calls = 0;
    combined()?.admit(
        &Default::default(),
        Default::default(),
        |_| {
            calls += 1;
            Ok(None)
        },
        |_, report| assert!(!report.verified_fit),
    )?;
    if let MemoryDomain::Shared { backend, .. } = owner.domain {
        assert_eq!(backend, "wgpu");
        assert_eq!(owner.domain, second.memory_domain());
        assert_eq!(calls, 1);
        let error = combined()?
            .admit(
                &Default::default(),
                Default::default(),
                |_| Ok(Capacity::Budget(31)),
                |_, _| {},
            )
            .unwrap_err();
        assert_eq!(
            error.downcast_ref::<crate::resource::Denied>().unwrap().report.phases[0].devices[0].shortfall_bytes,
            Some(1)
        );
        combined()?.admit(
            &Default::default(),
            Default::default(),
            |_| Ok(Capacity::Budget(32)),
            |_, _| {},
        )?;
    } else {
        assert_eq!(calls, 2);
    }
    assert_eq!(placement.stats()?.source.requested_bytes, 0);

    let fixed = Placement::from_archive(
        SourceArchive::from_bytes(&bytes)?.into_owned(),
        vec![PlacementOwner::new("weights", first, 64)],
    )?;
    let _fixed_layer = crate::linear_b(2, 2, false, fixed.builder(DType::F32)?).await?;
    fixed.resolve(Some(&PlacementProfile {
        weight_blocks: Some(WeightBlocks::Fixed(64u64.try_into()?)),
        ..Default::default()
    }))?;
    let bundle = fixed.resource_bundle()?;
    let report = bundle.evaluate(
        &[Phase::new("load", bundle.all_components())],
        &[],
        crate::resource::MemoryPolicy {
            host_bytes: Some(32),
            ..Default::default()
        },
        |_| Ok(Capacity::Budget(64)),
    )?;
    let expected = 16 + 2 * 64;
    assert_eq!(report.peak_host_bytes, expected);
    assert_eq!(report.phases[0].host_shortfall_bytes, Some(expected - 32));
    assert!(!report.accepted && !report.verified_fit);
    assert_eq!(fixed.stats()?.source.requested_bytes, 0);
    assert_eq!(fixed.stats()?.cache.allocated_bytes, [0]);
    Ok(())
}

async fn rejects_before_reading(configured: bool) -> Result<()> {
    let file = File(std::env::temp_dir().join(format!(
        "clumsy-preflight-{}-{configured}.safetensors",
        std::process::id()
    )));
    let weight = [1f32, 2., 3., 4.].map(f32::to_le_bytes);
    let bias = [5f32, 6.].map(f32::to_le_bytes);
    let values = [
        (
            "layer.weight",
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], weight.as_flattened())?,
        ),
        (
            "layer.bias",
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2], bias.as_flattened())?,
        ),
    ];
    std::fs::write(&file.0, safetensors::serialize(values, None)?)?;
    let placement = Placement::new(
        SourceArchive::open(&file.0).await?,
        vec![PlacementOwner::new("cpu", Device::Cpu, 24)],
    )?;
    let _layer = crate::linear(2, 2, placement.builder(DType::F32)?.pp("layer")).await?;
    placement.resolve(None)?;
    let loader = if configured {
        let admitted = placement.resident_plan()?.admit_weights()?;
        let loader = WeightLoader::new(
            placement.clone(),
            LoadOptions {
                slot_bytes: 16,
                slots_per_owner: 1,
            },
        )
        .await?;
        let error = admitted.materialize(|_, _, _, _| unreachable!()).await.unwrap_err();
        assert!(error.to_string().contains("loading configuration changed"));
        assert_eq!(placement.stats()?.source.requested_bytes, 0);
        Some(loader)
    } else {
        None
    };
    let bundle = placement.resource_bundle()?;
    let loading = bundle
        .components
        .iter()
        .find(|component| component.name == "loading")
        .unwrap();
    assert_eq!(
        loading
            .backings
            .iter()
            .map(|&id| bundle.backings[id].bytes)
            .sum::<u64>(),
        16
    );
    assert_eq!(
        bundle
            .evaluate(
                &[crate::resource::Phase::new("load", bundle.all_components())],
                &[],
                Default::default(),
                |_| Ok(None)
            )?
            .peak_host_bytes,
        40
    );
    if let Some(loader) = &loader {
        assert_eq!(loader.stats()?.staging_bytes, [0]);
    }
    let mut calls = 0;
    let error = placement
        .resident_plan()?
        .admit(
            &Default::default(),
            Default::default(),
            |_| {
                calls += 1;
                Ok(Some(AllocationMemory {
                    device: DeviceMemory {
                        free_bytes: 23,
                        total_bytes: 100,
                    },
                    pool: None,
                }))
            },
            |_, report| assert_eq!(report.phases[0].devices[0].additional_bytes, 24),
        )
        .unwrap_err();
    assert_eq!(calls, 1);
    assert!(error.downcast_ref::<crate::resource::Denied>().is_some());
    let stats = placement.stats()?;
    assert_eq!(stats.source.requested_bytes, 0);
    assert_eq!(stats.source.payload_bytes, 0);
    assert_eq!(stats.cache.allocated_bytes, [0]);
    assert!(stats.failure.is_none());
    // One exact idle match reduces additional demand, not the detached
    // footprint or a budget covering all live backing.
    let pool = placement.inner.runtime.borrow().cache.pools[0].clone();
    drop(pool.acquire(16, Device::Cpu.as_ref())?);
    let denied = placement
        .resident_plan()?
        .admit(
            &Default::default(),
            Default::default(),
            |_| Ok(crate::memory::Capacity::Budget(23)),
            |bundle, report| {
                assert_eq!(report.phases[0].devices[0].additional_bytes, 8);
                assert_eq!(report.peak_host_bytes, 40);
                let fresh = bundle
                    .evaluate(
                        &[crate::resource::Phase::new("return", bundle.all_components())],
                        &[],
                        Default::default(),
                        |_| Ok(None),
                    )
                    .unwrap();
                assert_eq!(fresh.phases[0].devices[0].additional_bytes, 24);
            },
        )
        .unwrap_err();
    assert_eq!(
        denied.downcast_ref::<crate::resource::Denied>().unwrap().report.phases[0].devices[0].shortfall_bytes,
        Some(1)
    );
    if let Some(loader) = &loader {
        assert_eq!(loader.stats()?.pending_replicas, 0);
        use std::{
            future::Future,
            task::{
                Context,
                Poll,
                Waker,
            },
        };
        let mut load = Box::pin(placement.materialize_resident());
        match load.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(result) => result?,
            Poll::Pending => {
                assert!(loader.stats()?.pending_replicas > 0);
                assert_eq!(placement.resident_plan()?.additional_bytes()?, 0);
                load.await?;
            }
        }
    } else {
        placement.materialize_resident().await?;
    }
    assert_eq!(placement.stats()?.source.payload_bytes, 24);
    assert_eq!(placement.resident_plan()?.additional_bytes()?, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn ordinary_preflight_rejects_before_payload_and_remains_retryable() -> Result<()> {
    rejects_before_reading(false).await
}
#[clumsy_compute_macros::test]
async fn configured_preflight_rejects_before_payload_and_remains_retryable() -> Result<()> {
    rejects_before_reading(true).await
}

async fn pageable_loading_backing(retained: bool) -> Result<()> {
    let device = Device::from_env()?;
    let provider = device.provider_owner().is_some();
    let file = File(std::env::temp_dir().join(format!(
        "clumsy-pageable-plan-{}-{retained}.safetensors",
        std::process::id()
    )));
    let weight = [1f32, 2., 3., 4.].map(f32::to_le_bytes);
    let bias = [5f32, 6.].map(f32::to_le_bytes);
    std::fs::write(
        &file.0,
        safetensors::serialize(
            [
                (
                    "layer.weight",
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], weight.as_flattened())?,
                ),
                (
                    "layer.bias",
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2], bias.as_flattened())?,
                ),
            ],
            None,
        )?,
    )?;
    let placement = Placement::new(
        SourceArchive::open(&file.0).await?,
        vec![PlacementOwner::new("weights", device.clone(), 24)],
    )?;
    let _layer = crate::linear(2, 2, placement.builder(DType::F32)?.pp("layer")).await?;
    let loader = if retained {
        Some(
            WeightLoader::new(
                placement.clone(),
                LoadOptions {
                    slot_bytes: 16,
                    slots_per_owner: 2,
                },
            )
            .await?,
        )
    } else {
        None
    };
    placement.resolve(Some(&PlacementProfile {
        host_cache_bytes: if retained { 24 } else { 0 },
        pin_host_cache: false,
        ..Default::default()
    }))?;
    let bundle = placement.resource_bundle()?;
    let phases = [crate::resource::Phase::new("load", bundle.all_components())];
    // Retaining both weights replaces the largest source scratch (16 bytes).
    // CPU backing counts as host; providers hold two upload buffers.
    let source = if retained { 24 } else { 16 };
    let expected = source
        + if provider {
            2 * 16
        } else if matches!(device, Device::Cpu) {
            24
        } else {
            16
        };
    let policy = crate::resource::MemoryPolicy {
        host_bytes: Some(expected),
        pinned_bytes: Some(0),
        ..Default::default()
    };
    let report = bundle.evaluate(&phases, &[], policy, |_| Ok(None))?;
    assert_eq!(report.peak_host_bytes, expected);
    assert_eq!(report.peak_pinned_bytes, 0);
    report.require()?;
    let rejected = bundle.evaluate(
        &phases,
        &[],
        crate::resource::MemoryPolicy {
            host_bytes: Some(expected - 1),
            ..policy
        },
        |_| Ok(None),
    )?;
    assert!(!rejected.accepted);
    assert_eq!(rejected.phases[0].host_shortfall_bytes, Some(1));
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    assert_eq!(placement.stats()?.cache.allocated_bytes, [0]);
    if let Some(loader) = loader {
        if provider {
            // The configured loader opens a native stream before reading the source.
            let error = loader.materialize_host().await.unwrap_err();
            assert!(error.to_string().contains("upload streams require a native backend"));
            assert_eq!(placement.stats()?.source.requested_bytes, 0);
            return Ok(());
        }
        loader.materialize_host().await?;
        assert_eq!(placement.stats()?.cache.host_bytes, 24);
        placement.materialize_resident().await?;
        assert_eq!(loader.stats()?.staging_bytes, [0]);
    } else {
        placement.materialize_resident().await?;
    }
    assert_eq!(placement.stats()?.source.payload_bytes, 24);
    assert_eq!(placement.stats()?.cache.allocated_bytes, [24]);
    assert_eq!(placement.resident_plan()?.additional_bytes()?, 0);
    device.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn synchronous_upload_staging_is_pageable() -> Result<()> {
    pageable_loading_backing(false).await
}

#[clumsy_compute_macros::test]
async fn retained_pageable_sources_include_native_upload_staging() -> Result<()> {
    pageable_loading_backing(true).await
}
