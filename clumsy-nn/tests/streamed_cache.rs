//! Small immutable-cache fixtures; capacity and exact values, not throughput claims.
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use safetensors::tensor::TensorView;
use std::{
    fs,
    path::PathBuf,
};
struct Fixture(PathBuf);
impl Fixture {
    fn new(label: &str) -> Result<Self> {
        let dir = std::env::temp_dir().join(format!("clumsy-streamed-{}-{label}", std::process::id()));
        fs::create_dir(&dir)?;
        let fixture = Self(dir);
        let mut data = Vec::new();
        for (i, name) in ["a", "b", "c"].iter().enumerate() {
            let base = i as f32 * 10.;
            data.push((
                format!("{name}.weight"),
                vec![2, 2],
                [1. + base, 2. + base, 3. + base, 4. + base]
                    .map(f32::to_le_bytes)
                    .as_flattened()
                    .to_vec(),
            ));
            data.push((
                format!("{name}.bias"),
                vec![2],
                [5. + base, 6. + base].map(f32::to_le_bytes).as_flattened().to_vec(),
            ));
        }
        let views = data
            .iter()
            .map(|(n, s, b)| Ok((n.as_str(), TensorView::new(safetensors::Dtype::F32, s.clone(), b)?)))
            .collect::<Result<Vec<_>>>()?;
        fs::write(
            fixture.0.join("model.safetensors"),
            safetensors::serialize(views, None)?,
        )?;
        Ok(fixture)
    }
    async fn cache(&self, budget: u64, device: Device) -> Result<Placement> {
        Placement::new(
            SourceArchive::open(&self.0).await?,
            vec![PlacementOwner::new("compute", device, budget)],
        )
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn policy() -> PlacementProfile {
    PlacementProfile {
        default_residency: Residency::Streamed,
        ..Default::default()
    }
}
async fn packed_cycle(device: Device, label: &str) -> Result<()> {
    let f = Fixture::new(label)?;
    let p = f.cache(64, device.clone()).await?;
    let layers = layers(&p).await?;
    let report = p.resolve(Some(&PlacementProfile {
        weight_blocks: Some(WeightBlocks::Fixed(64u64.try_into().unwrap())),
        ..policy()
    }))?;
    assert_eq!(report.blocks.len(), 2);
    assert!(
        report
            .blocks
            .iter()
            .all(|b| b.bytes == 64 && b.members.iter().all(|(_, offset)| offset % 16 == 0))
    );
    assert_eq!(p.stats()?.source.payload_bytes, 0);
    let first = layers[0].weight().acquire().await?;
    let bias = layers[0].bias().unwrap().acquire().await?;
    assert!(first.shares_storage(&bias));
    assert!(first.layout().is_contiguous() && bias.layout().is_contiguous());
    assert_eq!(first.storage().num_bytes(), 16);
    assert_eq!(bias.storage().num_bytes(), 8);
    let escaped = bias.clone();
    first.finish().await?;
    bias.finish().await?;
    assert_eq!(
        layers[1]
            .forward_single(&input()?)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [365., 426.]
    );
    assert_eq!(
        p.stats()?.source.payload_bytes,
        48,
        "merged neighboring group is already loaded"
    );
    assert!(layers[2].weight().acquire().await.is_err());
    assert_eq!(escaped.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [5., 6.]);
    drop(escaped);
    for i in [2, 0, 2, 1] {
        let output = layers[i]
            .forward_single(&input()?)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        assert_eq!(
            output.as_slice::<f32>()?,
            [55. + i as f32 * 310., 116. + i as f32 * 310.]
        );
        assert!(p.stats()?.cache.allocated_bytes[0] <= 64);
    }
    let stats = p.stats()?;
    assert!(stats.cache.reused_allocations >= 4);
    assert_eq!(stats.cache.peak_allocated_bytes, [64]);
    assert_eq!(stats.cache.reserved_bytes, [0]);
    p.trim_evictable().await?;
    assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn packed_groups_share_contiguous_leaves_and_reuse_fixed_blocks() -> Result<()> {
    packed_cycle(Device::Cpu, "packed-cpu").await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA data and NN images"]
async fn cuda_packed_groups_reuse_fixed_blocks() -> Result<()> {
    packed_cycle(Device::cuda(0)?, "packed-cuda").await
}
#[clumsy_compute_macros::test]
async fn packed_padding_preflight_and_oversized_fallback() -> Result<()> {
    let f = Fixture::new("packed-plan")?;
    let p = f.cache(24, Device::Cpu).await?;
    let layer = layers_for_one(&p).await?;
    assert!(
        p.resolve(Some(&PlacementProfile {
            weight_blocks: Some(WeightBlocks::Fixed(16u64.try_into().unwrap())),
            ..policy()
        }))
        .is_err()
    );
    assert_eq!(p.stats()?.source.payload_bytes, 0);
    let report = p.resolve(Some(&PlacementProfile {
        weight_blocks: Some(WeightBlocks::Fixed(8u64.try_into().unwrap())),
        ..policy()
    }))?;
    let mut sizes = report.blocks.iter().map(|block| block.bytes).collect::<Vec<_>>();
    sizes.sort_unstable();
    assert_eq!(sizes, [8, 16]);
    assert_eq!(layer.forward_single(&input()?).await?.as_slice::<f32>()?, [55., 116.]);
    assert_eq!(p.stats()?.cache.allocated_bytes, [24]);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn compact_resident_blocks_charge_populated_extents_and_preserve_limits() -> Result<()> {
    let f = Fixture::new("compact-resident")?;
    let mut map = PlacementProfile {
        weight_blocks: Some(WeightBlocks::compact(64)?),
        ..Default::default()
    };
    let p = Placement::from_profile(SourceArchive::open(&f.0).await?, Device::Cpu, &map, None)?;
    let layers = layers(&p).await?;
    map.weight_budgets.insert("cpu".into(), 72);
    assert!(
        p.resolve(Some(&map)).is_err(),
        "alignment gaps still count against explicit limits"
    );
    assert_eq!(p.stats()?.source.payload_bytes, 0);
    assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    map.weight_budgets.insert("cpu".into(), 80);
    let report = p.resolve(Some(&map))?;
    assert_eq!(report.weight_bytes["cpu"], 72);
    assert_eq!(report.weight_budgets["cpu"], 80);
    assert_eq!(p.resident_plan()?.additional_bytes()?, 80);
    assert_eq!(
        report.blocks.iter().map(|block| block.bytes).collect::<Vec<_>>(),
        [56, 24]
    );
    assert!(
        report
            .blocks
            .iter()
            .all(|block| block.bytes == block.payload_bytes && block.members.values().all(|offset| offset % 16 == 0))
    );
    let mut observations = 0;
    p.materialize_resident_observed(|_, _, _, _| {
        p.stats().unwrap();
        observations += 1;
    })
    .await?;
    assert_eq!(observations, 6);
    assert_eq!(p.stats()?.source.payload_bytes, 72);
    for (i, layer) in layers.iter().enumerate() {
        assert_eq!(
            layer.forward_single(&input()?).await?.as_slice::<f32>()?,
            [55. + i as f32 * 310., 116. + i as f32 * 310.]
        );
    }
    p.materialize_resident().await?;
    assert_eq!(p.stats()?.source.payload_bytes, 72);
    assert_eq!(p.stats()?.cache.allocated_bytes, [80]);
    assert_eq!(p.resident_plan()?.additional_bytes()?, 0);
    assert!(WeightBlocks::compact(0).is_err());
    map.weight_blocks = Some(WeightBlocks::compact(u64::MAX)?);
    assert!(Placement::from_profile(SourceArchive::open(&f.0).await?, Device::Cpu, &map, None).is_err());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn compact_source_budget_includes_declared_leading_regions() -> Result<()> {
    let f = Fixture::new("compact-regions")?;
    let bytes = [1f32, 2., 3., 4.].map(f32::to_le_bytes);
    fs::write(
        f.0.join("model.safetensors"),
        safetensors::serialize(
            [(
                "whole",
                TensorView::new(safetensors::Dtype::F32, vec![4], bytes.as_flattened())?,
            )],
            None,
        )?,
    )?;
    let map = PlacementProfile {
        weight_blocks: Some(WeightBlocks::compact(64)?),
        ..Default::default()
    };
    let p = Placement::from_profile(SourceArchive::open(&f.0).await?, Device::Cpu, &map, None)?;
    let full = StateInfo {
        name: "whole".into(),
        role: Role::Parameter,
        dtype: DType::F32,
        shape: vec![4],
        encoding: None,
        policy: None,
        gradient_dtype: None,
        held: None,
    };
    for i in 0..4 {
        p.declare_leading_region(&format!("part.{i}.weight"), &full, i..i + 1, &[1, 1])?;
    }
    let mut layers = Vec::new();
    for i in 0..4 {
        layers.push(linear_b(1, 1, false, p.builder(DType::F32)?.pp(format!("part.{i}"))).await?);
    }
    let report = p.resolve(Some(&map))?;
    assert_eq!(report.blocks.len(), 1);
    assert_eq!(report.blocks[0].bytes, 52);
    p.materialize_resident().await?;
    for (i, layer) in layers.iter().enumerate() {
        assert_eq!(
            layer
                .forward_single(&Tensor::from_slice(&[2f32], &[1, 1])?)
                .await?
                .as_slice::<f32>()?,
            [2. * (i + 1) as f32]
        );
    }
    assert_eq!(p.stats()?.source.payload_bytes, 16);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn compact_source_budget_ignores_unused_numerical_types() -> Result<()> {
    let f = Fixture::new("compact-unused")?;
    let bytes = 3f32.to_le_bytes();
    fs::write(
        f.0.join("model.safetensors"),
        safetensors::serialize(
            [
                (
                    "layer.weight",
                    TensorView::new(safetensors::Dtype::F32, vec![1, 1], &bytes)?,
                ),
                ("unused", TensorView::new(safetensors::Dtype::BOOL, vec![1], &[1])?),
            ],
            None,
        )?,
    )?;
    for block in [None, Some(64)] {
        let map = PlacementProfile {
            weight_blocks: block.map(WeightBlocks::compact).transpose()?,
            ..Default::default()
        };
        let p = Placement::from_profile(SourceArchive::open(&f.0).await?, Device::Cpu, &map, None)?;
        let layer = linear_b(1, 1, false, p.builder(DType::F32)?.pp("layer")).await?;
        p.resolve(Some(&map))?;
        p.materialize_resident().await?;
        assert_eq!(
            layer
                .forward_single(&Tensor::from_slice(&[2f32], &[1, 1])?)
                .await?
                .as_slice::<f32>()?,
            [6.]
        );
        assert_eq!(p.stats()?.source.payload_bytes, 4);
    }
    Ok(())
}
async fn layers(p: &Placement) -> Result<Vec<Linear>> {
    let vb = p.builder(DType::F32)?;
    let mut layers = Vec::new();
    for name in ["a", "b", "c"] {
        layers.push(linear(2, 2, vb.pp(name)).await?);
    }
    Ok(layers)
}
fn input() -> Result<Tensor> {
    Tensor::from_slice(&[10f32, 20.], &[1, 2])
}
async fn cycle(device: Device, label: &str) -> Result<()> {
    let f = Fixture::new(label)?;
    let p = f.cache(48, device.clone()).await?;
    let layers = layers(&p).await?;
    let vb = VarBuilder::from_archive(SourceArchive::open(&f.0).await?, DType::F32, Device::Cpu);
    let mut reference = Vec::new();
    for n in ["a", "b", "c"] {
        reference.push(linear(2, 2, vb.pp(n)).await?);
    }
    p.resolve(Some(&policy()))?;
    assert_eq!(p.stats()?.source.payload_bytes, 0);
    for i in [0, 1, 0, 2, 1, 2, 0, 1, 2] {
        let got = layers[i].forward_single(&input()?).await?;
        assert!(got.device().same_device(&device.as_ref()));
        assert_eq!(
            to_le_bytes(&got.to_device(&Device::Cpu).await?).await?,
            to_le_bytes(&reference[i].forward_single(&input()?).await?).await?
        );
        let stats = p.stats()?;
        assert!(stats.cache.allocated_bytes[0] <= 48 && stats.cache.peak_allocated_bytes[0] <= 48);
        assert_eq!(stats.cache.reserved_bytes, [0]);
        assert_eq!(stats.active_leases, 0);
    }
    let stats = p.stats()?;
    assert_eq!(stats.source.payload_bytes, 7 * 24);
    assert!(stats.cache.evictions > 0 && stats.cache.reloads > 0 && stats.cache.reused_allocations > 0);
    assert_eq!(stats.cache.hit_bytes, 2 * 24);
    // Layers still exist; dropping replica owners really returns/releases backing.
    p.trim_evictable().await?;
    assert_eq!(p.stats()?.resident_weight_bytes["compute"], 0);
    assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    assert_eq!(
        layers[0]
            .forward_single(&input()?)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [55., 116.]
    );
    println!(
        "STREAMED_CACHE_PASS {label}: exact reloads, 48-byte bound, pooled reuse, complete release with live layers"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_load_compute_evict_reload() -> Result<()> {
    cycle(Device::Cpu, "cpu").await
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and HIP with qualified data/NN images"]
async fn native_load_compute_evict_reload() -> Result<()> {
    cycle(Device::cuda(0)?, "cuda").await?;
    cycle(Device::hip(0)?, "hip").await
}

#[clumsy_compute_macros::test]
async fn active_and_escaped_views_block_admission_without_partial_eviction() -> Result<()> {
    let f = Fixture::new("leases")?;
    let p = f.cache(24, Device::Cpu).await?;
    let layers = layers(&p).await?;
    p.resolve(Some(&policy()))?;
    let first = layers[0].weight().acquire().await?;
    let second = layers[0].bias().unwrap().acquire().await?;
    assert_eq!(p.stats()?.source.payload_bytes, 24);
    assert!(layers[1].weight().acquire().await.is_err());
    assert_eq!(p.stats()?.cache.evictions, 0);
    first.finish().await?;
    assert!(layers[1].weight().acquire().await.is_err());
    second.finish().await?;
    let lease = layers[0].weight().acquire().await?;
    let escaped = lease.permute(&[1, 0])?;
    lease.finish().await?;
    assert!(layers[1].weight().acquire().await.is_err());
    assert_eq!(p.stats()?.cache.evictions, 0);
    assert_eq!(escaped.contiguous().await?.as_slice::<f32>()?, [1., 3., 2., 4.]);
    drop(escaped);
    layers[1].weight().acquire().await?.finish().await?;
    assert_eq!(p.stats()?.source.payload_bytes, 48);
    assert_eq!(p.stats()?.cache.blocked_admissions, 3);
    let forgotten = layers[1].weight().acquire().await?;
    std::mem::forget(forgotten);
    assert!(layers[0].weight().acquire().await.is_err());
    assert_eq!(p.stats()?.active_leases, 1);
    assert!(p.stats()?.cache.allocated_bytes[0] <= 24);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn protected_state_and_staging_caps_are_checked_before_loading() -> Result<()> {
    let f = Fixture::new("protected")?;
    let p = f.cache(48, Device::Cpu).await?;
    let layers = layers(&p).await?;
    let mut map = policy();
    map.rules.push(PlacementRule {
        select: PlacementSelector::Group("a".into()),
        compute: "compute".into(),
        residency: Residency::Resident,
    });
    map.staging_bytes = Some(8);
    assert!(p.resolve(Some(&map)).is_err());
    assert_eq!(p.stats()?.source.payload_bytes, 0);
    map.staging_bytes = Some(16);
    p.resolve(Some(&map))?;
    p.materialize_resident().await?;
    for i in [1, 2, 1, 2] {
        layers[i].weight().acquire().await?.finish().await?;
    }
    assert_eq!(p.stats()?.source.payload_bytes, 5 * 24);
    let a = p
        .cache_entries()?
        .into_iter()
        .filter(|e| e.name.starts_with("a."))
        .collect::<Vec<_>>();
    assert!(a.iter().all(|e| e.state == ResidencyState::Ready && e.generation == 1));
    p.trim_evictable().await?;
    assert_eq!(p.stats()?.resident_weight_bytes["compute"], 24);
    let too_small = f.cache(23, Device::Cpu).await?;
    let _ = layers_for_one(&too_small).await?;
    assert!(too_small.resolve(Some(&policy())).is_err());
    assert_eq!(too_small.stats()?.source.payload_bytes, 0);
    Ok(())
}
async fn layers_for_one(p: &Placement) -> Result<Linear> {
    linear(2, 2, p.builder(DType::F32)?.pp("a")).await
}
#[clumsy_compute_macros::test]
async fn bounded_host_retention_avoids_rereading_evicted_weights() -> Result<()> {
    let f = Fixture::new("host")?;
    let p = f.cache(24, Device::Cpu).await?;
    let layers = layers(&p).await?;
    let mut map = policy();
    map.host_cache_bytes = 72;
    p.resolve(Some(&map))?;
    for i in [0, 1, 2, 0, 1, 2] {
        layers[i].weight().acquire().await?.finish().await?;
    }
    let stats = p.stats()?;
    assert_eq!(stats.source.payload_bytes, 72);
    assert_eq!(stats.cache.host_hit_bytes, 72);
    assert_eq!(stats.cache.host_bytes, 72);
    assert!(stats.cache.peak_host_bytes <= 72);
    assert!(stats.cache.peak_allocated_bytes[0] <= 24);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires a selected native device"]
async fn pinned_host_cache_recycles_within_budget() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    // 16 bytes forces eviction between weight and bias in a single group.
    for capacity in [16, 72] {
        let f = Fixture::new(&format!("pinned-{capacity}"))?;
        let p = f.cache(24, device.clone()).await?;
        let layers = layers(&p).await?;
        let mut map = policy();
        map.host_cache_bytes = capacity;
        map.pin_host_cache = true;
        p.resolve(Some(&map))?;
        for i in [0, 1, 2, 0, 1, 2] {
            let output = layers[i].forward_single(&input()?).await?;
            let actual = output.to_device(&Device::Cpu).await?;
            let base = i as f32 * 310.;
            assert_eq!(&*actual.as_slice::<f32>()?, &[55. + base, 116. + base]);
            let stats = p.stats()?;
            assert!(stats.cache.host_bytes <= capacity && stats.cache.peak_host_bytes <= capacity);
            assert_eq!(stats.active_leases, 0);
        }
        if capacity == 72 {
            assert_eq!(p.stats()?.source.payload_bytes, 72);
            assert_eq!(p.stats()?.cache.host_hit_bytes, 72);
        }
        p.trim_evictable().await?;
        assert_eq!(p.stats()?.resident_weight_bytes["compute"], 0);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn shared_streamed_members_remain_protected_by_every_active_group() -> Result<()> {
    use std::collections::BTreeMap;
    let f = Fixture::new("shared-active")?;
    let p = f.cache(24, Device::Cpu).await?;
    let vb = p.builder(DType::F32)?;
    let a = linear(2, 2, vb.pp("a")).await?;
    let bindings = BTreeMap::from([("weight".into(), "a.weight".into())]);
    let b = linear(2, 2, vb.pp("b").with_bindings(&bindings)?).await?;
    let c = linear(2, 2, vb.pp("c")).await?;
    p.resolve(Some(&policy()))?;
    a.weight().acquire().await?.finish().await?;
    let live = b.weight().acquire().await?;
    assert_eq!(p.stats()?.source.payload_bytes, 32);
    assert!(c.weight().acquire().await.is_err());
    assert_eq!(live.as_slice::<f32>()?, [1., 2., 3., 4.]);
    live.finish().await?;
    c.weight().acquire().await?.finish().await?;
    assert!(p.stats()?.cache.peak_allocated_bytes[0] <= 24);
    Ok(())
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA/HIP; injects a recorded error, never a native GPU fault"]
async fn explicit_trim_failure_prevents_subsequent_cached_acquisition() -> Result<()> {
    for (device, label) in [(Device::cuda(0)?, "trim-cuda"), (Device::hip(0)?, "trim-hip")] {
        let f = Fixture::new(label)?;
        let p = f.cache(24, device.clone()).await?;
        let layer = layers_for_one(&p).await?;
        p.resolve(Some(&policy()))?;
        layer.weight().acquire().await?.finish().await?;
        // Invalid extent fails before allocation. Queue the existing structured
        // error so the next completed wait exercises the normal failure channel.
        macro_rules! pending_error {
            ($gpu:expr) => {{
                let error = unsafe { $gpu.stream().alloc::<u32>(usize::MAX) }.unwrap_err();
                $gpu.context().record_err::<()>(Err(error));
            }};
        }
        match &device {
            Device::Cuda(gpu) => pending_error!(gpu),
            Device::Hip(gpu) => pending_error!(gpu),
            _ => unreachable!(),
        }
        assert!(p.trim_evictable().await.is_err());
        let stats = p.stats()?;
        assert_eq!(stats.cache.evictions, 0);
        assert_eq!(stats.resident_weight_bytes["compute"], 24);
        assert!(
            stats.failure.is_some(),
            "explicit trim completion failure must poison the manager"
        );
        assert!(
            layer.weight().acquire().await.is_err(),
            "a cached hit must not bypass the completion failure"
        );
        println!("TRIM_FAILURE_PASS {label}: failure retained, no replica recycled, cached acquisition rejected");
    }
    Ok(())
}
