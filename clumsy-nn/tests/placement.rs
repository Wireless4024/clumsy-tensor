//! Exact small fixtures for construction, resolution and group lifetime, not cache benchmarks.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
#[cfg(all(feature = "cuda", feature = "hip"))]
use clumsy_tensor::bytes::to_le_bytes;
#[path = "common/rounded_weight.rs"]
mod rounded_weight;
use clumsy_nn::*;
use safetensors::tensor::TensorView;
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
};

#[test]
fn detached_placement_metadata_is_thread_safe() {
    fn transferable<T: Send + Sync>(_: T) {}

    // Only the device itself may bind a placement owner to a thread.
    transferable(PlacementOwner::new("cpu", Device::Cpu, 24).id);
    transferable(ResolvedCluster {
        groups: Box::new(["layer".into()]),
        capacity_bytes: 24,
        payload_bytes: 24,
    });
}

struct Files(PathBuf);
impl Files {
    fn new(label: &str, layers: &[&str]) -> Result<Self> {
        let root = std::env::temp_dir().join(format!("clumsy-placement-{}-{label}", std::process::id()));
        fs::create_dir(&root)?;
        let fixture = Self(root);
        let w = [1f32, 2., 3., 4.].map(f32::to_le_bytes);
        let b = [5f32, 6.].map(f32::to_le_bytes);
        let mut weights = Vec::new();
        let mut biases = Vec::new();
        let mut index = BTreeMap::new();
        for layer in layers {
            let weight = format!("{layer}.weight");
            let bias = format!("{layer}.bias");
            index.insert(weight.clone(), "weights.safetensors");
            index.insert(bias.clone(), "biases.safetensors");
            weights.push((
                weight,
                TensorView::new(safetensors::Dtype::F32, vec![2, 2], w.as_flattened())?,
            ));
            biases.push((
                bias,
                TensorView::new(safetensors::Dtype::F32, vec![2], b.as_flattened())?,
            ));
        }
        let metadata = Some(
            [
                ("clumsy.placement.v1".into(), "hip(99)".into()),
                (MODEL_METADATA_KEY.into(), "ignored raw annotation".into()),
            ]
            .into_iter()
            .collect(),
        );
        fs::write(
            fixture.0.join("weights.safetensors"),
            safetensors::serialize(weights, metadata)?,
        )?;
        fs::write(
            fixture.0.join("biases.safetensors"),
            safetensors::serialize(biases, None)?,
        )?;
        fs::write(
            fixture.0.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map":index}))?,
        )?;
        fs::write(fixture.0.join("placement.json"), b"invalid and unselected")?;
        Ok(fixture)
    }
    async fn placement(&self, budget: u64) -> Result<Placement> {
        Placement::new(
            SourceArchive::open(&self.0).await?,
            vec![PlacementOwner::new("first", Device::Cpu, budget)],
        )
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn placement_format_and_weight_blocks_round_trip_as_one_choice() -> Result<()> {
    for mode in ["fixed", "compact"] {
        let json = serde_json::json!({"format":"clumsy.placement.v1", "weight_blocks":{(mode):64}});
        let profile = PlacementProfile::from_json(&json.to_string())?;
        assert_eq!(profile.weight_blocks.unwrap().capacity()?, 64);
        let encoded = serde_json::to_value(&profile)?;
        assert_eq!(encoded["format"], json["format"]);
        assert_eq!(encoded["weight_blocks"], json["weight_blocks"]);
        assert_eq!(PlacementProfile::from_json(&profile.to_json()?)?, profile);
    }
    for invalid in [
        r#"{"format":"unknown"}"#,
        r#"{"format":{"clumsy.placement.v1":null},"weight_blocks":{"fixed":64}}"#,
        r#"["clumsy.placement.v1",0,false,null,{"fixed":64},null,"resident",[],{}]"#,
        r#"{"format":"clumsy.placement.v1","weight_blocks":{"fixed":64,"compact":32}}"#,
        r#"{"format":"clumsy.placement.v1","weight_blocks":{"fixed":0}}"#,
        r#"{"format":"clumsy.placement.v1","block_bytes":64}"#,
        r#"{"format":"clumsy.placement.v1","compact_block_bytes":64}"#,
    ] {
        assert!(PlacementProfile::from_json(invalid).is_err(), "{invalid}");
    }
    Ok(())
}

fn profile(residency: Residency) -> PlacementProfile {
    PlacementProfile {
        default_residency: residency,
        ..Default::default()
    }
}
fn input() -> Result<Tensor> {
    Tensor::from_slice(&[10f32, 20.], &[1, 2])
}

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "requires a WGPU adapter and the NN and binary shaders"]
async fn wgpu_cancelled_eager_groups_release_their_leases() -> Result<()> {
    use futures_util::future::{
        AbortHandle,
        Abortable,
    };

    let device = Device::from_env()?;
    let files = Files::new("eager-wgpu", &["a", "b"])?;
    let placement = Placement::new(
        SourceArchive::open(&files.0).await?,
        vec![PlacementOwner::new("first", device.clone(), 48)],
    )?;
    let vb = placement.builder(DType::F32)?;
    let a = linear(2, 2, vb.pp("a")).await?;
    let b = linear(2, 2, vb.pp("b")).await?;
    placement.resolve(Some(&profile(Residency::Resident)))?;
    placement.materialize_resident().await?;
    let x = input()?.to_device(&device).await?;

    // Cancel after the nested forward has queued work but before the shared wait.
    let (cancel, registration) = AbortHandle::new_pair();
    let run = placement.execute_eager(&device, async {
        let _output = a.forward_single(&x).await?;
        assert_eq!(placement.stats()?.active_leases, 2);
        cancel.abort();
        std::future::pending::<Result<()>>().await
    });
    let result = Abortable::new(run, registration).await;
    assert!(result.is_err(), "{result:?}");
    let stats = placement.stats()?;
    assert_eq!(stats.active_leases, 0);
    assert!(stats.failure.is_none());

    let output = placement.execute_eager(&device, b.forward_single(&x)).await?;
    assert_eq!(output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [55., 116.]);
    assert_eq!(placement.stats()?.active_leases, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn prepared_execution_holds_nested_groups_until_completion_or_drop() -> Result<()> {
    let files = Files::new("prepared-execution", &["a", "b"])?;
    let placement = files.placement(48).await?;
    let vb = placement.builder(DType::F32)?;
    let a = linear(2, 2, vb.pp("a")).await?;
    let b = linear(2, 2, vb.pp("b")).await?;
    placement.resolve(Some(&profile(Residency::Deferred)))?;
    let prepared = placement.prepare_execution(&Device::Cpu).await?;
    assert_eq!(placement.stats()?.active_leases, 2);
    for layer in [&a, &b] {
        assert_eq!(layer.forward_single(&input()?).await?.as_slice::<f32>()?, [55., 116.]);
    }
    assert!(
        a.forward_single(&Tensor::from_slice(&[1f32, 2., 3.], &[1, 3])?)
            .await
            .is_err()
    );
    assert_eq!(placement.stats()?.active_leases, 2);
    prepared.finish().await?;
    let before = placement.stats()?;
    assert_eq!(before.active_leases, 0);
    assert_eq!(before.source.payload_bytes, 48);
    let failed = placement
        .execute::<()>(&Device::Cpu, async {
            assert_eq!(placement.stats()?.active_leases, 2);
            anyhow::bail!("forward failed")
        })
        .await;
    assert_eq!(failed.unwrap_err().to_string(), "forward failed");
    assert_eq!(placement.stats()?.active_leases, 0);
    let prepared = placement.prepare_execution(&Device::Cpu).await?;
    drop(prepared);
    let after = placement.stats()?;
    assert_eq!(after.active_leases, 0);
    assert_eq!(after.source.payload_bytes, before.source.payload_bytes);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn discovery_resolves_before_payload_and_preserves_logical_views() -> Result<()> {
    let files = Files::new("deferred", &["proj"])?;
    let placement = files.placement(24).await?;
    let vb = placement.builder(DType::F32)?;
    let layer = linear(2, 2, vb.pp("proj")).await?;
    assert!(layer.weight().is_logical());
    assert!(layer.weight().as_tensor().is_err());
    let reshaped = layer.weight().reshape(&[4])?;
    let transposed = layer.weight().permute(&[1, 0])?;
    assert!(layer.weight().reshape(&[3]).is_err());
    assert_eq!(reshaped.numel(), 4);
    assert!(layer.weight().acquire().await.is_err());
    assert!(layer.forward_single(&input()?).await.is_err());
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    let report = placement.resolve(Some(&profile(Residency::Deferred)))?;
    assert_eq!(report.groups[0].compute.as_ref(), "first");
    assert_eq!(report.weight_bytes["first"], 24);
    assert_eq!(placement.resident_plan()?.additional_bytes()?, 0);
    placement.materialize_resident().await?;
    assert_eq!(placement.stats()?.resident_weight_bytes["first"], 0);
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    assert!(placement.builder(DType::F32).is_err());
    let groups = placement.groups()?;
    assert!(linear(2, 2, vb.pp("late")).await.is_err());
    assert_eq!(placement.groups()?, groups);
    let before = placement.stats()?.source.payload_bytes;
    assert!(
        layer
            .forward_single(&Tensor::from_slice(&[1f32, 2., 3.], &[1, 3])?)
            .await
            .is_err()
    );
    assert_eq!(placement.stats()?.source.payload_bytes, before);
    // Calling a numerical implementation directly cannot bypass group protection.
    assert!(layer.forward_impl_t(&[input()?], false).await.is_err());
    assert_eq!(layer.forward_single(&input()?).await?.as_slice::<f32>()?, [55., 116.]);
    assert_eq!(placement.stats()?.source.payload_bytes, 24);
    assert_eq!(placement.stats()?.active_leases, 0);
    let weight = transposed.acquire().await?;
    assert!(weight.as_slice::<f32>().is_err());
    assert_eq!(weight.contiguous().await?.as_slice::<f32>()?, [1., 3., 2., 4.]);
    weight.finish().await?;
    assert_eq!(reshaped.acquire().await?.as_slice::<f32>()?, [1., 2., 3., 4.]);
    let erased = DynModule::new(layer);
    assert_eq!(
        erased.forward_single(&input()?).await?[0].as_slice::<f32>()?,
        [55., 116.]
    );
    assert_eq!(placement.stats()?.source.payload_bytes, 24);
    assert_eq!(placement.stats()?.loaded_groups, 1);
    assert_eq!(placement.stats()?.active_leases, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn invalid_maps_budgets_and_owners_fail_before_reading() -> Result<()> {
    let files = Files::new("rules", &["a", "b"])?;
    assert!(Placement::new(SourceArchive::open(&files.0).await?, Vec::new()).is_err());
    assert!(
        Placement::new(
            SourceArchive::open(&files.0).await?,
            vec![
                PlacementOwner::new("a", Device::Cpu, 48),
                PlacementOwner::new("b", Device::Cpu, 48)
            ]
        )
        .is_err()
    );
    let placement = files.placement(48).await?;
    let vb = placement.builder(DType::F32)?;
    let _a = linear(2, 2, vb.pp("a")).await?;
    let _b = linear(2, 2, vb.pp("b")).await?;
    for bad in [
        PlacementProfile {
            default_compute: Some("missing".into()),
            ..Default::default()
        },
        PlacementProfile {
            rules: vec![PlacementRule {
                select: PlacementSelector::Group("a.weight".into()),
                compute: "first".into(),
                residency: Residency::Resident,
            }],
            ..Default::default()
        },
        PlacementProfile {
            rules: vec![PlacementRule {
                select: PlacementSelector::Kind("absent-kind".into()),
                compute: "first".into(),
                residency: Residency::Resident,
            }],
            ..Default::default()
        },
        PlacementProfile {
            rules: vec![
                PlacementRule {
                    select: PlacementSelector::Group("a".into()),
                    compute: "first".into(),
                    residency: Residency::Resident
                };
                2
            ],
            ..Default::default()
        },
        PlacementProfile {
            weight_budgets: BTreeMap::from([("first".into(), 23)]),
            ..Default::default()
        },
        PlacementProfile {
            weight_budgets: BTreeMap::from([("first".into(), 47)]),
            ..profile(Residency::Deferred)
        },
        PlacementProfile {
            weight_budgets: BTreeMap::from([("first".into(), 49)]),
            ..Default::default()
        },
    ] {
        assert!(placement.resolve(Some(&bad)).is_err());
        assert_eq!(placement.stats()?.source.payload_bytes, 0);
    }
    assert!(PlacementProfile::from_json(r#"{"format":"clumsy.placement.v1","device":"hip(0)"}"#).is_err());
    assert!(PlacementProfile::from_json(r#"{"format":"clumsy.placement.v1","default_residency":"unknown"}"#).is_err());
    assert!(
        PlacementProfile::from_json(r#"{"format":"clumsy.placement.v1","weight_budgets":{"first":24,"first":48}}"#)
            .is_err()
    );
    let policy = PlacementProfile {
        rules: vec![
            PlacementRule {
                select: PlacementSelector::Kind("linear".into()),
                compute: "first".into(),
                residency: Residency::Deferred,
            },
            PlacementRule {
                select: PlacementSelector::Group("b".into()),
                compute: "first".into(),
                residency: Residency::Resident,
            },
        ],
        ..Default::default()
    };
    let path = files.0.join("selected.json");
    fs::write(&path, policy.to_json()?)?;
    let report = placement.resolve(Some(&PlacementProfile::load(&path)?))?;
    assert_eq!(report.groups[0].residency, Residency::Deferred);
    assert_eq!(report.groups[1].residency, Residency::Resident);
    let mut observed = Vec::new();
    placement
        .materialize_resident_observed(|name, ready, completed, total| {
            assert!(
                placement.stats().is_ok(),
                "observer must run outside the placement borrow"
            );
            observed.push((name.to_owned(), ready, completed, total));
        })
        .await?;
    assert_eq!(observed, [("b".into(), false, 0, 1), ("b".into(), true, 1, 1)]);
    assert_eq!(placement.stats()?.source.payload_bytes, 24);
    assert_eq!(placement.stats()?.resident_weight_bytes["first"], 24);
    assert!(placement.resolve(None).is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn prefix_ranges_resolve_before_payload_and_reuse_the_default_owner() -> Result<()> {
    let names = ["model.layers.0", "model.layers.2", "model.layers.3", "model.layers.10"];
    let files = Files::new("prefix-ranges", &names)?;
    for spec in [
        "model.layers.[3..3]=cpu",
        "model.layers.[4..2]=cpu",
        "model.layers.[-1..2]=cpu",
        "model..layers=cpu",
        "a=unknown",
    ] {
        assert!(PlacementProfile::from_spec(spec).is_err(), "{spec}");
    }
    let mut profile = PlacementProfile::from_spec("model.layers.[..3]=cpu")?;
    let placement = Placement::from_profile(SourceArchive::open(&files.0).await?, Device::Cpu, &profile, None)?;
    let variables = placement.builder(DType::F32)?;
    for name in names {
        let _ = linear(2, 2, variables.pp(name)).await?;
    }
    for spec in [
        "model.layers.1=cpu",
        "model.layers.[11..]=cpu",
        "model.layers=cpu;model.layers.[..3]=cpu",
    ] {
        assert!(
            placement.resolve(Some(&PlacementProfile::from_spec(spec)?)).is_err(),
            "{spec}"
        );
        assert_eq!(placement.stats()?.source.payload_bytes, 0);
    }
    profile.rules[0].residency = Residency::Deferred;
    let report = placement.resolve(Some(&profile))?;
    assert_eq!(report.weight_budgets.len(), 1);
    for group in &report.groups {
        assert_eq!(group.compute.as_ref(), "cpu");
        assert_eq!(
            group.residency,
            if group.id.ends_with(".0") || group.id.ends_with(".2") {
                Residency::Deferred
            } else {
                Residency::Resident
            }
        );
    }
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    Ok(())
}

struct Mlp {
    a: Linear,
    b: Linear,
    group: Option<ExecutionGroup>,
}
impl Mlp {
    async fn new(vb: VarBuilder) -> Result<Self> {
        vb.with_group("mlp", async |vb| {
            Ok(Self {
                a: linear(2, 2, vb.pp("a")).await?,
                b: linear(2, 2, vb.pp("b")).await?,
                group: vb.execution_group()?,
            })
        })
        .await
    }
}
impl ModuleImpl for Mlp {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    fn execution_group(&self) -> Option<&ExecutionGroup> {
        self.group.as_ref()
    }
    async fn forward_impl_t(&self, [x]: &Self::Parameters, train: bool) -> Result<Tensor> {
        self.b
            .forward_single_t(&self.a.forward_single_t(x, train).await?, train)
            .await
    }
}
impl SerializableModule for Mlp {
    type Config = ();
    const KEY: &'static str = "test.placed-mlp";
    fn config(&self) -> &Self::Config {
        &()
    }
    async fn load(_: (), _: &ModuleRegistry, vb: VarBuilder) -> Result<Self> {
        Self::new(vb).await
    }
}
#[clumsy_compute_macros::test]
async fn parent_preparation_is_shared_and_experts_stay_independent() -> Result<()> {
    let files = Files::new("experts", &["experts.0.a", "experts.0.b", "experts.1.a", "experts.1.b"])?;
    let placement = files.placement(96).await?;
    let vb = placement.builder(DType::F32)?;
    let first = Mlp::new(vb.pp("experts.0")).await?;
    let second = Mlp::new(vb.pp("experts.1")).await?;
    let report = placement.resolve(Some(&profile(Residency::Deferred)))?;
    assert_eq!(report.groups.len(), 2);
    assert_eq!(report.groups[0].members.len(), 4);
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    assert_eq!(first.forward_single(&input()?).await?.as_slice::<f32>()?, [292., 635.]);
    let stats = placement.stats()?;
    assert_eq!(stats.outer_acquisitions, 1);
    assert_eq!(stats.nested_acquisitions, 2);
    assert_eq!(stats.source.payload_bytes, 48);
    assert_eq!(stats.resident_weight_bytes["first"], 48);
    assert_eq!(stats.active_leases, 0);
    assert_eq!(
        DynModule::new(second).forward_single(&input()?).await?[0].as_slice::<f32>()?,
        [292., 635.]
    );
    assert_eq!(placement.stats()?.source.payload_bytes, 96);
    {
        let x = input()?.with_grad()?;
        let y = first.forward_single_t(&x, true).await?;
        assert_eq!(
            backward(&y, None, BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap()
                .as_slice::<f32>()?,
            [22., 32.]
        );
        assert_eq!(placement.stats()?.active_leases, 0);
        assert_eq!(placement.stats()?.source.payload_bytes, 96);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn canonical_ties_are_budgeted_and_loaded_once_per_owner() -> Result<()> {
    let files = Files::new("ties", &["shared"])?;
    let placement = files.placement(24).await?;
    let vb = placement.builder(DType::F32)?;
    let bindings = BTreeMap::from([
        ("weight".into(), "shared.weight".into()),
        ("bias".into(), "shared.bias".into()),
    ]);
    let first = linear(2, 2, vb.pp("first").with_bindings(&bindings)?).await?;
    let second = linear(2, 2, vb.pp("second").with_bindings(&bindings)?).await?;
    let report = placement.resolve(None)?;
    assert_eq!(report.groups.iter().map(|g| g.weight_bytes).sum::<u64>(), 48);
    assert_eq!(report.weight_bytes["first"], 24);
    assert_eq!(placement.resident_plan()?.additional_bytes()?, 24);
    placement.materialize_resident().await?;
    let a = first.weight().acquire().await?;
    let b = second.weight().acquire().await?;
    assert!(a.shares_storage(&b));
    a.finish().await?;
    b.finish().await?;
    assert_eq!(placement.stats()?.source.payload_bytes, 24);
    assert_eq!(placement.stats()?.resident_weight_bytes["first"], 24);
    drop(placement);
    assert_eq!(first.forward_single(&input()?).await?.as_slice::<f32>()?, [55., 116.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn unsupported_tensor_constructors_fail_without_placeholders() -> Result<()> {
    let files = Files::new("unsupported", &["proj"])?;
    let placement = files.placement(24).await?;
    let vb = placement.builder(DType::F32)?;
    let failed: Result<()> = vb
        .pp("proj")
        .with_group("payload-dependent", async |vb| {
            let _ignored = vb.get(&[2, 2], "weight", Default::default()).await;
            Ok(())
        })
        .await;
    assert!(failed.is_err());
    assert!(placement.resolve(None).is_err());
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    assert_eq!(placement.stats()?.resident_weight_bytes["first"], 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn failed_group_load_never_publishes_its_first_member() -> Result<()> {
    let files = Files::new("partial", &["proj"])?;
    let placement = files.placement(24).await?;
    let layer = linear(2, 2, placement.builder(DType::F32)?.pp("proj")).await?;
    placement.resolve(Some(&profile(Residency::Deferred)))?;
    // bias is read first, then the other already-open source has been truncated.
    fs::OpenOptions::new()
        .write(true)
        .open(files.0.join("weights.safetensors"))?
        .set_len(8)?;
    assert!(layer.forward_single(&input()?).await.is_err());
    let stats = placement.stats()?;
    assert_eq!(stats.source.payload_bytes, 8);
    assert_eq!(stats.resident_weight_bytes["first"], 0);
    assert_eq!(stats.active_leases, 0);
    assert!(stats.failure.is_some());
    assert!(layer.weight().acquire().await.is_err());
    Ok(())
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires actual CPU/CUDA/HIP owners and current NN images"]
async fn mixed_owner_registered_model_matches_cpu_and_first_owner_defaults() -> Result<()> {
    let files = Files::new("mixed", &["a", "b", "c"])?;
    let cuda = Device::cuda(0)?;
    let hip = Device::hip(0)?;
    let owners = vec![
        PlacementOwner::new("nvidia", cuda.clone(), 24),
        PlacementOwner::new("host", Device::Cpu, 24),
        PlacementOwner::new("amd", hip.clone(), 24),
    ];
    let placement = Placement::new(SourceArchive::open(&files.0).await?, owners)?;
    let registry = ModuleRegistry::with_builtins()?;
    let node = |name: &str, edge| -> Result<GraphNode> {
        Ok(GraphNode {
            name: name.into(),
            module: ModuleSpec::typed::<Linear>(LinearConfig {
                in_features: 2,
                out_features: 2,
                bias: true,
                activation: Default::default(),
            })?
            .scoped(name),
            inputs: vec![edge],
        })
    };
    let spec = ModuleSpec::typed::<Graph>(GraphConfig {
        inputs: vec![InputSpec::new("x")],
        nodes: vec![
            node("a", ValueRef::input(0))?,
            node("b", ValueRef::node("a"))?,
            node("c", ValueRef::node("b"))?,
        ],
        outputs: vec![ValueRef::node("c")],
        ..Default::default()
    })?;
    let model = registry.load(&spec, placement.builder(DType::F32)?).await?;
    let map = PlacementProfile {
        rules: vec![
            PlacementRule {
                select: PlacementSelector::Group("b".into()),
                compute: "amd".into(),
                residency: Residency::Resident,
            },
            PlacementRule {
                select: PlacementSelector::Group("c".into()),
                compute: "host".into(),
                residency: Residency::Resident,
            },
        ],
        ..Default::default()
    };
    let report = placement.resolve(Some(&map))?;
    assert_eq!(
        report.groups.iter().map(|g| g.compute.as_ref()).collect::<Vec<_>>(),
        ["nvidia", "amd", "host"]
    );
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    placement.materialize_resident().await?;
    let x = input()?;
    let output = model.forward_single(&x).await?;
    assert!(output[0].device().same_device(&Device::Cpu.as_ref()));
    assert_eq!(output[0].as_slice::<f32>()?, [1567., 3422.]);
    let reference = Model::from_weights(
        ModelSpec::new(spec, DType::F32),
        SourceArchive::open(&files.0).await?,
        Device::Cpu,
        &registry,
    )
    .await?;
    assert_eq!(
        to_le_bytes(&output[0]).await?,
        to_le_bytes(&reference.forward_single(&input()?).await?[0]).await?
    );
    let stats = placement.stats()?;
    assert_eq!(stats.source.payload_bytes, 72);
    assert_eq!(
        stats.resident_weight_bytes.values().copied().collect::<Vec<_>>(),
        [24, 24, 24]
    );
    assert_eq!(stats.input_transfer_bytes, 24);
    assert_eq!(stats.active_leases, 0);
    assert_eq!(x.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [10., 20.]);
    // Standalone Tensor mixed-owner operations are still strict (Stage 3 is separate).
    assert!(x.add(&x.to_device(&cuda).await?).await.is_err());
    let first = Placement::new(
        SourceArchive::open(&files.0).await?,
        vec![
            PlacementOwner::new("amd-first", hip.clone(), 24),
            PlacementOwner::new("nvidia-second", cuda, 0),
        ],
    )?;
    let layer = linear(2, 2, first.builder(DType::F32)?.pp("a")).await?;
    first.resolve(None)?;
    first.materialize_resident().await?;
    assert!(
        layer
            .forward_single(&input()?)
            .await?
            .device()
            .same_device(&hip.as_ref())
    );
    println!(
        "PLACEMENT_NATIVE_PASS CPU/CUDA/HIP: exact three-owner graph, caller-order defaults, 72 source bytes, 24 bytes/owner, strict standalone Tensor path"
    );
    Ok(())
}

async fn encoded_schema(device: Device, label: &str) -> Result<()> {
    let files = Files::new(label, &["unused"])?;
    let store = VarStore::new();
    store.insert_quantized_parameter("base", rounded_weight::rounded_weight().await?)?;
    store.alias("tied", "base")?;
    let bytes = store.to_safetensors().await?;
    let path = files.0.join("fp8.safetensors");
    fs::write(&path, &bytes)?;
    let profile = PlacementProfile {
        default_residency: Residency::Deferred,
        ..Default::default()
    };
    let placement = Placement::from_profile(SourceArchive::open(&path).await?, device.clone(), &profile, Some(104))?;
    let vb = placement
        .builder(DType::BF16)?
        .pp("projection")
        .with_bindings(&BTreeMap::from([("weight".into(), "tied".into())]))?;
    placement.require_dense_weights(DType::BF16)?; // The encoded base isn't declared yet.
    let layer = linear_b(32, 2, false, vb).await?;
    assert!(placement.require_dense_weights(DType::BF16).is_err());
    let report = placement.resolve(Some(&profile))?;
    assert_eq!(&*report.groups[0].members, &["base".into()]);
    let owner = device.to_string();
    assert_eq!(report.weight_bytes[owner.as_str()], 104);
    assert_eq!(layer.weight().dtype(), DType::BF16);
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    // F32 input, BF16 reconstruction, F32 accumulation/output. No policy cast.
    let output = layer
        .forward_single(&Tensor::from_slice(&[1f32; 32], &[1, 32])?)
        .await?;
    assert_eq!(output.dtype(), DType::F32);
    assert!(output.device().same_device(&device.as_ref()));
    assert_eq!(output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [4576., 4576.]);
    let weight = layer.weight().acquire().await?;
    assert!(weight.quantization().is_some());
    assert_eq!(weight.dtype(), DType::BF16);
    assert_eq!(weight.storage().num_bytes(), 104);
    assert_eq!(placement.stats()?.resident_weight_bytes[owner.as_str()], 104);
    weight.finish().await?;
    assert_eq!(placement.stats()?.source.payload_bytes, 104);
    assert_eq!(fs::read(path)?, bytes);
    println!(
        "PLACED_FP8_PASS {device:?}: canonical alias, 104 encoded bytes, BF16 reconstruction produces exact [4576.,4576.]"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn fp8_uses_explicit_numerical_schema_not_placement_policy() -> Result<()> {
    encoded_schema(Device::Cpu, "fp8-cpu").await
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA/HIP FP8 kernels"]
async fn native_fp8_retains_encoding_and_decode_policy() -> Result<()> {
    encoded_schema(Device::cuda(0)?, "fp8-cuda").await?;
    encoded_schema(Device::hip(0)?, "fp8-hip").await
}
#[clumsy_compute_macros::test]
async fn streamed_guards_and_nested_leases_preserve_group_lifetime() -> Result<()> {
    let files = Files::new("leases", &["proj"])?;
    let placement = files.placement(24).await?;
    let layer = linear(2, 2, placement.builder(DType::F32)?.pp("proj")).await?;
    placement.resolve(Some(&profile(Residency::Streamed)))?;
    assert!(layer.forward_single_t(&input()?, true).await.is_err());
    assert!(layer.forward_single(&input()?.with_grad()?).await.is_err());
    assert!(layer.capture(&[input()?]).await.is_err());
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    let first = layer.weight().acquire().await?;
    let second = layer.bias().unwrap().acquire().await?;
    assert_eq!(placement.stats()?.active_leases, 2);
    first.finish().await?;
    assert_eq!(placement.stats()?.active_leases, 1);
    drop(second);
    assert_eq!(placement.stats()?.active_leases, 0);
    // Safe forgetting leaks the lease/owner; it cannot free active physical data.
    let forgotten = layer.weight().acquire().await?;
    std::mem::forget(forgotten);
    assert_eq!(placement.stats()?.active_leases, 1);
    assert_eq!(layer.forward_single(&input()?).await?.as_slice::<f32>()?, [55., 116.]);
    assert_eq!(placement.stats()?.active_leases, 1);
    assert_eq!(placement.stats()?.resident_weight_bytes["first"], 24);
    Ok(())
}
