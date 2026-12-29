//! Read-ahead uses the same router order, source bytes and exact cache limits.
use super::*;
use clumsy_tensor::bytes::to_le_bytes;
use std::{
    collections::BTreeMap,
    future::Future,
    task::{
        Context,
        Waker,
    },
    time::Duration,
};
#[cfg(all(feature = "cuda", feature = "hip"))]
#[path = "pipeline_native.rs"]
mod native;

async fn load(p: &Placement, slot: usize) -> Result<WeightLoader> {
    WeightLoader::new(
        p.clone(),
        LoadOptions {
            slot_bytes: slot,
            slots_per_owner: 4,
        },
    )
    .await
}
fn streamed() -> PlacementProfile {
    PlacementProfile {
        default_residency: Residency::Streamed,
        ..Default::default()
    }
}

async fn parity(device: Device, label: &str) -> Result<()> {
    let f = Fixture::new(label)?;
    let routes = routing()?;
    let x = [0.25f32, 0.5, 1., 0.75, 2., 1., 0.5, 0.25, 3., 2.];
    let input = Tensor::from_slice_on(&x, &[5, 2], &device).await?;
    for budget in [48, 95, 96] {
        let p = Placement::new(
            SourceArchive::open(&f.0).await?,
            vec![PlacementOwner::new("compute", device.clone(), budget)],
        )?;
        let modules = experts(p.builder(DType::F32)?).await?;
        let loader = load(&p, 16).await?;
        p.resolve(Some(&streamed()))?;
        let (out, stats) = (routes.execute_pipelined(&input, 2, 16, &loader, &modules)).await?;
        assert_eq!(
            out.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            oracle(&x, &routes)?
        );
        assert_eq!(
            out.stats,
            MoeStats {
                token_batches: 1,
                expert_calls: 3,
                routed_rows: 9,
                evaluated_rows: 8,
                peak_buffered_rows: 8
            }
        );
        assert_eq!(
            stats,
            if budget == 96 {
                PipelineStats {
                    ahead_admissions: 2,
                    capacity_fallbacks: 0,
                }
            } else {
                PipelineStats {
                    ahead_admissions: 0,
                    capacity_fallbacks: 2,
                }
            }
        );
        assert_eq!(p.stats()?.source.payload_bytes, 144);
        assert!(p.stats()?.cache.peak_allocated_bytes[0] <= budget);
        assert_eq!(p.stats()?.cache.reserved_bytes, [0]);
        assert_eq!(p.stats()?.active_leases, 0);
        assert!(p.stats()?.failure.is_none());
        assert_eq!(loader.stats()?.pending_replicas, 0);
        assert_eq!(loader.stats()?.staging_in_use, [0]);
        assert!(
            p.cache_entries()?
                .iter()
                .filter(|e| e.name.starts_with("experts.1.") || e.name.starts_with("experts.4."))
                .all(|e| e.state == ResidencyState::Absent)
        );
        let erased = modules.into_iter().map(DynModule::new).collect::<Vec<_>>();
        let (small, _) = (routes.execute_pipelined(&input, 2, 3, &loader, &erased)).await?;
        assert_eq!(to_le_bytes(&small.output).await?, to_le_bytes(&out.output).await?);
        assert!(small.stats.peak_buffered_rows <= 3);
        assert!(p.stats()?.cache.peak_allocated_bytes[0] <= budget);
        p.trim_evictable().await?;
        assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    }
    assert_eq!(input.to_device(&Device::Cpu).await?.as_slice::<f32>()?, x);
    println!(
        "PIPELINE_PARITY_PASS {label}: exact results, 48/95-byte serial fallback, 96-byte two-group admission, no unselected reads"
    );
    Ok(())
}
#[test]
fn cpu_pipeline_and_one_expert_fallback() -> Result<()> {
    run(async { parity(Device::Cpu, "pipeline-cpu").await })
}
#[cfg(any(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA/HIP arity, NN and data images"]
fn native_pipeline_and_one_expert_fallback() -> Result<()> {
    run(async {
        #[cfg(feature = "cuda")]
        parity(
            clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?,
            "pipeline-cuda",
        )
        .await?;
        #[cfg(feature = "hip")]
        parity(
            clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?,
            "pipeline-hip",
        )
        .await?;
        Ok(())
    })
}

#[test]
fn shared_weights_use_union_bytes_and_protected_state_is_not_headroom() -> Result<()> {
    run(async {
        let f = Fixture::new("pipeline-shared")?;
        for (budget, protected, expected_ahead) in [(32, false, 1), (56, true, 1), (55, true, 0)] {
            let p = Placement::new(
                SourceArchive::open(&f.0).await?,
                vec![PlacementOwner::new("compute", Device::Cpu, budget)],
            )?;
            let vb = p.builder(DType::F32)?;
            let a = linear(2, 2, vb.pp("experts.0.a")).await?;
            let b = linear(
                2,
                2,
                vb.pp("experts.1.a")
                    .with_bindings(&BTreeMap::from([("weight".into(), "experts.0.a.weight".into())]))?,
            )
            .await?;
            let _protected = if protected {
                Some(linear(2, 2, vb.pp("experts.4.a")).await?)
            } else {
                None
            };
            let loader = load(&p, 16).await?;
            let mut profile = streamed();
            if protected {
                profile.rules.push(PlacementRule {
                    select: PlacementSelector::Group("experts.4.a".into()),
                    compute: "compute".into(),
                    residency: Residency::Resident,
                });
            }
            p.resolve(Some(&profile))?;
            p.materialize_resident().await?;
            let routes = ExpertRouting::new(2, vec![0, 2], vec![choice(0, 1.), choice(1, 1.)])?;
            let (out, stats) =
                (routes.execute_pipelined(&Tensor::from_slice(&[1f32, 2.], &[1, 2])?, 2, 2, &loader, &[a, b])).await?;
            assert_eq!(out.output.as_slice::<f32>()?, [11., 25.]);
            assert_eq!(stats.ahead_admissions, expected_ahead);
            assert_eq!(stats.capacity_fallbacks, 1 - expected_ahead);
            assert_eq!(p.stats()?.source.payload_bytes, if protected { 56 } else { 32 });
            assert!(p.stats()?.cache.peak_allocated_bytes[0] <= budget);
            assert_eq!(p.stats()?.active_leases, 0);
        }
        Ok(())
    })
}

struct Bias {
    weight: Weight,
    group: Option<ExecutionGroup>,
}
impl Bias {
    async fn new(vb: VarBuilder) -> Result<Self> {
        vb.with_group("expert", async |vb| {
            Ok(Self {
                weight: vb.get_weight(&[1], "weight", Default::default()).await?,
                group: vb.execution_group()?,
            })
        })
        .await
    }
}
impl ModuleImpl for Bias {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    fn execution_group(&self) -> Option<&ExecutionGroup> {
        self.group.as_ref()
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _: bool) -> Result<Tensor> {
        let weight = self.weight.acquire().await?;
        let out = weight.broadcast_as(&[input.layout().dim(0), 1])?;
        weight.finish().await?;
        Ok(out)
    }
}
#[test]
fn combine_order_returned_weight_views_empty_and_invalid_inputs() -> Result<()> {
    run(async {
        let f = Fixture::new("pipeline-order")?;
        let store = VarStore::new();
        for (i, value) in [16_777_216f32, 1., -16_777_216.].into_iter().enumerate() {
            store.insert_parameter(&format!("b{i}.weight"), TensorMut::from_slice(&[value], &[1])?)?;
        }
        let path = f.0.join("bias.safetensors");
        store.save(&path).await?;
        let p = Placement::new(
            SourceArchive::open(path).await?,
            vec![PlacementOwner::new("compute", Device::Cpu, 8)],
        )?;
        let mut modules = Vec::new();
        for i in 0..3 {
            modules.push(Bias::new(p.builder(DType::F32)?.pp(format!("b{i}"))).await?);
        }
        let loader = load(&p, 4).await?;
        p.resolve(Some(&streamed()))?;
        let input = Tensor::from_slice(&[0f32], &[1, 1])?;
        let routes = ExpertRouting::new(3, vec![0, 3], vec![choice(0, 1.), choice(2, 1.), choice(1, 1.)])?;
        assert!(
            (routes.execute_pipelined(&input, 1, 2, &loader, &modules))
                .await
                .is_err()
        );
        assert!(
            (routes.execute_pipelined(&input, 1, 3, &loader, &modules[..2]))
                .await
                .is_err()
        );
        assert_eq!(p.stats()?.source.payload_bytes, 0);
        let (out, stats) = (routes.execute_pipelined(&input, 1, 3, &loader, &modules)).await?;
        assert_eq!(out.output.as_slice::<f32>()?, [1.]);
        assert_eq!(stats.ahead_admissions, 2);
        assert!(p.stats()?.cache.peak_allocated_bytes[0] <= 8);
        let empty = ExpertRouting::new(3, vec![0], vec![])?;
        assert_eq!(
            (empty.execute_pipelined(&Tensor::from_slice::<f32>(&[], &[0, 1])?, 1, 1, &loader, &modules))
                .await?
                .0
                .stats,
            MoeStats::default()
        );
        let empty = ExpertRouting::new(3, vec![0, 0, 0], vec![])?;
        assert_eq!(
            (empty.execute_pipelined(&Tensor::from_slice(&[0f32; 2], &[2, 1])?, 1, 1, &loader, &modules))
                .await?
                .0
                .output
                .as_slice::<f32>()?,
            [0.; 2]
        );
        assert!(
            (routes.execute_pipelined(&input.with_grad()?, 1, 3, &loader, &modules))
                .await
                .is_err()
        );
        assert!(
            clumsy_tensor::capture::with_capture(async {
                routes
                    .execute_pipelined(&input, 1, 3, &loader, &modules)
                    .await
                    .map(|v| v.0.output)
            })
            .await
            .is_err()
        );
        Ok(())
    })
}

#[test]
#[ignore = "requires io_uring host"]
fn cancel_or_forget_read_ahead_preserves_operation_ownership() -> Result<()> {
    run_native(async {
        for forgotten in [false, true] {
            let f = Fixture::new(if forgotten {
                "pipeline-forget"
            } else {
                "pipeline-cancel"
            })?;
            let p = Placement::new(
                SourceArchive::open(&f.0).await?,
                vec![PlacementOwner::new("compute", Device::Cpu, 96)],
            )?;
            let modules = experts(p.builder(DType::F32)?).await?;
            let loader = load(&p, 16).await?;
            p.resolve(Some(&streamed()))?;
            (async { loader.prepare(modules[0].group.as_ref().unwrap()).await?.finish().await }).await?;
            // The initial group is ready. Next-group reads wait for a driver turn.
            let routes = ExpertRouting::new(5, vec![0, 2], vec![choice(0, 1.), choice(2, 1.)])?;
            let input = Tensor::from_slice(&[1f32, 2.], &[1, 2])?;
            let mut request = Box::pin(routes.execute_pipelined(&input, 2, 2, &loader, &modules));
            assert!(
                request
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
            assert!((1..=4).contains(&loader.stats()?.staging_in_use[0]));
            assert_eq!(p.stats()?.cache.reserved_bytes, [48]);
            assert_eq!(clumsy_runtime::spawn(async { 23 }).await?, 23);
            if forgotten {
                std::mem::forget(request);
                assert_eq!(p.stats()?.cache.reserved_bytes, [48]);
            } else {
                drop(request);
                assert_eq!(p.stats()?.cache.reserved_bytes, [0]);
                assert_eq!(p.stats()?.active_leases, 0);
            }
            if forgotten {
                assert!((1..=4).contains(&loader.stats()?.staging_in_use[0]));
            }
            assert!(p.stats()?.cache.allocated_bytes[0] <= 96);
            assert!(p.stats()?.failure.is_none());
            if !forgotten {
                (async {
                    let until = std::time::Instant::now() + Duration::from_secs(5);
                    while loader.stats().unwrap().staging_in_use != [0] {
                        assert!(std::time::Instant::now() < until);
                        clumsy_runtime::yield_now().await;
                    }
                })
                .await;
                let (out, _) = (routes.execute_pipelined(&input, 2, 2, &loader, &modules)).await?;
                assert_eq!(out.output.as_slice::<f32>()?, oracle(&[1., 2.], &routes)?);
            }
        }
        Ok(())
    })
}

#[test]
fn read_ahead_source_failure_is_not_a_capacity_fallback() -> Result<()> {
    run(async {
        let f = Fixture::new("pipeline-short")?;
        let source = SourceArchive::open(&f.0).await?;
        let p = Placement::new(source, vec![PlacementOwner::new("compute", Device::Cpu, 96)])?;
        let modules = experts(p.builder(DType::F32)?).await?;
        let loader = load(&p, 16).await?;
        p.resolve(Some(&streamed()))?;
        let input = Tensor::from_slice(&[1f32, 2.], &[1, 2])?;
        loader
            .prepare(modules[0].group.as_ref().unwrap())
            .await?
            .finish()
            .await?;
        fs::OpenOptions::new()
            .write(true)
            .open(f.0.join("model.safetensors"))?
            .set_len(8)?;
        let routes = ExpertRouting::new(5, vec![0, 2], vec![choice(0, 1.), choice(2, 1.)])?;
        assert!(
            (routes.execute_pipelined(&input, 2, 2, &loader, &modules))
                .await
                .is_err()
        );
        assert!(p.stats()?.failure.is_some());
        assert_eq!(p.stats()?.resident_weight_bytes["compute"], 48);
        assert_eq!(p.stats()?.cache.reserved_bytes, [0]);
        assert_eq!(p.stats()?.active_leases, 0);
        Ok(())
    })
}

async fn encoded_pipeline(device: Device, label: &str) -> Result<()> {
    let f = Fixture::new(label)?;
    let (p, modules, input) = encoded_experts(&f, &device, 2).await?;
    let loader = load(&p, EXPERT_BYTES as usize / 2).await?;
    p.resolve(Some(&streamed()))?;
    let routes = routing()?;
    let (out, stats) = (routes.execute_pipelined(&input, 2, 16, &loader, &modules)).await?;
    let mut expected = Vec::new();
    for t in 0..routes.tokens() {
        let mut sum = 0f32;
        for c in routes.choices(t)? {
            sum += 4. * (c.expert + 1) as f32 * c.weight;
        }
        expected.extend_from_slice(&[sum, sum]);
    }
    assert_eq!(out.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, expected);
    assert_eq!(stats.ahead_admissions, 2);
    assert_eq!(p.stats()?.source.payload_bytes, 3 * EXPERT_BYTES);
    assert!(p.stats()?.cache.peak_allocated_bytes[0] <= 2 * EXPERT_BYTES);
    assert!(
        modules
            .iter()
            .all(|m| m.weight().dtype() == DType::BF16 && m.weight().quantization().is_some())
    );
    assert_eq!(p.stats()?.active_leases, 0);
    assert!(
        p.cache_entries()?
            .iter()
            .filter(|e| e.name.starts_with("experts.1.") || e.name.starts_with("experts.4."))
            .all(|e| e.state == ResidencyState::Absent)
    );
    Ok(())
}
#[test]
fn cpu_encoded_read_ahead_preserves_expert_bytes_and_decode_policy() -> Result<()> {
    run(async { encoded_pipeline(Device::Cpu, "pipeline-encoded-cpu").await })
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA/HIP quantized kernels"]
fn native_encoded_read_ahead_preserves_expert_bytes_and_decode_policy() -> Result<()> {
    run(async {
        encoded_pipeline(Device::cuda(0)?, "pipeline-encoded-cuda").await?;
        encoded_pipeline(Device::hip(0)?, "pipeline-encoded-hip").await
    })
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA/HIP and tests one-expert budgets per independent owner"]
fn read_ahead_across_independent_owners() -> Result<()> {
    run(async {
        let f = Fixture::new("pipeline-mixed")?;
        let cuda = Device::cuda(0)?;
        let hip = Device::hip(0)?;
        let p = Placement::new(
            SourceArchive::open(&f.0).await?,
            vec![
                PlacementOwner::new("cpu", Device::Cpu, 48),
                PlacementOwner::new("cuda", cuda.clone(), 48),
                PlacementOwner::new("hip", hip, 48),
            ],
        )?;
        let modules = experts(p.builder(DType::F32)?).await?;
        let loader = load(&p, 16).await?;
        let mut profile = streamed();
        for (id, owner) in [(2, "hip"), (3, "cuda")] {
            profile.rules.push(PlacementRule {
                select: PlacementSelector::Group(format!("experts.{id}")),
                compute: owner.into(),
                residency: Residency::Streamed,
            });
        }
        p.resolve(Some(&profile))?;
        let x = [0.25f32, 0.5, 1., 0.75, 2., 1., 0.5, 0.25, 3., 2.];
        let input = Tensor::from_slice_on(&x, &[5, 2], &cuda).await?;
        let routes = routing()?;
        let (out, stats) = (routes.execute_pipelined(&input, 2, 16, &loader, &modules)).await?;
        assert_eq!(
            out.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            oracle(&x, &routes)?
        );
        assert_eq!(stats.ahead_admissions, 2);
        assert!(out.output.device().same_device(&cuda.as_ref()));
        assert_eq!(p.stats()?.active_leases, 0);
        assert!(p.stats()?.cache.peak_allocated_bytes.iter().all(|&b| b <= 48));
        Ok(())
    })
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA/HIP owners but no kernel images"]
fn pipelined_empty_batch_needs_no_kernel_images() -> Result<()> {
    run(async {
        let f = Fixture::new("pipeline-empty")?;
        for device in [
            Device::cuda_with_images(0, Vec::new())?,
            Device::hip_with_images(0, Vec::new())?,
        ] {
            let p = Placement::new(
                SourceArchive::open(&f.0).await?,
                vec![PlacementOwner::new("compute", device.clone(), 48)],
            )?;
            let modules = experts(p.builder(DType::F32)?).await?;
            let loader = load(&p, 16).await?;
            p.resolve(Some(&streamed()))?;
            let routes = ExpertRouting::new(5, vec![0], vec![])?;
            let input = Tensor::from_slice_on::<f32>(&[], &[0, 2], &device).await?;
            let (out, stats) = (routes.execute_pipelined(&input, 3, 1, &loader, &modules)).await?;
            assert_eq!(out.output.layout().dims().collect::<Vec<_>>(), [0, 3]);
            assert_eq!(stats, PipelineStats::default());
            assert_eq!(p.stats()?.source.payload_bytes, 0);
        }
        Ok(())
    })
}

#[cfg(any(feature = "cuda", feature = "hip"))]
struct ManualModule {
    weight: Weight,
    group: ExecutionGroup,
}
#[cfg(any(feature = "cuda", feature = "hip"))]
impl ManualModule {
    async fn new(vb: VarBuilder) -> Result<Self> {
        vb.with_group("expert", async |vb| {
            Ok(Self {
                weight: vb.get_weight(&[2], "bias", Default::default()).await?,
                group: vb.execution_group()?.unwrap(),
            })
        })
        .await
    }
}
#[cfg(any(feature = "cuda", feature = "hip"))]
impl Module for ManualModule {
    type Output = Tensor;
    fn signature(&self) -> Signature {
        Signature::named(&["input"], &["output"])
    }
    fn placement_group(&self, inputs: &[Tensor]) -> Result<Option<ExecutionGroup>> {
        anyhow::ensure!(
            inputs.len() == 1 && inputs[0].layout().dims().eq([1, 2]),
            "manual module expects one row of width two"
        );
        Ok(Some(self.group.clone()))
    }
    async fn forward_into(&self, inputs: &[Tensor], outputs: &mut Vec<Tensor>, train: bool) -> Result<()> {
        anyhow::ensure!(!train, "manual inference only");
        let weight = self.weight.acquire().await?;
        // Deliberately use the normal strict Tensor operation. Module is allowed
        // to rely on its loader's group boundary for explicit input preparation.
        let value = inputs[0].add(&weight).await?;
        weight.finish().await?;
        outputs.push(value);
        Ok(())
    }
}
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn manual_boundary(device: Device, label: &str) -> Result<()> {
    let f = Fixture::new(label)?;
    let p = Placement::new(
        SourceArchive::open(&f.0).await?,
        vec![PlacementOwner::new("compute", device, 16)],
    )?;
    let vb = p.builder(DType::F32)?;
    let modules = [
        ManualModule::new(vb.pp("experts.0.a")).await?,
        ManualModule::new(vb.pp("experts.2.a")).await?,
    ];
    let loader = load(&p, 8).await?;
    p.resolve(Some(&streamed()))?;
    let input = Tensor::from_slice(&[1f32, 2.], &[1, 2])?;
    let routes = ExpertRouting::new(2, vec![0, 2], vec![choice(0, 1.), choice(1, 1.)])?;
    let serial = (routes.execute(&input, 2, 2, async |id, rows| {
        loader.forward_single(&modules[id], rows).await
    }))
    .await?;
    assert_eq!(serial.output.as_slice::<f32>()?, [4., 8.]);
    let direct = (routes.execute_pipelined(&input, 2, 2, &loader, &modules)).await;
    let modules = modules.into_iter().map(DynModule::new).collect::<Vec<_>>();
    let erased = (routes.execute_pipelined(&input, 2, 2, &loader, &modules)).await;
    assert!(
        direct.is_ok() && erased.is_ok(),
        "manual pipeline: {:?}; erased manual pipeline: {:?}",
        direct.as_ref().err(),
        erased.as_ref().err()
    );
    assert_eq!(direct?.0.output.as_slice::<f32>()?, [4., 8.]);
    assert_eq!(erased?.0.output.as_slice::<f32>()?, [4., 8.]);
    assert_eq!(p.stats()?.active_leases, 0);
    assert!(p.stats()?.failure.is_none());
    println!(
        "MANUAL_MODULE_PIPELINE_PASS {label}: explicit group input preparation matches serial for typed and erased manual modules"
    );
    Ok(())
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and arity/data images"]
fn manual_cuda_module_retains_group_input_boundary() -> Result<()> {
    run(async {
        manual_boundary(
            clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?,
            "manual-cuda",
        )
        .await
    })
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP and arity/data images"]
fn manual_hip_module_retains_group_input_boundary() -> Result<()> {
    run(async {
        manual_boundary(
            clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?,
            "manual-hip",
        )
        .await
    })
}
