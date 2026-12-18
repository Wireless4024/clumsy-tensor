use super::*;
use clumsy_tensor::bytes::to_le_bytes;
use std::{
    cell::RefCell,
    future::Future,
    rc::Rc,
    task::{
        Context,
        Waker,
    },
    time::Duration,
};

async fn loader(p: &Placement, slot_bytes: usize) -> Result<WeightLoader> {
    WeightLoader::new(
        p.clone(),
        LoadOptions {
            slot_bytes,
            slots_per_owner: 4,
        },
    )
    .await
}
async fn exercise_async(device: Device, label: &str) -> Result<()> {
    let fixture = Fixture::new(label)?;
    let p = fixture.placement(device.clone()).await?;
    let modules = experts(p.builder(DType::F32)?).await?;
    let loader = loader(&p, 16).await?;
    p.resolve(Some(&PlacementProfile {
        default_residency: Residency::Streamed,
        staging_bytes: Some(64),
        ..Default::default()
    }))?;
    let x = [0.25f32, 0.5, 1., 0.75, 2., 1., 0.5, 0.25, 3., 2.];
    let input = Tensor::from_slice_on(&x, &[5, 2], &device).await?;
    let routes = routing()?;
    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut pending = Box::pin(routes.execute(&input, 2, 16, async |id, rows| {
        calls.borrow_mut().push((id, rows.layout().dim(0)));
        loader.forward_single(&modules[id], rows).await
    }));
    assert!(
        pending
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending()
    );
    assert_eq!(&*calls.borrow(), &[(0, 3)]);
    assert_eq!(loader.stats()?.pending_replicas, 4);
    assert!((1..=4).contains(&loader.stats()?.staging_in_use[0]));
    assert_eq!(p.stats()?.source.payload_bytes, 0);
    assert_eq!(p.stats()?.cache.reserved_bytes, [48]);
    assert_eq!(p.stats()?.resident_weight_bytes["compute"], 0);
    assert_eq!(
        clumsy_runtime::spawn(async { 23 }).await?,
        23,
        "independent executor work progresses while actual reads are queued"
    );
    let run = (pending).await?;
    assert_eq!(&*calls.borrow(), &[(0, 3), (2, 3), (3, 2)]);
    assert_eq!(
        run.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        oracle(&x, &routes)?
    );
    assert_eq!(
        run.stats,
        MoeStats {
            token_batches: 1,
            expert_calls: 3,
            routed_rows: 9,
            evaluated_rows: 8,
            peak_buffered_rows: 8
        }
    );
    assert_eq!(input.to_device(&Device::Cpu).await?.as_slice::<f32>()?, x);
    assert_eq!(p.stats()?.source.payload_bytes, 144);
    assert_eq!(p.stats()?.active_leases, 0);
    assert_eq!(loader.stats()?.pending_replicas, 0);
    assert_eq!(loader.stats()?.staging_in_use, [0]);
    assert!(p.stats()?.cache.peak_allocated_bytes[0] <= 48);
    assert!(
        p.cache_entries()?
            .iter()
            .filter(|e| e.name.starts_with("experts.1.") || e.name.starts_with("experts.4."))
            .all(|e| e.state == ResidencyState::Absent)
    );
    let erased = modules.into_iter().map(DynModule::new).collect::<Vec<_>>();
    let small = (routes.execute(&input, 2, 3, async |id, rows| {
        Ok(loader.forward_single(&erased[id], rows).await?.remove(0))
    }))
    .await?;
    assert_eq!(to_le_bytes(&small.output).await?, to_le_bytes(&run.output).await?);
    assert!(small.stats.peak_buffered_rows <= 3);
    assert!(
        (routes.execute(&input, 2, 16, async |id, rows| {
            if id == 2 {
                anyhow::bail!("deliberate routed callback error");
            }
            Ok(loader.forward_single(&erased[id], rows).await?.remove(0))
        }))
        .await
        .is_err()
    );
    assert_eq!(p.stats()?.active_leases, 0);
    assert!(p.stats()?.failure.is_none());
    p.trim_evictable().await?;
    assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    println!(
        "ASYNC_ROUTING_PASS {label}: exact nine-choice combination, three selected experts, 144 source bytes, one-expert cache, real pending read progress"
    );
    Ok(())
}
#[test]
#[ignore = "requires io_uring host"]
fn cpu_routing_awaits_loader_with_a_one_expert_cache() -> Result<()> {
    run_native(async { exercise_async(Device::Cpu, "async-cpu").await })
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires io_uring host and rebuilt CUDA/HIP arity, NN and data images"]
fn native_routing_awaits_loader_with_a_one_expert_cache() -> Result<()> {
    run_native(async {
        exercise_async(Device::cuda(0)?, "async-cuda").await?;
        exercise_async(Device::hip(0)?, "async-hip").await
    })
}

#[test]
fn suspending_experts_preserve_order_validation_and_empty_routes() -> Result<()> {
    run(async {
        let input = Tensor::from_slice(&[0f32], &[1, 1])?;
        let routes = ExpertRouting::new(3, vec![0, 3], vec![choice(0, 1.), choice(2, 1.), choice(1, 1.)])?;
        let mut calls = 0;
        assert!(
            (routes.execute(&input, 1, 2, async |_, _| {
                calls += 1;
                unreachable!()
            }))
            .await
            .is_err()
        );
        assert_eq!(calls, 0);
        let out = (routes.execute(&input, 1, 3, async |id, rows| {
            clumsy_runtime::yield_now().await;
            Tensor::from_slice(
                &vec![[16_777_216f32, 1., -16_777_216.][id]; rows.layout().dim(0)],
                &[rows.layout().dim(0), 1],
            )
        }))
        .await?;
        assert_eq!(out.output.as_slice::<f32>()?, [1.]);
        assert!(
            (routes.execute(&input, 1, 3, async |_, _| Tensor::from_slice(&[1f64], &[1, 1])))
                .await
                .is_err()
        );
        let empty = ExpertRouting::new(3, vec![0, 0, 0], vec![])?;
        let out = (empty.execute(
            &Tensor::from_slice(&[1f32, 2.], &[2, 1])?,
            2,
            1,
            async |_, _| unreachable!(),
        ))
        .await?;
        assert_eq!(out.output.as_slice::<f32>()?, [0.; 4]);
        assert_eq!(out.stats.expert_calls, 0);
        assert!(
            (routes.execute(&input.clone().with_grad()?, 1, 3, async |_, _| unreachable!()))
                .await
                .is_err()
        );
        assert!(
            clumsy_tensor::capture::with_capture(async {
                routes
                    .execute(&input, 1, 3, async |_, _| unreachable!())
                    .await
                    .map(|v| v.output)
            })
            .await
            .is_err()
        );
        Ok(())
    })
}

#[test]
#[ignore = "requires io_uring host"]
fn cancelling_routing_releases_only_completed_ownership() -> Result<()> {
    run_native(async {
        let fixture = Fixture::new("async-cancel")?;
        let p = fixture.placement(Device::Cpu).await?;
        let modules = experts(p.builder(DType::F32)?).await?;
        let loader = loader(&p, 16).await?;
        p.resolve(Some(&PlacementProfile {
            default_residency: Residency::Streamed,
            ..Default::default()
        }))?;
        let routes = ExpertRouting::new(5, vec![0, 1], vec![choice(2, 1.)])?;
        let input = Tensor::from_slice(&[1f32, 2.], &[1, 2])?;
        let mut pending = Box::pin(routes.execute(&input, 2, 1, async |id, rows| {
            loader.forward_single(&modules[id], rows).await
        }));
        assert!(
            pending
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        drop(pending);
        assert_eq!(p.stats()?.cache.reserved_bytes, [0]);
        assert_eq!(p.stats()?.active_leases, 0);
        assert!(p.stats()?.failure.is_none());
        (async {
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while loader.stats().unwrap().staging_in_use[0] != 0 {
                assert!(std::time::Instant::now() < deadline);
                clumsy_runtime::yield_now().await;
            }
        })
        .await;
        let output = (routes.execute(&input, 2, 1, async |id, rows| {
            loader.forward_single(&modules[id], rows).await
        }))
        .await?;
        assert_eq!(output.output.as_slice::<f32>()?, oracle(&[1., 2.], &routes)?);
        assert_eq!(p.stats()?.active_leases, 0);
        Ok(())
    })
}

async fn quantized_async(device: Device, label: &str) -> Result<()> {
    let fixture = Fixture::new(label)?;
    let (p, modules, input) = encoded_experts(&fixture, &device, 1).await?;
    let loader = loader(&p, EXPERT_BYTES as usize / 2).await?;
    p.resolve(Some(&PlacementProfile {
        default_residency: Residency::Streamed,
        ..Default::default()
    }))?;
    let routes = routing()?;
    let out = (routes.execute(&input, 2, 16, async |id, rows| {
        loader.forward_single(&modules[id], rows).await
    }))
    .await?;
    let mut expected = Vec::new();
    for token in 0..routes.tokens() {
        let mut sum = 0f32;
        for c in routes.choices(token)? {
            sum += 4. * (c.expert + 1) as f32 * c.weight;
        }
        expected.extend_from_slice(&[sum, sum]);
    }
    assert_eq!(out.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, expected);
    assert_eq!(p.stats()?.source.payload_bytes, 3 * EXPERT_BYTES);
    assert!(p.stats()?.cache.peak_allocated_bytes[0] <= EXPERT_BYTES);
    assert!(
        modules
            .iter()
            .all(|m| m.weight().dtype() == DType::BF16 && m.weight().quantization().is_some())
    );
    assert!(
        p.cache_entries()?
            .iter()
            .filter(|e| e.name.starts_with("experts.1.") || e.name.starts_with("experts.4."))
            .all(|e| e.state == ResidencyState::Absent)
    );
    println!("ASYNC_ENCODED_ROUTING_PASS {label}: three selected {EXPERT_BYTES}-byte experts, exact weighted output");
    Ok(())
}
#[test]
fn cpu_async_quantized_routing() -> Result<()> {
    run(async { quantized_async(Device::Cpu, "async-encoded-cpu").await })
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires CUDA/HIP quantized and data images"]
fn native_async_quantized_routing() -> Result<()> {
    run(async {
        quantized_async(Device::cuda(0)?, "async-encoded-cuda").await?;
        quantized_async(Device::hip(0)?, "async-encoded-hip").await
    })
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires native CUDA/HIP owners; empty case needs no images"]
fn async_empty_router_needs_no_kernel_images() -> Result<()> {
    run(async {
        let routes = ExpertRouting::new(1, vec![0], vec![])?;
        for device in [
            Device::cuda_with_images(0, Vec::new())?,
            Device::hip_with_images(0, Vec::new())?,
        ] {
            let input = Tensor::from_slice_on::<f32>(&[], &[0, 2], &device).await?;
            let out = (routes.execute(&input, 3, 1, async |_, _| unreachable!())).await?;
            assert_eq!(out.output.layout().dims().collect::<Vec<_>>(), [0, 3]);
            assert_eq!(out.stats, MoeStats::default());
        }
        Ok(())
    })
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires rebuilt CUDA/HIP data and NN images"]
fn async_mixed_owners_and_weight_views_remain_bounded() -> Result<()> {
    run(async {
        let fixture = Fixture::new("async-mixed")?;
        let cuda = Device::cuda(0)?;
        let hip = Device::hip(0)?;
        let p = Placement::new(
            SourceArchive::open(&fixture.0).await?,
            vec![
                PlacementOwner::new("host", Device::Cpu, 48),
                PlacementOwner::new("nvidia", cuda.clone(), 48),
                PlacementOwner::new("amd", hip, 48),
            ],
        )?;
        let modules = experts(p.builder(DType::F32)?).await?;
        let loader = loader(&p, 16).await?;
        let mut profile = PlacementProfile {
            default_residency: Residency::Streamed,
            ..Default::default()
        };
        for (id, owner) in [(2, "amd"), (3, "nvidia")] {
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
        let out = (routes.execute(&input, 2, 16, async |id, rows| {
            loader.forward_single(&modules[id], rows).await
        }))
        .await?;
        assert!(out.output.device().same_device(&cuda.as_ref()));
        assert_eq!(
            out.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            oracle(&x, &routes)?
        );
        assert_eq!(p.stats()?.active_leases, 0);
        assert!(p.stats()?.cache.peak_allocated_bytes.iter().all(|&n| n <= 48));
        // Two experts on the same owner returning weight aliases must not pin their
        // previous replica when the scheduler retains the results for combination.
        let q = fixture.placement(cuda.clone()).await?;
        let modules = experts(q.builder(DType::F32)?).await?;
        let loader = super::async_routing::loader(&q, 16).await?;
        q.resolve(Some(&PlacementProfile {
            default_residency: Residency::Streamed,
            ..Default::default()
        }))?;
        let routes = ExpertRouting::new(5, vec![0, 2], vec![choice(0, 1.), choice(2, 1.)])?;
        let input = Tensor::from_slice_on(&[0f32; 2], &[1, 2], &cuda).await?;
        let out = (routes.execute(&input, 2, 2, async |id, _| {
            let lease = loader.acquire(modules[id].a.bias().unwrap()).await?;
            let view = lease.reshape(&[1, 2])?;
            lease.finish().await?;
            Ok(view)
        }))
        .await?;
        assert_eq!(out.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [2., 4.]);
        assert!(q.stats()?.cache.peak_allocated_bytes[0] <= 48);
        Ok(())
    })
}
