use super::*;
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::decoder::{
    CacheMode,
    DiskCacheConfig,
};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        Self(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../target")
                .join(format!(
                    "fifo-disk-{}-{}",
                    std::process::id(),
                    time::OffsetDateTime::now_utc().unix_timestamp_nanos()
                )),
        )
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn disk_recipe(service: &Service, directory: &Directory) -> Result<Rc<residency::Recipe>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../clumsy-transformer/tests/fixtures/generated/smollm3");
    let mut recipe = cpu_recipe(service, &path, Some(service.progress.clone())).await?;
    let namespace = format!("{}:cpu", recipe.plan.disk_cache_identity().await?);
    Rc::get_mut(&mut recipe).unwrap().disk_cache = Some(DiskCacheConfig {
        directory: directory.0.clone(),
        capacity_bytes: 1024 * 1024,
        capacity_files: DiskCacheConfig::DEFAULT_CAPACITY_FILES,
        host_bytes: 0,
        namespace: namespace.into(),
    });
    Ok(recipe)
}

fn disk_bytes(service: &Service) -> u64 {
    service.disk_cache_status().unwrap()["usage"]["retained_bytes"]
        .as_u64()
        .unwrap()
}

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn fifo_disk_cancelled_and_failed_reload_preserves_checkpoint_for_retry() -> Result<()> {
    let directory = Directory::new();
    let (mut service, _old_queue) = service(64, 2, TEMPLATE)?;
    Rc::get_mut(&mut service).unwrap().cache_mode = CacheMode::Disk;
    let recipe = disk_recipe(&service, &directory).await?;
    let incompatible = disk_recipe(&service, &directory).await?;
    *service.reload.borrow_mut() = Some(recipe.clone());
    let (mut generator, receiver) = recipe.load(&service).await?;
    let prompt = vec![U24::new(1); 8];
    let (_, context) = generator.submit_retained(Submission::new(prompt.clone(), 1))?;
    while !generator.is_idle() {
        generator.step().await?;
    }
    service.text_context.set(Some(context));
    let owner = service.clone();
    let mut instance = OwnedInstance {
        service: service.clone(),
        worker: Some(clumsy_runtime::spawn(async move {
            engine::generate(generator, receiver, owner).await
        })),
    };
    let permit = service.admit()?;
    permit.wait_turn().await?;
    let released = instance.release(&permit, true).await?;
    assert!(released.cache_allocated_bytes > 0 && released.resident_weight_bytes > 0);
    assert_eq!(service.phase.get(), ModelState::Released);
    assert!(service.device.borrow().is_none());
    assert_eq!(service.host_cache_bytes(), 0);
    let bytes = disk_bytes(&service);
    assert!(bytes > 0);
    let source = service.suspended.borrow().as_ref().unwrap().clone();
    assert_eq!(source.host_bytes(), 0);
    drop(permit);

    for stage in ["cancelled", "incompatible", "partial_load"] {
        *service.reload.borrow_mut() = Some(if stage == "incompatible" {
            incompatible.clone()
        } else {
            recipe.clone()
        });
        let cancel = Rc::new(engine::Cancellation::default());
        if stage == "cancelled" {
            cancel.cancel(ApiError::cancelled());
        }
        let permit = service.admit()?;
        permit.wait_turn().await?;
        let (request, mut result) = service.transition(permit.clone(), cancel.clone(), None);
        instance.restore(request).await;
        if stage == "partial_load" {
            clumsy_runtime::time::timeout(Duration::from_secs(5), async {
                loop {
                    let progress = service.progress.snapshot();
                    if progress.completed_groups > 0 && progress.completed_groups < progress.total_groups {
                        assert!(progress.allocated_weight_bytes.values().sum::<u64>() > 0);
                        assert!(service.device.borrow().is_some());
                        assert!(service.ready.borrow().is_none());
                        cancel.cancel(ApiError::cancelled());
                        break;
                    }
                    assert!(matches!(result.try_recv(), Err(oneshot::error::TryRecvError::Empty)));
                    clumsy_runtime::yield_now().await;
                }
                Ok::<_, anyhow::Error>(())
            })
            .await??;
        }
        let error = clumsy_runtime::time::timeout(Duration::from_secs(5), result)
            .await??
            .unwrap_err();
        assert_eq!(
            error.code,
            if stage == "incompatible" {
                "model_restore_failed"
            } else {
                "request_cancelled"
            },
            "{stage}: {}",
            error.message
        );
        assert_eq!(service.phase.get(), ModelState::Released);
        assert!(service.ready.borrow().is_none());
        assert!(service.device.borrow().is_none());
        assert!(Rc::ptr_eq(service.suspended.borrow().as_ref().unwrap(), &source));
        assert_eq!(disk_bytes(&service), bytes);
        assert_eq!(service.host_cache_bytes(), 0);
        assert!(instance.worker.is_some(), "retry must also reap the previous worker");
        drop(permit);
    }

    *service.reload.borrow_mut() = Some(recipe);
    let permit = service.admit()?;
    permit.wait_turn().await?;
    let (request, result) = service.transition(permit.clone(), Rc::default(), None);
    instance.restore(request).await;
    clumsy_runtime::time::timeout(Duration::from_secs(5), result).await???;
    assert_eq!(service.phase.get(), ModelState::Ready);
    assert_eq!(service.worker_generation.get(), 1);
    assert!(service.suspended.borrow().is_none());
    assert_eq!(disk_bytes(&service), bytes);
    assert_eq!(service.host_cache_bytes(), 0);
    let (operation, _output, _) = service.operation(None, 16, Sampling::default(), None, permit);
    let mut continuation = prompt;
    continuation.push(U24::new(3));
    assert_eq!(
        service
            .generate_text(&operation, continuation, 1, false)
            .await?
            .generated
            .cached_tokens,
        8
    );
    instance.retire().await;
    drop(source);
    assert_eq!(service.host_cache_bytes(), 0);
    Ok(())
}
