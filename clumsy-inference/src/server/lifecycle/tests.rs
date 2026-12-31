use super::*;
use crate::server::tests::service;
use clumsy_transformer::decoder::Submission;

mod cache_modes;

const TEMPLATE: &str = "{% for message in messages %}{{ message.content }} {% endfor %}";

struct WorkloadHistory(PathBuf);
impl WorkloadHistory {
    fn attach(service: &mut Rc<Service>) -> Result<Self> {
        let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../target")
            .join(format!(
                "inference-workload-lifecycle-{}-{}",
                std::process::id(),
                time::OffsetDateTime::now_utc().unix_timestamp_nanos()
            ));
        std::fs::create_dir(&directory)?;
        Rc::get_mut(service).unwrap().tuning = tuning::State::new(tuning::Options {
            mode: tuning::Mode::Prepare,
            ..Default::default()
        });
        service
            .tuning
            .configure(&json!({"fixture": "immutable-smollm3"}), Some(&directory))?;
        Ok(Self(directory))
    }
    fn saved(&self) -> Result<Value> {
        Ok(serde_json::from_slice(&std::fs::read(self.0.join("workload.json"))?)?)
    }
}
impl Drop for WorkloadHistory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn selected_cache_stays_protected_through_residency_transitions() -> Result<()> {
    let (mut service, _queue) = service(64, 2, TEMPLATE)?;
    let cache = PathBuf::from("/owned-fixture/hub");
    Rc::get_mut(&mut service).unwrap().source_paths = Box::new([cache.clone()]);
    let (controller, _changes) = Controller::with_instance(service.clone());
    for phase in [
        ModelState::Loading,
        ModelState::Cancelling,
        ModelState::Ready,
        ModelState::Releasing,
        ModelState::Released,
        ModelState::Reloading,
        ModelState::Error,
    ] {
        service.set_phase(phase);
        assert!(controller.cache_in_use("another-alias", &cache)?, "{phase:?}");
        assert!(controller.cache_in_use("tiny", std::path::Path::new("/other-fixture/hub"))?);
        assert!(!controller.cache_in_use("another-alias", std::path::Path::new("/other-fixture/hub"))?);
    }
    service.set_phase(ModelState::Retired);
    assert!(!controller.cache_in_use("tiny", &cache)?);
    Ok(())
}

#[test]
fn aliased_local_sources_protect_managed_files_without_a_cache_override() -> Result<()> {
    let (mut service, _queue) = service(64, 2, TEMPLATE)?;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(format!(
            "library-live-source-{}-{}",
            std::process::id(),
            time::OffsetDateTime::now_utc().unix_timestamp_nanos()
        ));
    std::fs::create_dir_all(&root)?;
    let root = root.canonicalize()?;
    let result = (|| {
        let cache = root.join("allocation/hub");
        let file = cache.join("model.safetensors");
        let adapter = root.join("external-adapter");
        std::fs::create_dir(&adapter)?;
        #[cfg(unix)]
        {
            let factors = root.join("linked-factors");
            std::fs::write(&factors, b"factors")?;
            std::os::unix::fs::symlink(factors, adapter.join(clumsy_nn::peft::WEIGHTS))?;
        }
        let source: profiles::catalog::SourceRequest = serde_json::from_value(json!({"model":file,"adapter":adapter}))?;
        let options = configuration::LoadOptions {
            disk_cache_dir: Some("relative/cache".into()),
            ..Default::default()
        };
        Rc::get_mut(&mut service).unwrap().source_paths = source.storage_paths(Some(&options));
        assert!(source.cache_dir.is_none());
        let (controller, _changes) = Controller::with_instance(service.clone());
        for phase in [
            ModelState::Loading,
            ModelState::Ready,
            ModelState::Released,
            ModelState::Error,
        ] {
            service.set_phase(phase);
            assert!(controller.cache_in_use("library-alias", &cache)?);
            #[cfg(unix)]
            assert!(controller.storage_in_use(&root.join("linked-factors"))?);
            assert!(controller.storage_in_use(&std::path::absolute("relative")?)?);
            assert!(!controller.cache_in_use("another", &root.join("elsewhere/hub"))?);
        }
        service.set_phase(ModelState::Retired);
        assert!(!controller.cache_in_use("library-alias", &cache)?);
        let source: profiles::catalog::SourceRequest = serde_json::from_value(
            json!({"model":"org/repo", "adapter":cache.join("adapter.safetensors"), "chat_assets":cache.join("tokenizer")}),
        )?;
        let options = configuration::LoadOptions {
            spec_draft_model: Some(cache.join("drafter")),
            ..Default::default()
        };
        let paths = source.storage_paths(Some(&options));
        for member in ["adapter.safetensors", "tokenizer", "drafter"] {
            assert!(paths.contains(&cache.join(member)));
        }
        #[cfg(feature = "hf-hub")]
        assert!(paths.contains(&clumsy_transformer::pretrained::default_hub_cache_dir()));
        Ok::<_, anyhow::Error>(())
    })();
    std::fs::remove_dir_all(root)?;
    result
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn rejected_split_load_preserves_healthy_selection() -> Result<()> {
    let (service, _queue) = service(64, 2, TEMPLATE)?;
    let (controller, mut changes) = Controller::with_instance(service.clone());
    let tokenizer = service.ready()?.tokenizer;
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(format!(
            "split-admission-{}-{}",
            std::process::id(),
            time::OffsetDateTime::now_utc().unix_timestamp_nanos()
        ));
    std::fs::create_dir(&directory)?;
    let first = directory.join("model-00001-of-00002.gguf");
    let second = directory.join("model-00002-of-00002.gguf");
    // A valid metadata-only first member, followed by a missing or broken file.
    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend(0u64.to_le_bytes());
    header.extend(3u64.to_le_bytes());
    for (key, kind, value) in [
        ("split.no", 2u32, 0u16.to_le_bytes().to_vec()),
        ("split.count", 2, 2u16.to_le_bytes().to_vec()),
        ("split.tensors.count", 5, 0i32.to_le_bytes().to_vec()),
    ] {
        header.extend((key.len() as u64).to_le_bytes());
        header.extend(key.bytes());
        header.extend(kind.to_le_bytes());
        header.extend(value);
    }
    header.resize(header.len().next_multiple_of(32), 0);
    std::fs::write(&first, header)?;
    for malformed in [false, true] {
        if malformed {
            std::fs::write(&second, b"invalid GGUF companion")?;
        }
        for (model, subfolder) in [
            (first.to_str().unwrap(), ""),
            (directory.to_str().unwrap(), "model-00001-of-00002.gguf"),
        ] {
            let request = serde_json::from_value(json!({
                "model":model,"served_model_name":"split","overrides":{"subfolder":subfolder}
            }))?;
            let error = controller.load(&request, false).await.unwrap_err();
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            assert!(error.message.contains("model-00002-of-00002.gguf"), "{}", error.message);
            assert_eq!(controller.status()["instance_id"], service.instance_id);
            assert_eq!(service.phase.get(), ModelState::Ready);
            assert!(Rc::ptr_eq(&service.ready()?.tokenizer, &tokenizer));
            assert!(controller.can_change().is_ok(), "failed preflight releases admission");
            assert!(matches!(changes.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
            drop(service.admit()?);
        }
    }
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

async fn cpu_recipe(
    service: &Service,
    path: &std::path::Path,
    progress: Option<LoadProgress>,
) -> Result<Rc<residency::Recipe>> {
    let tokenizer = service.ready()?.tokenizer;
    let source = PretrainedSource::resolve(path.to_str().unwrap(), PretrainedOptions::default()).await?;
    Ok(Rc::new(residency::Recipe {
        disk_cache: None,
        vocab_size: source.config().vocab_size(),
        model_max_seq_len: source.config().max_seq_len(),
        plan: source
            .model_load_plan(ModelLoadOptions {
                lanes: Some(DecoderConfig {
                    max_seq_len: 64,
                    cache_mode: service.cache_mode,
                    ..Default::default()
                }),
                progress,
                phase_memory: service.resources.policy,
                tuning_profile: service.tuning.profile(),
                ..Default::default()
            })
            .await?,
        device: DeviceSelector::Cpu,
        tokenizer,
        sampling: Sampling::default(),
        prefill_chunk_size: std::num::NonZeroUsize::new(16).unwrap(),
        generation_limits: Default::default(),
    }))
}

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn fifo_resident_release_checks_idle_without_creating_a_host_checkpoint() -> Result<()> {
    let (service, _old_queue) = service(64, 2, TEMPLATE)?;
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../clumsy-transformer/tests/fixtures/generated/smollm3");
    let recipe = cpu_recipe(&service, &path, None).await?;
    *service.reload.borrow_mut() = Some(recipe.clone());
    let (mut generator, receiver) = recipe.load(&service).await?;
    let (_, context) = generator.submit_retained(Submission::new(vec![U24::new(1); 8], 1))?;
    while !generator.is_idle() {
        generator.step().await?;
    }
    service.text_context.set(Some(context));
    let before = generator.cache_usage();
    assert!(before.live_blocks > 0 && before.host_bytes == 0);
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
    assert_eq!(released.cache_allocated_bytes, before.allocated_bytes);
    assert_eq!(service.phase.get(), ModelState::Released);
    assert_eq!(service.host_cache_bytes(), 0);
    assert!(service.suspended.borrow().is_none());
    assert!(service.text_context.get().is_none());
    let (request, result) = service.transition(permit.clone(), Rc::default(), None);
    instance.restore(request).await;
    clumsy_runtime::time::timeout(Duration::from_secs(5), result).await???;
    let (operation, _output, _) = service.operation(None, 16, Sampling::default(), None, permit);
    let result = service
        .generate_text(&operation, vec![U24::new(1); 9], 1, false)
        .await?;
    assert_eq!(result.generated.cached_tokens, 0);
    instance.retire().await;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn fifo_snapshot_denial_preserves_ready_text_without_allocating_host_state() -> Result<()> {
    use clumsy_nn::resource::{
        MemoryPolicy,
        Phase,
    };
    let (mut service, _old_queue) = service(64, 2, TEMPLATE)?;
    Rc::get_mut(&mut service).unwrap().cache_mode = clumsy_transformer::decoder::CacheMode::Host;
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../clumsy-transformer/tests/fixtures/generated/smollm3");
    let recipe = cpu_recipe(&service, &path, None).await?;
    let (mut generator, receiver) = recipe.load(&service).await?;
    let prompt = vec![U24::new(1); 8];
    let (_, context) = generator.submit_retained(Submission::new(prompt.clone(), 1))?;
    while !generator.is_idle() {
        generator.step().await?;
    }
    assert!(generator.export_context_host_bytes(context)?.unwrap() > 0);
    assert_eq!(generator.cache_usage().host_bytes, 0);
    service.text_context.set(Some(context));
    let cap = {
        let bundle = service.resources.bundle.borrow();
        let bundle = bundle.as_ref().unwrap();
        bundle
            .evaluate(
                &[Phase::new("resident", bundle.all_components())],
                &bundle.all_backings().collect::<Vec<_>>(),
                MemoryPolicy::default(),
                |_| Ok(None),
            )?
            .peak_host_bytes
    };
    Rc::get_mut(&mut service).unwrap().resources.policy.host_bytes = Some(cap);
    service.check_checkpoint_resources(&Default::default())?;
    let retained_response = service.output_budget.reserve(1)?.into_bytes(vec![0])?;
    let owner = service.clone();
    let mut instance = OwnedInstance {
        service: service.clone(),
        worker: Some(clumsy_runtime::spawn(async move {
            engine::generate(generator, receiver, owner).await
        })),
    };
    let permit = service.admit()?;
    permit.wait_turn().await?;
    let error = instance.release(&permit, true).await.unwrap_err();
    assert_eq!(error.code, "memory_admission_failed");
    assert_eq!(service.phase.get(), ModelState::Ready);
    assert!(service.ready.borrow().is_some());
    assert!(instance.worker.is_some());
    assert_eq!(service.text_context.get(), Some(context));
    assert_eq!(service.host_cache_bytes(), 0);
    assert_eq!(service.status()["runtime"]["cache"]["host_bytes"], 0);
    assert_eq!(
        service.status()["runtime"]["memory_admission"]["phases"][0]["name"],
        "save_text_state"
    );
    assert_eq!(service.status()["runtime"]["memory_admission"]["accepted"], false);
    drop(retained_response);
    let (operation, _output, _) = service.operation(None, 16, Sampling::default(), None, permit);
    let mut continuation = prompt;
    continuation.push(U24::new(3));
    let resumed = service.generate_text(&operation, continuation, 1, false).await?;
    assert_eq!(resumed.generated.cached_tokens, 8);
    instance.retire().await;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn fifo_deleted_session_releases_checkpoint_published_before_its_turn() -> Result<()> {
    let (mut service, _old_queue) = service(64, 2, TEMPLATE)?;
    Rc::get_mut(&mut service).unwrap().cache_mode = clumsy_transformer::decoder::CacheMode::Host;
    let (controller, _changes) = Controller::with_instance(service.clone());
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../clumsy-transformer/tests/fixtures/generated/smollm3");
    let recipe = cpu_recipe(&service, &path, None).await?;
    let (mut generator, _receiver) = recipe.load(&service).await?;
    let (_, context) = generator.submit_retained(Submission::new(vec![U24::new(1); 8], 1))?;
    while !generator.is_idle() {
        generator.step().await?;
    }
    let checkpoint = Rc::new(generator.export_context(context).await?.unwrap());
    let observer = Rc::downgrade(&checkpoint);
    let id = service.create_session(SessionSettings::default())?;
    *service.text_session.borrow_mut() = Some(id.clone());
    service.text_context.set(Some(context));
    let head = controller.admit_transport()?;
    head.enqueue(&controller.shared)?;
    head.wait_turn().await?;
    let mut deleting = Box::pin(controller.delete_session(&id));
    assert!(futures_util::poll!(&mut deleting).is_pending());
    assert!(service.sessions.borrow().get(&id).is_err());
    *service.suspended.borrow_mut() = Some(checkpoint);
    drop(generator);
    service.set_phase(ModelState::Released);
    drop(head);
    clumsy_runtime::time::timeout(Duration::from_secs(3), deleting).await??;
    assert_eq!(service.host_cache_bytes(), 0);
    assert!(
        observer.upgrade().is_none(),
        "delete acknowledgement releases the host owner"
    );
    assert!(service.text_context.get().is_none());
    assert!(service.text_session.borrow().is_none());
    assert!(controller.fifo.is_idle());
    assert_eq!(service.accepted.get(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn fifo_cancelled_restore_can_retry_before_driver_reaps_its_worker() -> Result<()> {
    let (mut service, _old_queue) = service(64, 2, TEMPLATE)?;
    let history = WorkloadHistory::attach(&mut service)?;
    Rc::get_mut(&mut service).unwrap().cache_mode = clumsy_transformer::decoder::CacheMode::Host;
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../clumsy-transformer/tests/fixtures/generated/smollm3");
    let recipe = cpu_recipe(&service, &path, None).await?;
    let incompatible = cpu_recipe(&service, &path, None).await?;
    *service.reload.borrow_mut() = Some(recipe.clone());
    let (mut generator, _receiver) = recipe.load(&service).await?;
    let prompt = vec![U24::new(1); 8];
    let (_, context) = generator.submit_retained(Submission::new(prompt.clone(), 1))?;
    while !generator.is_idle() {
        generator.step().await?;
    }
    let observed = service.tuning.status()["observations"].clone();
    assert!(observed["totals"]["steps"].as_u64().unwrap() > 0);
    *service.suspended.borrow_mut() = Some(Rc::new(generator.export_context(context).await?.unwrap()));
    drop(generator);
    service.set_phase(ModelState::Released);
    let bytes = service.host_cache_bytes();
    assert!(bytes > 0);
    let instance_id = service.instance_id;
    let mut instance = OwnedInstance {
        service: service.clone(),
        worker: None,
    };
    let cancelled = Rc::new(engine::Cancellation::default());
    cancelled.cancel(ApiError::cancelled());
    let first = service.admit()?;
    first.wait_turn().await?;
    let (request, result) = service.transition(first.clone(), cancelled, None);
    instance.restore(request).await;
    assert_eq!(result.await?.unwrap_err().code, "request_cancelled");
    assert_eq!(service.phase.get(), ModelState::Released);
    assert_eq!(service.host_cache_bytes(), bytes);
    assert!(instance.worker.is_some(), "driver has not reaped the failed restore");
    assert_eq!(service.tuning.status()["observations"], observed);
    drop(first);
    // Loading a distinct namespace fails after the suspended store is attached.
    // The original source and its accounting must survive for the next attempt.
    let source = service.suspended.borrow().as_ref().unwrap().clone();
    *service.reload.borrow_mut() = Some(incompatible);
    let rejected = service.admit()?;
    rejected.wait_turn().await?;
    let (request, result) = service.transition(rejected.clone(), Rc::default(), None);
    instance.restore(request).await;
    let error = clumsy_runtime::time::timeout(Duration::from_secs(5), result)
        .await??
        .unwrap_err();
    assert_eq!(error.code, "model_restore_failed");
    assert_eq!(service.phase.get(), ModelState::Released);
    assert!(service.device.borrow().is_none());
    assert!(Rc::ptr_eq(service.suspended.borrow().as_ref().unwrap(), &source));
    assert_eq!(service.host_cache_bytes(), bytes);
    drop((rejected, source));
    *service.reload.borrow_mut() = Some(recipe);
    let second = service.admit()?;
    second.wait_turn().await?;
    let (request, result) = service.transition(second.clone(), Rc::default(), None);
    instance.restore(request).await;
    clumsy_runtime::time::timeout(Duration::from_secs(5), result).await???;
    assert_eq!(service.phase.get(), ModelState::Ready);
    assert_eq!(service.instance_id, instance_id);
    assert_eq!(service.worker_generation.get(), 1);
    assert_eq!(service.tuning.status()["observations"], observed);
    assert_eq!(service.tuning.status()["preparation"]["state"], "no_cases");
    assert_eq!(
        service.host_cache_bytes(),
        bytes,
        "restore retains its valid lower copy"
    );
    let (operation, _output, _) = service.operation(None, 16, Sampling::default(), None, second);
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
    assert!(history.saved()?["totals"]["steps"].as_u64().unwrap() >= observed["totals"]["steps"].as_u64().unwrap());
    assert_eq!(service.host_cache_bytes(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn numerical_worker_release_and_reload_keeps_one_logical_owner() -> Result<()> {
    let (mut service, _old_queue) = service(64, 2, TEMPLATE)?;
    let history = WorkloadHistory::attach(&mut service)?;
    let (controller, _changes) = Controller::with_instance(service.clone());
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../clumsy-transformer/tests/fixtures/generated/smollm3");
    let recipe = cpu_recipe(&service, &path, None).await?;
    *service.reload.borrow_mut() = Some(recipe.clone());
    let (generator, receiver) = recipe.load(&service).await?;
    service.can_release.set(true); // This fixture's plain template needs no tool parser.
    let stopped = Rc::new(Cell::new(false));
    struct Dropped(Rc<Cell<bool>>);
    impl Drop for Dropped {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }
    let probe = Dropped(stopped.clone());
    let owner = service.clone();
    let mut instance = OwnedInstance {
        service: service.clone(),
        worker: Some(clumsy_runtime::spawn(async move {
            let _probe = probe;
            engine::generate(generator, receiver, owner).await
        })),
    };
    let permit = service.admit()?;
    service.claim_residency(residency::Policy::ReleaseReplay, &permit)?;
    let (operation, _output, _) = service.operation(None, 16, Sampling::default(), None, permit);
    for generation in 0..2 {
        service
            .generate_text(&operation, vec![U24::new(1); 4], 1, false)
            .await?;
        let observed = service.tuning.status()["observations"].clone();
        let release = instance.release(&operation.permit, false).await?;
        assert_eq!(history.saved()?["identity"], observed["identity"]);
        assert_eq!(history.saved()?["totals"], observed["totals"]);
        assert!(stopped.get(), "ack must follow actual worker destruction");
        assert_eq!(release.worker_generation, generation);
        assert!(release.resident_weight_bytes > 0);
        assert!(service.ready.borrow().is_none());
        assert!(service.device.borrow().is_none());
        assert_eq!(service.phase.get(), ModelState::Released);
        assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
        operation.accounting.borrow_mut().releases.push(release);
        let (request, result) = service.transition(
            operation.permit.clone(),
            operation.cancel.clone(),
            Some(operation.accounting.clone()),
        );
        let restoring = residency::restore(service.clone(), recipe.clone(), request);
        stopped.set(false);
        let probe = Dropped(stopped.clone());
        instance.worker = Some(clumsy_runtime::spawn(async move {
            let _probe = probe;
            restoring.await
        }));
        result.await??;
        assert!(!stopped.get(), "the restored worker must still be alive");
        assert_eq!(service.worker_generation.get(), generation + 1);
        assert_eq!(service.phase.get(), ModelState::Ready);
        assert_eq!(service.accepted.get(), 1);
        assert_eq!(service.tuning.status()["observations"], observed);
        assert_eq!(service.tuning.status()["preparation"]["state"], "no_cases");
        assert_eq!(service.tuning.status()["serving_selection"]["measured"], 0);
    }
    assert_eq!(operation.accounting.borrow().model_reloads, 2);
    instance.retire().await;
    assert!(stopped.get(), "retirement awaits the final restored worker too");
    drop(operation);
    assert_eq!(service.accepted.get(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn real_restore_cancellation_and_source_failure_release_partial_owners() -> Result<()> {
    struct Directory(PathBuf);
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    for stage in ["cancel", "source", "capacity"] {
        let cancelled = stage == "cancel";
        let denied = stage == "capacity";
        let (service, _old_queue) = service(64, 2, TEMPLATE)?;
        let (controller, changes) = Controller::with_instance(service.clone());
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let path = root
            .join("../target")
            .join(format!("restore-interruption-{}-{stage}", std::process::id()));
        std::fs::create_dir(&path)?;
        let directory = Directory(path);
        let fixture = root.join("../clumsy-transformer/tests/fixtures/generated/smollm3");
        for name in ["config.json", "model.safetensors"] {
            std::fs::copy(fixture.join(name), directory.0.join(name))?;
        }
        let progress = service.progress.clone();
        let recipe = cpu_recipe(&service, &directory.0, Some(progress.clone())).await?;
        // Capture the real full geometry, then release its numerical owners.
        let (generator, _) = recipe.load(&service).await?;
        drop(generator);
        let initially_loaded = progress.snapshot().completed_groups;
        assert!(initially_loaded > 0);
        assert!(!service.resources.bundle.borrow().as_ref().unwrap().backings.is_empty());
        service.can_release.set(true);
        let permit = service.admit()?;
        service.claim_residency(residency::Policy::ReleaseReplay, &permit)?;
        service.claim_phase(&permit)?;
        service.set_phase(ModelState::Released);
        service.set_phase(ModelState::Reloading);
        let cancel = Rc::new(engine::Cancellation::default());
        let accounting = Rc::new(RefCell::new(tools::Accounting::default()));
        if stage == "source" {
            // Corrupt only this test's captured source, never the shared fixture.
            std::fs::write(directory.0.join("model.safetensors"), b"truncated retained generation")?;
        }
        if denied {
            let meta = engine::ResponseMeta {
                reasoning: None,
                tools: tools::Policy::default(),
                id: "resp_committed".into(),
                item_id: "msg_committed".into(),
                created_at: 1,
                model: "tiny".into(),
                instructions: None,
                max_output_tokens: 16,
                sampling: Sampling::default(),
                session_id: None,
            };
            service.artifacts.borrow_mut().publish(
                &meta,
                "call_committed",
                tools::Arguments {
                    title: "Retained".into(),
                    text: "accepted output".into(),
                },
            );
            *service.resources.capacity.borrow_mut() = Some(Rc::new(|_| {
                Ok(Some(clumsy_tensor::memory::AllocationMemory {
                    device: clumsy_tensor::DeviceMemory {
                        free_bytes: 0,
                        total_bytes: 1 << 30,
                    },
                    pool: None,
                }))
            }));
        }
        let (request, result) = service.transition(permit, cancel.clone(), Some(accounting.clone()));
        let mut restoring = Box::pin(residency::restore(service.clone(), recipe, request));
        if cancelled {
            clumsy_runtime::time::timeout(Duration::from_secs(5), async {
                loop {
                    assert!(
                        futures_util::poll!(&mut restoring).is_pending(),
                        "restore completed before the partial-load interruption"
                    );
                    let observed = progress.snapshot();
                    if observed.completed_groups > 0 && observed.completed_groups < observed.total_groups {
                        let allocated = observed.allocated_weight_bytes.values().sum::<u64>();
                        assert!(allocated > 0, "interrupt after real weight materialization");
                        assert!(service.device.borrow().is_some());
                        assert!(service.ready.borrow().is_none());
                        assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
                        assert!(service.phase_busy.get());
                        let before = json!(service.status.borrow().memory_admission);
                        let wire = service.status();
                        assert_eq!(wire["runtime"]["memory_admission"]["phases"][0]["name"], "load_model");
                        assert_eq!(wire["runtime"]["memory_admission"], wire["load"]["memory_admission"]);
                        assert_eq!(
                            before,
                            json!(service.status.borrow().memory_admission),
                            "polling must not publish a report"
                        );
                        eprintln!(
                            "partial restore before cancellation: groups={}/{} allocated_weight_bytes={allocated}",
                            observed.completed_groups, observed.total_groups
                        );
                        break;
                    }
                    clumsy_runtime::yield_now().await;
                }
            })
            .await?;
            accounting.borrow_mut().request_id = "restore_fixture".into();
            accounting.borrow_mut().error = Some("cancelled before cleanup".into());
            service.publish(&accounting, RequestPhase::Cancelled);
            cancel.cancel(ApiError::cancelled());
        }
        assert!(
            clumsy_runtime::time::timeout(Duration::from_secs(5), restoring)
                .await?
                .is_err()
        );
        let error = result.await?.unwrap_err();
        assert_eq!(
            error.code,
            if cancelled {
                "request_cancelled"
            } else if denied {
                "memory_admission_failed"
            } else {
                "model_restore_failed"
            }
        );
        if stage == "source" {
            assert!(error.message.contains("source generation changed"), "{}", error.message);
        }
        if denied {
            assert_eq!(
                progress.snapshot().completed_groups,
                initially_loaded,
                "driver denial precedes the loader's observation reset"
            );
            assert!(progress.snapshot().resource_bundle.is_some());
            assert_eq!(
                service.artifacts.borrow().get("artifact_call_committed")?["text"],
                "accepted output"
            );
            assert!(!accounting.borrow().memory_admissions.last().unwrap().accepted);
        }
        if cancelled {
            let reports = &accounting.borrow().memory_admissions;
            assert_eq!(reports.len(), 2, "retain both checks when payload loading is cancelled");
            assert_eq!(reports.last().unwrap().phases[0].name.as_ref(), "load_model");
            assert_eq!(
                service.status.borrow().memory_admission.as_ref().unwrap().phases[0]
                    .name
                    .as_ref(),
                "load_model"
            );
            let status = service.status.borrow();
            let terminal = status
                .recent
                .iter()
                .find(|row| row.borrow().request_id == "restore_fixture")
                .unwrap()
                .borrow()
                .metrics();
            assert_eq!(terminal.memory_admissions.len(), 2);
            assert_eq!(terminal.phase, RequestPhase::Cancelled);
            assert_eq!(terminal.error.as_deref(), Some("cancelled before cleanup"));
        }
        assert_eq!(
            service.phase.get(),
            if cancelled {
                ModelState::Released
            } else {
                ModelState::Error
            }
        );
        assert!(service.ready.borrow().is_none());
        assert!(service.device.borrow().is_none());
        assert_eq!(service.worker_generation.get(), 0);
        assert_eq!(accounting.borrow().model_reloads, 0);
        assert_eq!(service.accepted.get(), 0);
        assert!(!service.exclusive.get());
        assert!(!service.phase_busy.get());
        assert!(controller.serving().is_err());
        assert!(controller.can_change().is_ok());
        let unloaded = controller.unload()?;
        let (stop, stopped) = oneshot::channel();
        let driver = clumsy_runtime::spawn(controller.clone().run(changes, stopped));
        assert_eq!(
            clumsy_runtime::time::timeout(Duration::from_secs(5), unloaded).await??["state"],
            "idle"
        );
        let _ = stop.send(());
        driver.await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn loader_memory_denial_retains_structured_error_and_artifact() -> Result<()> {
    let (mut service, _) = service(64, 2, TEMPLATE)?;
    Rc::get_mut(&mut service).unwrap().resources.policy.host_bytes = Some(4096);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../clumsy-transformer/tests/fixtures/generated/smollm3");
    let progress = service.progress.clone();
    let recipe = cpu_recipe(&service, &path, Some(progress.clone())).await?;
    let meta = engine::ResponseMeta {
        reasoning: None,
        tools: tools::Policy::default(),
        id: "resp_committed".into(),
        item_id: "msg_committed".into(),
        created_at: 1,
        model: "tiny".into(),
        instructions: None,
        max_output_tokens: 16,
        sampling: Sampling::default(),
        session_id: None,
    };
    service.artifacts.borrow_mut().publish(
        &meta,
        "call_committed",
        tools::Arguments {
            title: "Retained".into(),
            text: "accepted output".into(),
        },
    );
    // Deliberately understate the detached estimate so the driver check passes.
    // The real loader must still check its own declarations before payload I/O.
    assert!(service.resources.bundle.borrow().as_ref().unwrap().backings.is_empty());
    let permit = service.admit()?;
    service.claim_phase(&permit)?;
    service.set_phase(ModelState::Released);
    service.set_phase(ModelState::Reloading);
    let accounting = Rc::new(RefCell::new(tools::Accounting::default()));
    let (request, result) = service.transition(permit, Rc::default(), Some(accounting.clone()));
    assert!(residency::restore(service.clone(), recipe, request).await.is_err());
    let error = result.await?.unwrap_err();
    assert_eq!(error.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(error.code, "memory_admission_failed");
    let observed = progress.snapshot();
    assert!(!observed.memory_admission.as_ref().unwrap().accepted);
    assert_eq!(observed.completed_groups, 0);
    assert!(observed.allocated_weight_bytes.is_empty());
    let reports = &accounting.borrow().memory_admissions;
    assert_eq!(reports.len(), 2);
    assert!(reports[0].accepted);
    assert!(!reports[1].accepted);
    assert_eq!(reports[1].phases[0].name.as_ref(), "load_model");
    assert_eq!(
        service.artifacts.borrow().get("artifact_call_committed")?["text"],
        "accepted output"
    );
    assert_eq!(service.phase.get(), ModelState::Error);
    assert!(service.ready.borrow().is_none());
    assert!(service.device.borrow().is_none());
    assert_eq!(service.accepted.get(), 0);
    assert!(!service.phase_busy.get());
    Ok(())
}

#[test]
fn failure_revokes_queued_input_but_keeps_activated_work_busy() -> Result<()> {
    let (service, _receiver) = service(64, 2, TEMPLATE)?;
    let (controller, _changes) = Controller::with_instance(service.clone());
    let pending = service.admit_pending().unwrap();
    let activated = service.admit_pending().unwrap().activate().unwrap();
    assert_eq!(service.accepted.get(), 2);
    service.fail("generation owner failed");
    assert_eq!(service.accepted.get(), 1);
    assert_eq!(controller.transports.get(), 1);
    assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
    assert!(pending.activate().is_err(), "revoked input cannot become model work");
    assert_eq!(
        service.accepted.get(),
        1,
        "dropping a revoked permit must not release it twice"
    );
    drop(activated);
    assert_eq!(service.accepted.get(), 0);
    assert_eq!(controller.transports.get(), 0);
    assert!(controller.can_change().is_ok());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn failed_release_observation_stops_worker_before_publishing_error() -> Result<()> {
    struct OnCancel {
        service: Rc<Service>,
        ordered: Rc<Cell<bool>>,
    }
    impl Drop for OnCancel {
        fn drop(&mut self) {
            self.ordered
                .set(self.service.phase.get() == ModelState::Releasing && self.service.device.borrow().is_some());
        }
    }

    // The CPU fixture has a device but no placement snapshot, so the first
    // observation fails after the worker has acknowledged SaveContext.
    let (service, mut receiver) = service(64, 2, TEMPLATE)?;
    let ordered = Rc::new(Cell::new(false));
    let probe = OnCancel {
        service: service.clone(),
        ordered: ordered.clone(),
    };
    let worker = clumsy_runtime::spawn(async move {
        let _probe = probe;
        let Some(Command::SaveContext { reply, .. }) = receiver.recv().await else {
            anyhow::bail!("expected SaveContext");
        };
        let _ = reply.send(Ok(None));
        std::future::pending::<Result<()>>().await
    });
    let mut instance = OwnedInstance {
        service: service.clone(),
        worker: Some(worker),
    };
    let permit = service.admit()?;
    permit.wait_turn().await?;
    let error = instance.release(&permit, true).await.unwrap_err();
    assert_eq!(error.code, "model_release_failed");
    assert!(error.message.contains("no placement snapshot"));
    assert!(ordered.get());
    assert!(instance.worker.is_none());
    assert_eq!(service.phase.get(), ModelState::Error);
    assert!(service.device.borrow().is_none());
    assert_eq!(
        service.progress.snapshot().error.as_deref(),
        Some(error.message.as_str())
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn retirement_awaits_worker_and_releases_readiness_owners() -> Result<()> {
    let (service, mut receiver) = service(64, 2, TEMPLATE)?;
    let ready = service.ready().unwrap();
    let tokenizer = Rc::downgrade(&ready.tokenizer);
    let (started, starting) = oneshot::channel();
    let worker = clumsy_runtime::spawn(async move {
        let _ready = ready;
        let _ = started.send(());
        std::future::pending::<Result<()>>().await
    });
    starting.await?;
    OwnedInstance {
        service: service.clone(),
        worker: Some(worker),
    }
    .retire()
    .await;
    assert_eq!(service.phase.get(), ModelState::Retired);
    assert!(service.ready.borrow().is_none());
    assert!(service.device.borrow().is_none());
    assert!(
        tokenizer.upgrade().is_none(),
        "worker and Service readiness owners must both retire"
    );
    assert!(
        receiver.recv().await.is_none(),
        "all old queue senders must be gone before replacement"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn queued_eviction_remains_busy_after_its_caller_disappears() -> Result<()> {
    let (service, mut receiver) = service(64, 2, TEMPLATE)?;
    let (controller, _changes) = Controller::with_instance(service.clone());
    let mut eviction = Box::pin(service.evict_histories(
        vec![vec![U24::new(1)]],
        None,
        None,
        Vec::new(),
        service.admit().unwrap(),
    ));
    assert!(futures_util::poll!(&mut eviction).is_pending());
    let command = receiver.try_recv().unwrap();
    assert!(matches!(command, Command::Evict { .. }));
    drop(eviction);
    assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
    assert_eq!(service.accepted.get(), 1);
    drop(command);
    assert_eq!(service.accepted.get(), 0);
    assert!(controller.can_change().is_ok());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn invalid_registered_ids_preserve_the_selected_instance_before_replacement() -> Result<()> {
    let (service, _receiver) = service(64, 2, TEMPLATE)?;
    let (controller, mut changes) = Controller::with_instance(service.clone());
    let tokenizer = service.ready()?.tokenizer;
    let registry = controller.models.borrow().list().to_vec();
    for id in [
        " ".to_owned(),
        "with\nnewline".into(),
        "x".repeat(configuration::MAX_MODEL_ID_BYTES + 1),
    ] {
        for explicit_alias in [true, false] {
            let mut value = json!({
                "model":if explicit_alias {"owner/repository"} else {id.as_str()},
                "overrides":{"placement":null}
            });
            if explicit_alias {
                value["served_model_name"] = id.clone().into();
            }
            let request: configuration::LoadRequest = serde_json::from_value(value)?;
            let error = controller.load(&request, false).await.unwrap_err();
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            assert_eq!(service.phase.get(), ModelState::Ready);
            assert!(Rc::ptr_eq(controller.default.borrow().as_ref().unwrap(), &service));
            assert!(Rc::ptr_eq(&service.ready()?.tokenizer, &tokenizer));
            assert!(service.device.borrow().is_some());
            assert_eq!(controller.models.borrow().list(), registry.as_slice());
            assert!(matches!(changes.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
            let permit = service.admit()?;
            drop(permit);
        }
    }
    Ok(())
}

#[test]
fn instance_activity_and_publications_are_independent_of_default_selection() -> Result<()> {
    let (first, _receiver) = service(64, 2, TEMPLATE)?;
    let (controller, _changes) = Controller::with_instance(first.clone());
    let second = Service::new(
        first.shared.clone(),
        &configuration::LoadOptions {
            default_id: "same-profile-name".into(),
            ..Default::default()
        },
        None,
        Value::Null,
    );
    assert_ne!(first.instance_id, second.instance_id);
    let other_work = second.admit().unwrap();
    assert_eq!(controller.transports.get(), 1);
    assert_eq!(first.accepted.get(), 0, "activity remains instance-local");
    assert_eq!(
        controller.can_change().unwrap_err().code,
        "model_busy",
        "management changes wait for the shared process FIFO"
    );
    let work = first.admit().unwrap();
    assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
    drop(work);
    drop(other_work);
    *controller.default.borrow_mut() = Some(second.clone());
    let before = controller.status();
    first.progress.failed("late old callback".into());
    let old_row = Rc::new(RefCell::new(tools::Accounting::default()));
    old_row.borrow_mut().request_id = "late-old-response".into();
    first.publish(&old_row, RequestPhase::Queued);
    let after = controller.status();
    assert_eq!(after["load"], before["load"]);
    assert_eq!(after["runtime"], before["runtime"]);
    assert_eq!(after["instance_id"], second.instance_id);
    assert_eq!(
        controller.can_change().unwrap_err().code,
        "model_busy",
        "loading rejects replacement even with no requests"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cancellation_before_driver_start_revokes_admission_and_cannot_reach_a_retry() -> Result<()> {
    let (controller, changes) = Controller::new(Shared::new(None, 32, None, oneshot::channel().0))?;
    // A real directory passes source selection, but opening it as a checkpoint
    // would fail if the worker ignored the cancellation before its first poll.
    let request = serde_json::from_value(json!({"model":env!("CARGO_MANIFEST_DIR"), "offline":true}))?;
    let first = controller.load(&request, false).await?;
    let attempt = controller.pending_instance()?;
    let pending = attempt.admit_pending()?;
    let id = controller.status()["load"]["cancel_id"].as_str().unwrap().to_owned();
    controller.cancel_load(&id)?;
    assert_eq!(controller.status()["state"], "cancelling");
    assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
    assert!(pending.activate().is_err());
    let (stop, stopped) = oneshot::channel();
    let driver = clumsy_runtime::spawn(controller.clone().run(changes, stopped));
    clumsy_runtime::time::timeout(Duration::from_secs(3), async {
        while attempt.phase.get() == ModelState::Cancelling {
            controller.changed.notified().await;
        }
    })
    .await?;
    assert_eq!(attempt.phase.get(), ModelState::Cancelled);
    let retry = controller.load(&request, false).await?;
    assert_ne!(first, retry);
    assert_eq!(controller.cancel_load(&id).unwrap_err().code, "load_not_active");
    assert_eq!(controller.status()["state"], "loading");
    let _ = stop.send(());
    driver.await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn accepted_unload_finishes_when_the_http_waiter_is_dropped() -> Result<()> {
    let shared = Shared::new(None, 2, None, oneshot::channel().0);
    let (controller, changes) = Controller::new(shared).unwrap();
    let (stop, stopped) = oneshot::channel();
    let driver = clumsy_runtime::spawn(controller.clone().run(changes, stopped));
    let result = controller.unload().unwrap();
    assert_eq!(controller.state(), ControllerState::Unloading);
    assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
    drop(result);
    clumsy_runtime::time::timeout(Duration::from_secs(3), async {
        while controller.state() != ControllerState::Idle {
            clumsy_runtime::yield_now().await;
        }
    })
    .await?;
    assert!(controller.can_change().is_ok());
    let _ = stop.send(());
    driver.await?;
    Ok(())
}
