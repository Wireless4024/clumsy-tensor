use super::super::attempts::RETAINED_LIMIT;
use super::*;
use profiles::models::{
    Acquisition as SavedAcquisition,
    AcquisitionPhase,
};

const MODEL_COMMIT: &str = "1111111111111111111111111111111111111111";
const ADAPTER_COMMIT: &str = "2222222222222222222222222222222222222222";

fn selection() -> Selection {
    Selection::resolve(
        None,
        &serde_json::from_value(json!({"model":"test/model","offline":true})).unwrap(),
    )
    .unwrap()
}
async fn terminal(downloads: &Downloads, id: &str) -> Value {
    clumsy_runtime::time::timeout(Duration::from_secs(2), async {
        loop {
            let value = downloads.get(id).unwrap();
            if !matches!(value["state"].as_str(), Some("running" | "cancelling")) {
                return value;
            }
            clumsy_runtime::yield_now().await;
        }
    })
    .await
    .unwrap()
}
struct Released(Rc<Cell<bool>>);
impl Drop for Released {
    fn drop(&mut self) {
        self.0.set(true);
    }
}

fn prepared() -> PreparedSource {
    PreparedSource {
        architecture: "fixture",
        model_type: "fixture",
        resolved_revision: Some(MODEL_COMMIT.into()),
        weight_files: 1,
        weight_bytes: 16,
        tensors: 1,
    }
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn split_preparation_uses_raw_inventory_for_both_local_selectors() -> Result<()> {
    struct Root(PathBuf);
    impl Drop for Root {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.bytes());
    }
    fn part(index: u16) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(u64::from(index != 0).to_le_bytes());
        bytes.extend((3 + u64::from(index == 0)).to_le_bytes());
        for (key, value) in [("split.no", index), ("split.count", 2)] {
            string(&mut bytes, key);
            bytes.extend(2u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        string(&mut bytes, "split.tensors.count");
        bytes.extend(5u32.to_le_bytes());
        bytes.extend(1i32.to_le_bytes());
        if index == 0 {
            string(&mut bytes, "general.architecture");
            bytes.extend(8u32.to_le_bytes());
            string(&mut bytes, "qwen2");
        } else {
            string(&mut bytes, "packed");
            bytes.extend(1u32.to_le_bytes());
            bytes.extend(256u64.to_le_bytes());
            bytes.extend(14u32.to_le_bytes()); // Known Q6_K wire layout, no inference decoder.
            bytes.extend(0u64.to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        if index != 0 {
            bytes.extend([0; 210]);
        }
        bytes
    }
    let root = Root(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../target")
            .join(format!(
                "raw-split-{}-{}",
                std::process::id(),
                time::OffsetDateTime::now_utc().unix_timestamp_nanos()
            )),
    );
    std::fs::create_dir(&root.0)?;
    let first = root.0.join("model-00001-of-00002.gguf");
    let second = root.0.join("model-00002-of-00002.gguf");
    std::fs::write(&first, part(0))?;
    std::fs::write(&second, part(1))?;
    for (model, subfolder) in [(second.as_path(), ""), (root.0.as_path(), "model-00002-of-00002.gguf")] {
        let selection = Selection::resolve(
            None,
            &serde_json::from_value(json!({"model":model,"subfolder":subfolder,"offline":true}))?,
        )?;
        let (result, capabilities) = prepare(&selection, LoadProgress::default()).await;
        assert!(capabilities.is_none());
        assert_eq!(
            json!(result?),
            json!({"files":[first,second],"tensors":1,"resolved_revision":null})
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn owned_download_uses_its_allocation_and_removed_jobs_cannot_retry() -> Result<()> {
    struct Root(PathBuf);
    impl Drop for Root {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let root = Root(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target")
            .join(format!(
                "owned-download-{}-{}",
                std::process::id(),
                time::OffsetDateTime::now_utc().unix_timestamp_nanos()
            )),
    );
    let models = Rc::new(RefCell::new(profiles::models::Registry::open(Some(&root.0))?));
    let removing = Rc::new(Cell::new(false));
    let downloads = Downloads::new(models.clone(), removing.clone(), Rc::new(Notify::new()));
    let selected = Selection::resolve(Some(&root.0), &selection().request()?)?;
    downloads
        .start_with(
            "owned".into(),
            Target::text(Some("alias".into()), selected),
            |selection, _| async move {
                let cache = selection.cache_dir.expect("owned cache passed to worker");
                std::fs::write(cache.join("completed-part"), b"one part")?;
                std::fs::write(cache.join("unfinished.incomplete"), b"partial")?;
                Ok(Preparation::from(prepared()))
            },
        )
        .unwrap();
    assert_eq!(terminal(&downloads, "owned").await["state"], "succeeded");
    let reopened = profiles::models::Registry::open(Some(&root.0))?;
    let record = reopened.get("alias").unwrap();
    assert!(record.owned_cache.is_some());
    assert_eq!(record.source.revision.as_deref(), Some(MODEL_COMMIT));
    assert_eq!(record.acquisition.as_ref().unwrap().phase, AcquisitionPhase::Succeeded);
    let cache = record.source.cache_dir.clone().unwrap();
    assert!(cache.join("completed-part").exists());
    removing.set(true);
    assert_eq!(
        downloads.retry("owned", "blocked".into()).unwrap_err().code,
        "model_removal_busy"
    );
    removing.set(false);
    let plan = models.borrow_mut().begin_remove("alias")?;
    let profiles::models::RemovePlan::Cache(removal) = plan else {
        panic!("final reference")
    };
    assert_eq!(
        downloads.retry("owned", "pending".into()).unwrap_err().code,
        "download_source_changed"
    );
    removal.remove_files()?;
    models.borrow_mut().finish_remove("alias")?;
    assert!(!cache.exists());
    assert_eq!(
        downloads.retry("owned", "removed".into()).unwrap_err().code,
        "download_source_changed"
    );
    assert!(profiles::models::Registry::open(Some(&root.0))?.list().is_empty());
    downloads.shutdown().await;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn prepared_source_pins_revision_and_keeps_matching_model_metadata() -> Result<()> {
    let downloads = Downloads::default();
    let selection = selection();
    let mut record = profiles::models::Record {
        id: "alias".into(),
        source: selection.request()?,
        images: true,
        prepared: None,
        capabilities: Some(json!({"images":true})),
        owned_cache: None,
        acquisition: None,
        library: None,
    };
    downloads.models.borrow_mut().upsert(record.clone())?;
    downloads
        .start_with(
            "attempt".into(),
            Target::text(Some(record.id.to_string()), selection),
            |_, _| async { Ok(Preparation::from(prepared())) },
        )
        .unwrap();
    assert_eq!(downloads.model_jobs().len(), 1);
    let job = terminal(&downloads, "attempt").await;
    assert_eq!(job["state"], "succeeded");
    record.source.revision = Some(MODEL_COMMIT.into());
    record.prepared = Some(Preparation::from(prepared()));
    record.acquisition = Some(SavedAcquisition {
        id: "attempt".into(),
        phase: AcquisitionPhase::Succeeded,
        resolved_revision: Some(MODEL_COMMIT.into()),
        error: None,
    });
    assert_eq!(downloads.models.borrow().get("alias"), Some(&record));
    assert_eq!(
        downloads
            .model_jobs()
            .iter()
            .map(|job| job.snapshot(false))
            .collect::<Vec<_>>(),
        vec![job]
    );
    downloads.shutdown().await;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn prepared_source_pins_its_adapter_and_stays_the_download_of_that_commit() -> Result<()> {
    let downloads = Downloads::default();
    let selection = Selection::resolve(
        None,
        &serde_json::from_value(json!({"model":"test/model","adapter":"test/adapter","offline":true}))?,
    )?;
    let id = selection.default_id();
    let mut result = Preparation::from(prepared());
    result.adapter_resolved_revision = Some(ADAPTER_COMMIT.into());
    downloads
        .start_with("attempt".into(), Target::text(None, selection.clone()), {
            let result = result.clone();
            move |_, _| async move { Ok(result) }
        })
        .unwrap();
    let job = terminal(&downloads, "attempt").await;
    assert_eq!(job["state"], "succeeded");
    let source = |downloads: &Downloads| downloads.models.borrow().get(&id).unwrap().source.clone();
    assert_eq!(source(&downloads).revision.as_deref(), Some(MODEL_COMMIT));
    assert_eq!(source(&downloads).adapter_revision.as_deref(), Some(ADAPTER_COMMIT));
    assert_eq!(downloads.models.borrow().get(&id).unwrap().prepared, Some(result));
    assert_eq!(
        downloads
            .model_jobs()
            .iter()
            .map(|job| job.snapshot(false))
            .collect::<Vec<_>>(),
        vec![job.clone()]
    );

    // A load reports the model's commit and names the adapter's branch.
    let loaded = |commit: &str| {
        downloads.models.borrow_mut().record_loaded(
            &id,
            &selection,
            Some(MODEL_COMMIT.into()),
            Some(commit.into()),
            false,
            json!({}),
        )
    };
    loaded(ADAPTER_COMMIT)?;
    assert_eq!(
        downloads
            .model_jobs()
            .iter()
            .map(|job| job.snapshot(false))
            .collect::<Vec<_>>(),
        vec![job]
    );
    let retry = downloads.retry("attempt", "again".into()).unwrap();
    assert_eq!(retry["source"]["revision"], MODEL_COMMIT);
    assert_eq!(retry["source"]["adapter_revision"], ADAPTER_COMMIT);
    // Nothing is cached for the fixture names, so the offline retry stops at its adapter.
    let again = terminal(&downloads, "again").await;
    assert_eq!(again["state"], "failed");
    assert!(
        again["error"]
            .as_str()
            .unwrap()
            .contains("resolve adapter test/adapter"),
        "{again}"
    );
    assert_eq!(source(&downloads).adapter_revision.as_deref(), Some(ADAPTER_COMMIT));

    // Once a load follows the branch to another commit, neither attempt is
    // the record's download.
    loaded("moved-commit")?;
    assert_eq!(source(&downloads).adapter_revision.as_deref(), Some("moved-commit"));
    assert!(downloads.model_jobs().is_empty());
    for attempt in ["attempt", "again"] {
        assert_eq!(
            downloads.retry(attempt, "late".into()).unwrap_err().code,
            "download_source_changed"
        );
    }
    downloads.shutdown().await;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn superseded_acquisition_keeps_the_new_alias_source_and_metadata() -> Result<()> {
    let downloads = Downloads::default();
    let (release, held) = oneshot::channel();
    downloads
        .start_with(
            "attempt".into(),
            Target::text(Some("alias".into()), selection()),
            |_, _| async {
                held.await?;
                Ok(Preparation::from(prepared()))
            },
        )
        .unwrap();
    assert_eq!(downloads.model_jobs().len(), 1);
    let source = Selection::resolve(
        None,
        &serde_json::from_value(json!({"model":"different/source","offline":true}))?,
    )?
    .request()?;
    let rebound = profiles::models::Record {
        id: "alias".into(),
        source,
        images: true,
        prepared: Some(serde_json::from_value(json!({"weight_files":2}))?),
        capabilities: Some(json!({"images":true})),
        owned_cache: None,
        acquisition: None,
        library: None,
    };
    downloads.models.borrow_mut().upsert(rebound.clone())?;
    assert!(
        downloads.model_jobs().is_empty(),
        "old progress cannot describe the new source"
    );
    assert!(
        downloads.active().is_some(),
        "raw superseded work still blocks cache removal"
    );
    release.send(()).unwrap();
    let job = terminal(&downloads, "attempt").await;
    assert_eq!(job["state"], "succeeded");
    assert_eq!(job["result"], serde_json::to_value(prepared())?);
    assert_eq!(downloads.models.borrow().get("alias"), Some(&rebound));
    assert!(downloads.model_jobs().is_empty());
    assert_eq!(
        downloads.list()["jobs"],
        json!([job]),
        "native acquisition history remains available"
    );
    downloads.shutdown().await;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cancelled_attempt_drops_work_and_freezes_progress_without_a_waiter() -> Result<()> {
    let downloads = Downloads::default();
    let released = Rc::new(Cell::new(false));
    let observer = Rc::new(RefCell::new(None));
    let (started, ready) = oneshot::channel();
    downloads
        .start_with("first".into(), Target::text(None, selection()), {
            let released = released.clone();
            let observer = observer.clone();
            move |_, progress| async move {
                let _released = Released(released);
                *observer.borrow_mut() = Some(progress);
                let _ = started.send(());
                std::future::pending().await
            }
        })
        .unwrap();
    ready.await?;
    assert_eq!(
        downloads
            .start("busy".into(), Target::text(None, selection()))
            .unwrap_err()
            .code,
        "download_busy"
    );
    assert_eq!(
        downloads.retry("first", "retry".into()).unwrap_err().code,
        "download_busy"
    );
    // No future returned to this caller owns the cancellation transition.
    assert_eq!(downloads.cancel("first").unwrap()["state"], "cancelling");
    let cancelled = terminal(&downloads, "first").await;
    assert_eq!(cancelled["state"], "cancelled");
    assert!(
        released.get(),
        "acquisition future must drop before terminal publication"
    );
    observer.borrow().as_ref().unwrap().failed("late observer".into());
    assert_eq!(downloads.get("first").unwrap(), cancelled);
    assert_eq!(downloads.cancel("first").unwrap(), cancelled);
    let retry = downloads.retry("first", "second".into()).unwrap();
    assert_ne!(retry["id"], cancelled["id"]);
    assert_eq!(retry["source"], cancelled["source"]);
    assert_eq!(retry["progress"]["assets"], json!([]));
    assert!(retry["error"].is_null());
    downloads.shutdown().await;
    assert_eq!(
        downloads
            .start("closed".into(), Target::text(None, selection()))
            .unwrap_err()
            .code,
        "server_stopping"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn terminal_retention_and_shutdown_keep_worker_ownership_bounded() -> Result<()> {
    let downloads = Downloads::default();
    for number in 0..RETAINED_LIMIT + 1 {
        let id = number.to_string();
        downloads
            .start_with(id.clone(), Target::text(None, selection()), |_, _| async {
                anyhow::bail!("fixture failure")
            })
            .unwrap();
        assert_eq!(terminal(&downloads, &id).await["state"], "failed");
    }
    assert_eq!(downloads.get("0").unwrap_err().code, "download_not_found");
    assert_eq!(downloads.list()["jobs"].as_array().unwrap().len(), RETAINED_LIMIT);
    let released = Rc::new(Cell::new(false));
    let (started, ready) = oneshot::channel();
    downloads
        .start_with("pending".into(), Target::text(None, selection()), {
            let released = released.clone();
            move |_, _| async move {
                let _released = Released(released);
                let _ = started.send(());
                std::future::pending().await
            }
        })
        .unwrap();
    ready.await?;
    downloads.shutdown().await;
    assert!(released.get());
    assert!(downloads.list()["jobs"].as_array().unwrap().is_empty());
    Ok(())
}
