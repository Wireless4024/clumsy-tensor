use super::*;

use crate::server::fixture::Directory;

impl Registry {
    fn register(&mut self, mut record: Record) -> Result<()> {
        if record.source.revision.is_none() || record.source.subfolder.is_none() {
            record.source = Selection::resolve(self.root.as_deref(), &record.source)?.request()?;
        }
        self.upsert(record)
    }

    fn validate_request(&self, id: &str, request: &SourceRequest) -> Result<SourceRequest> {
        self.validate_load(id, &Selection::resolve(self.root.as_deref(), request)?)
    }

    fn finish_load(
        &mut self,
        id: &str,
        source: SourceRequest,
        commit: Option<String>,
        images: bool,
        capabilities: Value,
    ) -> Result<()> {
        let selection = selected(self.root.as_deref(), source)?;
        self.record_loaded(id, &selection, None, commit, images, capabilities)
    }
}

fn record(id: &str, model: &str) -> Record {
    Record {
        id: id.into(),
        source: serde_json::from_value(json!({"model":model})).unwrap(),
        images: false,
        prepared: None,
        capabilities: None,
        owned_cache: None,
        acquisition: None,
        library: None,
    }
}

#[test]
fn export_reservation_is_durable_before_any_output_is_published() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let path = registry.begin_export("small-balanced", "attempt_1", json!({"source":"@original"}))?;
    assert!(!path.exists());
    assert!(path.parent().unwrap().parent().unwrap().join("owner.json").is_file());
    let reopened = Registry::open(Some(&root))?;
    let pending = reopened.get("small-balanced").unwrap();
    assert_eq!(pending.source.model, path.to_str().unwrap());
    assert_eq!(
        pending.acquisition.as_ref().unwrap().phase,
        AcquisitionPhase::Interrupted
    );
    assert!(pending.exported());
    assert!(registry.begin_export("small-balanced", "attempt_2", json!({})).is_err());
    assert_eq!(registry.list().len(), 1);
    let mut ephemeral = Registry::open(None)?;
    assert!(ephemeral.begin_export("output", "attempt_1", json!({})).is_err());
    Ok(())
}

#[test]
fn forgetting_a_managed_alias_retains_discoverable_files_and_can_restore_them() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let original = directory.0.join("original.safetensors");
    fs::write(&original, b"original untouched")?;
    let mut registry = Registry::open(Some(&root))?;
    let output = registry.begin_export("encoded", "attempt_1", json!({"source":original}))?;
    fs::write(&output, b"synthetic completed output")?;
    let mut finished = registry.get("encoded").unwrap().clone();
    finished.acquisition.as_mut().unwrap().phase = AcquisitionPhase::Succeeded;
    registry.register(finished)?;
    registry.forget_library("encoded")?;
    assert!(registry.get("encoded").is_none());
    assert_eq!(registry.retained().len(), 1);
    let key = registry.retained()[0].owned_cache.as_ref().unwrap().key.clone();
    let mut reopened = Registry::open(Some(&root))?;
    assert!(output.is_file());
    reopened.restore_library(&key, "restored")?;
    assert!(reopened.retained().is_empty());
    assert_eq!(reopened.get("restored").unwrap().source.model, output.to_str().unwrap());
    let RemovePlan::Cache(removal) = reopened.begin_remove("restored")? else {
        panic!("last managed reference");
    };
    removal.remove_files()?;
    reopened.finish_remove("restored")?;
    assert!(!output.exists());
    assert_eq!(fs::read(original)?, b"original untouched");
    assert!(Registry::open(Some(&root))?.list().is_empty());
    Ok(())
}

#[test]
fn forgetting_an_alias_preserves_other_aliases_and_external_files() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let external = directory.0.join("external.safetensors");
    fs::write(&external, b"externally owned")?;
    let mut registry = Registry::open(Some(&root))?;
    let mut registered = record("external", external.to_str().unwrap());
    registered.library = Some(LibrarySource {
        kind: LibraryKind::File,
        file: None,
        files: Box::default(),
        entrypoint: Box::default(),
        requested_revision: "main".into(),
    });
    registry.register(registered)?;
    registry.forget_library("external")?;
    assert_eq!(fs::read(&external)?, b"externally owned");
    assert!(registry.retained().is_empty());
    let output = registry.begin_export("first", "attempt_1", json!({}))?;
    assert!(
        registry.forget_library("first").is_err(),
        "active output aliases stay reserved"
    );
    fs::write(&output, b"shared output")?;
    let mut first = registry.get("first").unwrap().clone();
    first.acquisition.as_mut().unwrap().phase = AcquisitionPhase::Succeeded;
    registry.register(first.clone())?;
    first.id = "second".into();
    registry.register(first)?;
    registry.forget_library("first")?;
    assert!(registry.retained().is_empty());
    assert_eq!(fs::read(output)?, b"shared output");
    assert!(registry.get("second").is_some());
    Ok(())
}

#[test]
fn failed_alias_retention_publish_keeps_both_previous_views() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let output = registry.begin_export("encoded", "attempt_1", json!({}))?;
    let mut record = registry.get("encoded").unwrap().clone();
    record.acquisition.as_mut().unwrap().phase = AcquisitionPhase::Failed;
    registry.register(record)?;
    let before = fs::read(root.join(MODEL_FILE))?;
    fs::write(
        root.join(MODEL_FILE).with_extension("json.tmp"),
        b"another pending write",
    )?;
    assert!(registry.forget_library("encoded").is_err());
    assert!(registry.get("encoded").is_some());
    assert!(registry.retained().is_empty());
    assert_eq!(fs::read(root.join(MODEL_FILE))?, before);
    assert!(!output.exists());
    Ok(())
}

#[test]
fn pending_shared_cache_removal_cannot_be_forgotten_or_replaced() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let mut source = record("cached", "owner/model");
    source.source.cache_dir = Some(directory.0.join("hub"));
    source.library = Some(LibrarySource {
        kind: LibraryKind::Model,
        file: None,
        files: Box::default(),
        entrypoint: Box::default(),
        requested_revision: "main".into(),
    });
    source.prepared = Some(serde_json::from_value(json!({"cache_removal":{
        "alias":"cached", "repository":"owner/model", "cache_dir":source.source.cache_dir, "revision":"main", "members":[]
    }}))?);
    registry.register(source)?;
    assert!(registry.forget_library("cached").is_err());
    let mut overwritten = registry.get("cached").unwrap().clone();
    overwritten.prepared = None;
    assert!(registry.register(overwritten).is_err());
    let mut reopened = Registry::open(Some(&root))?;
    assert!(matches!(
        reopened.get("cached").unwrap().removal(),
        Some(RemovalIntent::Shared(_))
    ));
    reopened.finish_remove("cached")?;
    assert!(Registry::open(Some(&root))?.list().is_empty());
    Ok(())
}

#[cfg(unix)]
#[test]
fn shared_snapshot_directory_protects_its_selected_symlink_and_blob() -> Result<()> {
    let directory = Directory::new()?;
    let snapshot = directory.0.join("repo/snapshots/commit");
    let blobs = directory.0.join("repo/blobs");
    fs::create_dir_all(&snapshot)?;
    fs::create_dir_all(&blobs)?;
    fs::write(blobs.join("weights"), b"weights")?;
    let pointer = snapshot.join("model.safetensors");
    std::os::unix::fs::symlink("../../blobs/weights", &pointer)?;
    assert!(paths_reference_storage(&pointer, [snapshot.as_path()])?);
    let alias = directory.0.join("snapshot-link");
    std::os::unix::fs::symlink(&snapshot, &alias)?;
    assert!(paths_reference_storage(&pointer, [alias.as_path()])?);
    assert!(paths_reference_storage(&blobs.join("weights"), [pointer.as_path()])?);
    assert!(!paths_reference_storage(
        &pointer,
        [directory.0.join("unrelated").as_path()]
    )?);
    Ok(())
}

#[test]
fn registry_reopens_captured_source_without_inheriting_changed_preferences() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let profile = root.join("owner/repository");
    fs::create_dir_all(&profile)?;
    let settings = |revision: &str, subfolder: &str| {
        json!({"format":FORMAT,"source":{
            "kind":"hub","id":"unrelated/source","revision":revision,"subfolder":subfolder
        }})
        .to_string()
    };
    fs::write(
        profile.join("settings.json"),
        settings("first-revision", "first-folder"),
    )?;
    let mut registry = Registry::open(Some(&root))?;
    assert!(registry.list().is_empty());
    assert!(!root.join(MODEL_FILE).exists());
    let mut model = record("friendly-alias", "owner/repository");
    model.source.cache_dir = Some(directory.0.join("cache"));
    model.source.chat_assets = Some(directory.0.join("chat"));
    model.source.offline = true;
    model.images = true;
    model.prepared = Some(serde_json::from_value(
        json!({"resolved_revision":"immutable-commit","weight_files":2}),
    )?);
    model.capabilities = Some(json!({"text":true}));
    registry.register(model)?;
    let captured = registry.selection("friendly-alias")?.request()?;
    assert_eq!(captured.model, "owner/repository");
    assert_eq!(captured.revision.as_deref(), Some("first-revision"));
    assert_eq!(captured.subfolder.as_deref(), Some("first-folder"));
    fs::write(
        profile.join("settings.json"),
        settings("changed-revision", "changed-folder"),
    )?;
    let reopened = Registry::open(Some(&root))?;
    assert_eq!(reopened.selection("friendly-alias")?.request()?, captured);
    assert_eq!(reopened.list(), registry.list());
    assert!(reopened.get("friendly-alias").unwrap().images);
    assert!(reopened.selection("unknown").is_err());
    let stored: Value = serde_json::from_slice(&fs::read(root.join(MODEL_FILE))?)?;
    assert!(stored["records"][0]["source"].get("profile_directory").is_none());
    assert!(stored["records"][0]["source"].get("kind").is_none());
    assert_eq!(stored["records"][0]["prepared"]["weight_files"], 2);
    assert!(!profile.join("catalog.json").exists());
    Ok(())
}

#[test]
fn registry_write_failure_keeps_the_previous_disk_and_memory_views() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    registry.register(record("selected", "owner/repository"))?;
    let before = registry.list().to_vec();
    let json = fs::read(root.join(MODEL_FILE))?;
    let temporary = root.join(MODEL_FILE).with_extension("json.tmp");
    fs::write(&temporary, "incomplete earlier write")?;
    let mut updated = before[0].clone();
    updated.capabilities = Some(json!({"text":true}));
    assert!(registry.register(updated.clone()).is_err());
    assert_eq!(registry.list(), before.as_slice());
    assert_eq!(fs::read(root.join(MODEL_FILE))?, json);
    fs::remove_file(temporary)?;
    registry.register(updated.clone())?;
    assert_eq!(registry.list(), &[updated]);
    assert_eq!(Registry::open(Some(&root))?.list(), registry.list());
    Ok(())
}

#[test]
fn registry_captures_relative_paths_without_changing_ids_or_symlinks() -> Result<()> {
    let directory = Directory::new()?;
    let cwd = std::env::current_dir()?;
    let model = directory.0.join("actual/model");
    fs::create_dir_all(&model)?;
    #[cfg(unix)]
    let selected = {
        fs::create_dir(directory.0.join("actual/deep"))?;
        std::os::unix::fs::symlink("actual/deep", directory.0.join("linked"))?;
        // Collapsing linked/.. would select a different directory.
        directory.0.join("linked/../model")
    };
    #[cfg(not(unix))]
    let selected = model;
    let relative = selected.strip_prefix(&cwd)?;
    let relative_root = directory.0.strip_prefix(&cwd)?;
    let chat = relative_root.join("chat-assets");
    let cache = relative_root.join("new-cache");
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let mut local = record("unchanged-public-id", relative.to_str().unwrap());
    local.source.chat_assets = Some(chat.clone());
    local.source.cache_dir = Some(cache.clone());
    registry.register(local)?;
    let stored = registry.get("unchanged-public-id").unwrap();
    assert_eq!(stored.id.as_ref(), "unchanged-public-id");
    assert_eq!(Path::new(&stored.source.model), cwd.join(relative));
    assert_eq!(stored.source.chat_assets, Some(cwd.join(&chat)));
    assert_eq!(stored.source.cache_dir, Some(cwd.join(&cache)));
    assert!(!cwd.join(&cache).exists());
    assert_eq!(Registry::open(Some(&root))?.list(), registry.list());

    let mut remote = record("remote-id", "owner/repository/part-00001-of-00002.gguf");
    remote.source.chat_assets = Some(chat.clone());
    remote.source.cache_dir = Some(cache.clone());
    registry.register(remote)?;
    let stored = registry.get("remote-id").unwrap();
    assert_eq!(stored.source.model, "owner/repository/part-00001-of-00002.gguf");
    assert_eq!(stored.source.chat_assets, Some(cwd.join(chat)));
    assert_eq!(stored.source.cache_dir, Some(cwd.join(cache)));
    Ok(())
}

#[test]
fn registry_lists_missing_local_sources_and_keeps_disposable_models_ephemeral() -> Result<()> {
    let directory = Directory::new()?;
    let model = directory.0.join("model");
    let root = directory.0.join("profiles");
    fs::create_dir_all(&model)?;
    let mut registry = Registry::open(Some(&root))?;
    registry.register(record("local-model", model.to_str().unwrap()))?;
    fs::remove_dir(&model)?;
    let reopened = Registry::open(Some(&root))?;
    assert_eq!(reopened.list().len(), 1);
    assert_eq!(
        reopened.get("local-model").unwrap().source.model,
        model.to_str().unwrap()
    );
    assert!(reopened.selection("local-model").is_err());

    let mut disposable = Registry::open(None)?;
    disposable.register(record("owner/repo/sub/model.gguf", "owner/repo/sub/model.gguf"))?;
    assert_eq!(disposable.list().len(), 1);
    assert!(
        disposable
            .selection("owner/repo/sub/model.gguf")?
            .profile_directory
            .is_none()
    );
    assert!(Registry::open(None)?.list().is_empty());
    assert_eq!(Registry::open(Some(&root))?.list(), reopened.list());
    Ok(())
}

#[test]
fn registry_rejects_invalid_ids_duplicate_records_and_checkpoint_writes() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    for id in [
        String::new(),
        " ".into(),
        "with\nnewline".into(),
        "with\u{007f}control".into(),
        "x".repeat(configuration::MAX_MODEL_ID_BYTES + 1),
        "é".repeat(configuration::MAX_MODEL_ID_BYTES / 2 + 1),
    ] {
        assert!(registry.register(record(&id, "owner/repo")).is_err());
    }
    assert!(registry.list().is_empty());
    assert!(!root.exists());
    let source = directory.0.join("checkpoint");
    fs::create_dir_all(&source)?;
    let mut inside = Registry::open(Some(&source.join("profiles")))?;
    assert!(inside.register(record("local", source.to_str().unwrap())).is_err());
    assert!(!source.join("profiles").exists());

    registry.register(record("duplicate", "owner/repo"))?;
    let model = registry.list()[0].clone();
    let duplicated = Stored {
        format: MODEL_FORMAT.into(),
        records: vec![model.clone(), model.clone()],
        retained: Vec::new(),
    };
    fs::write(root.join(MODEL_FILE), serde_json::to_string(&duplicated)?)?;
    assert!(Registry::open(Some(&root)).is_err());
    let mut unfrozen = model;
    unfrozen.source.revision = None;
    fs::write(
        root.join(MODEL_FILE),
        serde_json::to_string(&Stored {
            format: MODEL_FORMAT.into(),
            records: vec![unfrozen],
            retained: Vec::new(),
        })?,
    )?;
    assert!(Registry::open(Some(&root)).is_err());
    Ok(())
}

fn selected(root: Option<&Path>, source: SourceRequest) -> Result<Selection> {
    Selection::resolve(root, &source)
}

#[test]
fn shared_library_keeps_exact_file_binding_without_owning_cached_files() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let cache = directory.0.join("shared-hf-cache");
    fs::create_dir_all(&cache)?;
    fs::write(cache.join("shared-file"), b"keep")?;
    let mut registry = Registry::open(Some(&root))?;
    let mut source = record("unused", "owner/repo").source;
    source.revision = Some("pinned-commit".into());
    source.cache_dir = Some(cache.clone());
    let selection = selected(Some(&root), source)?;
    let library = LibrarySource {
        kind: LibraryKind::File,
        file: Some("small.gguf".into()),
        files: vec![LibraryFile {
            path: "small.gguf".into(),
            bytes: 4,
        }]
        .into_boxed_slice(),
        entrypoint: "small.gguf".into(),
        requested_revision: "main".into(),
    };
    registry.begin_library("small", selection, "download", library.clone(), true)?;
    assert!(registry.get("small").unwrap().owned_cache.is_none());
    assert!(!root.join("owner/repo").join("settings.json").exists());
    assert!(
        registry
            .validate_request("small", &registry.get("small").unwrap().source)
            .is_err()
    );
    let reopened = Registry::open(Some(&root))?;
    assert_eq!(reopened.get("small").unwrap().library.as_ref(), Some(&library));
    assert_eq!(
        reopened.get("small").unwrap().source.revision.as_deref(),
        Some("pinned-commit")
    );
    assert_eq!(
        reopened.get("small").unwrap().acquisition.as_ref().unwrap().phase,
        AcquisitionPhase::Interrupted
    );
    // Shared cache entries never gain the Clumsy-owned file deletion operation.
    assert!(registry.begin_remove("small").is_err());
    assert!(cache.join("shared-file").is_file());
    Ok(())
}

#[test]
fn library_binding_rejects_local_source_rebind_at_commit() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let first = directory.0.join("first");
    let second = directory.0.join("second");
    fs::create_dir_all(&first)?;
    fs::create_dir_all(&second)?;
    let mut registry = Registry::open(Some(&root))?;
    // Both selections precede the first registration, as two async Add handlers can.
    let first_selection = selected(Some(&root), record("unused", first.to_str().unwrap()).source)?;
    let stale_second = selected(Some(&root), record("unused", second.to_str().unwrap()).source)?;
    let library = LibrarySource {
        kind: LibraryKind::Directory,
        file: None,
        files: Box::default(),
        entrypoint: Box::default(),
        requested_revision: "main".into(),
    };
    registry.begin_library("shared", first_selection.clone(), "first", library.clone(), false)?;
    let before = registry.get("shared").unwrap().clone();
    assert!(
        registry
            .begin_library("shared", stale_second, "second", library.clone(), false)
            .is_err()
    );
    assert_eq!(registry.get("shared"), Some(&before));
    assert_eq!(Registry::open(Some(&root))?.get("shared"), Some(&before));
    let retried = registry.begin_library("shared", first_selection, "retry", library.clone(), false)?;
    assert_eq!(retried.request()?, before.source);
    assert_eq!(registry.get("shared").unwrap().library.as_ref(), Some(&library));
    Ok(())
}

#[test]
fn library_binding_rejects_pinned_remote_source_rebind_at_commit() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let mut source = record("unused", "owner/repo").source;
    source.revision = Some("first-commit".into());
    source.subfolder = Some("component".into());
    source.cache_dir = Some(directory.0.join("shared-cache"));
    let library = LibrarySource {
        kind: LibraryKind::Model,
        file: None,
        files: vec![LibraryFile {
            path: "component/model.safetensors".into(),
            bytes: 4,
        }]
        .into_boxed_slice(),
        entrypoint: "component".into(),
        requested_revision: "main".into(),
    };
    for (alias, change) in ["repository", "revision", "subfolder"].into_iter().enumerate() {
        let id = format!("remote-{alias}");
        let first = selected(Some(&root), source.clone())?;
        let mut competing = source.clone();
        match change {
            "repository" => competing.model = "other/repo".into(),
            "revision" => competing.revision = Some("other-commit".into()),
            _ => competing.subfolder = Some("other-component".into()),
        }
        let stale_second = selected(Some(&root), competing)?;
        registry.begin_library(&id, first.clone(), "first", library.clone(), true)?;
        let before = registry.get(&id).unwrap().clone();
        assert!(
            registry
                .begin_library(&id, stale_second, "second", library.clone(), true)
                .is_err(),
            "rebound {change}"
        );
        assert_eq!(registry.get(&id), Some(&before));
        let retry = registry.begin_library(&id, first, "retry", library.clone(), true)?;
        assert_eq!(retry.request()?, before.source);
        assert_eq!(registry.get(&id).unwrap().library.as_ref(), Some(&library));
    }
    Ok(())
}

fn acquire(registry: &mut Registry, id: &str, model: &str, attempt: &str) -> Result<Selection> {
    let selection = selected(registry.root.as_deref(), record(id, model).source)?;
    registry.begin_acquisition(id, selection, attempt)
}

#[test]
fn managed_acquisition_reuses_ownership_and_reopens_running_as_interrupted() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let selection = acquire(&mut registry, "alias", "owner/repo/model-00002-of-00002.gguf", "first")?;
    let cache = selection.cache_dir.as_ref().unwrap();
    assert!(cache.is_dir());
    assert!(cache.parent().unwrap().join("owner.json").is_file());
    let first = registry.get("alias").unwrap().clone();
    assert!(first.owned_cache.is_some());
    assert_eq!(first.acquisition.as_ref().unwrap().phase, AcquisitionPhase::Running);
    let reopened = Registry::open(Some(&root))?;
    assert_eq!(
        reopened.get("alias").unwrap().acquisition.as_ref().unwrap().phase,
        AcquisitionPhase::Interrupted
    );
    let mut complete = first.clone();
    complete.source.revision = Some("immutable-commit".into());
    complete.prepared = Some(serde_json::from_value(json!({"files":["first","second"],"tensors":2}))?);
    complete.acquisition.as_mut().unwrap().phase = AcquisitionPhase::Succeeded;
    registry.register(complete)?;
    let retry = registry.selection("alias")?;
    let retry = registry.begin_acquisition("alias", retry, "second")?;
    assert_eq!(retry.cache_dir.as_ref(), Some(cache));
    assert_eq!(retry.revision(), "immutable-commit");
    let retried = registry.get("alias").unwrap();
    assert_eq!(retried.owned_cache, first.owned_cache);
    assert!(retried.prepared.is_none());
    assert_eq!(retried.acquisition.as_ref().unwrap().id.as_ref(), "second");
    assert_eq!(fs::read_dir(root.join(MANAGED_DIRECTORY))?.count(), 1);
    Ok(())
}

#[test]
fn managed_storage_never_adopts_external_local_or_explicit_caches() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let local = directory.0.join("local-model");
    let shared = directory.0.join("shared-cache");
    fs::create_dir_all(&local)?;
    fs::create_dir_all(&shared)?;
    fs::write(shared.join("keep"), b"external")?;
    let mut registry = Registry::open(Some(&root))?;
    registry.register(record("existing", "owner/existing"))?;
    acquire(&mut registry, "existing", "owner/existing", "existing")?;
    acquire(&mut registry, "local", local.to_str().unwrap(), "local")?;
    let mut source = record("explicit", "owner/explicit").source;
    source.cache_dir = Some(shared.clone());
    registry.begin_acquisition("explicit", selected(Some(&root), source)?, "explicit")?;
    for id in ["existing", "local", "explicit"] {
        assert!(registry.get(id).unwrap().owned_cache.is_none());
        assert!(registry.begin_remove(id).is_err());
    }
    assert!(!root.join(MANAGED_DIRECTORY).exists());
    assert_eq!(fs::read(shared.join("keep"))?, b"external");
    let mut ephemeral = Registry::open(None)?;
    acquire(&mut ephemeral, "disposable", "owner/repo", "disposable")?;
    assert!(ephemeral.get("disposable").unwrap().owned_cache.is_none());
    assert!(ephemeral.get("disposable").unwrap().source.cache_dir.is_none());
    Ok(())
}

#[test]
fn successful_native_load_clears_obsolete_acquisition_failures() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let selection = acquire(&mut registry, "alias", "owner/repo", "first")?;
    let source = selection.request()?;
    for phase in [
        AcquisitionPhase::Running,
        AcquisitionPhase::Interrupted,
        AcquisitionPhase::Failed,
        AcquisitionPhase::Cancelled,
        AcquisitionPhase::Succeeded,
    ] {
        let mut record = registry.get("alias").unwrap().clone();
        record.acquisition = Some(Acquisition {
            id: "attempt".into(),
            phase,
            resolved_revision: None,
            error: None,
        });
        registry.register(record)?;
        registry.finish_load("alias", source.clone(), None, false, json!({"chat":true}))?;
        assert_eq!(
            registry.get("alias").unwrap().acquisition.is_some(),
            phase == AcquisitionPhase::Succeeded
        );
        assert!(registry.get("alias").unwrap().owned_cache.is_some());
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn local_subfolders_cannot_reference_managed_storage() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let external = directory.0.join("external-view");
    fs::create_dir_all(external.join("ordinary"))?;
    let mut registry = Registry::open(Some(&root))?;
    let selection = acquire(&mut registry, "owned", "owner/repo", "owned")?;
    let snapshot = selection.cache_dir.unwrap().join("snapshot");
    fs::create_dir(&snapshot)?;
    fs::write(snapshot.join("weights"), b"keep")?;
    std::os::unix::fs::symlink(&snapshot, external.join("nested"))?;
    std::os::unix::fs::symlink(external.join("ordinary"), external.join("ordinary-link"))?;

    let profile = root.join("external-view");
    for subfolder in ["nested", "nested/missing"] {
        let mut local = record("local-view", external.to_str().unwrap());
        local.source.subfolder = Some(subfolder.into());
        let error = registry.validate_request(&local.id, &local.source).unwrap_err();
        assert!(error.to_string().contains("unregistered managed storage"));
        let selection = Selection::resolve(Some(&root), &local.source)?;
        assert!(
            registry
                .begin_acquisition(&local.id, selection, "local-attempt")
                .is_err()
        );
        assert!(registry.register(local).is_err());
        assert_eq!(registry.list().len(), 1);
        assert!(!profile.exists(), "rejected sources must not publish hints");
        assert_eq!(fs::read(snapshot.join("weights"))?, b"keep");
    }

    fs::create_dir(&profile)?;
    fs::write(
        profile.join("settings.json"),
        json!({"format":FORMAT,"source":{
            "kind":"local","id":external,"revision":"main","subfolder":"nested"
        }})
        .to_string(),
    )?;
    let mut source = record("local-view", external.to_str().unwrap()).source;
    assert!(
        registry.validate_request("local-view", &source).is_err(),
        "inherited subfolders use the same storage boundary"
    );
    for subfolder in ["", "ordinary", "ordinary-link"] {
        source.subfolder = Some(subfolder.into());
        let captured = registry.validate_request("local-view", &source)?;
        assert_eq!(captured.model, source.model);
        assert_eq!(captured.subfolder, source.subfolder);
    }
    assert_eq!(Registry::open(Some(&root))?.list().len(), 1);
    Ok(())
}

#[test]
fn owned_binding_checks_precede_hints_and_shared_aliases_protect_files() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let selection = acquire(&mut registry, "first", "owner/repo", "first")?;
    let cache = selection.cache_dir.clone().unwrap();
    fs::write(cache.join("first.gguf"), b"first")?;
    fs::write(cache.join("second.gguf"), b"second")?;
    fs::write(cache.join("partial.incomplete"), b"partial")?;
    let source = record("first", "owner/repo").source;
    assert_eq!(
        registry.validate_request("first", &source)?.cache_dir,
        Some(cache.clone())
    );
    assert!(acquire(&mut registry, "first", "owner/rebound", "rebound").is_err());
    assert!(!root.join("owner/rebound/catalog.json").exists());
    let mut changed = source.clone();
    changed.cache_dir = Some(directory.0.join("another-cache"));
    assert!(registry.validate_request("first", &changed).is_err());
    registry.record_loaded("second", &selection, None, None, false, json!({"chat":true}))?;
    assert_eq!(
        registry.get("first").unwrap().owned_cache,
        registry.get("second").unwrap().owned_cache
    );
    assert!(matches!(registry.begin_remove("first")?, RemovePlan::AliasRemoved));
    assert!(cache.join("first.gguf").is_file());
    assert!(registry.get("first").is_none());
    let RemovePlan::Cache(removal) = registry.begin_remove("second")? else {
        panic!("last reference")
    };
    assert!(registry.get("second").unwrap().owned_cache.as_ref().unwrap().removing);
    assert!(registry.selection("second").is_err());
    assert!(registry.validate_request("second", &source).is_err());
    assert!(registry.finish_remove("second").is_err());
    removal.remove_files()?;
    registry.finish_remove("second")?;
    assert!(registry.list().is_empty());
    assert!(!cache.parent().unwrap().exists());
    assert!(
        root.join("owner/repo/catalog.json").is_file(),
        "source preferences are preserved"
    );
    assert!(
        registry
            .begin_acquisition("first", selection, "obsolete-retry")
            .is_err()
    );
    assert!(
        !cache.parent().unwrap().exists(),
        "an old retry must not recreate removed storage"
    );
    Ok(())
}

#[test]
fn managed_allocation_and_removal_preserve_write_ordering() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    fs::create_dir_all(&root)?;
    let temporary = root.join(MODEL_FILE).with_extension("json.tmp");
    fs::write(&temporary, b"stale write")?;
    let mut registry = Registry::open(Some(&root))?;
    assert!(acquire(&mut registry, "alias", "owner/repo", "failed-write").is_err());
    assert!(registry.list().is_empty());
    assert_eq!(
        fs::read_dir(root.join(MANAGED_DIRECTORY))?.count(),
        0,
        "unused allocation rolls back"
    );
    fs::remove_file(&temporary)?;
    let selection = acquire(&mut registry, "alias", "owner/repo", "working")?;
    let cache = selection.cache_dir.unwrap();
    fs::write(cache.join("payload"), b"weights")?;
    fs::write(&temporary, b"stale write")?;
    assert!(registry.begin_remove("alias").is_err());
    assert!(!registry.get("alias").unwrap().owned_cache.as_ref().unwrap().removing);
    assert_eq!(fs::read(cache.join("payload"))?, b"weights");
    fs::remove_file(&temporary)?;
    let RemovePlan::Cache(removal) = registry.begin_remove("alias")? else {
        panic!("cache")
    };
    removal.remove_files()?;
    fs::write(&temporary, b"stale final write")?;
    assert!(registry.finish_remove("alias").is_err());
    assert!(registry.get("alias").unwrap().owned_cache.as_ref().unwrap().removing);
    fs::remove_file(&temporary)?;
    let mut reopened = Registry::open(Some(&root))?;
    let RemovePlan::Cache(retry) = reopened.begin_remove("alias")? else {
        panic!("tombstone")
    };
    retry.remove_files()?;
    reopened.finish_remove("alias")?;
    assert!(Registry::open(Some(&root))?.list().is_empty());
    Ok(())
}

#[test]
fn removal_requires_a_marker_or_an_already_empty_persisted_tombstone() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let selection = acquire(&mut registry, "alias", "owner/repo", "marker")?;
    let cache = selection.cache_dir.unwrap();
    let leaf = cache.parent().unwrap();
    let marker = leaf.join("owner.json");
    let original = fs::read(&marker)?;
    fs::write(cache.join("payload"), b"keep")?;
    fs::remove_file(&marker)?;
    assert!(registry.begin_remove("alias").is_err());
    assert_eq!(fs::read(cache.join("payload"))?, b"keep");
    fs::write(&marker, &original)?;
    let RemovePlan::Cache(removal) = registry.begin_remove("alias")? else {
        panic!("cache")
    };
    fs::remove_file(&marker)?;
    assert!(
        removal.remove_files().is_err(),
        "tombstones cannot delete unmarked payload"
    );
    fs::write(&marker, &original)?;
    fs::remove_dir_all(&cache)?;
    fs::remove_file(marker)?; // Crash after payload and marker cleanup, before empty-leaf removal.
    let mut reopened = Registry::open(Some(&root))?;
    let RemovePlan::Cache(retry) = reopened.begin_remove("alias")? else {
        panic!("tombstone")
    };
    retry.remove_files()?;
    reopened.finish_remove("alias")?;
    assert!(!leaf.exists());
    Ok(())
}

#[test]
fn ownership_cannot_be_forged_lost_or_restored_after_removal() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    acquire(&mut registry, "owned", "owner/repo", "owned")?;
    let owned = registry.get("owned").unwrap().clone();
    let mut lost = owned.clone();
    lost.owned_cache = None;
    assert!(registry.register(lost).is_err());
    registry.register(record("external", "owner/external"))?;
    let mut adoption = owned.clone();
    adoption.id = "external".into();
    assert!(registry.register(adoption).is_err());
    let mut forged = owned.clone();
    forged.id = "forged".into();
    forged.source.model = "owner/another".into();
    assert!(registry.register(forged).is_err());
    let mut caller = record("caller", "owner/repo");
    caller.source.cache_dir = owned.source.cache_dir.clone();
    assert!(registry.register(caller).is_err());
    let RemovePlan::Cache(removal) = registry.begin_remove("owned")? else {
        panic!("cache")
    };
    assert!(
        registry.register(owned.clone()).is_err(),
        "removal cannot be reversed by late publication"
    );
    removal.remove_files()?;
    registry.finish_remove("owned")?;
    assert!(registry.register(owned).is_err());
    Ok(())
}

#[cfg(unix)]
#[test]
fn managed_directory_symlinks_never_authorize_outside_deletion() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let outside = directory.0.join("outside");
    fs::create_dir_all(&outside)?;
    fs::write(outside.join("keep"), b"outside")?;
    let mut registry = Registry::open(Some(&root))?;
    let selection = acquire(&mut registry, "alias", "owner/repo", "symlink")?;
    let cache = selection.cache_dir.unwrap();
    let leaf = cache.parent().unwrap();
    let parked = root.join("parked");
    fs::rename(leaf, &parked)?;
    std::os::unix::fs::symlink(&outside, leaf)?;
    assert!(registry.begin_remove("alias").is_err());
    fs::remove_file(leaf)?;
    fs::rename(&parked, leaf)?;
    // Child links are removed as links, without touching an external target.
    std::os::unix::fs::symlink(&outside, cache.join("linked"))?;
    let RemovePlan::Cache(removal) = registry.begin_remove("alias")? else {
        panic!("cache")
    };
    removal.remove_files()?;
    registry.finish_remove("alias")?;
    assert_eq!(fs::read(outside.join("keep"))?, b"outside");
    let managed = root.join(MANAGED_DIRECTORY);
    fs::remove_dir(managed.clone())?;
    std::os::unix::fs::symlink(&outside, &managed)?;
    assert!(acquire(&mut registry, "other", "owner/other", "other").is_err());
    assert_eq!(fs::read(outside.join("keep"))?, b"outside");
    Ok(())
}

#[test]
fn an_adapted_model_registers_beside_its_base_and_reopens_with_its_adapter() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let base = record("owner/repo", "owner/repo").source;
    let mut adapted = base.clone();
    adapted.adapter = Some("someone/adapter".into());
    let id = selected(Some(&root), adapted.clone())?.default_id();
    assert_eq!(id, "owner/repo+someone/adapter");
    registry.finish_load("owner/repo", base, None, false, json!({"chat":true}))?;
    registry.finish_load(&id, adapted, None, false, json!({"chat":true}))?;

    let reopened = Registry::open(Some(&root))?;
    assert_eq!(reopened.list(), registry.list());
    assert_eq!(reopened.get("owner/repo").unwrap().source.adapter, None);
    let source = reopened.selection(&id)?.request()?;
    assert_eq!(source.model, "owner/repo");
    assert_eq!(source.adapter.as_deref(), Some("someone/adapter"));
    assert_eq!(source.adapter_revision.as_deref(), Some("main"));

    let stored = fs::read_to_string(root.join(MODEL_FILE))?;
    let unpinned = stored.replace(r#""adapter_revision": "main""#, r#""adapter_revision": null"#);
    assert_ne!(unpinned, stored);
    fs::write(root.join(MODEL_FILE), unpinned)?;
    let error = Registry::open(Some(&root))
        .err()
        .expect("an adapter without its revision");
    assert!(error.to_string().contains("captured together"), "{error:#}");
    Ok(())
}

#[test]
fn a_loaded_hub_adapter_is_registered_at_the_commit_it_resolved() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let id = "owner/repo+someone/adapter";
    let mut requested = record("unused", "owner/repo").source;
    requested.adapter = Some("someone/adapter".into());
    // What a finished download records: its attempt, with the commit it resolved.
    let downloaded = |registry: &mut Registry, commit: Option<&str>| {
        let mut record = registry.get(id).unwrap().clone();
        if let Some(commit) = commit {
            record.source.adapter_revision = Some(commit.into());
        }
        record.acquisition = Some(Acquisition {
            id: "attempt".into(),
            phase: AcquisitionPhase::Succeeded,
            resolved_revision: None,
            error: None,
        });
        registry.register(record)
    };
    let loaded = |registry: &mut Registry, source: SourceRequest, commit: Option<&str>| {
        registry.finish_load(id, source, commit.map(str::to_owned), false, json!({"chat":true}))
    };
    let pinned = |registry: &Registry| registry.get(id).unwrap().source.adapter_revision.clone();

    // A load of the branch pins the commit it resolved. Download results stay
    // with the exact source they were recorded for: a finished attempt on a
    // record still at its branch does not describe that commit.
    let selection = selected(Some(&root), requested.clone())?;
    let branch = registry.begin_acquisition(id, selection, "attempt")?.request()?;
    assert_eq!(branch.adapter_revision.as_deref(), Some("main"));
    downloaded(&mut registry, None)?;
    loaded(&mut registry, branch.clone(), Some("89abcdef"))?;
    assert_eq!(pinned(&registry).as_deref(), Some("89abcdef"));
    assert!(registry.get(id).unwrap().acquisition.is_none());
    assert!(registry.get(id).unwrap().owned_cache.is_some());

    // A finished download pins its commit. Loading the branch at that commit
    // keeps the download with the record.
    downloaded(&mut registry, Some("0123abcd"))?;
    loaded(&mut registry, branch.clone(), Some("0123abcd"))?;
    assert_eq!(pinned(&registry).as_deref(), Some("0123abcd"));
    assert!(registry.get(id).unwrap().acquisition.is_some());

    // Reloading the ID asks for the pinned commit and changes nothing.
    let before = registry.get(id).unwrap().clone();
    let reloaded = registry.selection(id)?.request()?;
    assert_eq!(reloaded.adapter_revision.as_deref(), Some("0123abcd"));
    loaded(&mut registry, reloaded, Some("0123abcd"))?;
    assert_eq!(registry.get(id), Some(&before));
    let reopened = Registry::open(Some(&root))?;
    assert_eq!(reopened.list(), registry.list());

    // Loading the branch again under the same ID follows it; the files that
    // were downloaded are no longer the ones this record names.
    loaded(&mut registry, branch.clone(), Some("4567ef01"))?;
    assert_eq!(pinned(&registry).as_deref(), Some("4567ef01"));
    assert!(registry.get(id).unwrap().acquisition.is_none());

    // An adapter that resolves no commit keeps the revision it was given; a
    // commit means nothing for a source without an adapter.
    loaded(&mut registry, branch, None)?;
    assert_eq!(pinned(&registry).as_deref(), Some("main"));
    registry.finish_load(
        "owner/repo",
        record("unused", "owner/repo").source,
        Some("0123abcd".into()),
        false,
        json!({"chat":true}),
    )?;
    assert_eq!(registry.get("owner/repo").unwrap().source.adapter_revision, None);
    Ok(())
}

#[test]
fn an_adapted_model_joins_the_managed_cache_of_its_base() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let cache = acquire(&mut registry, "owner/repo", "owner/repo", "base")?
        .cache_dir
        .unwrap();
    let adapted = |adapter: &str| {
        let mut source = record("unused", "owner/repo").source;
        source.adapter = Some(adapter.into());
        source
    };

    // A load and a download of the adapted source both find the base's files.
    let loaded = registry.validate_request("owner/repo+someone/first", &adapted("someone/first"))?;
    assert_eq!(loaded.cache_dir.as_ref(), Some(&cache));
    registry.finish_load("owner/repo+someone/first", loaded, None, false, json!({"chat":true}))?;
    let selection = selected(Some(&root), adapted("someone/second"))?;
    let downloaded = registry.begin_acquisition("owner/repo+someone/second", selection, "second")?;
    assert_eq!(downloaded.cache_dir.as_ref(), Some(&cache));
    let owned = registry.get("owner/repo").unwrap().owned_cache.clone();
    assert!(owned.is_some());
    for id in ["owner/repo+someone/first", "owner/repo+someone/second"] {
        assert_eq!(registry.get(id).unwrap().owned_cache, owned, "{id}");
    }
    assert_eq!(fs::read_dir(root.join(MANAGED_DIRECTORY))?.count(), 1);

    // An explicit cache is kept, and another model does not join this one.
    let external = directory.0.join("external-cache");
    let mut explicit = adapted("someone/third");
    explicit.cache_dir = Some(external.clone());
    assert_eq!(
        registry
            .validate_request("owner/repo+someone/third", &explicit)?
            .cache_dir,
        Some(external)
    );
    let mut other = record("unused", "owner/other").source;
    other.adapter = Some("someone/first".into());
    assert_eq!(
        registry
            .validate_request("owner/other+someone/first", &other)?
            .cache_dir,
        None
    );

    // Every reference counts: the files go with the last one, base or adapted.
    assert!(matches!(registry.begin_remove("owner/repo")?, RemovePlan::AliasRemoved));
    assert!(matches!(
        registry.begin_remove("owner/repo+someone/second")?,
        RemovePlan::AliasRemoved
    ));
    assert!(cache.is_dir());
    // With the base's own record gone, a later adapter still finds the files.
    assert_eq!(
        registry
            .validate_request("owner/repo+someone/fourth", &adapted("someone/fourth"))?
            .cache_dir
            .as_ref(),
        Some(&cache)
    );
    let RemovePlan::Cache(removal) = registry.begin_remove("owner/repo+someone/first")? else {
        panic!("last reference")
    };
    // A cache that is being removed is not joined.
    assert_eq!(
        registry
            .validate_request("owner/repo+someone/fourth", &adapted("someone/fourth"))?
            .cache_dir,
        None
    );
    removal.remove_files()?;
    registry.finish_remove("owner/repo+someone/first")?;
    assert!(registry.list().is_empty());
    Ok(())
}

#[test]
fn a_finished_adapted_load_registers_the_cache_it_read() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let mut adapted = record("unused", "owner/repo").source;
    adapted.adapter = Some("someone/adapter".into());
    let id = "owner/repo+someone/adapter";
    // The load is validated while the base has no allocation, and the base is
    // acquired before the load finishes.
    let adapted = selected(Some(&root), adapted)?;
    assert_eq!(registry.validate_load(id, &adapted)?.cache_dir, None);
    acquire(&mut registry, "owner/repo", "owner/repo", "base")?;
    registry.record_loaded(id, &adapted, None, None, false, json!({"chat":true}))?;
    let loaded = registry.get(id).unwrap();
    assert_eq!((&loaded.source.cache_dir, &loaded.owned_cache), (&None, &None));
    // The base's files are its own: this record is no reference to them.
    assert!(matches!(registry.begin_remove("owner/repo")?, RemovePlan::Cache(_)));
    Ok(())
}

#[test]
fn local_adapters_cannot_reference_managed_storage() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let mut registry = Registry::open(Some(&root))?;
    let selection = acquire(&mut registry, "owned", "owner/repo", "owned")?;
    let inside = selection.cache_dir.unwrap().join("adapter");
    let outside = directory.0.join("adapter");
    fs::create_dir(&inside)?;
    fs::create_dir(&outside)?;
    let mut external = record("external", "other/repo").source;
    external.adapter = Some(inside.to_str().unwrap().into());
    let error = registry.validate_request("external", &external).unwrap_err();
    assert!(error.to_string().contains("unregistered managed storage"), "{error:#}");
    external.adapter = Some(outside.to_str().unwrap().into());
    let accepted = registry.validate_request("external", &external)?;
    assert_eq!(accepted.adapter.as_deref().map(Path::new), Some(&*outside));
    Ok(())
}
