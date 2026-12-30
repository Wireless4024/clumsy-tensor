use super::*;

use crate::server::fixture::Directory;
fn profile_key(id: &str) -> Result<PathBuf> {
    super::profile_key(&Location::parse(id, Default::default())?)
}

#[test]
fn explicit_hub_origins_survive_profile_edits_and_registry_replay() -> Result<()> {
    let root = Directory::new()?;
    let profiles = root.0.join("profiles");
    let directory = profiles.join("src/server");
    fs::create_dir_all(&directory)?;
    let path = directory.join("settings.json");
    fs::write(
        &path,
        json!({"format":FORMAT,"source":{"kind":"hub", "id":"unused/model", "revision":"saved", "subfolder":"nested"}})
            .to_string(),
    )?;
    let request = serde_json::from_value(
        json!({"model":"https://hf.co/src/server", "adapter":"https://hf.co/src/server/tree/trained", "offline":true}),
    )?;
    let profile = Profile::resolve_with_environment(Some(&profiles), &request, None, DeviceSelector::Cpu)?;
    let selection = &profile.selection;
    assert_eq!(profile.directory(), Some(directory.as_path()));
    assert_eq!(selection.revision(), "saved");
    assert_eq!(selection.subfolder(), "nested");
    assert_eq!(profile.snapshot()["requested"]["settings"]["source"]["kind"], "hub");
    assert!(Selection::resolve(None, &self::request(Path::new("src/server")))?.is_local());
    let mut registry = models::Registry::open(Some(&profiles))?;
    fs::write(path, "{")?;
    registry.validate_load("alias", selection)?;
    let started = registry.begin_acquisition("alias", selection.clone(), "attempt")?;
    assert!(started.cache_dir.is_some());
    let reopened = models::Registry::open(Some(&profiles))?.selection("alias")?;
    for selected in [started, reopened] {
        assert!(matches!(
            selected.checkpoint(LoadProgress::default()).origin(),
            Origin::Hub { .. }
        ));
        assert!(matches!(
            selected.adapter.as_ref().unwrap().origin(),
            Origin::Hub { .. }
        ));
        assert_eq!(selected.revision(), "saved");
        assert_eq!(selected.adapter_revision(), Some("trained"));
        assert_eq!(selected.request()?.model, "src/server");
    }
    Ok(())
}

#[test]
fn rechecking_a_missing_local_model_never_redirects_it() -> Result<()> {
    let root = Directory::new()?;
    let model = root.0.join("model");
    fs::create_dir(&model)?;
    let selection = Selection::resolve(None, &request(&model))?;
    let registry = models::Registry::open(None)?;
    registry.validate_load("local", &selection)?;
    fs::remove_dir(&model)?;
    assert!(registry.validate_load("local", &selection).is_err());
    Ok(())
}

fn request(model: &Path) -> SourceRequest {
    serde_json::from_value(json!({"model":model})).unwrap()
}

#[test]
fn copied_urls_share_canonical_profiles_and_override_only_inherited_selectors() -> Result<()> {
    let root = Directory::new()?;
    let profiles = root.0.join("profiles");
    fs::create_dir_all(profiles.join("org/repo"))?;
    fs::write(
        profiles.join("org/repo/settings.json"),
        json!({"format":FORMAT,
        "source":{"kind":"hub","id":"old/repo","revision":"saved","subfolder":"saved-folder"}})
        .to_string(),
    )?;
    let input: SourceRequest = serde_json::from_value(json!({
        "model":"https://huggingface.co/org/repo/tree/release/encoder/"}))?;
    let selected = Selection::resolve(Some(&profiles), &input)?;
    assert_eq!(selected.model.identifier(), "org/repo");
    assert_eq!(selected.revision(), "release");
    assert_eq!(selected.subfolder(), "encoder");
    assert_eq!(selected.profile_directory, Some(profiles.join("org/repo")));
    let mut conflict = input;
    conflict.revision = Some("main".into());
    assert!(Selection::resolve(Some(&profiles), &conflict).is_err());
    let exact = Selection::resolve(
        Some(&profiles),
        &serde_json::from_value(json!({
        "model":"https://huggingface.co/org/repo/resolve/v1/weights/Q4.gguf?download=true"}))?,
    )?;
    assert_eq!(exact.model.identifier(), "org/repo/weights/Q4.gguf");
    assert_eq!(exact.revision(), "v1");
    assert_eq!(exact.subfolder(), "");
    assert_eq!(exact.profile_directory, Some(profiles.join("org/repo/weights/Q4.gguf")));
    Ok(())
}

#[test]
fn adapter_url_folders_select_the_peft_factor_file_and_keep_their_revision() -> Result<()> {
    for (url, expected) in [
        (
            "https://huggingface.co/org/adapter/tree/trained/checkpoint-500",
            "org/adapter/checkpoint-500/adapter_model.safetensors",
        ),
        (
            "https://huggingface.co/org/adapter/blob/trained/custom.safetensors",
            "org/adapter/custom.safetensors",
        ),
        ("https://huggingface.co/org/adapter/tree/trained", "org/adapter"),
    ] {
        let selected = Selection::resolve(
            None,
            &serde_json::from_value(json!({"model":"base/model", "adapter":url}))?,
        )?;
        assert_eq!(selected.adapter_id().as_deref(), Some(expected));
        assert_eq!(selected.adapter_revision(), Some("trained"));
        assert_eq!(selected.request()?.adapter.as_deref(), Some(expected));
        assert!(
            Selection::resolve(
                None,
                &serde_json::from_value(json!({"model":"base/model", "adapter":url,"adapter_revision":"main"}))?
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn source_hints_share_basename_without_creating_deployment_preferences() -> Result<()> {
    let root = Directory::new()?;
    let first = root.0.join("left/shared");
    let second = root.0.join("right/shared");
    fs::create_dir_all(&first)?;
    fs::create_dir_all(&second)?;
    let profiles = root.0.join("profiles");
    assert!(discover(Some(&profiles))?.is_empty());
    assert!(!profiles.exists());
    let selected = Selection::resolve(Some(&profiles), &request(&first))?;
    assert!(!profiles.exists(), "resolution is read-only");
    selected.remember()?;
    Selection::resolve(Some(&profiles), &request(&second))?.remember()?;
    Selection::resolve(
        Some(&profiles),
        &serde_json::from_value(json!({"model":"shared/repository"}))?,
    )?
    .remember()?;
    fs::create_dir_all(profiles.join("broken"))?;
    fs::write(profiles.join("broken/settings.json"), "{")?;
    fs::remove_dir(&first)?;
    let rows = discover(Some(&profiles))?;
    assert_eq!(rows.len(), 3, "local parent and Hub child must both be discovered");
    let shared = rows.iter().find(|row| row["profile_key"] == "shared").unwrap();
    assert_eq!(shared["sources"].as_array().unwrap().len(), 2);
    assert_eq!(shared["sources"][0]["location_available"], false);
    assert_eq!(shared["sources"][1]["source"]["id"], second.to_str().unwrap());
    assert_eq!(shared["sources"][1]["availability"], "unchecked");
    for name in ["settings.json", "placement.json", GENERATION] {
        assert!(!profiles.join("shared").join(name).exists());
    }
    assert!(
        !rows.iter().find(|row| row["profile_key"] == "broken").unwrap()["errors"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert!(Selection::resolve(Some(&second.join("profiles")), &request(&second)).is_err());
    Ok(())
}

#[test]
fn preparation_inherits_only_source_preferences_and_keeps_explicit_source() -> Result<()> {
    let root = Directory::new()?;
    let model = root.0.join("model");
    let profiles = root.0.join("profiles");
    fs::create_dir_all(&model)?;
    fs::create_dir_all(profiles.join("model"))?;
    let path = profiles.join("model/settings.json");
    let settings = json!({"format":FORMAT,"source":{"kind":"local","id":"/stale/model", "revision":"saved","subfolder":"nested"},
        "device":"not-a-device","kv_format":"turboquant:0:4","lanes":-1,"max_seq_len":"invalid"});
    fs::write(&path, settings.to_string())?;
    // Invalid numerical preferences and environment placement do not gate acquisition.
    fs::write(profiles.join("model/placement.json"), "{")?;
    let selected = Selection::resolve(Some(&profiles), &request(&model))?;
    assert_eq!(selected.model.identifier(), model.to_str().unwrap());
    assert_eq!(selected.revision(), "saved");
    assert_eq!(selected.subfolder(), "nested");
    assert!(
        Settings::read(&path).is_err(),
        "deployment loading must still reject invalid settings"
    );
    let explicit: SourceRequest = serde_json::from_value(json!({"model":model,"revision":"new","subfolder":""}))?;
    let explicit = Selection::resolve(Some(&profiles), &explicit)?;
    assert_eq!(explicit.revision(), "new");
    assert_eq!(explicit.subfolder(), "");
    assert_eq!(serde_json::from_slice::<Value>(&fs::read(path)?)?, settings);
    assert!(!profiles.join("model/catalog.json").exists());
    for body in [
        json!({"model":model,"device":"cpu"}),
        json!({"model":model,"save_profile":true}),
    ] {
        assert!(serde_json::from_value::<SourceRequest>(body).is_err());
    }
    Ok(())
}

#[test]
fn a_full_catalog_replaces_only_the_oldest_distinct_hint() -> Result<()> {
    let directory = Directory::new()?;
    let mut request: SourceRequest = serde_json::from_value(json!({"model":"owner/repo"}))?;
    for index in (0..MAX_LOCATIONS).chain([0, MAX_LOCATIONS]) {
        request.revision = Some(index.to_string());
        Selection::resolve(Some(&directory.0), &request)?.remember()?;
    }
    let catalog = Catalog::read(&directory.0.join("owner/repo"))?;
    assert_eq!(catalog.sources.len(), MAX_LOCATIONS);
    for (index, source) in catalog.sources.iter().enumerate() {
        assert_eq!(source.revision, Some((index + 1).to_string().into()));
    }
    Ok(())
}

#[test]
fn named_gguf_sources_have_distinct_discoverable_profiles() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let selectors = [
        "owner/repository",
        "owner/repository/model-q8.gguf",
        "owner/repository/nested/model-q4.gguf",
        "owner/repository/nested/model-00001-of-00002.gguf",
    ];
    for source in selectors {
        assert_eq!(profile_key(source)?, Path::new(source));
        let request = serde_json::from_value(json!({"model":source,"revision":"pinned"}))?;
        let selected = Selection::resolve(Some(&root), &request)?;
        assert_eq!(selected.profile_directory, Some(root.join(source)));
        selected.remember()?;
        assert!(Selection::resolve(None, &request)?.profile_directory.is_none());
    }
    let rows = discover(Some(&root))?;
    assert_eq!(rows.len(), selectors.len());
    for source in selectors {
        let row = rows.iter().find(|row| row["profile_key"] == source).unwrap();
        assert_eq!(row["sources"][0]["source"]["id"], source);
        assert_eq!(row["sources"][0]["source"]["revision"], "pinned");
        assert!(!root.join(source).join("settings.json").exists());
    }
    let with_subfolder = serde_json::from_value(json!({
        "model":"owner/repository/nested/model.gguf","subfolder":"another"
    }))?;
    assert!(Selection::resolve(Some(&root), &with_subfolder).is_err());
    let repository_named_gguf = serde_json::from_value(json!({
        "model":"owner/repository.gguf","subfolder":"nested"
    }))?;
    assert!(Selection::resolve(Some(&root), &repository_named_gguf).is_ok());
    Ok(())
}

#[test]
fn named_gguf_profile_paths_reject_traversal_and_bound_discovery_depth() -> Result<()> {
    for source in [
        "owner/repo/file.txt",
        "owner/repo/../file.gguf",
        "owner/repo/./file.gguf",
        "owner/repo//file.gguf",
        "owner/repo/dir\\file.gguf",
        "owner/repo/file.gguf/",
        "owner/repo/%2e%2e/file.gguf",
    ] {
        assert!(profile_key(source).is_err(), "{source}");
    }
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let source = format!("owner/repo/{}model.gguf", "nested/".repeat(MAX_PROFILE_DEPTH - 3));
    let request = serde_json::from_value(json!({"model":source}))?;
    Selection::resolve(Some(&root), &request)?.remember()?;
    assert_eq!(discover(Some(&root))?.len(), 1);
    let too_deep = format!("owner/repo/{}model.gguf", "nested/".repeat(MAX_PROFILE_DEPTH - 2));
    assert!(profile_key(&too_deep).is_err());
    Ok(())
}

#[test]
fn managed_cache_namespace_is_not_a_profile_or_discovery_subtree() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let managed = root.join(MANAGED_DIRECTORY);
    fs::create_dir_all(managed.join("cache/hub/nested"))?;
    fs::write(managed.join("cache/hub/nested/settings.json"), "{")?;
    assert!(discover(Some(&root))?.is_empty());
    assert!(profile_key("model-cache/repo").is_err());
    assert!(profile_key(managed.to_str().unwrap()).is_err());
    // Media names aren't reserved. The two formats can coexist.
    let shared = root.join(profile_key("images/example")?);
    fs::create_dir_all(&shared)?;
    fs::write(shared.join("image.json"), "{}")?;
    fs::write(shared.join("settings.json"), json!({"format": FORMAT}).to_string())?;
    assert_eq!(discover(Some(&root))?.len(), 1);
    let local = directory.0.join("local-model");
    fs::create_dir_all(&local)?;
    assert!(Selection::resolve(Some(&root), &request(&local))?.is_local());
    let hub = serde_json::from_value(json!({"model":"owner/repo"}))?;
    assert!(!Selection::resolve(Some(&root), &hub)?.is_local());
    Ok(())
}

#[cfg(unix)]
#[test]
fn profile_discovery_does_not_follow_directory_symlinks() -> Result<()> {
    let directory = Directory::new()?;
    let root = directory.0.join("profiles");
    let outside = directory.0.join("outside");
    fs::create_dir_all(&root)?;
    let request = serde_json::from_value(json!({"model":"owner/repo/nested/model.gguf"}))?;
    Selection::resolve(Some(&outside), &request)?.remember()?;
    std::os::unix::fs::symlink(outside.join("owner"), root.join("linked-owner"))?;
    assert!(discover(Some(&root))?.is_empty());
    Ok(())
}

#[test]
fn an_adapter_is_captured_with_its_revision_and_registers_beside_its_base() -> Result<()> {
    let directory = Directory::new()?;
    fs::create_dir_all(directory.0.join("adapter"))?;
    let resolve = |source: Value| -> Result<Selection> { Selection::resolve(None, &serde_json::from_value(source)?) };

    let base = resolve(json!({"model":"owner/repo"}))?;
    assert_eq!(base.default_id(), "owner/repo");
    let stored = serde_json::to_value(base.request()?)?;
    assert!(
        stored.get("adapter").is_none() && stored.get("adapter_revision").is_none(),
        "a source without an adapter stores neither field: {stored}"
    );

    let hub = resolve(json!({"model":"owner/repo", "adapter":"someone/adapter"}))?;
    assert_eq!(hub.default_id(), "owner/repo+someone/adapter");
    let captured = hub.request()?;
    assert_eq!(captured.adapter.as_deref(), Some("someone/adapter"));
    assert_eq!(captured.adapter_revision.as_deref(), Some("main"));
    assert_eq!(Selection::resolve(None, &captured)?.request()?, captured);

    // A local adapter keeps its meaning from another working directory.
    let cwd = std::env::current_dir()?;
    let relative = directory.0.strip_prefix(&cwd)?.join("adapter");
    let local = resolve(json!({"model":"owner/repo", "adapter":relative, "adapter_revision":"trained"}))?;
    let captured = local.request()?;
    assert_eq!(captured.adapter.as_deref().map(Path::new), Some(&*cwd.join(&relative)));
    assert_eq!(captured.adapter_revision.as_deref(), Some("trained"));

    for refused in [
        json!({"model":"owner/repo", "adapter_revision":"main"}),
        json!({"model":"owner/repo", "adapter":" "}),
        json!({"model":"owner/repo", "adapter":"someone/adapter", "adapter_revision":""}),
    ] {
        assert!(resolve(refused.clone()).is_err(), "{refused}");
    }
    Ok(())
}
