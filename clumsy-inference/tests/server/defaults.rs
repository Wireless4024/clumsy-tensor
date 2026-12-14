use super::*;

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn temporary_sampling_does_not_initialize_profile_defaults() {
    let mut owner = Server::start_idle(&[], false);
    owner.stop();
    let profiles = owner.root.join("profiles");
    let server = Server::start_unloaded(&["--profiles-dir", profiles.to_str().unwrap()], false);
    let source = server.root.join("model/generation_config.json");
    let upstream = r#"{"do_sample":true,"temperature":0.8,"top_p":0.95}"#;
    fs::write(&source, upstream).unwrap();
    let saved = profiles.join("model/generation_config.json");
    let mut temporary = server.load_request("temporary", 32);
    temporary["generation"] = json!({"temperature":0.3,"top_p":0.4});
    let expected = json!({"temperature":0.8,"top_p":0.95});
    for _ in 0..2 {
        if saved.exists() {
            // A missing generation file is initialized from the checkpoint hints
            // again, whatever launch and placement settings the profile holds.
            fs::remove_file(&saved).unwrap();
            assert!(profiles.join("model/settings.json").exists());
            assert!(profiles.join("model/placement.json").exists());
        }
        assert_eq!(
            server.request("POST", "/api/models/load", &temporary.to_string()).0,
            202
        );
        let loaded = server.wait_state("ready");
        assert_eq!(
            loaded["configuration"]["effective"]["generation"],
            temporary["generation"]
        );
        assert_eq!(loaded["configuration"]["saved"]["generation"], expected);
        assert_eq!(
            serde_json::from_slice::<Value>(&fs::read(&saved).unwrap()).unwrap(),
            expected
        );
        let ordinary = json!({"model":server.root.join("model")});
        assert_eq!(server.request("POST", "/api/models/load", &ordinary.to_string()).0, 202);
        assert_eq!(
            server.wait_state("ready")["configuration"]["effective"]["generation"],
            expected
        );
    }
    assert_eq!(fs::read_to_string(source).unwrap(), upstream);
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn explicit_defaults_and_temporary_sampling_preserve_the_admitted_model() {
    let mut owner = Server::start_unloaded(&[], false);
    owner.stop();
    let profiles = owner.root.join("profiles");
    let server = Server::start_with(&["--profiles-dir", profiles.to_str().unwrap()], false);
    let before = server.wait_state("ready");
    let mut request = server.load_request("temporary-alias", 48);
    request["generation"] = json!({"temperature":0.7,"top_p":0.9});
    request["offline"] = json!(true);
    let held = server.hold_body();
    let (code, saved) = server.request("POST", "/api/models/defaults", &request.to_string());
    assert_eq!(
        code, 200,
        "saving future intent does not require idle model work: {saved}"
    );
    assert_eq!(saved["saved"]["settings"]["max_seq_len"], 48);
    assert_eq!(saved["saved"]["generation"], request["generation"]);
    assert!(saved["effective"].is_null());
    let after = server.wait_state("ready");
    for field in ["instance_id", "model", "configuration", "load", "device"] {
        assert_eq!(after[field], before[field], "saving changed live {field}");
    }
    let paths: Vec<_> = ["settings.json", "placement.json", "generation_config.json"]
        .into_iter()
        .map(|name| {
            let path = profiles.join("model").join(name);
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect();
    let mut invalid = request.clone();
    invalid["generation"]["top_p"] = json!(0);
    assert_eq!(
        server.request("POST", "/api/models/defaults", &invalid.to_string()).0,
        400
    );
    for (path, bytes) in &paths {
        assert_eq!(&fs::read(path).unwrap(), bytes, "invalid sampling wrote preferences");
    }
    drop(held);
    // Explicit load defaults are temporary for an existing profile.
    request["generation"] = json!({"temperature":0.3,"top_p":0.8});
    assert_eq!(server.request("POST", "/api/models/load", &request.to_string()).0, 202);
    let temporary = server.wait_state("ready");
    assert_eq!(
        temporary["configuration"]["effective"]["generation"],
        request["generation"]
    );
    assert_eq!(
        temporary["configuration"]["saved"]["generation"],
        json!({"temperature":0.7,"top_p":0.9})
    );
    for (path, bytes) in paths {
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
    let request = json!({"model":server.root.join("model")});
    assert_eq!(server.request("POST", "/api/models/load", &request.to_string()).0, 202);
    let inherited = server.wait_state("ready");
    assert_eq!(inherited["max_seq_len"], 48);
    assert_eq!(
        inherited["configuration"]["effective"]["generation"],
        json!({"temperature":0.7,"top_p":0.9})
    );
    assert_ne!(inherited["model"], "temporary-alias", "served alias is invocation-only");
}

#[test]
fn defaults_require_persistence_and_complete_validated_sampling() {
    let mut owner = Server::start_idle(&[], false);
    let request = json!({"model":"test/model","generation":{"temperature":0.5,"top_p":0.9}});
    assert_eq!(
        owner.request("POST", "/api/models/defaults", &request.to_string()).0,
        400
    );
    owner.stop();
    let profiles = owner.root.join("profiles");
    let server = Server::start_idle(&["--profiles-dir", profiles.to_str().unwrap()], false);
    for body in [
        json!({"model":"test/model"}),
        json!({"model":"test/model","generation":{"temperature":0.5}}),
        json!({"model":"test/model","generation":{"temperature":-1,"top_p":1}}),
        json!({"model":"test/model","generation":{"temperature":0,"top_p":2}}),
        json!({"model":"test/model","generation":{"temperature":0.5,"top_p":0.9,"seed":7}}),
    ] {
        assert_eq!(server.request("POST", "/api/models/defaults", &body.to_string()).0, 400);
        assert!(!profiles.exists(), "rejected edits must not create profiles");
    }
    let (code, saved) = server.request("POST", "/api/models/defaults", &request.to_string());
    assert_eq!(
        code, 200,
        "saving intent must not contact an uncached Hub source: {saved}"
    );
    assert_eq!(saved["saved"]["generation"], request["generation"]);
    let idle = server.wait_state("idle");
    assert!(idle["instance_id"].is_null());
    assert!(idle["device"].is_null());
}
