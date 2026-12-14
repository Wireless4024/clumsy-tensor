use super::*;

fn terminal(server: &Server, id: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let (code, job) = server.request("GET", &format!("/api/downloads/{id}"), "");
        assert_eq!(code, 200, "{job}");
        if !matches!(job["state"].as_str(), Some("running" | "cancelling")) {
            return job;
        }
        assert!(Instant::now() < deadline, "download did not finish: {job}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn catalog_download_retry_and_inspection_preserve_serving_and_saved_preferences() {
    let mut owner = Server::start_unloaded(&[], false);
    owner.stop();
    let source = owner.root.join("prepared");
    fs::create_dir(&source).unwrap();
    for name in ["config.json", "tokenizer.json", "chat_template.jinja"] {
        fs::copy(owner.root.join("model").join(name), source.join(name)).unwrap();
    }
    let profiles = owner.root.join("profiles");
    let mut server = Server::start_with(&["--profiles-dir", profiles.to_str().unwrap()], false);
    let before = server.wait_state("ready");
    let saved: Vec<_> = ["settings.json", "placement.json", "generation_config.json"]
        .iter()
        .map(|name| {
            let path = profiles.join("model").join(name);
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect();
    let request = json!({"model":source,"revision":"original"}).to_string();
    let (code, inspected) = server.request("POST", "/api/models/inspect", &request);
    assert_eq!(code, 200, "{inspected}");
    assert_eq!(inspected["availability"], "unavailable");
    assert_eq!(
        inspected["capabilities"]["architecture"],
        before["configuration"]["capabilities"]["architecture"]
    );
    assert!(inspected["capabilities"]["build"]["cpu"].as_bool().unwrap());
    assert!(
        !profiles.join("prepared").exists(),
        "inspection must not record sources or preferences"
    );
    let held = server.hold_body();
    let (code, started) = server.request("POST", "/api/downloads", &request);
    assert_eq!(code, 202, "downloads are independent of admitted model work: {started}");
    let first_id = started["id"].as_str().unwrap();
    let failed = terminal(&server, first_id);
    assert_eq!(failed["state"], "failed", "{failed}");
    assert!(failed["error"].as_str().unwrap().contains("model.safetensors"));
    assert!(profiles.join("prepared/catalog.json").exists());
    for name in ["settings.json", "placement.json", "generation_config.json"] {
        assert!(!profiles.join("prepared").join(name).exists());
    }
    fs::copy(
        owner.root.join("model/model.safetensors"),
        source.join("model.safetensors"),
    )
    .unwrap();
    // Retry retains its admitted source options even after saved preferences change.
    let manual_settings = json!({"format":"clumsy.inference.settings.v1",
        "source":{"kind":"local","id":"/stale/prepared","revision":"changed","subfolder":""}})
    .to_string();
    fs::write(profiles.join("prepared/settings.json"), &manual_settings).unwrap();
    let (code, retry) = server.request("POST", &format!("/api/downloads/{first_id}/retry"), "{}");
    assert_eq!(code, 202, "{retry}");
    assert_ne!(retry["id"], failed["id"]);
    assert_eq!(retry["source"]["revision"], "original");
    assert!(retry["error"].is_null());
    let complete = terminal(&server, retry["id"].as_str().unwrap());
    assert_eq!(complete["state"], "succeeded", "{complete}");
    assert!(complete["result"]["weight_bytes"].as_u64().unwrap() > 0);
    assert_eq!(complete["progress"]["weights"], json!([]));
    assert_eq!(complete["progress"]["allocated_weight_bytes"], json!({}));
    assert_eq!(
        server.request("GET", &format!("/api/downloads/{first_id}"), "").1,
        failed
    );
    let after = server.wait_state("ready");
    for field in ["instance_id", "model", "configuration", "load", "device"] {
        assert_eq!(after[field], before[field], "download changed model {field}");
    }
    drop(held);
    let (code, response) = server.request(
        "POST",
        "/v1/responses",
        r#"{"model":"tiny","input":"t1","max_output_tokens":16}"#,
    );
    assert_eq!(code, 200, "{response}");
    for (path, bytes) in saved {
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
    assert_eq!(
        fs::read_to_string(profiles.join("prepared/settings.json")).unwrap(),
        manual_settings
    );
    for name in ["placement.json", "generation_config.json"] {
        assert!(!profiles.join("prepared").join(name).exists());
    }
    let (code, inspected) = server.request("POST", "/api/models/inspect", &request);
    assert_eq!(code, 200);
    assert_eq!(inspected["availability"], "available", "{inspected}");
    server.stop();
    let restarted = Server::start_idle(&["--profiles-dir", profiles.to_str().unwrap()], false);
    let (code, catalog) = restarted.request("GET", "/api/models/catalog", "");
    assert_eq!(code, 200);
    let profile = catalog["profiles"]
        .as_array()
        .unwrap()
        .iter()
        .find(|profile| profile["profile_key"] == "prepared")
        .unwrap();
    assert!(
        profile["sources"]
            .as_array()
            .unwrap()
            .iter()
            .any(|hint| hint["source"]["id"] == json!(source))
    );
    assert_eq!(
        profile["sources"][0]["availability"], "unchecked",
        "catalog does not claim stale availability"
    );
    assert_eq!(restarted.request("GET", "/api/downloads", "").1["jobs"], json!([]));
    assert_eq!(restarted.wait_state("idle")["device"], Value::Null);
}

#[test]
fn download_routes_reject_unsupported_fields_and_unknown_attempts() {
    let server = Server::start_idle(&[], false);
    for body in [
        r#"{"model":"test/model","device":"cpu"}"#,
        r#"{"model":"test/model","save_profile":true}"#,
        "{",
    ] {
        assert_eq!(server.request("POST", "/api/downloads", body).0, 400);
    }
    assert_eq!(
        server.request("POST", "/api/downloads", &"x".repeat(1024 * 1024 + 1)).0,
        413
    );
    assert_eq!(server.request("GET", "/api/downloads/missing", "").0, 404);
    for action in ["cancel", "retry"] {
        assert_eq!(
            server
                .request("POST", &format!("/api/downloads/missing/{action}"), "{}")
                .0,
            404
        );
    }
    assert_eq!(
        server.request("GET", "/api/models/catalog", "").1["profiles"],
        json!([])
    );
    assert_eq!(server.wait_state("idle")["downloads"]["jobs"], json!([]));
}
