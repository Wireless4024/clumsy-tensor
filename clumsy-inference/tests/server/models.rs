use super::*;
use std::io::{
    BufRead,
    BufReader,
};

fn prepare_source(owner: &Server, name: &str, weights: bool) -> PathBuf {
    let source = owner.root.join(name);
    fs::create_dir(&source).unwrap();
    for name in ["config.json", "tokenizer.json", "chat_template.jinja"] {
        fs::copy(owner.root.join("model").join(name), source.join(name)).unwrap();
    }
    if weights {
        fs::copy(
            owner.root.join("model/model.safetensors"),
            source.join("model.safetensors"),
        )
        .unwrap();
    }
    source
}

pub(super) fn download_terminal(server: &Server, model: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let (code, downloads) = server.request("GET", "/api/downloads", "");
        assert_eq!(code, 200, "{downloads}");
        if let Some(job) = downloads["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|job| job["model"] == model)
            && !matches!(job["state"].as_str(), Some("running" | "cancelling"))
        {
            return job.clone();
        }
        assert!(Instant::now() < deadline, "download did not finish: {downloads}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn listed(server: &Server, model: &str) -> Value {
    let (code, catalog) = server.request("GET", "/models", "");
    assert_eq!(code, 200, "{catalog}");
    assert_eq!(catalog["object"], "list");
    catalog["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == model)
        .unwrap_or_else(|| panic!("model {model:?} is missing: {catalog}"))
        .clone()
}

fn operation(server: &Server, path: &str, body: &Value) -> Value {
    let (code, result) = server.request("POST", path, &body.to_string());
    assert!(matches!(code, 200 | 202), "{path}: {code} {result}");
    assert_eq!(result["success"], true, "{path}: {result}");
    result
}

#[cfg(unix)]
#[test]
fn library_urls_do_not_register_a_literal_server_path() {
    let server = Server::start_idle(&[], false);
    let source = "https://hf.co/org/repo/tree/release";
    fs::create_dir_all(server.root.join(source)).unwrap();
    let request = json!({"alias":"remote","source":source,"revision":"main","download":false});
    let (code, rejected) = server.request("POST", "/api/library", &request.to_string());
    assert_eq!(code, 400, "{rejected}");
    assert_eq!(rejected["error"]["param"], "revision", "{rejected}");
}

#[test]
fn registered_url_downloads_still_reject_conflicting_selectors() {
    let server = Server::start_idle(&[], false);
    let model = "https://hf.co/org/repo/tree/release/nested";
    let adapter = "https://hf.co/org/adapter/tree/trained";
    let request = json!({"model":model,"adapter":adapter,"offline":true,"cache_dir":server.root.join("empty")});
    operation(&server, "/models", &request);
    // Even a failed offline attempt registers the public ID.
    let id = format!("{model}+{adapter}");
    let job = download_terminal(&server, &id);
    assert_eq!(job["state"], "failed", "{job}");
    for (field, value) in [("revision", "main"), ("subfolder", ""), ("adapter_revision", "main")] {
        let mut conflict = request.clone();
        conflict[field] = json!(value);
        let (code, rejected) = server.request("POST", "/models", &conflict.to_string());
        assert_eq!(code, 400, "{field}: {rejected}");
        assert!(
            rejected["error"]["message"]
                .as_str()
                .unwrap()
                .contains("conflicts with the Hugging Face URL"),
            "{rejected}"
        );
    }
    operation(&server, "/models", &json!({"model":id,"revision":"release"}));
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn invalid_model_ids_preserve_the_ready_instance_and_profiles() {
    let mut owner = Server::start_unloaded(&[], false);
    owner.stop();
    let profiles = owner.root.join("profiles");
    let server = Server::start_with(&["--profiles-dir", profiles.to_str().unwrap()], false);
    let source = prepare_source(&server, "rejected", true);
    let original = server.wait_state("ready");
    let registered: Value = serde_json::from_slice(&fs::read(profiles.join("models.json")).unwrap()).unwrap();
    for id in ["".into(), " \t ".into(), "bad\nname".into(), "x".repeat(4097)] {
        let request = json!({"model":source,"served_model_name":id,
            "overrides":{"device":"cpu","lanes":1,"max_seq_len":64}});
        let (code, rejected) = server.request("POST", "/api/models/load", &request.to_string());
        assert_eq!(code, 400, "{rejected}");
        assert_eq!(server.wait_state("ready")["instance_id"], original["instance_id"]);
        assert!(
            !profiles.join("rejected").exists(),
            "invalid request wrote a replacement profile"
        );
        let after: Value = serde_json::from_slice(&fs::read(profiles.join("models.json")).unwrap()).unwrap();
        assert_eq!(after, registered);
    }
    let (code, response) = server.request(
        "POST",
        "/v1/responses",
        r#"{"model":"tiny","input":"t1 t4","max_output_tokens":16,"temperature":0}"#,
    );
    assert_eq!(code, 200, "{response}");
    assert!(response["usage"]["output_tokens"].as_u64().unwrap() > 0);
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn registered_download_load_unload_and_restart_keep_explicit_selection() {
    let mut owner = Server::start_unloaded(&[], false);
    owner.stop();
    let profiles = owner.root.join("profiles");
    let extra = ["--profiles-dir", profiles.to_str().unwrap()];
    let mut server = Server::start_with(&extra, false);
    let source = prepare_source(&server, "acquired", true);
    let id = source.file_name().unwrap().to_str().unwrap();
    let original = server.wait_state("ready");

    let accepted = operation(&server, "/models", &json!({"model":id,"offline":true}));
    assert_eq!(accepted, json!({"success":true}), "llama.cpp download acknowledgement");
    let job = download_terminal(&server, id);
    assert_eq!(job["state"], "succeeded", "{job}");
    assert!(job["result"]["weight_bytes"].as_u64().unwrap() > 0);
    let after = server.wait_state("ready");
    assert_eq!(after["instance_id"], original["instance_id"]);
    assert_eq!(after["model"], original["model"]);
    assert_eq!(listed(&server, id)["status"]["value"], "unloaded");

    for path in ["/models", "/v1/models"] {
        let (code, catalog) = server.request("GET", path, "");
        assert_eq!(code, 200, "{catalog}");
        let entries = catalog["data"].as_array().unwrap();
        assert_eq!(entries.iter().filter(|entry| entry["id"] == id).count(), 1);
        assert!(entries.iter().any(|entry| entry["id"] == "tiny"));
    }
    let request = json!({"model":id,"input":"t1 t4","max_output_tokens":16,"temperature":0});
    assert_eq!(
        server.request("POST", "/v1/responses", &request.to_string()).0,
        404,
        "discovery must not switch the selected model on an inference request"
    );
    assert_eq!(server.wait_state("ready")["instance_id"], original["instance_id"]);

    operation(&server, "/models/load", &json!({"model":id}));
    let loaded = server.wait_state("ready");
    assert_eq!(loaded["model"], id);
    assert_ne!(loaded["instance_id"], original["instance_id"]);
    assert_eq!(listed(&server, id)["status"]["value"], "loaded");
    let (code, response) = server.request("POST", "/v1/responses", &request.to_string());
    assert_eq!(code, 200, "{response}");
    assert_eq!(response["model"], id);
    assert!(response["usage"]["output_tokens"].as_u64().unwrap() > 0);

    let mut pending = server.hold_body();
    let (code, busy) = server.request("POST", "/models/unload", &json!({"model":id}).to_string());
    assert_eq!(code, 409, "{busy}");
    assert_eq!(busy["error"]["code"], "model_busy");
    assert_eq!(server.wait_state("ready")["instance_id"], loaded["instance_id"]);
    let mut invalid = br#"{"model":"not-selected","input":"t1"}"#.to_vec();
    invalid.resize(1000, b' ');
    pending.write_all(&invalid).unwrap();
    assert_eq!(receive(pending).0, 404);

    for body in [
        json!({"model":"tiny"}),
        json!({"model":id,"instance_id":loaded["instance_id"].as_u64().unwrap() + 1}),
    ] {
        let (code, rejected) = server.request("POST", "/models/unload", &body.to_string());
        assert!(matches!(code, 404 | 409), "{rejected}");
        assert_eq!(server.wait_state("ready")["instance_id"], loaded["instance_id"]);
    }
    operation(
        &server,
        "/models/unload",
        &json!({"model":id,"instance_id":loaded["instance_id"]}),
    );
    let idle = server.wait_state("idle");
    assert!(idle["device"].is_null());
    assert_eq!(listed(&server, id)["status"]["value"], "unloaded");
    let (code, rejected) = server.request("POST", "/v1/responses", &request.to_string());
    assert_eq!(code, 503, "{rejected}");
    assert_eq!(rejected["error"]["code"], "model_not_loaded");
    server.wait_state("idle");

    server.stop();
    let restarted = Server::start_idle(&extra, false);
    assert_ne!(restarted.root, server.root);
    assert_eq!(listed(&restarted, id)["status"]["value"], "unloaded");
    assert_eq!(restarted.request("GET", "/api/downloads", "").1["jobs"], json!([]));
    operation(&restarted, "/models/load", &json!({"model":id}));
    assert_eq!(restarted.wait_state("ready")["model"], id);
    let (code, response) = restarted.request("POST", "/v1/responses", &request.to_string());
    assert_eq!(code, 200, "{response}");
    assert_eq!(response["model"], id);
}

struct ModelEvents {
    input: BufReader<TcpStream>,
    pending: Vec<u8>,
}
impl ModelEvents {
    fn connect(server: &Server) -> Self {
        let connection = server.send("GET", "/models/sse", "");
        connection.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut input = BufReader::new(connection);
        let mut headers = String::new();
        loop {
            let mut line = String::new();
            assert_ne!(input.read_line(&mut line).unwrap(), 0);
            headers.push_str(&line);
            assert!(headers.len() < 32768);
            if line == "\r\n" {
                break;
            }
        }
        assert_eq!(headers.split_whitespace().nth(1), Some("200"), "{headers}");
        let headers = headers.to_ascii_lowercase();
        assert!(headers.contains("content-type: text/event-stream"));
        assert!(headers.contains("transfer-encoding: chunked"));
        Self {
            input,
            pending: Vec::new(),
        }
    }

    fn next(&mut self, deadline: Instant) -> Value {
        loop {
            assert!(Instant::now() < deadline, "timed out waiting for a model event");
            if let Some(end) = self.pending.windows(2).position(|bytes| bytes == b"\n\n") {
                let frame = self.pending.drain(..end + 2).collect::<Vec<_>>();
                let frame = std::str::from_utf8(&frame).unwrap();
                let data = frame
                    .lines()
                    .filter_map(|line| line.strip_prefix("data:"))
                    .collect::<String>();
                if !data.is_empty() {
                    return serde_json::from_str(&data).unwrap();
                }
                continue;
            }
            self.input
                .get_ref()
                .set_read_timeout(Some(deadline.saturating_duration_since(Instant::now())))
                .unwrap();
            let mut size = String::new();
            assert_ne!(self.input.read_line(&mut size).unwrap(), 0, "model event stream closed");
            let length = usize::from_str_radix(size.trim().split(';').next().unwrap(), 16).unwrap();
            assert!(
                length > 0 && length <= 1024 * 1024,
                "invalid model event chunk: {length}"
            );
            let start = self.pending.len();
            assert!(start + length <= 1024 * 1024, "model event frame is unbounded");
            self.pending.resize(start + length, 0);
            self.input.read_exact(&mut self.pending[start..]).unwrap();
            let mut delimiter = [0; 2];
            self.input.read_exact(&mut delimiter).unwrap();
            assert_eq!(&delimiter, b"\r\n");
        }
    }

    fn wait_for(&mut self, model: &str, event: &str) -> Value {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let frame = self.next(deadline);
            if frame["model"] == model && frame["event"] == event {
                return frame;
            }
        }
    }
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn model_events_publish_current_catalog_and_terminal_download_state() {
    let server = Server::start();
    let complete = prepare_source(&server, "complete", true);
    let incomplete = prepare_source(&server, "incomplete", false);
    let mut events = ModelEvents::connect(&server);
    let deadline = Instant::now() + Duration::from_secs(20);
    let (mut current, mut ready) = (false, false);
    while !current || !ready {
        let frame = events.next(deadline);
        current |= frame["model"] == "tiny" && frame["event"] == "model_status" && frame["data"]["status"] == "loaded";
        ready |= frame["model"] == "*" && frame["event"] == "models_reload";
    }

    let id = complete.to_str().unwrap();
    operation(&server, "/models", &json!({"model":id,"offline":true}));
    events.wait_for(id, "download_finished");
    assert_eq!(download_terminal(&server, id)["state"], "succeeded");
    assert_eq!(listed(&server, id)["status"]["value"], "unloaded");

    let id = incomplete.to_str().unwrap();
    operation(&server, "/models", &json!({"model":id,"offline":true}));
    let failed = events.wait_for(id, "download_failed");
    assert!(failed["data"]["error"].as_str().unwrap().contains("model.safetensors"));
    assert_eq!(download_terminal(&server, id)["state"], "failed");
    assert_eq!(listed(&server, id)["status"]["value"], "incomplete");
    assert_eq!(server.wait_state("ready")["model"], "tiny");

    // A fresh connection reconciles completed work from current state.
    let mut reconnected = ModelEvents::connect(&server);
    let current = reconnected.wait_for(complete.to_str().unwrap(), "model_status");
    assert_eq!(current["data"]["status"], "unloaded");
}

#[test]
fn model_management_validation_and_removal_preserve_sources() {
    let server = Server::start_idle(&[], false);
    for path in ["/models", "/v1/models"] {
        let (code, catalog) = server.request("GET", path, "");
        assert_eq!(code, 200, "{catalog}");
        assert_eq!(catalog["object"], "list");
        assert_eq!(catalog["data"], json!([]));
    }
    for (path, body) in [
        ("/models", "{"),
        ("/models", r#"{"model":"test/model","device":"cpu"}"#),
        ("/models/load", "{}"),
        ("/models/unload", "{}"),
    ] {
        assert_eq!(server.request("POST", path, body).0, 400, "{path}");
    }
    let (code, rejected) = server.request("POST", "/models/load", r#"{"model":"unknown"}"#);
    assert_eq!(code, 404, "{rejected}");

    let protected = server.root.join("external.gguf");
    fs::write(&protected, b"external source remains owned by its caller").unwrap();
    operation(&server, "/models", &json!({"model":protected,"offline":true}));
    assert_eq!(
        download_terminal(&server, protected.to_str().unwrap())["state"],
        "failed"
    );
    assert_eq!(
        server
            .request("DELETE", "/models", &json!({"model":protected}).to_string())
            .0,
        400
    );
    let query = protected
        .to_str()
        .unwrap()
        .bytes()
        .map(|byte| format!("%{byte:02X}"))
        .collect::<String>();
    let (code, rejected) = server.request("DELETE", &format!("/models?model={query}"), "");
    assert_eq!(code, 409, "{rejected}");
    assert_eq!(rejected["error"]["code"], "model_removal_unsupported");
    assert_eq!(
        fs::read(protected).unwrap(),
        b"external source remains owned by its caller"
    );
    server.wait_state("idle");
}
