#[path = "server/adapters.rs"]
mod adapters;
#[path = "server/audio_speech.rs"]
mod audio_speech;
#[path = "server/audio_transcription.rs"]
mod audio_transcription;
#[path = "server/catalog.rs"]
mod catalog;
#[path = "server/chat_completions.rs"]
mod chat_completions;
#[path = "server/defaults.rs"]
mod defaults;
#[path = "server/disk_cache.rs"]
mod disk_cache;
#[path = "server/embedding_residency.rs"]
mod embedding_residency;
mod fixtures;
#[cfg(feature = "image-io")]
#[path = "server/image_generation.rs"]
mod image_generation;
#[cfg(feature = "image-io")]
#[path = "server/images.rs"]
mod images;
#[path = "server/models.rs"]
mod models;
#[path = "server/tools.rs"]
mod tools;
#[path = "server/tuning.rs"]
mod tuning;

use serde_json::{
    Value,
    json,
};
use std::{
    fs,
    io::{
        Read,
        Write,
    },
    net::{
        SocketAddr,
        TcpStream,
    },
    path::PathBuf,
    process::{
        Child,
        Command,
        Stdio,
    },
    time::{
        Duration,
        Instant,
        SystemTime,
        UNIX_EPOCH,
    },
};

struct Server {
    child: Child,
    root: PathBuf,
    address: SocketAddr,
    requests: std::cell::Cell<usize>,
}

fn assert_preserved_cache(status: &Value, mode: &str) {
    let host = status["host_cache_bytes"].as_u64().unwrap();
    match mode {
        "resident" => assert_eq!(host, 0),
        "host" => {
            assert!(host > 0, "{status}");
            assert!(host <= status["host_cache"]["capacity_bytes"].as_u64().unwrap());
        }
        "disk" => {
            assert_eq!(host, 0);
            let usage = &status["disk_cache"]["usage"];
            assert!(usage["retained_bytes"].as_u64().unwrap() > 0, "{status}");
            assert!(usage["peak_bytes"].as_u64().unwrap() <= usage["capacity_bytes"].as_u64().unwrap());
        }
        _ => panic!("unexpected test cache mode: {mode}"),
    }
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn simultaneous_servers_use_distinct_os_assigned_ports() {
    let (first, second) = std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            let extra: &[&str] = if cfg!(feature = "logforth") {
                &["--log-filter", "off"]
            } else {
                &[]
            };
            Server::start_with(extra, false)
        });
        let second = Server::start();
        (first.join().unwrap(), second)
    });
    assert_ne!(first.address.port(), 0);
    assert_ne!(second.address.port(), 0);
    assert_ne!(first.address, second.address);
    assert_eq!(first.request("GET", "/health", "").0, 200);
    assert_eq!(second.request("GET", "/health", "").0, 200);
}

#[cfg(all(unix, feature = "fastrace"))]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn shutdown_flushes_pending_http_request_spans() {
    let mut server = Server::start();
    let completed = server.requests.get();
    assert!(completed > 0, "readiness requests provide completed trace roots");
    let _pending = server.hold_body();
    assert_eq!(server.requests.get(), completed + 1);
    server.shutdown();
    let log = fs::read_to_string(server.root.join("server.log")).unwrap();
    assert!(
        !log.contains("request_timeout"),
        "the body must remain pending until shutdown"
    );
    assert_eq!(
        log.matches("name: \"http.request\"").count(),
        server.requests.get(),
        "shutdown must flush completed and cancelled HTTP roots:\n{log}"
    );
    let raw = fs::read_to_string(server.root.join("trace.jsonl")).unwrap();
    assert!(raw.ends_with('\n'));
    let records: Vec<Value> = raw.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    assert_eq!(
        records.iter().filter(|record| record["name"] == "http.request").count(),
        server.requests.get(),
        "raw file must receive completed and cancelled HTTP roots before shutdown returns"
    );
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn keep_alive_and_request_limits_survive_local_transport() {
    use std::io::{
        BufRead,
        BufReader,
    };
    let mut server = Server::start();
    let mut connection = BufReader::new(TcpStream::connect(server.address).unwrap());
    connection
        .get_mut()
        .set_read_timeout(Some(Duration::from_secs(15)))
        .unwrap();
    let mut response_ids = Vec::new();
    for alias in ["tiny", "replacement"] {
        if alias == "replacement" {
            assert_eq!(
                server
                    .request("POST", "/api/models/load", &server.load_request(alias, 32).to_string())
                    .0,
                202
            );
            server.wait_state("ready");
        }
        let body = json!({"model":alias,"input":"t1","max_output_tokens":16}).to_string();
        write!(connection.get_mut(), "POST /v1/responses HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", server.address, body.len()).unwrap();
        let mut line = String::new();
        connection.read_line(&mut line).unwrap();
        assert!(line.starts_with("HTTP/1.1 200 "), "{line}");
        let mut length = None;
        loop {
            line.clear();
            assert!(connection.read_line(&mut line).unwrap() > 0);
            if line == "\r\n" {
                break;
            }
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                length = Some(value.trim().parse::<usize>().unwrap());
            }
        }
        let mut bytes = vec![0; length.expect("JSON response must have a length")];
        connection.read_exact(&mut bytes).unwrap();
        let response: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(response["model"], alias);
        response_ids.push(response["id"].as_str().unwrap().to_owned());
    }
    assert_ne!(response_ids[0], response_ids[1]);
    drop(connection);
    let mut oversized = TcpStream::connect(server.address).unwrap();
    oversized.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    write!(
        oversized,
        "GET /health HTTP/1.1\r\nHost: {}\r\nX-Large: {}\r\n\r\n",
        server.address,
        "x".repeat(17000)
    )
    .unwrap();
    assert_eq!(receive_text(oversized).0, 431);
    let mut header = TcpStream::connect(server.address).unwrap();
    header.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    write!(header, "GET /health HTTP/1.1\r\nHost: {}\r\nX-Pending:", server.address).unwrap();
    let body = server.hold_body();
    body.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    let started = Instant::now();
    std::thread::scope(|scope| {
        let header = scope.spawn(move || {
            let mut bytes = Vec::new();
            header.read_to_end(&mut bytes).unwrap();
            assert!(bytes.is_empty() || bytes.starts_with(b"HTTP/1.1 408 "));
        });
        let body = scope.spawn(move || {
            let (status, error) = receive(body);
            assert_eq!(status, 408);
            assert_eq!(error["error"]["code"], "request_timeout");
        });
        header.join().unwrap();
        body.join().unwrap();
    });
    assert!(
        started.elapsed() >= Duration::from_secs(8),
        "request timers fired early"
    );
    #[cfg(unix)]
    server.shutdown();
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.root);
    }
}
impl Server {
    fn wait_state(&self, expected: &str) -> Value {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let (code, status) = self.request("GET", "/api/status", "");
            assert_eq!(code, 200);
            if status["state"] == expected {
                return status;
            }
            assert!(
                status["state"] != "error" || expected == "error",
                "unexpected load error: {status}"
            );
            assert!(Instant::now() < deadline, "never reached {expected}: {status}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    fn load_request(&self, alias: &str, context: u32) -> Value {
        json!({"model":self.root.join("model"),"served_model_name":alias,
            "overrides":{"device":"cpu","lanes":2,"max_seq_len":context,"prefill_chunk_size":1}})
    }
    fn set_cache_mode(&self, load: &mut Value, mode: &str) {
        load["overrides"]["cache_mode"] = mode.into();
        if mode == "disk" {
            load["overrides"]["max_host_bytes"] = 0.into();
            load["overrides"]["max_disk_bytes"] = 1_048_576.into();
            load["overrides"]["disk_cache_dir"] = self.root.join("kv").to_string_lossy().as_ref().into();
        }
    }
    // Keep fixture files available after stopping, on every HTTP test platform.
    fn stop(&mut self) {
        self.child.kill().unwrap();
        self.child.wait().unwrap();
    }

    fn start() -> Self {
        Self::start_with(&[], false)
    }
    fn start_with(extra: &[&str], stdio: bool) -> Self {
        Self::start_configured(extra, stdio, Some(32))
    }
    fn start_configured(extra: &[&str], stdio: bool, context: Option<u32>) -> Self {
        Self::start_model("smollm3", extra, stdio, context)
    }
    fn start_model(name: &str, extra: &[&str], stdio: bool, context: Option<u32>) -> Self {
        Self::start_process(Some(name), true, extra, stdio, context)
    }
    fn start_idle(extra: &[&str], stdio: bool) -> Self {
        Self::start_process(None, false, extra, stdio, None)
    }
    fn start_unloaded(extra: &[&str], stdio: bool) -> Self {
        Self::start_process(Some("smollm3"), false, extra, stdio, None)
    }
    fn start_process(name: Option<&str>, preload: bool, extra: &[&str], stdio: bool, context: Option<u32>) -> Self {
        Self::start_process_with_env(name, preload, extra, stdio, context, None)
    }
    fn start_process_with_env(
        name: Option<&str>,
        preload: bool,
        extra: &[&str],
        stdio: bool,
        context: Option<u32>,
        env: Option<(&str, &str)>,
    ) -> Self {
        // Concurrent clock reads can return the same nanosecond; never share fixtures.
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../target")
            .join(format!(
                "inference-server-{}-{}-{}",
                std::process::id(),
                SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos(),
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
        let checkpoint = root.join("model");
        fs::create_dir_all(&checkpoint).unwrap();
        if let Some(name) = name {
            let fixture = fixtures::fixture(name);
            for name in ["config.json", "model.safetensors"] {
                fs::copy(fixture.join(name), checkpoint.join(name)).unwrap();
            }
            let vocab = std::iter::once(("[UNK]".to_owned(), 0))
                .chain((1..32).map(|id| (format!("t{id}"), id)))
                .collect();
            let model = tokenizers::models::wordlevel::WordLevel::builder()
                .vocab(vocab)
                .unk_token("[UNK]".into())
                .build()
                .unwrap();
            let mut tokenizer = tokenizers::Tokenizer::new(model);
            tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::WhitespaceSplit));
            tokenizer.add_special_tokens(&[tokenizers::AddedToken::from("t2", true)]);
            tokenizer.save(checkpoint.join("tokenizer.json"), false).unwrap();
            fs::write(
                checkpoint.join("chat_template.jinja"),
                "{% for message in messages %}{{ message.content }} {% endfor %}",
            )
            .unwrap();
        }
        let stderr = fs::File::create(root.join("server.log")).unwrap();
        // The child keeps the OS-assigned port bound; no reservation handoff.
        let address = SocketAddr::from(([127, 0, 0, 1], 0));
        let mut command = Command::new(env!("CARGO_BIN_EXE_clumsy-inference"));
        command.current_dir(&root).env_remove("CLUMSY_TRACE_FILE").arg("serve");
        command.env_remove("CLUMSY_INFERENCE_API_KEY");
        if let Some((name, value)) = env {
            command.env(name, value);
        }
        if preload {
            command.arg(&checkpoint);
        }
        command
            .arg("--listen")
            .arg(address.to_string())
            .args([
                "--served-model-name",
                "tiny",
                "--device",
                "cpu",
                "--lanes",
                "2",
                "--prefill-chunk-size",
                "1",
                "--max-pending-requests",
                "4",
                "--chat-date",
                "13 November 2026",
            ])
            .env_remove("CLUMSY_PLACEMENT")
            .env("RUST_LOG", "warn,clumsy_transformer=trace,clumsy_inference=debug")
            .stdout(Stdio::null())
            .stderr(stderr);
        if !extra.contains(&"--profiles-dir") {
            command.arg("--no-profile");
        }
        command.args(extra);
        if let Some(context) = context {
            command.arg("--max-seq-len").arg(context.to_string());
        }
        if stdio {
            command.stdin(Stdio::piped()).stdout(Stdio::piped());
        }
        #[cfg(feature = "fastrace")]
        command
            .arg("--trace")
            .env("CLUMSY_TRACE_FILE", root.join("trace.jsonl"));
        let child = command.spawn().unwrap();
        let mut server = Self {
            child,
            root,
            address,
            requests: std::cell::Cell::new(0),
        };
        let deadline = Instant::now() + Duration::from_secs(20);
        let auth = match env {
            Some(("CLUMSY_INFERENCE_API_KEY", key)) => format!("Authorization: Bearer {key}\r\n"),
            _ => String::new(),
        };
        loop {
            let log = fs::read_to_string(server.root.join("server.log")).unwrap();
            if server.address.port() == 0
                && let Some(address) = log.lines().find_map(|line| {
                    let (_, fields) = line.split_once("http_listening address=")?;
                    // Require the delimiter so a partial write cannot truncate a port.
                    let (address, _) = fields.split_once(' ')?;
                    address.parse::<SocketAddr>().ok()
                })
            {
                assert_eq!(address.ip(), server.address.ip());
                assert_ne!(address.port(), 0, "the listener must report its assigned port");
                server.address = address;
            }
            if server.address.port() != 0
                && TcpStream::connect(server.address).is_ok()
                && receive(server.send_headers("GET", if preload { "/health" } else { "/api/status" }, "", &auth)).0
                    == 200
            {
                return server;
            }
            assert!(
                server.child.try_wait().unwrap().is_none(),
                "server exited before binding:\n{log}"
            );
            assert!(Instant::now() < deadline, "server did not become ready:\n{log}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    fn send(&self, method: &str, path: &str, body: &str) -> TcpStream {
        self.send_headers(method, path, body, "")
    }
    fn send_headers(&self, method: &str, path: &str, body: &str, headers: &str) -> TcpStream {
        let mut connection = TcpStream::connect(self.address).unwrap();
        connection.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        connection.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
        write!(connection,"{method} {path} HTTP/1.1\r\nHost: {}\r\n{headers}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",self.address,body.len()).unwrap();
        self.requests.set(self.requests.get() + 1);
        connection
    }
    fn request(&self, method: &str, path: &str, body: &str) -> (u16, Value) {
        receive(self.send(method, path, body))
    }
    fn send_chunked(&self, body: &str) -> TcpStream {
        let mut connection = TcpStream::connect(self.address).unwrap();
        connection.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        connection.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
        write!(connection,"POST /v1/responses HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",self.address).unwrap();
        for chunk in body.as_bytes().chunks(3) {
            write!(connection, "{:x}\r\n", chunk.len()).unwrap();
            connection.write_all(chunk).unwrap();
            connection.write_all(b"\r\n").unwrap();
        }
        connection.write_all(b"0\r\n\r\n").unwrap();
        connection
    }
    fn hold_body(&self) -> TcpStream {
        let mut connection = TcpStream::connect(self.address).unwrap();
        connection.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        write!(connection,"POST /v1/responses HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: 1000\r\nExpect: 100-continue\r\nConnection: close\r\n\r\n",self.address).unwrap();
        let mut acknowledgement = [0; 25];
        connection.read_exact(&mut acknowledgement).unwrap();
        assert_eq!(&acknowledgement, b"HTTP/1.1 100 Continue\r\n\r\n");
        self.requests.set(self.requests.get() + 1);
        connection
    }
    #[cfg(unix)]
    fn shutdown(&mut self) {
        assert!(
            Command::new("kill")
                .args(["-INT", &self.child.id().to_string()])
                .status()
                .unwrap()
                .success()
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert!(status.success());
                return;
            }
            assert!(Instant::now() < deadline, "server did not flush and stop");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

#[test]
fn bearer_auth_protects_http_before_dispatch() {
    const KEY: &str = "test-only-not-a-secret";
    let server = Server::start_process_with_env(None, false, &[], false, None, Some(("CLUMSY_INFERENCE_API_KEY", KEY)));
    let valid = format!("Authorization: Bearer {KEY}\r\n");
    for (method, path, header) in [
        ("GET", "/v1/models", ""),
        ("GET", "/models", "Authorization: Basic wrong\r\n"),
        ("POST", "/api/openai/responses", "Authorization: Bearer wrong\r\n"),
        ("POST", "/api/sessions", ""),
        ("POST", "/api/sessions", &format!("{valid}{valid}")),
    ] {
        let (status, headers, _) = receive_text(server.send_headers(method, path, "{}", header));
        assert_eq!(status, 401, "{method} {path}");
        assert!(
            headers
                .to_ascii_lowercase()
                .lines()
                .any(|line| line == "www-authenticate: bearer")
        );
    }
    assert_eq!(
        receive(server.send_headers("GET", "/api/sessions", "", &valid)),
        (200, json!({"sessions":[]}))
    );
    assert_eq!(receive(server.send_headers("GET", "/v1/models", "", &valid)).0, 200);
    assert_eq!(
        receive(server.send_headers("POST", "/api/sessions", "{}", &valid)).0,
        201
    );
}

#[test]
fn idle_service_and_failed_preload_keep_management_available() {
    let server = Server::start_idle(&[], false);
    let status = server.wait_state("idle");
    for field in [
        "model",
        "instance_id",
        "device",
        "device_memory",
        "configuration",
        "max_seq_len",
    ] {
        assert!(status[field].is_null(), "{field}: {status}");
    }
    assert_eq!(status["ready"], false);
    assert_eq!(status["load"]["stage"], "idle");
    assert_eq!(server.request("GET", "/health", "").0, 503);
    assert_eq!(receive_text(server.send("GET", "/", "")).0, 200);
    for prefix in ["/v1", "/api/openai", "/api/openai/v1"] {
        assert_eq!(
            server.request("GET", &format!("{prefix}/models"), ""),
            (200, json!({"object":"list","data":[]}))
        );
        let (code, error) = server.request("POST", &format!("{prefix}/responses"), r#"{"input":"t1"}"#);
        assert_eq!(code, 503);
        assert_eq!(error["error"]["code"], "model_not_loaded");
    }
    let (code, session) = server.request("POST", "/api/sessions", "{}");
    assert_eq!(code, 201);
    assert_eq!(
        server
            .request("GET", &format!("/api/sessions/{}", session["id"].as_str().unwrap()), "")
            .0,
        200
    );
    for path in [
        "/api/models/load",
        "/api/models/unload",
        "/api/models/inspect",
        "/api/downloads/missing/cancel",
        "/api/downloads/missing/retry",
    ] {
        assert_eq!(server.request("GET", path, "").0, 405);
        assert_eq!(server.request("POST", path, r#"{"unknown":true}"#).0, 400);
        assert_eq!(server.request("POST", path, &"x".repeat(1024 * 1024 + 1)).0, 413);
    }
    assert_eq!(server.wait_state("idle")["instance_id"], Value::Null);
    assert_eq!(server.request("POST", "/api/models/unload", "{}").0, 200);
    assert_eq!(server.request("POST", "/api/models/unload", "{}").0, 200);
    // Merged configuration failure, before any source/device acquisition.
    let failed = Server::start_idle(&["unused-model", "--weight-budget-mib", "1024"], false);
    let status = failed.wait_state("error");
    assert!(
        status["load"]["error"]
            .as_str()
            .unwrap()
            .contains("--host-weight-budget-mib")
    );
    assert_eq!(failed.request("GET", "/health", "").0, 503);
    assert_eq!(failed.request("GET", "/v1/models", "").1["data"], json!([]));
    assert_eq!(failed.request("POST", "/api/models/unload", "{}").0, 200);
    failed.wait_state("idle");
}

#[cfg(not(feature = "image-io"))]
#[test]
fn direct_image_requires_image_io_feature() {
    let server = Server::start_idle(&[], false);
    let status = server.wait_state("idle");
    assert_eq!(status["image_generation"]["enabled"], false);
    for (method, path) in [
        ("POST", "/api/images/configuration"),
        ("DELETE", "/api/images/configuration"),
        ("POST", "/v1/images/generations"),
        ("POST", "/api/images/missing/cancel"),
    ] {
        let (code, error) = server.request(method, path, "{}");
        assert_eq!(code, 501, "{path}: {error}");
        assert_eq!(error["error"]["code"], "image_generation_unavailable");
    }
    assert_eq!(server.wait_state("idle")["accepted_requests"], 0);
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn lifecycle_load_retry_and_replacement_preserve_text_and_reset_model_state() {
    let mut server = Server::start_unloaded(&[], false);
    let request = server.load_request("first", 32);
    let mut denied_request = request.clone();
    denied_request["overrides"]["phase_memory"] = json!({"host_bytes":0});
    let (code, preview) = server.request("POST", "/api/models/preview", &denied_request.to_string());
    assert_eq!(code, 200, "{preview}");
    assert_eq!(preview["memory_admission"]["accepted"], false);
    assert!(preview["memory_error"].as_str().unwrap().contains("shortfall"));
    assert!(!preview["placement"]["groups"].as_array().unwrap().is_empty());
    assert_eq!(
        server
            .request("POST", "/api/models/load", &denied_request.to_string())
            .0,
        202
    );
    let denied = server.wait_state("error");
    assert_eq!(
        denied["configuration"]["requested"]["settings"]["phase_memory"]["host_bytes"],
        0
    );
    assert_eq!(denied["load"]["memory_admission"]["accepted"], false);
    assert!(denied["load"]["memory_admission"]["peak_host_bytes"].as_u64().unwrap() > 0);
    assert!(
        !denied["load"]["resource_bundle"]["backings"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(denied["load"]["completed_groups"], 0);
    assert_eq!(denied["load"]["allocated_weight_bytes"], json!({}));
    assert!(denied["runtime"]["weight_memory"].is_null());
    let (code, accepted) = server.request("POST", "/api/models/load", &request.to_string());
    assert_eq!(code, 202, "{accepted}");
    assert_eq!(accepted["state"], "loading");
    let first = server.wait_state("ready");
    assert_eq!(first["instance_id"], accepted["instance_id"]);
    let (_, session) = server.request(
        "POST",
        "/api/sessions",
        r#"{"instructions":"t1","auto_compact":false,"max_output_tokens":16}"#,
    );
    let path = format!("/api/sessions/{}", session["id"].as_str().unwrap());
    let (code, answer) = server.request(
        "POST",
        &format!("{path}/responses"),
        r#"{"input":"t3","max_output_tokens":16}"#,
    );
    assert_eq!(code, 200, "{answer}");
    let text = server.request("GET", &path, "").1;
    assert_eq!(text["messages"].as_array().unwrap().len(), 2);
    let mut invalid = request.clone();
    invalid["overrides"]["lanes"] = 0.into();
    assert_eq!(server.request("POST", "/api/models/load", &invalid.to_string()).0, 400);
    assert_eq!(server.wait_state("ready")["instance_id"], first["instance_id"]);
    // A valid configuration with mismatched weight shapes fails after device
    // opening, rather than being rejected by the pure profile resolver.
    let config_path = server.root.join("model/config.json");
    let original = fs::read(&config_path).unwrap();
    let mut config: Value = serde_json::from_slice(&original).unwrap();
    config["intermediate_size"] = (config["intermediate_size"].as_u64().unwrap() + 8).into();
    fs::write(&config_path, config.to_string()).unwrap();
    assert_eq!(server.request("POST", "/api/models/load", &request.to_string()).0, 202);
    let failed = server.wait_state("error");
    assert_ne!(failed["instance_id"], first["instance_id"]);
    assert!(failed["device"].is_null());
    assert!(failed["load"]["error"].is_string());
    assert_eq!(failed["runtime"]["recent"], json!([]));
    assert_eq!(server.request("GET", "/health", "").0, 503);
    let models = server.request("GET", "/v1/models", "").1;
    let model = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == failed["model"])
        .unwrap();
    assert_eq!(model["status"]["value"], "unloaded");
    assert_eq!(model["status"]["failed"], true);
    assert_eq!(server.request("GET", &path, "").1, text);
    fs::write(&config_path, original).unwrap();
    let replacement = server.load_request("second", 48);
    assert_eq!(
        server.request("POST", "/api/models/load", &replacement.to_string()).0,
        202
    );
    let ready = server.wait_state("ready");
    assert_ne!(ready["instance_id"], failed["instance_id"]);
    assert_eq!(ready["model"], "second");
    assert_eq!(ready["max_seq_len"], 48);
    assert_eq!(ready["load"]["stage"], "ready");
    assert!(ready["load"]["error"].is_null());
    assert_eq!(ready["runtime"]["recent"], json!([]));
    assert_eq!(server.request("GET", &path, "").1, text);
    let (code, response) = server.request(
        "POST",
        &format!("{path}/responses"),
        r#"{"input":"t4","max_output_tokens":16}"#,
    );
    assert_eq!(code, 200, "{response}");
    assert_eq!(response["model"], "second");
    assert_eq!(response["usage"]["input_tokens_details"]["cached_tokens"], 0);
    let continued = server.request("GET", &path, "").1;
    let (code, unloaded) = server.request("POST", "/api/models/unload", "{}");
    assert_eq!(code, 200);
    assert_eq!(unloaded["state"], "idle");
    assert!(unloaded["device"].is_null());
    assert!(unloaded["runtime"]["cache"].is_null());
    assert_eq!(server.request("GET", &path, "").1, continued);
    // Reloading the same source is a distinct instance, even after an unload.
    assert_eq!(
        server.request("POST", "/api/models/load", &replacement.to_string()).0,
        202
    );
    let reloaded = server.wait_state("ready");
    assert_ne!(reloaded["instance_id"], ready["instance_id"]);
    #[cfg(unix)]
    server.shutdown(); // A recovered load must not leave a sticky failure exit.
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn admitted_body_readers_block_unload_and_replacement_before_any_decoder_lane() {
    let server = Server::start();
    let original = server.wait_state("ready");
    let pending = (0..4).map(|_| server.hold_body()).collect::<Vec<_>>();
    let busy = server.request("GET", "/api/status", "").1;
    assert_eq!(busy["runtime"]["active_lanes"], 0);
    assert_eq!(busy["instance_requests"], 4);
    for (path, body) in [
        ("/api/models/unload", "{}".to_owned()),
        ("/api/models/load", server.load_request("other", 32).to_string()),
    ] {
        let (code, error) = server.request("POST", path, &body);
        assert_eq!(code, 409, "{error}");
        assert_eq!(error["error"]["code"], "model_busy");
        assert_eq!(server.wait_state("ready")["instance_id"], original["instance_id"]);
    }
    let mut invalid = br#"{"model":"missing","input":"t1"}"#.to_vec();
    invalid.resize(1000, b' ');
    for mut connection in pending {
        connection.write_all(&invalid).unwrap();
        assert_eq!(receive(connection).0, 404);
    }
    assert_eq!(server.request("POST", "/api/models/unload", "{}").0, 200);
    server.wait_state("idle");
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn terminal_remains_available_after_failed_load_and_http_retry() {
    use std::io::BufRead;
    let mut server = Server::start_unloaded(&["--stdin-json"], true);
    let stdout = server.child.stdout.take().unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in std::io::BufReader::new(stdout).lines() {
            if sender.send(line.unwrap()).is_err() {
                break;
            }
        }
    });
    let event = || -> Value {
        serde_json::from_str(
            &receiver
                .recv_timeout(Duration::from_secs(10))
                .expect("terminal stopped responding"),
        )
        .unwrap()
    };
    server
        .child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"{\"type\":\"message\",\"input\":\"t1\"}\n")
        .unwrap();
    assert_eq!(event()["error"]["code"], "model_not_loaded");
    let mut missing = server.load_request("missing", 32);
    missing["model"] = server.root.join("missing").to_str().unwrap().into();
    assert_eq!(server.request("POST", "/api/models/load", &missing.to_string()).0, 202);
    server.wait_state("error");
    assert_eq!(event()["error"]["code"], "model_failed");
    assert_eq!(
        server
            .request(
                "POST",
                "/api/models/load",
                &server.load_request("recovered", 32).to_string()
            )
            .0,
        202
    );
    server.wait_state("ready");
    server
        .child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"{\"type\":\"message\",\"input\":\"t3\",\"max_output_tokens\":16}\n")
        .unwrap();
    loop {
        let value = event();
        assert_ne!(value["type"], "error", "{value}");
        if value["type"] == "response.done" {
            assert_eq!(value["response"]["model"], "recovered");
            break;
        }
    }
    drop(server.child.stdin.take());
    server.shutdown();
    reader.join().unwrap();
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn one_serve_binary_selects_each_architecture_and_streams_independent_requests() {
    for name in ["smollm3", "qwen3_5", "gemma4"] {
        let mut server = Server::start_model(name, &[], false, Some(32));
        let (_, status) = server.request("GET", "/api/status", "");
        let configuration = &status["configuration"];
        let caps = &configuration["capabilities"];
        let expected = if name == "gemma4" {
            clumsy_transformer::decoder::KvFormat::Bf16
        } else {
            clumsy_transformer::decoder::KvFormat::default()
        };
        assert_eq!(
            configuration["effective"]["settings"]["kv_format"],
            expected.to_string()
        );
        assert_eq!(caps["default_kv_format"], expected.to_string());
        let q8_available = clumsy_transformer::decoder::KvFormat::Q8_0.is_compiled();
        assert_eq!(caps["build"]["ggml"], q8_available);
        assert_eq!(caps["device_validation"], "required");
        assert_eq!(caps["resident_placement"], name == "smollm3");
        assert_eq!(caps["streamed_weights"], matches!(name, "smollm3" | "qwen3_5"));
        for choice in caps["kv_formats"].as_array().unwrap() {
            let allowed = match choice["format"].as_str().unwrap() {
                "bf16" | "fp8" | "turboquant:K:V" => true,
                "q8_0" => q8_available,
                _ => panic!("unexpected KV choice: {choice}"),
            };
            assert_eq!(choice["allowed"], allowed, "{name}: {choice}");
            assert_eq!(choice["reason"].is_null(), allowed, "{name}: {choice}");
        }
        let spec = json!({"model":"tiny","input":"t1 t3 t10","max_output_tokens":16,"stream":true});
        let a = server.send("POST", "/v1/responses", &spec.to_string());
        let b = server.send("POST", "/v1/responses", &spec.to_string());
        for connection in [a, b] {
            let (status, _, stream) = receive_text(connection);
            assert_eq!(status, 200, "{name}: {stream}");
            assert!(stream.contains("response.output_text.done"), "{name}: {stream}");
            assert!(
                stream.contains("response.completed") || stream.contains("response.incomplete"),
                "{name}: {stream}"
            );
            assert!(!stream.contains("response.failed"), "{name}: {stream}");
        }
        drop(server.send("POST", "/v1/responses", &spec.to_string()));
        let (status, response) = server.request(
            "POST",
            "/v1/responses",
            &json!({"model":"tiny","input":"t6 t4","max_output_tokens":16}).to_string(),
        );
        assert_eq!(status, 200, "{name}: {response}");
        assert_ne!(response["status"], "failed");
        #[cfg(unix)]
        server.shutdown();
    }
}
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn streamed_configuration_reports_observed_placement() {
    for family in ["smollm3", "qwen3_5"] {
        check_streamed_placement(family);
    }
}
fn check_streamed_placement(family: &str) {
    for source in [&["--disk-weights"][..], &["--host-weight-budget-mib", "64"][..]] {
        let mut args = vec!["--weight-budget-mib", "64", "--kv-format", "bf16"];
        args.extend_from_slice(source);
        let server = Server::start_model(family, &args, false, Some(32));
        let (_, status) = server.request("GET", "/api/status", "");
        assert!(status["load"]["resource_bundle"].is_null());
        assert_eq!(status["configuration"]["capabilities"]["tools"]["supported"], false);
        let requested = &status["configuration"]["requested"]["placement"];
        let observed = &status["configuration"]["effective"]["placement"];
        assert_eq!(requested["format"], "clumsy.placement.v1");
        assert_eq!(requested["default_residency"], "resident");
        assert_eq!(requested["host_cache_bytes"], 0);
        assert_eq!(requested["pin_host_cache"], false);
        assert_eq!(observed["format"], "clumsy.resolved-placement.v1");
        let groups = observed["groups"].as_array().unwrap();
        assert!(groups.iter().any(|group| group["residency"] == "streamed"));
        let resident = groups.iter().filter(|group| group["residency"] == "resident").count();
        let load = &status["load"];
        assert_eq!(load["completed_groups"], resident);
        assert_eq!(load["total_groups"], resident);
        let weights = load["weights"].as_array().unwrap();
        assert_eq!(weights.len(), groups.len());
        for group in groups {
            let weight = weights.iter().find(|weight| weight["name"] == group["id"]).unwrap();
            let expected = if group["residency"] == "resident" {
                "ready"
            } else {
                "pending"
            };
            assert_eq!(weight["state"], expected, "{group}");
        }
        assert!(observed.get("weight_blocks").is_none());
        assert!(
            observed["weight_budgets"]
                .as_object()
                .unwrap()
                .values()
                .any(|budget| *budget == 64 * 1024 * 1024)
        );
        let host_bytes = status["runtime"]["weight_memory"]["cache"]["host_bytes"]
            .as_u64()
            .unwrap();
        assert_eq!(host_bytes > 0, source[0] == "--host-weight-budget-mib");
        let (code, response) = server.request(
            "POST",
            "/v1/responses",
            &json!({"model":"tiny","input":"t1","max_output_tokens":16}).to_string(),
        );
        assert_eq!(code, 200, "{response}");
    }
}

fn receive(mut connection: TcpStream) -> (u16, Value) {
    let mut bytes = Vec::new();
    connection.read_to_end(&mut bytes).unwrap();
    let split = bytes.windows(4).position(|window| window == b"\r\n\r\n").unwrap();
    let headers = clumsy_simd::utf8::from_utf8(&bytes[..split]).unwrap();
    let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
    assert!(headers.to_ascii_lowercase().contains("content-type: application/json"));
    (status, serde_json::from_slice(&bytes[split + 4..]).unwrap())
}
fn receive_text(mut connection: TcpStream) -> (u16, String, String) {
    let mut bytes = Vec::new();
    connection.read_to_end(&mut bytes).unwrap();
    let split = bytes.windows(4).position(|window| window == b"\r\n\r\n").unwrap();
    let headers = clumsy_simd::utf8::from_utf8(&bytes[..split]).unwrap().to_owned();
    let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
    let mut body = &bytes[split + 4..];
    let mut output = Vec::new();
    if headers.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        loop {
            let end = body.windows(2).position(|window| window == b"\r\n").unwrap();
            let length = usize::from_str_radix(
                clumsy_simd::utf8::from_utf8(&body[..end])
                    .unwrap()
                    .split(';')
                    .next()
                    .unwrap(),
                16,
            )
            .unwrap();
            body = &body[end + 2..];
            if length == 0 {
                break;
            }
            output.extend_from_slice(&body[..length]);
            body = &body[length + 2..];
        }
    } else {
        output.extend_from_slice(body);
    }
    (status, headers, clumsy_simd::utf8::from_utf8_owned(output).unwrap())
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn qwen_serving_allocates_the_model_default_or_explicit_kv() {
    use clumsy_transformer::decoder::KvFormat;

    let allocated = |args: &[&str]| {
        let server = Server::start_model("qwen3_5", args, false, Some(32));
        let (status, state) = server.request("GET", "/api/status", "");
        assert_eq!(status, 200);
        let bytes = state["runtime"]["cache"]["allocated_bytes"].as_u64().unwrap();
        assert!(bytes > 0);
        bytes
    };
    let default = allocated(&[]);
    let dense = allocated(&["--kv-format", "bf16"]);
    if KvFormat::default() == KvFormat::Q8_0 {
        let q8 = allocated(&["--kv-format", "q8_0"]);
        assert_eq!(default, q8);
        assert_ne!(dense, q8);
    } else {
        assert_eq!(default, dense);
    }
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn configuration_resolution_is_read_only_and_distinguishes_loaded_settings() {
    use clumsy_transformer::decoder::KvFormat;
    let mut owner = Server::start();
    owner.stop();
    let profiles = owner.root.join("profiles");
    let directory = profiles.join("model");
    fs::create_dir_all(&directory).unwrap();
    let settings_path = directory.join("settings.json");
    let mut settings = json!({
        "format":"clumsy.inference.settings.v1", "device":"cpu", "max_seq_len":null,
        "kv_format":null, "lanes":1, "prefill_chunk_size":4,
        "source":{"kind":"local", "id":"/stale/location/model"}
    });
    fs::write(&settings_path, settings.to_string()).unwrap();
    fs::write(directory.join("placement.json"), r#"{"format":"clumsy.placement.v1"}"#).unwrap();
    fs::write(
        directory.join("generation_config.json"),
        r#"{"temperature":0.7,"top_p":0.9}"#,
    )
    .unwrap();
    let mut server = Server::start_configured(&["--profiles-dir", profiles.to_str().unwrap()], false, None);
    let model = server.root.join("model");
    let (_, status) = server.request("GET", "/api/status", "");
    let configuration = status["configuration"].clone();
    assert_eq!(status["ready"], true);
    assert_eq!(configuration["saved"]["settings"]["lanes"], 1);
    assert_eq!(configuration["requested"]["settings"]["lanes"], 2);
    assert_eq!(configuration["effective"]["settings"]["lanes"], 2);
    assert!(configuration["requested"]["settings"]["max_seq_len"].is_null());
    assert_eq!(configuration["effective"]["settings"]["max_seq_len"], 64);
    assert!(configuration["requested"]["settings"]["kv_format"].is_null());
    assert_eq!(
        configuration["effective"]["settings"]["kv_format"],
        KvFormat::default().to_string()
    );
    assert_eq!(
        configuration["effective"]["generation"],
        json!({"temperature":0.7,"top_p":0.9})
    );
    assert_eq!(
        configuration["requested"]["settings"]["source"]["id"],
        model.to_str().unwrap()
    );

    // The optional CLI preload and an API replacement must admit the same
    // saved policy, explicit overrides and effective owner configuration.
    let request = json!({"model":model,"served_model_name":"tiny",
        "overrides":{"device":"cpu","lanes":2,"prefill_chunk_size":1,"max_seq_len":null}});
    assert_eq!(server.request("POST", "/api/models/load", &request.to_string()).0, 202);
    let reloaded = server.wait_state("ready");
    assert_ne!(reloaded["instance_id"], status["instance_id"]);
    assert_eq!(reloaded["configuration"]["requested"], configuration["requested"]);
    assert_eq!(reloaded["configuration"]["effective"], configuration["effective"]);

    // A preview sees current disk preferences; the active model retains its
    // admitted snapshot until an actual reload is requested.
    settings["max_seq_len"] = json!(24);
    settings["kv_format"] = json!("bf16");
    fs::write(&settings_path, settings.to_string()).unwrap();
    let before: Vec<_> = ["settings.json", "placement.json", "generation_config.json"]
        .into_iter()
        .map(|name| (name, fs::read(directory.join(name)).unwrap()))
        .collect();
    let (code, inherited) = server.request("POST", "/api/models/resolve", &json!({"model":model}).to_string());
    assert_eq!(code, 200, "{inherited}");
    assert_eq!(inherited["requested"]["settings"]["max_seq_len"], 24);
    assert_eq!(inherited["requested"]["settings"]["kv_format"], "bf16");
    assert_eq!(inherited["requested"]["settings"]["lanes"], 1);
    assert!(inherited["effective"].is_null() && inherited["capabilities"].is_null());

    let (code, reset) = server.request("POST", "/api/models/resolve", &json!({
        "model":model, "offline":false,
        "overrides":{"max_seq_len":null, "kv_format":null, "placement":null, "weight_streaming":null, "weight_block_mib":0}
    }).to_string());
    assert_eq!(code, 200, "{reset}");
    assert_eq!(reset["saved"]["settings"]["max_seq_len"], 24);
    assert!(reset["requested"]["settings"]["max_seq_len"].is_null());
    assert!(reset["requested"]["settings"]["kv_format"].is_null());
    assert!(reset["requested"]["placement"]["weight_blocks"].is_null());
    assert!(reset["requested"]["settings"]["weight_streaming"].is_null());
    for body in [
        json!({"model":model, "overrides":{"lanes":5}}),
        json!({"model":model, "overrides":{"lanes":null}}),
        json!({"model":model, "overrides":{"max_seq_len":1}}),
        json!({"model":model, "overrides":{"typo":true}}),
        json!({"model":model, "save_profile":true}),
    ] {
        let (code, error) = server.request("POST", "/api/models/resolve", &body.to_string());
        assert_eq!(code, 400, "{body}: {error}");
    }
    let cache = owner.root.join("unused-hub-cache");
    let (code, fresh) = server.request(
        "POST",
        "/api/models/resolve",
        &json!({
            "model":"configuration-tests/not-downloaded", "cache_dir":cache
        })
        .to_string(),
    );
    assert_eq!(code, 200, "{fresh}");
    assert!(fresh["saved"]["settings"].is_null());
    assert!(!cache.exists());
    assert!(!profiles.join("configuration-tests/not-downloaded").exists());
    assert_eq!(server.request("GET", "/api/models/resolve", "").0, 405);
    for (name, bytes) in before {
        assert_eq!(fs::read(directory.join(name)).unwrap(), bytes, "{name}");
    }
    let (_, after) = server.request("GET", "/api/status", "");
    assert_eq!(after["configuration"], configuration);
    assert_eq!(after["ready"], true);
    server.stop();

    let initialized = owner.root.join("initialized-profiles");
    let mut server = Server::start_configured(&["--profiles-dir", initialized.to_str().unwrap()], false, None);
    let (_, status) = server.request("GET", "/api/status", "");
    let saved: Value = serde_json::from_slice(&fs::read(initialized.join("model/settings.json")).unwrap()).unwrap();
    assert_eq!(status["configuration"]["saved"]["settings"], saved);
    assert!(!status["configuration"]["saved"]["placement"].is_null());
    assert!(!status["configuration"]["saved"]["generation"].is_null());
    server.stop();
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn dashboard_status_sessions_and_sse_use_the_loaded_service() {
    let mut server = Server::start();
    let (status, headers, html) = receive_text(server.send("GET", "/", ""));
    assert_eq!(status, 200);
    assert!(headers.to_ascii_lowercase().contains("content-security-policy:"));
    assert!(html.contains("Clumsy Studio"));
    assert!(html.contains("x-data=\"clumsy\""));
    assert!(html.contains("vendor/alpine-csp-3.17.5.min.js"));
    assert!(!headers.contains("unsafe-eval"));
    assert!(!headers.contains("unsafe-inline"));
    for (path, expected) in [
        ("/app.js", "studioComponent"),
        ("/style.css", "color-scheme: dark"),
        ("/vendor/Lucide-LICENSE.txt", "Feather"),
        ("/vendor/alpine-csp-3.17.5.min.js", "3.17.5"),
        ("/vendor/licenses.txt", "Caleb Porzio"),
    ] {
        let (status, headers, asset) = receive_text(server.send("GET", path, ""));
        assert_eq!(status, 200, "{path}");
        assert!(headers.to_ascii_lowercase().contains("x-content-type-options: nosniff"));
        assert!(asset.contains(expected), "{path}");
    }
    for path in ["/dashboard.js", "/manager.js", "/preview.html", "/mock.js"] {
        assert_eq!(server.request("GET", path, "").0, 404);
    }
    let (_, state) = server.request("GET", "/api/status", "");
    assert_eq!(state["ready"], true);
    assert!(state["device_memory"].is_null());
    assert!(state["runtime"]["cache"]["allocated_bytes"].as_u64().unwrap() > 0);
    assert_eq!(state["load"]["completed_groups"], state["load"]["total_groups"]);
    let spec = json!({"model":"tiny","input":[{"role":"user","content":[{"type":"input_text","text":"t1"}]}],"max_output_tokens":16,"stream":true});
    let (status, headers, text) = receive_text(server.send("POST", "/v1/responses", &spec.to_string()));
    assert_eq!(status, 200);
    assert!(headers.contains("text/event-stream"));
    let events = text
        .split("\n\n")
        .filter(|frame| !frame.is_empty())
        .map(|frame| {
            serde_json::from_str::<Value>(frame.lines().find_map(|line| line.strip_prefix("data: ")).unwrap()).unwrap()
        })
        .collect::<Vec<_>>();
    assert_eq!(events[0]["type"], "response.created");
    for (index, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], index);
        assert!(!event["type"].as_str().unwrap().starts_with("clumsy."));
    }
    let deltas = events
        .iter()
        .filter(|event| event["type"] == "response.output_text.delta")
        .map(|event| event["delta"].as_str().unwrap())
        .collect::<String>();
    let final_response = &events.last().unwrap()["response"];
    assert!(matches!(
        final_response["status"].as_str(),
        Some("completed" | "incomplete")
    ));
    assert_eq!(
        deltas,
        final_response["output"][0]["content"][0]["text"].as_str().unwrap()
    );
    let (status, session) = server.request(
        "POST",
        "/api/sessions",
        r#"{"auto_compact":false,"max_output_tokens":16}"#,
    );
    assert_eq!(status, 201);
    let id = session["id"].as_str().unwrap();
    let (status, turn) = server.request("POST", &format!("/api/sessions/{id}/responses"), r#"{"input":"t1"}"#);
    assert_eq!(status, 200, "{turn}");
    assert_eq!(turn["clumsy"]["session_id"], id);
    assert!(turn["clumsy"]["metrics"]["ttft_ms"].is_number());
    let (_, history) = server.request("GET", &format!("/api/sessions/{id}"), "");
    assert_eq!(history["revision"], 1);
    assert_eq!(history["messages"].as_array().unwrap().len(), 2);
    assert_eq!(server.request("DELETE", &format!("/api/sessions/{id}"), "").0, 200);
    assert_eq!(server.request("GET", &format!("/api/sessions/{id}"), "").0, 404);
    #[cfg(unix)]
    server.shutdown();
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn small_model_uses_its_context_limit_and_serves_without_compaction() {
    let mut server = Server::start_configured(&[], false, None);
    let (_, state) = server.request("GET", "/api/status", "");
    assert_eq!(state["max_seq_len"], 64);
    assert_eq!(state["compaction"]["supported"], false);
    assert_eq!(state["compaction"]["max_output_tokens"], 1024);
    assert!(state["compaction"]["reason"].as_str().unwrap().contains("1024"));
    let (status, session) = server.request(
        "POST",
        "/api/sessions",
        r#"{"max_output_tokens":16,"auto_compact":true}"#,
    );
    assert_eq!(status, 201);
    assert_eq!(session["settings"]["auto_compact"], true);
    let id = session["id"].as_str().unwrap();
    let (status, turn) = server.request("POST", &format!("/api/sessions/{id}/responses"), r#"{"input":"t1"}"#);
    assert_eq!(status, 200, "{turn}");
    let (_, before) = server.request("GET", &format!("/api/sessions/{id}"), "");
    let (status, error) = server.request("POST", &format!("/api/sessions/{id}/compact"), "{}");
    assert_eq!(status, 400);
    assert_eq!(error["error"]["code"], "compaction_unsupported");
    assert_eq!(server.request("GET", &format!("/api/sessions/{id}"), "").1, before);
    #[cfg(unix)]
    server.shutdown();
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn openai_mounts_share_routes_streaming_and_round_trip_messages() {
    let mut server = Server::start_configured(&[], false, None);
    for base in ["/api/openai/v1", "/api/openai", "/v1"] {
        let (status, models) = server.request("GET", &format!("{base}/models?ignored=1"), "");
        assert_eq!(status, 200);
        assert_eq!(models["data"][0]["id"], "tiny");
        let spec = json!({"model":"tiny","input":"t1","max_output_tokens":16});
        let (status, response) = server.request("POST", &format!("{base}/responses"), &spec.to_string());
        assert_eq!(status, 200, "{response}");
        assert!(response.get("clumsy").is_none());
        let mut history = response["output"].as_array().unwrap().clone();
        history.push(json!({"role":"user","content":"t3"}));
        let (status, _, stream) = receive_text(server.send(
            "POST",
            &format!("{base}/responses"),
            &json!({"model":"tiny","input":history,"max_output_tokens":16,"stream":true}).to_string(),
        ));
        assert_eq!(status, 200);
        assert!(stream.contains("response.output_text.delta"));
        assert!(!stream.contains("clumsy."));
        let (status, error) = server.request(
            "POST",
            &format!("{base}/responses/compact"),
            &json!({"model":"tiny","input":response["output"]}).to_string(),
        );
        assert_eq!(status, 400);
        assert_eq!(error["error"]["code"], "compaction_unsupported");
        let (status, headers, _) = receive_text(server.send("GET", &format!("{base}/responses"), ""));
        assert_eq!(status, 405);
        assert!(headers.to_ascii_lowercase().contains("allow: post"));
        for (origin, media, expected) in [
            ("http://foreign.example", "application/json", 403),
            ("", "text/plain", 415),
        ] {
            let mut connection = TcpStream::connect(server.address).unwrap();
            connection.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let origin = if origin.is_empty() {
                String::new()
            } else {
                format!("Origin: {origin}\r\n")
            };
            write!(connection,"POST {base}/responses HTTP/1.1\r\nHost: {}\r\n{origin}Content-Type: {media}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",server.address).unwrap();
            assert_eq!(receive(connection).0, expected);
        }
    }
    for path in [
        "/api/openaiish/models",
        "/api/openai/v1/api/status",
        "/api/openai/api/sessions",
        "/api/sessions//responses",
        "/api/sessions/id/compact/extra",
        "/v1/responses/",
    ] {
        assert_eq!(server.request("GET", path, "").0, 404, "{path}");
    }
    let (status, headers, _) = receive_text(server.send("PUT", "/api/sessions/anything", ""));
    assert_eq!(status, 405);
    assert!(headers.to_ascii_lowercase().contains("allow: get, delete"));
    let (_, state) = server.request("GET", "/api/status", "");
    assert_eq!(state["accepted_requests"], 0);
    assert_eq!(state["sessions"], json!([]));
    #[cfg(unix)]
    server.shutdown();
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn terminal_json_and_http_share_history_and_eof_keeps_http_running() {
    use std::io::BufRead;
    let mut server = Server::start_with(&["--stdin-json"], true);
    let (_, session) = server.request(
        "POST",
        "/api/sessions",
        r#"{"auto_compact":false,"max_output_tokens":16}"#,
    );
    let id = session["id"].as_str().unwrap();
    let stdout = server.child.stdout.take().unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in std::io::BufReader::new(stdout).lines() {
            if sender.send(line.unwrap()).is_err() {
                break;
            }
        }
    });
    let input = json!({"type":"message","session_id":id,"input":"t1 😀","max_output_tokens":16}).to_string() + "\n";
    for part in input.as_bytes().chunks(3) {
        server.child.stdin.as_mut().unwrap().write_all(part).unwrap();
    }
    let mut text = String::new();
    loop {
        let line = receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("terminal did not produce a bounded response");
        let event: Value = serde_json::from_str(&line).unwrap();
        assert_ne!(event["type"], "error", "{event}");
        if event["type"] == "response.output_text.delta" {
            text.push_str(event["delta"].as_str().unwrap());
        }
        if event["type"] == "response.done" {
            assert_eq!(event["session_id"], id);
            assert_eq!(event["response"]["output"][0]["content"][0]["text"], text);
            break;
        }
    }
    let (_, history) = server.request("GET", &format!("/api/sessions/{id}"), "");
    assert_eq!(history["revision"], 1);
    assert_eq!(history["messages"][0]["content"], "t1 😀");
    let (status, answer) = server.request(
        "POST",
        &format!("/api/sessions/{id}/responses"),
        r#"{"input":"t3","max_output_tokens":16}"#,
    );
    assert_eq!(status, 200, "{answer}");
    let (_, history) = server.request("GET", &format!("/api/sessions/{id}"), "");
    assert_eq!(history["revision"], 2);
    drop(server.child.stdin.take());
    assert_eq!(server.request("GET", "/health", "").0, 200);
    server.shutdown();
    reader.join().unwrap();
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn idle_stdin_is_cancellable_and_stdio_only_drains_final_unterminated_line() {
    let mut server = Server::start_with(&["--stdin-json"], true);
    server.shutdown();
    let mut child = Command::new(env!("CARGO_BIN_EXE_clumsy-inference"))
        .env_remove("CLUMSY_TRACE_FILE")
        .arg("serve")
        .arg(server.root.join("model"))
        .args([
            "--no-profile",
            "--no-http",
            "--stdin-json",
            "--max-seq-len",
            "32",
            "--served-model-name",
            "tiny",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"{\"type\":\"message\",\"input\":\"t1\",\"max_output_tokens\":16}\n{\"type\":\"message\",\"session_id\":\"missing\",\"input\":\"t2\",\"max_output_tokens\":16}\n{\"type\":\"message\",\"input\":\"t3\",\"max_output_tokens\":16}").unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            panic!("stdio-only EOF did not drain and exit");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let events = clumsy_simd::utf8::from_utf8_owned(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert!(events.iter().any(|event| event["type"] == "response.output_text.delta"));
    assert_eq!(events.last().unwrap()["type"], "response.done");
    assert_eq!(
        events.iter().filter(|event| event["type"] == "response.done").count(),
        2
    );
    assert!(events.iter().any(|event| event["error"]["code"] == "session_not_found"));
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn browser_origins_media_types_and_hosts_are_validated_before_admission() {
    let mut server = Server::start();
    for path in [
        "/no-such-route",
        "/api/status",
        "/api/sessions",
        "/api/models/resolve",
        "/api/models/defaults",
        "/api/models/load",
        "/api/models/unload",
        "/api/models/inspect",
        "/api/downloads",
        "/api/downloads/missing/cancel",
        "/api/downloads/missing/retry",
    ] {
        for (host, origin, content_type, expected) in [
            (
                server.address.to_string(),
                Some("http://foreign.example"),
                "text/plain",
                403,
            ),
            (server.address.to_string(), None, "text/plain", 415),
            ("rebinding.example".into(), None, "application/json", 421),
        ] {
            let mut connection = TcpStream::connect(server.address).unwrap();
            connection.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let origin = origin.map(|value| format!("Origin: {value}\r\n")).unwrap_or_default();
            let body = r#"{"auto_compact":false}"#;
            write!(connection,"POST {path} HTTP/1.1\r\nHost: {host}\r\n{origin}Content-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
            let (status, error) = receive(connection);
            assert_eq!(status, expected, "{error}");
        }
    }
    let (_, status) = server.request("GET", "/api/status", "");
    assert_eq!(status["accepted_requests"], 0);
    assert_eq!(status["sessions"], json!([]));
    #[cfg(unix)]
    server.shutdown();
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn optional_stdin_setup_and_real_protocol_failures_have_distinct_outcomes() {
    let mut server = Server::start();
    server.shutdown();
    let command = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_clumsy-inference"));
        command
            .env_remove("CLUMSY_TRACE_FILE")
            .arg("serve")
            .arg(server.root.join("model"))
            .args(["--no-profile", "--no-http", "--stdin-json", "--max-seq-len", "32"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        command
    };
    let (read, _write) = std::os::unix::net::UnixStream::pair().unwrap();
    let descriptor: std::os::fd::OwnedFd = read.into();
    let output = command().stdin(Stdio::from(descriptor)).output().unwrap();
    assert!(output.status.success(), "unavailable stdin must be optional");
    assert!(output.stdout.is_empty());
    let mut child = command().stdin(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(&[0xff, b'\n']).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success(), "malformed UTF-8 is a real protocol failure");
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn admission_bounds_body_readers_and_releases_invalid_requests() {
    let mut server = Server::start();
    let pending = (0..4).map(|_| server.hold_body()).collect::<Vec<_>>();
    let spec = json!({"model":"tiny","input":"t1","max_output_tokens":16}).to_string();
    assert_eq!(server.request("POST", "/v1/responses", &spec).0, 429);
    let mut invalid = br#"{"model":"missing","input":"t1"}"#.to_vec();
    invalid.resize(1000, b' ');
    for mut connection in pending {
        connection.write_all(&invalid).unwrap();
        assert_eq!(receive(connection).0, 404);
    }
    assert_eq!(server.request("POST", "/v1/responses", &spec).0, 200);
    #[cfg(unix)]
    server.shutdown();
}

#[cfg(unix)]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn one_sigint_stops_the_server_during_connection_traffic() {
    use std::sync::{
        Arc,
        atomic::{
            AtomicBool,
            Ordering,
        },
    };
    let mut server = Server::start();
    let running = Arc::new(AtomicBool::new(true));
    let flag = running.clone();
    let address = server.address;
    let traffic = std::thread::spawn(move || {
        while flag.load(Ordering::Relaxed) {
            if let Ok(mut connection) = TcpStream::connect_timeout(&address, Duration::from_millis(100)) {
                let _ = connection.set_write_timeout(Some(Duration::from_millis(100)));
                let _ = connection.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            }
        }
    });
    std::thread::sleep(Duration::from_millis(100));
    let signal = Command::new("kill")
        .args(["-INT", &server.child.id().to_string()])
        .status();
    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        let status = server.child.try_wait().unwrap();
        if status.is_some() || Instant::now() >= deadline {
            break status;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    running.store(false, Ordering::Relaxed);
    traffic.join().unwrap();
    assert!(signal.unwrap().success());
    assert!(
        status.is_some_and(|status| status.success()),
        "one SIGINT did not stop the busy server"
    );
}

#[cfg(target_os = "linux")]
fn profile_command(server: &Server, model: &std::path::Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_clumsy-inference"));
    command
        .arg("serve")
        .arg(model)
        .args(["--stdin-json", "--no-http"])
        .env("XDG_CONFIG_HOME", server.root.join("config"))
        .env_remove("CLUMSY_PLACEMENT")
        .env_remove("CLUMSY_TRACE_FILE")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}
#[cfg(target_os = "linux")]
fn profile_output(mut command: Command, success: bool) -> std::process::Output {
    let mut child = command.spawn().unwrap();
    let _ = child.stdin.take().unwrap().write_all(b"{\"type\":\"session.create\",\"max_output_tokens\":16,\"auto_compact\":false}\n{\"type\":\"message\",\"input\":\"t1\"}\n");
    let deadline = Instant::now() + Duration::from_secs(30);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            panic!("profile run did not drain and exit");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().unwrap();
    assert_eq!(
        output.status.success(),
        success,
        "{}",
        clumsy_simd::utf8::from_utf8_lossy(&output.stderr)
    );
    if success {
        let events: Vec<Value> = clumsy_simd::utf8::from_utf8_lossy(&output.stdout)
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(!events.iter().any(|event| event["type"] == "error"), "{events:?}");
        assert!(
            events
                .iter()
                .any(|event| event["type"] == "response.done" && event["response"]["status"] != "failed"),
            "{events:?}"
        );
    }
    output
}

#[cfg(all(target_os = "linux", feature = "fastrace"))]
fn assert_profile_trace(path: &std::path::Path, loaded: bool, saved: bool) {
    let records: Vec<Value> = fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for (name, expected) in [
        ("inference.profile.resolve", 1),
        ("inference.load", usize::from(loaded)),
        ("inference.profile.save", usize::from(saved)),
    ] {
        let spans: Vec<_> = records.iter().filter(|record| record["name"] == name).collect();
        assert_eq!(spans.len(), expected, "missing or repeated phase {name}: {records:?}");
        for span in spans {
            assert_eq!(span["parent_id"], "0000000000000000", "phase must be a bounded root");
            assert_ne!(span["trace_id"], "00000000000000000000000000000000");
            if name.starts_with("inference.profile.") {
                assert!(
                    !span.to_string().contains(path.parent().unwrap().to_str().unwrap()),
                    "profile span exposed a private fixture path: {span}"
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn native_checkpoints_serve_with_separate_chat_assets_and_local_profiles() {
    let mut server = Server::start();
    server.shutdown();
    let assets = server.root.join("model");
    let native = server.root.join("native");
    let single = server.root.join("single").join("trained.safetensors");
    fs::create_dir_all(single.parent().unwrap()).unwrap();
    let index = clumsy_tensor::block_on(async {
        let model = clumsy_transformer::AutoTransformerModel::load(
            &assets,
            clumsy_nn::Device::Cpu,
            clumsy_transformer::decoder::DecoderConfig {
                max_seq_len: 32,
                ..Default::default()
            },
        )
        .await?;
        let report = model
            .export(
                &native,
                clumsy_transformer::TransformerExport::Shards(Default::default()),
            )
            .await?;
        let store =
            clumsy_nn::VarStore::load(&report.index, clumsy_nn::Device::Cpu, clumsy_nn::LoadMode::Inference).await?;
        model.config().save_with_state(&store, &single).await?;
        Ok::<_, anyhow::Error>(report.index)
    })
    .unwrap();
    let text = |output: &std::process::Output| -> String {
        String::from_utf8_lossy(&output.stdout)
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .find(|event| event["type"] == "response.done")
            .unwrap()["response"]["output"][0]["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let mut baseline = profile_command(&server, &assets);
    baseline.args(["--no-profile", "--max-seq-len", "32"]);
    let expected = text(&profile_output(baseline, true));
    assert!(!expected.is_empty());
    let profile = server.root.join("config/clumsy-inference/profiles/trained.safetensors");
    let output = profile_output(profile_command(&server, &single), false);
    assert!(String::from_utf8_lossy(&output.stderr).contains("--chat-assets DIR"));
    assert!(!profile.exists(), "missing chat assets must not initialize a profile");
    let mut command = profile_command(&server, &single);
    command.arg("--chat-assets").arg(&assets).args(["--max-seq-len", "32"]);
    assert_eq!(text(&profile_output(command, true)), expected);
    let settings: Value = serde_json::from_slice(&fs::read(profile.join("settings.json")).unwrap()).unwrap();
    assert_eq!(settings["source"]["kind"], "local");
    assert_eq!(settings["source"]["id"], single.to_str().unwrap());
    assert_eq!(settings["max_seq_len"], 32);
    assert!(
        settings.get("chat_assets").is_none(),
        "chat asset overrides are invocation-only"
    );
    for name in ["tokenizer.json", "chat_template.jinja"] {
        fs::copy(assets.join(name), native.join(name)).unwrap();
    }
    for path in [&index, &native] {
        let mut command = profile_command(&server, path);
        command.args(["--max-seq-len", "32"]);
        assert_eq!(text(&profile_output(command, true)), expected);
    }
    let plain = server.root.join("plain.safetensors");
    fs::copy(assets.join("model.safetensors"), &plain).unwrap();
    let mut command = profile_command(&server, &plain);
    command.arg("--chat-assets").arg(&assets);
    profile_output(command, false);
    assert!(
        !server
            .root
            .join("config/clumsy-inference/profiles/plain.safetensors")
            .exists()
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn export_cli_bundles_each_architecture_for_offline_source_independent_serving() {
    for name in ["smollm3", "qwen3_5", "gemma4"] {
        let mut server = Server::start_model(name, &[], false, Some(32));
        server.shutdown();
        let original = server.root.join("model");
        let text = |output: &std::process::Output| -> String {
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .find(|event| event["type"] == "response.done")
                .unwrap()["response"]["output"][0]["content"][0]["text"]
                .as_str()
                .unwrap()
                .to_owned()
        };
        let serve = |path: &std::path::Path| {
            let mut command = profile_command(&server, path);
            command.args(["--no-profile", "--offline", "--max-seq-len", "32"]);
            command
        };
        let export = |input: &std::path::Path, output: &std::path::Path, assets: Option<&std::path::Path>| {
            let mut command = Command::new(env!("CARGO_BIN_EXE_clumsy-inference"));
            command
                .arg("export")
                .arg(input)
                .arg(output)
                .arg("--offline")
                .env_remove("CLUMSY_TRACE_FILE")
                .env_remove("CLUMSY_PLACEMENT")
                .env("XDG_CONFIG_HOME", server.root.join("config"));
            if let Some(assets) = assets {
                command.arg("--chat-assets").arg(assets);
            }
            command.output().unwrap()
        };
        let expected = text(&profile_output(serve(&original), true));
        assert!(!expected.is_empty());
        let bundle = server.root.join("bundle.safetensors");
        let exported = export(&original, &bundle, None);
        assert!(
            exported.status.success(),
            "{}",
            String::from_utf8_lossy(&exported.stderr)
        );
        let accepted = fs::read(&bundle).unwrap();
        let repeated = export(&original, &bundle, None);
        assert!(!repeated.status.success());
        assert!(String::from_utf8_lossy(&repeated.stderr).contains("already exists"));
        assert_eq!(fs::read(&bundle).unwrap(), accepted);
        let tokenizer = fs::read(original.join("tokenizer.json")).unwrap();
        let template = fs::read(original.join("chat_template.jinja")).unwrap();
        fs::remove_dir_all(&original).unwrap();
        let moved = server.root.join("moved");
        fs::create_dir(&moved).unwrap();
        let only = moved.join("only.safetensors");
        fs::rename(bundle, &only).unwrap();
        assert_eq!(fs::read_dir(&moved).unwrap().count(), 1);
        assert_eq!(text(&profile_output(serve(&only), true)), expected);
        if name == "smollm3" {
            let second = moved.join("second.safetensors");
            let exported = export(&only, &second, None);
            assert!(
                exported.status.success(),
                "{}",
                String::from_utf8_lossy(&exported.stderr)
            );
            assert_eq!(text(&profile_output(serve(&second), true)), expected);
            let override_assets = server.root.join("override");
            fs::create_dir(&override_assets).unwrap();
            fs::write(override_assets.join("tokenizer.json"), tokenizer).unwrap();
            let failed = moved.join("failed.safetensors");
            assert!(!export(&only, &failed, Some(&override_assets)).status.success());
            assert!(!failed.exists());
            fs::write(override_assets.join("chat_template.jinja"), "{% invalid %}").unwrap();
            let mut command = serve(&only);
            command.arg("--chat-assets").arg(&override_assets);
            profile_output(command, false);
            assert!(!export(&only, &failed, Some(&override_assets)).status.success());
            assert!(!failed.exists());
            fs::write(override_assets.join("chat_template.jinja"), template).unwrap();
            let exported = export(&only, &failed, Some(&override_assets));
            assert!(
                exported.status.success(),
                "{}",
                String::from_utf8_lossy(&exported.stderr)
            );
            assert_eq!(text(&profile_output(serve(&failed), true)), expected);
        }
        assert!(!server.root.join("config/clumsy-inference/profiles").exists());
    }
}

#[cfg(all(target_os = "linux", feature = "ggml"))]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn quantized_export_bundles_encode_projections_and_serve_without_source_assets() {
    use clumsy_tensor::bytes::to_le_bytes;

    for (name, expected) in [("smollm3", 28), ("qwen3_5", 15), ("gemma4", 24)] {
        let mut server = Server::start_model(name, &[], false, Some(32));
        server.shutdown();
        let original = server.root.join("model");
        // Keep the existing fixtures' architecture cases, but widen projection
        // rows to complete Q8 blocks without changing the reference fixtures.
        let mut config: Value = serde_json::from_slice(&fs::read(original.join("config.json")).unwrap()).unwrap();
        let dimensions = |size| match (name, size) {
            ("smollm3", 8) => 16,
            ("smollm3", 16 | 24) => 32,
            ("qwen3_5", 48) => 64,
            ("gemma4", 24) => 32,
            ("gemma4", 48) => 64,
            ("gemma4", 96) => 128,
            _ => size,
        };
        for field in ["hidden_size", "intermediate_size"] {
            config[field] = json!(dimensions(config[field].as_u64().unwrap() as usize));
        }
        fs::write(original.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        fs::write(original.join("generation_config.json"), r#"{"eos_token_id":[2,31]}"#).unwrap();
        clumsy_tensor::block_on(async {
            let mut archive = clumsy_nn::SourceArchive::open(original.join("model.safetensors")).await?;
            let descriptors = archive.tensors().clone();
            let mut widened = Vec::new();
            for (key, info) in descriptors {
                let tensor = archive.load_tensor(&key, &clumsy_nn::Device::Cpu).await?;
                let dtype = tensor.dtype();
                let values = tensor.to_dtype(clumsy_nn::DType::F32).await?;
                let shape = info.shape.iter().copied().map(dimensions).collect::<Vec<_>>();
                let data = values
                    .as_slice::<f32>()?
                    .iter()
                    .copied()
                    .cycle()
                    .take(shape.iter().product())
                    .collect::<Vec<_>>();
                let tensor = clumsy_nn::Tensor::from_slice(&data, &shape)?.to_dtype(dtype).await?;
                widened.push((key, tensor));
            }
            drop(archive);
            // Keep this an HF source. The model declares roles (including Gemma's
            // constant layer scales), not a synthetic all-parameter manifest.
            clumsy_nn::save_plain_safetensors(original.join("model.safetensors"), widened).await
        })
        .unwrap();
        let bundle = server.root.join("bundle.safetensors");
        let export = |input: &std::path::Path, output: &std::path::Path| {
            Command::new(env!("CARGO_BIN_EXE_clumsy-inference"))
                .arg("export")
                .arg(input)
                .arg(output)
                .args(["--offline", "--quantize-weight", "q8_0"])
                .env_remove("CLUMSY_TRACE_FILE")
                .env_remove("CLUMSY_PLACEMENT")
                .env("XDG_CONFIG_HOME", server.root.join("config"))
                .output()
                .unwrap()
        };
        let output = export(&original, &bundle);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert!(String::from_utf8_lossy(&output.stdout).contains(&format!("quantized={expected} ")));
        clumsy_tensor::block_on(async {
            let source =
                clumsy_transformer::PretrainedSource::resolve(original.to_str().unwrap(), Default::default()).await?;
            let target =
                clumsy_transformer::PretrainedSource::resolve(bundle.to_str().unwrap(), Default::default()).await?;
            assert_eq!(
                serde_json::to_value(source.load_chat_assets().await?)?,
                serde_json::to_value(target.load_chat_assets().await?)?
            );
            let archive = clumsy_nn::SourceArchive::open(&bundle).await?;
            let metadata = archive.state_metadata()?;
            let model: Value = serde_json::from_str(&metadata["clumsy.transformer.v1"])?;
            assert_eq!(model["generation_eos"], json!([2, 31]));
            let mut before = clumsy_nn::SourceArchive::open(original.join("model.safetensors")).await?;
            let after =
                clumsy_nn::VarStore::from_archive(archive, clumsy_nn::Device::Cpu, clumsy_nn::LoadMode::Inference)
                    .await?;
            let mut encoded = 0;
            for info in after.info() {
                let value = after.get(&info.name)?;
                let original = before.load_tensor(&info.name, &clumsy_nn::Device::Cpu).await?;
                assert_eq!(value.dtype(), original.dtype());
                assert_eq!(
                    value.layout().dims().collect::<Vec<_>>(),
                    original.layout().dims().collect::<Vec<_>>()
                );
                if let Some(format) = info.encoding {
                    assert_eq!(format.name(), "ggml.q8_0.v1");
                    encoded += 1;
                } else {
                    assert_eq!(
                        to_le_bytes(&value).await?,
                        to_le_bytes(&original).await?,
                        "{}",
                        info.name
                    );
                }
                if info.name.contains("embed")
                    || info.name.contains("norm")
                    || info.name.contains("conv1d")
                    || info.name.contains("per_layer")
                    || info.name.as_ref() == "lm_head.weight"
                {
                    assert!(info.encoding.is_none(), "protected tensor was quantized: {}", info.name);
                }
            }
            assert_eq!(encoded, expected);
            Ok::<_, anyhow::Error>(())
        })
        .unwrap();
        assert!(!export(&original, &bundle).status.success());
        fs::remove_dir_all(&original).unwrap();
        let moved = server.root.join("moved");
        fs::create_dir(&moved).unwrap();
        let only = moved.join("only.safetensors");
        fs::rename(bundle, &only).unwrap();
        let mut command = profile_command(&server, &only);
        command.args(["--offline", "--no-profile", "--max-seq-len", "32"]);
        profile_output(command, true);
        let rejected = moved.join("requantized.safetensors");
        let output = export(&only, &rejected);
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("cannot requantize"));
        assert!(!rejected.exists());
        assert_eq!(fs::read_dir(&moved).unwrap().count(), 1);
        assert!(!server.root.join("config/clumsy-inference/profiles").exists());
    }
}

#[cfg(target_os = "linux")]
#[test]
fn retired_export_quantization_is_rejected_before_source_acquisition() {
    let output = Command::new(env!("CARGO_BIN_EXE_clumsy-inference"))
        .args([
            "export",
            "missing-model",
            "unused.safetensors",
            "--offline",
            "--quantize-weight",
            "q8s8g16",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unknown export format q8s8g16"));
}

#[cfg(all(target_os = "linux", not(feature = "ggml")))]
#[test]
fn quantized_export_without_ggml_fails_before_source_acquisition() {
    let output = Command::new(env!("CARGO_BIN_EXE_clumsy-inference"))
        .args([
            "export",
            "missing-model",
            "unused.safetensors",
            "--offline",
            "--quantize-weight",
            "q8_0",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("requires the ggml feature"));
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn profile_must_not_alias_the_selected_checkpoint() {
    let mut fixture = Server::start();
    fixture.shutdown();
    let model = fixture.root.join("model");
    let refuse = |source: &std::path::Path, extra: &[&str]| {
        let mut overlap = profile_command(&fixture, source);
        overlap.arg("--profiles-dir").arg(&fixture.root).args(extra);
        let refused = profile_output(overlap, false);
        assert!(String::from_utf8_lossy(&refused.stderr).contains("outside the checkpoint"));
    };
    refuse(&model, &[]);
    let versions = fixture.root.join("releases/model");
    fs::create_dir_all(&versions).unwrap();
    std::os::unix::fs::symlink(&model, versions.join("current")).unwrap();
    refuse(&versions, &["--subfolder", "current"]);
    for name in ["settings.json", "placement.json", "generation_config.json"] {
        assert!(!model.join(name).exists());
    }
    let existing =
        r#"{"format":"clumsy.inference.settings.v1","source":{"kind":"local","id":"model","subfolder":"current"}}"#;
    fs::write(model.join("settings.json"), existing).unwrap();
    refuse(&versions, &[]);
    assert_eq!(fs::read_to_string(model.join("settings.json")).unwrap(), existing);
    assert!(!model.join("generation_config.json").exists());
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn generation_defaults_survive_restart_and_request_overrides() {
    let mut fixture = Server::start();
    fixture.shutdown();
    let model = fixture.root.join("model");
    let source = model.join("generation_config.json");
    let profiles = fixture.root.join("config/clumsy-inference/profiles");
    let saved = profiles.join("model/generation_config.json");
    let upstream = r#"{"do_sample":true,"temperature":0.8,"top_p":0.9,"eos_token_id":2}"#;
    fs::write(&source, upstream).unwrap();
    let start = || {
        let mut cmd = profile_command(&fixture, &model);
        cmd.args(["--max-seq-len", "32"]);
        cmd
    };
    let response = |output: std::process::Output| {
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .find(|event| event["type"] == "response.done")
            .unwrap()["response"]
            .clone()
    };
    let first = response(profile_output(start(), true));
    assert_eq!(
        (first["temperature"].as_f64(), first["top_p"].as_f64()),
        (Some(0.8), Some(0.9))
    );
    assert_eq!(fs::read_to_string(&source).unwrap(), upstream);
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(&saved).unwrap()).unwrap(),
        json!({"temperature":0.8,"top_p":0.9})
    );

    // Simulate both an upstream update and a local deployment edit before restarting.
    fs::write(&source, r#"{"temperature":0.2,"top_p":0.3}"#).unwrap();
    let edited = r#"{ "temperature": 0.7, "top_p": 0.95 }"#;
    fs::write(&saved, edited).unwrap();
    let mut restart = start();
    restart.arg("--save-profile");
    let next = response(profile_output(restart, true));
    assert_eq!(
        (next["temperature"].as_f64(), next["top_p"].as_f64()),
        (Some(0.7), Some(0.95))
    );

    let mut serving = Server::start_with(&["--profiles-dir", profiles.to_str().unwrap()], false);
    let submit = |extra: Value| {
        let mut spec = json!({"model":"tiny","input":"t1","max_output_tokens":16,"seed":42});
        spec.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let (status, body) = serving.request("POST", "/v1/responses", &spec.to_string());
        assert_eq!(status, 200, "{body}");
        body
    };
    let inherited = submit(json!({}));
    let explicit = submit(json!({"temperature":0.7,"top_p":0.95}));
    assert_eq!(inherited["output"][0]["content"], explicit["output"][0]["content"]);
    let greedy = submit(json!({"temperature":0}));
    assert_eq!(
        (greedy["temperature"].as_f64(), greedy["top_p"].as_f64()),
        (Some(0.), Some(0.95))
    );
    let nucleus = submit(json!({"top_p":0.5}));
    assert_eq!(
        (nucleus["temperature"].as_f64(), nucleus["top_p"].as_f64()),
        (Some(0.7), Some(0.5))
    );
    serving.shutdown();
    assert_eq!(fs::read_to_string(&saved).unwrap(), edited);

    fs::write(&saved, r#"{"temperature":0.8,"top_p":2}"#).unwrap();
    let failure = profile_output(start(), false);
    assert!(String::from_utf8_lossy(&failure.stderr).contains("generation_config.json"));
    assert_eq!(fs::read_to_string(&saved).unwrap(), r#"{"temperature":0.8,"top_p":2}"#);
    // A missing generation file is initialized from the current checkpoint,
    // even when the other deployment preferences already exist.
    fs::remove_file(&saved).unwrap();
    let initialized = response(profile_output(start(), true));
    assert_eq!(
        (initialized["temperature"].as_f64(), initialized["top_p"].as_f64()),
        (Some(0.2), Some(0.3))
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(saved).unwrap()).unwrap(),
        json!({"temperature":0.2,"top_p":0.3})
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn saved_profiles_follow_local_names_and_preserve_temporary_overrides() {
    let mut server = Server::start();
    server.shutdown();
    let model = server.root.join("model");
    let profiles = server.root.join("config/clumsy-inference/profiles");
    let settings_path = profiles.join("model/settings.json");
    let placement_path = profiles.join("model/placement.json");
    let mut first = profile_command(&server, &model);
    first.args([
        "--max-seq-len",
        "24",
        "--prefill-chunk-size",
        "1",
        "--kv-format",
        "bf16",
    ]);
    #[cfg(feature = "fastrace")]
    first.env("CLUMSY_TRACE_FILE", server.root.join("profile-initialize.jsonl"));
    profile_output(first, true);
    #[cfg(feature = "fastrace")]
    assert_profile_trace(&server.root.join("profile-initialize.jsonl"), true, true);
    let mut settings: Value = serde_json::from_slice(&fs::read(&settings_path).unwrap()).unwrap();
    let mut placement: Value = serde_json::from_slice(&fs::read(&placement_path).unwrap()).unwrap();
    assert_eq!(settings["max_seq_len"], 24);
    assert_eq!(settings["kv_format"], "bf16");
    assert_eq!(
        placement["weight_blocks"],
        if cfg!(feature = "unpacked-weights") {
            Value::Null
        } else {
            json!({"compact":268435456})
        }
    );
    assert!(placement["default_compute"].is_null());
    assert!(settings.get("chat_date").is_none() && settings.get("stdin_json").is_none());
    settings["source"]["id"] = json!("/stale/location/model");
    settings["max_seq_len"] = json!(16);
    placement["weight_blocks"] = json!({"compact":65536});
    placement["rules"] = json!([{"select":{"prefix":"model.layers"},"compute":"cpu"}]);
    fs::write(&settings_path, serde_json::to_string_pretty(&settings).unwrap()).unwrap();
    fs::write(&placement_path, serde_json::to_string_pretty(&placement).unwrap()).unwrap();
    let saved = fs::read(&settings_path).unwrap();
    let saved_placement = fs::read(&placement_path).unwrap();

    let moved = server.root.join("moved/model");
    fs::create_dir_all(moved.parent().unwrap()).unwrap();
    fs::rename(&model, &moved).unwrap();
    profile_output(profile_command(&server, &moved), true);
    assert_eq!(fs::read(&settings_path).unwrap(), saved);
    assert_eq!(fs::read(&placement_path).unwrap(), saved_placement);

    // Same basename, different checkpoint metadata: the explicit path wins over
    // both the saved location and the other existing directory with this name.
    let second = server.root.join("second/model");
    fs::create_dir_all(&second).unwrap();
    for name in [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "chat_template.jinja",
    ] {
        fs::copy(moved.join(name), second.join(name)).unwrap();
    }
    let mut config: Value = serde_json::from_slice(&fs::read(second.join("config.json")).unwrap()).unwrap();
    config["max_position_embeddings"] = json!(8);
    fs::write(second.join("config.json"), config.to_string()).unwrap();
    let failed = profile_output(profile_command(&server, &second), false);
    assert!(clumsy_simd::utf8::from_utf8_lossy(&failed.stderr).contains("context capacity"));
    let mut temporary = profile_command(&server, &second);
    temporary
        .args(["--max-seq-len", "8", "--placement", "", "--weight-block-mib", "0"])
        .env("CLUMSY_PLACEMENT", "invalid environment placement");
    profile_output(temporary, true);
    assert_eq!(fs::read(&settings_path).unwrap(), saved);
    assert_eq!(fs::read(&placement_path).unwrap(), saved_placement);

    let mut save = profile_command(&server, &second);
    save.args([
        "--max-seq-len",
        "8",
        "--placement",
        "",
        "--weight-block-mib",
        "0",
        "--save-profile",
    ]);
    #[cfg(feature = "fastrace")]
    save.env("CLUMSY_TRACE_FILE", server.root.join("profile-replace.jsonl"));
    profile_output(save, true);
    #[cfg(feature = "fastrace")]
    assert_profile_trace(&server.root.join("profile-replace.jsonl"), true, true);
    let settings: Value = serde_json::from_slice(&fs::read(&settings_path).unwrap()).unwrap();
    let placement: Value = serde_json::from_slice(&fs::read(&placement_path).unwrap()).unwrap();
    assert_eq!(settings["max_seq_len"], 8);
    assert_eq!(settings["source"]["id"], second.to_str().unwrap());
    assert!(placement["weight_blocks"].is_null());
    assert_eq!(placement["rules"], json!([]));
    // Only missing files are initialized; preserving one file does not suppress the other.
    fs::remove_file(&placement_path).unwrap();
    let saved = fs::read(&settings_path).unwrap();
    profile_output(profile_command(&server, &second), true);
    assert!(placement_path.is_file());
    assert_eq!(fs::read(&settings_path).unwrap(), saved);

    let renamed = server.root.join("renamed");
    fs::rename(&second, &renamed).unwrap();
    profile_output(profile_command(&server, &renamed), true);
    let automatic: Value = serde_json::from_slice(&fs::read(profiles.join("renamed/settings.json")).unwrap()).unwrap();
    assert!(
        automatic["max_seq_len"].is_null(),
        "save intent, not the resolved context"
    );
    assert_eq!(
        fs::read_dir(&profiles)
            .unwrap()
            .filter(|entry| entry.as_ref().unwrap().file_type().unwrap().is_dir())
            .count(),
        2
    );
    assert!(profiles.join("models.json").is_file());
    let mut opt_out = profile_command(&server, &renamed);
    let unused = server.root.join("unused-config");
    opt_out.arg("--no-profile").env("XDG_CONFIG_HOME", &unused);
    profile_output(opt_out, true);
    assert!(!unused.exists());
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn profile_validation_and_model_admission_never_reset_saved_preferences() {
    for architecture in ["qwen3_5", "gemma4"] {
        let mut server = Server::start_model(architecture, &[], false, Some(32));
        server.shutdown();
        let model = server.root.join("model");
        let profiles = server.root.join("profiles");
        let command = || {
            let mut command = profile_command(&server, &model);
            command.arg("--profiles-dir").arg(&profiles);
            command
        };
        let mut unsupported = command();
        unsupported.args(["--max-seq-len", "1048576", "--save-profile"]);
        #[cfg(feature = "fastrace")]
        unsupported.env("CLUMSY_TRACE_FILE", server.root.join("profile-admission.jsonl"));
        let output = profile_output(unsupported, false);
        #[cfg(feature = "fastrace")]
        assert_profile_trace(&server.root.join("profile-admission.jsonl"), true, false);
        assert!(
            clumsy_simd::utf8::from_utf8_lossy(&output.stderr).contains("fit the model position range"),
            "{}",
            clumsy_simd::utf8::from_utf8_lossy(&output.stderr)
        );
        assert!(!profiles.exists(), "failed first load must not initialize a profile");
        profile_output(command(), true);
        profile_output(command(), true);
        let settings_path = profiles.join("model/settings.json");
        let placement_path = profiles.join("model/placement.json");
        let settings = fs::read(&settings_path).unwrap();
        let placement = fs::read(&placement_path).unwrap();
        let mut unsupported = command();
        unsupported.args(["--max-seq-len", "1048576", "--save-profile"]);
        profile_output(unsupported, false);
        assert_eq!(fs::read(&settings_path).unwrap(), settings);
        assert_eq!(fs::read(&placement_path).unwrap(), placement);
        #[cfg_attr(
            not(feature = "fastrace"),
            expect(
                clippy::unused_enumerate_index,
                reason = "tracing uses the index for distinct output filenames"
            )
        )]
        for (_case, invalid) in [
            json!({"format":"clumsy.inference.settings.v2"}),
            json!({"format":"clumsy.inference.settings.v1","prefil_chunk_size":1}),
            json!({"format":"clumsy.inference.settings.v1","kv_format":"f16"}),
            json!({"format":"clumsy.inference.settings.v1","lanes":0}),
        ]
        .into_iter()
        .enumerate()
        {
            let invalid = invalid.to_string();
            fs::write(&settings_path, &invalid).unwrap();
            let mut save = command();
            save.arg("--save-profile");
            #[cfg(feature = "fastrace")]
            save.env(
                "CLUMSY_TRACE_FILE",
                server.root.join(format!("profile-invalid-{_case}.jsonl")),
            );
            profile_output(save, false);
            #[cfg(feature = "fastrace")]
            assert_profile_trace(
                &server.root.join(format!("profile-invalid-{_case}.jsonl")),
                false,
                false,
            );
            assert_eq!(fs::read_to_string(&settings_path).unwrap(), invalid);
            assert_eq!(fs::read(&placement_path).unwrap(), placement);
        }
        fs::write(&settings_path, &settings).unwrap();
        let mut invalid: Value = serde_json::from_slice(&placement).unwrap();
        invalid["rules"] = json!([{"select":{"prefix":"missing.group"},"compute":"model"}]);
        fs::write(&placement_path, invalid.to_string()).unwrap();
        profile_output(command(), false);
        let mut override_policy = command();
        override_policy.env("CLUMSY_PLACEMENT", "");
        profile_output(override_policy, true);
        assert_eq!(fs::read(&settings_path).unwrap(), settings);
        assert_eq!(fs::read_to_string(&placement_path).unwrap(), invalid.to_string());
    }
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn positional_serve_cli_and_real_http_responses_share_one_loaded_model() {
    let help = Command::new(env!("CARGO_BIN_EXE_clumsy-inference"))
        .env_remove("CLUMSY_TRACE_FILE")
        .args(["serve", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(clumsy_simd::utf8::from_utf8_lossy(&help.stdout).contains("[MODEL]"));
    let mut server = Server::start();
    assert_eq!(server.request("GET", "/health", "").0, 200);
    let (status, models) = server.request("GET", "/v1/models", "");
    assert_eq!(status, 200);
    assert_eq!(models["data"][0]["id"], "tiny");
    let private = "PRIVATE_PROMPT_CANARY_64831";
    let prompt = (1..=16)
        .map(|id| format!("t{id}"))
        .chain(std::iter::once(private.into()))
        .collect::<Vec<_>>()
        .join(" ");
    let spec = json!({"model":"tiny","input":prompt,"max_output_tokens":16,"temperature":0,"store":false,"tools":[]});
    // Both connections are submitted before reading either response.
    let a = server.send("POST", "/v1/responses", &spec.to_string());
    let b = server.send("POST", "/v1/responses", &spec.to_string());
    let (sa, a) = receive(a);
    let (sb, b) = receive(b);
    assert_eq!((sa, sb), (200, 200));
    assert_ne!(a["id"], b["id"]);
    assert_ne!(a["output"][0]["id"], b["output"][0]["id"]);
    assert_eq!(a["output"][0]["content"], b["output"][0]["content"]);
    for value in [&a, &b] {
        assert_eq!(value["object"], "response");
        assert_eq!(value["model"], "tiny");
        assert_eq!(value["output"][0]["role"], "assistant");
        assert_eq!(value["output"][0]["content"][0]["type"], "output_text");
        assert_eq!(value["usage"]["input_tokens"], 17);
        let outputs = value["usage"]["output_tokens"].as_u64().unwrap();
        assert!(outputs > 0 && outputs <= 15);
        assert_eq!(value["usage"]["total_tokens"], 17 + outputs);
        match value["status"].as_str().unwrap() {
            "completed" => assert!(value["incomplete_details"].is_null()),
            "incomplete" => assert_eq!(value["incomplete_details"]["reason"], "max_output_tokens"),
            other => panic!("unexpected status {other}"),
        }
    }
    let (_, cached) = server.request("POST", "/v1/responses", &spec.to_string());
    assert_eq!(cached["usage"]["input_tokens_details"]["cached_tokens"], 16);
    assert_eq!(cached["usage"]["input_tokens_details"]["cache_write_tokens"], 1);
    assert_eq!(cached["output"][0]["content"], a["output"][0]["content"]);

    let mut sampled = spec.clone();
    sampled["temperature"] = json!(1.0);
    sampled["top_p"] = json!(0.95);
    sampled["seed"] = json!(42);
    let one = server.send("POST", "/v1/responses", &sampled.to_string());
    let two = server.send("POST", "/v1/responses", &sampled.to_string());
    let (s1, one) = receive(one);
    let (s2, two) = receive(two);
    assert_eq!((s1, s2), (200, 200), "{one} {two}");
    assert_eq!(one["output"][0]["content"], two["output"][0]["content"]);
    for field in ["temperature", "top_p", "seed"] {
        assert_eq!(one[field], sampled[field]);
    }
    sampled["seed"] = json!(1234);
    let (status, other) = server.request("POST", "/v1/responses", &sampled.to_string());
    assert_eq!(status, 200, "{other}");
    assert_ne!(one["output"][0]["content"], other["output"][0]["content"]);

    for (field, value) in [
        ("temperature", json!(-0.5)),
        ("top_p", json!(0)),
        ("top_p", json!(1.1)),
        ("seed", json!(-1)),
        ("store", json!(true)),
        ("max_output_tokens", json!(1)),
        ("tools", json!([{"type":"unknown"}])),
        ("previous_response_id", json!("resp_unknown")),
        ("input", json!(vec!["t1"; 32].join(" "))),
    ] {
        let mut invalid = spec.clone();
        invalid[field] = value;
        let (status, error) = server.request("POST", "/v1/responses", &invalid.to_string());
        assert_eq!(status, 400, "{field}: {error}");
        assert!(error["error"]["message"].is_string());
    }
    let mut wrong = spec.clone();
    wrong["model"] = "missing".into();
    assert_eq!(server.request("POST", "/v1/responses", &wrong.to_string()).0, 404);
    assert_eq!(server.request("POST", "/v1/responses", "{").0, 400);
    // Fragment escapes across HTTP data frames, then keep the borrowed request
    // alive through generation and serialization of the echoed instructions.
    let chunked =
        r#"{"model":"ti\u006ey","input":"t1\nt2 \u00743","instructions":"t4 \uD83D\uDE00","max_output_tokens":16}"#;
    let (status, fragmented) = receive(server.send_chunked(chunked));
    assert_eq!(status, 200);
    assert_eq!(fragmented["instructions"], "t4 😀");
    assert_eq!(fragmented["usage"]["input_tokens"], 5);
    // A closed connection must not poison the next request or leak a lane.
    drop(server.send("POST", "/v1/responses", &spec.to_string()));
    assert_eq!(server.request("POST", "/v1/responses", &spec.to_string()).0, 200);
    #[cfg(unix)]
    server.shutdown();
    let log = fs::read_to_string(server.root.join("server.log")).unwrap();
    assert!(!log.contains(private), "prompt content leaked into diagnostics");
    #[cfg(feature = "logforth")]
    for event in ["model_ready", "server_ready", "decoder_ready", "request_completed"] {
        assert!(log.contains(event), "missing lifecycle log {event}");
    }
    #[cfg(feature = "fastrace")]
    for span in [
        "inference.load",
        "pretrained.resolve",
        "model.materialize",
        "decoder.allocate",
        "http.request",
        "inference.request",
        "inference.batch",
        "generation.step",
        "generation.readback",
        "chat.encode",
    ] {
        assert!(
            log.contains(&format!("name: \"{span}\"")),
            "missing recorded span {span}"
        );
    }
    #[cfg(all(feature = "fastrace", feature = "logforth"))]
    assert!(
        log.contains("EventRecord {"),
        "logforth did not attach log events to spans"
    );
}
