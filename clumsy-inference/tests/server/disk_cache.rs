use super::*;

fn ready_disk(server: &Server) -> Value {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let (code, status) = server.request("GET", "/api/status", "");
        assert_eq!(code, 200);
        if status["disk_cache"]["optional_checkpoints"].as_u64().unwrap_or(0) > 0 {
            return status;
        }
        assert!(Instant::now() < deadline, "disk backup did not complete: {status}");
        std::thread::sleep(Duration::from_millis(10));
    }
}
fn load(server: &Server, request: &Value) -> Value {
    let (code, response) = server.request("POST", "/api/models/load", &request.to_string());
    assert_eq!(code, 202, "{response}");
    server.wait_state("ready")
}
fn response(server: &Server, prompt: &str) -> Value {
    let (code, response) = server.request(
        "POST",
        "/v1/responses",
        &json!({"model":"tiny","input":prompt,
        "max_output_tokens":16,"temperature":0})
        .to_string(),
    );
    assert_eq!(code, 200, "{response}");
    response
}
fn operations(status: &Value, operation: &str) -> u64 {
    ["fixed", "ordinary", "worker", "standard"]
        .into_iter()
        .map(|route| status["disk_cache"]["io"][route][operation].as_u64().unwrap())
        .sum()
}
#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn disk_cache_survives_unload_and_process_restart_with_zero_retained_host_payload() {
    let mut first = Server::start_unloaded(&[], false);
    let mut request = first.load_request("tiny", 64);
    request["overrides"]["cache_mode"] = "disk".into();
    request["overrides"]["max_host_bytes"] = 0.into();
    request["overrides"]["max_disk_bytes"] = 1_048_576.into();
    request["overrides"]["disk_cache_dir"] = first.root.join("kv").to_string_lossy().as_ref().into();
    let initial = load(&first, &request);
    let prompt = (3..=18).map(|id| format!("t{id}")).collect::<Vec<_>>().join(" ");
    let initial_response = response(&first, &prompt);
    let generated = initial_response["output"][0]["content"][0]["text"]
        .as_str()
        .unwrap()
        .split_whitespace()
        .collect::<Vec<_>>();
    assert_eq!(
        generated.len() as u64,
        initial_response["usage"]["output_tokens"].as_u64().unwrap()
    );
    assert!(!generated.is_empty());
    // The final sampled token is returned to the client without being appended
    // to KV. Restart reuses the complete committed boundary before that token.
    let saved_prefix = std::iter::once(prompt.as_str())
        .chain(generated[..generated.len() - 1].iter().copied())
        .collect::<Vec<_>>()
        .join(" ");
    let saved_tokens = saved_prefix.split_whitespace().count() as u64;
    let written = ready_disk(&first);
    assert_eq!(written["host_cache_bytes"], 0);
    assert!(written["disk_cache"]["usage"]["retained_bytes"].as_u64().unwrap() > 0);
    assert!(written["disk_cache"]["usage"]["peak_bytes"].as_u64().unwrap() <= 1_048_576);
    assert!(operations(&written, "writes") > 0);
    assert_eq!(first.request("POST", "/api/models/unload", "{}").0, 200);
    first.wait_state("idle");
    let reloaded = load(&first, &request);
    assert_ne!(initial["instance_id"], reloaded["instance_id"]);
    let extending = format!("{saved_prefix} t19");
    let reused = response(&first, &extending);
    assert!(
        reused["usage"]["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
            >= saved_tokens,
        "{reused}"
    );
    assert!(operations(&ready_disk(&first), "reads") > 0);
    first.stop();
    let second = Server::start_idle(&[], false);
    load(&second, &request);
    let reused = response(&second, &format!("{saved_prefix} t20"));
    assert!(
        reused["usage"]["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
            >= saved_tokens,
        "{reused}"
    );
    let status = ready_disk(&second);
    assert!(operations(&status, "reads") > 0);
    assert_eq!(status["host_cache_bytes"], 0);
    println!(
        "DISK_HTTP restart_cached_tokens={} disk={}",
        reused["usage"]["input_tokens_details"]["cached_tokens"], status["disk_cache"]
    );
}
