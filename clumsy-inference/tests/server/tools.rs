use super::*;

#[test]
#[ignore = "set CLUMSY_TOOL_MODEL and optionally CLUMSY_DEVICE to qualify an existing trained checkpoint"]
fn real_checkpoint_resident_tool_loop() {
    qualify_tool_loop("resident");
}

#[test]
#[ignore = "set CLUMSY_TOOL_MODEL and optionally CLUMSY_DEVICE to qualify an existing trained checkpoint"]
fn real_checkpoint_release_replay_tool_loop() {
    qualify_tool_loop("release_replay");
}

fn qualify_tool_loop(residency: &str) {
    let model = fs::canonicalize(
        std::env::var_os("CLUMSY_TOOL_MODEL").expect("CLUMSY_TOOL_MODEL must name an existing checkpoint"),
    )
    .unwrap();
    let device = std::env::var("CLUMSY_DEVICE").unwrap_or_else(|_| "cpu".into());
    let mut server = Server::start_idle(&[], false);
    // Keep qualification evidence outside the server fixture's cleanup owner.
    let evidence = server.root.with_file_name(format!(
        "tool-{residency}-qualification-{}",
        server.root.file_name().unwrap().to_string_lossy()
    ));
    fs::create_dir_all(&evidence).unwrap();
    let load = json!({"model":model,"served_model_name":"tool-qualification",
        "overrides":{"device":device,"kv_format":"bf16","max_seq_len":4096,"lanes":1,"prefill_chunk_size":64,"compaction_max_tokens":64,
            "phase_memory":{"device_headroom_bytes":1048576}},
        "generation":{"temperature":0.,"top_p":1.}});
    let (code, accepted) = server.request("POST", "/api/models/load", &load.to_string());
    assert_eq!(code, 202, "{accepted}");
    let deadline = Instant::now() + Duration::from_secs(300);
    let loaded = loop {
        let (code, state) = server.request("GET", "/api/status", "");
        assert_eq!(code, 200, "{state}");
        assert_ne!(state["state"], "error", "{state}");
        if state["ready"] == true {
            break state;
        }
        assert!(Instant::now() < deadline, "checkpoint load timed out: {state}");
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(
        loaded["configuration"]["capabilities"]["tools"]["supported"], true,
        "{loaded}"
    );
    assert_eq!(loaded["configuration"]["effective"]["settings"]["kv_format"], "bf16");
    assert_eq!(
        loaded["configuration"]["effective"]["settings"]["phase_memory"]["device_headroom_bytes"],
        1048576
    );
    assert_eq!(loaded["load"]["memory_admission"]["accepted"], true);
    assert!(
        !loaded["load"]["resource_bundle"]["backings"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    fs::write(
        evidence.join("model-load-status.json"),
        serde_json::to_vec_pretty(&loaded).unwrap(),
    )
    .unwrap();
    assert_eq!(
        loaded["configuration"]["capabilities"]["tools"]["residency"]["release_replay"],
        true
    );
    let (code, created) = server.request(
        "POST",
        "/api/sessions",
        r#"{"auto_compact":false,"max_output_tokens":512}"#,
    );
    assert_eq!(code, 201, "{created}");
    let path = format!("/api/sessions/{}", created["id"].as_str().unwrap());
    let request = json!({"input":"Use text_artifact exactly once with these arguments: {\"title\":\"Greeting\",\"text\":\"Hello from Clumsy.\"}. The text includes the final period and has no trailing newline. After receiving the tool result, confirm in one short sentence. Do not put the call in a code fence.",
        "tools":[{"type":"text_artifact"}],"tool_residency":residency,"max_tool_calls":2,"max_output_tokens":512,"temperature":0.});
    let connection = server.send("POST", &format!("{path}/responses"), &request.to_string());
    connection.set_read_timeout(Some(Duration::from_secs(300))).unwrap();
    let (code, response) = receive(connection);
    fs::write(
        evidence.join("tool-response.json"),
        serde_json::to_vec_pretty(&response).unwrap(),
    )
    .unwrap();
    assert_eq!(code, 200, "{response}");
    assert_eq!(response["status"], "completed", "{response}");
    let output = response["output"].as_array().unwrap();
    let calls = output
        .iter()
        .filter(|item| item["type"] == "function_call")
        .collect::<Vec<_>>();
    let results = output
        .iter()
        .filter(|item| item["type"] == "function_call_output")
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 1, "{response}");
    assert_eq!(results.len(), 1, "{response}");
    assert_eq!(calls[0]["call_id"], results[0]["call_id"]);
    let arguments: Value = serde_json::from_str(calls[0]["arguments"].as_str().unwrap()).unwrap();
    let result: Value = serde_json::from_str(results[0]["output"].as_str().unwrap()).unwrap();
    assert_eq!(
        arguments,
        json!({"title":"Greeting","text":"Hello from Clumsy."}),
        "{response}"
    );
    assert_eq!(result["ok"], true, "{response}");
    assert_eq!(result["artifact"]["text"], arguments["text"]);
    let artifact_id = result["artifact"]["id"].as_str().unwrap();
    let (code, artifact) = server.request("GET", &format!("/api/artifacts/{artifact_id}"), "");
    assert_eq!(code, 200);
    assert_eq!(artifact["text"], "Hello from Clumsy.");
    fs::write(evidence.join("tool-artifact.txt"), artifact["text"].as_str().unwrap()).unwrap();
    let final_text = output
        .iter()
        .filter(|item| item["type"] == "message")
        .filter_map(|item| item["content"][0]["text"].as_str())
        .collect::<String>();
    assert!(!final_text.trim().is_empty(), "{response}");
    assert_eq!(response["usage"]["tool_calls"], 1);
    assert_eq!(response["usage"]["model_segments"], 2);
    assert_eq!(
        response["usage"]["model_reloads"],
        usize::from(residency == "release_replay")
    );
    assert!(
        response["usage"]["input_tokens_details"]["replayed_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(response["usage"]["output_tokens"].as_u64().unwrap() <= 512);
    let observed = server.request("GET", "/api/status", "").1;
    fs::write(
        evidence.join("tool-status.json"),
        serde_json::to_vec_pretty(&observed).unwrap(),
    )
    .unwrap();
    let metric = observed["runtime"]["recent"]
        .as_array()
        .unwrap()
        .iter()
        .find(|metric| metric["request_id"] == response["id"])
        .unwrap();
    let admissions = metric["memory_admissions"].as_array().unwrap();
    assert_eq!(admissions.len(), if residency == "release_replay" { 4 } else { 2 });
    assert!(admissions.iter().all(|report| report["accepted"] == true));
    assert_eq!(admissions[0]["phases"][0]["name"], "text_artifact");
    assert_eq!(admissions[0]["phases"][1]["name"], "return_to_text");
    assert!(admissions[0]["peak_host_bytes"].as_u64().unwrap() > 0);
    if residency == "release_replay" {
        assert_eq!(observed["worker_generation"], 1);
        assert_eq!(metric["releases"].as_array().unwrap().len(), 1);
        let release = &metric["releases"][0];
        let expected =
            release["resident_weight_bytes"].as_u64().unwrap() + release["cache_allocated_bytes"].as_u64().unwrap();
        assert!(expected > 0);
        assert_eq!(admissions[1]["phases"][1]["devices"][0]["backing_bytes"], expected);
        assert_eq!(admissions[2]["phases"][0]["name"], "return_to_text");
        assert_eq!(admissions[3]["phases"][0]["name"], "load_model");
        assert_eq!(admissions[3]["phases"][0]["devices"][0]["backing_bytes"], expected);
        if device.starts_with("cuda") || device.starts_with("hip") {
            let available = |snapshot: &Value| {
                snapshot["free_bytes"].as_u64().unwrap() + snapshot["reusable_pool_bytes"].as_u64().unwrap()
            };
            let reclaimed = available(&release["after"]).saturating_sub(available(&release["before"]));
            // Native counters include other clients and allocator granularity.
            // Require the measured model footprint, with a 10% allowance for
            // allocator granularity and unrelated activity between snapshots.
            assert!(
                reclaimed >= expected - expected / 10,
                "worker did not release its measured footprint: expected={expected} reclaimed={reclaimed} {release}"
            );
            eprintln!(
                "worker release expected_bytes={expected} reclaimed_allocator_bytes={reclaimed} observation={release}"
            );
        }
        assert_eq!(
            response["usage"]["input_tokens_details"]["cached_tokens"], 0,
            "a fresh worker cannot retain the prior segment's KV cache"
        );
    } else {
        assert_eq!(observed["worker_generation"], 0);
        assert!(metric["releases"].as_array().unwrap().is_empty());
    }
    let (code, saved) = server.request("GET", &path, "");
    assert_eq!(code, 200);
    assert_eq!(saved["revision"], 1);
    assert_eq!(saved["artifacts"].as_array().unwrap().len(), 1);
    let followup = json!({"input":"What exact text did you put in the artifact? Answer briefly; do not create another artifact.","max_output_tokens":64,"temperature":0.});
    let connection = server.send("POST", &format!("{path}/responses"), &followup.to_string());
    connection.set_read_timeout(Some(Duration::from_secs(300))).unwrap();
    let (code, continued) = receive(connection);
    assert_eq!(code, 200, "{continued}");
    assert_eq!(continued["usage"]["tool_calls"], 0);
    assert_eq!(
        server.request("GET", "/api/artifacts", "").1["artifacts"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let state = server.request("GET", "/api/status", "").1;
    assert_eq!(state["instance_id"], loaded["instance_id"]);
    assert_eq!(state["accepted_requests"], 0);
    assert_eq!(server.request("DELETE", &path, "").0, 200);
    assert_eq!(server.request("GET", &path, "").0, 404);
    assert_eq!(
        server.request("GET", &format!("/api/artifacts/{artifact_id}"), "").1,
        artifact
    );
    let (code, unloaded) = server.request("POST", "/api/models/unload", "{}");
    assert_eq!(code, 200, "{unloaded}");
    assert_eq!(
        server.request("GET", &format!("/api/artifacts/{artifact_id}"), "").1,
        artifact
    );
    assert_eq!(
        server.request("DELETE", &format!("/api/artifacts/{artifact_id}"), "").0,
        200
    );
    assert_eq!(
        server.request("GET", &format!("/api/artifacts/{artifact_id}"), "").0,
        404
    );
    eprintln!(
        "trained {residency} tool checkpoint={} device={} instance={} usage={} answer={} evidence={}",
        model.display(),
        device,
        loaded["instance_id"],
        response["usage"],
        final_text,
        evidence.display()
    );
    #[cfg(unix)]
    server.shutdown();
    fs::copy(server.root.join("server.log"), evidence.join("server.log")).unwrap();
}
