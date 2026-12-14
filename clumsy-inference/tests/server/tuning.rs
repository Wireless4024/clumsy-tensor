//! Actual model admission, serving and persistence through the HTTP process.
#![cfg(unix)]

use super::*;
use clumsy_transformer::decoder::workload::WorkloadSnapshot;
use std::path::Path;

const PRIVATE_PROMPT: &str = "PRIVATE_TUNING_PROMPT_73819";

fn start() -> (Server, Server) {
    // Keep the profile directory outside the model and alive until this child
    // exits, using the same isolated ownership as other server integration tests.
    let mut owner = Server::start_idle(&[], false);
    owner.stop();
    let profiles = owner.root.join("profiles");
    let server = Server::start_process_with_env(
        Some("smollm3"),
        false,
        &["--profiles-dir", profiles.to_str().unwrap()],
        false,
        None,
        Some(("CLUMSY_KERNEL_AUTOTUNE_EFFORT", "2")),
    );
    fs::write(
        server.root.join("model/generation_config.json"),
        r#"{"eos_token_id":[]}"#,
    )
    .unwrap();
    (owner, server)
}

fn load(server: &Server, source: &Path, device: &str, mode: &str, max_batch_tokens: usize) -> Value {
    let request = json!({
        "model":source, "served_model_name":"tuning", "offline":true,
        "generation":{"temperature":0.0,"top_p":1.0},
        "overrides":{
            "device":device, "lanes":1, "max_seq_len":32,
            "prefill_chunk_size":16, "max_batch_tokens":max_batch_tokens, "kv_format":"bf16",
            "tuning":{"mode":mode,"effort":"plans","max_cases":8,"max_tokens":512,"max_lanes":1}
        }
    });
    let (code, body) = server.request("POST", "/api/models/load", &request.to_string());
    assert_eq!(code, 202, "{body}");
    server.wait_state("ready")
}

fn generate(server: &Server, prompt: &str) -> Value {
    let (code, response) = server.request(
        "POST",
        "/v1/responses",
        &json!({
            "model":"tuning", "input":prompt, "max_output_tokens":16,
            "temperature":0.0, "store":false, "tools":[]
        })
        .to_string(),
    );
    assert_eq!(code, 200, "{response}");
    assert_eq!(
        response["usage"]["output_tokens"], 16,
        "EOS is disabled in this private fixture"
    );
    assert_eq!(response["status"], "incomplete");
    assert_eq!(response["incomplete_details"]["reason"], "max_output_tokens");
    response
}

fn unload(server: &Server) {
    let (code, status) = server.request("POST", "/api/models/unload", "{}");
    assert_eq!(code, 200, "{status}");
    assert_eq!(status["state"], "idle");
}

fn status(server: &Server) -> Value {
    let (code, status) = server.request("GET", "/api/status", "");
    assert_eq!(code, 200);
    assert_eq!(status["state"], "ready", "{status}");
    status
}

fn path(status: &Value) -> PathBuf {
    PathBuf::from(status["tuning"]["path"].as_str().expect("persistent workload path"))
}

fn steps(status: &Value) -> u64 {
    status["tuning"]["observations"]["totals"]["steps"]
        .as_u64()
        .expect("collected workload steps")
}

fn assert_no_serving_measurements(status: &Value) {
    assert_eq!(
        status["tuning"]["serving_selection"]["measured"], 0,
        "serving must remain heuristic despite the child's effort=2 environment: {status}"
    );
    assert!(status["tuning"]["save_error"].is_null(), "{status}");
}

fn assert_keys(value: &Value, expected: &[&str]) {
    let actual = value
        .as_object()
        .expect("workload object")
        .keys()
        .map(String::as_str)
        .collect::<std::collections::BTreeSet<_>>();
    let expected = expected.iter().copied().collect::<std::collections::BTreeSet<_>>();
    assert_eq!(actual, expected, "unexpected persisted workload payload: {value}");
}

fn read_history(path: &Path) -> WorkloadSnapshot {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.len() <= 2 * 1024 * 1024);
    let raw = std::str::from_utf8(&bytes).unwrap();
    assert!(
        !raw.contains(PRIVATE_PROMPT),
        "workload history retained prompt content"
    );
    let value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_keys(&value, &["version", "identity", "config", "totals", "entries"]);
    assert_keys(
        &value["identity"],
        &["model", "lane_count", "max_seq_len", "block_size"],
    );
    assert_keys(
        &value["config"],
        &["max_entries", "max_lanes", "sample_every", "decay_interval"],
    );
    assert_keys(
        &value["totals"],
        &[
            "steps",
            "appended_tokens",
            "sampled_steps",
            "oversized_steps",
            "evictions",
        ],
    );
    for entry in value["entries"].as_array().unwrap() {
        assert_keys(entry, &["shape", "counts"]);
        assert_keys(&entry["counts"], &["eager", "captures", "replays"]);
        assert_keys(&entry["shape"], &["route", "all_logits", "conditioned", "lanes"]);
        for lane in entry["shape"]["lanes"].as_array().unwrap() {
            assert_keys(lane, &["role", "context_tokens", "new_tokens"]);
        }
    }
    let snapshot: WorkloadSnapshot = serde_json::from_value(value).unwrap();
    assert!(snapshot.entries.len() <= snapshot.config.max_entries);
    for entry in &snapshot.entries {
        assert!(entry.shape.lanes.len() <= snapshot.config.max_lanes);
        for lane in &entry.shape.lanes {
            assert!(lane.context_tokens + lane.new_tokens <= snapshot.identity.max_seq_len);
        }
    }
    snapshot
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn cpu_workload_history_prepares_after_unload_and_saves_on_shutdown() {
    let (_owner, mut server) = start();
    let model = server.root.join("model");
    let observed = load(&server, &model, "cpu", "observe", 16);
    assert_eq!(observed["tuning"]["history"]["state"], "missing");
    assert_eq!(observed["tuning"]["preparation"]["state"], "not_requested");
    let prompt = format!("t1 t3 t5 t7 t9 t11 t13 {PRIVATE_PROMPT}");
    let before = generate(&server, &prompt);
    let observed = status(&server);
    assert!(steps(&observed) > 1);
    assert_no_serving_measurements(&observed);
    let history = path(&observed);
    unload(&server);
    let saved = read_history(&history);
    assert_eq!(saved.totals.steps, steps(&observed));
    assert!(saved.entries.len() > 1);

    let prepared = load(&server, &model, "cpu", "prepare", 16);
    assert_eq!(prepared["tuning"]["history"]["state"], "restored");
    assert_eq!(prepared["tuning"]["preparation"]["state"], "complete");
    let preparation = &prepared["tuning"]["preparation"];
    let cases = preparation["planned_cases"].as_u64().unwrap();
    assert!((1..=8).contains(&cases));
    assert_eq!(preparation["executed_cases"], cases);
    assert!(preparation["planned_tokens"].as_u64().unwrap() <= 512);
    assert_eq!(
        steps(&prepared),
        saved.totals.steps,
        "preparation must not become observed traffic"
    );
    let after = generate(&server, &prompt);
    assert_eq!(after["output"][0]["content"], before["output"][0]["content"]);
    assert_eq!(after["usage"]["output_tokens"], before["usage"]["output_tokens"]);
    let served = status(&server);
    assert!(steps(&served) > saved.totals.steps);
    assert_no_serving_measurements(&served);
    server.shutdown();
    assert_eq!(read_history(&history).totals.steps, steps(&served));
    println!("TUNING_HTTP_CPU_PASS preparation={preparation}");
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn cpu_empty_or_incompatible_history_does_not_fabricate_preparation() {
    let (_owner, mut server) = start();
    let model = server.root.join("model");
    let empty = load(&server, &model, "cpu", "prepare", 16);
    assert_eq!(empty["tuning"]["history"]["state"], "missing");
    assert_eq!(empty["tuning"]["preparation"]["state"], "no_cases");
    assert_eq!(empty["tuning"]["preparation"]["planned_cases"], 0);
    assert_eq!(steps(&empty), 0);
    let history = path(&empty);
    let prompt = ["t1"; 16].join(" ");
    generate(&server, &prompt);
    unload(&server);
    let saved = read_history(&history);
    assert!(saved.entries.iter().any(|e| e.shape.lanes[0].new_tokens == 16));
    for corrupt in [false, true] {
        if corrupt {
            fs::write(&history, b"{invalid workload json").unwrap();
        }
        let ignored = load(&server, &model, "cpu", "prepare", 4);
        assert_eq!(ignored["tuning"]["history"]["state"], "ignored");
        assert!(ignored["tuning"]["history"]["error"].is_string());
        assert_eq!(ignored["tuning"]["preparation"]["state"], "no_cases");
        assert_eq!(steps(&ignored), 0);
        generate(&server, &prompt);
        assert_no_serving_measurements(&status(&server));
        unload(&server);
        let current = read_history(&history);
        assert!(current.totals.steps > 0);
        assert!(current.entries.iter().all(|e| e.shape.lanes[0].new_tokens <= 4));
    }
    server.shutdown();
}

#[test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn cpu_bypass_collects_shapes_without_tuning_selections() {
    let (_owner, mut server) = start();
    let model = server.root.join("model");
    let loaded = load(&server, &model, "cpu", "bypass", 16);
    assert_eq!(loaded["tuning"]["preparation"]["state"], "not_requested");
    generate(&server, "t1 t3 t5 t7");
    let served = status(&server);
    assert!(steps(&served) > 1);
    for field in [
        "heuristic",
        "exact_cache",
        "predicted",
        "measured",
        "unenrolled",
        "sparse_unavailable",
    ] {
        assert_eq!(served["tuning"]["selection"][field], 0, "{field}: {served}");
    }
    let history = path(&served);
    server.shutdown();
    assert_eq!(read_history(&history).totals.steps, steps(&served));
}

#[cfg(all(feature = "cuda", feature = "ggml"))]
fn widened_q8_bundle(server: &Server) -> PathBuf {
    let original = server.root.join("model");
    // Match the existing private Q8 export fixture: projection rows must fill
    // complete Q8 blocks. The checked-in/generated source is never modified.
    let dimensions = |size| match size {
        8 => 16,
        16 | 24 => 32,
        _ => size,
    };
    let mut config: Value = serde_json::from_slice(&fs::read(original.join("config.json")).unwrap()).unwrap();
    for field in ["hidden_size", "intermediate_size"] {
        config[field] = json!(dimensions(config[field].as_u64().unwrap() as usize));
    }
    fs::write(original.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    clumsy_tensor::block_on(async {
        let mut archive = clumsy_nn::SourceArchive::open(original.join("model.safetensors")).await?;
        let descriptors = archive.tensors().clone();
        let store = clumsy_nn::VarStore::new();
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
            store.insert_parameter(&key, clumsy_nn::TensorMut::copy(&tensor).await?)?;
        }
        drop(archive);
        store.save(original.join("model.safetensors")).await
    })
    .unwrap();
    let bundle = server.root.join("tuning-q8.safetensors");
    let output = Command::new(env!("CARGO_BIN_EXE_clumsy-inference"))
        .arg("export")
        .arg(&original)
        .arg(&bundle)
        .args(["--offline", "--quantize-weight", "q8_0"])
        .env_remove("CLUMSY_TRACE_FILE")
        .env_remove("CLUMSY_PLACEMENT")
        .env("CLUMSY_KERNEL_AUTOTUNE_EFFORT", "0")
        .env("XDG_CONFIG_HOME", server.root.join("config"))
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(String::from_utf8_lossy(&output.stdout).contains("quantized=28 "));
    bundle
}

#[cfg(all(feature = "cuda", feature = "ggml"))]
#[test]
#[ignore = "native CUDA/Q8 generated fixture; run explicitly with the shared device lock and embedded images"]
fn cuda_q8_workload_preparation_stays_out_of_serving() {
    let (_owner, mut server) = start();
    let model = widened_q8_bundle(&server);
    load(&server, &model, "cuda(0)", "observe", 16);
    let prompt = "t1 t3 t5 t7 t9 t11 t13";
    let before = generate(&server, prompt);
    let observed = status(&server);
    assert_no_serving_measurements(&observed);
    assert_eq!(observed["tuning"]["selection"]["measured"], 0);
    let history = path(&observed);
    unload(&server);
    let saved = read_history(&history);
    assert_eq!(saved.totals.steps, steps(&observed));

    let prepared = load(&server, &model, "cuda(0)", "prepare", 16);
    assert_eq!(prepared["tuning"]["history"]["state"], "restored");
    let preparation = &prepared["tuning"]["preparation"];
    assert_eq!(preparation["state"], "complete");
    assert!(preparation["executed_cases"].as_u64().unwrap() > 0);
    assert!(
        preparation["selection"]["measured"].as_u64().unwrap() > 0,
        "{preparation}"
    );
    assert_eq!(steps(&prepared), saved.totals.steps);
    let measured = prepared["tuning"]["selection"]["measured"].clone();
    let after = generate(&server, prompt);
    assert_eq!(after["output"][0]["content"], before["output"][0]["content"]);
    assert_eq!(after["usage"]["output_tokens"], before["usage"]["output_tokens"]);
    let served = status(&server);
    assert_no_serving_measurements(&served);
    assert_eq!(served["tuning"]["selection"]["measured"], measured);
    assert!(steps(&served) > saved.totals.steps);
    server.shutdown();
    assert_eq!(read_history(&history).totals.steps, steps(&served));
    println!("TUNING_HTTP_CUDA_PASS preparation={preparation}");
}
