use super::*;

#[path = "../../../clumsy-transformer/tests/support/numerics.rs"]
mod numerics;

#[test]
#[ignore = "CLUMSY_EMBEDDING_ADAPTER_CASE with base, adapter and PyTorch reference; see embedding API guide"]
fn served_embedding_adapter_matches_reference_and_clears() {
    let case = PathBuf::from(std::env::var_os("CLUMSY_EMBEDDING_ADAPTER_CASE").expect("set embedding adapter case"));
    let device = std::env::var("CLUMSY_DEVICE").unwrap_or_else(|_| "cpu".into());
    let reference: Value = serde_json::from_slice(&fs::read(case.join("reference.json")).unwrap()).unwrap();
    let server = Server::start_process(None, false, &[], false, None);
    let configure = |adapter| {
        server.request(
            "POST",
            "/api/embeddings/configuration",
            &json!({"overrides":{
                "source":case.join("base"), "adapter":adapter, "weights":null, "device":device,
                "offline":true, "model":"mathlib"
            }})
            .to_string(),
        )
    };
    let embed = || {
        let (code, body) = server.request(
            "POST",
            "/v1/embeddings",
            &json!({"model":"mathlib","input":reference["input"]}).to_string(),
        );
        assert_eq!(code, 200, "{body}");
        body["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| serde_json::from_value::<Vec<f32>>(row["embedding"].clone()).unwrap())
            .collect::<Vec<_>>()
    };
    let check = |code, body: Value| assert_eq!(code, 200, "{body}");
    let (code, body) = configure(Value::Null);
    check(code, body);
    let bare = embed();
    let (code, body) = configure(json!(case.join("adapter")));
    check(code, body);
    let adapted = embed();
    let (code, _) = configure(json!(case.join("not-an-adapter")));
    assert_eq!(code, 400);
    assert_eq!(embed(), adapted);
    let (code, body) = configure(Value::Null);
    check(code, body);
    assert_eq!(embed(), bare);
    assert_ne!(bare, adapted);
    for (mode, actual) in [("bare", bare), ("adapted", adapted)] {
        let expected: Vec<Vec<f32>> = serde_json::from_value(reference[mode].clone()).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            let comparison =
                numerics::compare_values_with(clumsy_nn::DType::F32, a, &b, numerics::Budget::Bf16DerivedReference)
                    .unwrap();
            println!("embedding {mode}[{i}] {comparison}");
            if device != "cpu" {
                assert!(comparison.passed(), "{mode}[{i}]: {comparison}");
            }
        }
    }
}

#[test]
#[ignore = "generated Qwen text and CLUMSY_EMBEDDING_MODEL fixtures: see MANUAL_TESTS.md"]
fn embedding_coexistence_pressure_and_text_restore_follow_cache_mode() {
    let source = std::env::var("CLUMSY_EMBEDDING_MODEL").expect("set the tiny embedding fixture directory");
    let device = std::env::var("CLUMSY_DEVICE").unwrap_or_else(|_| "cpu".into());
    for mode in ["host", "disk"] {
        let server = Server::start_process(Some("qwen3_5"), false, &[], false, None);
        let path = server.root.join("model/tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        for token in tokenizer["added_tokens"].as_array_mut().unwrap() {
            token["single_word"] = true.into();
        }
        fs::write(path, tokenizer.to_string()).unwrap();
        let mut load = server.load_request("text", 64);
        server.set_cache_mode(&mut load, mode);
        load["overrides"]["device"] = device.clone().into();
        load["overrides"]["lanes"] = 1.into();
        let run = |spec: &Value| {
            let (code, result) = server.request("POST", "/v1/responses", &spec.to_string());
            assert_eq!(code, 200, "{result}");
            result
        };
        assert_eq!(server.request("POST", "/api/models/load", &load.to_string()).0, 202);
        server.wait_state("ready");
        let first = json!({"model":"text","input":"t1 t4 t7 t3","max_output_tokens":16});
        let initial = run(&first);
        let continuation = json!({"model":"text","max_output_tokens":16,"input":[
            {"role":"user","content":"t1 t4 t7 t3"},
            {"role":"assistant","content":initial["output"][0]["content"][0]["text"]},
            {"role":"user","content":"t9 t10"}]});
        let reference = run(&continuation);
        assert_eq!(server.request("POST", "/api/models/unload", "{}").0, 200);
        assert_eq!(server.request("POST", "/api/models/load", &load.to_string()).0, 202);
        let ready = server.wait_state("ready");
        run(&first);
        let configure = |policy: Value| {
            let configuration = json!({"overrides":{"source":source,"weights":null,
                "model":"embedding-fixture","device":device,"offline":true,
                "workspace_bytes":0,"retention":"auto","phase_memory":policy}});
            let (code, result) = server.request("POST", "/api/embeddings/configuration", &configuration.to_string());
            assert_eq!(code, 200, "{result}");
        };
        let embed = || {
            server.request(
                "POST",
                "/v1/embeddings",
                &json!({"model":"embedding-fixture","input":["alpha beta","gamma alpha"],"dimensions":32}).to_string(),
            )
        };
        configure(json!({}));
        let (code, vector) = embed();
        assert_eq!(code, 200, "{vector}");
        let cold = server.wait_state("ready");
        assert_eq!(cold["embeddings"]["residency"]["resident"], true);
        let (code, warm_vector) = embed();
        assert_eq!(code, 200, "{warm_vector}");
        assert_eq!(vector["data"], warm_vector["data"]);
        let warm = server.wait_state("ready");
        assert_eq!(warm["instance_id"], ready["instance_id"]);
        assert_eq!(warm["worker_generation"], ready["worker_generation"]);
        assert_eq!(
            warm["embeddings"]["residency"]["loads"],
            cold["embeddings"]["residency"]["loads"]
        );
        assert_eq!(
            warm["embeddings"]["residency"]["hits"].as_u64().unwrap(),
            cold["embeddings"]["residency"]["hits"].as_u64().unwrap() + 1
        );
        let coexisting = run(&continuation);
        assert_eq!(coexisting["output"][0]["content"], reference["output"][0]["content"]);
        assert!(
            coexisting["usage"]["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                > 0
        );
        let after_text = server.wait_state("ready");
        assert_eq!(after_text["worker_generation"], ready["worker_generation"]);
        assert_eq!(after_text["embeddings"]["residency"]["resident"], true);
        let (code, reused) = embed();
        assert_eq!(code, 200, "{reused}");
        assert_eq!(reused["data"], vector["data"]);
        let after_reuse = server.wait_state("ready");
        assert_eq!(
            after_reuse["embeddings"]["residency"]["loads"],
            warm["embeddings"]["residency"]["loads"]
        );
        assert_eq!(
            after_reuse["embeddings"]["residency"]["hits"].as_u64().unwrap(),
            warm["embeddings"]["residency"]["hits"].as_u64().unwrap() + 1
        );
        let mut replacement = load.clone();
        replacement["served_model_name"] = "other-text".into();
        replacement["overrides"]["max_seq_len"] = 32.into();
        for selection in [&replacement, &load] {
            assert_eq!(
                server.request("POST", "/api/models/load", &selection.to_string()).0,
                202
            );
            let selected = server.wait_state("ready");
            assert_eq!(selected["embeddings"]["residency"]["resident"], true);
            let (code, reused) = embed();
            assert_eq!(code, 200, "{reused}");
            assert_eq!(reused["data"], vector["data"]);
            let status = server.wait_state("ready");
            assert_eq!(
                status["embeddings"]["residency"]["loads"],
                warm["embeddings"]["residency"]["loads"]
            );
        }
        let ready = server.wait_state("ready");
        run(&first);

        // The identical batch's observed joint peak includes the text worker's
        // 8 MiB transfer staging. Remove 1 MiB of room to force the real shared
        // admission fallback; the embedding-only retry retains sufficient room.
        let combined = &warm["embeddings"]["load"]["memory_admission"];
        let cap = combined["peak_host_bytes"]
            .as_u64()
            .unwrap()
            .checked_sub(1_048_576)
            .unwrap();
        configure(json!({"host_bytes":cap}));
        let (code, pressure_vector) = embed();
        assert_eq!(code, 200, "{pressure_vector}");
        assert_eq!(pressure_vector["data"], vector["data"]);
        let suspended = server.wait_state("released");
        assert_eq!(suspended["instance_id"], ready["instance_id"]);
        assert_eq!(suspended["embeddings"]["job"]["residency_fallback"], "suspend_text");
        assert_eq!(suspended["embeddings"]["residency"]["resident"], true);
        assert_eq!(suspended["embeddings"]["load"]["memory_admission"]["accepted"], true);
        assert_preserved_cache(&suspended, mode);
        let restored = run(&continuation);
        assert_eq!(restored["output"][0]["content"], reference["output"][0]["content"]);
        assert!(
            restored["usage"]["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                > 0
        );
        let status = server.wait_state("ready");
        assert_eq!(status["instance_id"], ready["instance_id"]);
        assert_eq!(
            status["worker_generation"].as_u64().unwrap(),
            ready["worker_generation"].as_u64().unwrap() + 1
        );
        assert_eq!(status["embeddings"]["residency"]["resident"], false);
        assert_eq!(status["embeddings"]["residency"]["last_eviction"], "text_load");

        run(&first);
        configure(json!({"host_bytes":1}));
        let (code, denied) = embed();
        assert_eq!(code, 503, "{denied}");
        assert_eq!(denied["error"]["code"], "memory_admission_failed");
        let failed = server.wait_state("released");
        assert_preserved_cache(&failed, mode);
        assert_eq!(failed["embeddings"]["residency"]["resident"], false);
        configure(json!({}));
        let retry = run(&continuation);
        assert_eq!(retry["output"][0]["content"], reference["output"][0]["content"]);
        assert!(
            retry["usage"]["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert_eq!(embed().0, 200);
        println!(
            "EMBEDDING_RESIDENCY mode={mode} joint_peak={} host_cap={cap} retry_peak={} cached_tokens={} coexistence/pressure/denial/retry=passed",
            combined["peak_host_bytes"],
            suspended["embeddings"]["load"]["memory_admission"]["peak_host_bytes"],
            restored["usage"]["input_tokens_details"]["cached_tokens"]
        );
    }
}
