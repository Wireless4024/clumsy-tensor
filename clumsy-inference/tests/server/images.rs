//! Real HTTP image requests use the ordinary loader, session owner and generator.
use super::*;
use base64::{
    Engine,
    engine::general_purpose::STANDARD,
};
use std::{
    collections::BTreeMap,
    path::Path,
};

// A valid 12×12 RGB PNG. Both generated processors accept these dimensions
// without resize: Qwen merges 2×2 patches, Gemma pools 3×3 patches.
const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAwAAAAMCAIAAADZF8uwAAABx0lEQVR4nAG8AUP+AAAfPg0sSxo5WCdGZTRTckFgf05tjFt6mWiHpnWUs4KhwI+uzQARME8ePVwrSmk4V3ZFZINScZBffp1si6p5mLeGpcSTstGgv94AIkFgL05tPFt6SWiHVnWUY4KhcI+ufZy7iqnIl7bVpMPisdDvADNScUBffk1si1p5mGeGpXSTsoGgv46tzJu62ajH5rXU88LhAABEY4JRcI9efZxriql4l7aFpMOSsdCfvt2sy+q52PfG5QTT8hEAVXSTYoGgb46tfJu6iajHlrXUo8LhsM/uvdz7yukI1/YV5AMiAGaFpHOSsYCfvo2sy5q52KfG5bTT8sHg/87tDNv6GegHJvUUMwB3lrWEo8KRsM+evdyryum41/bF5APS8RDf/h3sCyr5GDcGJUQAiKfGlbTTosHgr87tvNv6yegH1vUU4wIh8A8u/Rw7CilIFzZVAJm416bF5LPS8cDf/s3sC9r5GOcGJfQTMgEgPw4tTBs6WShHZgCqyei31vXE4wLR8A/e/RzrCin4FzYFJEMSMVAfPl0sS2o5WHcAu9r5yOcG1fQT4gEg7w4t/Bs6CShHFjVUI0JhME9uPVx7SmmI8+bjwZ6ODCEAAAAASUVORK5CYII=";

fn image_part() -> Value {
    json!({"type":"input_image","image_url":format!("data:image/png;base64,{PNG}")})
}

fn checkpoint(server: &Server, family: &str, fixture_set: &str) -> PathBuf {
    let qwen = family == "qwen3_5";
    let directory = server.root.join(if qwen { "images-qwen" } else { "images-gemma" });
    fs::create_dir_all(&directory).unwrap();
    let source = fixtures::fixture(&format!("{fixture_set}/{family}"));
    let processor = if qwen {
        "preprocessor_config.json"
    } else {
        "processor_config.json"
    };
    for name in ["model.safetensors", processor] {
        fs::copy(source.join(name), directory.join(name)).unwrap();
    }
    let mut config: Value = serde_json::from_slice(&fs::read(source.join("config.json")).unwrap()).unwrap();
    config["text_config"]["max_position_embeddings"] = json!(1024);
    fs::write(
        directory.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    let image_tokens = if qwen {
        [("<|vision_start|>", 28), ("<|vision_end|>", 29), ("<|image_pad|>", 30)]
    } else {
        [("<|image>", 28), ("<image|>", 29), ("<|image|>", 40)]
    };
    let mut vocab = std::iter::once(("[UNK]".to_owned(), 0))
        .chain((1..32).map(|id| (format!("t{id}"), id)))
        .collect::<BTreeMap<_, _>>();
    for (text, id) in image_tokens {
        vocab.remove(&format!("t{id}"));
        vocab.insert(text.to_owned(), id);
    }
    let special_tokens = [("t1", 1), ("t2", 2)].into_iter().chain(image_tokens);
    let added = special_tokens
        .map(|(text, id)| {
            json!({
                "id":id,"content":text,"single_word":matches!(text, "t1" | "t2"),"lstrip":false,"rstrip":false,
                "normalized":false,"special":true
            })
        })
        .collect::<Vec<_>>();
    fs::write(
        directory.join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "version":"1.0","truncation":null,"padding":null,"added_tokens":added,
            "normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"}
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(directory.join("tokenizer_config.json"), "{}").unwrap();
    // Tiny random logits can choose a hidden control token. Make each such
    // in-vocabulary token terminal, keeping decode/re-render a stable prefix.
    // Gemma's logical image marker 40 is outside its 32-row language vocabulary.
    let eos = if qwen {
        vec![1, 2, 28, 29, 30]
    } else {
        vec![1, 2, 28, 29]
    };
    fs::write(
        directory.join("generation_config.json"),
        serde_json::to_vec(&json!({
            "do_sample":false,"temperature":0.,"top_p":1.,"eos_token_id":eos
        }))
        .unwrap(),
    )
    .unwrap();
    let marker = if qwen {
        "<|vision_start|><|image_pad|><|vision_end|>"
    } else {
        "<|image|>"
    };
    // Role and content words are ordinary vocabulary entries. Only actual
    // image parts emit the checkpoint's image marker; text-only loads use this
    // same template. Both fixtures remove a generation-only suffix when
    // rendering old assistant history, exercising restoration of a complete
    // earlier checkpoint in both model families.
    let template = concat!(
        "t3 {% for message in messages %}",
        "{% if message.role == 'system' %}t6 {% elif message.role == 'user' %}t4 {% else %}t5 {% endif %}",
        "{% if message.content is string %}{{ message.content }} ",
        "{% else %}{% for part in message.content %}",
        "{% if part.type == 'text' %}{{ part.text }} {% elif part.type == 'image' %}IMAGE_MARKER {% endif %}",
        "{% endfor %}{% endif %}{% endfor %}{% if add_generation_prompt %}GENERATION_SUFFIX{% endif %}"
    )
    .replace("IMAGE_MARKER", marker)
    .replace("GENERATION_SUFFIX", "t5 t7 t8 ");
    fs::write(directory.join("chat_template.jinja"), template).unwrap();
    directory
}

fn load_images(server: &Server, directory: &Path, enabled: bool) -> Value {
    let request = json!({
        "model":directory,"served_model_name":"image-fixture","images":enabled,
        "overrides":{"device":"cpu","lanes":1,"max_seq_len":1024,
            "prefill_chunk_size":16,"compaction_max_tokens":64,"cache_mode":"host"},
        "generation":{"temperature":0.,"top_p":1.}
    });
    let (code, response) = server.request("POST", "/api/models/load", &request.to_string());
    assert_eq!(code, 202, "{response}");
    let state = server.wait_state("ready");
    assert_eq!(
        state["configuration"]["capabilities"]["image_input"]["supported"],
        enabled
    );
    assert_eq!(state["configuration"]["requested"]["images"], enabled);
    assert_eq!(state["configuration"]["effective"]["images"], enabled);
    let backings = state["load"]["resource_bundle"]["backings"].as_array().unwrap();
    let names = backings
        .iter()
        .flat_map(|backing| backing["members"].as_array().unwrap())
        .map(|member| member["name"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(state["load"]["memory_admission"]["accepted"], true);
    let planned_weights: u64 = backings
        .iter()
        .filter(|backing| backing["name"].as_str().unwrap().starts_with("weight/"))
        .map(|backing| backing["bytes"].as_u64().unwrap())
        .sum();
    let allocated_weights: u64 = state["runtime"]["weight_memory"]["resident_weight_bytes"]
        .as_object()
        .unwrap()
        .values()
        .map(|bytes| bytes.as_u64().unwrap())
        .sum();
    assert_eq!(planned_weights, allocated_weights);
    if enabled {
        assert!(
            names
                .iter()
                .any(|name| name.contains("visual.") || name.contains("vision_tower")),
            "{names:?}"
        );
        if names.iter().any(|name| name.contains("vision_tower")) {
            assert!(
                names
                    .iter()
                    .any(|name| name.contains("embed_vision.embedding_projection")),
                "Gemma projection must be declared outside the vision_tower prefix"
            );
        }
    } else {
        assert!(!names.iter().any(|name| name.contains("visual.")
            || name.contains("vision_tower")
            || name.contains("embed_vision.embedding_projection")));
    }
    if enabled {
        assert_eq!(state["configuration"]["effective"]["settings"]["kv_format"], "bf16");
        let capability = &state["configuration"]["capabilities"]["image_input"];
        assert_eq!(capability["max_images"], 1);
        assert_eq!(capability["max_encoded_bytes"], 4 * 1024 * 1024);
        assert_eq!(capability["max_checkpoint_bytes"], 256 * 1024 * 1024);
        assert_eq!(capability["formats"], json!(["image/png", "image/jpeg", "image/webp"]));
        assert!(capability["reason"].is_null());
    }
    state
}

fn session(server: &Server) -> String {
    let (code, value) = server.request(
        "POST",
        "/api/sessions",
        r#"{"instructions":"t6","max_output_tokens":16,"auto_compact":true}"#,
    );
    assert_eq!(code, 201, "{value}");
    format!("/api/sessions/{}", value["id"].as_str().unwrap())
}

fn history(server: &Server, path: &str) -> Value {
    let (code, value) = server.request("GET", path, "");
    assert_eq!(code, 200, "{value}");
    assert!(
        value["busy"].is_null(),
        "completed HTTP response must release the session: {value}"
    );
    value
}

fn invalid(server: &Server, path: &str, input: Value) -> Value {
    let before = history(server, path);
    let (code, error) = server.request(
        "POST",
        &format!("{path}/responses"),
        &json!({"input":input,"max_output_tokens":16}).to_string(),
    );
    assert_eq!(code, 400, "{error}");
    assert_eq!(error["error"]["code"], "invalid_parameter", "{error}");
    assert_eq!(error["error"]["param"], "input", "{error}");
    assert_eq!(history(server, path), before, "rejected image turn changed the session");
    error
}

fn recent(server: &Server, response: &Value) -> Value {
    let state = server.wait_state("ready");
    state["runtime"]["recent"]
        .as_array()
        .unwrap()
        .iter()
        .find(|metrics| metrics["request_id"] == response["id"])
        .unwrap_or_else(|| panic!("response has no status metrics: {}", response["id"]))
        .clone()
}

fn turn(server: &Server, path: &str, input: Value, vision_passes: u32, cached: bool) -> Value {
    let before = history(server, path);
    let (code, response) = server.request(
        "POST",
        &format!("{path}/responses"),
        &json!({"input":input,"max_output_tokens":16,"temperature":0.,"top_p":1.}).to_string(),
    );
    if code != 200 {
        let status = server.request("GET", "/api/status", "");
        let log = fs::read_to_string(server.root.join("server.log")).unwrap_or_default();
        panic!("input={input}: HTTP {code}: {response}; status={status:?}\n{log}");
    }
    assert!(response["output"][0]["content"][0]["text"].is_string(), "{response}");
    assert!(response["usage"]["output_tokens"].as_u64().unwrap() <= 16, "{response}");
    let metrics = &response["clumsy"]["metrics"];
    assert_eq!(metrics["vision_passes"], vision_passes, "{response}");
    let cached_tokens = metrics["cached_tokens"].as_u64().unwrap();
    assert_eq!(
        cached_tokens > 0,
        cached,
        "retained prefix was not used as expected: {response}"
    );
    assert_eq!(
        response["usage"]["input_tokens_details"]["cached_tokens"],
        cached_tokens
    );
    assert!(
        cached_tokens < metrics["input_tokens"].as_u64().unwrap(),
        "a new suffix needs evaluation"
    );
    assert_eq!(recent(server, &response), *metrics);
    let after = history(server, path);
    assert_eq!(
        after["revision"].as_u64().unwrap(),
        before["revision"].as_u64().unwrap() + 1
    );
    let messages = after["messages"].as_array().unwrap();
    assert_eq!(messages.len(), before["messages"].as_array().unwrap().len() + 2);
    assert_eq!(messages[messages.len() - 2]["content"], input);
    assert_eq!(
        messages.last().unwrap()["content"],
        response["output"][0]["content"][0]["text"]
    );
    response
}

fn exercise_image_http(family: &str) {
    let mut server = Server::start();
    let path = session(&server);
    let parts = json!([{"type":"input_text","text":"t7"}, image_part(), {"type":"input_text","text":"t8"}]);
    let disabled = invalid(&server, &path, parts.clone());
    assert!(
        disabled["error"]["message"]
            .as_str()
            .unwrap()
            .contains("images enabled")
    );

    let directory = checkpoint(&server, family, "vision");
    // The same visual checkpoint still loads through its ordinary text path
    // unless the individual load request explicitly asks to own image input.
    let text_loaded = load_images(&server, &directory, false);
    invalid(&server, &path, parts.clone());
    let (code, error) = server.request(
        "POST",
        "/api/models/load",
        &json!({"model":directory,"images":true,
            "overrides":{"device":"cpu","kv_format":"fp8"}})
        .to_string(),
    );
    assert_eq!(code, 400, "{error}");
    assert!(error["error"]["message"].as_str().unwrap().contains("BF16 KV"));
    assert_eq!(server.wait_state("ready")["instance_id"], text_loaded["instance_id"]);
    let loaded = load_images(&server, &directory, true);
    assert_eq!(loaded["compaction"]["supported"], true);

    for bad in [
        json!([image_part(), image_part()]),
        json!([{"type":"input_image","image_url":"https://example.invalid/picture.png"}]),
        json!([{"type":"input_image","image_url":"data:image/svg+xml;base64,PHN2Zy8+"}]),
        json!([{"type":"input_image","image_url":"data:image/png;base64,!!!!"}]),
        json!([{"type":"input_image","image_url":"data:image/png;base64,bm90IGEgcG5n"}]),
        json!([{"type":"input_image","image_url":format!("data:image/jpeg;base64,{PNG}")}]),
    ] {
        invalid(&server, &path, bad);
    }
    let mut oversized = STANDARD.decode(PNG).unwrap();
    oversized.resize(4 * 1024 * 1024 + 1, 0);
    let error = invalid(
        &server,
        &path,
        json!([{"type":"input_image",
        "image_url":format!("data:image/png;base64,{}", STANDARD.encode(oversized))}]),
    );
    assert!(error["error"]["message"].as_str().unwrap().contains("limit"));
    invalid(
        &server,
        &path,
        json!([{"type":"input_text","text":"t".repeat(1024 * 1024 + 1)}, image_part()]),
    );

    let first = turn(&server, &path, parts.clone(), 1, false);
    let after_image = history(&server, &path);
    assert_eq!(after_image["image_input"], true);
    assert_eq!(
        after_image["settings"]["auto_compact"], true,
        "effective image policy must not rewrite the preference"
    );
    assert_eq!(
        after_image["messages"][0]["content"], parts,
        "ordered parts and source bytes survive commit"
    );
    assert!(
        first["usage"]["input_tokens"].as_u64().unwrap() > 8,
        "image rows must reach normal prefill"
    );
    turn(&server, &path, json!("t9"), 0, true);
    invalid(&server, &path, json!([image_part()]));
    invalid(&server, &path, json!("t7 ".repeat(1024)));
    let before_compact = history(&server, &path);
    let (code, error) = server.request("POST", &format!("{path}/compact"), "{}");
    assert_eq!(code, 400, "{error}");
    assert!(error["error"]["message"].as_str().unwrap().contains("image"), "{error}");
    assert_eq!(history(&server, &path), before_compact);

    // Stateless calls have no session context to borrow. Exercise each public
    // mount with actual vision work, including an image-only initial message.
    for base in ["/v1", "/api/openai", "/api/openai/v1"] {
        let mut spec = json!({"model":"image-fixture","input":[{"role":"user","content":[image_part()]}],
            "max_output_tokens":16,"temperature":0.,"top_p":1.});
        let (code, response) = server.request("POST", &format!("{base}/responses"), &spec.to_string());
        assert_eq!(code, 200, "{base}: {response}");
        assert!(response.get("clumsy").is_none());
        assert_eq!(response["usage"]["input_tokens_details"]["cached_tokens"], 0);
        let metrics = recent(&server, &response);
        assert_eq!(metrics["vision_passes"], 1, "{base}: {metrics}");
        assert!(metrics["session_id"].is_null());
        spec["input"][0]["content"][0]["detail"] = json!("auto");
        let (code, automatic) = server.request("POST", &format!("{base}/responses"), &spec.to_string());
        assert_eq!(code, 200, "{base}: {automatic}");
        assert_eq!(automatic["output"][0]["content"], response["output"][0]["content"]);
        assert_eq!(automatic["usage"], response["usage"]);
        assert_eq!(recent(&server, &automatic)["vision_passes"], 1);
        spec["input"][0]["content"][0]["detail"] = json!("high");
        let (code, error) = server.request("POST", &format!("{base}/responses"), &spec.to_string());
        assert_eq!(code, 400, "{base}: {error}");
        assert_eq!(error["error"]["param"], "input");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("supports only auto")
        );
        for input in [
            json!([{"role":"user","content":[image_part(), image_part()]}]),
            json!([{"role":"user","content":"t7"},{"role":"assistant","content":"t8"},
                {"role":"user","content":[image_part()]}]),
        ] {
            let (code, error) = server.request(
                "POST",
                &format!("{base}/responses"),
                &json!({"model":"image-fixture","input":input,"max_output_tokens":16}).to_string(),
            );
            assert_eq!(code, 400, "{base}: {error}");
            assert_eq!(error["error"]["param"], "input");
        }
    }
    // One lane was needed by the stateless jobs. A missing numerical context
    // can replay the saved features, then retain the rebuilt prefix again.
    turn(&server, &path, json!("t10"), 0, false);
    turn(&server, &path, json!("t11"), 0, true);

    let text_path = session(&server);
    turn(&server, &text_path, json!("t7"), 0, false);
    invalid(&server, &text_path, json!([image_part()]));
    assert_eq!(server.request("DELETE", &text_path, "").0, 200);

    let before_replacement = history(&server, &path);
    let (code, value) = server.request(
        "POST",
        "/api/models/load",
        &server.load_request("replacement", 32).to_string(),
    );
    assert_eq!(code, 202, "{value}");
    let replacement = server.wait_state("ready");
    assert_ne!(replacement["instance_id"], loaded["instance_id"]);
    assert_eq!(
        replacement["configuration"]["capabilities"]["image_input"]["supported"],
        false
    );
    let error = invalid(&server, &path, json!("t12"));
    assert!(error["error"]["message"].as_str().unwrap().contains("images enabled"));
    assert_eq!(history(&server, &path), before_replacement);
    let (code, error) = server.request(
        "POST",
        "/v1/responses",
        &json!({"model":"replacement","input":[{"role":"user","content":[image_part()]}],"max_output_tokens":16})
            .to_string(),
    );
    assert_eq!(code, 400, "{error}");
    assert_eq!(error["error"]["param"], "input");

    let reloaded = load_images(&server, &directory, true);
    assert_ne!(reloaded["instance_id"], loaded["instance_id"]);
    // Source pixels survive model replacement; a new owner must encode them
    // again and cannot claim the retired instance's cached tokens.
    turn(&server, &path, json!("t12"), 1, false);
    turn(&server, &path, json!("t13"), 0, true);
    assert_eq!(server.request("DELETE", &path, "").0, 200);
    assert_eq!(server.request("GET", &path, "").0, 404);
    assert_eq!(
        server
            .request("POST", &format!("{path}/responses"), r#"{"input":"t14"}"#)
            .0,
        404
    );
    let (_, sessions) = server.request("GET", "/api/sessions", "");
    assert!(sessions["sessions"].as_array().unwrap().is_empty());

    // Deleting the owner releases its lane; an identical new request is cold.
    let fresh = session(&server);
    turn(&server, &fresh, json!([image_part()]), 1, false);
    turn(&server, &fresh, json!("t15"), 0, true);
    assert_eq!(server.request("DELETE", &fresh, "").0, 200);
    #[cfg(unix)]
    server.shutdown();
}

#[test]
#[ignore = "generated HF vision fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
fn qwen_image_http_cache_history_and_model_lifecycle() {
    exercise_image_http("qwen3_5");
}

#[test]
#[ignore = "generated HF vision and image pipeline fixtures: see MANUAL_TESTS.md"]
fn fifo_visual_request_body_limit_survives_text_suspension() {
    let server = Server::start_idle(&[], false);
    let directory = checkpoint(&server, "qwen3_5", "vision");
    load_images(&server, &directory, true);
    super::image_generation::configure(&server);
    let (code, image) = server.request(
        "POST",
        "/v1/images/generations",
        &super::image_generation::request(2).to_string(),
    );
    assert_eq!(code, 200, "{image}");
    let suspended = server.wait_state("released");
    let request =
        json!({"model":"image-fixture","input":[{"role":"user","content":[image_part()]}],"max_output_tokens":16});
    // Valid JSON padding exercises the larger image-body allowance without a
    // large image fixture or extra decoded-media allocation.
    let body = " ".repeat(1024 * 1024) + &request.to_string();
    let (code, answer) = server.request("POST", "/v1/responses", &body);
    assert_eq!(code, 200, "{answer}");
    let ready = server.wait_state("ready");
    assert_eq!(ready["instance_id"], suspended["instance_id"]);
    assert_eq!(
        ready["worker_generation"].as_u64().unwrap(),
        suspended["worker_generation"].as_u64().unwrap() + 1
    );
}

#[test]
#[ignore = "generated HF vision fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
fn gemma_image_http_cache_history_and_model_lifecycle() {
    exercise_image_http("gemma4");
}

#[cfg(feature = "ggml")]
async fn compare_image_bundles(before: &Path, after: &Path, newly_quantized: bool, family: &str) -> anyhow::Result<()> {
    use clumsy_nn::{
        Device,
        LoadMode,
        Role,
        SourceArchive,
        VarStore,
    };
    use clumsy_tensor::bytes::to_le_bytes;
    let before = SourceArchive::open(before).await?;
    let after = SourceArchive::open(after).await?;
    assert_eq!(
        before.state_metadata()?,
        after.state_metadata()?,
        "bundle assets changed"
    );
    let before = VarStore::from_archive(before, Device::Cpu, LoadMode::Inference).await?;
    let after = VarStore::from_archive(after, Device::Cpu, LoadMode::Inference).await?;
    let previous = before
        .info()
        .into_iter()
        .map(|info| (info.name.clone(), info))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(previous.len(), after.info().len());
    let (mut encoded, mut visual, mut visual_constants) = (0, 0, 0);
    for info in after.info() {
        let prior = &previous[&info.name];
        assert_eq!(
            (&info.shape, info.dtype, info.role),
            (&prior.shape, prior.dtype, prior.role),
            "{}",
            info.name
        );
        let value = after.get(&info.name)?;
        let original = before.get(&info.name)?;
        let is_visual = ["model.visual.", "model.vision_tower.", "model.embed_vision."]
            .iter()
            .any(|prefix| info.name.starts_with(prefix));
        if let Some(format) = info.encoding {
            assert_eq!(format.name(), "ggml.q8_0.v1");
            assert!(!is_visual, "visual tensor was quantized: {}", info.name);
            assert!(info.name.starts_with("model.layers.") || info.name.starts_with("model.language_model.layers."));
            if newly_quantized {
                assert!(prior.encoding.is_none());
            } else {
                assert_eq!(info.encoding, prior.encoding);
                assert_eq!(
                    clumsy_tensor::quantized::encoded_bytes(&value).await?,
                    clumsy_tensor::quantized::encoded_bytes(&original).await?,
                    "{}",
                    info.name
                );
            }
            encoded += 1;
        } else {
            assert!(prior.encoding.is_none());
            assert_eq!(
                to_le_bytes(&value).await?,
                to_le_bytes(&original).await?,
                "{}",
                info.name
            );
        }
        if is_visual {
            visual += 1;
            visual_constants += usize::from(info.role == Role::Constant);
        }
    }
    assert!(encoded > 0 && visual > 0);
    if family == "gemma4" {
        assert!(
            visual_constants > 0,
            "clipping constants must retain their immutable role"
        );
        for name in ["model.vision_tower.std_bias", "model.vision_tower.std_scale"] {
            assert!(previous.contains_key(name), "standardization state missing: {name}");
        }
    }
    Ok(())
}

#[cfg(feature = "ggml")]
#[test]
#[ignore = "generated Q8-compatible vision fixtures: see clumsy-inference/MANUAL_TESTS.md"]
fn q8_image_bundles_preserve_dense_vision_and_cached_followup() {
    for family in ["qwen3_5", "gemma4"] {
        let mut server = Server::start_idle(&[], false);
        let original = checkpoint(&server, family, "vision_q8");
        let dense = server.root.join("dense.safetensors");
        let bundle = server.root.join("q8.safetensors");
        let export = |input: &Path, output: &Path, quantize: bool| {
            let mut command = Command::new(env!("CARGO_BIN_EXE_clumsy-inference"));
            command
                .arg("export")
                .arg(input)
                .arg(output)
                .args(["--offline", "--images"]);
            if quantize {
                command.args(["--quantize-weight", "q8_0"]);
            }
            let result = command
                .env_remove("CLUMSY_TRACE_FILE")
                .env_remove("CLUMSY_PLACEMENT")
                .env("XDG_CONFIG_HOME", server.root.join("config"))
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{family}: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        };
        export(&original, &dense, false);
        export(&original, &bundle, true);
        clumsy_tensor::block_on(compare_image_bundles(&dense, &bundle, true, family)).unwrap();
        if family == "qwen3_5" {
            let error = clumsy_tensor::block_on(clumsy_transformer::AutoTransformerModel::load_with_options(
                &bundle,
                clumsy_nn::Device::Cpu,
                clumsy_transformer::ModelLoadOptions {
                    mode: clumsy_nn::LoadMode::Training,
                    images: Some(Default::default()),
                    ..Default::default()
                },
            ))
            .err()
            .expect("paired training must reject the encoded decoder");
            assert!(
                format!("{error:#}").contains("Qwen paired training requires dense weights"),
                "{error:#}"
            );
        }
        fs::remove_dir_all(&original).unwrap();
        fs::remove_file(&dense).unwrap();
        let moved = server.root.join("portable");
        fs::create_dir(&moved).unwrap();
        let only = moved.join("only.safetensors");
        fs::rename(bundle, &only).unwrap();
        let replay = moved.join("reexported.safetensors");
        export(&only, &replay, false);
        clumsy_tensor::block_on(compare_image_bundles(&only, &replay, false, family)).unwrap();
        fs::remove_file(&only).unwrap();
        assert_eq!(
            fs::read_dir(&moved).unwrap().count(),
            1,
            "bundle must be self-contained"
        );

        load_images(&server, &replay, false);
        load_images(&server, &replay, true);
        let path = session(&server);
        turn(
            &server,
            &path,
            json!([image_part(), {"type":"input_text","text":"t7"}]),
            1,
            false,
        );
        turn(&server, &path, json!("t9"), 0, true);
        turn(&server, &path, json!("t10"), 0, true);
        assert_eq!(server.request("DELETE", &path, "").0, 200);
        server.shutdown();
    }
}

/// Qualify existing checkpoint assets without adapting their tokenizer,
/// template, processor, EOS policy, configuration or weights for this test.
#[test]
#[ignore = "set CLUMSY_IMAGE_MODEL, optionally CLUMSY_IMAGE_PNG and CLUMSY_DEVICE, to qualify an existing checkpoint"]
fn real_checkpoint_image_http_cached_followup() {
    let model = PathBuf::from(
        std::env::var_os("CLUMSY_IMAGE_MODEL")
            .expect("CLUMSY_IMAGE_MODEL must name an existing local image checkpoint"),
    );
    let model = fs::canonicalize(&model)
        .unwrap_or_else(|error| panic!("cannot access CLUMSY_IMAGE_MODEL {}: {error}", model.display()));
    let device = std::env::var("CLUMSY_DEVICE").unwrap_or_else(|_| "cpu".into());
    let pixels = match std::env::var_os("CLUMSY_IMAGE_PNG") {
        Some(path) => {
            let path = PathBuf::from(path);
            fs::read(&path).unwrap_or_else(|error| panic!("cannot read CLUMSY_IMAGE_PNG {}: {error}", path.display()))
        }
        None => STANDARD.decode(PNG).unwrap(),
    };
    assert!(
        pixels.starts_with(b"\x89PNG\r\n\x1a\n"),
        "CLUMSY_IMAGE_PNG must contain a PNG image"
    );
    assert!(
        pixels.len() <= 4 * 1024 * 1024,
        "qualification image must fit the encoded image limit"
    );
    let image_url = format!("data:image/png;base64,{}", STANDARD.encode(pixels));

    // Starting idle avoids even preparing a tiny generated model. The harness
    // prepares its scratch directory and loads the supplied source directly,
    // with profile persistence disabled by the normal test harness.
    let mut server = Server::start_idle(&[], false);
    let load = json!({"model":model,"images":true,"served_model_name":"real-image-qualification",
        "overrides":{"device":device,"kv_format":"bf16","max_seq_len":2048,"lanes":1,
            "prefill_chunk_size":64,"compaction_max_tokens":64,"cache_mode":"host"},
        "generation":{"temperature":0.,"top_p":1.}});
    let (code, accepted) = server.request("POST", "/api/models/load", &load.to_string());
    assert_eq!(code, 202, "{accepted}");
    let deadline = Instant::now() + Duration::from_secs(300);
    let loaded = loop {
        let (code, state) = server.request("GET", "/api/status", "");
        assert_eq!(code, 200, "{state}");
        assert_ne!(state["state"], "error", "real checkpoint load failed: {state}");
        if state["state"] == "ready" {
            break state;
        }
        assert!(
            Instant::now() < deadline,
            "real checkpoint load did not finish: {state}"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(
        loaded["configuration"]["capabilities"]["image_input"]["supported"],
        true
    );
    assert_eq!(loaded["configuration"]["effective"]["images"], true);
    assert_eq!(loaded["configuration"]["effective"]["settings"]["kv_format"], "bf16");
    eprintln!(
        "real image HTTP checkpoint={} device={} instance={}",
        model.display(),
        device,
        loaded["instance_id"]
    );

    let (code, created) = server.request(
        "POST",
        "/api/sessions",
        r#"{"max_output_tokens":32,"auto_compact":false}"#,
    );
    assert_eq!(code, 201, "{created}");
    let path = format!("/api/sessions/{}", created["id"].as_str().unwrap());
    let first_input = json!([
        {"type":"input_image","image_url":image_url},
        {"type":"input_text","text":"Describe the main colors and shapes in this image in one short sentence."}
    ]);
    let followup = "Name one color in the image and say where it appears. Answer briefly.";
    let mut committed = created;
    for (label, input, vision_passes, cached) in [
        ("first", first_input.clone(), 1, false),
        ("follow-up", json!(followup), 0, true),
        (
            "second follow-up",
            json!("Name a different object or shape in the same image. Answer briefly."),
            0,
            true,
        ),
    ] {
        let body = json!({"input":input,"max_output_tokens":32,"temperature":0.,"top_p":1.});
        let connection = server.send("POST", &format!("{path}/responses"), &body.to_string());
        connection.set_read_timeout(Some(Duration::from_secs(300))).unwrap();
        let (code, response) = receive(connection);
        assert_eq!(code, 200, "{label}: {response}");
        let answer = response["output"][0]["content"][0]["text"]
            .as_str()
            .expect("text response");
        assert!(!answer.trim().is_empty(), "{label} answer is empty: {response}");
        assert!(
            (1..=32).contains(&response["usage"]["output_tokens"].as_u64().unwrap()),
            "{response}"
        );
        let metrics = &response["clumsy"]["metrics"];
        let cached_tokens = metrics["cached_tokens"].as_u64().expect("cached token metrics");
        eprintln!(
            "{label} answer (vision_passes={}, cached_tokens={cached_tokens}): {}",
            metrics["vision_passes"],
            answer.chars().take(512).collect::<String>()
        );
        assert_eq!(metrics["vision_passes"], vision_passes, "{label}: {response}");
        assert_eq!(
            cached_tokens > 0,
            cached,
            "{label}: the checkpoint's actual rendered history must extend its retained prefix: {response}"
        );
        assert_eq!(
            response["usage"]["input_tokens_details"]["cached_tokens"],
            cached_tokens
        );
        assert!(cached_tokens < metrics["input_tokens"].as_u64().unwrap());
        assert_eq!(recent(&server, &response), *metrics);
        let next = history(&server, &path);
        assert_eq!(
            next["revision"].as_u64().unwrap(),
            committed["revision"].as_u64().unwrap() + 1
        );
        assert_eq!(next["image_input"], true);
        let messages = next["messages"].as_array().unwrap();
        assert_eq!(messages.len(), committed["messages"].as_array().unwrap().len() + 2);
        assert_eq!(
            messages[0]["content"], first_input,
            "committed image source or part order changed"
        );
        assert_eq!(messages[messages.len() - 2]["content"], input);
        assert_eq!(messages.last().unwrap()["content"], answer);
        committed = next;
    }
    assert_eq!(
        committed["messages"][2]["content"], followup,
        "follow-up must remain text-only"
    );
    assert_eq!(server.request("DELETE", &path, "").0, 200);
    assert_eq!(server.request("GET", &path, "").0, 404);
    #[cfg(unix)]
    server.shutdown();
}
