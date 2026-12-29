//! Direct image HTTP ownership, PNG output and validation against tiny checkpoints.
use super::*;
use base64::{
    Engine,
    engine::general_purpose::STANDARD,
};

#[path = "image_generation/edits.rs"]
mod edits;

fn configuration() -> Value {
    let fixture = |name: &str| fixtures::fixture(name);
    json!({
        "model":"image-fixture",
        "processor":fixture("qwen3_vl/processor"),
        "text_encoder":fixture("qwen3_vl/text_encoder"),
        "transformer":fixture("qwen_image21_dit/transformer"),
        "decoder":fixture("qwen_image21_vae/vae"),
        "scheduler":fixture("qwen_image21_scheduler/scheduler"),
        "device":std::env::var("CLUMSY_DEVICE").unwrap_or_else(|_| "cpu".into()),
        "max_pixels":8192,"max_steps":1000,"max_tokens":128,"max_prefix_cache_bytes":24576
    })
}
pub(super) fn configure(server: &Server) {
    let (code, result) = server.request("POST", "/api/images/configuration", &configuration().to_string());
    assert_eq!(code, 200, "{result}");
    assert_eq!(result["busy"], false);
}
pub(super) fn request(steps: usize) -> Value {
    json!({"model":"image-fixture","prompt":"A red cube.","size":"64x32","steps":steps,"seed":2026})
}
#[cfg(feature = "openai-client")]
#[test]
#[ignore = "generated image checkpoints"]
fn stock_async_openai_image_generation_and_header_controls() {
    use async_openai::{
        Client,
        config::OpenAIConfig,
        traits::RequestOptionsBuilder,
        types::images as i,
    };
    let server = Server::start_idle(&[], false);
    configure(&server);
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let client = Client::with_config(
                OpenAIConfig::new()
                    .with_api_base(format!("http://{}/v1", server.address))
                    .with_api_key("local"),
            );
            let images = client
                .images()
                .header("x-clumsy-options", r#"{"steps":2,"seed":2026}"#)
                .unwrap();
            let request = i::CreateImageRequestArgs::default()
                .model(i::ImageModel::Other("image-fixture".into()))
                .prompt("A red cube.")
                .size(i::ImageSize::Other("64x32".into()))
                .n(1u8)
                .response_format(i::ImageResponseFormat::B64Json)
                .output_format(i::ImageOutputFormat::Png)
                .build()
                .unwrap();
            let result = images.generate(request).await.unwrap();
            let i::Image::B64Json { b64_json, .. } = result.data[0].as_ref() else {
                panic!("expected base64 PNG")
            };
            let png = STANDARD.decode(b64_json.as_bytes()).unwrap();
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
            let (_, native) = server.request(
                "POST",
                "/v1/images/generations",
                &super::image_generation::request(2).to_string(),
            );
            assert_eq!(native["data"][0]["b64_json"], b64_json.as_str());
        });
    image_status(&server, false);
}
fn image_status(server: &Server, busy: bool) -> Value {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let (_, status) = server.request("GET", "/api/status", "");
        if status["image_generation"]["busy"] == busy {
            return status;
        }
        assert!(Instant::now() < deadline, "image busy never became {busy}: {status}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
#[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
fn text_encoder_adapter_changes_fixed_seed_image_and_clears() {
    let server = Server::start_idle(&[], false);
    let local = server.root.join("conditioner");
    let wrong = server.root.join("wrong");
    let target = "model.language_model.layers.0.self_attn.v_proj";
    super::adapters::adapter(&local, &[(target, 64, 128)], json!({}));
    super::adapters::adapter(&wrong, &[(target, 64, 64)], json!({}));
    let select = |adapter| {
        let mut config = configuration();
        config["text_encoder_adapter"] = adapter;
        server.request("POST", "/api/images/configuration", &config.to_string())
    };
    let pixels = || {
        let (code, body) = server.request("POST", "/v1/images/generations", &request(2).to_string());
        assert_eq!(code, 200, "{body}");
        let data = STANDARD.decode(body["data"][0]["b64_json"].as_str().unwrap()).unwrap();
        image::load_from_memory_with_format(&data, image::ImageFormat::Png)
            .unwrap()
            .to_rgba8()
    };
    let (code, status) = select(Value::Null);
    assert_eq!(code, 200, "{status}");
    let bare = pixels();
    let (code, status) = select(json!(local));
    assert_eq!(code, 200, "{status}");
    let adapted = pixels();
    assert!(bare != adapted, "text adapter did not change fixed-seed pixels");
    let (code, status) = select(json!(wrong));
    assert_eq!(code, 400, "{status}");
    assert_eq!(status["error"]["param"], "text_encoder_adapter");
    assert!(
        pixels() == adapted,
        "a rejected replacement displaced the working adapter"
    );
    let (code, status) = select(Value::Null);
    assert_eq!(code, 200, "{status}");
    assert!(
        pixels() == bare,
        "clearing the text adapter did not restore bare pixels"
    );
}

#[test]
#[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
fn denoiser_adapter_changes_fixed_seed_pixels_at_nonzero_strength() {
    use super::adapters::{
        safetensors,
        values,
    };

    let server = Server::start_idle(&[], false);
    let file = server.root.join("pytorch_lora_weights.safetensors");
    let module = "transformer_blocks.0.attn.to_v";
    fs::write(
        &file,
        safetensors(&[
            (format!("{module}.lora_A.weight"), [4, 256], values(4 * 256, 1)),
            (format!("{module}.lora_B.weight"), [256, 4], values(256 * 4, 2)),
        ]),
    )
    .unwrap();
    #[cfg(unix)]
    {
        let blob = server.root.join("adapter-blob");
        fs::rename(&file, &blob).unwrap();
        std::os::unix::fs::symlink(blob, &file).unwrap();
    }
    let pixels = |adapter: Value| {
        let mut config = configuration();
        config["denoiser_adapter"] = adapter;
        let (code, status) = server.request("POST", "/api/images/configuration", &config.to_string());
        assert_eq!(code, 200, "{status}");
        let (code, rendered) = server.request("POST", "/v1/images/generations", &request(2).to_string());
        assert_eq!(code, 200, "{rendered}");
        let png = STANDARD
            .decode(rendered["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let rgba = image::load_from_memory_with_format(&png, image::ImageFormat::Png)
            .unwrap()
            .to_rgba8();
        assert_eq!(rgba.dimensions(), (64, 32));
        rgba
    };
    let bare = pixels(Value::Null);
    assert!(
        pixels(json!({"path":server.root, "strength":0})) == bare,
        "zero strength changed the image"
    );
    assert!(pixels(json!({"path":file})) != bare, "unit strength had no effect");
}

#[test]
#[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
fn direct_image_png_validation_and_fifo_handoff() {
    let server = Server::start_unloaded(&[], false);
    let (_, idle) = server.request("GET", "/api/status", "");
    assert_eq!(idle["image_generation"]["enabled"], true);
    assert_eq!(
        server
            .request("POST", "/v1/images/generations", &request(2).to_string())
            .0,
        503
    );
    configure(&server);
    let (_, models) = server.request("GET", "/v1/models", "");
    assert_eq!(models["data"][0]["id"], "image-fixture");
    for (field, value) in [
        ("size", json!("33x32")),
        ("size", json!("999999999999999999x32")),
        ("size", json!("128x128")),
        ("n", json!(2)),
        ("model", json!("other")),
        ("prompt", json!(" ")),
        ("steps", json!(1)),
        ("steps", json!(1001)),
        ("stream", json!(true)),
        ("response_format", json!("url")),
        ("output_format", json!("jpeg")),
        ("quality", json!("high")),
        ("seed", json!(-1)),
    ] {
        let mut invalid = request(2);
        invalid[field] = value;
        let (code, error) = server.request("POST", "/v1/images/generations", &invalid.to_string());
        assert_eq!(code, 400, "{field}: {error}");
    }
    assert!(image_status(&server, false)["image_generation"]["job"].is_null());
    let mut invalid_config = configuration();
    invalid_config["processor"] = json!("/missing-image-processor");
    assert_eq!(
        server
            .request("POST", "/api/images/configuration", &invalid_config.to_string())
            .0,
        400
    );
    let (_, status) = server.request("GET", "/api/status", "");
    assert_eq!(status["image_generation"]["configuration"]["model"], "image-fixture");
    let mut limited = configuration();
    limited["phase_memory"] = json!({"host_bytes":1});
    assert_eq!(
        server
            .request("POST", "/api/images/configuration", &limited.to_string())
            .0,
        200
    );
    let (code, rejected) = server.request("POST", "/v1/images/generations", &request(2).to_string());
    assert_eq!(code, 503, "{rejected}");
    assert_eq!(rejected["error"]["code"], "memory_admission_failed");
    let device: clumsy_tensor::DeviceSelector = limited["device"].as_str().unwrap().parse().unwrap();
    let message = rejected["error"]["message"].as_str().unwrap();
    assert!(message.contains(&format!("conditioning on {device}")), "{rejected}");
    let rejected_status = image_status(&server, false);
    assert_eq!(rejected_status["accepted_requests"], 0);
    assert_eq!(
        rejected_status["image_generation"]["job"]["memory_admission"]["accepted"],
        false
    );
    configure(&server);
    let (code, first) = server.request("POST", "/api/openai/v1/images/generations", &request(2).to_string());
    assert_eq!(code, 200, "{first}");
    assert!(first["created"].as_i64().unwrap() > 0);
    assert_eq!(first["data"].as_array().unwrap().len(), 1);
    assert_eq!(first["clumsy"]["seed"], "2026");
    let png = STANDARD.decode(first["data"][0]["b64_json"].as_str().unwrap()).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    let image = image::load_from_memory_with_format(&png, image::ImageFormat::Png).unwrap();
    assert_eq!((image.width(), image.height()), (64, 32));
    assert_eq!(image.color(), image::ColorType::Rgba8);
    let (code, second) = server.request("POST", "/api/openai/images/generations", &request(2).to_string());
    assert_eq!(code, 200, "{second}");
    assert_eq!(
        first["data"], second["data"],
        "same backend and seed must reproduce PNG after cleanup"
    );
    let status = image_status(&server, false);
    assert_eq!(status["accepted_requests"], 0);
    assert_eq!(status["image_generation"]["job"]["state"], "succeeded");
    assert_eq!(status["image_generation"]["job"]["completed_steps"], 2);
    assert_eq!(status["ready"], false, "image configuration must not enable text chat");
    assert_eq!(
        server
            .request("POST", "/api/models/load", &server.load_request("text", 32).to_string())
            .0,
        202
    );
    server.wait_state("ready");
    assert_eq!(
        server
            .request("POST", "/v1/images/generations", &request(2).to_string())
            .0,
        200
    );
    server.wait_state("released");
    let (code, restored) = server.request(
        "POST",
        "/v1/responses",
        &json!({"model":"text","input":"t1","max_output_tokens":16}).to_string(),
    );
    assert_eq!(code, 200, "{restored}");
    server.wait_state("ready");
    assert_eq!(
        server
            .request("POST", "/api/images/configuration", &configuration().to_string())
            .0,
        200
    );
    assert_eq!(server.request("POST", "/api/models/unload", "{}").0, 200);
    assert_eq!(server.request("DELETE", "/api/images/configuration", "").0, 200);
    assert_eq!(
        server
            .request("POST", "/v1/images/generations", &request(2).to_string())
            .0,
        503
    );
}

#[test]
#[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
fn direct_image_cancel_disconnect_and_retry_release_ownership() {
    let server = Server::start_unloaded(&[], false);
    configure(&server);
    let pending = server.send("POST", "/v1/images/generations", &request(1000).to_string());
    let status = image_status(&server, true);
    let id = status["image_generation"]["job"]["id"].as_str().unwrap();
    assert_eq!(
        server
            .request(
                "POST",
                "/api/models/load",
                &server.load_request("blocked", 32).to_string()
            )
            .0,
        409
    );
    assert_eq!(
        server
            .request("POST", "/api/images/configuration", &configuration().to_string())
            .0,
        409
    );
    let waiting = server.send("POST", "/v1/images/generations", &request(2).to_string());
    wait_queue(&server, 1);
    drop(waiting);
    let queued = wait_queue(&server, 0);
    assert_eq!(queued["image_generation"]["job"]["id"], id);
    assert_eq!(server.request("POST", "/api/images/stale/cancel", "{}").0, 404);
    assert_eq!(server.request("POST", &format!("/api/images/{id}/cancel"), "{}").0, 200);
    let (code, error) = receive(pending);
    assert_eq!(code, 400, "{error}");
    assert_eq!(error["error"]["code"], "request_cancelled");
    let status = image_status(&server, false);
    assert_eq!(status["accepted_requests"], 0);
    assert_eq!(status["image_generation"]["job"]["state"], "cancelled");
    let pending = server.send("POST", "/v1/images/generations", &request(1000).to_string());
    let status = image_status(&server, true);
    let next_id = status["image_generation"]["job"]["id"].as_str().unwrap();
    assert_ne!(next_id, id);
    assert_eq!(server.request("POST", &format!("/api/images/{id}/cancel"), "{}").0, 404);
    drop(pending);
    let status = image_status(&server, false);
    assert_eq!(status["accepted_requests"], 0);
    assert_eq!(status["image_generation"]["job"]["state"], "cancelled");
    let (code, result) = server.request("POST", "/v1/images/generations", &request(2).to_string());
    assert_eq!(code, 200, "{result}");
}

fn wait_queue(server: &Server, waiting: usize) -> Value {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let (_, status) = server.request("GET", "/api/status", "");
        if status["scheduler"]["waiting"] == waiting {
            return status;
        }
        assert!(
            Instant::now() < deadline,
            "FIFO never reached {waiting} waiters: {status}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
#[ignore = "generated image and Qwen fixtures: see MANUAL_TESTS.md"]
fn direct_image_fifo_preserves_qwen_text_state_and_restores_only_on_demand() {
    for mode in ["resident", "host", "disk"] {
        image_fifo_restore(mode);
    }
}

fn image_fifo_restore(mode: &str) {
    let server = Server::start_process(Some("qwen3_5"), false, &[], false, None);
    // The word-level fixture must round-trip generated t20..t29 tokens without
    // matching the EOS spelling "t2" inside them.
    let tokenizer_path = server.root.join("model/tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&fs::read(&tokenizer_path).unwrap()).unwrap();
    for token in tokenizer["added_tokens"].as_array_mut().unwrap() {
        token["single_word"] = true.into();
    }
    fs::write(tokenizer_path, tokenizer.to_string()).unwrap();
    configure(&server);
    let mut load = server.load_request("text", 64);
    load["overrides"]["device"] = configuration()["device"].clone();
    load["overrides"]["lanes"] = 1.into();
    server.set_cache_mode(&mut load, mode);
    let first = json!({"model":"text","input":"t1 t4 t7 t3","max_output_tokens":16});
    let run = |spec: &Value| {
        let (code, response) = server.request("POST", "/v1/responses", &spec.to_string());
        assert_eq!(code, 200, "{response}");
        response
    };
    assert_eq!(server.request("POST", "/api/models/load", &load.to_string()).0, 202);
    server.wait_state("ready");
    let first_response = run(&first);
    let continuation = json!({"model":"text","max_output_tokens":16,"input":[
        {"role":"user","content":"t1 t4 t7 t3"},
        {"role":"assistant","content":first_response["output"][0]["content"][0]["text"]},
        {"role":"user","content":"t9 t10"}]});
    let reference = run(&continuation);
    assert!(
        reference["usage"]["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
            > 0,
        "the fixture must render an exact extension before testing suspension: {reference}"
    );
    assert_eq!(server.request("POST", "/api/models/unload", "{}").0, 200);
    assert_eq!(server.request("POST", "/api/models/load", &load.to_string()).0, 202);
    let ready = server.wait_state("ready");
    assert_eq!(
        run(&first)["output"][0]["content"],
        first_response["output"][0]["content"]
    );
    let (code, image) = server.request("POST", "/v1/images/generations", &request(2).to_string());
    assert_eq!(code, 200, "{image}");
    let released = server.wait_state("released");
    assert_eq!(released["instance_id"], ready["instance_id"]);
    assert_eq!(released["worker_generation"], ready["worker_generation"]);
    assert_preserved_cache(&released, mode);
    assert!(released["device"].is_null());
    let (_, models) = server.request("GET", "/v1/models", "");
    assert!(
        models["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|model| model["id"] == "text")
    );
    let resumed = run(&continuation);
    assert_eq!(resumed["output"][0]["content"], reference["output"][0]["content"]);
    assert_eq!(
        resumed["usage"]["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
            > 0,
        mode != "resident",
        "first={first_response}; uninterrupted={reference}; resumed={resumed}"
    );
    let restored = server.wait_state("ready");
    assert_eq!(restored["instance_id"], ready["instance_id"]);
    assert_eq!(
        restored["worker_generation"].as_u64().unwrap(),
        ready["worker_generation"].as_u64().unwrap() + 1
    );
    assert_preserved_cache(&restored, mode);
    let incompatible = run(&json!({"model":"text","input":"t12 t13","max_output_tokens":16}));
    assert_eq!(incompatible["usage"]["input_tokens_details"]["cached_tokens"], 0);

    // Automatic release keeps the logical instance available for restoration;
    // explicit provider unload must retire that same suspended instance.
    let (code, image) = server.request("POST", "/v1/images/generations", &request(2).to_string());
    assert_eq!(code, 200, "{image}");
    let suspended = server.wait_state("released");
    assert_eq!(suspended["instance_id"], restored["instance_id"]);
    assert_eq!(suspended["worker_generation"], restored["worker_generation"]);
    assert_preserved_cache(&suspended, mode);
    let (code, catalog) = server.request("GET", "/models", "");
    assert_eq!(code, 200, "{catalog}");
    let text = catalog["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == "text")
        .unwrap();
    assert_eq!(text["status"]["value"], "sleeping");
    assert_eq!(text["instance_id"], suspended["instance_id"]);
    let (code, unloaded) = server.request(
        "POST",
        "/models/unload",
        &json!({"model":"text","instance_id":suspended["instance_id"]}).to_string(),
    );
    assert_eq!(code, 200, "{unloaded}");
    assert_eq!(unloaded["success"], true);
    let idle = server.wait_state("idle");
    assert!(idle["device"].is_null());
    assert_eq!(idle["host_cache_bytes"], 0);
    let (code, rejected) = server.request("POST", "/v1/responses", &first.to_string());
    assert_eq!(code, 503, "{rejected}");
    assert_eq!(rejected["error"]["code"], "model_not_loaded");
    assert_eq!(server.wait_state("idle")["host_cache_bytes"], 0);
    #[cfg(feature = "logforth")]
    {
        let log = fs::read_to_string(server.root.join("server.log")).unwrap();
        let releases: Vec<Value> = log
            .lines()
            .filter(|line| line.contains("worker_released"))
            .map(|line| serde_json::from_str(line.split_once("release=").unwrap().1).unwrap())
            .collect();
        assert_eq!(releases.len(), 2);
        for release in releases {
            let expected =
                release["resident_weight_bytes"].as_u64().unwrap() + release["cache_allocated_bytes"].as_u64().unwrap();
            assert!(expected > 0);
            if configuration()["device"].as_str().unwrap() != "cpu" {
                let available = |snapshot: &Value| {
                    snapshot["free_bytes"].as_u64().unwrap() + snapshot["reusable_pool_bytes"].as_u64().unwrap()
                };
                let reclaimed = available(&release["after"]).saturating_sub(available(&release["before"]));
                assert!(
                    reclaimed >= expected - expected / 10,
                    "mode={mode} expected={expected} reclaimed={reclaimed} {release}"
                );
            }
            println!("FIFO_RELEASE mode={mode} release={release}");
        }
    }
    println!(
        "FIFO_RESTORE mode={mode} cached_tokens={} backing={}",
        resumed["usage"]["input_tokens_details"]["cached_tokens"], restored["disk_cache"]
    );
}

#[test]
#[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
fn direct_image_fifo_cancellation_and_order_across_text_and_images() {
    let server = Server::start();
    configure(&server);
    let first = server.send("POST", "/v1/images/generations", &request(1000).to_string());
    let active = denoising_status(&server);
    let generation = active["worker_generation"].as_u64().unwrap();
    let id = active["image_generation"]["job"]["id"].as_str().unwrap();
    let abandoned = server.send(
        "POST",
        "/v1/responses",
        &json!({"model":"tiny","input":"t1","max_output_tokens":16}).to_string(),
    );
    wait_queue(&server, 1);
    drop(abandoned);
    wait_queue(&server, 0);
    let text = server.send(
        "POST",
        "/v1/responses",
        &json!({"model":"tiny","input":"t1","max_output_tokens":16}).to_string(),
    );
    wait_queue(&server, 1);
    let waiting_since = Instant::now();
    std::thread::sleep(Duration::from_millis(150));
    let image = server.send("POST", "/v1/images/generations", &request(2).to_string());
    wait_queue(&server, 2);
    let fifo_wait_ms = waiting_since.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(server.request("POST", &format!("/api/images/{id}/cancel"), "{}").0, 200);
    assert_eq!(receive(first).0, 400);
    let (code, response) = receive(text);
    assert_eq!(code, 200, "{response}");
    let text_id = response["id"].clone();
    let (code, response) = receive(image);
    assert_eq!(code, 200, "{response}");
    let status = server.wait_state("released");
    assert_eq!(status["worker_generation"].as_u64().unwrap(), generation + 1);
    assert_eq!(status["accepted_requests"], 0);
    assert_eq!(status["scheduler"]["waiting"], 0);
    assert_eq!(status["scheduler"]["active"], false);
    let metrics = status["runtime"]["recent"]
        .as_array()
        .unwrap()
        .iter()
        .find(|metrics| metrics["request_id"] == text_id)
        .unwrap();
    for field in ["queue_ms", "ttft_ms", "total_ms"] {
        assert!(
            metrics[field].as_f64().unwrap() >= fifo_wait_ms,
            "{field} must include at least {fifo_wait_ms:.1} ms waiting behind the image: {metrics}"
        );
    }
}

#[cfg(unix)]
#[test]
#[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
fn direct_image_shutdown_drains_active_request() {
    let mut server = Server::start_idle(&[], false);
    configure(&server);
    let _pending = server.send("POST", "/v1/images/generations", &request(1000).to_string());
    denoising_status(&server);
    server.shutdown();
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
fn direct_image_fifo_terminal_wait_keeps_status_and_cancellation_live() {
    use std::io::BufRead;
    let mut server = Server::start_with(&["--stdin-json"], true);
    configure(&server);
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
            if sender
                .send(serde_json::from_str::<Value>(&line.unwrap()).unwrap())
                .is_err()
            {
                break;
            }
        }
    });
    let first = server.send("POST", "/v1/images/generations", &request(1000).to_string());
    let active = denoising_status(&server);
    let generation = active["worker_generation"].as_u64().unwrap();
    let image_id = active["image_generation"]["job"]["id"].as_str().unwrap();
    let turn = json!({"type":"message","session_id":id,"input":"t1","max_output_tokens":16});
    writeln!(server.child.stdin.as_mut().unwrap(), "{turn}").unwrap();
    wait_queue(&server, 1);
    writeln!(server.child.stdin.as_mut().unwrap(), "{}", json!({"type":"status"})).unwrap();
    let status = receiver
        .recv_timeout(Duration::from_secs(5))
        .expect("status must respond while text waits");
    assert_eq!(status["type"], "status", "{status}");
    assert_eq!(status["scheduler"]["waiting"], 1);
    writeln!(
        server.child.stdin.as_mut().unwrap(),
        "{}",
        json!({"type":"cancel","session_id":id})
    )
    .unwrap();
    wait_queue(&server, 0);
    let (_, history) = server.request("GET", &format!("/api/sessions/{id}"), "");
    assert_eq!(history["revision"], 0);
    assert_eq!(
        server
            .request("POST", &format!("/api/images/{image_id}/cancel"), "{}")
            .0,
        200
    );
    assert_eq!(receive(first).0, 400);
    let suspended = server.wait_state("released");
    assert_eq!(suspended["worker_generation"], generation);
    writeln!(server.child.stdin.as_mut().unwrap(), "{turn}").unwrap();
    loop {
        let event = receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("terminal must restore text on demand");
        if event["type"] == "error" {
            assert_eq!(event["error"]["code"], "request_cancelled", "{event}");
        }
        if event["type"] == "response.done" {
            assert_eq!(event["session_id"], id);
            assert_ne!(event["response"]["status"], "failed");
            break;
        }
    }
    let ready = server.wait_state("ready");
    assert_eq!(ready["worker_generation"].as_u64().unwrap(), generation + 1);
    drop(server.child.stdin.take());
    server.shutdown();
    reader.join().unwrap();
}

#[cfg(feature = "ggml")]
async fn write_q8_gguf_copies(
    source_path: &std::path::Path,
    directory: &std::path::Path,
    copy: &std::path::Path,
) -> anyhow::Result<()> {
    use clumsy_nn::{
        Device,
        GgufArchive,
        SourceArchive,
    };
    use clumsy_transformer::qwen::image2_1::dit::Transformer;

    let original = fs::read(source_path)?;
    let source = SourceArchive::from_bytes(&original)?;
    let state = source.inspect_state()?.state;
    let bytes = |name: &str| {
        let tensor = &source.tensors()[name];
        let offset = usize::try_from(tensor.offset).unwrap();
        &original[offset..offset + tensor.length]
    };
    let mut header = b"GGUF".to_vec();
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(state.len() as u64).to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes()); // Real Diffusers-named GGUFs may have no metadata.
    let mut payload = Vec::new();
    for info in &state {
        assert_eq!(info.dtype, clumsy_tensor::DType::BF16);
        let kind = match info.encoding {
            None => 30u32,
            Some(clumsy_tensor::QuantizedFormat::Q8_0) => 8,
            other => panic!("unexpected fixture encoding {other:?}"),
        };
        header.extend_from_slice(&(info.name.len() as u64).to_le_bytes());
        header.extend_from_slice(info.name.as_bytes());
        header.extend_from_slice(&(info.shape.len() as u32).to_le_bytes());
        for &dim in info.shape.iter().rev() {
            header.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        header.extend_from_slice(&kind.to_le_bytes());
        header.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        payload.extend_from_slice(bytes(&info.name));
        payload.resize(payload.len().next_multiple_of(32), 0);
    }
    header.resize(header.len().next_multiple_of(32), 0);
    header.extend_from_slice(&payload);
    let destination = directory.join("diffusion_pytorch_model.gguf");
    fs::write(&destination, header)?;

    Transformer::load(directory, Device::Cpu)
        .await?
        .placement()
        .export(
            copy,
            clumsy_nn::ExportRequest::File {
                buffer_bytes: 4096,
                metadata: &Default::default(),
                encoding: clumsy_nn::EncodingPolicy::Copy,
                observer: Some(&clumsy_nn::ExportControl::new()),
            },
        )
        .await?;
    let gguf = GgufArchive::open(destination).await?.into_inference_weight_source()?;
    for mut archive in [gguf, SourceArchive::open(copy).await?] {
        assert!(archive.is_gguf());
        assert_eq!(archive.tensors().len(), state.len());
        for info in &state {
            let name = &info.name;
            let actual = archive.saved_weight(name)?;
            assert_eq!(actual.shape, info.shape, "{name}");
            assert_eq!(actual.dtype, info.dtype, "{name}");
            assert_eq!(actual.encoding, info.encoding, "{name}");
            let expected = bytes(name);
            let mut data = vec![0; expected.len()];
            archive.read_range(&archive.range(name)?, &mut data).await?;
            assert!(data == expected, "changed payload: {name}");
        }
    }
    Ok(())
}

#[cfg(feature = "ggml")]
#[test]
#[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
fn direct_image_native_q8_weight_overrides() {
    use clumsy_transformer::qwen::{
        image2_1::dit::Transformer,
        qwen3_vl::TextEncoder,
    };
    let server = Server::start_idle(&[], false);
    let encoder_path = server.root.join("encoder-q8.safetensors");
    let transformer_path = server.root.join("transformer-q8.safetensors");
    clumsy_runtime::run(async {
        let encoder = TextEncoder::load(fixtures::fixture("qwen3_vl/text_encoder"), clumsy_tensor::Device::Cpu).await?;
        encoder
            .placement()
            .export(
                &encoder_path,
                clumsy_nn::ExportRequest::File {
                    buffer_bytes: 4096,
                    metadata: &Default::default(),
                    encoding: clumsy_nn::EncodingPolicy::Selected {
                        format: clumsy_nn::QuantizedFormat::Q8_0,
                        select: |name| name.ends_with("_proj.weight"),
                    },
                    observer: None,
                },
            )
            .await?;
        drop(encoder);
        let transformer = Transformer::load(
            fixtures::fixture("qwen_image21_dit/transformer"),
            clumsy_tensor::Device::Cpu,
        )
        .await?;
        transformer
            .placement()
            .export(
                &transformer_path,
                clumsy_nn::ExportRequest::File {
                    buffer_bytes: 4096,
                    metadata: &Default::default(),
                    encoding: clumsy_nn::EncodingPolicy::Selected {
                        format: clumsy_nn::QuantizedFormat::Q8_0,
                        select: |name| {
                            matches!(
                                name,
                                "modulation.1.weight"
                                    | "norm_out.linear.weight"
                                    | "proj_out.weight"
                                    | "time_text_embed.timestep_embedder.linear_1.weight"
                                    | "time_text_embed.timestep_embedder.linear_2.weight"
                            ) || name.starts_with("transformer_blocks.")
                                && [
                                    "attn.to_q.weight",
                                    "attn.to_k.weight",
                                    "attn.to_v.weight",
                                    "attn.to_out.0.weight",
                                    "img_mlp.proj.weight",
                                    "img_mlp.gate_layer.weight",
                                    "img_mlp.out.weight",
                                ]
                                .iter()
                                .any(|suffix| name.ends_with(suffix))
                        },
                    },
                    observer: None,
                },
            )
            .await?;
        Ok::<_, anyhow::Error>(())
    })
    .unwrap();
    let mut config = configuration();
    config["text_encoder_weights"] = json!(encoder_path);
    config["transformer_weights"] = json!(transformer_path);
    let configure = |config: &Value| {
        let (code, result) = server.request("POST", "/api/images/configuration", &config.to_string());
        assert_eq!(code, 200, "{result}");
    };
    let generate = || {
        let (code, result) = server.request("POST", "/v1/images/generations", &request(2).to_string());
        assert_eq!(code, 200, "{result}");
        result["data"].clone()
    };
    let pixels = |data: &Value| {
        let png = STANDARD.decode(data[0]["b64_json"].as_str().unwrap()).unwrap();
        let image = image::load_from_memory_with_format(&png, image::ImageFormat::Png).unwrap();
        assert_eq!((image.width(), image.height()), (64, 32));
        assert_eq!(image.color(), image::ColorType::Rgba8);
        image.into_rgba8()
    };
    configure(&config);
    let native = generate();
    let native_pixels = pixels(&native);
    assert_eq!(
        image_status(&server, false)["image_generation"]["job"]["state"],
        "succeeded"
    );
    assert!(generate() == native, "native Q8 must reproduce its PNG after cleanup");
    let transformer_dir = server.root.join("gguf-transformer");
    fs::create_dir(&transformer_dir).unwrap();
    fs::copy(
        fixtures::fixture("qwen_image21_dit/transformer").join("config.json"),
        transformer_dir.join("config.json"),
    )
    .unwrap();
    let copy = server.root.join("gguf-copy.safetensors");
    clumsy_runtime::run(write_q8_gguf_copies(&transformer_path, &transformer_dir, &copy)).unwrap();
    let mut gguf_config = config.clone();
    gguf_config["transformer"] = json!(transformer_dir);
    gguf_config.as_object_mut().unwrap().remove("transformer_weights");
    configure(&gguf_config);
    let gguf = generate();
    let gguf_pixels = pixels(&gguf);
    // Even on CPU, GGUF can pack activations to Q8_1 instead of reconstructing
    // each weight in BF16. Bound typical and worst-case error separately.
    if config["device"] == "cpu" {
        for channel in 0..4 {
            let mut squared = 0.0;
            let mut peak = 0;
            for (a, b) in native_pixels.pixels().zip(gguf_pixels.pixels()) {
                let delta = a[channel].abs_diff(b[channel]);
                squared += f64::from(delta).powi(2);
                peak = peak.max(delta);
            }
            let rmse = (squared / f64::from(native_pixels.width() * native_pixels.height())).sqrt();
            assert!(
                rmse <= 1.0 && peak <= 4,
                "RGBA channel {channel}: RMSE {rmse}, peak {peak}"
            );
        }
    }
    assert_eq!(image_status(&server, false)["accepted_requests"], 0);
    assert!(generate() == gguf, "GGUF must reproduce its PNG after cleanup");
    assert_eq!(image_status(&server, false)["accepted_requests"], 0);

    config["transformer_weights"] = json!(copy);
    configure(&config);
    assert!(generate() == gguf, "the native GGUF copy must retain the exact PNG");
    assert_eq!(image_status(&server, false)["accepted_requests"], 0);
}

#[test]
#[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
fn direct_image_tokenizer_validation_is_a_request_error() {
    let server = Server::start_idle(&[], false);
    configure(&server);
    for prompt in ["A <|image_pad|> cube.".to_owned(), "A red cube. ".repeat(256)] {
        let mut invalid = request(2);
        invalid["prompt"] = json!(prompt);
        let (code, error) = server.request("POST", "/v1/images/generations", &invalid.to_string());
        assert_eq!(code, 400, "{error}");
        assert_eq!(error["error"]["param"], "prompt");
        assert_eq!(image_status(&server, false)["accepted_requests"], 0);
    }
    let (code, result) = server.request("POST", "/v1/images/generations", &request(2).to_string());
    assert_eq!(code, 200, "{result}");
}

#[test]
#[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
fn direct_image_omitted_seed_is_fresh_and_replayable() {
    let server = Server::start_idle(&[], false);
    configure(&server);
    let mut random = request(2);
    random.as_object_mut().unwrap().remove("seed");
    let (code, first) = server.request("POST", "/v1/images/generations", &random.to_string());
    assert_eq!(code, 200, "{first}");
    let (code, second) = server.request("POST", "/v1/images/generations", &random.to_string());
    assert_eq!(code, 200, "{second}");
    assert_ne!(
        first["clumsy"]["seed"], second["clumsy"]["seed"],
        "omitted seeds must draw fresh entropy"
    );
    assert_ne!(first["data"], second["data"]);
    let seed = first["clumsy"]["seed"].as_str().unwrap().parse::<u64>().unwrap();
    assert!(seed < (1u64 << 53));
    random["seed"] = json!(seed);
    let (code, replay) = server.request("POST", "/v1/images/generations", &random.to_string());
    assert_eq!(code, 200, "{replay}");
    assert_eq!(first["data"], replay["data"]);
}

fn denoising_status(server: &Server) -> Value {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let (_, status) = server.request("GET", "/api/status", "");
        let image = &status["image_generation"];
        let job = &image["job"];
        let completed = job["completed_steps"].as_u64().unwrap_or(0);
        if image["busy"] == true && job["phase"] == "denoising" && completed > 0 && completed < 1000 {
            return status;
        }
        assert!(
            job["state"] != "succeeded",
            "generation finished before active denoising was observable: {image}"
        );
        assert!(Instant::now() < deadline, "no active denoising step: {image}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
#[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
fn direct_image_cancel_with_resident_denoiser() {
    let server = Server::start_unloaded(&[], false);
    configure(&server);
    let pending = server.send("POST", "/v1/images/generations", &request(1000).to_string());
    let status = denoising_status(&server);
    let id = status["image_generation"]["job"]["id"].as_str().unwrap();
    assert_eq!(server.request("POST", &format!("/api/images/{id}/cancel"), "{}").0, 200);
    let (code, error) = receive(pending);
    assert_eq!(code, 400, "{error}");
    assert_eq!(error["error"]["code"], "request_cancelled");
    assert_eq!(image_status(&server, false)["accepted_requests"], 0);
    let pending = server.send("POST", "/v1/images/generations", &request(1000).to_string());
    denoising_status(&server);
    drop(pending);
    assert_eq!(
        image_status(&server, false)["image_generation"]["job"]["state"],
        "cancelled"
    );
    assert_eq!(
        server
            .request(
                "POST",
                "/api/models/load",
                &server.load_request("after-image", 32).to_string()
            )
            .0,
        202
    );
    server.wait_state("ready");
}
