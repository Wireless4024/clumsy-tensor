//! Multipart editing through all OpenAI mounts and the shared image worker.
use super::*;
use image::ImageEncoder;

const BOUNDARY: &str = "clumsy-http-edit-boundary";

fn edit_configuration() -> Value {
    let mut config = configuration();
    config["processor"] = json!(fixtures::fixture("qwen3_vl_visual/processor"));
    config["text_encoder"] = json!(fixtures::fixture("qwen3_vl_visual/text_encoder"));
    config["vision_encoder_weights"] = json!(fixtures::fixture("qwen3_vl_visual/text_encoder/model.safetensors"));
    config["decoder"] = json!(fixtures::fixture("qwen_image21_vae/reference-vae"));
    config["max_tokens"] = 256.into();
    config["max_prefix_cache_bytes"] = (8 * 1024 * 1024).into();
    config
}

fn configure_edit(server: &Server) {
    let (code, result) = server.request("POST", "/api/images/configuration", &edit_configuration().to_string());
    assert_eq!(code, 200, "{result}");
}

fn png() -> Vec<u8> {
    let pixels: Vec<u8> = (0..64 * 96 * 4).map(|i| (i * 31 + i / 17) as u8).collect();
    let mut bytes = Vec::new();
    image::codecs::png::PngEncoder::new(&mut bytes)
        .write_image(&pixels, 96, 64, image::ExtendedColorType::Rgba8)
        .unwrap();
    bytes
}

fn second_png() -> Vec<u8> {
    let pixels: Vec<u8> = (0..96 * 64 * 4).map(|i| (i * 67 + i / 13) as u8).collect();
    let mut bytes = Vec::new();
    image::codecs::png::PngEncoder::new(&mut bytes)
        .write_image(&pixels, 64, 96, image::ExtendedColorType::Rgba8)
        .unwrap();
    bytes
}

#[cfg(feature = "openai-client")]
#[test]
#[ignore = "generated visual and complete VAE checkpoints"]
fn stock_async_openai_multiple_reference_edit() {
    use async_openai::{
        Client,
        config::OpenAIConfig,
        traits::RequestOptionsBuilder,
        types::images as i,
    };
    let server = Server::start_idle(&[], false);
    configure_edit(&server);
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
            let request = i::CreateImageEditRequestArgs::default()
                .model(i::ImageModel::Other("image-fixture".into()))
                .prompt("Make it blue.")
                .size(i::ImageSize::Other("64x32".into()))
                .n(1u8)
                .image(vec![
                    i::ImageInput::from_vec_u8("first.png".into(), png()),
                    i::ImageInput::from_vec_u8("second.png".into(), second_png()),
                ])
                .response_format(i::ImageResponseFormat::B64Json)
                .output_format(i::ImageOutputFormat::Png)
                .build()
                .unwrap();
            let result = images.edit(request).await.unwrap();
            let i::Image::B64Json { b64_json, .. } = result.data[0].as_ref() else {
                panic!("expected base64 PNG")
            };
            assert_eq!(
                &STANDARD.decode(b64_json.as_bytes()).unwrap()[..8],
                b"\x89PNG\r\n\x1a\n"
            );
        });
    image_status(&server, false);
}

fn spec(steps: usize) -> Value {
    let mut spec = request(steps);
    spec["prompt"] = "Make it blue.".into();
    // OpenWebUI 0.13.4 sends these scalar fields and image[].
    spec["n"] = 1.into();
    spec["response_format"] = "b64_json".into();
    spec
}

fn multipart(spec: &Value, images: &[(&str, &[u8])], extra: &[(&str, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, value) in spec.as_object().unwrap() {
        let value = value.as_str().map(str::to_owned).unwrap_or_else(|| value.to_string());
        body.extend_from_slice(
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes(),
        );
    }
    for (name, bytes) in images {
        body.extend_from_slice(format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"reference.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes());
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    for (name, bytes) in extra {
        body.extend_from_slice(
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    body
}

fn send_with_headers(server: &Server, path: &str, body: &[u8], content_type: &str, origin: Option<&str>) -> TcpStream {
    let mut connection = TcpStream::connect(server.address).unwrap();
    connection.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    connection.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
    write!(connection, "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n", server.address, body.len()).unwrap();
    if let Some(origin) = origin {
        write!(connection, "Origin: {origin}\r\n").unwrap();
    }
    connection.write_all(b"\r\n").unwrap();
    connection.write_all(body).unwrap();
    server.requests.set(server.requests.get() + 1);
    connection
}

fn send(server: &Server, path: &str, body: &[u8]) -> TcpStream {
    send_with_headers(
        server,
        path,
        body,
        &format!("multipart/form-data; boundary={BOUNDARY}"),
        None,
    )
}

#[test]
#[ignore = "generated visual and complete VAE checkpoints: see MANUAL_TESTS.md"]
fn direct_image_edits_validate_multipart_and_support_all_openai_mounts() {
    let server = Server::start_unloaded(&[], false);
    let png = png();
    let body = multipart(&spec(2), &[("image[]", &png)], &[]);
    assert_eq!(receive(send(&server, "/v1/images/edits", &body)).0, 503);
    configure(&server);
    let (code, error) = receive(send(&server, "/v1/images/edits", &body));
    assert_eq!(code, 503, "{error}");
    assert_eq!(error["error"]["code"], "image_edit_not_configured");
    configure_edit(&server);
    assert_eq!(server.request("POST", "/v1/images/edits", &spec(2).to_string()).0, 415);
    assert_eq!(receive(send(&server, "/v1/images/generations", &body)).0, 415);
    assert_eq!(
        receive(send_with_headers(
            &server,
            "/v1/images/edits",
            &body,
            "multipart/form-data",
            None
        ))
        .0,
        400
    );
    let (code, error) = receive(send_with_headers(
        &server,
        "/v1/images/edits",
        &body,
        &format!("multipart/form-data; boundary={BOUNDARY}"),
        Some("http://foreign.example"),
    ));
    assert_eq!(code, 403, "{error}");
    assert_eq!(error["error"]["code"], "foreign_origin");
    for images in [
        vec![],
        vec![("image", &png[..]), ("image[]", &png[..])],
        vec![("image[]", &png[..]); 5],
        vec![("image[]", &png[..]), ("image[]", b"not an image".as_slice())],
        vec![("image", b"not an image".as_slice())],
        vec![("image", b"https://example.test/reference.png".as_slice())],
    ] {
        let (code, error) = receive(send(&server, "/v1/images/edits", &multipart(&spec(2), &images, &[])));
        assert_eq!(code, 400, "{error}");
    }
    for extra in [
        vec![("mask", b"unsupported".as_slice())],
        vec![("prompt", b"duplicate".as_slice())],
    ] {
        assert_eq!(
            receive(send(
                &server,
                "/v1/images/edits",
                &multipart(&spec(2), &[("image", &png)], &extra)
            ))
            .0,
            400
        );
    }
    for (field, value) in [
        ("n", json!(2)),
        ("seed", json!(-1)),
        ("steps", json!(1)),
        ("response_format", json!("url")),
        ("stream", json!(true)),
        ("size", json!("33x32")),
    ] {
        let mut invalid = spec(2);
        invalid[field] = value;
        let (code, error) = receive(send(
            &server,
            "/v1/images/edits",
            &multipart(&invalid, &[("image", &png)], &[]),
        ));
        assert_eq!(code, 400, "{field}: {error}");
    }
    let status = image_status(&server, false);
    assert_eq!(status["accepted_requests"], 0);
    assert!(status["image_generation"]["job"].is_null());
    let mut expected = None;
    for (path, name) in [
        ("/v1/images/edits", "image[]"),
        ("/api/openai/images/edits", "image"),
        ("/api/openai/v1/images/edits", "image[]"),
    ] {
        let (code, result) = receive(send(&server, path, &multipart(&spec(2), &[(name, &png)], &[])));
        assert_eq!(code, 200, "{path}: {result}");
        assert_eq!(result["clumsy"]["seed"], "2026");
        assert_eq!(result["clumsy"]["steps"], 2);
        assert_eq!(result["size"], "64x32");
        let decoded = STANDARD
            .decode(result["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let output = image::load_from_memory_with_format(&decoded, image::ImageFormat::Png).unwrap();
        assert_eq!((output.width(), output.height()), (64, 32));
        assert_eq!(output.color(), image::ColorType::Rgba8);
        if let Some(expected) = &expected {
            assert_eq!(
                expected, &result["data"],
                "same seed and reference reproduce the output after cleanup"
            );
        } else {
            expected = Some(result["data"].clone());
        }
    }
    let status = image_status(&server, false);
    assert_eq!(status["accepted_requests"], 0);
    assert_eq!(status["image_generation"]["job"]["state"], "succeeded");
}

#[test]
#[ignore = "generated visual and complete VAE checkpoints: see MANUAL_TESTS.md"]
fn direct_image_edits_share_fifo_cancellation_disconnect_and_admission_cleanup() {
    let server = Server::start_unloaded(&[], false);
    let png = png();
    let second = second_png();
    let body = |steps| multipart(&spec(steps), &[("image[]", &png), ("image[]", &second)], &[]);
    let mut limited = edit_configuration();
    limited["phase_memory"] = json!({"host_bytes":1});
    assert_eq!(
        server
            .request("POST", "/api/images/configuration", &limited.to_string())
            .0,
        200
    );
    let (code, error) = receive(send(&server, "/v1/images/edits", &body(2)));
    assert_eq!(code, 503, "{error}");
    assert_eq!(error["error"]["code"], "memory_admission_failed");
    assert_eq!(image_status(&server, false)["accepted_requests"], 0);
    configure_edit(&server);
    let pending = send(&server, "/v1/images/edits", &body(1000));
    let status = image_status(&server, true);
    let id = status["image_generation"]["job"]["id"].as_str().unwrap();
    let waiting = server.send("POST", "/v1/images/generations", &request(2).to_string());
    wait_queue(&server, 1);
    drop(waiting);
    wait_queue(&server, 0);
    assert_eq!(server.request("POST", &format!("/api/images/{id}/cancel"), "{}").0, 200);
    let (code, error) = receive(pending);
    assert_eq!(code, 400, "{error}");
    assert_eq!(error["error"]["code"], "request_cancelled");
    assert_eq!(image_status(&server, false)["accepted_requests"], 0);
    let pending = server.send("POST", "/v1/images/generations", &request(1000).to_string());
    let status = image_status(&server, true);
    let id = status["image_generation"]["job"]["id"].as_str().unwrap();
    let waiting = send(&server, "/v1/images/edits", &body(2));
    wait_queue(&server, 1);
    drop(waiting);
    wait_queue(&server, 0);
    assert_eq!(server.request("POST", &format!("/api/images/{id}/cancel"), "{}").0, 200);
    assert_eq!(receive(pending).0, 400);
    image_status(&server, false);
    let pending = send(&server, "/v1/images/edits", &body(1000));
    image_status(&server, true);
    drop(pending);
    let status = image_status(&server, false);
    assert_eq!(status["accepted_requests"], 0);
    assert_eq!(status["image_generation"]["job"]["state"], "cancelled");
    let (code, result) = receive(send(&server, "/v1/images/edits", &body(2)));
    assert_eq!(code, 200, "{result}");
}

#[test]
#[ignore = "generated visual and complete VAE checkpoints: see MANUAL_TESTS.md"]
fn direct_image_multiple_references_reproduce_output_for_both_field_spellings() {
    let server = Server::start_unloaded(&[], false);
    configure_edit(&server);
    let background = png();
    let person = second_png();
    let mut request = spec(2);
    request["prompt"] = "Place the person from image 2 into image 1.".into();
    let mut expected = None;
    for name in ["image", "image[]"] {
        let (code, result) = receive(send(
            &server,
            "/v1/images/edits",
            &multipart(&request, &[(name, &background), (name, &person)], &[]),
        ));
        assert_eq!(code, 200, "{name}: {result}");
        assert_eq!(result["data"].as_array().unwrap().len(), 1);
        assert_eq!(result["size"], "64x32");
        let bytes = STANDARD
            .decode(result["data"][0]["b64_json"].as_str().unwrap())
            .unwrap();
        let image = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png).unwrap();
        assert_eq!((image.width(), image.height()), (64, 32));
        if let Some(expected) = &expected {
            assert_eq!(
                expected, &result["data"],
                "ordered references must survive both multipart aliases and cleanup"
            );
        } else {
            expected = Some(result["data"].clone());
        }
        let status = image_status(&server, false);
        assert_eq!(status["scheduler"]["active"], false);
        assert_eq!(status["scheduler"]["waiting"], 0);
        assert_eq!(status["image_generation"]["job"]["state"], "succeeded");
    }
}

#[test]
#[ignore = "generated visual and complete VAE checkpoints: see MANUAL_TESTS.md"]
fn direct_image_edits_reject_invalid_expanded_prompts_before_loading_and_allow_retry() {
    use clumsy_transformer::qwen::image2_1::PromptProcessor;

    let server = Server::start_unloaded(&[], false);
    let png = png();
    configure_edit(&server);
    let reject = |prompt: &str, message: &str| {
        let mut invalid = spec(2);
        invalid["prompt"] = prompt.into();
        let (code, error) = receive(send(
            &server,
            "/v1/images/edits",
            &multipart(&invalid, &[("image[]", &png)], &[]),
        ));
        assert_eq!(code, 400, "{error}");
        assert_eq!(error["error"]["code"], "invalid_parameter");
        assert_eq!(error["error"]["param"], "prompt");
        assert!(error["error"]["message"].as_str().unwrap().contains(message), "{error}");
        let status = image_status(&server, false);
        assert_eq!(status["accepted_requests"], 0);
        assert_eq!(status["scheduler"]["active"], false);
        assert_eq!(status["scheduler"]["waiting"], 0);
        let job = &status["image_generation"]["job"];
        assert_eq!(job["state"], "failed");
        assert_eq!(job["completed_steps"], 0);
        assert!(job["weight_bytes"].is_null());
        assert!(job["memory_admission"].is_null());
    };
    reject("A <|image_pad|> cube.", "image/video tokens");
    reject(&"A red cube. ".repeat(256), "context limit");

    let processor = PromptProcessor::load(fixtures::fixture("qwen3_vl_visual/processor")).unwrap();
    let prompt = "Make it blue.";
    // This upload becomes 32x64 pixels: its merged visual grid has two rows.
    // A cap fitting the plain prompt and the one-placeholder edit template
    // must still reject the full two-row image expansion.
    let cap = processor.prepare_images(prompt, 256, &[1]).unwrap().tokens().len();
    assert!(processor.prepare(prompt, cap).is_ok());
    assert!(processor.prepare_images(prompt, cap, &[1]).is_ok());
    assert_eq!(
        processor.prepare_images(prompt, 256, &[2]).unwrap().tokens().len(),
        cap + 1
    );
    let mut limited = edit_configuration();
    limited["max_tokens"] = cap.into();
    let (code, result) = server.request("POST", "/api/images/configuration", &limited.to_string());
    assert_eq!(code, 200, "{result}");
    reject(prompt, "context limit");

    let mut retry = spec(2);
    retry["prompt"] = "Blue.".into();
    assert!(processor.prepare_images("Blue.", cap, &[2]).is_ok());
    let (code, result) = receive(send(
        &server,
        "/v1/images/edits",
        &multipart(&retry, &[("image[]", &png)], &[]),
    ));
    assert_eq!(code, 200, "{result}");
    let status = image_status(&server, false);
    assert_eq!(status["accepted_requests"], 0);
    assert_eq!(status["scheduler"]["active"], false);
    assert_eq!(status["scheduler"]["waiting"], 0);
    assert_eq!(status["image_generation"]["job"]["state"], "succeeded");
}
