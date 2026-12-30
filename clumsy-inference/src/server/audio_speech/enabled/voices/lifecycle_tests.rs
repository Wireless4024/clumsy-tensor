//! Save admission denial keeps the actual preview and permits an identical retry.
use super::*;
#[path = "../../../../../tests/fixtures/speech_voices.rs"]
mod voice_fixture;
use voice_fixture::{
    Fixture,
    design_request,
    save_request,
};

async fn exchange(
    controller: &Rc<Controller>,
    method: &str,
    path: &str,
    body: Value,
) -> Result<(u16, String, Vec<u8>)> {
    let listener = clumsy_runtime::net::TcpListener::bind("127.0.0.1:0").await?;
    let client = clumsy_runtime::net::TcpStream::connect(listener.local_addr()?).await?;
    let (stream, _) = listener.accept().await?;
    let controller = controller.clone();
    let connection = clumsy_runtime::spawn(async move {
        let peer = LocalSocket::new(stream.clone());
        http1::Builder::new()
            .half_close(true)
            .serve_connection(
                HyperStream::new(stream),
                service_fn(move |request| {
                    let controller = controller.clone();
                    let peer = peer.clone();
                    async move {
                        Ok::<_, Infallible>(
                            routes::handle(request, controller, peer, None)
                                .await
                                .unwrap_or_else(ApiError::response),
                        )
                    }
                }),
            )
            .await
    });
    let body = body.to_string();
    let wire = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    client.write_all(wire.into_bytes()).await.0?;
    let bytes = clumsy_runtime::time::timeout(Duration::from_secs(300), async {
        let mut received = Vec::new();
        loop {
            let (count, chunk) = client.read(Vec::with_capacity(4096)).await;
            if count? == 0 {
                return Ok::<_, std::io::Error>(received);
            }
            received.extend_from_slice(&chunk);
        }
    })
    .await??;
    drop(client);
    clumsy_runtime::time::timeout(Duration::from_secs(3), connection)
        .await?
        .expect("HTTP connection task panicked")?;
    let split = bytes
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .context("HTTP response headers")?;
    let headers = String::from_utf8(bytes[..split].to_vec())?;
    ensure!(
        !headers.to_ascii_lowercase().contains("transfer-encoding: chunked"),
        "expected a complete buffered body"
    );
    let code = headers.split_whitespace().nth(1).context("HTTP status")?.parse()?;
    Ok((code, headers, bytes[split + 4..].to_vec()))
}

async fn settled(controller: &Controller, output_bytes: u64) -> Value {
    // Response publication follows permit release; join the actual worker as
    // well so no captured configuration/preview owner can survive this boundary.
    let worker = controller.speech.worker.borrow_mut().take();
    if let Some(worker) = worker {
        clumsy_runtime::time::timeout(Duration::from_secs(30), worker)
            .await
            .expect("speech worker cleanup timed out")
            .expect("speech worker panicked");
    }
    let status = controller.status();
    assert_eq!(status["audio_speech"]["busy"], false);
    assert_eq!(status["accepted_requests"], 0);
    assert_eq!(status["scheduler"]["active"], false);
    assert_eq!(status["scheduler"]["waiting"], 0);
    assert_eq!(status["speech_output"]["managed_bytes"], output_bytes);
    status
}

fn host_limit(controller: &Controller, bytes: Option<u64>) {
    assert!(!controller.speech.busy());
    assert!(controller.fifo.is_idle());
    let mut configured = controller.speech.configured.borrow_mut();
    let configured = Rc::get_mut(configured.as_mut().expect("configured speech"))
        .expect("completed worker must release its captured configuration");
    // Owner-local setup, following the existing residency admission tests.
    // The public configuration API intentionally expires previews and therefore
    // cannot isolate a failed Save's retention/retry contract.
    configured.settings.phase_memory.host_bytes = bytes;
}

#[clumsy_compute_macros::test]
#[ignore = "prepared VoiceDesign/Base and synthesis codec fixtures: see MANUAL_TESTS.md"]
async fn save_memory_denial_retains_preview_and_retries_same_id() -> Result<()> {
    const FRAMES: usize = 3;
    const RESERVED: u64 = 56 + FRAMES as u64 * 1920 * 4;
    const VOICE: &str = "admission-retry";
    let fixture = Fixture::new()?;
    let shared = Shared::new(Some(fixture.profiles()), 4, None, oneshot::channel().0);
    let (controller, _changes) = Controller::new(shared)?;
    let (code, _, raw) = exchange(
        &controller,
        "POST",
        "/api/speech/configuration",
        fixture.configuration(FRAMES),
    )
    .await?;
    assert_eq!(code, 200, "{}", String::from_utf8_lossy(&raw));
    let configured: Value = serde_json::from_slice(&raw)?;
    let (code, headers, wav) = exchange(&controller, "POST", "/api/speech/design", design_request()).await?;
    assert_eq!(code, 200, "{}", String::from_utf8_lossy(&wav));
    assert_eq!(wav.len() as u64, RESERVED);
    let preview_id = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("x-clumsy-preview-id")
                .then(|| value.trim().to_owned())
        })
        .context("retained preview ID")?;
    let status = settled(&controller, RESERVED).await;
    assert_eq!(status["audio_speech"]["job"]["state"], "succeeded");
    let retained = {
        let preview = controller.speech.extra.preview.borrow();
        let preview = preview.as_ref().expect("successful Design retains its preview");
        assert_eq!(preview.id, preview_id);
        Rc::downgrade(preview)
    };
    fixture.assert_unpublished(VOICE);

    host_limit(&controller, Some(1));
    let body = save_request(&preview_id, VOICE);
    let (code, _, raw) = exchange(&controller, "POST", "/api/speech/voices", body.clone()).await?;
    assert_eq!(code, 503, "{}", String::from_utf8_lossy(&raw));
    let error: Value = serde_json::from_slice(&raw)?;
    assert_eq!(error["error"]["code"], "memory_admission_failed");
    let failed = settled(&controller, RESERVED).await;
    let job = &failed["audio_speech"]["job"];
    assert_eq!(job["kind"], "save_voice");
    assert_eq!(job["voice"], VOICE);
    assert_eq!(job["preview_id"], preview_id);
    assert_eq!(job["state"], "failed");
    assert_eq!(job["phase"], "finished");
    assert_eq!(job["memory_admission"]["accepted"], false);
    assert_eq!(job["memory_admission"]["policy"]["host_bytes"], 1);
    assert!(
        job["memory_admission"]["phases"]
            .as_array()
            .unwrap()
            .iter()
            .any(|phase| phase["host_shortfall_bytes"].as_u64().is_some_and(|bytes| bytes > 0))
    );
    assert_eq!(failed["audio_speech"]["load"]["completed_groups"], 0);
    assert!(
        retained.upgrade().is_some(),
        "failed Save released the retained preview"
    );
    assert_eq!(
        controller.speech.extra.preview.borrow().as_ref().unwrap().id,
        preview_id
    );
    fixture.assert_unpublished(VOICE);

    host_limit(&controller, None);
    let (code, _, raw) = exchange(&controller, "POST", "/api/speech/voices", body).await?;
    assert_eq!(code, 201, "{}", String::from_utf8_lossy(&raw));
    let manifest: speech_profiles::VoiceMetadata = serde_json::from_slice(&raw)?;
    let succeeded = settled(&controller, 0).await;
    assert_ne!(succeeded["audio_speech"]["job"]["id"], job["id"]);
    assert_eq!(succeeded["audio_speech"]["job"]["kind"], "save_voice");
    assert_eq!(succeeded["audio_speech"]["job"]["state"], "succeeded");
    assert_eq!(succeeded["audio_speech"]["job"]["voice"], VOICE);
    assert_eq!(succeeded["audio_speech"]["job"]["preview_id"], preview_id);
    assert!(controller.speech.extra.preview.borrow().is_none());
    assert!(retained.upgrade().is_none(), "successful Save retained a preview owner");
    let directory = fixture.voice_directory(VOICE);
    let mut files = std::fs::read_dir(&directory)?
        .map(|entry| entry.map(|entry| entry.file_name()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.sort();
    assert_eq!(files, ["prompt.safetensors", "reference.wav", "voice.json"]);
    assert!(!directory.parent().unwrap().join(format!(".{VOICE}.pending")).exists());
    assert_eq!(std::fs::read(directory.join("reference.wav"))?, wav);
    let persisted: Value = serde_json::from_slice(&std::fs::read(directory.join("voice.json"))?)?;
    assert_eq!(persisted, serde_json::from_slice::<Value>(&raw)?);
    assert_eq!(persisted["base"], configured["capabilities"]["identity"]);
    assert_eq!(persisted["designer"], configured["capabilities"]["designer_identity"]);
    let prepared = PreparedSpeaker::from_safetensors(
        &std::fs::read(directory.join("prompt.safetensors"))?,
        manifest.base.clone(),
        manifest.embedding_size,
    )?;
    prepared.model().check_base(&manifest.base)?;
    prepared.validate_width(manifest.embedding_size)?;
    controller.speech.shutdown().await;
    assert_eq!(controller.output_budget.managed_bytes(), 0);
    Ok(())
}
