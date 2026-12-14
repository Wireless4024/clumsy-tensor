//! Real HTTP Design interruption and admission cleanup.
use super::*;
#[path = "../../../fixtures/speech_voices.rs"]
mod voice_fixture;
use voice_fixture::{
    Fixture,
    design_request,
    save_request,
};

const DESIGN: &str = "/api/speech/design";
const SAVE: &str = "/api/speech/voices";
const CONFIGURE: &str = "/api/speech/configuration";
const SHORT: usize = 3;
const ACTIVE: usize = 64;
fn reservation(frames: usize) -> u64 {
    56 + frames as u64 * 1920 * 4
}
fn configured(server: &Server, fixture: &Fixture, frames: usize) {
    let (code, result) = server.request("POST", CONFIGURE, &fixture.configuration(frames).to_string());
    assert_eq!(code, 200, "{result}");
    assert_eq!(result["capabilities"]["model_type"], "base");
    assert_eq!(result["capabilities"]["voice_design"], true);
}
fn settled(server: &Server, output: u64) -> Value {
    wait(server, "Design worker cleanup", |status| {
        status["audio_speech"]["busy"] == false
            && status["accepted_requests"] == 0
            && status["scheduler"]["active"] == false
            && status["scheduler"]["waiting"] == 0
            && status["speech_output"]["managed_bytes"] == output
    })
}
fn reject_unpublished(server: &Server, fixture: &Fixture, job_id: &str) {
    let (code, error) = server.request("POST", SAVE, &save_request(job_id, "never-published").to_string());
    assert_eq!(code, 400, "{error}");
    assert_eq!(error["error"]["param"], "preview_id");
    assert_eq!(settled(server, 0)["audio_speech"]["job"]["id"], job_id);
    fixture.assert_unpublished("never-published");
}
fn retry_design(server: &Server, fixture: &Fixture) {
    configured(server, fixture, SHORT);
    let (headers, bytes) = wav(server.send("POST", DESIGN, &design_request().to_string()));
    assert!(headers.contains("x-clumsy-preview-id:"));
    assert!(headers.contains("x-clumsy-finish-reason: length"));
    assert_eq!(bytes.len() as u64, reservation(SHORT));
    let status = settled(server, reservation(SHORT));
    assert_eq!(status["audio_speech"]["job"]["kind"], "design");
    assert_eq!(status["audio_speech"]["job"]["state"], "succeeded");
    assert_eq!(status["audio_speech"]["job"]["frames"], SHORT);
    assert_eq!(
        status["audio_speech"]["job"]["preview_id"],
        status["audio_speech"]["job"]["id"]
    );
    assert_eq!(server.request("DELETE", CONFIGURE, "").0, 200);
    settled(server, 0);
}

#[test]
#[ignore = "prepared VoiceDesign/Base and synthesis codec fixtures: see MANUAL_TESTS.md"]
fn design_cancel_and_disconnect_release_worker_and_preview() -> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let profiles = fixture.profiles();
    let server = Server::start_idle(&["--profiles-dir", profiles.to_str().unwrap()], false);
    for disconnect in [false, true] {
        configured(&server, &fixture, ACTIVE);
        let pending = server.send("POST", DESIGN, &design_request().to_string());
        // The private fixture cannot emit EOS. Observe actual generation, not
        // elapsed time, and interrupt immediately; do not first queue more work.
        let active = wait(&server, "active native Design generation", |status| {
            status["audio_speech"]["busy"] == true
                && status["audio_speech"]["job"]["kind"] == "design"
                && status["audio_speech"]["job"]["state"] == "running"
                && status["audio_speech"]["job"]["phase"] == "synthesizing"
                && status["audio_speech"]["load"]["stage"] == "tts_generation"
        });
        let id = active["audio_speech"]["job"]["id"].as_str().unwrap().to_owned();
        if disconnect {
            drop(pending);
        } else {
            let (code, cancelled) = server.request("POST", &format!("/api/speech/{id}/cancel"), "{}");
            assert_eq!(code, 200, "{cancelled}");
            assert_eq!(cancelled["id"], id);
            assert_eq!(cancelled["state"], "cancelling");
            let (code, error) = receive(pending);
            assert_eq!(code, 400, "{error}");
            assert_eq!(error["error"]["code"], "request_cancelled");
        }
        assert_eq!(active["scheduler"]["active"], true);
        assert_eq!(active["scheduler"]["waiting"], 0);
        assert_eq!(active["accepted_requests"], 1);
        assert_eq!(active["speech_output"]["managed_bytes"], reservation(ACTIVE));
        let status = settled(&server, 0);
        let job = &status["audio_speech"]["job"];
        assert_eq!(job["id"], id);
        assert_eq!(job["state"], "cancelled", "disconnect={disconnect}: {status}");
        assert_eq!(job["phase"], "finished");
        assert!(
            job["preview_id"].is_null(),
            "cancelled Design must not publish a preview"
        );
        reject_unpublished(&server, &fixture, &id);
        retry_design(&server, &fixture);
    }
    Ok(())
}

#[test]
#[ignore = "prepared VoiceDesign/Base and synthesis codec fixtures: see MANUAL_TESTS.md"]
fn design_memory_denial_releases_worker_and_retries() -> anyhow::Result<()> {
    let fixture = Fixture::new()?;
    let profiles = fixture.profiles();
    let server = Server::start_idle(&["--profiles-dir", profiles.to_str().unwrap()], false);
    let mut limited = fixture.configuration(SHORT);
    limited["overrides"]["phase_memory"] = json!({"host_bytes":1});
    let (code, configured) = server.request("POST", CONFIGURE, &limited.to_string());
    assert_eq!(code, 200, "{configured}");
    let (code, error) = server.request("POST", DESIGN, &design_request().to_string());
    assert_eq!(code, 503, "{error}");
    assert_eq!(error["error"]["code"], "memory_admission_failed");
    let status = settled(&server, 0);
    let job = &status["audio_speech"]["job"];
    assert_eq!(job["kind"], "design");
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
    assert_eq!(status["audio_speech"]["load"]["completed_groups"], 0);
    reject_unpublished(&server, &fixture, job["id"].as_str().unwrap());
    retry_design(&server, &fixture);
    Ok(())
}
