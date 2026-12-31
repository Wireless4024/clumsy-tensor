use super::super::profiles::models::AcquisitionPhase;
use super::*;
use clumsy_nn::{
    ExportPlan,
    ExportTensorPlan,
};
use std::sync::Arc;

#[test]
fn status_poll_summarizes_plan_and_detail_keeps_tensor_decisions() {
    let plan = Arc::new(ExportPlan {
        tensors: vec![ExportTensorPlan {
            name: "layers.27.attn.v_proj.weight".into(),
            aliases: Box::default(),
            shape: vec![256, 256].into_boxed_slice(),
            dtype: "BF16".into(),
            source_encoding: None,
            target_encoding: Some(clumsy_nn::QuantizedFormat::Q6_K),
            newly_quantized: true,
            role: Some("attention_value".into()),
            layer: Some(27),
            reason: "late layer tier".into(),
            source_bytes: 131072,
            output_bytes: 53760,
        }]
        .into_boxed_slice(),
        quantized_tensors: 1,
        payload_bytes: 53760,
    });
    let status = ExportStatus {
        stage: ExportStage::Writing,
        plan: Some(plan),
        current_tensor: Some("layers.27.attn.v_proj.weight".into()),
        completed_tensors: 0,
        completed_bytes: 0,
    };
    let summary = progress_value(status.clone(), false);
    assert!(summary.get("plan").is_none());
    assert_eq!(summary["total_tensors"], 1);
    assert_eq!(summary["payload_bytes"], 53760);
    let detail = progress_value(status, true);
    assert_eq!(detail["plan"]["tensors"][0]["layer"], 27);
    assert_eq!(detail["plan"]["tensors"][0]["role"], "attention_value");
}

#[test]
fn publication_wins_cancellation_but_other_failures_keep_their_identity() {
    let output = Path::new("output.safetensors");
    let cancelled = || Err(Failure::from_error(ExportCancelled.into()));
    let (phase, result, error) = terminal_outcome(cancelled(), ExportStage::Writing, output);
    assert_eq!(phase, Phase::Cancelled);
    assert!(result.is_none() && error.is_none());
    let (phase, result, error) = terminal_outcome(cancelled(), ExportStage::Published, output);
    assert_eq!(phase, Phase::Succeeded);
    assert_eq!(result.unwrap()["published"], true);
    assert!(error.is_none());
    let (phase, _, error) = terminal_outcome(Err(Failure::message("source malformed")), ExportStage::Loading, output);
    assert_eq!(phase, Phase::Failed);
    assert_eq!(error.as_deref(), Some("source malformed"));
}

#[cfg(feature = "ggml")]
struct Directory(PathBuf);
#[cfg(feature = "ggml")]
impl Directory {
    fn new() -> Result<Self> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../target")
            .join(format!(
                "library-export-jobs-{}-{}",
                std::process::id(),
                time::OffsetDateTime::now_utc().unix_timestamp_nanos()
            ));
        std::fs::create_dir_all(&root)?;
        Ok(Self(root.canonicalize()?))
    }
    fn controller(&self) -> Result<Rc<Controller>> {
        let shared = Shared::new(Some(self.0.join("profiles")), 2, None, oneshot::channel().0);
        Ok(Controller::new(shared)?.0)
    }
}
#[cfg(feature = "ggml")]
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
#[cfg(feature = "ggml")]
fn request(alias: &str) -> Start {
    Start {
        source: "@dense".into(),
        alias: alias.into(),
        encoding: Some(EncodingOptions::default()),
    }
}
#[cfg(feature = "ggml")]
async fn terminal(exports: &Exports, id: &str) -> Value {
    clumsy_runtime::time::timeout(Duration::from_secs(3), async {
        loop {
            let value = exports.get(id).unwrap();
            if !matches!(value["state"].as_str(), Some("running" | "cancelling")) {
                return value;
            }
            clumsy_runtime::yield_now().await;
        }
    })
    .await
    .unwrap()
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn worker_cancellation_does_not_block_server_and_keeps_reservation_until_join() -> Result<()> {
    let directory = Directory::new()?;
    let controller = directory.controller()?;
    let exports = &controller.exports;
    controller.removing.set(true);
    assert_eq!(exports.admit().unwrap_err().code, "export_busy");
    assert_eq!(controller.downloads.admit().unwrap_err().code, "model_removal_busy");
    controller.removing.set(false);
    let (started, ready) = oneshot::channel();
    let (release, wait) = std::sync::mpsc::channel();
    exports.start_with(
        "first-job".into(),
        request("encoded"),
        "/fixture/dense".into(),
        move |_request, control| {
            control.stage(ExportStage::Writing);
            let _ = started.send(());
            wait.recv_timeout(Duration::from_secs(2))
                .context("test worker was not released")?;
            control.check_cancelled()?;
            Ok(json!({}))
        },
    )?;
    ready.await?;
    // A held conversion and a local download own independent slots. Both
    // exclude removal until their worker has actually retired.
    let selection = profiles::catalog::Selection::resolve(
        controller.profiles_root.as_deref(),
        &serde_json::from_value(json!({"model":"test/model","offline":true}))?,
    )?;
    controller
        .downloads
        .start("download".into(), downloads::Target::text(None, selection))?;
    assert!(exports.active().is_some() && controller.downloads.active().is_some());
    controller.downloads.shutdown().await;
    assert!(controller.acquiring());
    assert_eq!(exports.cancel("first-job")?["state"], "cancelling");
    assert!(
        exports
            .start_with(
                "second-job".into(),
                request("another"),
                "/fixture/dense".into(),
                |_, _| Ok(json!({}))
            )
            .is_err()
    );
    // The worker is still held at its synchronous boundary. A server runtime
    // timer remains serviceable and cancellation retains the admission slot.
    clumsy_runtime::time::sleep(Duration::from_millis(1)).await;
    assert!(controller.acquiring());
    release.send(())?;
    let finished = terminal(exports, "first-job").await;
    assert_eq!(finished["state"], "cancelled");
    assert!(!controller.acquiring());
    let models = exports.models.borrow();
    let record = models.get("encoded").unwrap();
    assert_eq!(record.acquisition.as_ref().unwrap().phase, AcquisitionPhase::Cancelled);
    assert!(!Path::new(&record.source.model).exists());
    assert!(models.get("another").is_none());
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn published_output_is_persisted_and_new_alias_survives_restart() -> Result<()> {
    let directory = Directory::new()?;
    let controller = directory.controller()?;
    let exports = &controller.exports;
    let input = directory.0.join("input.safetensors");
    std::fs::write(&input, b"source is unchanged")?;
    exports.start_with(
        "published-job".into(),
        request("encoded"),
        input.to_string_lossy().into_owned(),
        |request, control| {
            std::fs::write(&request.output, b"published output")?;
            control.stage(ExportStage::Published);
            control.cancel();
            Ok(json!({"index":request.output,"tensors":1,"quantized_tensors":1,"payload_bytes":16}))
        },
    )?;
    let result = terminal(exports, "published-job").await;
    assert_eq!(result["state"], "succeeded");
    assert_eq!(std::fs::read(&input)?, b"source is unchanged");
    let reopened = profiles::models::Registry::open(Some(&directory.0.join("profiles")))?;
    let record = reopened.get("encoded").unwrap();
    assert_eq!(record.acquisition.as_ref().unwrap().phase, AcquisitionPhase::Succeeded);
    assert_eq!(
        record.prepared.as_ref().unwrap().details["report"]["quantized_tensors"],
        1
    );
    assert!(library::complete_path(record).is_some());
    assert!(
        exports
            .start_with(
                "replacement".into(),
                request("encoded"),
                input.to_string_lossy().into_owned(),
                |_, _| Ok(json!({}))
            )
            .is_err()
    );
    exports.shutdown().await;
    assert!(
        exports
            .start_with(
                "closing".into(),
                request("closed"),
                input.to_string_lossy().into_owned(),
                |_, _| Ok(json!({}))
            )
            .is_err()
    );
    Ok(())
}
