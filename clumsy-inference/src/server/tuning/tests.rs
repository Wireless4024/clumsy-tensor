use super::*;
use clumsy_tensor::{
    TuningPolicy,
    tuning::requested_policy,
};
use clumsy_transformer::decoder::DecoderConfig;
use std::sync::atomic::{
    AtomicU64,
    Ordering,
};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../target")
            .join(format!(
                "workload-history-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        std::fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn expected() -> WorkloadIdentity {
    WorkloadIdentity::new("resolved-source-a", DecoderConfig::default())
}

#[clumsy_compute_macros::test]
async fn pre_admission_counts_never_appear_as_serving() -> Result<()> {
    let state = State::new(Options {
        mode: Mode::Prepare,
        ..Default::default()
    });
    let context = state.profile().unwrap().context();
    let input = clumsy_tensor::Tensor::from_slice(&[1f32, 2.0], &[2])?;
    do_tuning(TuningLevel::Plans, || context.scope(|| input.sqr())).await?;
    let before = state.status()["selection"].clone();
    assert!(before["unenrolled"].as_u64().unwrap() > 0);
    for phase in ["preparing", "failed", "cancelled"] {
        *state.preparation.borrow_mut() = json!({"state": phase});
        let status = state.status();
        assert_eq!(status["selection"], before, "cumulative coverage must remain visible");
        assert_eq!(status["serving_selection"], json!(Counts::default()), "{phase}");
    }

    state.serving_baseline.set(Counts::read(state.profile.as_ref()));
    state.prepared.set(true);
    *state.preparation.borrow_mut() = json!({"state": "complete"});
    assert_eq!(state.status()["serving_selection"], json!(Counts::default()));
    state.serving(context.scope(|| input.sqr())).await?;
    assert!(state.status()["serving_selection"]["unenrolled"].as_u64().unwrap() > 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn history_restore_is_bounded_and_rejects_incompatible_or_corrupt_input() -> Result<()> {
    let directory = Directory::new()?;
    let path = directory.0.join(SIDECAR);
    let config = WorkloadConfig::default();
    let (observer, report) = restore(&expected(), config, Some(path.clone())).await?;
    assert_eq!(report["state"], "missing");
    std::fs::write(&path, serde_json::to_string(&observer.snapshot())?)?;
    let (_, report) = restore(&expected(), config, Some(path.clone())).await?;
    assert_eq!(report["state"], "restored");
    let mut other = expected();
    other.model = "resolved-source-b".into();
    let (fresh, report) = restore(&other, config, Some(path.clone())).await?;
    assert_eq!(report["state"], "ignored");
    assert!(report["error"].as_str().unwrap().contains("identity mismatch"));
    assert_eq!(fresh.snapshot().identity, other);
    assert_eq!(fresh.snapshot().totals.steps, 0);
    for input in ["{truncated".to_owned(), " ".repeat(MAX_JSON_BYTES as usize + 1)] {
        std::fs::write(&path, input)?;
        let (_, report) = restore(&expected(), config, Some(path.clone())).await?;
        assert_eq!(report["state"], "ignored");
        assert!(report["error"].is_string());
    }
    let (_, report) = restore(&expected(), config, None).await?;
    assert_eq!(report["state"], "memory_only");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn history_save_failure_is_reported_and_can_retry_without_losing_the_observer() -> Result<()> {
    let directory = Directory::new()?;
    let blocked = directory.0.join("blocked");
    std::fs::write(&blocked, "not a directory")?;
    let state = State::new(Options {
        mode: Mode::Observe,
        ..Default::default()
    });
    *state.observer.borrow_mut() = Some(WorkloadObserver::new(expected(), WorkloadConfig::default())?);
    *state.path.borrow_mut() = Some(blocked.join(SIDECAR));
    state.save().await;
    assert!(state.status()["save_error"].is_string());
    assert_eq!(state.saved_steps.get(), None);
    assert_eq!(
        state.observer.borrow().as_ref().unwrap().snapshot().identity,
        expected()
    );
    let path = directory.0.join(SIDECAR);
    *state.path.borrow_mut() = Some(path.clone());
    state.save().await;
    assert_eq!(state.saved_steps.get(), Some(0));
    assert!(state.status()["save_error"].is_null());
    assert!(!path.with_extension("json.tmp").exists());
    let (restored, report) = restore(&expected(), WorkloadConfig::default(), Some(path)).await?;
    assert_eq!(report["state"], "restored");
    assert_eq!(
        restored.snapshot(),
        state.observer.borrow().as_ref().unwrap().snapshot()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn serving_scope_preserves_bypass_and_isolates_explicit_preparation() -> Result<()> {
    for mode in [Mode::Off, Mode::Observe, Mode::Prepare, Mode::Bypass] {
        let state = State::new(Options {
            mode,
            ..Default::default()
        });
        let expected = if mode == Mode::Bypass {
            TuningPolicy::Bypass
        } else {
            TuningPolicy::Enabled(TuningLevel::Heuristic)
        };
        do_tuning(TuningLevel::Parameters, || async {
            state
                .serving(async {
                    clumsy_runtime::yield_now().await;
                    assert_eq!(requested_policy(), expected);
                    do_tuning(TuningLevel::Plans, || async {
                        clumsy_runtime::yield_now().await;
                        assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Plans));
                    })
                    .await;
                    assert_eq!(requested_policy(), expected);
                })
                .await;
            assert_eq!(requested_policy(), TuningPolicy::Enabled(TuningLevel::Parameters));
        })
        .await;
    }
    Ok(())
}
