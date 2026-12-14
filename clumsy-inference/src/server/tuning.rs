//! Service-owned traffic geometry across numerical worker replacement. Only
//! explicit initial preparation measures; serving and temporary reloads reuse
//! selections. Persistence runs at quiescent lifecycle boundaries.
use super::profiles;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_tensor::{
    TuningLevel,
    tuning::{
        ModelProfile,
        do_tuning,
        without_tuning,
    },
};
use clumsy_transformer::{
    AutoTransformerModel,
    U24,
    decoder::workload::{
        PreparationBudget,
        WorkloadConfig,
        WorkloadIdentity,
        WorkloadObserver,
    },
};
use serde::Serialize;
use serde_json::{
    Value,
    json,
};
use sha2::{
    Digest,
    Sha256,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    fmt::Write,
    future::Future,
    io::Read,
    path::{
        Path,
        PathBuf,
    },
    time::Instant,
};

mod options;
pub(super) use options::{
    Mode,
    Options,
};

const SIDECAR: &str = "workload.json";
const MAX_JSON_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, Serialize)]
struct Counts {
    heuristic: u64,
    exact_cache: u64,
    predicted: u64,
    measured: u64,
    unenrolled: u64,
    sparse_unavailable: u64,
}
impl Counts {
    fn read(profile: Option<&ModelProfile>) -> Self {
        let mut total = Self::default();
        if let Some(profile) = profile {
            for group in profile.report().groups {
                for family in group.families {
                    let counts = family.counts;
                    total.heuristic += counts.heuristic;
                    total.exact_cache += counts.exact_cache;
                    total.predicted += counts.predicted;
                    total.measured += counts.measured;
                    total.unenrolled += counts.unenrolled;
                    total.sparse_unavailable += counts.sparse_unavailable;
                }
            }
        }
        total
    }
    fn since(self, earlier: Self) -> Self {
        Self {
            heuristic: self.heuristic.saturating_sub(earlier.heuristic),
            exact_cache: self.exact_cache.saturating_sub(earlier.exact_cache),
            predicted: self.predicted.saturating_sub(earlier.predicted),
            measured: self.measured.saturating_sub(earlier.measured),
            unenrolled: self.unenrolled.saturating_sub(earlier.unenrolled),
            sparse_unavailable: self.sparse_unavailable.saturating_sub(earlier.sparse_unavailable),
        }
    }
}

pub(super) struct State {
    options: Options,
    profile: Option<ModelProfile>,
    source: RefCell<Option<String>>,
    path: RefCell<Option<PathBuf>>,
    observer: RefCell<Option<WorkloadObserver>>,
    history: RefCell<Value>,
    preparation: RefCell<Value>,
    serving_baseline: Cell<Counts>,
    prepared: Cell<bool>,
    saved_steps: Cell<Option<u64>>,
    save_error: RefCell<Option<String>>,
}
impl State {
    pub fn new(options: Options) -> Self {
        Self {
            options,
            profile: options.mode.active().then(ModelProfile::new),
            source: RefCell::new(None),
            path: RefCell::new(None),
            observer: RefCell::new(None),
            history: RefCell::new(json!({"state": if options.mode.active() { "pending" } else { "disabled" }})),
            preparation: RefCell::new(json!({"state": "not_requested"})),
            serving_baseline: Cell::new(Counts::default()),
            prepared: Cell::new(false),
            saved_steps: Cell::new(None),
            save_error: RefCell::new(None),
        }
    }
    pub fn profile(&self) -> Option<ModelProfile> {
        self.profile.clone()
    }
    pub fn active(&self) -> bool {
        self.options.mode.active()
    }
    /// The source key is made once from resolved metadata, not weight bytes.
    /// Preparation settings are excluded so changing effort/budget can reuse
    /// traffic. One bounded sidecar per preferences directory replaces older
    /// incompatible history rather than accumulating unbounded variants.
    pub fn configure(&self, metadata: &Value, directory: Option<&Path>) -> Result<()> {
        if self.active() {
            *self.source.borrow_mut() = Some(identity(metadata)?);
            *self.path.borrow_mut() = directory.map(|path| path.join(SIDECAR));
        }
        Ok(())
    }
    pub async fn serving<F: Future>(&self, future: F) -> F::Output {
        if self.options.mode.bypassed() {
            without_tuning(|| future).await
        } else {
            do_tuning(TuningLevel::Heuristic, || future).await
        }
    }
    /// Called while all lanes are empty, before a suspended context is imported.
    /// Temporary residency reloads attach the existing observer and never run
    /// preparation again while an accepted request is waiting for its model.
    pub async fn attach(
        &self,
        model: &mut AutoTransformerModel,
        chunk: std::num::NonZeroUsize,
        max_batch_tokens: usize,
    ) -> Result<()> {
        if !self.active() {
            return Ok(());
        }
        let decoder = model.lane_config()?;
        let key = identity(&json!({
            "format": "clumsy.inference.workload.v1",
            "source": self.source.borrow().as_ref().context("workload source is unresolved")?,
            "placement": model.placement().report()?,
            "prefill_chunk_size": chunk,
            "max_batch_tokens": max_batch_tokens,
            "max_cache_bytes": decoder.max_cache_bytes,
            "max_host_bytes": decoder.max_host_bytes,
        }))?;
        let expected = WorkloadIdentity::new(key, decoder);
        let observer = self.observer.borrow().clone();
        let observer = if let Some(observer) = observer {
            ensure!(
                observer.snapshot().identity == expected,
                "workload identity changed during worker reload"
            );
            observer
        } else {
            let path = self.path.borrow().clone();
            let config = WorkloadConfig::default();
            let (observer, report) = restore(&expected, config, path).await?;
            *self.history.borrow_mut() = report;
            *self.observer.borrow_mut() = Some(observer.clone());
            observer
        };
        model.set_workload_observer(Some(observer.clone()))?;
        if self.prepared.get() {
            return Ok(());
        }
        if self.options.mode == Mode::Prepare {
            let plan = observer.snapshot().plan(PreparationBudget {
                max_cases: self.options.max_cases,
                max_tokens: self.options.max_tokens,
                max_lanes: self.options.max_lanes.min(decoder.lane_count as usize),
                prefill_chunk_size: chunk,
            })?;
            let mut report = json!({
                "state": if plan.cases.is_empty() { "no_cases" } else { "preparing" },
                "planned_cases": plan.cases.len(), "planned_tokens": plan.tokens,
                "unsupported_entries": plan.unsupported_entries,
                "budget_skipped_entries": plan.budget_skipped_entries,
                "effort": self.options.effort,
            });
            *self.preparation.borrow_mut() = report.clone();
            if !plan.cases.is_empty() {
                let vocab = model.config().vocab_size();
                ensure!(vocab > 0 && vocab <= (1 << 24), "preparation vocabulary is outside U24");
                // Geometry observations contain no token content. Fresh valid
                // IDs exercise the ordinary text route; generated feedback is
                // selected by the model, not fabricated from the sidecar.
                let cases =
                    plan.materialize(|length| Ok((0..length).map(|index| U24::new((index % vocab) as u32)).collect()))?;
                let before = Counts::read(self.profile.as_ref());
                let started = Instant::now();
                let result = do_tuning(self.options.effort.level(), || model.prepare_inference(&cases)).await;
                report["elapsed_ms"] = json!(started.elapsed().as_secs_f64() * 1000.0);
                report["selection"] = json!(Counts::read(self.profile.as_ref()).since(before));
                match result {
                    Ok(execution) => {
                        report["state"] = json!("complete");
                        report["executed_cases"] = json!(execution.cases.len());
                        report["prefill_tokens"] =
                            json!(execution.cases.iter().map(|case| case.prefill_tokens).sum::<usize>());
                        report["generated_steps"] = json!(
                            execution
                                .cases
                                .iter()
                                .map(|case| u64::from(case.generated_steps))
                                .sum::<u64>()
                        );
                        report["batched_feedback_steps"] = json!(
                            execution
                                .cases
                                .iter()
                                .map(|case| u64::from(case.batched_feedback_steps))
                                .sum::<u64>()
                        );
                        report["captures"] = json!(execution.replay.captures);
                        report["replays"] = json!(execution.replay.replays);
                    }
                    Err(error) => {
                        report["state"] = json!("failed");
                        report["error"] = json!(format!("{error:#}"));
                        *self.preparation.borrow_mut() = report;
                        return Err(error).context("prepare serving workloads");
                    }
                }
            }
            *self.preparation.borrow_mut() = report;
        }
        self.serving_baseline.set(Counts::read(self.profile.as_ref()));
        self.prepared.set(true);
        Ok(())
    }
    /// Called after the numerical worker stops. Failure is observable but must
    /// not interrupt model retirement or retain device resources. Unexpected
    /// process death/unwind can lose observations since the last completed save.
    pub async fn save(&self) {
        if self.preparation.borrow()["state"] == "preparing" {
            self.preparation.borrow_mut()["state"] = json!("cancelled");
        }
        let observer = self.observer.borrow().clone();
        let path = self.path.borrow().clone();
        let (Some(observer), Some(path)) = (observer, path) else {
            return;
        };
        let snapshot = observer.snapshot();
        if self.saved_steps.get() == Some(snapshot.totals.steps) {
            return;
        }
        let result = async {
            let json = serde_json::to_string(&snapshot)?;
            ensure!(json.len() as u64 <= MAX_JSON_BYTES, "workload snapshot exceeds 2 MiB");
            clumsy_runtime::run_blocking(move || -> Result<()> {
                std::fs::create_dir_all(path.parent().context("workload path has no parent")?)?;
                profiles::write_atomic(&path, &json)
            })
            .await??;
            Ok::<_, anyhow::Error>(())
        }
        .await;
        match result {
            Ok(()) => {
                self.saved_steps.set(Some(snapshot.totals.steps));
                self.save_error.borrow_mut().take();
            }
            Err(error) => {
                let message = format!("{error:#}");
                log::warn!("workload_history_save_failed error={message}");
                *self.save_error.borrow_mut() = Some(message);
            }
        }
    }
    pub fn status(&self) -> Value {
        let counts = Counts::read(self.profile.as_ref());
        // Before attachment publishes its baseline, all selections belong to
        // loading/preparation, including failed or cancelled admission.
        let serving_counts = if self.prepared.get() {
            counts.since(self.serving_baseline.get())
        } else {
            Counts::default()
        };
        let observations = self.observer.borrow().as_ref().map(|observer| {
            let snapshot = observer.snapshot();
            json!({"identity": snapshot.identity, "config": snapshot.config,
                "entries": snapshot.entries.len(), "totals": snapshot.totals})
        });
        let retention = self.profile.as_ref().map(|profile| {
            let stats = profile.stats();
            json!({"groups": stats.groups, "partitions": stats.partitions, "live_points": stats.live_points,
                "omitted_points": stats.omitted_points, "workload_evictions": stats.workload_evictions,
                "packed_samples": stats.packed_samples, "packed_bindings": stats.packed_bindings,
                "estimated_bytes": stats.estimated_bytes})
        });
        json!({
            "options": self.options, "history": &*self.history.borrow(),
            "path": &*self.path.borrow(), "saved_steps": self.saved_steps.get(),
            "save_error": &*self.save_error.borrow(), "observations": observations,
            "preparation": &*self.preparation.borrow(), "selection": counts,
            "serving_selection": serving_counts, "retention": retention,
        })
    }
}

fn identity(metadata: &Value) -> Result<String> {
    let mut key = String::with_capacity(64);
    for byte in Sha256::digest(serde_json::to_vec(metadata)?) {
        write!(key, "{byte:02x}")?;
    }
    Ok(key)
}

async fn restore(
    expected: &WorkloadIdentity,
    config: WorkloadConfig,
    path: Option<PathBuf>,
) -> Result<(WorkloadObserver, Value)> {
    let Some(path) = path else {
        return Ok((
            WorkloadObserver::new(expected.clone(), config)?,
            json!({"state": "memory_only"}),
        ));
    };
    let result = clumsy_runtime::run_blocking(move || -> Result<Option<String>> {
        let file = match std::fs::File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let mut json = String::new();
        file.take(MAX_JSON_BYTES + 1).read_to_string(&mut json)?;
        ensure!(json.len() as u64 <= MAX_JSON_BYTES, "workload snapshot exceeds 2 MiB");
        Ok(Some(json))
    })
    .await;
    let report = match result {
        Ok(Ok(Some(json))) => match WorkloadObserver::from_json(expected, config, &json) {
            Ok(observer) => {
                let snapshot = observer.snapshot();
                return Ok((
                    observer,
                    json!({"state":"restored", "steps": snapshot.totals.steps,
                    "entries": snapshot.entries.len()}),
                ));
            }
            Err(error) => json!({"state": "ignored", "error": format!("{error:#}")}),
        },
        Ok(Ok(None)) => json!({"state": "missing"}),
        Ok(Err(error)) => json!({"state": "ignored", "error": format!("{error:#}")}),
        Err(error) => json!({"state": "ignored", "error": format!("{error:#}")}),
    };
    if let Some(error) = report["error"].as_str() {
        log::warn!("workload_history_ignored error={error}");
    }
    Ok((WorkloadObserver::new(expected.clone(), config)?, report))
}

#[cfg(test)]
mod tests;
