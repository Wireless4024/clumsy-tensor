//! Observe actual joint shapes, restore a sidecar, then explicitly prepare them.
use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    Device,
    U24,
    tuning::ModelProfile,
};
use clumsy_tensor::{
    TuningLevel,
    do_tuning,
    without_tuning,
};
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::decoder::workload::{
    PreparationBudget,
    SeedReservation,
    WorkloadConfig,
    WorkloadIdentity,
    WorkloadLane,
    WorkloadObserver,
    WorkloadRoute,
    WorkloadShape,
};
use std::num::NonZeroUsize;

#[path = "support/tiny_preparation_model.rs"]
mod tiny;

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let mut model = without_tuning(|| tiny::model(device.clone(), 2, None)).await?;
    // Applications supply a durable identity for their resolved model and runtime
    // preferences, and change it when those inputs change.
    let identity = WorkloadIdentity::new("tiny-smol/bf16/lanes2/chunk8", model.lane_config()?);
    let config = WorkloadConfig::default();
    let observer = WorkloadObserver::new(identity.clone(), config)?;
    model.set_workload_observer(Some(observer.clone()))?;
    let mut generator = model.into_generator(NonZeroUsize::new(8).unwrap())?;
    for length in [3, 7] {
        let request = generator.submit(Submission::new(vec![U24::new(1); length], 3))?;
        generator.force_tokens(request, &[U24::new(4), U24::new(5), U24::new(6)])?;
    }
    do_tuning(TuningLevel::Heuristic, || async {
        while !generator.is_idle() {
            ensure!(generator.step().await?.failed.is_empty(), "generation failed");
        }
        Ok::<_, anyhow::Error>(())
    })
    .await?;
    drop(generator);

    // Serialize outside serving. Persist this string beside runtime preferences
    // if desired; collection itself has no filesystem dependency.
    let json = observer.snapshot().to_json()?;
    let restored = WorkloadObserver::from_json(&identity, config, &json)?;
    let snapshot = restored.snapshot();
    // A caller-selected coverage experiment, separate from observed frequency.
    let seed = WorkloadShape {
        route: WorkloadRoute::Append,
        all_logits: false,
        conditioned: false,
        lanes: Box::new([WorkloadLane {
            new_tokens: 8,
            ..Default::default()
        }]),
    };
    let plan = snapshot.plan_with_seeds(
        PreparationBudget {
            max_cases: 3,
            max_tokens: 40,
            max_lanes: 2,
            prefill_chunk_size: NonZeroUsize::new(8).unwrap(),
        },
        &[seed],
        Some(SeedReservation {
            max_cases: NonZeroUsize::MIN,
            max_tokens: std::num::NonZeroU64::new(8).unwrap(),
        }),
    )?;
    println!(
        "Observed: {} committed appends, {} input tokens, {} joint buckets",
        snapshot.totals.steps,
        snapshot.totals.appended_tokens,
        snapshot.entries.len()
    );
    println!(
        "Plan: {} cases, {} tokens, {} unsupported, {} over budget",
        plan.cases.len(),
        plan.tokens,
        plan.unsupported_entries,
        plan.budget_skipped_entries
    );
    println!("Seed coverage: {:?}", plan.seeds);
    for case in &plan.cases {
        println!(
            "origin={:?} observed={:?} shape={:?}",
            case.origin, case.counts, case.shape
        );
    }
    let cases = plan.materialize(|length| Ok(vec![U24::new(1); length]))?;
    ensure!(!cases.is_empty(), "no representable workload within budget");
    let profile = ModelProfile::new();
    let mut next = without_tuning(|| tiny::model(device, 2, Some(profile.clone()))).await?;
    next.set_workload_observer(Some(restored.clone()))?;
    let report = do_tuning(TuningLevel::Plans, || next.prepare_inference(&cases)).await?;
    ensure!(restored.snapshot() == snapshot, "preparation contaminated traffic");
    println!("Actual preparation: {report:?}");
    println!("Operation selections: {:?}", profile.report());
    println!("WORKLOAD_OBSERVATIONS_PASS");
    Ok(())
}
