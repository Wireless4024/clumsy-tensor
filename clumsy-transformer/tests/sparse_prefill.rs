#![cfg(feature = "ggml")]

#[path = "../examples/support/sparse_prefill_model.rs"]
mod fixture;

use clumsy_nn::{
    Device,
    Result,
};
use clumsy_tensor::tuning::{
    ModelProfile,
    ModelProfileReport,
    WorkloadReport,
};
use clumsy_transformer::decoder::PreparationCase;
use clumsy_transformer::decoder::Submission;
use std::num::NonZeroUsize;

fn prefill(report: &ModelProfileReport) -> &WorkloadReport {
    report
        .workloads
        .iter()
        .find(|workload| {
            workload
                .partition
                .context
                .iter()
                .any(|(key, value)| key == "owner" && value == "smollm3.initial_text")
        })
        .expect("real model must retain its proven initial-prefill workload")
}

#[clumsy_compute_macros::test]
async fn ordinary_generator_reuses_preparation_workload() -> Result<()> {
    let profile = ModelProfile::new();
    let mut model = clumsy_tensor::without_tuning(|| fixture::model(Device::Cpu, Some(profile.clone()))).await?;
    let cases = [PreparationCase {
        prompts: vec![fixture::prompt(fixture::ANCHORS[0], 0)],
        prefill_chunk_size: NonZeroUsize::new(512).unwrap(),
        decode_steps: 0,
    }];
    model.prepare_inference(&cases).await?;
    assert!(prefill(&profile.report()).points.iter().any(|point| point.extent == 32));
    let mut generator = model.into_generator(NonZeroUsize::new(512).unwrap())?;
    generator.submit(Submission::new(fixture::prompt(100, 11), 1))?;
    let mut processed = 0;
    let mut emitted = 0;
    while !generator.is_idle() {
        let step = generator.step().await?;
        assert!(step.failed.is_empty(), "generation failed: {:?}", step.failed);
        assert!(step.admitted.iter().all(|event| event.cached_tokens == 0));
        processed += step.processed_tokens;
        emitted += step.tokens.len();
    }
    assert_eq!((processed, emitted), (100, 1));
    let report = profile.report();
    assert_eq!(
        prefill(&report)
            .points
            .iter()
            .map(|point| point.extent)
            .collect::<Vec<_>>(),
        [32, 100]
    );
    assert_eq!(
        report
            .workloads
            .iter()
            .filter(|workload| workload
                .partition
                .context
                .iter()
                .any(|(key, value)| key == "owner" && value == "smollm3.initial_text"))
            .count(),
        1
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn initial_prefill_excludes_context_batch_single_token_and_all_logits() -> Result<()> {
    use clumsy_transformer::{
        Logits,
        decoder::LaneInput,
    };
    let profile = ModelProfile::new();
    let mut model = fixture::model(Device::Cpu, Some(profile.clone())).await?;
    model
        .append(
            &[LaneInput {
                lane: 0,
                tokens: &fixture::prompt(8, 0),
            }],
            Logits::Last,
        )
        .await?;
    let initial = format!("{:?}", prefill(&profile.report()));
    model
        .append(
            &[LaneInput {
                lane: 0,
                tokens: &fixture::prompt(7, 9),
            }],
            Logits::Last,
        )
        .await?;
    model.reset(0)?;
    model
        .append(
            &[
                LaneInput {
                    lane: 0,
                    tokens: &fixture::prompt(5, 20),
                },
                LaneInput {
                    lane: 1,
                    tokens: &fixture::prompt(9, 40),
                },
            ],
            Logits::Last,
        )
        .await?;
    model.reset(0)?;
    model.reset(1)?;
    model
        .append(
            &[LaneInput {
                lane: 0,
                tokens: &fixture::prompt(1, 80),
            }],
            Logits::Last,
        )
        .await?;
    model.reset(0)?;
    model
        .append(
            &[LaneInput {
                lane: 0,
                tokens: &fixture::prompt(13, 100),
            }],
            Logits::All,
        )
        .await?;
    assert_eq!(format!("{:?}", prefill(&profile.report())), initial);
    model.reset(0)?;
    let before = format!("{:?}", profile.report());
    clumsy_tensor::without_tuning(|| async {
        model
            .append(
                &[LaneInput {
                    lane: 0,
                    tokens: &fixture::prompt(12, 4),
                }],
                Logits::Last,
            )
            .await
    })
    .await?;
    assert_eq!(format!("{:?}", profile.report()), before);
    Ok(())
}
