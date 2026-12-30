//! Prepare two real-model prompt lengths and serve an unseen eager prefill.
use clumsy_nn::{
    Device,
    Result,
    tuning::ModelProfile,
};
use clumsy_tensor::{
    TuningLevel,
    do_tuning,
};
use clumsy_transformer::decoder::PreparationCase;
use clumsy_transformer::decoder::Submission;
use std::num::NonZeroUsize;

#[path = "support/sparse_prefill_model.rs"]
mod fixture;

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let profile = ModelProfile::new();
    let mut model = fixture::model(device, Some(profile.clone())).await?;
    let cases = fixture::ANCHORS.map(|tokens| PreparationCase {
        prompts: vec![fixture::prompt(tokens, 0)],
        prefill_chunk_size: NonZeroUsize::new(512).unwrap(),
        decode_steps: 0,
    });
    do_tuning(TuningLevel::Plans, || model.prepare_inference(&cases)).await?;
    let mut generator = model.into_generator(NonZeroUsize::new(512).unwrap())?;
    generator.submit(Submission::new(fixture::prompt(100, 11), 1))?;
    let (mut processed, mut emitted) = (0, 0);
    while !generator.is_idle() {
        let step = do_tuning(TuningLevel::Heuristic, || generator.step()).await?;
        anyhow::ensure!(step.failed.is_empty(), "generation failed: {:?}", step.failed);
        processed += step.processed_tokens;
        emitted += step.tokens.len();
    }
    anyhow::ensure!((processed, emitted) == (100, 1), "incomplete held-out prefill");
    let report = profile.report();
    println!(
        "Prepared tokens={:?}; served tokens={processed}; emitted={emitted}",
        fixture::ANCHORS
    );
    println!(
        "Native packed profiles={}, measured observations={}",
        report.packed_profiles, report.packed_observations
    );
    #[cfg(any(feature = "cuda", feature = "hip"))]
    for workload in report.workloads {
        for packed in workload.packed {
            println!("N={} K={} last={:?}", packed.fixed.n, packed.fixed.k, packed.last);
        }
    }
    println!("SPARSE_PREFILL_EXAMPLE_PASS");
    Ok(())
}
