//! Prepare actual prefill and greedy feedback before ordinary generated replay.
use clumsy_nn::tuning::ModelProfile;
use clumsy_nn::{
    Device,
    Result,
};
use clumsy_tensor::{
    TuningLevel,
    tuning::do_tuning,
};
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::{
    U24,
    decoder::{
        PreparationCase,
        ReplayStats,
    },
};
use std::num::NonZeroUsize;
#[path = "support/tiny_preparation_model.rs"]
mod tiny;

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let profile = ModelProfile::new();
    let mut model = tiny::model(device, 1, Some(profile.clone())).await?;
    let cases = [PreparationCase {
        prompts: vec![vec![U24::new(1), U24::new(3)]],
        prefill_chunk_size: NonZeroUsize::new(2).unwrap(),
        decode_steps: 2,
    }];
    let prepared = do_tuning(TuningLevel::Parameters, || model.prepare_inference(&cases)).await?;
    println!("Preparation routes: {prepared:?}");
    println!("Actual family coverage: {:?}", profile.report());
    if prepared.replay == ReplayStats::default() {
        println!("This device/model used eager execution; no native replay was recorded.");
    }
    let mut generator = model.into_generator(NonZeroUsize::new(2).unwrap())?;
    let request = generator.submit(Submission::new(vec![U24::new(1), U24::new(3)], 3))?;
    // Fixed output tokens keep this synthetic, untrained fixture off EOS while
    // exercising the normal emitted-token feedback route and request cleanup.
    generator.force_tokens(request, &[U24::new(4), U24::new(5), U24::new(6)])?;
    while !generator.is_idle() {
        let step = generator.step().await?;
        anyhow::ensure!(step.failed.is_empty(), "generation failed: {:?}", step.failed);
    }
    println!("After ordinary generation: {:?}", generator.replay_stats());
    Ok(())
}
