//! Compare eager and native B=1 generated decode across KV page boundaries.
//! The initialized Q8_0 model exercises execution, not trained-model quality.
use anyhow::{
    Result,
    ensure,
};
use clap::Parser;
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
use clumsy_transformer::{
    AutoGenerator,
    decoder::{
        GenerationLimits,
        PreparationCase,
        ReplayStats,
    },
};
use serde::Serialize;
use std::time::Instant;

#[path = "support/sparse_prefill_model.rs"]
#[allow(dead_code)]
mod fixture;

#[derive(Parser)]
#[command(about = "Measure an initialized Q8_0 SmolLM3 through the ordinary B=1 generator")]
struct Args {
    /// Supplied in one chunk, so no one-token prompt tail enters replay.
    #[arg(long, default_value = "14")]
    prompt_tokens: std::num::NonZeroUsize,
    /// Emissions include the prefill result; feedback appends are one fewer.
    #[arg(long, default_value_t = 66)]
    new_tokens: u32,
    #[arg(long, default_value_t = 8)]
    repetitions: usize,
    /// Resolve recipes and retain the last preparation graph before serving.
    #[arg(long)]
    prepare: bool,
}

#[derive(Serialize)]
struct Sample {
    mode: &'static str,
    round: usize,
    step: usize,
    context: usize,
    microseconds: f64,
    captures: u64,
    replays: u64,
    token: u32,
}

fn tuning_counts() -> (u64, u64) {
    let counts = clumsy_tensor::profiling::discovery_counters();
    (counts.tuning_timers, counts.tuning_measurements)
}

fn pool_used_bytes(device: &Device) -> Result<Option<u64>> {
    match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(owner) => Ok(owner
            .context()
            .allocation_pool_memory()?
            .map(|memory| memory.used_bytes)),
        #[cfg(feature = "hip")]
        Device::Hip(owner) => Ok(owner
            .context()
            .allocation_pool_memory()?
            .map(|memory| memory.used_bytes)),
        _ => Ok(None),
    }
}

async fn generator(device: &Device, graph: bool, args: &Args) -> Result<AutoGenerator> {
    let profile = ModelProfile::new();
    let mut model = without_tuning(|| fixture::model(device.clone(), Some(profile.clone()))).await?;
    if graph {
        model = model.with_native_replay().await?;
    }
    if args.prepare {
        let cases = [PreparationCase {
            prompts: vec![fixture::prompt(args.prompt_tokens.get(), 0)],
            prefill_chunk_size: args.prompt_tokens,
            decode_steps: 2,
        }];
        for pass in 0..2 {
            let before = tuning_counts();
            device.synchronize().await?;
            let start = Instant::now();
            let report = do_tuning(TuningLevel::Plans, || model.prepare_inference(&cases)).await?;
            device.synchronize().await?;
            println!(
                "DECODE_PREPARATION graph={graph} pass={pass} milliseconds={:.3} timers={} measurements={} captures={} replays={}",
                start.elapsed().as_secs_f64() * 1000.,
                tuning_counts().0 - before.0,
                tuning_counts().1 - before.1,
                report.replay.captures,
                report.replay.replays
            );
        }
    }
    let mut generator = model.without_eos_stops().into_generator(args.prompt_tokens)?;
    generator.set_limits(GenerationLimits {
        max_batch_tokens: args.prompt_tokens.get(),
        ..Default::default()
    })?;
    Ok(generator)
}

async fn run(
    generator: &mut AutoGenerator,
    device: &Device,
    mode: &'static str,
    round: usize,
    args: &Args,
) -> Result<Vec<Sample>> {
    let prompt = fixture::prompt(args.prompt_tokens.get(), 11);
    generator.submit(Submission::new(prompt.clone(), args.new_tokens))?;
    device.synchronize().await?;
    let before = tuning_counts();
    let mut samples = Vec::new();
    while !generator.is_idle() {
        let old = generator.replay_stats();
        let start = Instant::now();
        let step = generator.step().await?;
        let microseconds = start.elapsed().as_secs_f64() * 1e6;
        let new = generator.replay_stats();
        ensure!(step.failed.is_empty(), "generation failed: {:?}", step.failed);
        ensure!(step.tokens.len() == 1, "expected one emission per step");
        ensure!(
            step.admitted.iter().all(|event| event.cached_tokens == 0),
            "unexpected prefix hit"
        );
        samples.push(Sample {
            mode,
            round,
            step: samples.len(),
            context: if samples.is_empty() {
                0
            } else {
                args.prompt_tokens.get() + samples.len() - 1
            },
            microseconds,
            captures: new.captures - old.captures,
            replays: new.replays - old.replays,
            token: step.tokens[0].token.get(),
        });
    }
    ensure!(samples.len() == args.new_tokens as usize, "generation ended early");
    ensure!(tuning_counts() == before, "serving measured tuning candidates");
    // Eviction walks unused leaves, so supply the whole committed history,
    // including feedback but excluding the final uncommitted output token.
    // Evicting only the prompt would leave its generated descendants cached.
    let mut history = prompt;
    history.extend(
        samples
            .iter()
            .take(samples.len() - 1)
            .map(|sample| U24::new(sample.token)),
    );
    generator.evict_prefix(&history, 0);
    ensure!(
        generator.cache_usage().cached_blocks == 0,
        "benchmark left reusable prefixes"
    );
    // Drain outstanding frees before sampling the native allocator. This is
    // outside per-token timings and covers both resident models, not graph bytes
    // alone. KV storage accounting remains a separate decoder-owned value.
    device.synchronize().await?;
    println!(
        "DECODE_RESOURCES {}",
        serde_json::json!({
            "mode": mode, "round": round, "pool_used_bytes": pool_used_bytes(device)?,
            "kv_allocated_bytes": generator.cache_usage().allocated_bytes,
        })
    );
    if mode == "eager" {
        ensure!(
            generator.replay_stats() == ReplayStats::default(),
            "unexpected graph activity"
        );
    } else {
        ensure!(
            samples.iter().any(|s| s.replays > 0),
            "no native replay in this request; use more output tokens or enable supported native capture"
        );
    }
    Ok(samples)
}

fn summarize(samples: &[Sample]) {
    for mode in ["eager", "graph"] {
        for category in ["prefill", "first_decode", "warm_decode", "recapture", "all_decode"] {
            let selected = samples
                .iter()
                .filter(|sample| sample.mode == mode)
                .filter(|sample| match category {
                    "prefill" => sample.step == 0,
                    "first_decode" => sample.step == 1,
                    "warm_decode" => sample.step > 1 && sample.captures == 0,
                    "recapture" => sample.step > 1 && sample.captures != 0,
                    _ => sample.step > 0,
                })
                .collect::<Vec<_>>();
            if selected.is_empty() {
                continue;
            }
            let mut times = selected.iter().map(|sample| sample.microseconds).collect::<Vec<_>>();
            times.sort_by(f64::total_cmp);
            let percentile = |p: usize| times[(p * times.len()).div_ceil(100) - 1];
            println!(
                "DECODE_SUMMARY {}",
                serde_json::json!({
                    "mode": mode, "category": category, "samples": times.len(),
                    "median_us": (times[(times.len() - 1) / 2] + times[times.len() / 2]) * 0.5,
                    "mean_us": times.iter().sum::<f64>() / times.len() as f64,
                    "p95_us": percentile(95), "p99_us": percentile(99), "max_us": times.last(),
                    "captures": selected.iter().map(|sample| sample.captures).sum::<u64>(),
                    "replays": selected.iter().map(|sample| sample.replays).sum::<u64>(),
                })
            );
        }
    }
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.prompt_tokens.get() > 1 && args.new_tokens > 2 && args.repetitions > 0,
        "need a multi-token prompt, at least three emissions and one repetition"
    );
    ensure!(
        args.prompt_tokens
            .get()
            .checked_add(args.new_tokens as usize)
            .is_some_and(|end| end <= fixture::LIMIT),
        "request exceeds fixture context"
    );
    let device = Device::from_env()?;
    println!(
        "DECODE_DEVICE {device:?} block_size=16 prompt_tokens={} new_tokens={} repetitions={} prepared={}",
        args.prompt_tokens, args.new_tokens, args.repetitions, args.prepare
    );
    do_tuning(TuningLevel::Heuristic, || async {
        let mut graph = generator(&device, true, &args).await?;
        let mut eager = generator(&device, false, &args).await?;
        let mut samples = Vec::new();
        for round in 0..args.repetitions {
            let (eager_samples, graph_samples) = if round % 2 == 0 {
                let eager_samples = run(&mut eager, &device, "eager", round, &args).await?;
                let graph_samples = run(&mut graph, &device, "graph", round, &args).await?;
                (eager_samples, graph_samples)
            } else {
                let graph_samples = run(&mut graph, &device, "graph", round, &args).await?;
                let eager_samples = run(&mut eager, &device, "eager", round, &args).await?;
                (eager_samples, graph_samples)
            };
            ensure!(
                eager_samples
                    .iter()
                    .map(|s| s.token)
                    .eq(graph_samples.iter().map(|s| s.token)),
                "eager and graph token trajectories differ"
            );
            samples.extend(eager_samples);
            samples.extend(graph_samples);
        }
        summarize(&samples);
        for sample in samples {
            println!("DECODE_SAMPLE {}", serde_json::to_string(&sample)?);
        }
        println!("DECODE_REPLAY_PASS serving_measurements=0 same_ids=true");
        Ok(())
    })
    .await
}
