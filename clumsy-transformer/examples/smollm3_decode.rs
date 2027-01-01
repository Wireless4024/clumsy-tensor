//! Paired launch-overhead workload over a local model; no download or tokenization.
//! Auto, eager and replay modes consume identical host-generated token IDs. Timings
//! include metadata updates, logits snapshot, greedy reduction and token readback.
//! CLUMSY_KV_CACHE_TYPE selects the cache; prefill timing excludes allocation.
//! Persistent cache backing excludes weights and temporary execution workspace.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::Device;
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
};
use clumsy_transformer::{
    Logits,
    ModelLoadOptions,
    PretrainedOptions,
    PretrainedSource,
    decoder::{
        DecoderConfig,
        KvFormat,
        LaneInput,
        U24,
    },
};
use std::time::Instant;

fn main() -> Result<()> {
    #[cfg(feature = "fastrace")]
    {
        let probe = clumsy_tensor::profiling::TraceProbe::from_env(0)?;
        if probe.file_enabled() {
            fastrace::set_reporter(probe, fastrace::collector::Config::default());
        }
    }
    clumsy_tensor::block_on(run())
}

async fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let directory = args.next().context(
        "usage: smollm3_decode <model-directory> <auto|eager|replay> <batch> <steps> [repetitions] [prompt-tokens=4]",
    )?;
    let mode = args.next().context("missing execution mode")?;
    ensure!(
        matches!(mode.as_str(), "auto" | "eager" | "replay"),
        "expected auto, eager or replay"
    );
    let batch: u32 = args.next().context("missing batch")?.parse()?;
    let steps: u32 = args.next().context("missing steps")?.parse()?;
    let repetitions: u32 = args.next().map(|arg| arg.parse()).transpose()?.unwrap_or(3);
    let prompt_tokens: u32 = args.next().map(|arg| arg.parse()).transpose()?.unwrap_or(4);
    ensure!(
        batch > 0 && steps > 0 && repetitions > 0 && prompt_tokens > 0 && args.next().is_none(),
        "positive counts and no extra arguments required"
    );
    let device = Device::from_env()?;
    let context = steps.checked_add(prompt_tokens).context("context overflow")?;
    let config = DecoderConfig {
        lane_count: batch,
        max_seq_len: context,
        block_size: 16,
        ..Default::default()
    };
    let source = PretrainedSource::resolve(directory, PretrainedOptions::default()).await?;
    let format = if std::env::var_os("CLUMSY_KV_CACHE_TYPE").is_some() {
        KvFormat::from_env()?
    } else {
        source.config().capabilities().default_kv_format
    };
    let model = source
        .load_model(
            device.clone(),
            ModelLoadOptions {
                lanes: Some(config),
                kv_format: Some(format),
                ..Default::default()
            },
        )
        .await?;
    ensure!(
        model.config().vocab_size() >= 2,
        "workload requires at least two tokens"
    );
    let mut model = match mode.as_str() {
        "replay" => model.with_native_replay().await?,
        "eager" => model.without_native_replay(),
        _ => model,
    };
    let prompt = (0..prompt_tokens)
        .map(|i| U24::new(1 + i % (model.config().vocab_size() as u32 - 1)))
        .collect::<Vec<_>>();
    let mut samples = Vec::new();
    let mut final_tokens = Vec::new();
    let mut prefill_samples = Vec::new();
    for repetition in 0..repetitions {
        model.clear()?;
        let prefill = (0..batch)
            .map(|lane| LaneInput { lane, tokens: &prompt })
            .collect::<Vec<_>>();
        device.synchronize().await?;
        let start = Instant::now();
        model.append(&prefill, Logits::Last).await?;
        device.synchronize().await?;
        prefill_samples.push(start.elapsed().as_secs_f64() * 1e6);
        for step in 0..steps {
            let token = [U24::new(
                1 + (step + prompt_tokens) % (model.config().vocab_size() as u32 - 1),
            )];
            let inputs = (0..batch)
                .map(|lane| LaneInput { lane, tokens: &token })
                .collect::<Vec<_>>();
            let before = model.session(0)?.replay_stats();
            let decode = async {
                let start = Instant::now();
                let logits = model.append(&inputs, Logits::Last).await?;
                final_tokens = extreme_index(&logits, 1, Extremum::Max, true)?
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<u32>()?
                    .to_vec();
                Ok::<_, anyhow::Error>(start.elapsed().as_secs_f64() * 1e6)
            };
            #[cfg(feature = "fastrace")]
            let decode = fastrace::future::FutureExt::in_span(
                decode,
                fastrace::Span::enter_with_local_parent("decode.step")
                    .with_properties(|| [("repetition", repetition.to_string()), ("step", step.to_string())]),
            );
            let micros = decode.await?;
            let after = model.session(0)?.replay_stats();
            samples.push(
                serde_json::json!({"repetition":repetition,"step":step,"microseconds":micros,
                "capture":after.captures-before.captures,"replay":after.replays-before.replays}),
            );
        }
    }
    let mut steady = samples
        .iter()
        .filter(|sample| sample["repetition"] != 0 && sample["capture"] == 0 && sample["step"] != 0)
        .map(|sample| sample["microseconds"].as_f64().unwrap())
        .collect::<Vec<_>>();
    steady.sort_by(f64::total_cmp);
    let median = steady.get(steady.len() / 2).copied();
    let mut warm_prefill = prefill_samples.iter().skip(1).copied().collect::<Vec<_>>();
    warm_prefill.sort_by(f64::total_cmp);
    let prefill_median = warm_prefill.get(warm_prefill.len() / 2).copied();
    let cache = model.cache_usage()?;
    println!(
        "{}",
        serde_json::json!({"mode":mode,"batch":batch,"steps":steps,"repetitions":repetitions,
        "kv_format":format,"prompt_tokens":prompt_tokens,"prefill_microseconds":prefill_samples,
        "kv_allocated_bytes":cache.allocated_bytes,"kv_capacity_blocks":cache.capacity_blocks,
        "kv_live_blocks":cache.live_blocks,
        "warm_prefill_median_microseconds":prefill_median,
        "steady_median_microseconds":median,"final_tokens":final_tokens,"samples":samples})
    );
    Ok(())
}
