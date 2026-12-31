//! Benchmark single-lane forward passes, synthetic generation or greedy WikiText continuations.
#[path = "auto_bench/forward.rs"]
mod forward;
#[path = "auto_bench/request.rs"]
mod request;
#[path = "auto_bench/wikitext.rs"]
mod wikitext;
use anyhow::{
    Result,
    ensure,
};
use clap::{
    Parser,
    Subcommand,
    ValueEnum,
};
use clumsy_nn::{
    Device,
    U24,
};
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::{
    AutoGenerator,
    ModelLoadOptions,
    ModelLoadPlan,
    PretrainedSource,
    decoder::{
        DecoderConfig,
        KvFormat,
    },
};
use std::num::NonZeroUsize;
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Measure single-lane inference on CLUMSY_DEVICE")]
struct Args {
    /// KV cache format: bf16, fp8, q8_0, or turboquant:K:V (widths 1–8).
    #[arg(long, global = true, default_value = "bf16")]
    kv_format: KvFormat,
    #[command(subcommand)]
    workload: Workload,
}

#[derive(Subcommand)]
enum Workload {
    /// Compare ordinary, MTP and DSpark decode on the same held-out text.
    Wikitext(wikitext::Args),
    /// Time fixed token IDs through host logits or native graph feedback.
    Forward(forward::Args),
    /// Measure one fixed ISL/OSL pair, or print a capacity skip before running it.
    Request(request::Args),
    /// Measure uncached 512- and 2048-token prompts in 512-token chunks.
    Prefill {
        /// Local path, Hub organization/checkpoint, or organization/checkpoint/path/to/file.gguf.
        checkpoint: String,
    },
    /// Measure ten decode steps after prefill and the first decode step.
    Decode {
        /// Local path, Hub organization/checkpoint, or organization/checkpoint/path/to/file.gguf.
        checkpoint: String,
        /// Run only one policy instead of the default eager vs. native graph comparison.
        #[arg(long, value_enum)]
        graph: Option<Graph>,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Graph {
    Auto,
    Eager,
    Required,
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    match args.workload {
        Workload::Wikitext(case) => wikitext::run(case, args.kv_format).await?,
        Workload::Forward(case) => forward::run(case, args.kv_format).await?,
        Workload::Request(case) => request::run(&case, args.kv_format).await?,
        Workload::Prefill { checkpoint } => {
            let (plan, device) = fixed_plan(&checkpoint, args.kv_format, 2048, 16).await?;
            let model = plan.load(device.clone()).await?;
            prefill(
                &mut model
                    .without_native_replay()
                    .into_generator(NonZeroUsize::new(512).unwrap())?,
                &device,
            )
            .await?;
        }
        Workload::Decode { checkpoint, graph } => {
            let (plan, device) = fixed_plan(&checkpoint, args.kv_format, 32, 32).await?;
            if let Some(policy) = graph {
                decode(&plan, &device, policy).await?;
                return Ok(());
            }
            let eager = decode(&plan, &device, Graph::Eager).await?;
            let graph = decode(&plan, &device, Graph::Required).await?;
            if graph.replays == 0 {
                println!("eager_tok/s={:.2} graph_tok/s=unsupported", eager.rate);
            } else {
                println!(
                    "eager_tok/s={:.2} graph_tok/s={:.2} speedup={:.2}x same_ids={}",
                    eager.rate,
                    graph.rate,
                    graph.rate / eager.rate,
                    eager.ids == graph.ids
                );
            }
        }
    }
    Ok(())
}

fn load_options(kv: KvFormat, max_seq_len: u32, block_size: u32) -> ModelLoadOptions {
    ModelLoadOptions {
        lanes: Some(DecoderConfig {
            max_seq_len,
            block_size,
            ..Default::default()
        }),
        kv_format: Some(kv),
        // Synthetic workloads and the WikiText control measure single-token steps.
        drafting: clumsy_transformer::DraftOptions {
            drafter: clumsy_transformer::Drafter::None,
            ..Default::default()
        },
        ..Default::default()
    }
}

async fn fixed_plan(
    checkpoint: &str,
    kv: KvFormat,
    max_seq_len: u32,
    block_size: u32,
) -> Result<(ModelLoadPlan, Device)> {
    let source = PretrainedSource::resolve(checkpoint, Default::default()).await?;
    if let Some(revision) = source.resolved_revision() {
        println!("resolved_revision={revision}");
    }
    let device = Device::from_env()?;
    println!("device={device:?} checkpoint={checkpoint} kv_format={kv}");
    let plan = source
        .model_load_plan(load_options(kv, max_seq_len, block_size))
        .await?;
    Ok((plan, device))
}

#[cfg(test)]
async fn prefix_cache_fixture() -> Result<AutoGenerator> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/generated/smollm3");
    let model = PretrainedSource::resolve(path, Default::default())
        .await?
        .model_load_plan(load_options(KvFormat::Bf16, 64, 16))
        .await?
        .load(Device::Cpu)
        .await?;
    model.without_eos_stops().into_generator(NonZeroUsize::new(64).unwrap())
}

async fn prefill(generator: &mut AutoGenerator, device: &Device) -> Result<()> {
    for len in [512, 2048] {
        let prompt: Vec<_> = (0..len).map(|i| U24::new(1 + (i % 251) as u32)).collect();
        for measured in [false, true] {
            generator.evict_prefix(&prompt, 0);
            generator.submit(Submission::new(prompt.clone(), 1))?;
            device.synchronize().await?;
            let start = Instant::now();
            let (mut processed, mut emitted) = (0, 0);
            while !generator.is_idle() {
                let step = generator.step().await?;
                ensure!(
                    step.admitted.iter().all(|event| event.cached_tokens == 0),
                    "unexpected prefix hit"
                );
                processed += step.processed_tokens;
                emitted += step.tokens.len();
            }
            device.synchronize().await?;
            let seconds = start.elapsed().as_secs_f64();
            ensure!((processed, emitted) == (len, 1), "incomplete prefill");
            if measured {
                println!(
                    "prefill_tokens={len} seconds={seconds:.6} tok/s={:.2}",
                    len as f64 / seconds
                );
            }
        }
    }
    Ok(())
}

struct DecodeSample {
    rate: f64,
    ids: Vec<u32>,
    replays: u64,
}

async fn decode(plan: &ModelLoadPlan, device: &Device, graph: Graph) -> Result<DecodeSample> {
    let model = plan.load(device.clone()).await?;
    let model = match graph {
        // Auto loading enables native replay when eligible. The counters distinguish
        // an actual graph measurement from a successful eager fallback.
        Graph::Auto | Graph::Required => model,
        Graph::Eager => model.without_native_replay(),
    };
    // Fixed-length throughput must not depend on a checkpoint's stop IDs.
    let mut generator = model
        .without_eos_stops()
        .into_generator(NonZeroUsize::new(4).unwrap())?;
    generator.submit(Submission::new([1, 2, 3, 4].map(U24::new).to_vec(), 12))?;
    let mut ids = Vec::new();
    let mut seconds = 0.;
    while !generator.is_idle() {
        let start = Instant::now();
        let step = generator.step().await?;
        let elapsed = start.elapsed();
        ensure!(step.tokens.len() == 1, "expected one generated token per step");
        if ids.len() >= 2 {
            seconds += elapsed.as_secs_f64();
        }
        ids.push(step.tokens[0].token.get());
    }
    ensure!(ids.len() == 12, "generation ended before ten warmed decode steps");
    let stats = generator.replay_stats();
    if matches!(graph, Graph::Eager) {
        ensure!(stats == Default::default(), "unexpected graph activity: {stats:?}");
    }
    let rate = 10. / seconds;
    if matches!(graph, Graph::Required) && stats.replays == 0 {
        println!("graph=unsupported (no native replay for this configuration)");
    } else {
        println!(
            "graph_policy={graph:?} decode_tokens=10 seconds={seconds:.6} tok/s={rate:.2} captures={} replays={} ids={ids:?}",
            stats.captures, stats.replays
        );
    }
    Ok(DecodeSample {
        rate,
        ids,
        replays: stats.replays,
    })
}
