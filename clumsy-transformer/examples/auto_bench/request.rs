use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    Device,
    U24,
    resource::{
        Denied,
        MemoryPolicy,
    },
};
use clumsy_tensor::memory::MemoryShortfall;
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::{
    AutoGenerator,
    PretrainedSource,
    decoder::{
        GenerationLimits,
        KvFormat,
    },
};
use std::{
    io::{
        self,
        Write,
    },
    time::{
        Duration,
        Instant,
    },
};

#[derive(clap::Args)]
pub(super) struct Args {
    /// Local checkpoint or supported Hub identifier.
    checkpoint: String,
    /// Number of synthetic input tokens (no tokenizer or chat template).
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    isl: u32,
    /// Exact output tokens, including the first. At least two for TPOT.
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..))]
    osl: u32,
    #[arg(long, default_value = "512")]
    prefill_chunk: std::num::NonZeroUsize,
    /// Run an untimed 32:32 request first (equal shorter lengths for lanes under 64 tokens).
    #[arg(long)]
    warmup: bool,
    /// Managed host budget, including resident CPU weights and KV. Required on CPU.
    #[arg(long)]
    host_budget_mib: Option<u32>,
    /// Extra free device memory to leave for workspace and other users.
    #[arg(long, default_value_t = 0)]
    device_headroom_mib: u32,
}

fn line(message: std::fmt::Arguments<'_>) -> io::Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "{message}")?;
    out.flush()
}

pub(super) async fn run(args: &Args, kv: KvFormat) -> Result<()> {
    let (isl, osl) = (args.isl, args.osl);
    let context = isl.checked_add(osl).context("ISL + OSL exceeds u32")?;
    line(format_args!(
        "CHECK isl={isl} osl={osl} context={context} kv_format={kv}"
    ))?;
    let source = PretrainedSource::resolve(&args.checkpoint, Default::default()).await?;
    let limit = source.config().max_seq_len();
    if context as usize > limit {
        line(format_args!(
            "SKIP isl={isl} osl={osl} reason=model_context limit={limit}"
        ))?;
        return Ok(());
    }
    let vocab = source.config().vocab_size().min(251);
    ensure!(vocab > 0, "empty model vocabulary");
    let device = Device::from_env()?;
    if matches!(device, Device::Cpu) {
        ensure!(
            args.host_budget_mib.is_some(),
            "CPU requires --host-budget-mib: supply a budget within available RAM"
        );
    } else {
        ensure!(
            device.allocation_memory()?.is_some(),
            "cannot measure available memory for {device:?}"
        );
    }
    let mut options = super::load_options(kv, context, 16);
    options.phase_memory = MemoryPolicy {
        host_bytes: args.host_budget_mib.map(|m| u64::from(m) << 20),
        device_headroom_bytes: u64::from(args.device_headroom_mib) << 20,
        ..Default::default()
    };
    let plan = source.model_load_plan(options).await?;
    let model = match plan.load(device.clone()).await {
        Ok(model) => model,
        Err(e) if e.is::<Denied>() || e.is::<MemoryShortfall>() => {
            line(format_args!("SKIP isl={isl} osl={osl} reason=capacity detail={e:#}"))?;
            return Ok(());
        }
        Err(e) => return Err(e),
    };
    let mut generator = model.without_eos_stops().into_generator(args.prefill_chunk)?;
    let warmup = if args.warmup { 32.min(context / 2) } else { 0 };
    generator.set_limits(GenerationLimits {
        max_batch_tokens: args.prefill_chunk.get(),
        max_queued_tokens: isl.max(warmup) as usize,
        max_queued_requests: 1,
    })?;
    let prompt = |len: u32| (0..len as usize).map(|i| U24::new((i % vocab) as u32)).collect();
    if warmup > 0 {
        line(format_args!("WARMUP_START isl={warmup} osl={warmup}"))?;
        let start = Instant::now();
        let mut history: Vec<_> = prompt(warmup);
        generator.submit(Submission::new(history.clone(), warmup))?;
        let mut emitted = 0;
        while !generator.is_idle() {
            let step = generator.step().await?;
            if let Some((_, error)) = step.failed.into_iter().next() {
                return Err(error.context("warmup request"));
            }
            emitted += step.tokens.len();
            history.extend(step.tokens.into_iter().map(|t| t.token));
        }
        ensure!(emitted == warmup as usize, "incomplete warmup: {emitted}/{warmup}");
        // A released lane can leave reusable prefix blocks, including decode descendants.
        generator.evict_prefix(&history, 0);
        device.synchronize().await?;
        line(format_args!(
            "WARMUP_DONE elapsed_ms={:.3}",
            start.elapsed().as_secs_f64() * 1000.
        ))?;
    }
    let prompt = prompt(isl);
    device.synchronize().await?;
    line(format_args!(
        "PREFILL_START device={device:?} isl={isl} osl={osl} chunk={}",
        args.prefill_chunk
    ))?;
    measure(&mut generator, &device, prompt, osl).await
}

async fn measure(generator: &mut AutoGenerator, device: &Device, prompt: Vec<U24>, osl: u32) -> Result<()> {
    let isl = prompt.len();
    let start = Instant::now();
    generator.submit(Submission::new(prompt, osl))?;
    let mut segment = Instant::now();
    let submit = segment.duration_since(start);
    let mut prefill = Duration::ZERO;
    let (mut processed, mut emitted) = (0, 0);
    while !generator.is_idle() {
        let step = generator.step().await?;
        if let Some((_, error)) = step.failed.into_iter().next() {
            return Err(error);
        }
        ensure!(step.tokens.len() <= 1, "expected single-lane, non-speculative steps");
        if emitted == 0 {
            ensure!(
                step.admitted.iter().all(|event| event.cached_tokens == 0),
                "unexpected prefix hit"
            );
            let prev = processed;
            processed += step.processed_tokens;
            let first = !step.tokens.is_empty();
            let progress = processed > prev && (prev == 0 || processed / 4096 != prev / 4096);
            if !first && !progress {
                continue;
            }
            // End the device work before stopping the clock for a potentially blocking flush.
            device.synchronize().await?;
            prefill += segment.elapsed();
            if first {
                ensure!(
                    processed == isl,
                    "first token before full uncached prefill: {processed}/{isl}"
                );
                line(format_args!(
                    "FIRST_TOKEN isl={isl} osl={osl} ttft_ms={:.3} prefill_tok_s={:.2}",
                    (submit + prefill).as_secs_f64() * 1000.,
                    isl as f64 / prefill.as_secs_f64()
                ))?;
            } else {
                line(format_args!(
                    "PREFILL_PROGRESS tokens={processed}/{isl} elapsed_ms={:.3} prefill_tok_s={:.2}",
                    prefill.as_secs_f64() * 1000.,
                    processed as f64 / prefill.as_secs_f64()
                ))?;
            }
            segment = Instant::now();
        }
        emitted += step.tokens.len();
    }
    ensure!(emitted == osl as usize, "incomplete output: {emitted}/{osl}");
    device.synchronize().await?;
    let decode = segment.elapsed();
    let ttft = submit + prefill;
    let intervals = f64::from(osl - 1);
    line(format_args!(
        "RESULT isl={isl} osl={osl} ttft_ms={:.3} prefill_tok_s={:.2} tpot_ms={:.3} output_tok_s={:.2} end_to_end_output_tok_s={:.2}",
        ttft.as_secs_f64() * 1000.,
        isl as f64 / prefill.as_secs_f64(),
        decode.as_secs_f64() * 1000. / intervals,
        intervals / decode.as_secs_f64(),
        f64::from(osl) / (ttft + decode).as_secs_f64(),
    ))?;
    Ok(())
}
