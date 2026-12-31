//! Fixed-ID microbenchmarks. Supplied rows return host logits. Graph feedback
//! runs the generator's token readback but never lets it choose the next input.
use super::{
    AutoGenerator,
    Device,
    KvFormat,
    NonZeroUsize,
    U24,
    fixed_plan,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::DType;
use clumsy_transformer::AutoSession;
use clumsy_transformer::decoder::Submission;
use std::{
    path::PathBuf,
    time::Instant,
};

#[derive(clap::Args)]
pub(super) struct Args {
    /// Local model, GGUF file or Hub source.
    checkpoint: Box<str>,
    /// JSON array of token ID arrays: one warmup, then equal-length measurements.
    #[arg(long)]
    tokens: PathBuf,
    /// Untimed prefix per measurement. Zero times prefill; otherwise time one token per step.
    #[arg(long, default_value_t = 0)]
    depth: usize,
    /// Force the suffix through generated-token feedback; report a rate only for native replay.
    #[arg(long)]
    graph_feedback: bool,
}

async fn forward(session: &mut AutoSession<'_>, tokens: &[U24], chunk: usize) -> Result<()> {
    for batch in tokens.chunks(chunk) {
        let logits = session.forward(batch).await?;
        let _host = logits.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
    }
    Ok(())
}

async fn next_token(generator: &mut AutoGenerator, expected_rows: usize) -> Result<U24> {
    let mut rows = 0;
    while !generator.is_idle() {
        let step = generator.step().await?;
        if let Some((_, error)) = step.failed.into_iter().next() {
            return Err(error);
        }
        ensure!(
            step.admitted.iter().all(|a| a.cached_tokens == 0),
            "unexpected prefix hit"
        );
        rows += step.processed_tokens;
        if !step.tokens.is_empty() {
            ensure!(
                rows == expected_rows && step.tokens.len() == 1,
                "unexpected feedback step"
            );
            return Ok(step.tokens[0].token);
        }
    }
    anyhow::bail!("generation ended before the requested token")
}

async fn graph_feedback(
    generator: &mut AutoGenerator,
    device: &Device,
    sequences: &[Box<[U24]>],
    depth: usize,
) -> Result<()> {
    for (i, sequence) in sequences.iter().enumerate() {
        let (prefix, input) = sequence.split_at(if i == 0 { sequence.len() } else { depth });
        // Prefill emits the first forced ID. The last step consumes the last
        // forced ID and emits one unused token, so N input rows need N+1 outputs.
        let id = generator.submit(Submission::new(prefix.to_vec(), (input.len() + 1).try_into()?))?;
        generator.force_tokens(id, input)?;
        let mut next = next_token(generator, prefix.len()).await?;
        if i == 0 {
            generator.evict_prefix(sequence, 0);
            continue;
        }
        device.synchronize().await?;
        let before = generator.replay_stats();
        let start = Instant::now();
        for &expected in input {
            ensure!(next == expected, "feedback input differs from requested ID");
            next = next_token(generator, 1).await?;
        }
        device.synchronize().await?;
        let elapsed = start.elapsed();
        ensure!(generator.is_idle(), "incomplete feedback run");
        // Eviction starts at the leaf, including the forced suffix. The
        // unused final output was never fed back and isn't in `sequence`.
        generator.evict_prefix(sequence, 0);
        let after = generator.replay_stats();
        let captures = after.captures - before.captures;
        let replays = after.replays - before.replays;
        let timed = input.len();
        if replays == 0 {
            println!("sample={i} captures={captures} replays=0 unavailable=no_decode_replay");
            break;
        }
        println!(
            "sample={i} depth={depth} timed_tokens={timed} elapsed_ns={} tok/s={:.2} captures={captures} replays={replays}",
            elapsed.as_nanos(),
            timed as f64 / elapsed.as_secs_f64()
        );
    }
    Ok(())
}

pub(super) async fn run(args: Args, kv: KvFormat) -> Result<()> {
    ensure!(
        !args.graph_feedback || args.depth > 0,
        "--graph-feedback requires a positive --depth"
    );
    let ids: Box<[Box<[u32]>]> = serde_json::from_slice(&std::fs::read(args.tokens)?)?;
    let [warmup, first, ..] = &*ids else {
        anyhow::bail!("expected a warmup and at least one measurement");
    };
    let len = first.len();
    ensure!(
        !warmup.is_empty() && warmup.len() <= len && ids[1..].iter().all(|seq| seq.len() == len),
        "invalid warmup or inconsistent measurement lengths"
    );
    let timed = len
        .checked_sub(args.depth)
        .filter(|&n| n > 0)
        .context("no timed tokens")?;
    let (plan, device) = fixed_plan(&args.checkpoint, kv, len.try_into()?, 16).await?;
    let mut model = plan.load(device.clone()).await?;
    let vocab = model.config().vocab_size();
    let sequences: Box<[Box<[U24]>]> = ids
        .iter()
        .map(|seq| {
            seq.iter()
                .map(|&id| {
                    ensure!((id as usize) < vocab, "token outside model vocabulary");
                    U24::checked(id).context("token exceeds U24")
                })
                .collect::<Result<_>>()
        })
        .collect::<Result<_>>()?;
    if args.graph_feedback {
        let mut generator = model
            .without_eos_stops()
            .into_generator(NonZeroUsize::new(512).unwrap())?;
        return graph_feedback(&mut generator, &device, &sequences, args.depth).await;
    }
    let mut session = model.session(0)?;
    let chunk = if args.depth == 0 { 512 } else { 1 };
    for (i, tokens) in sequences.iter().enumerate() {
        session.reset();
        if i == 0 {
            forward(&mut session, tokens, chunk).await?;
            continue;
        }
        let (prefix, input) = tokens.split_at(args.depth);
        forward(&mut session, prefix, 512).await?;
        device.synchronize().await?;
        let start = Instant::now();
        forward(&mut session, input, chunk).await?;
        device.synchronize().await?;
        let elapsed = start.elapsed();
        ensure!(session.len() == len, "incomplete forward pass");
        println!(
            "sample={i} depth={} timed_tokens={timed} elapsed_ns={} tok/s={:.2}",
            args.depth,
            elapsed.as_nanos(),
            timed as f64 / elapsed.as_secs_f64()
        );
    }
    println!("forward_replay={:?}", session.replay_stats());
    Ok(())
}

#[cfg(test)]
#[clumsy_tensor::test]
#[ignore = "requires the generated SmolLM3 fixture"]
async fn feedback_prefix_can_repeat_a_longer_warmup() -> Result<()> {
    let mut generator = super::prefix_cache_fixture().await?;
    let sequences: [Box<[U24]>; 2] = std::array::from_fn(|_| Box::from([U24::new(1); 48]));
    graph_feedback(&mut generator, &Device::Cpu, &sequences, 32).await
}
