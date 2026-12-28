//! Fixed, non-overlapping raw-text prompts. WikiText supplies the prompt, never
//! the continuation: forced tokens would measure agreement with the article.
use super::{
    AutoGenerator,
    Device,
    KvFormat,
    ModelLoadPlan,
    PretrainedSource,
    U24,
    load_options,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_transformer::{
    DraftOptions,
    Drafter,
    PretrainedOptions,
    pretrained::HubReference,
};
use std::{
    num::NonZeroUsize,
    path::{
        Path,
        PathBuf,
    },
    time::{
        Duration,
        Instant,
    },
};

#[derive(clap::Args)]
pub(super) struct Args {
    /// Local model, GGUF file or Hub source.
    checkpoint: Box<str>,
    /// WikiText raw test split: UTF-8 text or, with feature parquet, a text-column Parquet file.
    #[arg(long)]
    dataset: PathBuf,
    /// Matching tokenizer.json for a checkpoint without a supported embedded tokenizer.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long, default_value_t = 512)]
    prompt_tokens: u32,
    #[arg(long, default_value_t = 128)]
    output_tokens: u32,
    #[arg(long, default_value_t = 5)]
    samples: usize,
    /// Compare the target's own MTP head with ordinary decode.
    #[arg(long, conflicts_with = "mtp_model")]
    mtp: bool,
    /// Compare an external MTP head (local safetensors file, index or directory).
    #[arg(long)]
    mtp_model: Option<PathBuf>,
    /// Also compare a local DSpark model, using the same prompts and control.
    #[arg(long)]
    dspark_model: Option<PathBuf>,
    /// Proposal limit per round; omitted uses the drafter's default.
    #[arg(long)]
    spec_draft_n_max: Option<NonZeroUsize>,
}

fn corpus(path: &Path) -> Result<Box<str>> {
    if path.extension().is_none_or(|ext| ext != "parquet") {
        return Ok(std::fs::read_to_string(path)?.into_boxed_str());
    }
    #[cfg(not(feature = "parquet"))]
    anyhow::bail!("reading WikiText Parquet requires --features parquet");
    #[cfg(feature = "parquet")]
    {
        let mut text = String::new();
        for (i, row) in clumsy_data_loader::parquet::TextReader::open(path)?.enumerate() {
            if i != 0 {
                text.push_str("\n\n");
            }
            text.push_str(&row?);
        }
        Ok(text.into_boxed_str())
    }
}

fn passages(ids: &[u32], len: usize, samples: usize) -> Result<Box<[Box<[U24]>]>> {
    let count = samples.checked_add(1).context("sample count overflow")?;
    let stride = ids.len() / count;
    ensure!(
        samples > 0 && len > 0 && stride >= len,
        "need a full warmup and at least one disjoint measured prompt"
    );
    ids.chunks_exact(stride)
        .take(count)
        .map(|chunk| {
            chunk[..len]
                .iter()
                .map(|&id| U24::checked(id).context("token exceeds U24"))
                .collect()
        })
        .collect()
}

#[derive(Default)]
struct Measurements {
    ttft: Duration,
    decode: Duration,
    rounds: usize,
    verification_rounds: usize,
    proposed: usize,
    accepted: usize,
    captures: u64,
    replays: u64,
    verification_replays: u64,
    peak_used: Option<u64>,
    outputs: Vec<Box<[U24]>>,
}

impl Measurements {
    async fn generate(
        &mut self,
        generator: &mut AutoGenerator,
        device: &Device,
        prompt: &[U24],
        limit: u32,
    ) -> Result<()> {
        let input = prompt.to_vec();
        let mut output = Vec::with_capacity(limit as usize);
        device.synchronize().await?;
        let start = Instant::now();
        generator.submit(input, limit)?;
        let mut processed = 0;
        while output.is_empty() {
            let step = generator.step().await?;
            if let Some((_, error)) = step.failed.into_iter().next() {
                return Err(error);
            }
            ensure!(
                step.admitted.iter().all(|a| a.cached_tokens == 0),
                "unexpected prefix hit"
            );
            processed += step.processed_tokens;
            output.extend(step.tokens.iter().map(|t| t.token));
            ensure!(!generator.is_idle() || !output.is_empty(), "no first token");
        }
        let first = Instant::now();
        ensure!(processed == prompt.len() && output.len() == 1, "incomplete prefill");
        self.ttft += first - start;
        let mut before = generator.replay_stats();
        while !generator.is_idle() {
            let step = generator.step().await?;
            if let Some((_, error)) = step.failed.into_iter().next() {
                return Err(error);
            }
            // After prefill the only input row in a plain step is the anchor.
            // Each additional processed row verified a proposal. Each additional
            // emitted token commits one proposal, including in a truncated round.
            let emitted = step.tokens.len();
            ensure!(emitted > 0 && emitted <= step.processed_tokens, "invalid decode step");
            self.rounds += 1;
            let after = generator.replay_stats();
            ensure!(
                after.captures >= before.captures && after.replays >= before.replays,
                "decode replay counters reset"
            );
            self.captures += after.captures - before.captures;
            self.replays += after.replays - before.replays;
            if step.processed_tokens > 1 {
                self.verification_rounds += 1;
                self.verification_replays += after.replays - before.replays;
                self.proposed += step.processed_tokens - 1;
                self.accepted += emitted - 1;
            }
            before = after;
            output.extend(step.tokens.iter().map(|t| t.token));
        }
        device.synchronize().await?;
        self.decode += first.elapsed();
        ensure!(output.len() == limit as usize, "incomplete continuation");
        // A cached descendant keeps its prompt blocks alive. The last
        // emission, unlike the feedback tokens, was never a model input.
        let mut history = prompt.to_vec();
        history.extend_from_slice(&output[..output.len() - 1]);
        generator.evict_prefix(&history, 0);
        self.outputs.push(output.into_boxed_slice());
        // Sample outside the timer. This is device-wide use, not a process allocation counter.
        if let Some(m) = device.memory_info()? {
            self.peak_used = self.peak_used.max(Some(m.total_bytes - m.free_bytes));
        }
        Ok(())
    }

    fn decoded(&self) -> usize {
        self.outputs.iter().map(|ids| ids.len() - 1).sum()
    }

    fn rate(&self) -> f64 {
        self.decoded() as f64 / self.decode.as_secs_f64()
    }

    fn same_ids(&self, other: &Self) -> usize {
        self.outputs.iter().zip(&other.outputs).filter(|(a, b)| a == b).count()
    }

    fn report(&self, control: Option<&Self>, eager: Option<&Self>, prompt: u32) {
        let samples = self.outputs.len();
        let decoded = self.decoded();
        let rate = self.rate();
        print!(
            " decode_tok/s={rate:.2} prefill_tok/s={:.2} ttft_ms={:.2} tpot_ms={:.2} end_to_end_tok/s={:.2}",
            samples as f64 * f64::from(prompt) / self.ttft.as_secs_f64(),
            self.ttft.as_secs_f64() * 1000. / samples as f64,
            1000. / rate,
            (decoded + samples) as f64 / (self.ttft + self.decode).as_secs_f64()
        );
        print!(
            " rounds={} tokens/round={:.3} verification_rounds={} proposed={} accepted={}",
            self.rounds,
            decoded as f64 / self.rounds as f64,
            self.verification_rounds,
            self.proposed,
            self.accepted
        );
        if let Some(control) = control {
            print!(
                " acceptance={:.2}% speedup={:.3}x same_ids={}/{samples}",
                100. * self.accepted as f64 / self.proposed as f64,
                rate / control.rate(),
                self.same_ids(control)
            );
        }
        if let Some(eager) = eager {
            print!(" same_eager_ids={}/{samples}", self.same_ids(eager));
        }
        if let Some(bytes) = self.peak_used {
            print!(" sampled_peak_device_mib={:.1}", bytes as f64 / 1048576.);
        }
        println!(
            " captures={} replays={} verification_replays={}",
            self.captures, self.replays, self.verification_replays
        );
    }
}

async fn measure(
    plan: &ModelLoadPlan,
    device: &Device,
    prompts: &[Box<[U24]>],
    limit: u32,
    draft: bool,
    graph: bool,
) -> Result<Option<Measurements>> {
    let model = plan.load(device.clone()).await?;
    let model = if graph { model } else { model.without_native_replay() };
    let mut generator = model
        .without_eos_stops()
        .into_generator(NonZeroUsize::new(512).unwrap())?;
    let mut totals = Measurements::default();
    for (i, prompt) in prompts.iter().enumerate() {
        let mut warmup = Measurements::default();
        let run = if i == 0 { &mut warmup } else { &mut totals };
        let prior = run.proposed;
        let before = (run.replays, run.verification_replays);
        run.generate(&mut generator, device, prompt, limit).await?;
        let drafted = run.proposed > prior;
        if draft && !drafted {
            println!(" unavailable=no_drafted_rounds");
            return Ok(None);
        }
        ensure!(draft == drafted, "unexpected drafting in control");
        // Replaying only a one-token tail does not demonstrate graph verification.
        if graph && (run.replays == before.0 || (draft && run.verification_replays == before.1)) {
            println!(" unavailable=no_decode_replay");
            return Ok(None);
        }
        ensure!(
            graph || (run.captures == 0 && run.replays == 0),
            "unexpected graph activity"
        );
    }
    Ok(Some(totals))
}

fn cell(row: &[Option<Measurements>; 3]) -> Box<str> {
    let Some(base) = &row[0] else { return "—".into() };
    let rate = |n: usize| {
        row[n]
            .as_ref()
            .map_or_else(|| "—".into(), |m| format!("{:.1}", m.rate()))
    };
    format!("{:.1} ({}/{})", base.rate(), rate(1), rate(2)).into_boxed_str()
}

// The control resolved any symbolic Hub revision. Reopen the same file or
// folder at that commit without submitting the URL's branch a second time.
fn comparison_target(checkpoint: &str, revision: Option<&str>) -> Result<(Box<str>, PretrainedOptions)> {
    let mut options = PretrainedOptions::default();
    if let Some(revision) = revision {
        options.revision = Some(revision.into());
        if let Some(url) = HubReference::parse_url(checkpoint)? {
            let source = url.source();
            options.subfolder = url.subfolder;
            return Ok((source, options));
        }
    }
    Ok((checkpoint.into(), options))
}

pub(super) async fn run(args: Args, kv: KvFormat) -> Result<()> {
    ensure!(
        args.output_tokens >= 2,
        "need at least two output tokens for decode timing"
    );
    let context = args
        .prompt_tokens
        .checked_add(args.output_tokens)
        .context("context length overflow")?;
    let source = PretrainedSource::resolve(&args.checkpoint, Default::default()).await?;
    let revision = source.resolved_revision().map(str::to_owned);
    let tokenizer = match args.tokenizer {
        Some(path) => {
            let mut tokenizer = tokenizers::Tokenizer::from_file(&path).map_err(anyhow::Error::msg)?;
            tokenizer.with_truncation(None).map_err(anyhow::Error::msg)?;
            tokenizer.with_padding(None);
            println!("tokenizer={}", path.display());
            tokenizer
        }
        None => source
            .load_text_tokenizer()
            .await
            .context("load checkpoint tokenizer or supply its matching --tokenizer tokenizer.json")?,
    };
    let tokens = tokenizer
        .encode(corpus(&args.dataset)?.as_ref(), false)
        .map_err(anyhow::Error::msg)?;
    ensure!(
        tokens
            .get_ids()
            .iter()
            .all(|&id| (id as usize) < source.config().vocab_size()),
        "text token outside the checkpoint vocabulary"
    );
    let prompts = passages(tokens.get_ids(), args.prompt_tokens as usize, args.samples)?;
    let device = Device::from_env()?;
    println!(
        "device={device:?} checkpoint={} revision={revision:?} kv={kv} samples={} prompt={} output={}",
        args.checkpoint, args.samples, args.prompt_tokens, args.output_tokens
    );
    let mut source = Some(source);
    let mut rows = [[None, None, None], [None, None, None]];
    for (slot, (drafter, donor)) in [
        (Drafter::None, None),
        (Drafter::Mtp, args.mtp_model),
        (Drafter::Dspark, args.dspark_model),
    ]
    .into_iter()
    .enumerate()
    {
        if slot != 0 && donor.is_none() && !(drafter == Drafter::Mtp && args.mtp) {
            continue;
        }
        let mut options = load_options(kv, context, 16);
        options.drafting = DraftOptions {
            drafter,
            max_tokens: args.spec_draft_n_max.map(NonZeroUsize::get),
        };
        options.draft_model = donor;
        let target = match source.take() {
            Some(target) => target,
            None => {
                let (target, lookup) = comparison_target(&args.checkpoint, revision.as_deref())?;
                PretrainedSource::resolve(target, lookup).await?
            }
        };
        let plan = target.model_load_plan(options).await?;
        for (index, graph) in [false, true].into_iter().enumerate() {
            let control = rows[index][0].as_ref();
            if slot > 0 && control.is_none() {
                continue;
            }
            print!("drafter={drafter:?} graph={graph}");
            if let Some(run) = measure(&plan, &device, &prompts, args.output_tokens, slot != 0, graph).await? {
                run.report(control, rows[0][slot].as_ref(), args.prompt_tokens);
                rows[index][slot] = Some(run);
            }
        }
    }
    println!("baseline (MTP/DSpark) | {} | {} |", cell(&rows[0]), cell(&rows[1]));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparison_pins_the_control_revision_and_keeps_the_hub_location() -> Result<()> {
        for (path, source, folder) in [
            ("tree/main/small", "org/model", "small"),
            ("resolve/main/files/m.gguf", "org/model/files/m.gguf", ""),
        ] {
            let url = format!("https://huggingface.co/org/model/{path}");
            let (id, options) = comparison_target(&url, Some("deadbeef"))?;
            assert_eq!(&*id, source);
            assert_eq!(options.revision.as_deref(), Some("deadbeef"));
            assert_eq!(options.subfolder.as_deref().unwrap_or_default(), folder);
        }
        Ok(())
    }

    #[clumsy_tensor::test]
    #[ignore = "requires the generated SmolLM3 fixture"]
    async fn repeated_prompt_stays_uncached_after_generated_blocks() -> Result<()> {
        let mut generator = super::super::prefix_cache_fixture().await?;
        let prompt = [U24::new(1); 32];
        let mut run = Measurements::default();
        for _ in 0..2 {
            run.generate(&mut generator, &Device::Cpu, &prompt, 18).await?;
        }
        Ok(())
    }

    #[test]
    fn warmup_and_samples_have_disjoint_fixed_offsets() -> Result<()> {
        let ids: Vec<_> = (0..13).collect();
        let prompts = passages(&ids, 3, 2)?;
        assert_eq!(prompts.len(), 3);
        for (prompt, offset) in prompts.iter().zip([0, 4, 8]) {
            assert_eq!(
                prompt.as_ref(),
                [U24::new(offset), U24::new(offset + 1), U24::new(offset + 2)]
            );
        }
        assert!(passages(&ids, 5, 2).is_err());
        assert!(passages(&ids, 3, 0).is_err());
        Ok(())
    }

    #[test]
    fn cells_count_emissions_after_the_first_token_not_rounds() {
        let run = |seconds| {
            Some(Measurements {
                outputs: vec![Box::new([U24::new(1); 4]), Box::new([U24::new(2); 4])],
                decode: Duration::from_secs(seconds),
                rounds: 2,
                ..Default::default()
            })
        };
        assert_eq!(&*cell(&[run(3), run(2), run(1)]), "2.0 (3.0/6.0)");
        assert_eq!(&*cell(&[run(3), None, run(1)]), "2.0 (—/6.0)");
        assert_eq!(&*cell(&[None, None, None]), "—");
    }
}
