use super::ppl;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::Device;
use clumsy_tensor::DeviceSelector;
use clumsy_transformer::{
    ModelLoadOptions,
    PretrainedSource,
    decoder::{
        DecoderConfig,
        KvFormat,
    },
};
use std::path::{
    Path,
    PathBuf,
};

#[derive(clap::Args)]
pub struct Args {
    /// Local HF directory/checkpoint, Hub model ID, or owner/repo/file.gguf.
    checkpoint: String,
    /// Local text-column Parquet file or owner/dataset/path/to/file.parquet.
    dataset: String,
    /// Score the same input IDs with this reference model (BF16 KV).
    #[arg(long)]
    reference: Option<String>,
    /// Device for the reference; defaults to CLUMSY_DEVICE. Both models remain loaded.
    #[arg(long, requires = "reference")]
    reference_device: Option<DeviceSelector>,
    /// Candidate tokenizer.json if the checkpoint lacks a supported tokenizer.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long, default_value = "bf16")]
    kv_format: KvFormat,
    /// Maximum next-token targets; zero scores the whole split.
    #[arg(long, default_value_t = 4096)]
    targets: usize,
    #[arg(long, default_value_t = 512)]
    context: usize,
    #[arg(long, default_value_t = 256)]
    stride: usize,
    #[arg(long, default_value_t = 64)]
    chunk: usize,
    /// Also write a new JSON report. Never overwrites an existing file.
    #[arg(long)]
    report: Option<PathBuf>,
}

async fn dataset_file(id: &str) -> Result<(PathBuf, Option<String>)> {
    let path = Path::new(id);
    if path.try_exists()? {
        ensure!(path.is_file(), "expected a Parquet file: {id}");
        return Ok((path.into(), None));
    }
    #[cfg(feature = "hf-hub")]
    {
        let mut parts = id.splitn(3, '/');
        let (Some(owner), Some(repo), Some(file)) = (parts.next(), parts.next(), parts.next()) else {
            anyhow::bail!("missing local dataset or expected owner/dataset/file.parquet: {id}");
        };
        ensure!(
            [owner, repo]
                .iter()
                .all(|s| !s.is_empty() && *s != "." && *s != ".." && !s.contains(['\\', ':']))
                && file.ends_with(".parquet"),
            "expected owner/dataset/file.parquet: {id}"
        );
        let (snapshot, path) = clumsy_transformer::pretrained::HubFiles::resolve_dataset(
            &format!("{owner}/{repo}"),
            Default::default(),
            file,
        )
        .await?;
        Ok((path, Some(snapshot.revision().into())))
    }
    #[cfg(not(feature = "hf-hub"))]
    anyhow::bail!("missing local dataset {id}; enable hf-hub for remote Parquet")
}

pub async fn run(args: Args) -> Result<()> {
    ensure!(args.chunk > 0, "--chunk must be positive");
    if let Some(path) = &args.report {
        ensure!(!path.try_exists()?, "report already exists: {}", path.display());
    }
    let source = PretrainedSource::resolve(&args.checkpoint, Default::default()).await?;
    let revision = source.resolved_revision().map(str::to_owned);
    let tokenizer = match &args.tokenizer {
        Some(file) => tokenizers::Tokenizer::from_file(file).map_err(|e| anyhow::anyhow!("{e}"))?,
        None => source
            .load_text_tokenizer()
            .await
            .context("load candidate tokenizer (or supply its matching --tokenizer tokenizer.json)")?,
    };
    let bos = source.config().evaluation_bos()?;
    let vocab = source.config().vocab_size();
    ensure!(
        args.context <= source.config().max_seq_len(),
        "context exceeds candidate model limit"
    );
    let ref_source = if let Some(id) = &args.reference {
        let r = PretrainedSource::resolve(id, Default::default()).await?;
        ensure!(
            r.config().vocab_size() == vocab
                && r.config().evaluation_bos()? == bos
                && args.context <= r.config().max_seq_len(),
            "incompatible reference vocabulary size, BOS policy or context limit"
        );
        // An explicit mapping belongs to both sides when the checkpoint is identical.
        let shared_override =
            args.tokenizer.is_some() && id == &args.checkpoint && r.resolved_revision() == revision.as_deref();
        if !shared_override {
            ensure!(
                r.load_text_tokenizer().await?.get_vocab(true) == tokenizer.get_vocab(true),
                "reference and candidate tokenizer ID mappings differ"
            );
        }
        Some(r)
    } else {
        None
    };
    let ref_revision = ref_source
        .as_ref()
        .and_then(|s| s.resolved_revision())
        .map(str::to_owned);
    let (dataset, dataset_revision) = dataset_file(&args.dataset).await?;
    let corpus = ppl::tokenize_corpus(tokenizer, &dataset, args.targets)?;
    ensure!(
        corpus.tokens.iter().all(|t| (t.get() as usize) < vocab),
        "token outside model vocabulary"
    );
    let windows = ppl::windows(
        corpus.tokens.len(),
        args.context.saturating_sub(usize::from(bos.is_some())),
        args.stride,
    )?;
    let device = Device::from_env()?;
    let ref_device = args
        .reference_device
        .map(DeviceSelector::open_with_env_images)
        .transpose()?
        .unwrap_or_else(|| device.clone());
    let lanes = DecoderConfig {
        max_seq_len: u32::try_from(args.context)?,
        ..Default::default()
    };
    let options = |kv| ModelLoadOptions {
        lanes: Some(lanes),
        kv_format: Some(kv),
        ..Default::default()
    };
    let mut model = source.load_model(device.clone(), options(args.kv_format)).await?;
    let mut reference = if let Some(r) = ref_source {
        Some(r.load_model(ref_device.clone(), options(KvFormat::Bf16)).await?)
    } else {
        None
    };
    let result = ppl::score_source(
        &mut model,
        reference.as_mut(),
        &corpus.tokens,
        &windows,
        args.chunk,
        args.kv_format,
        bos,
    )
    .await?;
    println!("targets={} ppl={:.8}", result.targets, result.ppl);
    if let Some(r) = &result.reference {
        println!(
            "reference_ppl={:.8} mean_kl_ref_to_candidate_nats={:.10}",
            r.ppl, r.mean_kl_ref_to_candidate_nats
        );
    }
    if let Some(path) = args.report {
        let report = serde_json::json!({"schema":"clumsy-ppl-score-v1","checkpoint":args.checkpoint,"revision":revision,"dataset":args.dataset,"dataset_revision":dataset_revision,"reference":args.reference,"reference_revision":ref_revision,"device":format!("{device:?}"),"reference_device":args.reference.map(|_|format!("{ref_device:?}")),"tokenizer_override":args.tokenizer,"context":args.context,"stride":args.stride,"chunk":args.chunk,"bos":bos.map(|b|b.get()),"dataset_rows":corpus.rows,"available_tokens":corpus.available,"full_split":corpus.available==corpus.tokens.len(),"evaluation":result});
        serde_json::to_writer_pretty(std::fs::File::create_new(path)?, &report)?;
    }
    Ok(())
}
