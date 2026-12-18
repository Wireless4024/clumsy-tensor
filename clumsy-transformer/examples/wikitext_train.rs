//! Train a fresh, small existing SmolLM3 architecture from local text or WikiText.
//!
//! Each text row is a document, tokenized independently with a local 257-token
//! byte vocabulary and one EOS. Windows overlap one token and never join rows.
//! The producer prepares the next document while the local trainer uses the
//! current one. No checkpoint/tokenizer download or full-corpus collection occurs.
// With `fastrace`, tracing wraps each traced future and the layout of `main`
// nests past the default limit of 128. The avoidable layers are tracked in
// https://github.com/Wireless4024/clumsy-tensor/issues/62.
#![recursion_limit = "256"]

use anyhow::{
    Context,
    Result,
    anyhow,
    ensure,
};
use clumsy_data_loader::Dataset;
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    AdamWOptions,
    DType,
    Device,
    MasterWeights,
    MomentPolicy,
    Rng,
    StepSchedules,
    Tensor,
    VarBuilder,
    VarStore,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_transformer::{
    decoder::KvFormat,
    smollm::smollm3::{
        Config,
        Model,
    },
    training::{
        CausalLmPreparer,
        PreparationConfig,
        PreparedSequence,
        Truncation,
    },
};
use std::{
    ops::Range,
    path::PathBuf,
    sync::{
        Arc,
        Mutex,
    },
    thread::ThreadId,
    time::Instant,
};
use tokenizers::{
    AddedToken,
    Tokenizer,
    models::bpe::{
        BPE,
        Vocab,
    },
    pre_tokenizers::byte_level::ByteLevel,
};

const EOS: u32 = 256;
const VOCABULARY: usize = 257;
const ROW_LIMIT: usize = 10_000;
const EVAL_SEQUENCES: usize = 2;
const LEARNING_RATE: f32 = 0.01;

struct Options {
    train: PathBuf,
    validation: PathBuf,
    steps: usize,
    context: usize,
    prefetch: usize,
    seed: u64,
    prepare_only: bool,
}
impl Options {
    fn parse() -> Result<Option<Self>> {
        let arguments = std::env::args().skip(1).collect::<Vec<_>>();
        if arguments.is_empty() || arguments.iter().any(|arg| arg == "--help" || arg == "-h") {
            println!(
                "usage: wikitext_train <train.txt|jsonl|parquet> <validation.txt|jsonl|parquet> [--steps N] [--context N] [--prefetch N] [--seed N] [--prepare-only]\n\nDefaults: 8 updates, context 32, 2 prefetched sequences, seed 42, CPU.\nSelect an optional native device with CLUMSY_DEVICE and its Cargo features.\nParquet input needs the parquet feature. Text/JSONL text records need no model files.\nEach row is an independent byte-tokenized document with EOS; windows overlap one token.\nAt most 10000 records are examined per pass. Train and validation must be separate files."
            );
            return Ok(None);
        }
        ensure!(
            arguments.len() >= 2,
            "both train and validation paths are required; use --help"
        );
        let mut options = Self {
            train: PathBuf::from(&arguments[0]),
            validation: PathBuf::from(&arguments[1]),
            steps: 8,
            context: 32,
            prefetch: 2,
            seed: 42,
            prepare_only: false,
        };
        let mut rest = arguments[2..].iter();
        while let Some(option) = rest.next() {
            match option.as_str() {
                "--prepare-only" => options.prepare_only = true,
                "--steps" => options.steps = rest.next().context("--steps needs a value")?.parse()?,
                "--context" => options.context = rest.next().context("--context needs a value")?.parse()?,
                "--prefetch" => options.prefetch = rest.next().context("--prefetch needs a value")?.parse()?,
                "--seed" => options.seed = rest.next().context("--seed needs a value")?.parse()?,
                _ => anyhow::bail!("unknown option {option:?}"),
            }
        }
        ensure!(
            (1..=1000).contains(&options.steps),
            "--steps must be between 1 and 1000"
        );
        ensure!(
            (2..=256).contains(&options.context),
            "--context must be between 2 and 256"
        );
        ensure!(
            (1..=64).contains(&options.prefetch),
            "--prefetch must be between 1 and 64"
        );
        ensure!(
            std::fs::canonicalize(&options.train)? != std::fs::canonicalize(&options.validation)?,
            "train and validation must be separate files"
        );
        Ok(Some(options))
    }
    fn preparation(&self) -> PreparationConfig {
        PreparationConfig {
            max_length: self.context,
            vocab_size: VOCABULARY,
            eos_token_id: Some(EOS),
            truncation: Truncation::Error,
        }
    }
}

/// No merges or training corpus are needed: every UTF-8 byte is representable.
/// Sorting the byte alphabet makes token IDs stable across hash-map seeds.
fn byte_tokenizer() -> Result<Tokenizer> {
    let mut alphabet = ByteLevel::alphabet().into_iter().collect::<Vec<_>>();
    alphabet.sort_unstable();
    ensure!(alphabet.len() == 256, "unexpected byte alphabet size");
    let mut vocabulary = alphabet
        .into_iter()
        .enumerate()
        .map(|(index, character)| (character.to_string(), index as u32))
        .collect::<Vocab>();
    vocabulary.insert("<|endoftext|>".into(), EOS);
    let model = BPE::builder()
        .vocab_and_merges(vocabulary, Vec::new())
        .cache_capacity(0)
        .build()
        .map_err(|error| anyhow!("{error}"))?;
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(ByteLevel::new(false, false, false)));
    tokenizer.add_special_tokens(&[AddedToken::from("<|endoftext|>", true)]);
    ensure!(
        tokenizer.get_vocab_size(true) == VOCABULARY,
        "unexpected tokenizer vocabulary size"
    );
    Ok(tokenizer)
}

struct PreparationTrace {
    trainer: ThreadId,
    intervals: Vec<Range<Instant>>,
}
type Trace = Arc<Mutex<PreparationTrace>>;

async fn dataset(path: &PathBuf, options: &Options, trace: Option<Trace>) -> Result<Dataset<PreparedSequence>> {
    let preparer = CausalLmPreparer::new(byte_tokenizer()?, options.preparation())?;
    // Opening again starts a fresh deterministic pass for every evaluation.
    let source = Dataset::load(path).await?.take(ROW_LIMIT);
    source
        .map_rayon(2, move |record| {
            ensure!(
                record.as_text().is_some(),
                "this example trains plain text records; use CausalLmPreparer::from_chat for conversations"
            );
            let started = Instant::now();
            let windows = preparer.prepare(record)?;
            let ended = Instant::now();
            if let Some(trace) = &trace {
                let mut trace = trace.lock().map_err(|_| anyhow!("preparation trace is poisoned"))?;
                ensure!(
                    std::thread::current().id() != trace.trainer,
                    "tokenization ran on the trainer thread"
                );
                trace.intervals.push(started..ended);
            }
            Ok(windows)
        })?
        .prefetch(1)?
        .flat_map(Ok)
        .prefetch(options.prefetch)
}

fn model_config(context: usize) -> Result<Config> {
    Config::from_json(serde_json::json!({
        "model_type": "smollm3",
        "hidden_size": 32,
        "intermediate_size": 64,
        "hidden_act": "silu",
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": VOCABULARY,
        "max_position_embeddings": context,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000.0,
        "tie_word_embeddings": true,
        "eos_token_id": EOS,
    }))
}
async fn scalar(value: &Tensor) -> Result<f32> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .as_slice::<f32>()?[0])
}
async fn evaluate(model: &Model, path: &PathBuf, options: &Options) -> Result<f64> {
    let mut dataset = dataset(path, options, None).await?.take(EVAL_SEQUENCES);
    let mut sum = 0.;
    let mut targets = 0;
    let mut sequences = 0;
    while let Some(sequence) = dataset.next().await {
        let sequence = sequence?;
        let loss = clumsy_nn::no_grad(model.sft_loss(&sequence.input_ids, &sequence.labels)).await?;
        let value = scalar(&loss).await?;
        ensure!(value.is_finite(), "evaluation loss is not finite");
        sum += f64::from(value) * sequence.supervised_tokens() as f64;
        targets += sequence.supervised_tokens();
        sequences += 1;
    }
    ensure!(
        sequences == EVAL_SEQUENCES,
        "{} has fewer than {EVAL_SEQUENCES} training windows in its first {ROW_LIMIT} records",
        path.display()
    );
    Ok(sum / targets as f64)
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let Some(options) = Options::parse()? else {
        return Ok(());
    };
    if options.prepare_only {
        for (name, path, count) in [
            ("train", &options.train, options.steps),
            ("validation", &options.validation, EVAL_SEQUENCES),
        ] {
            let mut data = dataset(path, &options, None).await?.take(count);
            let mut sequences = 0;
            let mut targets = 0;
            while let Some(sequence) = data.next().await {
                let sequence = sequence?;
                sequence.validate(&options.preparation())?;
                sequences += 1;
                targets += sequence.supervised_tokens();
            }
            ensure!(
                sequences == count,
                "{name} has fewer than {count} windows in its first {ROW_LIMIT} records"
            );
            println!("WIKITEXT_PREPARED split={name} sequences={sequences} targets={targets}");
        }
        return Ok(());
    }
    let device = Device::from_env()?;
    let store = VarStore::for_training()?;
    let variables = VarBuilder::from_store(store.clone(), DType::BF16, device.clone()).with_rng(Rng::new(options.seed));
    let model = Model::from_variables(model_config(options.context)?, variables)
        .await?
        .with_kv_format(KvFormat::Bf16);
    let parameters = store.parameters();
    let parameter_count = parameters
        .iter()
        .map(|parameter| parameter.variable().tensor().numel())
        .sum::<usize>();
    let mut optimizer = AdamW::new_with_options(
        parameters.clone(),
        AdamWConfig {
            learning_rate: LEARNING_RATE,
            weight_decay: 0.,
            ..Default::default()
        },
        StepSchedules::default(),
        AdamWOptions {
            moments: MomentPolicy::Dense,
            master_weights: MasterWeights::Working,
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    let train_before = evaluate(&model, &options.train, &options).await?;
    let validation_before = evaluate(&model, &options.validation, &options).await?;
    let initial_embedding = to_le_bytes(&store.get("model.embed_tokens.weight")?).await?;
    let trace = Arc::new(Mutex::new(PreparationTrace {
        trainer: std::thread::current().id(),
        intervals: Vec::new(),
    }));
    let mut data = dataset(&options.train, &options, Some(Arc::clone(&trace)))
        .await?
        .take(options.steps);
    let mut training_intervals = Vec::with_capacity(options.steps);
    let mut completed = 0;
    let mut total_targets = 0;
    let mut weighted_loss = 0.;
    while let Some(sequence) = data.next().await {
        let sequence = sequence?;
        let started = Instant::now();
        let loss = model.sft_loss(&sequence.input_ids, &sequence.labels).await?;
        let value = scalar(&loss).await?;
        ensure!(value.is_finite(), "step {} has nonfinite loss", completed + 1);
        let gradients = backward(&loss, None, BackwardMode::Detached).await?;
        drop(loss);
        let mut nonzero_gradient = false;
        for parameter in &parameters {
            let gradient = gradients
                .get(parameter.variable().tensor())?
                .with_context(|| format!("missing gradient for {}", parameter.name()))?;
            let gradient = gradient
                .detach()
                .to_device(&Device::Cpu)
                .await?
                .to_dtype(DType::F32)
                .await?;
            for &value in gradient.as_slice::<f32>()?.iter() {
                ensure!(value.is_finite(), "nonfinite gradient for {}", parameter.name());
                nonzero_gradient |= value != 0.;
            }
        }
        ensure!(nonzero_gradient, "all gradients were zero");
        let updated = optimizer.step(&gradients).await?;
        ensure!(
            updated == parameters.len(),
            "optimizer did not update every canonical parameter"
        );
        device.synchronize().await?;
        let ended = Instant::now();
        training_intervals.push(started..ended);
        completed += 1;
        ensure!(
            optimizer.step_count()? == completed as u64,
            "optimizer step count mismatch"
        );
        total_targets += sequence.supervised_tokens();
        weighted_loss += f64::from(value) * sequence.supervised_tokens() as f64;
        println!(
            "WIKITEXT_STEP step={completed} tokens={} targets={} loss={value:.6} updated={updated} seconds={:.6}",
            sequence.input_ids.len(),
            sequence.supervised_tokens(),
            ended.duration_since(started).as_secs_f64()
        );
    }
    drop(data);
    ensure!(
        completed == options.steps,
        "training data supplied only {completed} windows within {ROW_LIMIT} records"
    );
    let final_embedding = to_le_bytes(&store.get("model.embed_tokens.weight")?).await?;
    ensure!(
        initial_embedding != final_embedding,
        "the embedding parameter did not change"
    );
    let train_after = evaluate(&model, &options.train, &options).await?;
    let validation_after = evaluate(&model, &options.validation, &options).await?;
    let trace = trace.lock().map_err(|_| anyhow!("preparation trace is poisoned"))?;
    let overlapping_preparations = trace
        .intervals
        .iter()
        .filter(|preparation| {
            training_intervals
                .iter()
                .any(|training| preparation.start < training.end && training.start < preparation.end)
        })
        .count();
    println!(
        "{}",
        serde_json::json!({
            "architecture": "smollm3", "parameters": parameter_count, "device": format!("{device:?}"),
            "steps": completed, "context": options.context, "targets": total_targets,
            "prepared_documents": trace.intervals.len(), "preparations_overlapping_training": overlapping_preparations,
            "document_parallelism": 2, "document_prefetch": 1, "sequence_prefetch": options.prefetch,
            "train_before": train_before, "train_after": train_after,
            "validation_before": validation_before, "validation_after": validation_after,
            "online_train_loss": weighted_loss / total_targets as f64,
            "embedding_changed": true, "optimizer_steps": optimizer.step_count()?,
        })
    );
    if overlapping_preparations == 0 {
        eprintln!(
            "No preparation interval overlapped training in this run; buffer capacity and thread separation alone do not establish measured overlap."
        );
    }
    println!("WIKITEXT_TRAIN_PASS steps={completed}");
    Ok(())
}
