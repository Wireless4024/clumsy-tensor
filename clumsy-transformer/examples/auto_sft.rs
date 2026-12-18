//! AutoTransformerModel text training: 20 updates, 128 tokens, model-declared weights and BNB8 moments.
//! Inputs are separate train/validation text or Parquet files; no chat template or checkpoint export.
//! Requires GPU-resident training parameters; unsupported architectures are rejected by the loader.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    AdamWOptions,
    DType,
    Device,
    LoadMode,
    MasterWeights,
    MomentFormat,
    MomentPolicy,
    StepSchedules,
    U24,
    VarBuilder,
    VarStore,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_transformer::decoder::KvFormat;
use clumsy_transformer::{
    AutoTransformerModel,
    Logits,
    ModelLoadOptions,
    causal_lm_loss,
};
use std::{
    path::Path,
    time::Instant,
};
use tokenizers::Tokenizer;

const SEQUENCE: usize = 128;
const STEPS: usize = 20;
const EVAL_BATCHES: usize = 4;
const LEARNING_RATE: f32 = 1e-5;

fn tokens(tokenizer: &Tokenizer, path: &str, batches: usize) -> Result<Vec<U24>> {
    let text = if Path::new(path)
        .extension()
        .is_some_and(|extension| extension == "parquet")
    {
        #[cfg(feature = "parquet")]
        {
            let mut text = String::new();
            for row in clumsy_data_loader::parquet::TextReader::open(path)?.take(100) {
                text.push_str(&row?);
            }
            text
        }
        #[cfg(not(feature = "parquet"))]
        {
            anyhow::bail!("Parquet input requires the parquet feature");
        }
    } else {
        std::fs::read_to_string(path)?
    };
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    ensure!(
        encoding.len() >= batches * SEQUENCE,
        "{path}: need at least {} tokens, got {}",
        batches * SEQUENCE,
        encoding.len()
    );
    encoding.get_ids()[..batches * SEQUENCE]
        .iter()
        .map(|&id| U24::checked(id).with_context(|| format!("token ID {id} exceeds U24 capacity")))
        .collect()
}

async fn evaluate(model: &AutoTransformerModel, tokens: &[U24], phase: &str) -> Result<f64> {
    let mut sum = 0f64;
    for batch in tokens.as_chunks::<SEQUENCE>().0.iter().take(EVAL_BATCHES) {
        // No backward or update in evaluation; each forward graph is dropped here.
        let loss = causal_lm_loss(&model.forward(batch, Logits::All).await?, batch).await?;
        let value = loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
        ensure!(value.is_finite(), "{phase}: nonfinite loss {value}");
        sum += f64::from(value);
    }
    let mean = sum / EVAL_BATCHES as f64;
    eprintln!(
        "SFT_RUN {phase} loss={mean:.6} targets={}",
        EVAL_BATCHES * (SEQUENCE - 1)
    );
    Ok(mean)
}

#[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
fn report_vendor_gemm(owners: &[Device], phase: &str) -> Result<()> {
    for owner in owners {
        let vendor = match owner {
            #[cfg(feature = "cublaslt")]
            Device::Cuda(device) => Some(("cublaslt", device.vendor_gemm_stats())),
            #[cfg(feature = "hipblaslt")]
            Device::Hip(device) => Some(("hipblaslt", device.vendor_gemm_stats())),
            _ => None,
        };
        if let Some((backend, stats)) = vendor {
            ensure!(
                stats.executions > 0,
                "{backend} enabled but no vendor GEMM was executed"
            );
            eprintln!(
                "SFT_RUN {phase} backend={backend} executions={} cache_hits={} cached_plans={} workspace_bytes={}",
                stats.executions, stats.cache_hits, stats.cached_plans, stats.workspace_bytes
            );
        }
    }
    Ok(())
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let directory = args
        .next()
        .context("usage: auto_sft <model-directory> <train.txt|parquet> <validation.txt|parquet> [--prepare-only]")?;
    let train_path = args.next().context("missing training text")?;
    let validation_path = args.next().context("missing separate validation text")?;
    let prepare_only = match args.next().as_deref() {
        None => false,
        Some("--prepare-only") => true,
        Some(_) => anyhow::bail!("unexpected argument"),
    };
    ensure!(args.next().is_none(), "unexpected argument");
    ensure!(
        std::fs::canonicalize(&train_path)? != std::fs::canonicalize(&validation_path)?,
        "train and validation must be separate files"
    );
    let directory = Path::new(&directory);
    let mut tokenizer =
        Tokenizer::from_file(directory.join("tokenizer.json")).map_err(|error| anyhow::anyhow!("{error}"))?;
    tokenizer
        .with_truncation(None)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    tokenizer.with_padding(None);
    let train = tokens(&tokenizer, &train_path, STEPS)?;
    let validation = tokens(&tokenizer, &validation_path, EVAL_BATCHES)?;
    drop(tokenizer);
    eprintln!(
        "SFT_RUN data_ready batch=1 sequence={SEQUENCE} steps={STEPS} learning_rate={LEARNING_RATE} train_tokens={} validation_tokens={}",
        train.len(),
        validation.len()
    );
    if prepare_only {
        return Ok(());
    }
    let started = Instant::now();
    let placement = match std::env::var("CLUMSY_PLACEMENT") {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => String::new(),
        Err(error) => return Err(error).context("read CLUMSY_PLACEMENT"),
    };
    let model = AutoTransformerModel::load_with_options(
        directory,
        Device::from_env()?,
        ModelLoadOptions {
            mode: LoadMode::Training,
            placement,
            kv_format: Some(KvFormat::Bf16),
            ..Default::default()
        },
    )
    .await
    .context("load resident training parameters")?;
    for group in &model.placement().report()?.groups {
        eprintln!("SFT_RUN placement {} -> {}", group.id, group.compute);
    }
    let parameters = model.parameters()?;
    let optimizer_state = VarStore::new();
    let mut optimizers = Vec::new();
    let mut owners = Vec::new();
    for (index, (owner, partition)) in parameters.by_device().into_iter().enumerate() {
        ensure!(
            !matches!(owner, Device::Cpu),
            "this experiment requires GPU-resident parameters"
        );
        let options = AdamWOptions {
            moments: MomentPolicy::Bnb8 { min_elements: 0 },
            master_weights: MasterWeights::Parameter,
        };
        let optimizer = AdamW::new_with_options(
            partition.clone(),
            AdamWConfig {
                learning_rate: LEARNING_RATE,
                weight_decay: 0.,
                ..Default::default()
            },
            StepSchedules::default(),
            options,
            VarBuilder::from_store(optimizer_state.clone(), DType::F32, owner.clone())
                .pp(format!("optimizer.owner{index}")),
        )
        .await?;
        let mut weight_bytes = 0usize;
        let mut moment_bytes = 0usize;
        for parameter in &partition {
            let name = parameter.name();
            ensure!(
                matches!(parameter.variable().tensor().dtype(), DType::BF16 | DType::F32),
                "{name}: expected BF16 or F32"
            );
            ensure!(
                optimizer.master_weight(name)?.is_none(),
                "{name}: unexpected master weights"
            );
            ensure!(
                matches!(optimizer.moment_format(name)?, MomentFormat::Bnb8 { .. }),
                "{name}: expected BNB8"
            );
            let state = optimizer.encoded_moments(name)?;
            for tensor in [&state.first, &state.second, &state.first_scale, &state.second_scale] {
                ensure!(tensor.device().same_device(&owner.as_ref()), "{name}: nonlocal moments");
            }
            weight_bytes +=
                parameter.variable().tensor().numel() * parameter.variable().tensor().dtype().size_in_bytes();
            moment_bytes += state.first.numel()
                + state.second.numel()
                + 4 * (state.first_scale.numel() + state.second_scale.numel());
        }
        owner.synchronize().await?;
        eprintln!(
            "SFT_RUN owner={owner:?} parameters={} weight_bytes={weight_bytes} moment_bytes={moment_bytes} master_bytes=0",
            partition.len()
        );
        owners.push(owner);
        optimizers.push(optimizer);
    }
    eprintln!(
        "SFT_RUN model_loaded parameters={} seconds={:.3}",
        parameters.len(),
        started.elapsed().as_secs_f64()
    );
    let train_before = evaluate(&model, &train, "train_before").await?;
    let validation_before = evaluate(&model, &validation, "validation_before").await?;
    #[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
    report_vendor_gemm(&owners, "vendor_before_training")?;
    let training_started = Instant::now();
    let mut online_sum = 0f64;
    for (index, batch) in train.as_chunks::<SEQUENCE>().0.iter().enumerate() {
        let step = index + 1;
        let step_started = Instant::now();
        let loss = causal_lm_loss(&model.forward(batch, Logits::All).await?, batch).await?;
        let value = loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
        ensure!(value.is_finite(), "step {step}: nonfinite loss {value}");
        online_sum += f64::from(value);
        eprintln!("SFT_RUN backward_start step={step} loss={value:.6}");
        let gradients = backward(&loss, None, BackwardMode::Detached).await?;
        drop(loss);
        for parameter in &parameters {
            let tensor = parameter.variable().tensor();
            let gradient = gradients
                .get(tensor)?
                .with_context(|| format!("missing gradient for {}", parameter.name()))?;
            ensure!(
                gradient.dtype()
                    == tensor
                        .gradient_spec()
                        .context("missing parameter gradient contract")?
                        .dtype()
                    && gradient.device().same_device(&tensor.device()),
                "expected owner-local gradient with the declared dtype"
            );
        }
        eprintln!("SFT_RUN optimizer_start step={step}");
        let mut updated = 0;
        for optimizer in &mut optimizers {
            updated += optimizer.step(&gradients).await?;
            ensure!(optimizer.step_count()? == step as u64, "optimizer step count mismatch");
        }
        for owner in &owners {
            owner.synchronize().await?;
        }
        ensure!(updated == parameters.len(), "step {step}: incomplete update");
        eprintln!(
            "SFT_RUN step_complete step={step} loss={value:.6} updated={updated} seconds={:.3}",
            step_started.elapsed().as_secs_f64()
        );
    }
    let training_seconds = training_started.elapsed().as_secs_f64();
    let train_after = evaluate(&model, &train, "train_after").await?;
    let validation_after = evaluate(&model, &validation, "validation_after").await?;
    #[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
    report_vendor_gemm(&owners, "vendor_after_training")?;
    let stats = model.placement().stats()?;
    ensure!(stats.active_leases == 0, "unfinished placement leases");
    println!(
        "{}",
        serde_json::json!({
            "steps": STEPS, "sequence": SEQUENCE, "batch": 1, "learning_rate": LEARNING_RATE,
            "train_targets": STEPS * (SEQUENCE - 1), "validation_targets": EVAL_BATCHES * (SEQUENCE - 1),
            "train_before": train_before, "train_after": train_after,
            "validation_before": validation_before, "validation_after": validation_after,
            "online_train_mean": online_sum / STEPS as f64, "training_seconds": training_seconds,
            "total_seconds": started.elapsed().as_secs_f64(), "placement_transfer_bytes": stats.input_transfer_bytes,
            "owners": owners.len(), "parameter_tensors": parameters.len()
        })
    );
    Ok(())
}
