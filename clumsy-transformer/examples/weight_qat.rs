//! Train selected Qwen3.5 GGUF decoder projections on text windows.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    DType,
    Device,
    GgufArchive,
    LoadMode,
    QatExport,
    SourceArchive,
    Tensor,
    U24,
    VarBuilder,
    VarStore,
    no_grad,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_transformer::{
    AutoTransformerModel as Model,
    Logits,
    ModelLoadOptions,
    PretrainedSource,
    causal_lm_loss,
};
use std::path::Path;

fn windows(path: &str, tokenizer: &tokenizers::Tokenizer, count: usize, width: usize) -> Result<Vec<Box<[U24]>>> {
    let mut result = Vec::new();
    for row in clumsy_data_loader::parquet::TextReader::open(path)? {
        let text = row?;
        let ids = tokenizer.encode(text, false).map_err(anyhow::Error::msg)?;
        if let Some(window) = ids.get_ids().get(..width) {
            result.push(
                window
                    .iter()
                    .map(|&id| U24::checked(id).context("token exceeds U24"))
                    .collect::<Result<_>>()?,
            );
            if result.len() == count {
                break;
            }
        }
    }
    ensure!(
        result.len() == count,
        "insufficient complete document windows in {path}"
    );
    Ok(result)
}

async fn score(label: &str, model: &Model, windows: &[Box<[U24]>], bytes: u64) -> Result<()> {
    let mut total = 0.0;
    let mut targets = 0;
    for tokens in windows {
        let logits = no_grad(model.forward(tokens, Logits::All)).await?;
        let loss = causal_lm_loss(&logits, tokens).await?.to_device(&Device::Cpu).await?;
        let value = loss.as_slice::<f32>()?[0];
        ensure!(value.is_finite(), "{label}: nonfinite validation loss");
        targets += tokens.len() - 1;
        total += f64::from(value) * (tokens.len() - 1) as f64;
    }
    let mean = total / targets as f64;
    println!(
        "{label}: targets={targets} mean_nll={mean:.6} ppl={:.6} bytes={bytes}",
        mean.exp()
    );
    Ok(())
}

async fn reload(path: &Path, device: &Device, inference: ModelLoadOptions) -> Result<Model> {
    Model::from_checkpoint(SourceArchive::open(path).await?, device.clone(), inference).await
}

enum Output {
    Native(QatExport),
    Gguf,
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (9..=11).contains(&args.len()),
        "usage: weight_qat MODEL.gguf TRAIN.parquet VALID.parquet NEW_OUTPUT_DIRECTORY PROJECTION_SCOPES full|trainable-only|gguf STEPS WINDOW VALID_WINDOWS [LEARNING_RATE [WINDOWS_PER_STEP]]"
    );
    let [gguf, train, valid, directory, names, mode, steps, width, validation]: &[String; 9] = args[..9].try_into()?;
    let learning_rate = args.get(9).map_or(Ok(5e-5f32), |s| s.parse())?;
    let windows_per_step = args.get(10).map_or(Ok(1usize), |s| s.parse())?;
    ensure!(windows_per_step > 0, "need at least one window per update");
    ensure!(
        learning_rate.is_finite() && learning_rate > 0.,
        "learning rate must be finite and positive"
    );
    let output = match mode.as_str() {
        "full" => Output::Native(QatExport::Full),
        "trainable-only" => Output::Native(QatExport::TrainableOnly),
        "gguf" => Output::Gguf,
        _ => anyhow::bail!("expected full, trainable-only, or gguf"),
    };
    let (steps, width, validation) = (
        steps.parse::<usize>()?,
        width.parse::<usize>()?,
        validation.parse::<usize>()?,
    );
    ensure!(
        steps > 0 && width >= 2 && validation > 0 && std::fs::canonicalize(train)? != std::fs::canonicalize(valid)?,
        "need separate train/validation splits and nonempty windows"
    );
    let device = Device::from_env()?;
    let source = PretrainedSource::resolve(gguf, Default::default()).await?;
    if matches!(output, Output::Gguf) {
        ensure!(
            source.prepare().await?.weight_files == 1,
            "gguf output requires a single-file GGUF base"
        );
    }
    let tokenizer = source.load_text_tokenizer().await?;
    let training = windows(
        train,
        &tokenizer,
        steps
            .checked_mul(windows_per_step)
            .context("too many training windows")?,
        width,
    )?;
    let held = windows(valid, &tokenizer, validation, width)?;
    let dir = Path::new(directory);
    std::fs::create_dir(dir).with_context(|| format!("create new output directory {}", dir.display()))?;
    tokenizer
        .save(dir.join("tokenizer.json"), false)
        .map_err(anyhow::Error::msg)?;
    let inference = ModelLoadOptions {
        lanes: Some(clumsy_transformer::decoder::DecoderConfig {
            lane_count: 1,
            max_seq_len: width.try_into()?,
            ..Default::default()
        }),
        ..Default::default()
    };
    let stock = source.load_model(device.clone(), inference.clone()).await?;
    score("stock", &stock, &held, std::fs::metadata(gguf)?.len()).await?;
    drop(stock);
    let model = PretrainedSource::resolve(gguf, Default::default())
        .await?
        .load_model(
            device.clone(),
            ModelLoadOptions {
                mode: LoadMode::Training,
                weight_qat: names.split(',').map(Box::from).collect(),
                ..Default::default()
            },
        )
        .await?;
    let params = model.parameters()?;
    let count = params.len();
    let mut optimizer = AdamW::new(
        params,
        AdamWConfig {
            learning_rate,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    // Each window scores the same number of targets, so their mean is the token mean.
    let seed = Tensor::from_slice_on(&[1.0f32 / windows_per_step as f32], &[], &device).await?;
    let mut gradients = clumsy_tensor::GradStore::new();
    for (step, batch) in training.chunks_exact(windows_per_step).enumerate() {
        gradients.reset();
        let mut total = 0.;
        for tokens in batch {
            let loss = causal_lm_loss(&model.forward(tokens, Logits::All).await?, tokens).await?;
            let value = loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
            ensure!(value.is_finite(), "nonfinite training loss");
            total += f64::from(value);
            gradients.accumulate(&loss, Some(&seed)).await?;
        }
        let updated = optimizer.step(&gradients).await?;
        ensure!(updated == count, "only {updated}/{count} parameters updated");
        println!(
            "step={} lr={learning_rate:e} targets={} training_nll={:.6} updated={count}",
            step + 1,
            (width - 1) * batch.len(),
            total / batch.len() as f64
        );
    }
    drop(gradients);
    drop(optimizer);
    let mode = match output {
        Output::Native(mode) => mode,
        Output::Gguf => QatExport::TrainableOnly,
    };
    let expected = to_le_bytes(&no_grad(model.forward(&held[0], Logits::All)).await?).await?;
    let path = dir.join("trained.safetensors");
    model
        .export(&path, clumsy_transformer::TransformerExport::Qat(mode))
        .await?;
    drop(model);
    let trained = match mode {
        QatExport::Full => reload(&path, &device, inference.clone()).await?,
        QatExport::TrainableOnly => {
            PretrainedSource::resolve(gguf, Default::default())
                .await?
                .load_model(
                    device.clone(),
                    ModelLoadOptions {
                        qat_replacements: Some(path.clone()),
                        ..inference.clone()
                    },
                )
                .await?
        }
    };
    ensure!(
        to_le_bytes(&trained.forward(&held[0], Logits::All).await?).await? == expected,
        "reloaded logits differ from the QAT forward"
    );
    if matches!(output, Output::Gguf) {
        drop(trained);
        let patched = dir.join("trained.gguf");
        GgufArchive::write_patched(Path::new(gguf), &path, &patched).await?;
        let plain = PretrainedSource::resolve(
            patched.to_str().context("invalid GGUF output path")?,
            Default::default(),
        )
        .await?
        .load_model(device, inference)
        .await?;
        score("trained GGUF", &plain, &held, std::fs::metadata(&patched)?.len()).await
    } else {
        score("trained", &trained, &held, std::fs::metadata(&path)?.len()).await
    }
}
