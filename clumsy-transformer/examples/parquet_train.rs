//! Batch-one CPU showcase: same training loop on a text or labeled PNG shard.
use anyhow::{
    Context,
    Result,
    anyhow,
    ensure,
};
use clumsy_data_loader::{
    Dataset,
    parquet::read_mapped,
    record::TrainingRecord,
};
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    DType,
    Device,
    LoadMode,
    VarBuilder,
    VarStore,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_transformer::{
    AutoTransformerModel,
    ModelLoadOptions,
    U24,
    image::{
        DecodeOptions,
        ImageRequestLimits,
        RgbImage,
    },
    training::{
        CausalLmPreparer,
        PreparationConfig,
        TrainingExample,
        Truncation,
    },
};
use std::path::Path;
use tokenizers::Tokenizer;

fn mnist(shard: &Path, prefix: Vec<U24>) -> Result<Dataset<TrainingExample>> {
    read_mapped(shard, &["image.bytes", "label"], 1, |row| {
        let digit = row.integer("label")?;
        ensure!((0..=9).contains(&digit), "invalid MNIST digit {digit}");
        Ok((row.bytes("image.bytes")?.to_vec(), digit.to_string()))
    })?
    .map_rayon(2, move |(bytes, answer)| {
        let image = RgbImage::decode(
            &bytes,
            DecodeOptions {
                max_dimension: 28,
                max_encoded_bytes: 8192,
                max_decoded_bytes: 4096,
            },
        )?;
        ensure!(image.size() == [28, 28], "expected a 28x28 MNIST digit");
        // Both tiny processors disable resize; 24x24 fits either patch/merge grid.
        let rgb = image::RgbImage::from_raw(28, 28, image.pixels().to_vec()).context("invalid RGB shape")?;
        let pixels = image::imageops::resize(&rgb, 24, 24, image::imageops::FilterType::Triangle).into_raw();
        Ok(TrainingExample::ImageAnswer {
            image: RgbImage::new([24, 24], pixels)?,
            prefix: prefix.clone(),
            prompt: "Which digit is shown? Answer: ".into(),
            answer,
        })
    })
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [kind, shard, checkpoint, count] = args.as_slice() else {
        anyhow::bail!("usage: parquet_train (mnist|wikitext) TRAIN.parquet CHECKPOINT STEPS")
    };
    let count: usize = count.parse()?;
    ensure!(count > 0, "STEPS must be positive");
    let checkpoint = Path::new(checkpoint);
    let shard = Path::new(shard);
    ensure!(
        matches!(kind.as_str(), "wikitext" | "mnist"),
        "expected mnist or wikitext"
    );
    let device = Device::Cpu;
    let model = AutoTransformerModel::load_with_options(
        checkpoint,
        device.clone(),
        ModelLoadOptions {
            mode: LoadMode::Training,
            images: (kind == "mnist").then(Default::default),
            ..Default::default()
        },
    )
    .await?;
    let tokenizer = Tokenizer::from_bytes(clumsy_nn::Sidecar::Tokenizer.bytes(checkpoint.join("tokenizer.json"))?)
        .map_err(|e| anyhow!("{e}"))?;
    let examples = if kind == "mnist" {
        let config: serde_json::Value = clumsy_nn::Sidecar::Config.json(checkpoint.join("config.json"))?;
        let bos: u32 = serde_json::from_value(config["text_config"]["bos_token_id"].clone())?;
        let mut prefix = vec![U24::checked(bos).context("invalid BOS token")?];
        prefix.extend(
            model
                .image_input()
                .context("missing visual component")?
                .placeholder_tokens(),
        );
        mnist(shard, prefix)?
    } else {
        read_mapped(shard, &["text"], 16, |row| {
            Ok(TrainingExample::Record(TrainingRecord::text(row.string("text")?)))
        })?
    };
    let limits = ImageRequestLimits {
        max_images: 1,
        max_patch_rows: 256,
        max_context_tokens: model.config().max_seq_len(),
        max_output_bytes: 2 << 20,
    };
    let prep = CausalLmPreparer::new(
        tokenizer,
        PreparationConfig {
            vocab_size: model.config().vocab_size(),
            max_length: limits.max_context_tokens,
            eos_token_id: None,
            truncation: Truncation::Error,
        },
    )?;
    let mut samples = prep.samples(examples, 2)?;
    let params = model.parameters()?;
    let mut opt = AdamW::new(
        params,
        AdamWConfig::default(),
        VarBuilder::from_store(VarStore::new(), DType::F32, device).pp("optimizer"),
    )
    .await?;
    for step in 1..=count {
        let sample = samples
            .next()
            .await
            .context("dataset ended before requested step count")??;
        let loss = sample.loss(&model, limits).await?;
        let value = loss.as_slice::<f32>()?[0];
        ensure!(value.is_finite(), "nonfinite loss");
        let updated = opt.step(&backward(&loss, None, BackwardMode::Detached).await?).await?;
        ensure!(updated > 0, "no parameter updates");
        println!(
            "{kind} step {step}: targets={}, loss={value:.6}, parameters stepped={updated}",
            sample.supervised_tokens()
        );
    }
    Ok(())
}
