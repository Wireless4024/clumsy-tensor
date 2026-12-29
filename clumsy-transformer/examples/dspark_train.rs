//! Fine-tune a DSpark draft model on text its target reads.
//!
//! The frozen Qwen3.5 target runs each passage once; the draft model learns to
//! score the token the target chooses after every position from the target's
//! hidden states. Prints the held-out agreement before and after, and writes
//! the trained draft model and a few held-out prompts as token IDs.
//!
//! The target is a checkpoint directory or, with the `ggml` feature, a GGUF
//! file; the draft model learns from that target's own hidden states and choices.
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
    MasterWeights,
    MomentPolicy,
    StepSchedules,
    Tensor,
    U24,
    VarBuilder,
    VarStore,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
};
use clumsy_transformer::{
    Logits,
    decoder::KvFormat,
    dspark::training::{
        Agreement,
        Sequence,
        Trainer,
    },
    qwen::qwen3_5::{
        ForwardPoint,
        Model,
    },
};
use std::{
    collections::BTreeMap,
    path::Path,
    time::Instant,
};
use tokenizers::Tokenizer;

/// Positions before the first anchor of a passage.
const CONTEXT: usize = 16;
/// Held-out prompts written for a generation check, and their length.
const PROMPTS: usize = 8;
const PROMPT: usize = 64;

fn setting<T: std::str::FromStr>(name: &str, default: T) -> Result<T> {
    match std::env::var(name) {
        Ok(value) => value.parse().ok().with_context(|| format!("invalid {name}")),
        Err(_) => Ok(default),
    }
}
/// The first `count` rows of `path` that hold at least `length` tokens, cut to `length`.
fn passages(tokenizer: &Tokenizer, path: &str, count: usize, length: usize) -> Result<Vec<Vec<u32>>> {
    let mut passages = Vec::with_capacity(count);
    for row in clumsy_data_loader::parquet::TextReader::open(path)? {
        let encoding = tokenizer
            .encode(row?, false)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        if encoding.len() >= length {
            passages.push(encoding.get_ids()[..length].to_vec());
            if passages.len() == count {
                break;
            }
        }
    }
    ensure!(
        passages.len() == count,
        "{path}: {} of {count} passages of {length} tokens",
        passages.len()
    );
    Ok(passages)
}
/// The frozen target with the BF16 histories an observed forward needs.
async fn target(path: &str, device: Device) -> Result<Model> {
    let (config, archive) = clumsy_transformer::open_archive::<clumsy_transformer::qwen::qwen3_5::Config>(path).await?;
    let model = Model::from_archive(config, archive, device, u64::MAX, None).await?;
    model.with_kv_format(KvFormat::Bf16)
}
/// One forward of the target over `tokens`: its tapped layer outputs, token
/// embeddings and the token it chooses after every position.
async fn capture(model: &Model, taps: &[usize], tokens: &[u32]) -> Result<Sequence> {
    let ids = tokens
        .iter()
        .map(|&id| U24::checked(id).context("token ID exceeds U24"))
        .collect::<Result<Vec<_>>>()?;
    let mut outputs = vec![None; taps.len()];
    let mut embeddings = None;
    let mut session = model.session(tokens.len())?;
    let logits = session
        .forward_with_observed(&ids, Logits::All, |point, tensor| {
            if point == ForwardPoint::Embedding {
                embeddings = Some(tensor.clone());
            } else if let ForwardPoint::LayerOutput(layer) = point
                && let Some(index) = taps.iter().position(|&tap| tap == layer)
            {
                outputs[index] = Some(tensor.clone());
            }
        })
        .await?;
    let choices = extreme_index(&logits, 1, Extremum::Max, true)?
        .to_device(&Device::Cpu)
        .await?;
    Ok(Sequence {
        tokens: tokens.to_vec(),
        choices: choices.as_slice::<u32>()?.to_vec(),
        taps: outputs
            .into_iter()
            .collect::<Option<Vec<Tensor>>>()
            .context("the target reported no output for a tapped layer")?,
        embeddings: embeddings.context("the target reported no embeddings")?,
    })
}
async fn number(tensor: &Tensor) -> Result<f64> {
    let host = tensor
        .detach()
        .to_dtype(DType::F32)
        .await?
        .to_device(&Device::Cpu)
        .await?;
    Ok(f64::from(host.as_slice::<f32>()?[0]))
}
/// Mean loss and agreement over a block at every `stride` positions of each passage.
async fn evaluate(
    model: &Model,
    trainer: &Trainer,
    mask: &Tensor,
    passages: &[Vec<u32>],
    stride: usize,
) -> Result<(f64, Agreement)> {
    let block = trainer.config().block_size;
    let (mut loss, mut total) = (0., Agreement::default());
    for tokens in passages {
        let sequence = capture(model, &trainer.config().taps(), tokens).await?;
        let anchors = (CONTEXT..=tokens.len() - block).step_by(stride).collect::<Vec<_>>();
        if let Some((value, agreement)) = clumsy_nn::no_grad(trainer.loss(&sequence, mask, &anchors)).await? {
            loss += number(&value).await? * agreement.rows as f64;
            total.rows += agreement.rows;
            total.agreed += agreement.agreed;
            total.blocks += agreement.blocks;
            total.leading += agreement.leading;
        }
    }
    Ok((loss / total.rows.max(1) as f64, total))
}
fn report(phase: &str, loss: f64, agreement: Agreement) {
    println!(
        "DSPARK_TRAIN {phase} loss={loss:.4} row_agreement={:.4} kept_per_block={:.3} rows={} blocks={}",
        agreement.agreed as f64 / agreement.rows.max(1) as f64,
        agreement.leading as f64 / agreement.blocks.max(1) as f64,
        agreement.rows,
        agreement.blocks
    );
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: dspark_train <target-directory-or-gguf> <draft-model-directory> <train.parquet> <held-out.parquet> <output-directory>";
    let target_path = args.next().context(usage)?;
    let draft = args.next().context(usage)?;
    let train_path = args.next().context(usage)?;
    let held_out_path = args.next().context(usage)?;
    let output = args.next().context(usage)?;
    ensure!(args.next().is_none(), "{usage}");
    let steps: usize = setting("DSPARK_STEPS", 200)?;
    let length: usize = setting("DSPARK_SEQUENCE", 128)?;
    let anchors: usize = setting("DSPARK_ANCHORS", 8)?;
    let held_out_count: usize = setting("DSPARK_HELD_OUT", 32)?;
    let learning_rate: f32 = setting("DSPARK_LR", 1e-5)?;
    let device = Device::from_env()?;

    let tokenizer = clumsy_transformer::PretrainedSource::resolve(&target_path, Default::default())
        .await?
        .load_text_tokenizer()
        .await?;
    let train = passages(&tokenizer, &train_path, steps, length)?;
    let held_out = passages(&tokenizer, &held_out_path, held_out_count, length)?;
    drop(tokenizer);
    let output = Path::new(&output);
    std::fs::create_dir_all(output)?;
    let prompts = held_out
        .iter()
        .take(PROMPTS)
        .enumerate()
        .map(|(index, tokens)| (format!("wiki{index}"), tokens[..PROMPT.min(length)].to_vec()))
        .collect::<BTreeMap<_, _>>();
    std::fs::write(output.join("prompts.json"), serde_json::to_vec(&prompts)?)?;

    let model = target(&target_path, device.clone()).await?;
    let trainer = Trainer::load(&draft, device.clone()).await?;
    let config = trainer.config().clone();
    let (taps, block) = (config.taps(), config.block_size);
    ensure!(
        length >= CONTEXT + block,
        "passages are shorter than one block and its context"
    );
    let mask = {
        let mut embedding = None;
        model
            .session(1)?
            .forward_observed(&[U24::new(config.mask_token_id)], |name, tensor| {
                if name == ForwardPoint::Embedding {
                    embedding = Some(tensor.clone());
                }
            })
            .await?;
        embedding.context("the target reported no embeddings")?
    };
    let parameters = trainer.parameters();
    let elements = parameters
        .iter()
        .map(|parameter| parameter.variable().tensor().numel())
        .sum::<usize>();
    println!(
        "DSPARK_TRAIN start device={device:?} parameters={elements} steps={steps} sequence={length} anchors={anchors} \
         learning_rate={learning_rate}"
    );
    let mut optimizer = AdamW::new_with_options(
        parameters,
        AdamWConfig {
            learning_rate,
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

    let stride = block;
    let (loss, agreement) = evaluate(&model, &trainer, &mask, &held_out, stride).await?;
    report("held_out_before", loss, agreement);

    let started = Instant::now();
    let span = length - block - CONTEXT + 1;
    let (mut running, mut seen, mut state) = (0., Agreement::default(), 0x9e37_79b9_7f4a_7c15u64);
    for (step, tokens) in train.iter().enumerate() {
        let sequence = capture(&model, &taps, tokens).await?;
        let mut chosen = (0..anchors)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                CONTEXT + (state >> 33) as usize % span
            })
            .collect::<Vec<_>>();
        chosen.sort_unstable();
        chosen.dedup();
        let Some((loss, agreement)) = trainer.loss(&sequence, &mask, &chosen).await? else {
            continue;
        };
        running += number(&loss).await?;
        seen.rows += agreement.rows;
        seen.agreed += agreement.agreed;
        seen.blocks += 1;
        let gradients = backward(&loss, None, BackwardMode::Detached).await?;
        drop(loss);
        optimizer.step(&gradients).await?;
        if (step + 1) % 20 == 0 || step + 1 == steps {
            println!(
                "DSPARK_TRAIN step={} loss={:.4} row_agreement={:.4} seconds={:.1}",
                step + 1,
                running / seen.blocks.max(1) as f64,
                seen.agreed as f64 / seen.rows.max(1) as f64,
                started.elapsed().as_secs_f64()
            );
            (running, seen) = (0., Agreement::default());
        }
    }
    let (loss, agreement) = evaluate(&model, &trainer, &mask, &held_out, stride).await?;
    report("held_out_after", loss, agreement);
    trainer.save(output).await?;
    println!("DSPARK_TRAIN saved={}", output.display());
    Ok(())
}
