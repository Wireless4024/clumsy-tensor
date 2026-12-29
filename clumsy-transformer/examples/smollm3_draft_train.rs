//! Frozen-target WikiText pilot: learn to propose the token *after* the pending token.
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
    Linear,
    MasterWeights,
    Module,
    MomentPolicy,
    Rng,
    SourceArchive,
    StepSchedules,
    Tensor,
    U24,
    VarBuilder,
    VarStore,
    linear_b,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
};
use clumsy_tensor::operation::shape;
use clumsy_transformer::{
    Logits,
    decoder::{
        DecoderConfig,
        KvFormat,
        LaneInput,
        TokenDecoder,
    },
    dspark::training::{
        Sequence,
        Trainer,
    },
    smollm::smollm3::{
        ForwardPoint,
        Model,
    },
};
use std::path::Path;
use tokenizers::Tokenizer;

const PROMPT: usize = 32;
const GENERATED: usize = 16;
const TAP: usize = 17;
const DS_BLOCK: usize = 2;

fn passages(path: &str, tokenizer: &Tokenizer, n: usize, len: usize) -> Result<Vec<Vec<u32>>> {
    let mut out = Vec::new();
    for row in clumsy_data_loader::parquet::TextReader::open(path)? {
        let enc = tokenizer.encode(row?, false).map_err(anyhow::Error::msg)?;
        if enc.len() >= len {
            out.push(enc.get_ids()[..len].to_vec());
            if out.len() == n {
                break;
            }
        }
    }
    ensure!(out.len() == n, "not enough WikiText passages");
    Ok(out)
}

/// Read complete token windows from every train shard in round-robin order.
/// A short row or the tail of a long row continues into the next row of the same shard.
fn training_windows<'a>(
    source: &Path,
    tokenizer: &'a Tokenizer,
    window: usize,
) -> Result<impl Iterator<Item = Result<Vec<u32>>> + 'a> {
    let mut paths = Vec::new();
    if source.is_file() {
        paths.push(source.to_path_buf());
    } else {
        for entry in std::fs::read_dir(source)? {
            let path = entry?.path();
            if path
                .file_name()
                .and_then(|x| x.to_str())
                .is_some_and(|x| x.starts_with("train-") && x.ends_with(".parquet"))
            {
                paths.push(path);
            }
        }
        paths.sort();
    }
    ensure!(!paths.is_empty(), "no train shards in {}", source.display());
    let mut shards = std::collections::VecDeque::new();
    for path in paths {
        let rows = clumsy_data_loader::parquet::TextReader::open(path)?;
        shards.push_back((rows, std::collections::VecDeque::new()));
    }
    Ok(std::iter::from_fn(move || {
        while let Some((mut rows, mut tokens)) = shards.pop_front() {
            while tokens.len() < window {
                match rows.next() {
                    Some(Ok(mut row)) => {
                        if !row.ends_with('\n') {
                            row.push('\n');
                        }
                        match tokenizer.encode(row, false) {
                            Ok(enc) => tokens.extend(enc.get_ids().iter().copied()),
                            Err(e) => return Some(Err(anyhow::Error::msg(e))),
                        }
                    }
                    Some(Err(e)) => return Some(Err(e)),
                    None => break,
                }
            }
            if tokens.len() >= window {
                let window = tokens.drain(..window).collect();
                shards.push_back((rows, tokens));
                return Some(Ok(window));
            }
        }
        None
    }))
}

struct Trace {
    seq: Sequence,
    hidden: Tensor,
    teacher_logits: Option<Tensor>,
}

/// Keep the actual greedy step's logits and hidden rows together, rather than
/// relabel a held-out continuation by forwarding it again as one big prefill.
async fn capture(model: &Model, prompt: &[u32], generate: usize, keep_prefill_logits: bool) -> Result<Trace> {
    ensure!(
        !keep_prefill_logits || generate == 0,
        "soft targets require one training prefill"
    );
    let mut decoder = TokenDecoder::new(
        model,
        DecoderConfig {
            max_seq_len: (prompt.len() + generate) as u32,
            ..Default::default()
        },
    )
    .await?;
    let mut tokens = prompt.to_vec();
    let mut choices = Vec::new();
    let mut teacher_logits = None;
    let (mut emb, mut hidden, mut taps) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..=generate {
        let start = if i == 0 { 0 } else { tokens.len() - 1 };
        let ids = tokens[start..].iter().copied().map(U24::new).collect::<Vec<_>>();
        let logits = decoder
            .append_with_observed(
                &[LaneInput { lane: 0, tokens: &ids }],
                Logits::All,
                |point, t| match point {
                    ForwardPoint::Embedding => emb.push(t.detach()),
                    ForwardPoint::FinalNorm => hidden.push(t.detach()),
                    ForwardPoint::LayerOutput(TAP) => taps.push(t.detach()),
                    _ => (),
                },
            )
            .await?;
        let top = extreme_index(&logits, 1, Extremum::Max, true)?
            .to_device(&Device::Cpu)
            .await?;
        if keep_prefill_logits {
            teacher_logits = Some(logits.detach());
        }
        choices.extend_from_slice(&top.as_slice::<u32>()?);
        if i < generate {
            tokens.push(*choices.last().context("no next token")?);
        }
    }
    async fn rows(v: Vec<Tensor>) -> Result<Tensor> {
        shape::cat(&v, 0).await
    }
    Ok(Trace {
        hidden: rows(hidden).await?,
        teacher_logits,
        seq: Sequence {
            tokens,
            choices,
            embeddings: rows(emb).await?,
            taps: vec![rows(taps).await?],
        },
    })
}

/// A one-step MTP head. The target supplies both final hidden rows and its
/// frozen, tied output projection. The head alone learns a joint projection.
struct Head {
    fc: Linear,
    norm: clumsy_nn::RmsNorm,
    vocab: Tensor,
}
impl Head {
    async fn scores(&self, tr: &Trace, first: usize, n: usize) -> Result<Tensor> {
        let hidden = tr.hidden.narrow(0, first - 1, n)?;
        let embedded = tr.seq.embeddings.narrow(0, first, n)?;
        let input = shape::cat(&[&hidden, &embedded], 1).await?;
        let prediction = self.norm.forward_single(&self.fc.forward_single(&input).await?).await?;
        prediction.matmul(&self.vocab, None).await
    }
    async fn accepted(&self, held: &[Trace]) -> Result<(usize, usize)> {
        let mut hits = 0;
        for tr in held {
            let top = extreme_index(&self.scores(tr, PROMPT, GENERATED).await?, 1, Extremum::Max, true)?
                .to_device(&Device::Cpu)
                .await?;
            hits += top
                .as_slice::<u32>()?
                .iter()
                .zip(&tr.seq.choices[PROMPT..])
                .filter(|(x, y)| x == y)
                .count();
        }
        Ok((hits, held.len() * GENERATED))
    }
}

fn report(head: &str, phase: &str, (kept, total): (usize, usize)) {
    println!(
        "{head} {phase} accepted={kept} proposed={total} acceptance={:.4}%",
        100. * kept as f64 / total as f64
    );
}

async fn ds_accepted(trainer: &Trainer, held: &[Trace], mask: &Tensor) -> Result<(usize, usize)> {
    let anchors = (PROMPT..PROMPT + GENERATED).step_by(DS_BLOCK).collect::<Vec<_>>();
    let mut kept = 0;
    let mut in_vocab = 0;
    for tr in held {
        ensure!(
            tr.seq.tokens[PROMPT..] == tr.seq.choices[PROMPT - 1..tr.seq.choices.len() - 1],
            "evaluation must follow the target's greedy trajectory"
        );
        if let Some((_, a)) = clumsy_nn::no_grad(trainer.loss(&tr.seq, mask, &anchors)).await? {
            kept += a.leading;
            in_vocab += a.rows;
        }
    }
    let total = held.len() * anchors.len() * DS_BLOCK;
    println!("DSpark target_choices_in_shortlist={in_vocab}/{total}");
    Ok((kept, total))
}

/// A small randomly initialized DSpark. Its query embedding comes from the
/// target, so the residual width must match even though the FFN can be narrow.
async fn seed_dspark(dir: &Path, width: usize, vocab: usize, mask: u32, train: &[Vec<u32>]) -> Result<()> {
    let mut counts = std::collections::BTreeMap::<u32, usize>::new();
    for &id in train.iter().flatten() {
        *counts.entry(id).or_default() += 1;
    }
    let mut ids = counts.into_iter().collect::<Vec<_>>();
    ids.sort_by_key(|&(id, n)| (std::cmp::Reverse(n), id));
    ids.truncate(2048);
    ids.sort_by_key(|&(id, _)| id);
    let shortlist = ids.len();
    let offsets = ids
        .iter()
        .enumerate()
        .map(|(i, &(id, _))| i64::from(id) - i as i64)
        .collect::<Vec<_>>();
    std::fs::create_dir_all(dir)?;
    let config = serde_json::json!({"speculators_model_type":"dspark","aux_hidden_state_layer_ids":[TAP+1],
        "block_size":DS_BLOCK,"draft_vocab_size":shortlist,"mask_token_id":mask,"markov_rank":8,"markov_head_type":"vanilla",
        "sample_from_anchor":true,"target_hidden_size":width,"transformer_layer_config":{"model_type":"qwen3",
        "vocab_size":vocab,"hidden_size":width,"intermediate_size":256,"num_hidden_layers":1,
        "num_attention_heads":4,"num_key_value_heads":1,"head_dim":64,"max_position_embeddings":128,
        "rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":10000.0,"partial_rotary_factor":1.0},
        "hidden_act":"silu","layer_types":["sliding_attention"],"sliding_window":64}});
    let store = VarStore::new();
    let b = VarBuilder::from_store(store.clone(), DType::BF16, Device::Cpu).with_rng(Rng::new(913));
    for (name, rows, cols) in [
        ("fc", width, width),
        ("lm_head", shortlist, width),
        ("markov_head.markov_w1", vocab, 8),
        ("markov_head.markov_w2", shortlist, 8),
        ("layers.0.self_attn.q_proj", 256, width),
        ("layers.0.self_attn.k_proj", 64, width),
        ("layers.0.self_attn.v_proj", 64, width),
        ("layers.0.self_attn.o_proj", width, 256),
        ("layers.0.mlp.gate_proj", 256, width),
        ("layers.0.mlp.up_proj", 256, width),
        ("layers.0.mlp.down_proj", width, 256),
    ] {
        b.pp(name)
            .get(
                &[rows, cols],
                "weight",
                clumsy_nn::Init::Normal {
                    mean: 0.,
                    std: 1. / (cols as f64).sqrt(),
                }
                .into(),
            )
            .await?;
    }
    for (name, len) in [
        ("hidden_norm", width),
        ("norm", width),
        ("layers.0.input_layernorm", width),
        ("layers.0.post_attention_layernorm", width),
        ("layers.0.self_attn.q_norm", 64),
        ("layers.0.self_attn.k_norm", 64),
    ] {
        clumsy_nn::rms_norm(len, 1e-6, b.pp(name)).await?;
    }
    store.insert_constant(
        "d2t",
        Tensor::from_slice_on(&offsets, &[shortlist], &Device::Cpu).await?,
    )?;
    store.save(dir.join("model.safetensors")).await?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    Ok(())
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [
        mode,
        model_path,
        train_dir,
        val_path,
        output,
        steps,
        cases,
        arm,
        window,
        policy,
    ] = args.as_slice()
    else {
        anyhow::bail!(
            "mtp|mtp-kl|dspark MODEL TRAIN_FILE_OR_DIR VALIDATION.parquet OUTPUT STEPS_OR_SECONDSs PROMPTS fresh|repeat WINDOW dense|dense-nomaster|bnb8"
        )
    };
    let (steps, duration) = if let Some(seconds) = steps.strip_suffix('s') {
        let seconds: u64 = seconds.parse()?;
        ensure!(seconds > 0, "zero training duration");
        (usize::MAX, Some(std::time::Duration::from_secs(seconds)))
    } else {
        (steps.parse::<usize>()?, None)
    };
    let training_steps =
        |start: std::time::Instant| (0..steps).take_while(move |_| duration.is_none_or(|d| start.elapsed() < d));
    let cases = cases.parse::<usize>()?;
    let window = window.parse::<usize>()?;
    ensure!(steps > 0 && cases > 0, "empty experiment");
    ensure!(window >= 2 && u32::try_from(window).is_ok(), "invalid window");
    if mode == "dspark" {
        ensure!(
            (16..=128).contains(&window),
            "window incompatible with DSpark anchors/seed positions"
        );
    }
    let options = match policy.as_str() {
        "dense" => AdamWOptions {
            moments: MomentPolicy::Dense,
            master_weights: MasterWeights::Working,
        },
        "dense-nomaster" => AdamWOptions {
            moments: MomentPolicy::Dense,
            master_weights: MasterWeights::Parameter,
        },
        "bnb8" => AdamWOptions {
            moments: MomentPolicy::Bnb8 { min_elements: 0 },
            master_weights: MasterWeights::Parameter,
        },
        _ => anyhow::bail!("expected dense, dense-nomaster or bnb8"),
    };
    let output = Path::new(output);
    std::fs::create_dir_all(output)?;
    let device = Device::from_env()?;
    let tokenizer =
        Tokenizer::from_bytes(clumsy_nn::Sidecar::Tokenizer.bytes(Path::new(model_path).join("tokenizer.json"))?)
            .map_err(anyhow::Error::msg)?;
    let mut windows = training_windows(Path::new(train_dir), &tokenizer, window)?;
    let warm = windows.by_ref().take(200.min(steps)).collect::<Result<Vec<_>>>()?;
    ensure!(warm.len() == 200.min(steps), "not enough training data");
    let train: Box<dyn Iterator<Item = Result<Vec<u32>>> + '_> = match arm.as_str() {
        "fresh" => Box::new(warm.iter().cloned().map(Ok).chain(windows)),
        "repeat" => Box::new(warm.iter().cycle().cloned().map(Ok)),
        _ => anyhow::bail!("expected fresh or repeat"),
    };
    let mut train = train;
    let valid = passages(val_path, &tokenizer, cases, PROMPT)?;
    let mut archive = SourceArchive::open(model_path).await?;
    let table = archive.load_tensor("model.embed_tokens.weight", &device).await?;
    let model = Model::load(model_path, device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16);
    let mut held = Vec::new();
    for prompt in valid {
        held.push(capture(&model, &prompt, GENERATED, false).await?);
    }
    let width = model.config().decoder.hidden_size;
    let store = VarStore::for_training()?;
    let vb = VarBuilder::from_store(store.clone(), DType::BF16, device.clone()).with_rng(Rng::new(417));
    let opt = async |params| {
        let optimizer = AdamW::new_with_options(
            params,
            AdamWConfig {
                learning_rate: 0.001_f32,
                weight_decay: 0.,
                ..Default::default()
            },
            StepSchedules::default(),
            options,
            VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
        )
        .await?;
        let bytes = |t: &Tensor| t.numel() * t.dtype().size_in_bytes();
        let (mut moment_bytes, mut master_bytes) = (0, 0);
        for param in optimizer.parameters() {
            let name = param.name();
            if policy == "bnb8" {
                ensure!(optimizer.master_weight(name)?.is_none(), "{name} has a master weight");
                let m = optimizer.encoded_moments(name)?;
                moment_bytes += [&m.first, &m.second, &m.first_scale, &m.second_scale]
                    .into_iter()
                    .map(|t| bytes(t.as_tensor()))
                    .sum::<usize>();
            } else {
                let (m, v) = optimizer.moments(name)?;
                moment_bytes += bytes(m) + bytes(v);
                let master = optimizer.master_weight(name)?;
                ensure!(master.is_some() == (policy == "dense"), "unexpected master policy");
                master_bytes += master.map_or(0, bytes);
            }
        }
        println!("optimizer={policy} window={window} moment_bytes={moment_bytes} master_bytes={master_bytes}");
        Ok::<_, anyhow::Error>(optimizer)
    };
    if matches!(mode.as_str(), "mtp" | "mtp-kl") {
        let head = Head {
            fc: linear_b(2 * width, width, false, vb.pp("fc")).await?,
            norm: clumsy_nn::rms_norm(width, 1e-6, vb.pp("norm")).await?,
            vocab: table.transpose(-2, -1)?,
        };
        let mut optimizer = opt(store.parameters()).await?;
        report("MTP", "before", clumsy_nn::no_grad(head.accepted(&held)).await?);
        let start = std::time::Instant::now();
        let mut completed = 0;
        for i in training_steps(start) {
            let p = train.next().context("end of train split before requested steps")??;
            let tr = capture(&model, &p, 0, mode == "mtp-kl").await?;
            let n = p.len() - 1;
            let scores = head.scores(&tr, 1, n).await?.to_dtype(DType::F32).await?;
            let gradients = if let Some(teacher) = &tr.teacher_logits {
                // At T=1 the derivative of mean forward KL with respect to student
                // logits is (p_student - p_teacher) / rows. Row 0 has no MTP prediction.
                let target = teacher.narrow(0, 1, n)?.to_dtype(DType::F32).await?.softmax(1).await?;
                let prediction = scores.detach().softmax(1).await?;
                let seed = prediction.sub(&target).await?.mul_scalar(1.0f32 / n as f32).await?;
                backward(&scores, Some(&seed), BackwardMode::Detached).await?
            } else {
                let labels = Tensor::from_slice_on(&tr.seq.choices[1..], &[n], &device).await?;
                backward(
                    &cross_entropy(&scores, &labels, -1, Reduction::Mean).await?,
                    None,
                    BackwardMode::Detached,
                )
                .await?
            };
            optimizer.step(&gradients).await?;
            completed += 1;
            if duration.is_none() && i + 1 == 200 {
                report("MTP", "step200", clumsy_nn::no_grad(head.accepted(&held)).await?);
            }
        }
        device.synchronize().await?;
        println!(
            "MTP mode={mode} arm={arm} steps={completed} input_tokens={} elapsed_secs={:.2}",
            completed * window,
            start.elapsed().as_secs_f64()
        );
        report("MTP", "after", clumsy_nn::no_grad(head.accepted(&held)).await?);
        store.save(output.join("mtp.safetensors")).await?;
    } else if mode == "dspark" {
        seed_dspark(
            &output.join("seed"),
            width,
            model.config().embedding.vocab_size,
            model.config().decoder.eos_token_id,
            &warm,
        )
        .await?;
        let trainer = Trainer::load(output.join("seed"), device.clone()).await?;
        let config = trainer.config();
        ensure!(
            config.taps() == [TAP]
                && config.block_size == DS_BLOCK
                && config.transformer_layer_config.backbone.hidden_size == width,
            "incompatible DSpark seed"
        );
        let mask = table.narrow(0, config.mask_token_id as usize, 1)?;
        let mut optimizer = opt(trainer.parameters()).await?;
        report("DSpark", "before", ds_accepted(&trainer, &held, &mask).await?);
        let start = std::time::Instant::now();
        let mut updates = 0;
        let mut completed = 0;
        for i in training_steps(start) {
            let p = train.next().context("end of train split before requested steps")??;
            let tr = capture(&model, &p, 0, false).await?;
            let anchors: Vec<_> = (8 + (i % 6)..p.len() - 1).step_by(8).collect();
            if let Some((loss, _)) = trainer.loss(&tr.seq, &mask, &anchors).await? {
                let gradients = backward(&loss, None, BackwardMode::Detached).await?;
                optimizer
                    .step(&gradients)
                    .await
                    .with_context(|| format!("DSpark window {} after {updates} completed updates", i + 1))?;
                updates += 1;
            }
            completed += 1;
            if duration.is_none() && i + 1 == 200 {
                report("DSpark", "step200", ds_accepted(&trainer, &held, &mask).await?);
            }
        }
        device.synchronize().await?;
        println!(
            "DSpark arm={arm} steps={completed} updates={updates} input_tokens={} elapsed_secs={:.2}",
            completed * window,
            start.elapsed().as_secs_f64()
        );
        report("DSpark", "after", ds_accepted(&trainer, &held, &mask).await?);
        trainer.save(output.join("trained")).await?;
    } else {
        anyhow::bail!("unknown drafter {mode}")
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[clumsy_tensor::test]
    async fn mtp_pairs_previous_hidden_with_pending_embedding() -> Result<()> {
        let cpu = Device::Cpu;
        let vb = VarBuilder::from_store(VarStore::new(), DType::F32, cpu.clone());
        let head = Head {
            fc: linear_b(2, 1, false, vb.pp("fc").with_init(clumsy_nn::Init::Const(1f32.into()))).await?,
            norm: clumsy_nn::rms_norm(1, 1e-6, vb.pp("norm")).await?,
            vocab: Tensor::from_slice_on(&[1f32, -1.], &[1, 2], &cpu).await?,
        };
        let tr = Trace {
            hidden: Tensor::from_slice_on(&[8f32, -4., 20.], &[3, 1], &cpu).await?,
            teacher_logits: None,
            seq: Sequence {
                tokens: vec![0, 1, 0],
                choices: vec![1, 0, 1],
                embeddings: Tensor::from_slice_on(&[-12f32, 2., 1.], &[3, 1], &cpu).await?,
                taps: vec![],
            },
        };
        // Correctly aligned sums are 8 + 2 and -4 + 1; their signs select opposite tokens.
        let choices = extreme_index(&head.scores(&tr, 1, 2).await?, 1, Extremum::Max, true)?;
        assert_eq!(&*choices.as_slice::<u32>()?, &tr.seq.choices[1..]);
        Ok(())
    }
}
