//! Shared tokenization, target coverage and teacher-forced scoring for model probes.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Tensor,
    U24,
};
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_transformer::{
    AutoTransformerModel,
    Logits,
    TransformerModel,
    decoder::{
        CacheState,
        DecoderConfig,
        KvFormat,
        LaneInput,
        ReplayStats,
        TokenDecoder,
        TokenModel,
    },
};
use serde::Serialize;
use std::{
    path::Path,
    time::Instant,
};
use tokenizers::Tokenizer;

pub struct Corpus {
    pub rows: usize,
    pub available: usize,
    pub tokens: Vec<U24>,
}
pub fn corpus(directory: &Path, dataset: &str, max_targets: usize) -> Result<Corpus> {
    let tokenizer = Tokenizer::from_file(directory.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
    tokenize_corpus(tokenizer, Path::new(dataset), max_targets)
}
pub fn tokenize_corpus(mut tokenizer: Tokenizer, dataset: &Path, max_targets: usize) -> Result<Corpus> {
    tokenizer.with_truncation(None).map_err(|e| anyhow::anyhow!("{e}"))?;
    tokenizer.with_padding(None);
    let mut text = String::new();
    let mut rows = 0;
    for row in clumsy_data_loader::parquet::TextReader::open(dataset)? {
        if rows > 0 {
            text.push_str("\n\n");
        }
        text.push_str(&row?);
        rows += 1;
    }
    let encoding = tokenizer.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?;
    let available = encoding.len();
    let selected = if max_targets == 0 {
        available
    } else {
        available.min(max_targets.saturating_add(1))
    };
    let tokens = encoding.get_ids()[..selected]
        .iter()
        .map(|&id| U24::checked(id).context("token exceeds U24 capacity"))
        .collect::<Result<Vec<_>>>()?;
    Ok(Corpus {
        rows,
        available,
        tokens,
    })
}

#[derive(Debug, Serialize)]
pub struct Window {
    pub start: usize,
    pub end: usize,
    pub score_start: usize,
}

// Each target after the first corpus token is scored exactly once. Overlap
// supplies context only; positions restart at zero in every independent window.
pub fn windows(tokens: usize, context: usize, stride: usize) -> Result<Vec<Window>> {
    ensure!(
        tokens >= 2 && context >= 2 && stride > 0 && stride < context,
        "need tokens/context >= 2 and 0 < stride < context"
    );
    let mut result = Vec::new();
    let mut scored = 1;
    for start in (0..tokens - 1).step_by(stride) {
        let end = tokens.min(start.saturating_add(context));
        result.push(Window {
            start,
            end,
            score_start: scored,
        });
        scored = end;
        if end == tokens {
            break;
        }
    }
    Ok(result)
}

// Score on the logits' owner and transfer only the reduced loss. F64 scoring
// does not change the model's BF16 activation/FP32 attention policy.
pub async fn nll(logits: &Tensor, targets: &[U24]) -> Result<f64> {
    let targets = Tensor::from_slice_on(targets, &[targets.len()], &logits.device().to_owned()).await?;
    let total = cross_entropy(&logits.to_dtype(DType::F64).await?, &targets, -1, Reduction::Sum)
        .await?
        .to_device(&Device::Cpu)
        .await?;
    let total = total.as_slice::<f64>()?[0];
    ensure!(total.is_finite(), "nonfinite NLL");
    Ok(total)
}

#[derive(Serialize)]
pub struct Evaluation {
    pub lanes: u32,
    pub targets: usize,
    pub nll_sum: f64,
    pub mean_nll: f64,
    pub ppl: f64,
    pub seconds: f64,
    pub window_nll: Vec<f64>,
    pub kv_format: KvFormat,
    pub cache_bytes: u64,
    pub graph_captures: u64,
    pub graph_replays: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference: Option<Comparison>,
}

#[derive(Serialize)]
pub struct Comparison {
    pub ppl: f64,
    pub mean_kl_ref_to_candidate_nats: f64,
}

// Subtract the row maxima before taking differences. Work in f64 over the
// full vocabulary; only this scored chunk of BF16 logits is needed on host.
pub fn kl_sum(reference: &[clumsy_nn::BF16], candidate: &[clumsy_nn::BF16], vocab: usize) -> Result<f64> {
    ensure!(
        vocab > 0 && reference.len() == candidate.len() && reference.len().is_multiple_of(vocab),
        "incompatible KL rows"
    );
    let mut total = 0.;
    for (p, q) in reference.chunks_exact(vocab).zip(candidate.chunks_exact(vocab)) {
        let max = |row: &[clumsy_nn::BF16]| {
            row.iter()
                .map(|v| f64::from(v.to_f32()))
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let (mp, mq) = (max(p), max(q));
        let (mut zp, mut zq, mut weighted) = (0., 0., 0.);
        for (p, q) in p.iter().zip(q) {
            let (p, q) = (f64::from(p.to_f32()) - mp, f64::from(q.to_f32()) - mq);
            let weight = p.exp();
            zp += weight;
            zq += q.exp();
            weighted += weight * (p - q);
        }
        total += weighted / zp + (zq / zp).ln();
    }
    ensure!(total.is_finite(), "nonfinite KL divergence");
    Ok(total)
}

trait ScoringDecoder {
    fn clear(&mut self) -> Result<()>;
    fn cache_bytes(&self) -> Result<u64>;
    fn replay_stats(&mut self) -> Result<ReplayStats>;
    async fn append(&mut self, inputs: &[LaneInput<'_>], logits: Logits) -> Result<Tensor>;
}
impl<M: TokenModel> ScoringDecoder for TokenDecoder<'_, M> {
    fn clear(&mut self) -> Result<()> {
        TokenDecoder::clear(self);
        Ok(())
    }
    fn cache_bytes(&self) -> Result<u64> {
        Ok(self.usage().allocated_bytes)
    }
    fn replay_stats(&mut self) -> Result<ReplayStats> {
        Ok(self.cache().replay_stats())
    }
    async fn append(&mut self, inputs: &[LaneInput<'_>], logits: Logits) -> Result<Tensor> {
        self.append_with(inputs, logits).await
    }
}
impl ScoringDecoder for AutoTransformerModel {
    fn clear(&mut self) -> Result<()> {
        AutoTransformerModel::clear(self)
    }
    fn cache_bytes(&self) -> Result<u64> {
        Ok(self.cache_usage()?.allocated_bytes)
    }
    fn replay_stats(&mut self) -> Result<ReplayStats> {
        Ok(self.session(0)?.replay_stats())
    }
    async fn append(&mut self, inputs: &[LaneInput<'_>], logits: Logits) -> Result<Tensor> {
        AutoTransformerModel::append(self, inputs, logits).await
    }
}

// The concrete-model and Auto examples share scoring, not loading/lane allocation.
#[allow(dead_code)]
pub async fn evaluate<M: TokenModel>(
    model: &M,
    tokens: &[U24],
    windows: &[Window],
    context: usize,
    chunk: usize,
    label: &str,
    kv_format: KvFormat,
    bos: Option<U24>,
) -> Result<Evaluation> {
    let started = Instant::now();
    let vocab = model.vocab_size();
    let mut decoder = TokenDecoder::new(
        model,
        DecoderConfig {
            max_seq_len: u32::try_from(context)?,
            ..Default::default()
        },
    )
    .await?;
    score(
        &mut decoder,
        vocab,
        tokens,
        windows,
        chunk,
        label,
        kv_format,
        bos,
        1,
        started,
        None,
    )
    .await
}

#[allow(dead_code)]
pub async fn evaluate_auto(
    model: &mut AutoTransformerModel,
    tokens: &[U24],
    windows: &[Window],
    context: usize,
    chunk: usize,
    label: &str,
    kv_format: KvFormat,
    bos: Option<U24>,
    lanes: u32,
) -> Result<Evaluation> {
    ensure!(
        model.lane_config()?.max_seq_len as usize >= context,
        "evaluation context exceeds loaded lanes"
    );
    ensure!(
        lanes > 0 && lanes <= model.lane_config()?.lane_count,
        "evaluation lanes exceed loaded lanes"
    );
    let vocab = model.vocab_size();
    score(
        model,
        vocab,
        tokens,
        windows,
        chunk,
        label,
        kv_format,
        bos,
        lanes,
        Instant::now(),
        None,
    )
    .await
}

/// Both models receive exactly the same window resets, unscored BOS and inputs.
#[allow(dead_code)] // The concrete-model probe also includes this shared scoring module.
pub async fn score_source(
    model: &mut AutoTransformerModel,
    reference: Option<&mut AutoTransformerModel>,
    tokens: &[U24],
    windows: &[Window],
    chunk: usize,
    kv_format: KvFormat,
    bos: Option<U24>,
) -> Result<Evaluation> {
    let vocab = model.vocab_size();
    score(
        model,
        vocab,
        tokens,
        windows,
        chunk,
        "candidate",
        kv_format,
        bos,
        1,
        Instant::now(),
        reference,
    )
    .await
}

async fn score(
    decoder: &mut impl ScoringDecoder,
    vocab: usize,
    tokens: &[U24],
    windows: &[Window],
    chunk: usize,
    label: &str,
    kv_format: KvFormat,
    bos: Option<U24>,
    lanes: u32,
    started: Instant,
    mut reference: Option<&mut AutoTransformerModel>,
) -> Result<Evaluation> {
    ensure!(chunk > 0, "zero scoring chunk size");
    let cache_bytes = decoder.cache_bytes()?;
    let before = decoder.replay_stats()?;
    let mut total = 0f64;
    let mut targets = 0;
    let (mut ref_nll, mut divergence) = (0., 0.);
    let mut window_nll = Vec::new();
    for group in windows.chunks(lanes as usize) {
        decoder.clear()?;
        if let Some(r) = reference.as_deref_mut() {
            ScoringDecoder::clear(r)?;
        }
        // Independent Gemma contexts need BOS even when corpus tokenization
        // omits special tokens. It supplies context, not an additional target.
        if let Some(bos) = bos {
            let tokens = [bos];
            let inputs = (0..group.len())
                .map(|lane| LaneInput {
                    lane: lane as u32,
                    tokens: &tokens,
                })
                .collect::<Vec<_>>();
            decoder.append(&inputs, Logits::Last).await?;
            if let Some(r) = reference.as_deref_mut() {
                r.append(&inputs, Logits::Last).await?;
            }
        }
        // The token before score_start predicts the first new target. Earlier
        // tokens populate only their lane's cache. Keep each window's prefix and
        // scoring chunks unchanged when packing unequal histories into one call.
        let mut positions = group.iter().map(|window| window.start).collect::<Vec<_>>();
        let mut losses = vec![0f64; group.len()];
        loop {
            let mut spans = Vec::new();
            for (lane, (window, &start)) in group.iter().zip(&positions).enumerate() {
                if start < window.end - 1 {
                    let end = if start < window.score_start - 1 {
                        window.score_start - 1
                    } else {
                        start.saturating_add(chunk).min(window.end - 1)
                    };
                    spans.push((lane, start, end));
                }
            }
            if spans.is_empty() {
                break;
            }
            let scoring = spans
                .iter()
                .any(|&(lane, start, _)| start >= group[lane].score_start - 1);
            let inputs = spans
                .iter()
                .map(|&(lane, start, end)| LaneInput {
                    lane: lane as u32,
                    tokens: &tokens[start..end],
                })
                .collect::<Vec<_>>();
            let request = if scoring { Logits::All } else { Logits::Last };
            let logits = decoder.append(&inputs, request).await?;
            let control = if let Some(r) = reference.as_deref_mut() {
                Some(r.append(&inputs, request).await?)
            } else {
                None
            };
            let rows = if scoring {
                spans.iter().map(|&(_, start, end)| end - start).sum()
            } else {
                spans.len()
            };
            ensure!(
                logits.dtype() == DType::BF16 && logits.layout().dims().eq([rows, vocab]),
                "expected BF16 token logits"
            );
            let mut offset = 0;
            for (lane, start, end) in spans {
                if start >= group[lane].score_start - 1 {
                    let candidate = logits.narrow(0, offset, end - start)?;
                    let labels = &tokens[start + 1..end + 1];
                    losses[lane] += nll(&candidate, labels).await?;
                    if let Some(control) = &control {
                        ensure!(
                            control.dtype() == DType::BF16 && control.layout().dims().eq([rows, vocab]),
                            "incompatible reference logits"
                        );
                        let control = control.narrow(0, offset, end - start)?;
                        ref_nll += nll(&control, labels).await?;
                        let p = control.to_device(&Device::Cpu).await?;
                        let q = candidate.to_device(&Device::Cpu).await?;
                        divergence += kl_sum(&p.as_slice()?, &q.as_slice()?, vocab)?;
                    }
                    targets += end - start;
                }
                offset += if scoring { end - start } else { 1 };
                positions[lane] = end;
            }
        }
        total += losses.iter().sum::<f64>();
        window_nll.extend(losses);
        eprintln!(
            "PPL {label} window={}/{} targets={targets} mean_nll={:.8}",
            window_nll.len(),
            windows.len(),
            total / targets as f64
        );
    }
    ensure!(targets == tokens.len() - 1, "target coverage mismatch");
    let mean_nll = total / targets as f64;
    let ppl = mean_nll.exp();
    ensure!(ppl.is_finite(), "nonfinite perplexity");
    let reference = reference.map(|_| Comparison {
        ppl: (ref_nll / targets as f64).exp(),
        mean_kl_ref_to_candidate_nats: divergence / targets as f64,
    });
    ensure!(
        reference
            .as_ref()
            .is_none_or(|r| r.ppl.is_finite() && r.mean_kl_ref_to_candidate_nats.is_finite()),
        "nonfinite reference comparison"
    );
    let replay = decoder.replay_stats()?;
    Ok(Evaluation {
        lanes,
        targets,
        nll_sum: total,
        mean_nll,
        ppl,
        seconds: started.elapsed().as_secs_f64(),
        window_nll,
        kv_format,
        cache_bytes,
        graph_captures: replay.captures - before.captures,
        graph_replays: replay.replays - before.replays,
        reference,
    })
}
