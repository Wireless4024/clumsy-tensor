//! Distribution-level comparisons of model logits against saved reference logits.
//! Every test binary that includes `support` compiles this module; only the
//! reference comparisons use it.
#![allow(dead_code)]

use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Tensor,
};
use clumsy_transformer::U24;
use std::fmt;

/// Perplexity of the reference tokens under `[.., positions, vocab]` logits,
/// accumulated over the steps of one schedule. Positions without a next token
/// in the reference, or whose next token lies outside the vocabulary, are skipped.
#[derive(Default)]
pub struct Perplexity {
    nll: f64,
    predictions: usize,
}
impl Perplexity {
    pub async fn add(&mut self, logits: &Tensor, next: &[Option<U24>]) -> Result<()> {
        let logits = host(logits).await?;
        let vocab = *logits.shape().last().unwrap();
        let rows = logits.numel() / vocab;
        ensure!(rows == next.len(), "{rows} logit rows for {} predictions", next.len());
        let values = logits.as_slice::<f32>()?;
        for (row, token) in values.chunks_exact(vocab).zip(next) {
            let Some(token) = token.map(|t| t.get() as usize).filter(|&t| t < vocab) else {
                continue;
            };
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let log_sum = row.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln() + max;
            self.nll += log_sum - row[token] as f64;
            self.predictions += 1;
        }
        Ok(())
    }
    pub fn value(&self) -> f64 {
        (self.nll / self.predictions as f64).exp()
    }
    pub fn predictions(&self) -> usize {
        self.predictions
    }
}

/// Kullback-Leibler divergence `KL(reference || actual)`, in nats, between the
/// token distributions two `[.., positions, vocab]` logits tensors define, kept
/// per position in the order the rows were added. Uniform rounding drift gives
/// every position a similar small value; a damaged position stands out as a
/// maximum far above the median even when the mean, and the perplexity, barely
/// move. The top-token agreement counts only positions where the reference's most
/// likely token leads its runner-up by [`Divergence::MARGIN`], so ties broken by
/// rounding are not disagreements.
#[derive(Default)]
pub struct Divergence {
    positions: Vec<f64>,
    decided: usize,
    agreements: usize,
}
impl Divergence {
    /// Reference log-probability lead of the top token over the runner-up below
    /// which a different top token in `actual` is a rounding tie, not a disagreement.
    pub const MARGIN: f64 = 0.1;
    pub async fn add(&mut self, reference: &Tensor, actual: &Tensor) -> Result<()> {
        let reference = host(reference).await?;
        let actual = host(actual).await?;
        let vocab = *reference.shape().last().unwrap();
        ensure!(
            vocab >= 2 && vocab == *actual.shape().last().unwrap() && reference.numel() == actual.numel(),
            "logits shapes {:?} and {:?} do not define matching token distributions",
            reference.shape(),
            actual.shape()
        );
        let expected = reference.as_slice::<f32>()?;
        let observed = actual.as_slice::<f32>()?;
        for (r, a) in expected.chunks_exact(vocab).zip(observed.chunks_exact(vocab)) {
            let position = self.positions.len();
            let (lr, la) = (log_softmax(r), log_softmax(a));
            ensure!(
                lr.iter().chain(la.iter()).all(|v| v.is_finite()),
                "position {position}: non-finite log-probabilities"
            );
            // Rounding can leave a divergence a hair below zero; it is zero.
            let kl: f64 = lr.iter().zip(&la).map(|(&p, &q)| p.exp() * (p - q)).sum();
            self.positions.push(kl.max(0.));
            let (top, runner_up) = top_two(&lr);
            if lr[top] - lr[runner_up] >= Self::MARGIN {
                self.decided += 1;
                self.agreements += usize::from(top_two(&la).0 == top);
            }
        }
        Ok(())
    }
    pub fn report(&self) -> Report {
        let positions = self.positions.len();
        let mut sorted = self.positions.clone();
        sorted.sort_by(f64::total_cmp);
        let percentile = |q: f64| {
            sorted
                .get(((q * positions as f64).ceil() as usize).saturating_sub(1))
                .copied()
                .unwrap_or(0.)
        };
        let (max_position, max) = self
            .positions
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, 0.));
        Report {
            positions,
            mean: if positions == 0 {
                0.
            } else {
                self.positions.iter().sum::<f64>() / positions as f64
            },
            median: percentile(0.5),
            p99: percentile(0.99),
            max,
            max_position,
            decided: self.decided,
            agreements: self.agreements,
        }
    }
}
/// Summary of a [`Divergence`] series. Percentiles are nearest-rank: the median of
/// an even count is the lower middle value, and `p99` of fewer than a hundred
/// positions is the maximum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    pub positions: usize,
    pub mean: f64,
    pub median: f64,
    pub p99: f64,
    pub max: f64,
    /// Index of the row with the largest divergence, in the order the rows were added.
    pub max_position: usize,
    /// Positions where the reference's top token leads by [`Divergence::MARGIN`].
    pub decided: usize,
    /// Decided positions whose top token `actual` reproduces.
    pub agreements: usize,
}
impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "positions={} mean={:.3e} median={:.3e} p99={:.3e} max={:.3e} at position {} top1={}/{} decided",
            self.positions,
            self.mean,
            self.median,
            self.p99,
            self.max,
            self.max_position,
            self.agreements,
            self.decided
        )
    }
}

async fn host(tensor: &Tensor) -> Result<Tensor> {
    tensor.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await
}
fn log_softmax(row: &[f32]) -> Vec<f64> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let log_sum = row.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln() + max;
    row.iter().map(|&v| v as f64 - log_sum).collect()
}
/// Indices of the largest and second-largest values; `values` has at least two.
fn top_two(values: &[f64]) -> (usize, usize) {
    let (mut top, mut runner_up) = if values[0] >= values[1] { (0, 1) } else { (1, 0) };
    for (index, &value) in values.iter().enumerate().skip(2) {
        if value > values[top] {
            runner_up = top;
            top = index;
        } else if value > values[runner_up] {
            runner_up = index;
        }
    }
    (top, runner_up)
}
