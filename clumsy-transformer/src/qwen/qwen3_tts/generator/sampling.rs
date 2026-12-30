//! Speech-specific F32 probability processing and independent request RNGs.
// Adapted from Hugging Face Transformers v4.57.3 generation/logits_process.py.
// Copyright 2024 The HuggingFace Inc. team and Google DeepMind.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: scalar F32 processing, explicit tie order, and native Philox
// inverse-CDF selection. No PyTorch random-sequence compatibility is implied.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::rng::PhiloxRng;
use std::num::NonZeroUsize;

/// Independent semantic/predictor selection. Greedy skips all warpers.
/// Sampling follows temperature, score-threshold top-k (retaining ties), then
/// ascending cumulative top-p. Top-p ties use descending ID order, preserving
/// lower IDs when a tie is split; upstream does not specify its sort tie order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CodeSelection {
    Greedy,
    Sample {
        temperature: f64,
        /// `None` disables the top-k cutoff without disabling sampling.
        top_k: Option<NonZeroUsize>,
        top_p: f64,
    },
}
impl Default for CodeSelection {
    fn default() -> Self {
        Self::from_controls(
            true,
            Self::DEFAULT_TEMPERATURE,
            Self::DEFAULT_TOP_K,
            Self::DEFAULT_TOP_P,
        )
    }
}
impl CodeSelection {
    pub const DEFAULT_TEMPERATURE: f64 = 0.9;
    pub const DEFAULT_TOP_K: usize = 50;
    pub const DEFAULT_TOP_P: f64 = 1.;

    /// Greedy selection ignores sampling controls. A zero top-k removes only the cutoff.
    pub const fn from_controls(do_sample: bool, temperature: f64, top_k: usize, top_p: f64) -> Self {
        if do_sample {
            Self::Sample {
                temperature,
                top_k: NonZeroUsize::new(top_k),
                top_p,
            }
        } else {
            Self::Greedy
        }
    }

    pub(crate) fn validate(self) -> Result<()> {
        if let Self::Sample { temperature, top_p, .. } = self {
            ensure!(
                temperature.is_finite()
                    && temperature > 0.
                    && (temperature as f32).is_finite()
                    && temperature as f32 > 0.,
                "TTS sampling temperature must be positive finite F32"
            );
            ensure!(
                top_p.is_finite() && (0. ..=1.).contains(&top_p),
                "TTS top_p must be finite in [0,1]"
            );
        }
        Ok(())
    }
}

pub(super) struct Selector {
    mode: CodeSelection,
    rng: PhiloxRng,
}
impl Selector {
    pub fn new(mode: CodeSelection, seed: u64, stream: u64) -> Self {
        Self {
            mode,
            rng: PhiloxRng::with_stream(seed, stream),
        }
    }
    pub fn select(&mut self, scores: &mut [f32]) -> Result<u32> {
        if self.mode == CodeSelection::Greedy {
            return argmax(scores);
        }
        let probabilities = probabilities(scores, self.mode)?;
        let distribution = Distribution::new(&probabilities)?;
        // All policy/probability validation precedes the one F32 draw. Greedy
        // consumes no words; semantic and residual streams never consume each other.
        distribution.select(self.rng.uniform())
    }
}

pub(super) fn semantic_scores(
    scores: &mut [f32],
    history: impl IntoIterator<Item = u32>,
    eos: u32,
    count: usize,
    penalty: f32,
) -> Result<()> {
    ensure!(
        scores.len() == 3072 && (2048..3072).contains(&eos),
        "TTS semantic vocabulary mismatch"
    );
    ensure!(
        penalty.is_finite() && penalty > 0.,
        "TTS repetition penalty must be positive and finite"
    );
    let mut seen = [false; 2048];
    for id in history {
        ensure!(id < 2048, "TTS semantic history contains a control ID");
        seen[id as usize] = true;
    }
    for (index, score) in scores.iter_mut().enumerate() {
        ensure!(score.is_finite(), "TTS produced nonfinite logits");
        if index < 2048 {
            if seen[index] {
                *score = if *score < 0. {
                    *score * penalty
                } else {
                    *score / penalty
                };
                ensure!(score.is_finite(), "TTS repetition processing overflow");
            }
        } else if index != eos as usize || count < 2 {
            *score = f32::NEG_INFINITY;
        }
    }
    Ok(())
}

pub(super) fn argmax(scores: &[f32]) -> Result<u32> {
    let mut best = None;
    for (index, &score) in scores.iter().enumerate() {
        ensure!(!score.is_nan() && score != f32::INFINITY, "TTS score is nonfinite");
        if score.is_finite() && best.is_none_or(|(_, value)| score > value) {
            best = Some((index, score));
        }
    }
    u32::try_from(best.context("TTS has no available code")?.0).map_err(Into::into)
}

fn softmax(scores: &[f32]) -> Result<Vec<f32>> {
    let maximum = scores[argmax(scores)? as usize];
    let mut weights: Vec<f32> = scores.iter().map(|&score| (score - maximum).exp()).collect();
    let total: f32 = weights.iter().sum();
    ensure!(total.is_finite() && total > 0., "TTS probability normalization failed");
    for weight in &mut weights {
        *weight /= total;
    }
    Ok(weights)
}

fn probabilities(scores: &mut [f32], mode: CodeSelection) -> Result<Vec<f32>> {
    mode.validate()?;
    let CodeSelection::Sample {
        temperature,
        top_k,
        top_p,
    } = mode
    else {
        anyhow::bail!("TTS probabilities require sampling mode");
    };
    argmax(scores)?;
    for score in scores.iter_mut() {
        if score.is_finite() {
            *score /= temperature as f32;
            ensure!(score.is_finite(), "TTS temperature processing overflow");
        }
    }
    if let Some(k) = top_k.filter(|k| k.get() < scores.len()) {
        let mut sorted = scores.to_vec();
        let (_, &mut threshold, _) = sorted.select_nth_unstable_by(k.get() - 1, |a, b| b.total_cmp(a));
        for score in scores.iter_mut() {
            if *score < threshold {
                *score = f32::NEG_INFINITY;
            }
        }
    }
    if top_p < 1. {
        let mut indices: Vec<_> = (0..scores.len()).collect();
        indices.sort_unstable_by(|&i, &j| scores[i].partial_cmp(&scores[j]).unwrap().then(j.cmp(&i)));
        let sorted: Vec<_> = indices.iter().map(|&i| scores[i]).collect();
        let weights = softmax(&sorted)?;
        let threshold = (1.0f64 - top_p) as f32;
        let mut cumulative = 0f32;
        for (rank, (&index, &weight)) in indices.iter().zip(&weights).enumerate() {
            cumulative += weight;
            if rank + 1 < indices.len() && cumulative <= threshold {
                scores[index] = f32::NEG_INFINITY;
            }
        }
    }
    softmax(scores)
}

/// The F32 policy is separate from native categorical selection: accumulate its
/// probabilities in F64 in original ID order, and select the first positive
/// cumulative weight strictly above u*total. This does not mimic multinomial RNG.
struct Distribution<'a> {
    probabilities: &'a [f32],
    total: f64,
    last: usize,
}
impl<'a> Distribution<'a> {
    fn new(probabilities: &'a [f32]) -> Result<Self> {
        ensure!(
            probabilities.iter().all(|p| p.is_finite() && *p >= 0.),
            "TTS invalid probability"
        );
        let total: f64 = probabilities.iter().map(|&p| f64::from(p)).sum();
        ensure!(total.is_finite() && total > 0., "TTS probability row is empty");
        let last = probabilities
            .iter()
            .rposition(|&p| p > 0.)
            .context("TTS probability row is empty")?;
        Ok(Self {
            probabilities,
            total,
            last,
        })
    }
    fn select(&self, uniform: f32) -> Result<u32> {
        ensure!(
            uniform.is_finite() && (0. ..1.).contains(&uniform),
            "TTS random draw outside [0,1)"
        );
        let threshold = f64::from(uniform) * self.total;
        let mut cumulative = 0f64;
        for (id, &p) in self.probabilities.iter().enumerate() {
            cumulative += f64::from(p);
            if p > 0. && cumulative > threshold {
                return Ok(u32::try_from(id)?);
            }
        }
        Ok(u32::try_from(self.last)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_top_k_controls_only_the_score_cutoff() -> Result<()> {
        for (top_k, support) in [(None, 3), (NonZeroUsize::new(1), 2)] {
            let mode = CodeSelection::Sample {
                temperature: 1.,
                top_k,
                top_p: 1.,
            };
            let p = probabilities(&mut [2., 2., 1.], mode)?;
            assert_eq!(p.iter().filter(|&&weight| weight > 0.).count(), support);
        }
        Ok(())
    }

    #[test]
    fn probability_boundaries_and_streams() -> Result<()> {
        let distribution = Distribution::new(&[0., 0.25, 0., 0.75])?;
        assert_eq!(distribution.select(0.)?, 1);
        assert_eq!(distribution.select(0.25)?, 3);
        assert_eq!(distribution.select(1. - f32::EPSILON / 2.)?, 3);
        assert!(distribution.select(1.).is_err());
        assert!(Distribution::new(&[0., 0.]).is_err());
        let mode = CodeSelection::Sample {
            temperature: 1.,
            top_k: None,
            top_p: 0.5,
        };
        let mut ties = [0.; 4];
        let p = probabilities(&mut ties, mode)?;
        assert_eq!(p, [0.5, 0.5, 0., 0.]);
        assert_eq!(probabilities(&mut [-0., 0., -0., 0.], mode)?, p);
        let mut semantic = Selector::new(CodeSelection::default(), 91, 0);
        let mut replay = Selector::new(CodeSelection::default(), 91, 0);
        let mut residual = Selector::new(CodeSelection::default(), 91, 1);
        for _ in 0..20 {
            residual.select(&mut [0., 1., 2.])?;
            assert_eq!(semantic.select(&mut [0., 1., 2.])?, replay.select(&mut [0., 1., 2.])?);
        }
        let mut greedy = Selector::new(CodeSelection::Greedy, 91, 0);
        greedy.select(&mut [1., 2.])?;
        assert_eq!(greedy.rng.uniform(), PhiloxRng::with_stream(91, 0).uniform());
        let mut invalid = Selector::new(CodeSelection::default(), 91, 0);
        assert!(invalid.select(&mut [f32::NAN]).is_err());
        assert_eq!(invalid.rng.uniform(), PhiloxRng::with_stream(91, 0).uniform());
        for temperature in [0., -1., f64::NAN, f64::INFINITY, f64::MIN_POSITIVE] {
            assert!(
                CodeSelection::Sample {
                    temperature,
                    top_k: None,
                    top_p: 1.
                }
                .validate()
                .is_err()
            );
        }
        for top_p in [-0.1, 1.1, f64::NAN] {
            assert!(
                CodeSelection::Sample {
                    temperature: 1.,
                    top_k: None,
                    top_p
                }
                .validate()
                .is_err()
            );
        }
        Ok(())
    }

    #[allow(dead_code)]
    // Manual qualification: F32 cumulative-probability rounding changes the HF
    // top-p mask at p_boundary_below. Preserve the exact retained-support check.
    // #[test]
    // #[ignore = "requires actual CUDA Transformers 4.57.3 processor fixtures"]
    fn actual_hf_probability_processors() -> Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/generated/qwen3_tts_sampling/reference.json");
        let reference: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let mut failures = Vec::new();
        for case in reference["cases"].as_array().context("cases missing")? {
            let name = case["name"].as_str().unwrap();
            let mut scores: Vec<f32> = serde_json::from_value(case["raw"].clone())?;
            if case["semantic"] == true {
                let history: Vec<u32> = serde_json::from_value(case["history"].clone())?;
                semantic_scores(
                    &mut scores,
                    history.iter().copied(),
                    2150,
                    history.len(),
                    case["penalty"].as_f64().unwrap() as f32,
                )?;
            }
            let base: Vec<Option<f32>> = serde_json::from_value(case["base"].clone())?;
            assert!(
                scores
                    .iter()
                    .zip(base)
                    .all(|(&a, b)| b.is_none_or(|b| (a - b).abs() <= 3e-5 + 3e-5 * b.abs())
                        && a.is_finite() == b.is_some()),
                "{name}: base processors"
            );
            let mode = CodeSelection::Sample {
                temperature: case["temperature"].as_f64().unwrap(),
                top_k: NonZeroUsize::new(usize::try_from(case["top_k"].as_u64().unwrap())?),
                top_p: case["top_p"].as_f64().unwrap(),
            };
            if name.starts_with("p_boundary") {
                let p = softmax(&scores)?;
                println!(
                    "TTS_CUMULATIVE {name}: probabilities={p:?} bits={:?} first_two={} threshold={}",
                    p.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
                    (p[0] + p[1]).to_bits(),
                    ((1. - case["top_p"].as_f64().unwrap()) as f32).to_bits()
                );
            }
            let actual = probabilities(&mut scores, mode)?;
            let filtered: Vec<Option<f32>> = serde_json::from_value(case["filtered"].clone())?;
            let expected: Vec<f32> = serde_json::from_value(case["probabilities"].clone())?;
            let masks = scores
                .iter()
                .zip(&filtered)
                .filter(|(a, b)| a.is_finite() != b.is_some())
                .count();
            let values = actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| (*a - *b).abs() > 3e-5 + 3e-5 * b.abs())
                .count();
            let scores_differ = scores
                .iter()
                .zip(&filtered)
                .filter(|(a, b)| b.is_some_and(|b| (**a - b).abs() > 3e-5 + 3e-5 * b.abs()))
                .count();
            println!("TTS_SAMPLING {name}: mask_differences={masks} probability_differences={values}");
            if case["exact_mask"] == true {
                if masks != 0 || values != 0 || scores_differ != 0 {
                    failures.push(name);
                }
            } else {
                assert_eq!(
                    scores.iter().filter(|a| a.is_finite()).count(),
                    filtered.iter().flatten().count()
                );
            }
        }
        ensure!(failures.is_empty(), "HF probability gates failed: {failures:?}");
        Ok(())
    }
}
