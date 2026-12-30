//! Bounded, request-owned semantic and residual-code generation.
// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// modeling_qwen3_tts.py. See THIRD_PARTY_NOTICES.md.
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: explicit complete-frame limits, independent selection, private native
// BF16 caches, awaited complete-frame publication and cooperative cancellation
// boundaries between predictor steps.
use super::{
    Cache,
    CodeFrame,
    CodeSelection,
    Model,
    sampling::{
        Selector,
        semantic_scores,
    },
};
use crate::selection;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Result,
    Tensor,
    U24,
};

/// Both stages default to temperature 0.9, top-k 50 and top-p 1 from the checkpoint.
/// A seed replays native draws with identical logits and options. It does not
/// reproduce PyTorch's multinomial RNG. The stages own separate Philox streams.
#[derive(Clone, Debug)]
pub struct GenerationOptions {
    /// Limit in complete frames, each representing 1,920 samples.
    pub max_frames: usize,
    /// Applied once to each previously generated semantic ID. Must be positive
    /// and finite; 1 disables the penalty. Residual codebooks have no penalty.
    pub repetition_penalty: f32,
    pub talker: CodeSelection,
    pub predictor: CodeSelection,
    pub seed: Option<u64>,
}
impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_frames: 125,
            repetition_penalty: Self::DEFAULT_REPETITION_PENALTY as f32,
            talker: CodeSelection::default(),
            predictor: CodeSelection::default(),
            seed: None,
        }
    }
}
impl GenerationOptions {
    /// Keep the published decimal value when reporting defaults; generation uses F32.
    pub const DEFAULT_REPETITION_PENALTY: f64 = 1.05;

    /// Greedy semantic and residual codes. No draws are made; the reported seed is zero.
    pub fn greedy(max_frames: usize) -> Self {
        Self {
            max_frames,
            talker: CodeSelection::Greedy,
            predictor: CodeSelection::Greedy,
            seed: Some(0),
            ..Self::default()
        }
    }

    pub(crate) fn validate(&self, context: usize) -> Result<()> {
        ensure!(
            self.max_frames > 0 && self.max_frames <= context,
            "TTS max_frames must be positive and fit the talker context"
        );
        ensure!(
            self.repetition_penalty.is_finite() && self.repetition_penalty > 0.,
            "TTS repetition penalty must be positive and finite"
        );
        self.talker.validate()?;
        self.predictor.validate()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// The next semantic prediction was EOS. EOS is not an audio code frame.
    Eos,
    /// The requested complete-frame limit was reached; no extra prediction ran.
    Length,
}

#[derive(Clone, Debug)]
pub struct GeneratedCodes {
    pub frames: Vec<CodeFrame>,
    pub finish_reason: FinishReason,
    pub seed: u64,
}
impl GeneratedCodes {
    pub(in crate::qwen::qwen3_tts) fn output_tokens(&self) -> usize {
        self.frames.len() * 16 + usize::from(self.finish_reason == FinishReason::Eos)
    }
}

impl Model {
    /// Generate complete code frames with fresh caches and RNG streams.
    pub fn generate(
        &self,
        tokens: &[U24],
        voice: super::TokenizedVoice<'_>,
        language: &str,
        options: GenerationOptions,
    ) -> impl Future<Output = Result<GeneratedCodes>> {
        self.generate_checked(tokens, voice, language, options, || Ok(()))
    }

    /// A fresh offline request. `check` may reject before conditioning, between
    /// semantic steps or between residual predictions. An error drains accepted
    /// device work before private caches are released and returns no partial frames.
    /// Dropping the whole future retains the placement owner's completion-safe
    /// lease cleanup; an application must also drain its accepted loading I/O.
    pub fn generate_checked(
        &self,
        tokens: &[U24],
        voice: super::TokenizedVoice<'_>,
        language: &str,
        options: GenerationOptions,
        check: impl FnMut() -> Result<()>,
    ) -> impl Future<Output = Result<GeneratedCodes>> {
        self.generate_frames_checked(tokens, voice, language, options, check, async |_, _| Ok(()))
    }

    /// Publish each newly completed frame through an awaited sink. The borrowed
    /// prefix contains only complete sixteen-codebook frames and remains valid
    /// for that callback. Awaiting the sink applies backpressure before another
    /// semantic prediction, without changing the request's cache or RNG streams.
    ///
    /// A sink error stops generation and drains accepted device work before the
    /// request-owned caches are released. Already published frames cannot be
    /// retracted; the application must report an unsuccessful stream separately.
    pub async fn generate_frames_checked(
        &self,
        tokens: &[U24],
        voice: super::TokenizedVoice<'_>,
        language: &str,
        options: GenerationOptions,
        mut check: impl FnMut() -> Result<()>,
        mut emit: impl AsyncFnMut(&[CodeFrame], u64) -> Result<()>,
    ) -> Result<GeneratedCodes> {
        self.require_inference()?;
        options.validate(self.config.talker_config.stack.backbone.max_position_embeddings)?;
        check()?;
        let conditioning = self.condition(tokens, voice, language).await?;
        let prompt = conditioning.input.layout().dim(0);
        let capacity = prompt
            .checked_add(options.max_frames - 1)
            .context("TTS context extent overflow")?;
        let mut talker = self.session(capacity).await?;
        let mut predictor = Cache::new(
            &self.config.talker_config.code_predictor_config.backbone,
            16,
            &self.device,
        )
        .await?;
        let seed = selection::resolve_seed(options.seed);
        let mut semantic_selector = Selector::new(options.talker, seed, 0);
        let mut residual_selector = Selector::new(options.predictor, seed, 1);
        // Keep both caches and conditioning alive until finish, including an
        // error after a provisional KV write. The guard drops before these owners
        // when an enclosing future is cancelled.
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = async {
            check()?;
            let mut output = self
                .talker_inner(&conditioning.input, Some(&mut talker.cache), &mut |_, _| {})
                .await?;
            talker.cache.publish(prompt)?;
            let mut frames = Vec::new();
            frames.try_reserve_exact(options.max_frames)?;
            loop {
                check()?;
                let row = output.logits.layout().dim(0) - 1;
                let semantic = {
                    let mut scores = logits(&output.logits.narrow(0, row, 1)?, 3072).await?;
                    semantic_scores(
                        &mut scores,
                        frames.iter().map(|frame: &CodeFrame| frame.codes()[0]),
                        self.config.talker_config.codec_eos_token_id,
                        frames.len(),
                        options.repetition_penalty,
                    )?;
                    semantic_selector.select(&mut scores)?
                };
                if semantic == self.config.talker_config.codec_eos_token_id {
                    return Ok(GeneratedCodes {
                        frames,
                        finish_reason: FinishReason::Eos,
                        seed,
                    });
                }
                let previous = output.hidden.narrow(0, output.hidden.layout().dim(0) - 1, 1)?;
                predictor.reset();
                let mut codes = [0; 16];
                codes[0] = semantic;
                self.predict_residuals(
                    &previous,
                    semantic,
                    &mut predictor,
                    &mut check,
                    |_, _, _| {},
                    async |index, scores| {
                        let code = residual_selector.select(&mut logits(&scores, 2048).await?)?;
                        codes[index + 1] = code;
                        Ok(code)
                    },
                )
                .await?;
                frames.push(CodeFrame::new(codes)?);
                check()?;
                emit(&frames, seed).await?;
                if frames.len() == options.max_frames {
                    return Ok(GeneratedCodes {
                        frames,
                        finish_reason: FinishReason::Length,
                        seed,
                    });
                }
                check()?;
                let input = self.frame_inner(frames.last().unwrap(), &conditioning.pad).await?;
                output = self
                    .talker_inner(&input, Some(&mut talker.cache), &mut |_, _| {})
                    .await?;
                talker.cache.publish(1)?;
            }
        }
        .await;
        execution.finish().await?;
        result
    }
}

fn logits(value: &Tensor, width: usize) -> impl Future<Output = Result<Box<[f32]>>> {
    selection::read_logits(value, DType::BF16, width, |scores| {
        ensure!(
            scores.iter().all(|score| score.is_finite()),
            "TTS produced nonfinite logits"
        );
        Ok(scores.into())
    })
}

#[cfg(test)]
fn semantic_code(scores: &[f32], frames: &[CodeFrame], eos: u32, penalty: f32) -> Result<u32> {
    let mut scores = scores.to_vec();
    semantic_scores(
        &mut scores,
        frames.iter().map(|frame| frame.codes()[0]),
        eos,
        frames.len(),
        penalty,
    )?;
    super::sampling::argmax(&scores)
}

#[cfg(test)]
mod tests {
    use super::super::sampling::argmax;
    use super::*;
    #[test]
    fn semantic_controls_penalty_and_eos_are_explicit() -> Result<()> {
        let mut scores = vec![-10.; 3072];
        scores[2150] = 100.;
        scores[2200] = 200.;
        scores[0] = 4.;
        scores[1] = 3.;
        let frame = CodeFrame::new([0; 16])?;
        assert_eq!(semantic_code(&scores, &[], 2150, 2.)?, 0);
        assert_eq!(semantic_code(&scores, std::slice::from_ref(&frame), 2150, 2.)?, 1);
        assert_eq!(semantic_code(&scores, &[frame.clone(), frame], 2150, 2.)?, 2150);
        assert_eq!(argmax(&[1., 1.])?, 0);
        assert_eq!(argmax(&[f32::NEG_INFINITY, -1.])?, 1);
        assert!(argmax(&[0., f32::NAN]).is_err());
        assert!(argmax(&[0., f32::INFINITY]).is_err());
        assert!(argmax(&[f32::NEG_INFINITY]).is_err());
        assert!(GenerationOptions::greedy(0).validate(256).is_err());
        assert!(
            GenerationOptions {
                repetition_penalty: f32::NAN,
                ..Default::default()
            }
            .validate(256)
            .is_err()
        );
        Ok(())
    }
}
